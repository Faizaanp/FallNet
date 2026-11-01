"""Training utilities (GPU-resident batching, deterministic seeding, fine-tuning recipes)."""
from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

from . import config as C


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FocalLoss(nn.Module):
    def __init__(self, alpha=C.FOCAL_ALPHA, gamma=C.FOCAL_GAMMA):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        a_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (a_t * (1.0 - p_t) ** self.gamma * bce).mean()


@torch.no_grad()
def predict_logits(model, X, device=None, bs=1024):
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(model(torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=device)).float().cpu())
    return torch.cat(out).numpy()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


# ---------------------------------------------------------------------------
# Fine-tuning recipes. Backbone = everything except 'gru' and 'classifier'.
RECIPES = {
    "full":           dict(freeze_epochs=0, frozen="none",  backbone_lr_mult=1.0),
    "freeze10":       dict(freeze_epochs=10, frozen="backbone", backbone_lr_mult=1.0),   # submitted paper
    "frozen_cnn":     dict(freeze_epochs=10**9, frozen="backbone", backbone_lr_mult=1.0),
    "linear_probe":   dict(freeze_epochs=10**9, frozen="all_but_head", backbone_lr_mult=1.0),
    "lowlr_backbone": dict(freeze_epochs=0, frozen="none", backbone_lr_mult=0.1),
}


def _split_params(model):
    backbone, gru, head = [], [], []
    for n, p in model.named_parameters():
        (gru if n.startswith("gru") else head if n.startswith("classifier") else backbone).append((n, p))
    return backbone, gru, head


def _set_frozen(model, mode):
    """Freeze parameters and put frozen BN layers permanently in eval mode."""
    backbone, gru, head = _split_params(model)
    frozen = {"none": [], "backbone": backbone, "all_but_head": backbone + gru}[mode]
    for _, p in backbone + gru + head:
        p.requires_grad = True
    for _, p in frozen:
        p.requires_grad = False
    return {n.rsplit(".", 1)[0] for n, _ in frozen}


def _apply_bn_eval(model, frozen_names):
    for n, m in model.named_modules():
        if n in frozen_names and isinstance(m, nn.BatchNorm1d):
            m.eval()


def _make_optimizer(model, lr, wd, backbone_lr_mult):
    backbone, gru, head = _split_params(model)
    groups = []
    if backbone:
        groups.append(dict(params=[p for _, p in backbone], lr=lr * backbone_lr_mult))
    groups.append(dict(params=[p for _, p in gru + head], lr=lr))
    return torch.optim.AdamW(groups, weight_decay=wd)


def train_model(model, Xtr, ytr, Xva, yva, task="binary", epochs=80, lr=5e-4, patience=25,
                batch_size=64, weight_decay=1e-4, recipe="full", augment=True, seed=0,
                device=None, verbose=True, log_every=10):
    """Train on GPU-resident tensors.

    Checkpoint rule (single rule everywhere): best validation AUPRC for binary tasks,
    best validation accuracy for the 17-class source task.
    Returns (history, best_state, best_epoch, best_metric).
    """
    device = device or get_device()
    model.to(device)
    rec = RECIPES[recipe] if task == "binary" else RECIPES["full"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    ytr_t = torch.as_tensor(ytr, dtype=torch.float32 if task == "binary" else torch.long, device=device)
    crit = FocalLoss().to(device) if task == "binary" else nn.CrossEntropyLoss()

    frozen_names = _set_frozen(model, rec["frozen"]) if rec["freeze_epochs"] > 0 else _set_frozen(model, "none")
    opt = _make_optimizer(model, lr, weight_decay, rec["backbone_lr_mult"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = {k: [] for k in ["train_loss", "val_loss", "val_auprc", "val_acc", "val_f1", "val_sens", "val_spec"]}
    best, best_ep, bad, best_state = -1.0, 0, 0, None
    t0 = time.time()
    n = len(Xtr_t)
    for ep in range(1, epochs + 1):
        if rec["freeze_epochs"] > 0 and ep == rec["freeze_epochs"] + 1 and rec["freeze_epochs"] < 10**8:
            frozen_names = _set_frozen(model, "none")
            opt = _make_optimizer(model, lr, weight_decay, rec["backbone_lr_mult"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - ep + 1))
        model.train()
        _apply_bn_eval(model, frozen_names)
        perm = torch.randperm(n, generator=g).to(device)
        tl, nb = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr_t[idx], ytr_t[idx]
            if task == "binary":
                yb = yb.unsqueeze(1)
                if augment:
                    xb = xb + torch.randn_like(xb) * 0.02
                    xb = xb * torch.empty(xb.shape[0], 1, 1, device=device).uniform_(0.9, 1.1)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item(); nb += 1
        sched.step()

        logits = predict_logits(model, Xva, device)
        yv = np.asarray(yva)
        if task == "binary":
            probs = sigmoid(logits).ravel()
            vloss = float(crit(torch.as_tensor(logits), torch.as_tensor(yv, dtype=torch.float32).unsqueeze(1)))
            pred = probs >= 0.5
            tp = int((pred & (yv == 1)).sum()); fn = int((~pred & (yv == 1)).sum())
            tn = int((~pred & (yv == 0)).sum()); fp = int((pred & (yv == 0)).sum())
            sens = tp / max(1, tp + fn); spec = tn / max(1, tn + fp); prec = tp / max(1, tp + fp)
            f1 = 2 * prec * sens / max(1e-9, prec + sens)
            auprc = float(average_precision_score(yv, probs))
            acc = (tp + tn) / len(yv)
            metric = auprc
        else:
            pred = logits.argmax(1)
            acc = float((pred == yv).mean())
            vloss = float(crit(torch.as_tensor(logits), torch.as_tensor(yv, dtype=torch.long)))
            f1 = sens = spec = auprc = 0.0
            metric = acc
        for k, v in zip(hist, [tl / nb, vloss, auprc, acc, f1, sens, spec]):
            hist[k].append(float(v))
        if metric > best:
            best, best_ep, bad = metric, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        if verbose and (ep % log_every == 0 or ep == 1):
            print(f"  ep {ep:3d} trL={tl/nb:.4f} vaL={vloss:.4f} val_{'auprc' if task=='binary' else 'acc'}={metric:.4f} "
                  f"best={best:.4f}@{best_ep} ({time.time()-t0:.0f}s)")
        if bad >= patience:
            if verbose:
                print(f"  early stop @ {ep} (best {best:.4f} @ {best_ep})")
            break
    model.load_state_dict(best_state)
    hist["epochs_run"] = ep
    hist["seconds"] = time.time() - t0
    return hist, best_state, best_ep, best

