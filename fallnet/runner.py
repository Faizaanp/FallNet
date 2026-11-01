"""Experiment runner: resumable, artefact-saving runs for every table in the paper.

Each run writes ``<out>/runs/<run_id>.npz`` (per-window probabilities for val and test plus
window metadata) and appends a summary row to ``<out>/summary.jsonl``. ``make_tables.py``
regenerates every table from these files, so numbers can never drift between tables.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from . import config as C
from . import data as D
from . import evaluate as E
from . import models as M
from . import train as T


# ------------------------------------------------------------------ store
class Store:
    def __init__(self, out_dir):
        self.out = out_dir
        os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "ckpt"), exist_ok=True)
        self.summary = os.path.join(out_dir, "summary.jsonl")

    def run_path(self, rid): return os.path.join(self.out, "runs", f"{rid}.npz")
    def ckpt_path(self, name): return os.path.join(self.out, "ckpt", f"{name}.pt")
    def done(self, rid): return os.path.exists(self.run_path(rid))

    def append(self, row):
        with open(self.summary, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")

    def rows(self):
        if not os.path.exists(self.summary):
            return []
        return [json.loads(l) for l in open(self.summary) if l.strip()]


# ------------------------------------------------------------------ source pre-training
def load_unimib_arrays(path=None, cache=None):
    if cache and os.path.exists(cache):
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    path = path or C.UNIMIB_PATH
    out = {}
    for s in ("train", "val", "test"):
        X, y = D.load_unimib(os.path.join(path, f"unimib_{s}.csv"))
        out[f"X_{s}"], out[f"y_{s}"] = X, y
    if cache:
        np.savez_compressed(cache, **out)
    return out


def pretrain_source(store: Store, uni: dict, seed: int, readout="hn", model_name="fallnet",
                    norm="own", target_norm=None, cfg=None, device=None, verbose=True):
    """17-class UniMiB pre-training. norm='own' (UniMiB train stats) or 'target' (SisFall stats)."""
    cfg = {**C.PRETRAIN, **(cfg or {})}
    name = f"src_{model_name}_{readout}_{norm}_s{seed}"
    if os.path.exists(store.ckpt_path(name)):
        return name
    T.set_seed(seed)
    Xtr, Xva, Xte = uni["X_train"], uni["X_val"], uni["X_test"]
    if norm == "own":
        mean, std = D.fit_norm(Xtr)
    else:
        mean, std = target_norm
    Xtr, Xva, Xte = (D.apply_norm(x, mean, std) for x in (Xtr, Xva, Xte))
    model = M.build_model(model_name, num_classes=17, readout=readout)
    M.assert_budget(model, name)
    hist, state, best_ep, best = T.train_model(
        model, Xtr, uni["y_train"], Xva, uni["y_val"], task="multiclass",
        epochs=cfg["epochs"], lr=cfg["lr"], patience=cfg["patience"], batch_size=cfg["batch_size"],
        weight_decay=cfg["weight_decay"], seed=seed, device=device, verbose=verbose, log_every=20)
    test_acc = float((T.predict_logits(model, Xte).argmax(1) == uni["y_test"]).mean())
    torch.save(dict(state=state, mean=mean, std=std, readout=readout, model=model_name,
                    best_epoch=best_ep, val_acc=best, test_acc=test_acc, hist=hist), store.ckpt_path(name))
    store.append(dict(kind="pretrain", name=name, seed=seed, readout=readout, model=model_name, norm=norm,
                      val_acc=best, test_acc=test_acc, best_epoch=best_ep, epochs_run=hist["epochs_run"],
                      seconds=hist["seconds"], params=M.count_params(model)))
    return name


# ------------------------------------------------------------------ evaluation of one run
def summarise_probs(p_val, p_test, val: D.Windows, test: D.Windows):
    """All metrics for one set of probabilities (used by training runs and ONNX variants alike)."""
    res = {"auroc": None}
    thr_opt = E.pick_threshold(val.y, p_val, "f1")
    thr_s95 = E.pick_threshold(val.y, p_val, "sens95")
    res["thr_opt"], res["thr_sens95"] = thr_opt, thr_s95
    res["ece"] = E.expected_calibration_error(test.y, p_test)
    for tag, thr in (("t05", 0.5), ("topt", thr_opt), ("ts95", thr_s95)):
        res[f"win_{tag}"] = E.window_metrics(test.y, p_test, thr, with_auc=(tag == "t05"))
        pred = (p_test >= thr).astype(int)
        for n in C.CONSECUTIVE:
            tt = E.trial_table(test.trial, test.subject, test.activity, test.widx, test.y, pred, n)
            res[f"trial_{tag}_n{n}"] = E.trial_metrics(tt)
            res[f"trial_{tag}_n{n}"]["fa_per_hour"] = E.false_alarms_per_hour(tt, test.trial_seconds)
    res["auroc"], res["auprc"] = res["win_t05"]["auroc"], res["win_t05"]["auprc"]
    return res


def finetune_run(store: Store, sf: D.Windows, split: dict, *, run_id: str, seed: int, model_name="fallnet",
                 readout="hn", source: str | None = None, recipe="full", frac=1.0, cfg=None,
                 tags=None, save_model=False, device=None, verbose=False):
    """Fine-tune (source ckpt name) or train from scratch (source=None) on SisFall-like Windows."""
    if store.done(run_id):
        return None
    cfg = {**C.FINETUNE, **(cfg or {})}
    T.set_seed(seed)
    tr = sf.select_subjects(split["train"])
    if frac < 1.0:
        tr = tr.fraction_of_subjects(frac, seed)
    va, te = sf.select_subjects(split["val"]), sf.select_subjects(split["test"])
    mean, std = D.fit_norm(tr.X)
    Xtr, Xva, Xte = D.apply_norm(tr.X, mean, std), D.apply_norm(va.X, mean, std), D.apply_norm(te.X, mean, std)

    if source:
        ck = torch.load(store.ckpt_path(source), weights_only=False)
        model = M.build_model(model_name, num_classes=17, readout=ck["readout"])
        model.load_state_dict(ck["state"])
        model.replace_head(1)
    else:
        model = M.build_model(model_name, num_classes=1, readout=readout)
    n_params = M.assert_budget(model, run_id)
    hist, state, best_ep, best = T.train_model(
        model, Xtr, tr.y, Xva, va.y, task="binary", epochs=cfg["epochs"], lr=cfg["lr"],
        patience=cfg["patience"], batch_size=cfg["batch_size"], weight_decay=cfg["weight_decay"],
        recipe=recipe, seed=seed, device=device, verbose=verbose)
    dev = next(model.parameters()).device
    p_val = T.sigmoid(T.predict_logits(model, Xva, dev)).ravel()
    p_te = T.sigmoid(T.predict_logits(model, Xte, dev)).ravel()
    res = summarise_probs(p_val, p_te, va, te)
    row = dict(kind="finetune", run_id=run_id, seed=seed, model=model_name, readout=readout,
               source=source, recipe=recipe, frac=frac, params=n_params, best_epoch=best_ep,
               val_auprc=best, epochs_run=hist["epochs_run"], seconds=hist["seconds"],
               n_train_subjects=len(set(tr.subject)), n_train_windows=len(tr), tags=tags or {}, **res)
    np.savez_compressed(store.run_path(run_id), p_val=p_val, p_test=p_te, y_val=va.y, y_test=te.y,
                        trial=te.trial, subject=te.subject, activity=te.activity, widx=te.widx,
                        ts_keys=np.array(list(te.trial_seconds)), ts_vals=np.array(list(te.trial_seconds.values())),
                        val_trial=va.trial, val_subject=va.subject, val_activity=va.activity, val_widx=va.widx)
    if save_model:
        torch.save(dict(state=state, mean=mean, std=std, readout=readout, model=model_name, source=source),
                   store.ckpt_path(run_id))
    store.append(row)
    return row


def load_run(store: Store, run_id: str):
    d = np.load(store.run_path(run_id), allow_pickle=False)
    te = D.Windows(np.zeros((len(d["y_test"]), 1, 4), np.float32), d["y_test"], d["trial"], d["subject"],
                   d["activity"], d["widx"], dict(zip(d["ts_keys"].tolist(), d["ts_vals"].tolist())))
    return d, te


def timer(fn):
    t = time.time(); out = fn(); print(f"  [{time.time()-t:.0f}s]"); return out

