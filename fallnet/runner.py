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
from . import quant as Q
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
        # single O_APPEND write -> safe when several worker processes share one summary file
        data = (json.dumps(row, default=float) + "\n").encode("utf-8")
        fd = os.open(self.summary, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)

    def rows(self):
        if not os.path.exists(self.summary):
            return []
        # Deduplicate by (kind, run_id/name) keeping the latest entry
        seen = {}
        with open(self.summary, "r", encoding="utf-8") as f:
            for idx, l in enumerate(f):
                if not l.strip():
                    continue
                r = json.loads(l)
                key = (r.get("kind"), r.get("run_id") or r.get("name") or str(idx))
                seen[key] = r
        return list(seen.values())


# ------------------------------------------------------------------ source pre-training
def load_unimib_arrays(path=None, cache=None):
    if cache and os.path.exists(cache):
        with np.load(cache) as d:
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
        print(f"  [{name}] (cached from previous run)", flush=True)
        return name
    T.set_seed(seed)
    Xtr, Xva, Xte = uni["X_train"], uni["X_val"], uni["X_test"]
    if norm == "own" or target_norm is None:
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
                    num_classes=17, best_epoch=best_ep, val_acc=best, test_acc=test_acc, hist=hist),
               store.ckpt_path(name))
    store.append(dict(kind="pretrain", name=name, seed=seed, readout=readout, model=model_name, norm=norm,
                      val_acc=best, test_acc=test_acc, best_epoch=best_ep, epochs_run=hist["epochs_run"],
                      seconds=hist["seconds"], params=M.count_params(model)))
    print(f"  [{name}] best_ep={best_ep}/{hist['epochs_run']} | val_acc={best:.4f} | test_acc={test_acc:.4f} ({hist['seconds']:.1f}s)", flush=True)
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
            if tag == "t05" and n == 2:
                res["cohort_t05_n2"] = E.per_cohort_metrics(tt)
    res["auroc"] = res["win_t05"].get("auroc", float("nan"))
    res["auprc"] = res["win_t05"].get("auprc", float("nan"))
    return res


def _save_run_npz(store: Store, run_id: str, p_val, p_te, va: D.Windows, te: D.Windows):
    np.savez_compressed(
        store.run_path(run_id),
        p_val=np.asarray(p_val, dtype=np.float32),
        p_test=np.asarray(p_te, dtype=np.float32),
        y_val=va.y, y_test=te.y,
        trial=te.trial, subject=te.subject, activity=te.activity, widx=te.widx,
        ts_keys=np.array(list(te.trial_seconds)),
        ts_vals=np.array(list(te.trial_seconds.values()), dtype=np.float64),
        val_trial=va.trial, val_subject=va.subject, val_activity=va.activity, val_widx=va.widx,
    )


def finetune_run(store: Store, sf: D.Windows, split: dict, *, run_id: str, seed: int, model_name="fallnet",
                 readout="hn", source: str | None = None, recipe="full", frac=1.0, cfg=None,
                 tags=None, save_model=False, device=None, verbose=False):
    """Fine-tune (source ckpt name) or train from scratch (source=None) on SisFall-like Windows."""
    if store.done(run_id):
        print(f"  [{run_id}] (cached from previous run)", flush=True)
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
        ck = torch.load(store.ckpt_path(source), map_location="cpu", weights_only=False)
        if "num_classes" in ck:
            src_classes = ck["num_classes"]
        elif "classifier.3.weight" in ck.get("state", {}):
            src_classes = 17 if ck["state"]["classifier.3.weight"].shape[0] == 17 else 1
        else:
            src_classes = 17
        model = M.build_model(model_name, num_classes=src_classes, readout=ck.get("readout", readout))
        model.load_state_dict(ck["state"])
        model.replace_head(1)
    else:
        model = M.build_model(model_name, num_classes=1, readout=readout)
    n_params = M.assert_budget(model, run_id)
    hist, state, best_ep, best = T.train_model(
        model, Xtr, tr.y, Xva, va.y, task="binary", epochs=cfg["epochs"], lr=cfg["lr"],
        patience=cfg["patience"], batch_size=cfg["batch_size"], weight_decay=cfg["weight_decay"],
        recipe=recipe, seed=seed, device=device, verbose=verbose,
        ema_decay=cfg.get("ema_decay", 0.0), rot_deg=cfg.get("rot_deg", 0.0),
        focal_alpha=cfg.get("focal_alpha"), norm_stats=(mean, std))
    dev = next(model.parameters()).device
    p_val = T.sigmoid(T.predict_logits(model, Xva, dev)).ravel()
    p_te = T.sigmoid(T.predict_logits(model, Xte, dev)).ravel()
    res = summarise_probs(p_val, p_te, va, te)
    row = dict(kind="finetune", run_id=run_id, seed=seed, model=model_name, readout=readout,
               source=source, recipe=recipe, frac=frac, params=n_params, best_epoch=best_ep,
               val_auprc=best, epochs_run=hist["epochs_run"], seconds=hist["seconds"],
               n_train_subjects=len(set(tr.subject)), n_train_windows=len(tr), tags=tags or {}, **res)
    _save_run_npz(store, run_id, p_val, p_te, va, te)
    if save_model:
        torch.save(dict(state=state, mean=mean, std=std, readout=readout, model=model_name,
                        num_classes=1, source=source),
                   store.ckpt_path(run_id))
    store.append(row)
    trial_f1 = res.get("trial_topt_n2", {}).get("f1", 0.0)
    print(f"  [{run_id}] ep={best_ep}/{hist['epochs_run']} | val_auprc={best:.4f} | trial_F1={trial_f1:.4f} ({hist['seconds']:.1f}s)", flush=True)
    return row


def qat_run(store: Store, sf: D.Windows, split: dict, base_ckpt_name: str, *, run_id: str,
            seed: int, scope: str = "cnn_only", epochs: int | None = None, lr: float = 1e-4,
            save_onnx_dir: str | None = None, device=None, verbose=False):
    """Quantization-Aware Training starting from ``base_ckpt_name``.

    scope='cnn_only'    -> Hybrid QAT (CNN+SE+head fake-quantized; native BiGRU stays FP32).
    scope='full_manual' -> Full QAT (ManualBiGRU + CNN + SE + head all fake-quantized).
    """
    if store.done(run_id):
        print(f"  [{run_id}] (cached from previous run)", flush=True)
        return None
    epochs = C.QAT_EPOCHS if epochs is None else epochs
    T.set_seed(seed)
    tr = sf.select_subjects(split["train"])
    va = sf.select_subjects(split["val"])
    te = sf.select_subjects(split["test"])
    ck = torch.load(store.ckpt_path(base_ckpt_name), map_location="cpu", weights_only=False)
    mean, std = ck["mean"], ck["std"]
    Xtr, Xva, Xte = D.apply_norm(tr.X, mean, std), D.apply_norm(va.X, mean, std), D.apply_norm(te.X, mean, std)

    base_model = M.build_model(ck.get("model", "fallnet"), num_classes=1, readout=ck.get("readout", "hn"))
    base_model.load_state_dict(ck["state"])
    qat_model = M.prepare_qat_model(base_model, scope=scope)
    n_params = M.assert_budget(qat_model, run_id)

    hist, state, best_ep, best = T.train_model(
        qat_model, Xtr, tr.y, Xva, va.y, task="binary", epochs=epochs, lr=lr,
        patience=15, batch_size=64, weight_decay=1e-4, recipe="full", seed=seed,
        device=device, verbose=verbose)
    qat_model.load_state_dict(state)
    clean_model = M.strip_qat_model(qat_model).cpu().eval()

    # Export to ONNX and apply static INT8 PTQ to get the deployed QAT-INT8 graph
    export_dir = save_onnx_dir or os.path.join(store.out, "onnx_qat")
    os.makedirs(export_dir, exist_ok=True)
    calib_X = Q.calibration_set(Xva, va.y, n=500, seed=42)
    fp32_p = os.path.join(export_dir, f"{run_id}_fp32.onnx")
    pre_p = os.path.join(export_dir, f"{run_id}_pre.onnx")
    int8_p = os.path.join(export_dir, f"{run_id}_int8.onnx")

    if scope == "cnn_only":
        # Hybrid QAT: native GRU stays FP32 in the exported graph (honest representation)
        Q.export_native_gru_onnx(clean_model, fp32_p)
    else:
        # Full manual-GRU QAT: entire graph (including GRU projections) is quantized to INT8
        Q.export_onnx(clean_model.to_manual_gru(), fp32_p)
    Q.preprocess(fp32_p, pre_p)
    Q.quantize_variant(pre_p, int8_p, "static_qop", calib_X=calib_X, per_channel=False)
    aud = Q.audit_onnx(int8_p)

    p_val = T.sigmoid(Q.run_logits(int8_p, Xva, bs=1 if scope == "cnn_only" else 512)).ravel()
    p_te = T.sigmoid(Q.run_logits(int8_p, Xte, bs=1 if scope == "cnn_only" else 512)).ravel()
    res = summarise_probs(p_val, p_te, va, te)
    row = dict(kind="qat", run_id=run_id, seed=seed, qat_scope=scope, base_ckpt=base_ckpt_name,
               params=n_params, best_epoch=best_ep, val_auprc=best, epochs_run=hist["epochs_run"],
               seconds=hist["seconds"], onnx_path=int8_p, file_kb=aud["file_kb"],
               int8_weight_share=aud["quantized_fraction"], audit=aud, **res)
    _save_run_npz(store, run_id, p_val, p_te, va, te)
    torch.save(dict(state=clean_model.state_dict(), mean=mean, std=std, qat_scope=scope,
                    readout=ck.get("readout", "hn"), model=ck.get("model", "fallnet")),
               store.ckpt_path(run_id))
    store.append(row)
    trial_f1 = res.get("trial_topt_n2", {}).get("f1", 0.0)
    print(f"  [{run_id}] ep={best_ep}/{hist['epochs_run']} | val_auprc={best:.4f} | trial_F1={trial_f1:.4f} ({hist['seconds']:.1f}s)", flush=True)
    return row


def classical_run(store: Store, sf: D.Windows, split: dict, *, run_id: str, seed: int = 0,
                  kind: str = "threshold"):
    """Evaluate classical baseline ('threshold' peak-|a| detector or 'rf' 36-feature Random Forest)."""
    if store.done(run_id):
        print(f"  [{run_id}] (cached from previous run)", flush=True)
        return None
    t0 = time.time()
    tr = sf.select_subjects(split["train"])
    va = sf.select_subjects(split["val"])
    te = sf.select_subjects(split["test"])
    if kind == "threshold":
        p_val = E.threshold_detector_probs(tr.X, tr.y, va.X)
        p_te = E.threshold_detector_probs(tr.X, tr.y, te.X)
    elif kind == "rf":
        mean, std = D.fit_norm(tr.X)
        p_val, p_te = E.classical_rf_probs(
            D.apply_norm(tr.X, mean, std), tr.y,
            D.apply_norm(va.X, mean, std), D.apply_norm(te.X, mean, std), seed=seed)
    else:
        raise ValueError(kind)
    res = summarise_probs(p_val, p_te, va, te)
    row = dict(kind="classical", run_id=run_id, seed=seed, model=f"classical_{kind}",
               readout="n/a", source=None, recipe="n/a", frac=1.0, params=0,
               seconds=time.time() - t0, **res)
    _save_run_npz(store, run_id, p_val, p_te, va, te)
    store.append(row)
    print(f"  [{run_id}] classical {kind} | val-opt trial_F1={res.get('trial_topt_n2', {}).get('f1', 0.0):.4f} "
          f"({row['seconds']:.1f}s)", flush=True)
    return row


def zero_shot_run(store: Store, target_sf: D.Windows, target_split: dict, source_ckpt_name: str, *,
                  run_id: str, seed: int = 0):
    """Evaluate a binary model trained on one dataset directly on another dataset (zero-shot)."""
    if store.done(run_id):
        print(f"  [{run_id}] (cached from previous run)", flush=True)
        return None
    ck = torch.load(store.ckpt_path(source_ckpt_name), map_location="cpu", weights_only=False)
    mean, std = ck["mean"], ck["std"]
    va = target_sf.select_subjects(target_split["val"])
    te = target_sf.select_subjects(target_split["test"])
    Xva, Xte = D.apply_norm(va.X, mean, std), D.apply_norm(te.X, mean, std)
    model = M.build_model(ck.get("model", "fallnet"), num_classes=1, readout=ck.get("readout", "hn")).eval()
    model.load_state_dict(ck["state"])
    p_val = T.sigmoid(T.predict_logits(model, Xva, torch.device("cpu"))).ravel()
    p_te = T.sigmoid(T.predict_logits(model, Xte, torch.device("cpu"))).ravel()
    res = summarise_probs(p_val, p_te, va, te)
    row = dict(kind="zero_shot", run_id=run_id, seed=seed, source=source_ckpt_name,
               model=ck.get("model", "fallnet"), readout=ck.get("readout", "hn"), **res)
    _save_run_npz(store, run_id, p_val, p_te, va, te)
    store.append(row)
    print(f"  [{run_id}] zero-shot from {source_ckpt_name} | trial_F1@0.5(n=2)="
          f"{res.get('trial_t05_n2', {}).get('f1', 0.0):.4f}", flush=True)
    return row


def onnx_eval_run(store: Store, onnx_path: str, sf: D.Windows, split: dict,
                  mean: np.ndarray, std: np.ndarray, *, run_id: str, variant_name: str,
                  seed: int = 0, bs: int = 512):
    """Evaluate an exported ONNX variant and persist its val/test predictions in ``store``."""
    if store.done(run_id):
        print(f"  [{run_id}] (cached from previous run)", flush=True)
        return None
    va = sf.select_subjects(split["val"])
    te = sf.select_subjects(split["test"])
    Xva, Xte = D.apply_norm(va.X, mean, std), D.apply_norm(te.X, mean, std)
    aud = Q.audit_onnx(onnx_path)
    step_bs = 1 if aud["has_native_gru_op"] else bs
    p_val = T.sigmoid(Q.run_logits(onnx_path, Xva, bs=step_bs)).ravel()
    p_te = T.sigmoid(Q.run_logits(onnx_path, Xte, bs=step_bs)).ravel()
    res = summarise_probs(p_val, p_te, va, te)
    w_int = aud["weight_bytes_by_dtype"].get("int8", 0) + aud["weight_bytes_by_dtype"].get("uint8", 0)
    w_fp = aud["weight_bytes_by_dtype"].get("fp32", 0)
    row = dict(kind="onnx", run_id=run_id, variant=variant_name, seed=seed, onnx_path=onnx_path,
               file_kb=aud["file_kb"], weight_kb=(w_int + w_fp) / 1024.0,
               int8_weight_share=aud["quantized_fraction"], has_native_gru=aud["has_native_gru_op"],
               audit=aud, **res)
    _save_run_npz(store, run_id, p_val, p_te, va, te)
    store.append(row)
    print(f"  [{run_id}] onnx '{variant_name}' | trial_F1@0.5(n=2)="
          f"{res.get('trial_t05_n2', {}).get('f1', 0.0):.4f}", flush=True)
    return row


def robustness_sweep(store: Store, ckpt_name: str, sf: D.Windows, split: dict,
                     out_json_path: str, noises=(0.0, 0.02, 0.05, 0.10, 0.20),
                     rotations=(0.0, 5.0, 10.0, 15.0, 30.0, 45.0)) -> dict:
    """Evaluate sensor noise (g) and 3D sensor-placement rotation (deg) perturbations on test set."""
    if os.path.exists(out_json_path):
        with open(out_json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    ck = torch.load(store.ckpt_path(ckpt_name), map_location="cpu", weights_only=False)
    mean, std = ck["mean"], ck["std"]
    model = M.build_model(ck.get("model", "fallnet"), num_classes=1, readout=ck.get("readout", "hn")).eval()
    model.load_state_dict(ck["state"])
    te = sf.select_subjects(split["test"])
    out = {"noise_sweep": {}, "rotation_sweep": {}}
    for sigma in noises:
        Xp = E.perturb_windows(te.X, mean, std, noise_sigma_g=sigma, rot_deg=0.0, seed=0)
        probs = T.sigmoid(T.predict_logits(model, Xp, torch.device("cpu"))).ravel()
        wm = E.window_metrics(te.y, probs, 0.5)
        tt = E.trial_table(te.trial, te.subject, te.activity, te.widx, te.y, (probs >= 0.5).astype(int), n=2)
        tm = E.trial_metrics(tt)
        out["noise_sweep"][f"{sigma:.2f}g"] = dict(window=wm, trial_n2=tm)
    for deg in rotations:
        Xp = E.perturb_windows(te.X, mean, std, noise_sigma_g=0.0, rot_deg=deg, seed=0)
        probs = T.sigmoid(T.predict_logits(model, Xp, torch.device("cpu"))).ravel()
        wm = E.window_metrics(te.y, probs, 0.5)
        tt = E.trial_table(te.trial, te.subject, te.activity, te.widx, te.y, (probs >= 0.5).astype(int), n=2)
        tm = E.trial_metrics(tt)
        out["rotation_sweep"][f"{int(deg)}deg"] = dict(window=wm, trial_n2=tm)
    os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def load_run(store: Store, run_id: str):
    with np.load(store.run_path(run_id), allow_pickle=False) as npz:
        d = {k: npz[k] for k in npz.files}
    ts = {}
    if "ts_keys" in d and "ts_vals" in d:
        ts = dict(zip(d["ts_keys"].tolist(), d["ts_vals"].tolist()))
    n_samples = len(d["y_test"])
    dummy_x = np.zeros((n_samples, 1, 4), dtype=np.float32)
    te = D.Windows(
        dummy_x,
        d["y_test"],
        d["trial"],
        d["subject"],
        d["activity"],
        d["widx"],
        ts,
    )
    return d, te


def timer(fn):
    t = time.time(); out = fn(); print(f"  [{time.time()-t:.0f}s]"); return out
