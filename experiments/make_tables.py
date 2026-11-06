"""Generate every manuscript and supplementary table (plus figures) from saved run artefacts.

Single source of truth (Reviewer 3 A2):
  - <out>/summary.jsonl
  - <out>/runs/<run_id>.npz
  - <out>/layer_sensitivity.json
  - <out>/robustness.json
  - <out>/pi_benchmark_results.json (copied back from Raspberry Pi 4)

Run:
  python -m experiments.make_tables --out_dir <path> [--write_md docs/manuscript_v2/generated_tables.md]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Ensure UTF-8 console output on Windows to prevent UnicodeEncodeError on mathematical symbols
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd

from fallnet import config as C
from fallnet import evaluate as E
from fallnet import models as M
from fallnet import runner as R


def _fmt_ms(vals, digits=4, pct=False):
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return "—"
    scale = 100.0 if pct else 1.0
    suf = "%" if pct else ""
    if len(v) == 1:
        return f"{v[0] * scale:.{digits}f}{suf}"
    return f"{v.mean() * scale:.{digits}f} ± {v.std(ddof=1) * scale:.{digits}f}{suf}"


def _eval_unimib_binary_fall(store: R.Store):
    """Evaluate binary Fall-vs-ADL metrics on UniMiB-SHAR test set from saved 17-class checkpoints."""
    cache_p = os.path.join(store.out, "unimib_binary_eval.json")
    if os.path.exists(cache_p):
        try:
            with open(cache_p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    npz_p = os.path.join(store.out, "unimib_arrays.npz")
    if not os.path.exists(npz_p):
        return {}
    import torch
    from fallnet import data as D
    d = np.load(npz_p)
    mean, std = D.fit_norm(d["X_train"])
    X_te = torch.from_numpy(D.apply_norm(d["X_test"], mean, std).astype(np.float32))
    y_te_17 = d["y_test"].astype(np.int64)
    # In UniMiB-SHAR (fallnet/data.py), classes 0..8 are 9 ADL classes and 9..16 are 8 Fall/Syncope classes
    y_bin = (y_te_17 >= 9).astype(np.int64)
    res = {}
    for readout in ("hn", "last"):
        accs, f1s, sens, spec, aurocs = [], [], [], [], []
        for s in range(20):
            ckpt_p = store.ckpt_path(f"src_fallnet_{readout}_own_s{s}")
            if not os.path.exists(ckpt_p):
                continue
            m = M.FallNet(num_classes=17, readout=readout)
            ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            m.load_state_dict(ckpt["state"] if isinstance(ckpt, dict) and "state" in ckpt else ckpt)
            m.eval()
            with torch.no_grad():
                logits = m(X_te)
                probs = torch.softmax(logits, dim=-1).numpy()
            p_fall = probs[:, 9:].sum(axis=1)
            wm = E.window_metrics(y_bin, p_fall, thr=0.5)
            accs.append(float(wm["accuracy"]))
            f1s.append(float(wm["f1"]))
            sens.append(float(wm["sensitivity"]))
            spec.append(float(wm["specificity"]))
            aurocs.append(float(wm.get("auroc", 0.0)))
        if accs:
            res[readout] = dict(
                n_seeds=len(accs),
                acc=accs,
                f1=f1s,
                sens=sens,
                spec=spec,
                auroc=aurocs,
            )
    if res:
        try:
            with open(cache_p, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
        except Exception:
            pass
    return res


# ------------------------------------------------------------------ Table II: Transfer Learning
def build_table_transfer(store: R.Store, readout="hn", prefix_filter="sisfall"):
    rows = store.rows()
    pt_runs = [r for r in rows if r.get("kind") == "finetune"
               and r.get("run_id", "").startswith(f"{prefix_filter}_pt_{readout}_s")
               and r.get("recipe", "full") == "full" and r.get("frac", 1.0) == 1.0]
    sc_runs = [r for r in rows if r.get("kind") == "finetune"
               and r.get("run_id", "").startswith(f"{prefix_filter}_sc_{readout}_s")
               and r.get("recipe", "full") == "full" and r.get("frac", 1.0) == 1.0]

    seeds = sorted(set(r["seed"] for r in pt_runs) & set(r["seed"] for r in sc_runs))
    if not seeds:
        return f"*(No paired `{prefix_filter}` runs for readout=`{readout}` found yet.)*"

    pt_by_s = {r["seed"]: r for r in pt_runs}
    sc_by_s = {r["seed"]: r for r in sc_runs}

    out = [f"### Table II — Transfer Learning Ablation (SisFall Test, n = {len(seeds)} seeds, readout = `{readout}`)"]

    # Threshold-free metrics first (Reviewer 3 B2)
    auroc_sc = [sc_by_s[s]["auroc"] for s in seeds]
    auroc_pt = [pt_by_s[s]["auroc"] for s in seeds]
    auprc_sc = [sc_by_s[s]["auprc"] for s in seeds]
    auprc_pt = [pt_by_s[s]["auprc"] for s in seeds]
    ece_sc = [sc_by_s[s]["ece"] for s in seeds]
    ece_pt = [pt_by_s[s]["ece"] for s in seeds]
    out.append("\n#### A. Threshold-Free & Calibration Metrics (Window-Level)")
    out.append("| Condition | AUROC | AUPRC | ECE |")
    out.append("|---|---:|---:|---:|")
    out.append(f"| Scratch (No pre-train) | {_fmt_ms(auroc_sc)} | {_fmt_ms(auprc_sc)} | {_fmt_ms(ece_sc)} |")
    out.append(f"| Pre-trained (UniMiB) | {_fmt_ms(auroc_pt)} | {_fmt_ms(auprc_pt)} | {_fmt_ms(ece_pt)} |")
    d_auprc = np.array(auprc_pt) - np.array(auprc_sc)
    w_auprc = E.wilcoxon_report(auprc_pt, auprc_sc)
    out.append(f"| **Δ (pretrain − scratch)** | {_fmt_ms(np.array(auroc_pt)-np.array(auroc_sc))} | **{_fmt_ms(d_auprc)}** (p={w_auprc['p']:.3f}) | {_fmt_ms(np.array(ece_pt)-np.array(ece_sc))} |")

    metrics_list = ["accuracy", "f1", "sensitivity", "specificity", "precision"]
    blocks = [
        ("B. Window-Level (Fixed Threshold = 0.5)", "win_t05", False),
        ("C. Window-Level (Validation F1-Optimal Threshold)", "win_topt", False),
        ("D. Window-Level (Matched 95% Validation Sensitivity Threshold)", "win_ts95", False),
        ("E. Primary Endpoint: Trial-Level (≥2 Consecutive Windows, Threshold = 0.5)", "trial_t05_n2", True),
        ("F. Trial-Level (≥2 Consecutive Windows, Validation F1-Optimal Threshold)", "trial_topt_n2", True),
    ]
    for title, key, has_fa in blocks:
        cols = [m.capitalize() for m in metrics_list] + (["FA/hr"] if has_fa else [])
        out.append(f"\n#### {title}")
        out.append("| Condition | " + " | ".join(cols) + " |")
        out.append("|---|" + "|".join(["---:"] * len(cols)) + "|")
        keys = metrics_list + (["fa_per_hour"] if has_fa else [])
        sc_vals = {m: [sc_by_s[s][key][m] for s in seeds] for m in keys}
        pt_vals = {m: [pt_by_s[s][key][m] for s in seeds] for m in keys}
        deltas = {m: np.array(pt_vals[m]) - np.array(sc_vals[m]) for m in keys}

        out.append("| Scratch | " + " | ".join(
            _fmt_ms(sc_vals[m], digits=2 if m in ("accuracy", "fa_per_hour") else 4, pct=(m == "accuracy"))
            for m in keys) + " |")
        out.append("| Pre-trained | " + " | ".join(
            _fmt_ms(pt_vals[m], digits=2 if m in ("accuracy", "fa_per_hour") else 4, pct=(m == "accuracy"))
            for m in keys) + " |")
        out.append("| **Δ (pretrain − scratch)** | " + " | ".join(
            _fmt_ms(deltas[m], digits=2 if m in ("accuracy", "fa_per_hour") else 4, pct=(m == "accuracy"))
            for m in keys) + " |")
        out.append("| Wilcoxon two-sided p | " + " | ".join(
            f"{E.wilcoxon_report(pt_vals[m], sc_vals[m])['p']:.3f}" for m in keys) + " |")

        tost = E.tost_paired(deltas["f1"], margin=C.EQUIVALENCE_MARGIN_F1)
        w_f1 = E.wilcoxon_report(pt_vals["f1"], sc_vals["f1"])
        out.append(
            f"\n*Inference on F1: TOST (±{C.EQUIVALENCE_MARGIN_F1:.2f} margin) "
            f"p_TOST = {tost['p_tost']:.4f}, 90% CI = [{tost['ci_lo']:+.4f}, {tost['ci_hi']:+.4f}], "
            f"equivalent = {tost['equivalent']}. Wilcoxon exact two-sided (zero_method='wilcox', "
            f"n={w_f1['n']}, ties/zeros={w_f1['zeros']}, min attainable p={w_f1['min_attainable_p']:.4f}).*"
        )

    # Subject-level paired bootstrap CI across all matched seeds (ensemble mean probability) and seed 0
    s0_pt, s0_sc = f"{prefix_filter}_pt_{readout}_s0", f"{prefix_filter}_sc_{readout}_s0"
    if store.done(s0_pt) and store.done(s0_sc):
        d_pt0, te = R.load_run(store, s0_pt)
        d_sc0, _ = R.load_run(store, s0_sc)
        p_pt_all, p_sc_all = [], []
        for s in seeds:
            rpt, rsc = f"{prefix_filter}_pt_{readout}_s{s}", f"{prefix_filter}_sc_{readout}_s{s}"
            if store.done(rpt) and store.done(rsc):
                d_p, _ = R.load_run(store, rpt)
                d_s, _ = R.load_run(store, rsc)
                p_pt_all.append(d_p["p_test"])
                p_sc_all.append(d_s["p_test"])
        p_pt_ens = np.mean(p_pt_all, axis=0) if p_pt_all else d_pt0["p_test"]
        p_sc_ens = np.mean(p_sc_all, axis=0) if p_sc_all else d_sc0["p_test"]
        tt_pt_ens = E.trial_table(te.trial, te.subject, te.activity, te.widx, te.y, (p_pt_ens >= 0.5).astype(int), 2)
        tt_sc_ens = E.trial_table(te.trial, te.subject, te.activity, te.widx, te.y, (p_sc_ens >= 0.5).astype(int), 2)
        boot_ens = E.paired_subject_bootstrap(tt_pt_ens, tt_sc_ens, metric="f1", n_boot=2000, seed=0)
        tt_pt0 = E.trial_table(te.trial, te.subject, te.activity, te.widx, te.y, (d_pt0["p_test"] >= 0.5).astype(int), 2)
        tt_sc0 = E.trial_table(te.trial, te.subject, te.activity, te.widx, te.y, (d_sc0["p_test"] >= 0.5).astype(int), 2)
        boot0 = E.paired_subject_bootstrap(tt_pt0, tt_sc0, metric="f1", n_boot=2000, seed=0)
        out.append(
            f"\n*Subject-cluster paired bootstrap (2,000 resamples over test subjects): "
            f"10-seed ensemble ΔF1_trial = {boot_ens['diff']:+.4f}, 95% CI = [{boot_ens['ci_lo']:+.4f}, {boot_ens['ci_hi']:+.4f}] "
            f"(representative export checkpoint seed 0: ΔF1_trial = {boot0['diff']:+.4f}, 95% CI = [{boot0['ci_lo']:+.4f}, {boot0['ci_hi']:+.4f}]).*"
        )
    return "\n".join(out)


def build_table_transfer_extensions(store: R.Store):
    """Subject-wise k-fold CV, Fine-tuning recipes, Low-data regimes, Readout ablation, and Control source."""
    rows = store.rows()
    out = ["### Table II-B — Transfer Redesign: K-Fold CV, Fine-Tuning Recipes, Low-Data Regimes & Readout Ablation"]

    # 1. Readout ablation (hn vs last across seeds)
    hn_sc = [r for r in rows if r.get("run_id", "").startswith("sisfall_sc_hn_s")]
    la_sc = [r for r in rows if r.get("run_id", "").startswith("sisfall_sc_legacy_last_s")]
    pt_hn_17 = [r for r in rows if r.get("kind") == "pretrain" and r.get("readout") == "hn"]
    pt_la_17 = [r for r in rows if r.get("kind") == "pretrain" and r.get("readout") == "last"]
    unimib_bin = _eval_unimib_binary_fall(store)
    if hn_sc and la_sc:
        out.append("\n#### 1. BiGRU Readout Ablation (`hn` Concatenated Final States vs Legacy `last` Step)")
        if pt_hn_17 and pt_la_17:
            ub_hn_str = ""
            ub_la_str = ""
            if "hn" in unimib_bin and "last" in unimib_bin:
                ub_hn = unimib_bin["hn"]
                ub_la = unimib_bin["last"]
                ub_hn_str = f", Binary Fall-vs-ADL Test Acc = **{_fmt_ms(ub_hn['acc'], digits=2, pct=True)}** (F1 = {_fmt_ms(ub_hn['f1'])})"
                ub_la_str = f", Binary Fall-vs-ADL Test Acc = **{_fmt_ms(ub_la['acc'], digits=2, pct=True)}** (F1 = {_fmt_ms(ub_la['f1'])})"
            out.append(
                f"*Stage 1 UniMiB-SHAR Pre-Training ({len(pt_hn_17)} seeds): "
                f"Corrected `hn` 17-Class Val Acc = {_fmt_ms([r['val_acc'] for r in pt_hn_17], digits=2, pct=True)}, "
                f"17-Class Test Acc = **{_fmt_ms([r['test_acc'] for r in pt_hn_17], digits=2, pct=True)}**{ub_hn_str} vs. "
                f"Legacy `last` 17-Class Val Acc = {_fmt_ms([r['val_acc'] for r in pt_la_17], digits=2, pct=True)}, "
                f"17-Class Test Acc = **{_fmt_ms([r['test_acc'] for r in pt_la_17], digits=2, pct=True)}**{ub_la_str}.*"
            )
        out.append("| Readout | Condition | Seeds | Window F1 | Window Sens | Window AUPRC | Trial Acc (n=2) | Trial F1 (n=2) |")
        out.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for label, group in [
            ("Corrected `hn` (`[h_fwd, h_bwd]`)", hn_sc),
            ("Legacy `last` (`out[:, -1, :]`)", la_sc),
            ("Corrected `hn` (Pre-trained)", [r for r in rows if r.get("run_id", "").startswith("sisfall_pt_hn_s")]),
            ("Legacy `last` (Pre-trained)", [r for r in rows if r.get("run_id", "").startswith("sisfall_pt_legacy_last_s")]),
        ]:
            if group:
                out.append(
                    f"| {label.split('(')[0].strip()} | {label} | {len(group)} | "
                    f"{_fmt_ms([r['win_t05']['f1'] for r in group])} | "
                    f"{_fmt_ms([r['win_t05']['sensitivity'] for r in group])} | "
                    f"{_fmt_ms([r['auprc'] for r in group])} | "
                    f"{_fmt_ms([r['trial_t05_n2']['accuracy'] for r in group], digits=2, pct=True)} | "
                    f"{_fmt_ms([r['trial_t05_n2']['f1'] for r in group])} |"
                )
        # Paired (matched-seed) hn - last difference, from-scratch condition
        from scipy.stats import wilcoxon
        la_by = {r["seed"]: r for r in la_sc}
        pairs = [(r, la_by[r["seed"]]) for r in hn_sc if r["seed"] in la_by]
        if len(pairs) >= 3:
            for key, lab in (("f1", "Window F1"), ("accuracy", "Trial Acc (n=2)")):
                if key == "f1":
                    a = np.array([p[0]["win_t05"]["f1"] - p[1]["win_t05"]["f1"] for p in pairs])
                else:
                    a = np.array([p[0]["trial_t05_n2"]["accuracy"] - p[1]["trial_t05_n2"]["accuracy"] for p in pairs])
                try:
                    pv = wilcoxon(a).pvalue if np.any(a != 0) else 1.0
                except ValueError:
                    pv = float("nan")
                out.append(f"\n*Paired Δ(hn − last), scratch, {len(pairs)} matched seeds, {lab}: {a.mean():+.4f} ± {a.std(ddof=1):.4f} (Wilcoxon p = {pv:.3f}).*")

    # 2. Subject-wise 5-fold CV
    cv_pt = [r for r in rows if r.get("run_id", "").startswith("cv5_pt_f")]
    cv_sc = [r for r in rows if r.get("run_id", "").startswith("cv5_sc_f")]
    if cv_pt and cv_sc:
        out.append("\n#### 2. Stratified 5-Fold Subject-Independent Cross-Validation (38 Subjects)")
        out.append("| Condition | Folds | Window F1 | Window AUPRC | Trial Acc (n=2) | Trial F1 (n=2) | Trial Sens | Trial Spec |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, grp in [("Scratch (5-fold CV)", cv_sc), ("Pre-trained (5-fold CV)", cv_pt)]:
            out.append(
                f"| {name} | {len(grp)} | {_fmt_ms([r['win_t05']['f1'] for r in grp])} | "
                f"{_fmt_ms([r['auprc'] for r in grp])} | {_fmt_ms([r['trial_t05_n2']['accuracy'] for r in grp], digits=2, pct=True)} | {_fmt_ms([r['trial_t05_n2']['f1'] for r in grp])} | "
                f"{_fmt_ms([r['trial_t05_n2']['sensitivity'] for r in grp])} | "
                f"{_fmt_ms([r['trial_t05_n2']['specificity'] for r in grp])} |"
            )

    # 3. Fine-tuning recipes
    rec_rows = [r for r in rows if r.get("run_id", "").startswith("recipe_")]
    if rec_rows:
        out.append("\n#### 3. Fine-Tuning Recipe Comparison (Pre-trained UniMiB → SisFall)")
        out.append("| Recipe | Seeds | Window F1 | Window AUPRC | Trial Acc (n=2) | Trial F1 (n=2) | FA/hr |")
        out.append("|---|---:|---:|---:|---:|---:|---:|")
        for rec in C.RECIPES if hasattr(C, "RECIPES") else ["full", "freeze10", "frozen_cnn", "linear_probe", "lowlr_backbone"]:
            grp = [r for r in rec_rows if r.get("recipe") == rec]
            if rec == "full":   # identical to the main pre-trained transfer runs: reuse them (matched seeds)
                rec_seeds = {r["seed"] for r in rec_rows}
                grp = [r for r in rows if r.get("run_id", "").startswith("sisfall_pt_hn_s") and r["seed"] in rec_seeds]
            if grp:
                out.append(
                    f"| `{rec}` | {len(grp)} | {_fmt_ms([r['win_t05']['f1'] for r in grp])} | "
                    f"{_fmt_ms([r['auprc'] for r in grp])} | "
                    f"{_fmt_ms([r['trial_t05_n2']['accuracy'] for r in grp], digits=2, pct=True)} | "
                    f"{_fmt_ms([r['trial_t05_n2']['f1'] for r in grp])} | "
                    f"{_fmt_ms([r['trial_t05_n2']['fa_per_hour'] for r in grp], digits=2)} |"
                )

    # 4. Low-data regimes
    low_rows = [r for r in rows if r.get("run_id", "").startswith("lowdata_")]
    if low_rows:
        out.append("\n#### 4. Low-Data Regime Transfer (10%, 25%, 50% of SisFall Training Subjects)")
        out.append("| Training Subjects Fraction | Scratch Window F1 | Pre-trained Window F1 | Scratch Trial F1 | Pre-trained Trial F1 | Δ Trial F1 |")
        out.append("|---:|---:|---:|---:|---:|---:|")
        for frac in (0.10, 0.25, 0.50):
            sc_g = [r for r in low_rows if abs(r.get("frac", 0) - frac) < 1e-3 and not r.get("source")]
            pt_g = [r for r in low_rows if abs(r.get("frac", 0) - frac) < 1e-3 and r.get("source")]
            if sc_g and pt_g:
                d_tr = np.mean([r["trial_t05_n2"]["f1"] for r in pt_g]) - np.mean([r["trial_t05_n2"]["f1"] for r in sc_g])
                out.append(
                    f"| {int(frac*100)}% ({sc_g[0].get('n_train_subjects', '?')} subj) | "
                    f"{_fmt_ms([r['win_t05']['f1'] for r in sc_g])} | {_fmt_ms([r['win_t05']['f1'] for r in pt_g])} | "
                    f"{_fmt_ms([r['trial_t05_n2']['f1'] for r in sc_g])} | {_fmt_ms([r['trial_t05_n2']['f1'] for r in pt_g])} | "
                    f"{d_tr:+.4f} |"
                )
    return "\n".join(out)


# ------------------------------------------------------------------ Table III: Quantization
def build_table_quantization(store: R.Store):
    rows = store.rows()
    onnx_rows = [r for r in rows if r.get("kind") in ("onnx", "qat")]
    out = ["### Table III — Quantization & Graph Audit Benchmark (SisFall Test)"]
    if not onnx_rows:
        out.append("*(No ONNX/QAT evaluation runs found yet.)*")
    else:
        out.append("| Variant | File (KB) | INT8 Weight Share | Native GRU Op | Win F1 (0.5) | Win Sens | Win Spec | Win AUPRC | Trial Acc (n=2) | Trial F1 (n=2) | Trial Sens | Trial Spec |")
        out.append("|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in onnx_rows:
            name = r.get("variant") or f"QAT ({r.get('qat_scope')}, seed {r.get('seed')})"
            nat = "Yes (FP32 GRU)" if r.get("has_native_gru") or r.get("qat_scope") == "cnn_only" else "No (Quantized)"
            out.append(
                f"| {name} | {r.get('file_kb', 0):.1f} | {r.get('int8_weight_share', 0):.1%} | {nat} | "
                f"{r['win_t05']['f1']:.4f} | {r['win_t05']['sensitivity']:.4f} | {r['win_t05']['specificity']:.4f} | "
                f"{r['auprc']:.4f} | {r['trial_t05_n2']['accuracy']:.2%} | {r['trial_t05_n2']['f1']:.4f} | {r['trial_t05_n2']['sensitivity']:.4f} | "
                f"{r['trial_t05_n2']['specificity']:.4f} |"
            )
        for qscope, qlabel, nat_str in [
            ("cnn_only", "**QAT (`cnn_only`, Mean ± SD)**", "Yes (FP32 GRU)"),
            ("full_manual", "**QAT (`full_manual`, Mean ± SD)**", "No (Quantized)"),
        ]:
            qgrp = [r for r in onnx_rows if r.get("kind") == "qat" and r.get("qat_scope") == qscope]
            if len(qgrp) > 1:
                out.append(
                    f"| {qlabel} (n={len(qgrp)}) | {np.mean([r.get('file_kb', 0) for r in qgrp]):.1f} | "
                    f"{np.mean([r.get('int8_weight_share', 0) for r in qgrp]):.1%} | {nat_str} | "
                    f"{_fmt_ms([r['win_t05']['f1'] for r in qgrp])} | "
                    f"{_fmt_ms([r['win_t05']['sensitivity'] for r in qgrp])} | "
                    f"{_fmt_ms([r['win_t05']['specificity'] for r in qgrp])} | "
                    f"{_fmt_ms([r['auprc'] for r in qgrp])} | "
                    f"{_fmt_ms([r['trial_t05_n2']['accuracy'] for r in qgrp], digits=2, pct=True)} | "
                    f"{_fmt_ms([r['trial_t05_n2']['f1'] for r in qgrp])} | "
                    f"{_fmt_ms([r['trial_t05_n2']['sensitivity'] for r in qgrp])} | "
                    f"{_fmt_ms([r['trial_t05_n2']['specificity'] for r in qgrp])} |"
                )

    sens_p = os.path.join(store.out, "layer_sensitivity.json")
    if os.path.exists(sens_p):
        with open(sens_p, "r", encoding="utf-8") as f:
            sens = json.load(f)
        out.append("\n#### Table III-B — Per-Block Quantization Sensitivity (Single Block Quantized to INT8, Others FP32)")
        out.append(f"*FP32 Baseline Window F1 = {sens['fp32_baseline']['f1']:.4f}, AUPRC = {sens['fp32_baseline']['auprc']:.4f}*")
        out.append("| Architectural Block | Quantized Nodes | Block INT8 Share | Window F1 | ΔF1 vs FP32 | Window AUPRC | ΔAUPRC |")
        out.append("|---|---:|---:|---:|---:|---:|---:|")
        for bname, bm in sens["blocks"].items():
            out.append(
                f"| `{bname}` | {bm['n_nodes']} | {bm['int8_weight_share']:.1%} | "
                f"{bm['f1']:.4f} | {bm['delta_f1']:+.4f} | {bm['auprc']:.4f} | {bm['delta_auprc']:+.4f} |"
            )
    return "\n".join(out)


# ------------------------------------------------------------------ Table IV: Pi 4 Benchmark
def build_table_pi_benchmark(store: R.Store):
    pi_p = os.path.join(store.out, "pi_benchmark_results.json")
    if not os.path.exists(pi_p):
        pi_p = os.path.join(store.out, "pi4_benchmark_results.json")
    out = ["### Table IV — Raspberry Pi 4 Deployment Benchmark (Broadcom BCM2711, Cortex-A72)"]
    if not os.path.exists(pi_p):
        out.append("*(Copy `pi_benchmark_results.json` from the Raspberry Pi 4 into the output directory to populate Table IV.)*")
        return "\n".join(out)
    with open(pi_p, "r", encoding="utf-8") as f:
        d = json.load(f)
    tel = d.get("telemetry", {})
    out.append(
        f"*Hardware Telemetry: Clock = {tel.get('freq_mhz')} MHz | "
        f"`vcgencmd get_throttled` = `{tel.get('throttled_hex')}` | Start Temp = {tel.get('temp_c')}°C*"
    )
    out.append("| Variant | File (KB) | Weights (KB) | 1-Thread Mean ± Std (ms) | 1-Thread P95 / P99 (ms) | 4-Thread Mean ± Std (ms) | 4-Thread P95 / P99 (ms) | Host Agreement |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, b in d.get("benchmarks", {}).items():
        t1, t4 = b["threads_1"], b["threads_4"]
        agr = f"{b.get('host_decision_agreement', 1.0):.2%}" if "host_decision_agreement" in b else "—"
        out.append(
            f"| {name} | {b['file_kb']:.1f} | {b['weight_kb']:.1f} | "
            f"{t1['mean_ms']:.3f} ± {t1['std_ms']:.3f} | {t1['p95_ms']:.3f} / {t1['p99_ms']:.3f} | "
            f"{t4['mean_ms']:.3f} ± {t4['std_ms']:.3f} | {t4['p95_ms']:.3f} / {t4['p99_ms']:.3f} | {agr} |"
        )
    if "op_profiling_ms" in d:
        out.append("\n#### Table IV-B — Per-Operator Execution Time Breakdown (ms / inference, ORT Profiler)")
        out.append("| Variant | Top Operators (ms / inference) |")
        out.append("|---|---|")
        for name, prof in d["op_profiling_ms"].items():
            top_str = ", ".join(f"`{k}`: {v:.3f} ms" for k, v in list(prof.items())[:6])
            out.append(f"| {name} | {top_str} |")
    if "tflite_xnnpack" in d and d["tflite_xnnpack"]:
        out.append("\n#### Table IV-C — Cross-Runtime Comparison (ONNX Runtime vs TFLite XNNPACK)")
        out.append("| Runtime / Model | Mean ± Std (ms) | P95 (ms) |")
        out.append("|---|---:|---:|")
        for name, tf_res in d["tflite_xnnpack"].items():
            out.append(f"| {name} | {tf_res['mean_ms']:.3f} ± {tf_res['std_ms']:.3f} | {tf_res['p95_ms']:.3f} |")
    return "\n".join(out)


# ------------------------------------------------------------------ Table V: Baselines, Ablations & Scaling
def build_table_baselines_and_hardware(store: R.Store):
    rows = store.rows()
    out = ["### Table V — Architectural Baselines, Component Ablations, Size Scaling & Analytical Hardware Profile"]
    out.append("| Model / Ablation | Params | MACs | FP32 / INT8 Wt (KB) | Peak Act SRAM FP32/INT8 (KB) | Bytes Moved FP32/INT8 (KB) | STM32F407 168MHz Opt/Real (ms) | Window F1 | Window AUPRC | Trial F1 (n=2) | Trial Acc (n=2) |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    specs = [
        ("FallNet (Full, Proposed)", "fallnet", "sisfall_sc_hn_s"),
        ("FallNet-S (Scaled ~10.7K)", "fallnet_S", "sisfall_scale_fallnet_S_s"),
        ("FallNet-XS (Scaled ~5.2K)", "fallnet_XS", "sisfall_scale_fallnet_XS_s"),
        ("FallNet w/o SE Attention", "fallnet_no_se", "ablation_fallnet_no_se_s"),
        ("FallNet w/o BiGRU", "fallnet_no_gru", "ablation_fallnet_no_gru_s"),
        ("FallNet Standard-Conv (≤20K)", "fallnet_std_conv", "ablation_fallnet_std_conv_s"),
        ("FallNet Standard-Conv (Unscaled Ref)", "fallnet_std_conv_unscaled", None),
        ("BaselineCNN (Plain 1D-CNN)", "baseline_cnn", "sisfall_baseline_cnn_s"),
        ("CNN-BiLSTM (Duan-style ≤20K)", "cnn_lstm", "sisfall_cnn_lstm_s"),
    ]
    for label, mname, prefix in specs:
        hp = M.hardware_profile(M.build_model(mname))
        f4 = hp["mcu_projections"]["STM32F407 (Cortex-M4)"]
        grp = [r for r in rows if prefix and r.get("run_id", "").startswith(prefix)] if prefix else []
        wf1 = _fmt_ms([r["win_t05"]["f1"] for r in grp]) if grp else "*(ref only)*"
        wau = _fmt_ms([r["auprc"] for r in grp]) if grp else "—"
        tf1 = _fmt_ms([r["trial_t05_n2"]["f1"] for r in grp]) if grp else "—"
        tac = _fmt_ms([r["trial_t05_n2"]["accuracy"] for r in grp], digits=2, pct=True) if grp else "—"
        out.append(
            f"| {label} | {hp['params']:,} | {hp['macs']['total']:,} | "
            f"{hp['fp32_weight_kb']:.1f} / {hp['int8_ideal_weight_kb']:.1f} | "
            f"{hp['peak_activation_kb_fp32']:.1f} / {hp['peak_activation_kb_int8']:.1f} | "
            f"{hp['bytes_moved_kb_fp32']:.1f} / {hp['bytes_moved_kb_int8']:.1f} | "
            f"{f4['optimistic_ms']:.2f} / {f4['realistic_ms']:.2f} | {wf1} | {wau} | {tf1} | {tac} |"
        )

    for cl_label, cl_prefix in [
        ("Random Forest (36 Engineered Features)", "classical_rf_s"),
        ("Peak-|a| Threshold Detector", "classical_threshold_s"),
    ]:
        grp = [r for r in rows if r.get("run_id", "").startswith(cl_prefix)]
        if grp:
            out.append(
                f"| {cl_label} | — | — | — | — | — | — | "
                f"{_fmt_ms([r['win_t05']['f1'] for r in grp])} | "
                f"{_fmt_ms([r['auprc'] for r in grp])} | "
                f"{_fmt_ms([r['trial_t05_n2']['f1'] for r in grp])} | "
                f"{_fmt_ms([r['trial_t05_n2']['accuracy'] for r in grp], digits=2, pct=True)} |"
            )
    return "\n".join(out)


# ------------------------------------------------------------------ Table VI: Consecutive Window Sweep
def build_table_consecutive(store: R.Store, run_id: str = "sisfall_pt_hn_s0"):
    rows = store.rows()
    target_runs = [r for r in rows if r.get("run_id") in (
        "sisfall_pt_hn_s0", "sisfall_sc_hn_s0", "sisfall_baseline_cnn_s0",
        "onnx_manual_fp32", "onnx_manual_int8_qop", "onnx_manual_int8dr",
        "qat_cnn_only_s0", "qat_full_manual_s0",
    )]
    if not target_runs and store.done(run_id):
        d, te = R.load_run(store, run_id)
        p_te = d["p_test"]
        out = [f"### Table VI — Window Aggregation Sensitivity (`{run_id}`)"]
        out.append("| Threshold Rule | n_consec | Accuracy | F1 | Sensitivity | Specificity | Precision | FA / hr |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for tag, thr in [("Fixed 0.5", 0.5), ("Val F1-optimal", E.pick_threshold(d["y_val"], d["p_val"], "f1"))]:
            pred = (p_te >= thr).astype(int)
            for n in (1, 2, 3):
                tt = E.trial_table(te.trial, te.subject, te.activity, te.widx, te.y, pred, n=n)
                m = E.trial_metrics(tt)
                fa = E.false_alarms_per_hour(tt, te.trial_seconds)
                out.append(f"| {tag} | {n} | {m['accuracy']:.2%} | {m['f1']:.4f} | {m['sensitivity']:.4f} | {m['specificity']:.4f} | {m['precision']:.4f} | {fa:.2f} |")
        return "\n".join(out)

    out = ["### Table VI — Consecutive-Window Aggregation Sensitivity (n ∈ {1, 2, 3}, N = 788 Trials)"]
    out.append("| Model / Variant | n_consec | Acc (0.5) | F1 (0.5) | Sens (0.5) | Spec (0.5) | FA/hr (0.5) | F1 (Val-Opt) | FA/hr (Val-Opt) |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in target_runs:
        rid = r.get("variant") or r.get("run_id")
        for n in (1, 2, 3):
            m05 = r[f"trial_t05_n{n}"]
            mop = r[f"trial_topt_n{n}"]
            out.append(
                f"| `{rid}` | {n} | {m05['accuracy']:.2%} | {m05['f1']:.4f} | "
                f"{m05['sensitivity']:.4f} | {m05['specificity']:.4f} | {m05['fa_per_hour']:.2f} | "
                f"{mop['f1']:.4f} | {mop['fa_per_hour']:.2f} |"
            )
    return "\n".join(out)


# ------------------------------------------------------------------ Table VII: KFall, Cohorts, Per-ADL & Robustness
def build_table_kfall_and_diagnostics(store: R.Store):
    rows = store.rows()
    out = ["### Table VII — Cross-Dataset (KFall Control Source), Cohort, Per-ADL Error & Robustness Analysis"]

    # 1. KFall in-domain & KFall -> SisFall transfer
    kf_sc = [r for r in rows if r.get("run_id", "").startswith("kfall_sc_hn_s")]
    kf2sf = [r for r in rows if r.get("run_id", "").startswith("sisfall_from_kfall_s")]
    zs_rows = [r for r in rows if r.get("kind") == "zero_shot"]
    zs_sf2kf = [r for r in zs_rows if r.get("run_id", "").startswith("zs_sisfall_to_kfall")]
    zs_kf2sf = [r for r in zs_rows if r.get("run_id", "").startswith("zs_kfall_to_sisfall")]
    if kf_sc or kf2sf or zs_rows:
        out.append("\n#### 1. KFall In-Domain & Waist-to-Waist Control-Source Transfer (KFall → SisFall)")
        out.append("| Experiment | Seeds | Window F1 | Window AUPRC | Trial Acc (n=2) | Trial F1 (n=2) | Trial Sens | Trial Spec |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for label, grp in [
            ("KFall In-Domain (Scratch)", kf_sc),
            ("SisFall Fine-Tuned from KFall (Waist Control Source)", kf2sf),
            ("Zero-Shot (SisFall → KFall)", zs_sf2kf),
            ("Zero-Shot (KFall → SisFall)", zs_kf2sf),
            ("Zero-Shot Cross-Dataset (Pooled)", zs_rows),
        ]:
            if grp:
                out.append(
                    f"| {label} | {len(grp)} | {_fmt_ms([r['win_t05']['f1'] for r in grp])} | "
                    f"{_fmt_ms([r['auprc'] for r in grp])} | {_fmt_ms([r['trial_t05_n2']['accuracy'] for r in grp], digits=2, pct=True)} | {_fmt_ms([r['trial_t05_n2']['f1'] for r in grp])} | "
                    f"{_fmt_ms([r['trial_t05_n2']['sensitivity'] for r in grp])} | "
                    f"{_fmt_ms([r['trial_t05_n2']['specificity'] for r in grp])} |"
                )

    # 2. Young vs Elderly + Per-ADL False Positives on Seed 0
    if store.done("sisfall_pt_hn_s0"):
        d, te = R.load_run(store, "sisfall_pt_hn_s0")
        tt = E.trial_table(te.trial, te.subject, te.activity, te.widx, te.y, (d["p_test"] >= 0.5).astype(int), n=2)
        cohorts = E.per_cohort_metrics(tt)
        if cohorts:
            out.append("\n#### 2. SisFall Demographic Cohort Performance (Young `SA` vs Elderly `SE`, Trial n=2)")
            out.append("*SisFall elderly participants performed ADLs only (no fall trials): sensitivity / F1 / precision are undefined (n/a) and only specificity is reported for them.*")
            out.append("| Cohort | Trials (falls) | Accuracy | F1 | Sensitivity | Specificity | Precision |")
            out.append("|---|---:|---:|---:|---:|---:|---:|")
            _f = lambda v: "n/a" if v != v else f"{v:.4f}"
            for cname, cm in cohorts.items():
                out.append(f"| {cname.capitalize()} | {cm['n_trials']} ({cm['n_fall_trials']}) | {cm['accuracy']:.2%} | {_f(cm['f1'])} | {_f(cm['sensitivity'])} | {cm['specificity']:.4f} | {_f(cm['precision'])} |")

        fp_df = E.per_activity_false_positive_rate(tt)
        fp_nonzero = fp_df[fp_df["fp"] > 0]
        out.append("\n#### 3. Per-ADL False-Positive Breakdown (Test Set ADL Activities D01–D19)")
        if len(fp_nonzero) == 0:
            out.append("*Zero false-positive trials across all ADL categories at n=2.*")
        else:
            out.append("| ADL Code | False Alarms (Trials) | Total Trials | FP Rate |")
            out.append("|---|---:|---:|---:|")
            for act_code, r in fp_nonzero.iterrows():
                out.append(f"| `{act_code}` | {int(r['fp'])} | {int(r['n'])} | {r['fp_rate']:.1%} |")

    # 3. Robustness sweep
    rob_p = os.path.join(store.out, "robustness.json")
    if os.path.exists(rob_p):
        with open(rob_p, "r", encoding="utf-8") as f:
            rob = json.load(f)
        out.append("\n#### 4. Sensor Noise & 3D Placement Rotation Robustness (SisFall Test)")
        out.append("| Perturbation | Level | Window F1 | Window AUPRC | Trial F1 (n=2) | Trial Sens | Trial Spec |")
        out.append("|---|---|---:|---:|---:|---:|---:|")
        for k, v in rob.get("noise_sweep", {}).items():
            w, t = v["window"], v["trial_n2"]
            out.append(f"| Additive Gaussian Noise | {k} | {w['f1']:.4f} | {w['auprc']:.4f} | {t['f1']:.4f} | {t['sensitivity']:.4f} | {t['specificity']:.4f} |")
        for k, v in rob.get("rotation_sweep", {}).items():
            w, t = v["window"], v["trial_n2"]
            out.append(f"| 3D Sensor Axis Rotation | {k} | {w['f1']:.4f} | {w['auprc']:.4f} | {t['f1']:.4f} | {t['sensitivity']:.4f} | {t['specificity']:.4f} |")
    return "\n".join(out)


def generate_figures(store: R.Store, fig_dir: str):
    """Generate ROC/PR curves and robustness plots from saved run artefacts."""
    import matplotlib.pyplot as plt
    os.makedirs(fig_dir, exist_ok=True)
    if store.done("sisfall_pt_hn_s0") and store.done("sisfall_sc_hn_s0"):
        d_pt, te = R.load_run(store, "sisfall_pt_hn_s0")
        d_sc, _ = R.load_run(store, "sisfall_sc_hn_s0")
        c_pt = E.roc_pr_curves(te.y, d_pt["p_test"])
        c_sc = E.roc_pr_curves(te.y, d_sc["p_test"])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        ax1.plot(c_pt["fpr"], c_pt["tpr"], label="Pre-trained (UniMiB)", lw=2)
        ax1.plot(c_sc["fpr"], c_sc["tpr"], label="From Scratch", lw=2, ls="--")
        ax1.plot([0, 1], [0, 1], "k:", alpha=0.4)
        ax1.set_xlabel("False Positive Rate"); ax1.set_ylabel("True Positive Rate (Sensitivity)")
        ax1.set_title("Window-Level ROC Curve"); ax1.legend(); ax1.grid(alpha=0.3)

        ax2.plot(c_pt["recall"], c_pt["precision"], label="Pre-trained (UniMiB)", lw=2)
        ax2.plot(c_sc["recall"], c_sc["precision"], label="From Scratch", lw=2, ls="--")
        ax2.set_xlabel("Recall (Sensitivity)"); ax2.set_ylabel("Precision")
        ax2.set_title("Window-Level Precision-Recall Curve"); ax2.legend(); ax2.grid(alpha=0.3)
        plt.tight_layout()
        for fname in ("fig_roc_pr.png", "fig_roc_pr.pdf", "figure_roc_pr_curves.png"):
            plt.savefig(os.path.join(fig_dir, fname), dpi=300)
        plt.close(fig)
        print(f"Saved ROC/PR curves to {fig_dir} (PNG & PDF @ 300 DPI)")


def export_markdown_tables_to_csv(md_text: str, out_dir: str):
    """Parse markdown tables and save each as an individual clean CSV."""
    import re
    os.makedirs(out_dir, exist_ok=True)
    sections = re.split(r'\n(?=#{2,4}\s+)', md_text)
    table_idx = 0
    for sec in sections:
        lines = [line.strip() for line in sec.strip().split("\n") if line.strip()]
        title = "table"
        for line in lines:
            if line.startswith("#"):
                clean = re.sub(r'[^a-zA-Z0-9_-]+', '_', line.strip('#').strip().lower()).strip('_')
                if clean:
                    title = clean[:50]
                break
        tbl_lines = [l for l in lines if l.startswith("|") and l.endswith("|")]
        if len(tbl_lines) >= 3 and "---" in tbl_lines[1]:
            header = [c.strip() for c in tbl_lines[0].strip("|").split("|")]
            rows = []
            for row_line in tbl_lines[2:]:
                cells = [c.strip() for c in row_line.strip("|").split("|")]
                cells = [re.sub(r'[*`]', '', c) for c in cells]
                if len(cells) == len(header):
                    rows.append(cells)
            if rows:
                table_idx += 1
                df = pd.DataFrame(rows, columns=[re.sub(r'[*`]', '', h) for h in header])
                csv_path = os.path.join(out_dir, f"{table_idx:02d}_{title}.csv")
                df.to_csv(csv_path, index=False, encoding="utf-8")


# ------------------------------------------------------------------ Table VIII: comparison with Duan et al.
DUAN = dict(name="CNN-LSTM (Duan et al.)", device="ESP32-S3", size_kb=96.9, latency_ms=113.6,
            acc_kfall=99.3, acc_sisfall=98.3)


def build_table_duan_comparison(store: R.Store):
    rows = store.rows()
    out = ["### Table VIII — Comparison with the Published CNN-LSTM of Duan et al. (ESP32-S3)"]
    out.append("*Duan et al. figures are quoted from the literature (their own protocol); FallNet numbers are subject-independent trial-level accuracy (n=2 consecutive windows, threshold 0.5) on KFall and SisFall and window-level binary Fall-vs-ADL accuracy on UniMiB-SHAR, mean ± SD over seeds. Protocols differ, so this is an indicative, not like-for-like, comparison; the re-implemented CNN-BiLSTM trained under our identical protocol appears in Table V.*")
    out.append("| Model | Target MCU | Model size (KB) | Latency (ms) | UniMiB Fall Acc (%) | KFall Acc (%) | SisFall Acc (%) |")
    out.append("|---|---|---:|---:|---:|---:|---:|")
    out.append(f"| {DUAN['name']} (reported) | {DUAN['device']} | {DUAN['size_kb']} | {DUAN['latency_ms']} | "
               f"— | {DUAN['acc_kfall']}% | {DUAN['acc_sisfall']}% |")

    def acc(prefix):
        g = [r for r in rows if r.get("run_id", "").startswith(prefix)]
        return _fmt_ms([r["trial_t05_n2"]["accuracy"] for r in g], digits=2, pct=True) if g else "—", len(g)

    hp = M.hardware_profile(M.build_model("fallnet"))
    stm = hp["mcu_projections"]["STM32F407 (Cortex-M4)"]
    esp = hp["mcu_projections"]["ESP32-S3 (Xtensa LX7)"]
    hp_cl = M.hardware_profile(M.build_model("cnn_lstm"))
    stm_cl = hp_cl["mcu_projections"]["STM32F407 (Cortex-M4)"]
    esp_cl = hp_cl["mcu_projections"]["ESP32-S3 (Xtensa LX7)"]

    unimib_bin = _eval_unimib_binary_fall(store)
    ub_acc = _fmt_ms(unimib_bin["hn"]["acc"], digits=2, pct=True) if "hn" in unimib_bin else "—"

    kf, nk = acc("kfall_sc_hn_s")
    sf, ns = acc("sisfall_sc_hn_s")
    sfp, nsp = acc("sisfall_pt_hn_s")
    sffz, nsfz = acc("recipe_freeze10_s")
    sfkf, nskf = acc("sisfall_from_kfall_s")
    sfqat, nsqat = acc("qat_full_manual_s")
    zskf, nzskf = acc("zs_sisfall_to_kfall_s")
    zssf, nzssf = acc("zs_kfall_to_sisfall_s")
    cl, ncl = acc("sisfall_cnn_lstm_s")

    sz_fp32 = f"{hp['fp32_weight_kb']:.1f} (FP32) / {hp['int8_ideal_weight_kb']:.1f} (INT8 wt)"
    sz_qat = f"{hp['int8_ideal_weight_kb']:.1f} (INT8 wt, 85.9% INT8)"
    sz_cl = f"{hp_cl['fp32_weight_kb']:.1f} (FP32) / {hp_cl['int8_ideal_weight_kb']:.1f} (INT8 wt)"
    lat = f"{stm['realistic_ms']:.1f} (STM32F407) / {esp['realistic_ms']:.1f} (ESP32-S3)"
    lat_cl = f"{stm_cl['realistic_ms']:.1f} (STM32F407) / {esp_cl['realistic_ms']:.1f} (ESP32-S3)"

    out.append(f"| FallNet, scratch ({ns} seeds) | analytical STM32F407 / ESP32-S3 | {sz_fp32} | {lat} | {ub_acc} | {kf} (n={nk}) | {sf} |")
    out.append(f"| FallNet, UniMiB pre-trained (`full`, {nsp} seeds) | analytical STM32F407 / ESP32-S3 | {sz_fp32} | {lat} | {ub_acc} (source) | {zskf} (zero-shot) | {sfp} |")
    if nsfz:
        out.append(f"| FallNet, UniMiB pre-trained (`freeze10`, {nsfz} seeds) | analytical STM32F407 / ESP32-S3 | {sz_fp32} | {lat} | {ub_acc} (source) | — (SisFall recipe) | {sffz} |")
    if nskf:
        out.append(f"| FallNet, KFall waist pre-trained ({nskf} seeds) | analytical STM32F407 / ESP32-S3 | {sz_fp32} | {lat} | — | {kf} (source) | {sfkf} |")
    if nsqat:
        out.append(f"| FallNet, INT8 QAT (`full_manual`, {nsqat} seeds) | analytical STM32F407 / ESP32-S3 | {sz_qat} | {lat} | — | — (SisFall QAT) | {sfqat} |")
    if nzskf and nzssf:
        out.append(f"| FallNet, Zero-Shot Cross-Dataset ({nzskf} seeds) | analytical STM32F407 / ESP32-S3 | {sz_fp32} | {lat} | — | {zskf} (SisFall→KFall) | {zssf} (KFall→SisFall) |")
    out.append(f"| CNN-BiLSTM re-implemented, same protocol ({ncl} seeds) | analytical STM32F407 / ESP32-S3 | {sz_cl} | {lat_cl} | — | — | {cl} |")
    return "\n".join(out)


def build_all_markdown(store: R.Store) -> str:
    sections = [
        "# Generated Manuscript & Supplementary Tables (Single-Source Report)\n",
        build_table_transfer(store, readout="hn"),
        build_table_transfer_extensions(store),
        build_table_quantization(store),
        build_table_pi_benchmark(store),
        build_table_baselines_and_hardware(store),
        build_table_consecutive(store),
        build_table_kfall_and_diagnostics(store),
        build_table_duan_comparison(store),
    ]
    return "\n\n---\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Generate all manuscript tables from saved runs")
    parser.add_argument("--out_dir", "--results_dir", dest="out_dir", default=C.OUT_DIR,
                        help="Path to results/fallnet_out directory")
    parser.add_argument("--write_md", nargs="?", const="docs/manuscript_v2/generated_tables.md", default=None,
                        help="Optional markdown file to write full report (default if passed without value: docs/manuscript_v2/generated_tables.md)")
    parser.add_argument("--plots", action="store_true", help="Generate ROC/PR figures")
    args = parser.parse_args()

    store = R.Store(args.out_dir)
    md = build_all_markdown(store)
    print(md)

    tables_dir = os.path.join(args.out_dir, "tables_and_figures")
    os.makedirs(tables_dir, exist_ok=True)
    all_tables_md = os.path.join(tables_dir, "all_tables.md")
    with open(all_tables_md, "w", encoding="utf-8") as f:
        f.write(md)
    print(f"\nSaved all markdown tables to: {all_tables_md}")
    export_markdown_tables_to_csv(md, tables_dir)
    print(f"Exported individual table CSVs to: {tables_dir}")

    if args.write_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.write_md)), exist_ok=True)
        with open(args.write_md, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"Saved copy of markdown report to: {args.write_md}")
    if args.plots:
        generate_figures(store, os.path.join(args.out_dir, "figures"))


if __name__ == "__main__":
    main()
