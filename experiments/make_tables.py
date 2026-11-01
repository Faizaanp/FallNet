"""Table generation script: produces manuscript tables and LaTeX/Markdown from run artifacts.

Reads:
  - <out>/summary.jsonl (from fallnet.runner)
  - <out>/runs/*.npz (saved per-window probabilities)
  - pi benchmark results (json)

Outputs:
  - Table II (Transfer Learning Ablation: window vs trial, Wilcoxon p-values, TOST equivalence)
  - Table III (Quantization Benchmark: FP32, legacy INT8, true manual INT8, INT8-DR, QAT)
  - Table IV (Raspberry Pi 4 Deployment Benchmark: 1500MHz vs 1800MHz, 1 vs 4 threads)
  - Table V (Ablations & Baselines: FallNet vs BaselineCNN vs Scaled XS/S)
  - Table VI (Consecutive-Window Aggregation Sweep: n=1, 2, 3)
  - Table VII (Cross-Dataset Evaluation: SisFall vs KFall)
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from fallnet import config as C
from fallnet import evaluate as E
from fallnet import runner as R


def format_ms(mean, std, digits=3):
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def build_table_transfer(store: R.Store, readout="hn"):
    """Table II: Pre-train vs Scratch across random seeds on SisFall."""
    rows = store.rows()
    pt_runs = [r for r in rows if r.get("kind") == "finetune" and r.get("source") and r.get("readout") == readout and r.get("frac", 1.0) == 1.0]
    sc_runs = [r for r in rows if r.get("kind") == "finetune" and not r.get("source") and r.get("readout") == readout and r.get("frac", 1.0) == 1.0]

    seeds = sorted(set(r["seed"] for r in pt_runs) & set(r["seed"] for r in sc_runs))
    if not seeds:
        return "No paired pre-train and scratch runs found."

    pt_by_s = {r["seed"]: r for r in pt_runs}
    sc_by_s = {r["seed"]: r for r in sc_runs}

    metrics_list = ["accuracy", "f1", "sensitivity", "specificity", "precision"]
    out = []
    out.append(f"### Table II: Transfer Learning Ablation (SisFall Test, n = {len(seeds)} seeds, readout={readout})\n")
    out.append("#### Window-Level (threshold = 0.5)")
    out.append("| Condition | " + " | ".join(m.capitalize() for m in metrics_list) + " |")
    out.append("|---| " + " | ".join(["---:"] * len(metrics_list)) + " |")

    for level, prefix in [("Window", "win_t05"), ("Trial (n=2)", "trial_t05_n2")]:
        sc_vals = {m: [sc_by_s[s][prefix][m] for s in seeds] for m in metrics_list}
        pt_vals = {m: [pt_by_s[s][prefix][m] for s in seeds] for m in metrics_list}

        row_sc = [f"{np.mean(sc_vals[m]):.4f} ± {np.std(sc_vals[m], ddof=1):.4f}" for m in metrics_list]
        row_pt = [f"{np.mean(pt_vals[m]):.4f} ± {np.std(pt_vals[m], ddof=1):.4f}" for m in metrics_list]

        deltas = {m: np.array(pt_vals[m]) - np.array(sc_vals[m]) for m in metrics_list}
        row_delta = [f"{np.mean(deltas[m]):+.4f} ± {np.std(deltas[m], ddof=1):.4f}" for m in metrics_list]
        row_p = [f"{E.wilcoxon_report(pt_vals[m], sc_vals[m])['p']:.3f}" for m in metrics_list]

        if level == "Trial (n=2)":
            out.append(f"\n#### Trial-Level (≥2 consecutive windows, Duan protocol)")
            out.append("| Condition | " + " | ".join(m.capitalize() for m in metrics_list) + " |")
            out.append("|---| " + " | ".join(["---:"] * len(metrics_list)) + " |")

        out.append(f"| Scratch (No pre-train) | " + " | ".join(row_sc) + " |")
        out.append(f"| Pre-trained (UniMiB)   | " + " | ".join(row_pt) + " |")
        out.append(f"| **Δ (pretrain - scratch)** | " + " | ".join(row_delta) + " |")
        out.append(f"| p-value (Wilcoxon)      | " + " | ".join(row_p) + " |")

        # Add TOST for F1
        tost_res = E.tost_paired(deltas["f1"], margin=C.EQUIVALENCE_MARGIN_F1)
        out.append(f"\n*TOST Equivalence (margin ±{C.EQUIVALENCE_MARGIN_F1}) for {level} F1: p_tost={tost_res['p_tost']:.4f}, 90% CI=[{tost_res['ci_lo']:+.4f}, {tost_res['ci_hi']:+.4f}], Equivalent={tost_res['equivalent']}*")

    return "\n".join(out)


def build_table_consecutive(store: R.Store, run_id: str):
    """Table VI: Consecutive-window sensitivity sweep (n=1, 2, 3) on saved run."""
    if not store.done(run_id):
        return f"Run {run_id} not found."
    d, te = R.load_run(store, run_id)
    p_te = d["p_test"]

    out = [f"### Table: Window Aggregation Sensitivity for {run_id}"]
    out.append("| Threshold Rule | n_consec | Accuracy | F1 | Sensitivity | Specificity | Precision | FA / hr |")
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    for tag, thr in [("Fixed 0.5", 0.5), ("Val F1-optimal", E.pick_threshold(d["y_val"], d["p_val"], "f1"))]:
        pred = (p_te >= thr).astype(int)
        for n in [1, 2, 3]:
            tt = E.trial_table(te.trial, te.subject, te.activity, te.widx, te.y, pred, n=n)
            m = E.trial_metrics(tt)
            fa = E.false_alarms_per_hour(tt, te.trial_seconds)
            out.append(f"| {tag} | {n} | {m['accuracy']:.2%} | {m['f1']:.4f} | {m['sensitivity']:.4f} | {m['specificity']:.4f} | {m['precision']:.4f} | {fa:.2f} |")

    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description="Generate manuscript tables from runs")
    parser.add_argument("--out_dir", default=C.OUT_DIR, help="Path to output directory")
    args = parser.parse_args()

    store = R.Store(args.out_dir)
    print("Store summary rows:", len(store.rows()))
    t2 = build_table_transfer(store)
    print(t2)


if __name__ == "__main__":
    main()
