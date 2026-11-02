"""CPU-friendly training-recipe sweep (EMA, rotation augmentation, focal alpha) on cached SisFall windows.

Configurations are compared on the *validation* split (AUPRC / trial F1) so that the recipe adopted for
the final pipeline is never selected on the test subjects; test metrics are printed for information only.

  python -m experiments.quick_ablate --cache results/sisfall_windows.npz --seeds 0 1 --epochs 40
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CONFIGS = {
    "base":       dict(),
    "ema":        dict(ema_decay=0.998),
    "rot15":      dict(rot_deg=15.0),
    "alpha50":    dict(focal_alpha=0.5),
    "ema+rot":    dict(ema_decay=0.998, rot_deg=15.0),
    "ema+rot+a5": dict(ema_decay=0.998, rot_deg=15.0, focal_alpha=0.5),
}


def _job(args):
    name, seed, cache, epochs, out_dir, threads, model_name = args
    import torch
    torch.set_num_threads(threads)
    from fallnet import config as C, data as D, runner as R, evaluate as E, train as T
    sf = D.Windows.load(cache)
    split = dict(train=C.TRAIN_SUBJECTS, val=C.VAL_SUBJECTS, test=C.TEST_SUBJECTS)
    store = R.Store(out_dir)
    cfg = dict(epochs=epochs, patience=15, **CONFIGS[name])
    rid = f"qa_{model_name}_{name}_s{seed}"
    t0 = time.time()
    row = R.finetune_run(store, sf, split, run_id=rid, seed=seed, model_name=model_name, cfg=cfg,
                         device=torch.device("cpu"))
    if row is None:
        row = next(r for r in store.rows() if r.get("run_id") == rid)
    d, te = R.load_run(store, rid)
    va = sf.select_subjects(C.VAL_SUBJECTS)
    pv = (d["p_val"] >= 0.5).astype(int)
    tt = E.trial_table(va.trial, va.subject, va.activity, va.widx, va.y, pv, 2)
    vt = E.trial_metrics(tt)
    return dict(cfg=name, seed=seed, val_auprc=row["val_auprc"], val_trial_f1=vt["f1"],
                val_trial_acc=vt["accuracy"], test_auprc=row["auprc"], test_win_f1=row["win_t05"]["f1"],
                test_trial_f1=row["trial_t05_n2"]["f1"], test_trial_acc=row["trial_t05_n2"]["accuracy"],
                test_fa=row["trial_t05_n2"]["fa_per_hour"], best_epoch=row["best_epoch"],
                seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="results/sisfall_windows.npz")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--model", default="fallnet")
    ap.add_argument("--out_dir", default="results_local/quick")
    ap.add_argument("--out_json", default="results_local/quick_ablate.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out_json), exist_ok=True)
    jobs = [(c, s, a.cache, a.epochs, a.out_dir, a.threads, a.model) for c in a.configs for s in a.seeds]
    with mp.get_context("spawn").Pool(a.procs) as pool:
        res = []
        for r in pool.imap_unordered(_job, jobs):
            print(json.dumps(r), flush=True)
            res.append(r)
    with open(a.out_json, "w") as f:
        json.dump(res, f, indent=1)
    import numpy as np
    print("\nconfig | val_auprc | val_trialF1 | test_auprc | test_winF1 | test_trialF1 | test_trialAcc | FA/hr")
    for c in a.configs:
        g = [r for r in res if r["cfg"] == c]
        m = lambda k: np.mean([r[k] for r in g])
        print(f"{c:<11}| {m('val_auprc'):.4f} | {m('val_trial_f1'):.4f} | {m('test_auprc'):.4f} | "
              f"{m('test_win_f1'):.4f} | {m('test_trial_f1'):.4f} | {m('test_trial_acc'):.4f} | {m('test_fa'):.2f}")


if __name__ == "__main__":
    main()

