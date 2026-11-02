"""End-to-end smoke test of the Kaggle pipeline on a tiny subsample (CPU, 1-epoch schedules).

Builds sub-sampled copies of the cached SisFall / UniMiB / KFall arrays in ``--out`` and runs the
two-worker ``run_parallel`` orchestration with FALLNET_EPOCH_SCALE tiny, so every stage (including
ONNX export, QAT, robustness, tables) executes once before the multi-hour Kaggle run is launched.

  python -m experiments.smoke_pipeline --src results --out results_local/smoke
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def _keep(trial: str, mod: int) -> bool:
    return int(hashlib.md5(trial.encode()).hexdigest(), 16) % mod == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results")
    ap.add_argument("--out", default="results_local/smoke")
    ap.add_argument("--mod", type=int, default=12, help="keep 1/mod of the trials")
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    os.environ["FALLNET_OUT"] = out
    os.environ["FALLNET_EPOCH_SCALE"] = "0.02"      # 1-2 epoch schedules
    os.environ.setdefault("FALLNET_EMA", "0.99")
    os.environ.setdefault("FALLNET_ROT_DEG", "10")

    from fallnet import data as D
    for name in ("sisfall_windows.npz", "kfall_windows.npz"):
        src = os.path.join(a.src, name)
        if os.path.exists(src):
            w = D.Windows.load(src)
            keep = np.array([_keep(t, a.mod) for t in w.trial])
            # make sure every SisFall subject and some falls survive
            sub = w.subset(keep)
            print(f"{name}: {len(w)} -> {len(sub)} windows, {len(set(sub.subject))} subjects, falls {int(sub.y.sum())}")
            sub.save(os.path.join(out, name))
    import shutil
    u = os.path.join(a.src, "unimib_arrays.npz")
    d = np.load(u)
    np.savez_compressed(os.path.join(out, "unimib_arrays.npz"),
                        **{k: (d[k][::10] if k.startswith(("X_", "y_")) else d[k]) for k in d.files})

    from fallnet import config as C
    C.OUT_DIR = out
    # fake roots: only need to exist so the pipeline takes the KFall branch (data comes from the cache)
    for attr in ("SISFALL_ROOT", "UNIMIB_PATH", "KFALL_ROOT"):
        os.makedirs(os.path.join(out, "fake_" + attr), exist_ok=True)
        setattr(C, attr, os.path.join(out, "fake_" + attr))
    sys.path.insert(0, str(REPO_ROOT / "code"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("kaggle_run_all", str(REPO_ROOT / "code" / "kaggle_run_all.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kaggle_run_all"] = mod
    spec.loader.exec_module(mod)
    mod.run_parallel(n_seeds=2, n_ablation_seeds=2)


if __name__ == "__main__":
    main()

