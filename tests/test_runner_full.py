import os, sys, tempfile, json
import numpy as np
import torch

from fallnet import config as C
from fallnet import data as D
from fallnet import evaluate as E
from fallnet import models as M
from fallnet import runner as R

def test_runner_full():
    with tempfile.TemporaryDirectory() as td:
        store = R.Store(td)
        assert store.rows() == []
        
        # 1. Test mock Windows
        N = 64
        X = np.random.randn(N, 80, 4).astype(np.float32)
        y = np.array([0, 1] * (N // 2), dtype=int)
        trial = np.array([f"T{i%8}" for i in range(N)])
        subject = np.array([f"SA{((i//2)%4) + 1:02d}" for i in range(N)])
        activity = np.array([f"D0{i%2 + 1}" for i in range(N)])
        widx = np.arange(N)
        ts = {f"T{i}": 10.0 for i in range(8)}
        win = D.Windows(X, y, trial, subject, activity, widx, ts)
        
        split = {
            "train": ["SA01", "SA02"],
            "val": ["SA03"],
            "test": ["SA04"],
        }
        
        # 2. Test pretrain_source with mock UniMiB
        uni = {
            "X_train": np.random.randn(32, 80, 4).astype(np.float32),
            "y_train": np.random.randint(0, 17, 32),
            "X_val": np.random.randn(16, 80, 4).astype(np.float32),
            "y_val": np.random.randint(0, 17, 16),
            "X_test": np.random.randn(16, 80, 4).astype(np.float32),
            "y_test": np.random.randint(0, 17, 16),
        }
        src_name = R.pretrain_source(
            store, uni, seed=0, readout="hn", model_name="fallnet",
            cfg=dict(epochs=1, lr=1e-3, patience=1, batch_size=16, weight_decay=1e-4),
            verbose=False
        )
        assert store.ckpt_path(src_name)
        
        # 3. Test finetune_run with pretrain source
        row_pt = R.finetune_run(
            store, win, split, run_id="sisfall_pt_hn_s0", seed=0, source=src_name,
            cfg=dict(epochs=1, lr=1e-3, patience=1, batch_size=16, weight_decay=1e-4),
            save_model=True
        )
        assert store.done("sisfall_pt_hn_s0")
        
        # 4. Test finetune_run from scratch
        row_sc = R.finetune_run(
            store, win, split, run_id="sisfall_sc_hn_s0", seed=0,
            cfg=dict(epochs=1, lr=1e-3, patience=1, batch_size=16, weight_decay=1e-4)
        )
        assert store.done("sisfall_sc_hn_s0")
        
        # 5. Test load_run
        d, te = R.load_run(store, "sisfall_pt_hn_s0")
        assert len(d["p_test"]) == len(te.y)
        assert len(te.trial_seconds) > 0
        
        # 6. Test classical_run
        row_th = R.classical_run(store, win, split, run_id="classical_th_s0", kind="threshold")
        row_rf = R.classical_run(store, win, split, run_id="classical_rf_s0", kind="rf")
        assert store.done("classical_th_s0")
        assert store.done("classical_rf_s0")
        
        # 7. Test zero_shot_run
        row_zs = R.zero_shot_run(store, win, split, "sisfall_pt_hn_s0", run_id="zs_test_s0")
        assert store.done("zs_test_s0")
        
        # 8. Test robustness_sweep
        rob_path = os.path.join(td, "robustness.json")
        rob = R.robustness_sweep(
            store, "sisfall_pt_hn_s0", win, split, rob_path,
            noises=(0.0, 0.05), rotations=(0.0, 15.0)
        )
        assert "noise_sweep" in rob
        assert "rotation_sweep" in rob
        
        # 9. Test qat_run (full_manual and cnn_only)
        row_qat_man = R.qat_run(
            store, win, split, "sisfall_pt_hn_s0", run_id="qat_full_manual_s0",
            seed=0, scope="full_manual", epochs=1, lr=1e-4
        )
        assert store.done("qat_full_manual_s0")
        
        row_qat_cnn = R.qat_run(
            store, win, split, "sisfall_pt_hn_s0", run_id="qat_cnn_only_s0",
            seed=0, scope="cnn_only", epochs=1, lr=1e-4
        )
        assert store.done("qat_cnn_only_s0")
        
        # 10. Test onnx_eval_run
        mean, std = D.fit_norm(win.X)
        onnx_p = row_qat_man["onnx_path"]
        row_onnx = R.onnx_eval_run(
            store, onnx_p, win, split, mean, std, run_id="onnx_eval_test", variant_name="TestONNX"
        )
        assert store.done("onnx_eval_test")
        
        rows = store.rows()
        assert len(rows) >= 8
        print(f"Verified all 10 runner pipelines! Total rows in store: {len(rows)}")

if __name__ == "__main__":
    test_runner_full()
    print("ALL RUNNER TESTS PASSED!")

