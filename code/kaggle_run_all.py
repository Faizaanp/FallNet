"""Master Kaggle Execution Pipeline for the FallNet Paper Overhaul.

All runs are idempotent and resumable: completed runs in ``<out_dir>/runs/<run_id>.npz`` are
automatically skipped on re-run. You can execute all stages at once or one stage at a time:

  python code/kaggle_run_all.py --stage all
  python code/kaggle_run_all.py --stage pretrain
  python code/kaggle_run_all.py --stage transfer
  python code/kaggle_run_all.py --stage baselines_ablations
  python code/kaggle_run_all.py --stage kfall
  python code/kaggle_run_all.py --stage quant_qat_robustness
  python code/kaggle_run_all.py --stage tables
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fallnet import config as C
from fallnet import data as D
from fallnet import evaluate as E
from fallnet import models as M
from fallnet import quant as Q
from fallnet import runner as R
from fallnet import train as T
from experiments import make_tables


STAGES = ("pretrain", "transfer", "baselines_ablations", "kfall", "quant_qat_robustness", "tables")


def _on(stage: str, name: str) -> bool:
    """True when ``name`` is selected by ``stage`` ('all' or a comma-separated list of stage names)."""
    parts = {p.strip() for p in stage.split(",")}
    return "all" in parts or name in parts


def _stream(proc, tag):
    import threading

    def pump():
        for line in iter(proc.stdout.readline, ""):
            print(f"[{tag}] {line.rstrip()}", flush=True)
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    return th


def run_parallel(n_seeds: int = 10, n_ablation_seeds: int = 5):
    """Use both Kaggle T4 GPUs: two independent worker processes + a final consolidation phase.

    Worker A (GPU 0): UniMiB pre-training + all SisFall transfer experiments (Stages 1, 2A-2E).
    Worker B (GPU 1): baselines, component ablations, size scaling and KFall (Stages 3A-3C, 4).
    Then (GPU 0): zero-shot evaluation, ONNX/QAT/robustness (Stages 4 zero-shot, 5) and the tables.
    Everything is idempotent/resumable, so a crashed worker is simply re-run once.
    """
    import subprocess
    out_dir = C.OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    print("\n[Parallel] Preparing shared data caches (SisFall, UniMiB, KFall) once...", flush=True)
    D.load_sisfall(root=C.SISFALL_ROOT, cache=os.path.join(out_dir, "sisfall_windows.npz"))
    R.load_unimib_arrays(path=C.UNIMIB_PATH, cache=os.path.join(out_dir, "unimib_arrays.npz"))
    if os.path.exists(C.KFALL_ROOT):
        D.load_kfall(root=C.KFALL_ROOT, cache=os.path.join(out_dir, "kfall_windows.npz"))
    n_gpu = torch.cuda.device_count()
    print(f"[Parallel] caches ready after {(time.time() - t0) / 60:.1f} min; visible GPUs: {n_gpu}", flush=True)

    here = os.path.abspath(os.path.dirname(__file__))
    base_env = dict(os.environ, PYTHONUNBUFFERED="1", FALLNET_OUT=out_dir,
                    PYTHONPATH=os.pathsep.join([here, os.path.dirname(here), os.environ.get("PYTHONPATH", "")]))
    jobs = [("A", "pretrain,transfer", "0"), ("B", "baselines_ablations,kfall", "1" if n_gpu > 1 else "0")]

    def launch(tag, stages, gpu):
        env = dict(base_env, CUDA_VISIBLE_DEVICES=gpu)
        cmd = [sys.executable, "-u", os.path.join(here, "kaggle_run_all.py"), "--stage", stages,
               "--seeds", str(n_seeds), "--ablation_seeds", str(n_ablation_seeds), "--out", out_dir]
        for k, v in (("--sisfall", C.SISFALL_ROOT), ("--unimib", C.UNIMIB_PATH), ("--kfall", C.KFALL_ROOT)):
            cmd += [k, v]
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        return p, _stream(p, tag)

    running = {tag: (launch(tag, st, gpu), st, gpu) for tag, st, gpu in jobs}
    for tag, ((p, th), st, gpu) in running.items():
        rc = p.wait()
        th.join(timeout=5)
        print(f"[Parallel] worker {tag} ({st}) finished with rc={rc} at {(time.time() - t0) / 60:.1f} min", flush=True)
        if rc != 0:
            print(f"[Parallel] re-running worker {tag} once (resumable)...", flush=True)
            p2, th2 = launch(tag, st, gpu)
            print(f"[Parallel] retry of {tag} rc={p2.wait()}", flush=True)
            th2.join(timeout=5)

    print("\n[Parallel] Phase 2: zero-shot, quantization/QAT/robustness and tables...", flush=True)
    run_pipeline(stage="kfall,quant_qat_robustness,tables", n_seeds=n_seeds, n_ablation_seeds=n_ablation_seeds)
    print(f"\n[Parallel] ALL DONE in {(time.time() - t0) / 3600:.2f} h", flush=True)


def run_pipeline(stage: str = "all", n_seeds: int = 10, n_ablation_seeds: int = 3):
    t_start = time.time()
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(line_buffering=True)
        except Exception:
            pass

    print("=" * 80, flush=True)
    print(f" FallNet Paper Overhaul — Master Pipeline (stage={stage})", flush=True)
    print("=" * 80, flush=True)

    device = T.get_device()
    print(f"Device: {device} | CUDA available: {device.type == 'cuda'}", flush=True)
    out_dir = C.OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    store = R.Store(out_dir)

    print(f"\n[Config] Active Paths:", flush=True)
    print(f"  SisFall Root : {C.SISFALL_ROOT} (exists: {os.path.exists(C.SISFALL_ROOT)})", flush=True)
    print(f"  UniMiB Path  : {C.UNIMIB_PATH} (exists: {os.path.exists(C.UNIMIB_PATH)})", flush=True)
    print(f"  KFall Root   : {C.KFALL_ROOT} (exists: {os.path.exists(C.KFALL_ROOT)})", flush=True)
    print(f"  Output Dir   : {out_dir}", flush=True)

    # 1. Load SisFall & UniMiB
    print("\n[Data] Loading SisFall & UniMiB SHAR (cached after first load)...", flush=True)
    sisfall_cache = os.path.join(out_dir, "sisfall_windows.npz")
    sf_data = D.load_sisfall(root=C.SISFALL_ROOT, cache=sisfall_cache)
    sisfall_split = dict(train=C.TRAIN_SUBJECTS, val=C.VAL_SUBJECTS, test=C.TEST_SUBJECTS)

    unimib_cache = os.path.join(out_dir, "unimib_arrays.npz")
    uni_data = R.load_unimib_arrays(path=C.UNIMIB_PATH, cache=unimib_cache)

    # Verify parameter budgets up front
    print("\n[Arch] Verifying Parameter Budgets (<= 19,935) & Analytical Hardware Profiles...")
    for name in M.ALL_MODEL_NAMES:
        m = M.build_model(name)
        params = M.assert_budget(m, name)
        hp = M.hardware_profile(m)
        print(f"  {name:<20}: {params:>6,} params | {hp['macs']['total']:>7,} MACs | "
              f"Peak SRAM FP32/INT8: {hp['peak_activation_kb_fp32']:.1f}/{hp['peak_activation_kb_int8']:.1f} KB")

    seeds = C.SEEDS[:n_seeds]
    six_seeds = seeds   # readout ablation and baselines now use the full seed budget
    ab_seeds = C.SEEDS[:n_ablation_seeds]

    # ------------------------------------------------------------------ Stage 1: Pretrain
    pretrain_hn = {s: f"src_fallnet_hn_own_s{s}" for s in seeds}
    pretrain_last = {s: f"src_fallnet_last_own_s{s}" for s in six_seeds}
    if _on(stage, "pretrain"):
        print(f"\n[Stage 1] Pre-training on UniMiB SHAR (17-class): {len(seeds)} seeds (hn) + {len(six_seeds)} seeds (legacy last)...")
        for s in seeds:
            pretrain_hn[s] = R.pretrain_source(store, uni_data, seed=s, readout="hn", model_name="fallnet", device=device)
        for s in six_seeds:
            pretrain_last[s] = R.pretrain_source(store, uni_data, seed=s, readout="last", model_name="fallnet", device=device)

    # ------------------------------------------------------------------ Stage 2: Transfer Redesign
    if _on(stage, "transfer"):
        print(f"\n[Stage 2A] SisFall Transfer Learning Ablation ({len(seeds)} seeds, readout='hn')...")
        for s in seeds:
            R.finetune_run(store, sf_data, sisfall_split, run_id=f"sisfall_pt_hn_s{s}", seed=s,
                           model_name="fallnet", readout="hn", source=pretrain_hn[s], recipe="full",
                           save_model=(s < max(3, n_ablation_seeds)), device=device)
            R.finetune_run(store, sf_data, sisfall_split, run_id=f"sisfall_sc_hn_s{s}", seed=s,
                           model_name="fallnet", readout="hn", source=None, recipe="full",
                           save_model=(s < max(3, n_ablation_seeds)), device=device)

        print(f"\n[Stage 2B] BiGRU Readout Comparison ({len(six_seeds)} seeds, legacy readout='last')...")
        for s in six_seeds:
            R.finetune_run(store, sf_data, sisfall_split, run_id=f"sisfall_pt_legacy_last_s{s}", seed=s,
                           model_name="fallnet", readout="last", source=pretrain_last[s], recipe="full",
                           save_model=(s == 0), device=device)
            R.finetune_run(store, sf_data, sisfall_split, run_id=f"sisfall_sc_legacy_last_s{s}", seed=s,
                           model_name="fallnet", readout="last", source=None, recipe="full",
                           save_model=(s == 0), device=device)

        print("\n[Stage 2C] Stratified 5-Fold Subject-Independent Cross-Validation (38 Subjects)...")
        folds = D.subject_kfold(k=5, seed=0)
        for fi, fold_split in enumerate(folds):
            R.finetune_run(store, sf_data, fold_split, run_id=f"cv5_pt_f{fi}", seed=fi,
                           model_name="fallnet", readout="hn", source=pretrain_hn[fi], recipe="full",
                           tags={"cv_fold": fi}, device=device)
            R.finetune_run(store, sf_data, fold_split, run_id=f"cv5_sc_f{fi}", seed=fi,
                           model_name="fallnet", readout="hn", source=None, recipe="full",
                           tags={"cv_fold": fi}, device=device)

        print(f"\n[Stage 2D] Fine-Tuning Recipe Sweep ({len(ab_seeds)} seeds x 5 recipes)...")
        for rec in ("freeze10", "frozen_cnn", "linear_probe", "lowlr_backbone"):   # "full" == main pre-trained runs (reused in tables)
            for s in ab_seeds:
                R.finetune_run(store, sf_data, sisfall_split, run_id=f"recipe_{rec}_s{s}", seed=s,
                               model_name="fallnet", readout="hn", source=pretrain_hn[s], recipe=rec,
                               device=device)

        print(f"\n[Stage 2E] Low-Data Regime Transfer (10%, 25%, 50% of training subjects, {len(ab_seeds)} seeds)...")
        for frac in (0.10, 0.25, 0.50):
            tag = int(frac * 100)
            for s in ab_seeds:
                R.finetune_run(store, sf_data, sisfall_split, run_id=f"lowdata_{tag}pct_pt_s{s}", seed=s,
                               model_name="fallnet", readout="hn", source=pretrain_hn[s], recipe="full",
                               frac=frac, device=device)
                R.finetune_run(store, sf_data, sisfall_split, run_id=f"lowdata_{tag}pct_sc_s{s}", seed=s,
                               model_name="fallnet", readout="hn", source=None, recipe="full",
                               frac=frac, device=device)

    # ------------------------------------------------------------------ Stage 3: Baselines & Ablations
    if _on(stage, "baselines_ablations"):
        print(f"\n[Stage 3A] Architectural Baselines ({len(six_seeds)} seeds: BaselineCNN, CNN-BiLSTM, RF, Threshold)...")
        R.classical_run(store, sf_data, sisfall_split, run_id="classical_threshold_s0", seed=0, kind="threshold")
        for s in six_seeds:
            R.classical_run(store, sf_data, sisfall_split, run_id=f"classical_rf_s{s}", seed=s, kind="rf")
            R.finetune_run(store, sf_data, sisfall_split, run_id=f"sisfall_baseline_cnn_s{s}", seed=s,
                           model_name="baseline_cnn", readout="hn", source=None, recipe="full",
                           save_model=(s == 0), device=device)
            R.finetune_run(store, sf_data, sisfall_split, run_id=f"sisfall_cnn_lstm_s{s}", seed=s,
                           model_name="cnn_lstm", readout="hn", source=None, recipe="full",
                           device=device)

        print(f"\n[Stage 3B] Component Ablations ({len(ab_seeds)} seeds: w/o SE, w/o BiGRU, Standard-Conv)...")
        for ab_name in ("fallnet_no_se", "fallnet_no_gru", "fallnet_std_conv"):
            for s in seeds:
                R.finetune_run(store, sf_data, sisfall_split, run_id=f"ablation_{ab_name}_s{s}", seed=s,
                               model_name=ab_name, readout="hn", source=None, recipe="full",
                               device=device)

        print(f"\n[Stage 3C] Model Size Scaling Study ({len(ab_seeds)} seeds: FallNet-XS ~5.2K, FallNet-S ~10.7K)...")
        for scale in ("fallnet_XS", "fallnet_S"):
            for s in seeds:
                R.finetune_run(store, sf_data, sisfall_split, run_id=f"sisfall_scale_{scale}_s{s}", seed=s,
                               model_name=scale, readout="hn", source=None, recipe="full",
                               save_model=(s == 0), device=device)

    # ------------------------------------------------------------------ Stage 4: KFall & Cross-Dataset
    if _on(stage, "kfall"):
        if os.path.exists(C.KFALL_ROOT):
            print("\n[Stage 4] KFall In-Domain, Waist-to-Waist Transfer (KFall → SisFall) & Zero-Shot...")
            kfall_cache = os.path.join(out_dir, "kfall_windows.npz")
            kfall_data = D.load_kfall(root=C.KFALL_ROOT, cache=kfall_cache)
            kf_split = D.kfall_subject_split(kfall_data, seed=0)
            for s in seeds:
                R.finetune_run(store, kfall_data, kf_split, run_id=f"kfall_sc_hn_s{s}", seed=s,
                               model_name="fallnet", readout="hn", source=None, recipe="full",
                               save_model=True, device=device)
                # Waist-to-waist control source transfer: KFall -> SisFall
                R.finetune_run(store, sf_data, sisfall_split, run_id=f"sisfall_from_kfall_s{s}", seed=s,
                               model_name="fallnet", readout="hn", source=f"kfall_sc_hn_s{s}",
                               recipe="full", device=device)
            for s in ab_seeds:
                if os.path.exists(store.ckpt_path(f"sisfall_pt_hn_s{s}")):
                    R.zero_shot_run(store, kfall_data, kf_split, f"sisfall_pt_hn_s{s}",
                                    run_id=f"zs_sisfall_to_kfall_s{s}", seed=s)
                if os.path.exists(store.ckpt_path(f"kfall_sc_hn_s{s}")):
                    R.zero_shot_run(store, sf_data, sisfall_split, f"kfall_sc_hn_s{s}",
                                    run_id=f"zs_kfall_to_sisfall_s{s}", seed=s)
        else:
            print(f"\n[Stage 4] Skipping KFall (path {C.KFALL_ROOT} not attached).")

    # ------------------------------------------------------------------ Stage 5: Quantization, QAT & Robustness
    if _on(stage, "quant_qat_robustness"):
        print("\n[Stage 5A] Exporting & Auditing ONNX Variants (True Manual-GRU vs Legacy GRU)...")
        pi_dir = os.path.join(out_dir, "to_put_on_pi")
        os.makedirs(pi_dir, exist_ok=True)

        base_ckpt_name = "sisfall_pt_hn_s0"
        ck = torch.load(store.ckpt_path(base_ckpt_name), map_location="cpu", weights_only=False)
        mean, std = ck["mean"], ck["std"]
        model_eval = M.build_model("fallnet", num_classes=1, readout="hn").eval()
        model_eval.load_state_dict(ck["state"])

        va_sf = sf_data.select_subjects(C.VAL_SUBJECTS)
        te_sf = sf_data.select_subjects(C.TEST_SUBJECTS)
        Xva_norm = D.apply_norm(va_sf.X, mean, std)
        Xte_norm = D.apply_norm(te_sf.X, mean, std)
        calib_X = Q.calibration_set(Xva_norm, va_sf.y, n=500, seed=42)

        # 1. True Manual-GRU exports
        man_model = model_eval.to_manual_gru()
        fp32_raw = Q.export_onnx(man_model, os.path.join(pi_dir, "fallnet_manual_raw.onnx"))
        fp32_pre = Q.preprocess(fp32_raw, os.path.join(pi_dir, "fallnet_manual_fp32.onnx"))
        eq = Q.check_equivalence(man_model, fp32_pre, Xva_norm, n=500)
        assert eq["ok_fp32"], f"FP32 ONNX equivalence check failed: {eq}"

        int8_qop_pt = Q.quantize_variant(
            fp32_pre, os.path.join(pi_dir, "fallnet_manual_int8_qop.onnx"),
            "static_qop", calib_X=calib_X, per_channel=False)
        int8_qop_pc = Q.quantize_variant(
            fp32_pre, os.path.join(pi_dir, "fallnet_manual_int8_qop_pc.onnx"),
            "static_qop", calib_X=calib_X, per_channel=True)
        int8_qdq_pc = Q.quantize_variant(
            fp32_pre, os.path.join(pi_dir, "fallnet_manual_int8_qdq_pc.onnx"),
            "static_qdq", calib_X=calib_X, per_channel=True)
        int8_dr = Q.quantize_variant(
            fp32_pre, os.path.join(pi_dir, "fallnet_manual_int8dr.onnx"), "dynamic")

        # 2. Legacy Native-GRU exports (for side-by-side audit & benchmark comparison)
        leg_raw = Q.export_native_gru_onnx(model_eval, os.path.join(pi_dir, "fallnet_legacy_raw.onnx"))
        leg_pre = Q.preprocess(leg_raw, os.path.join(pi_dir, "fallnet_preprocessed.onnx"))
        leg_int8 = Q.quantize_variant(
            leg_pre, os.path.join(pi_dir, "fallnet_int8.onnx"),
            "static_qop", calib_X=calib_X, per_channel=False)
        leg_dr = Q.quantize_variant(
            leg_pre, os.path.join(pi_dir, "fallnet_int8dr.onnx"), "dynamic")

        # Evaluate all ONNX models into store
        onnx_specs = [
            (fp32_pre, "onnx_manual_fp32", "True FP32 (ManualBiGRU)"),
            (int8_qop_pt, "onnx_manual_int8_qop", "True INT8 Static (QOp Per-Tensor)"),
            (int8_qop_pc, "onnx_manual_int8_qop_pc", "True INT8 Static (QOp Per-Channel)"),
            (int8_qdq_pc, "onnx_manual_int8_qdq_pc", "True INT8 Static (QDQ Per-Channel)"),
            (int8_dr, "onnx_manual_int8dr", "True INT8-DR (Dynamic)"),
            (leg_pre, "onnx_legacy_fp32", "Legacy FP32 (Native GRU Op)"),
            (leg_int8, "onnx_legacy_int8", "Legacy INT8 Static (v1, FP32 GRU)"),
            (leg_dr, "onnx_legacy_int8dr", "Legacy INT8-DR (v1, FP32 GRU)"),
        ]
        host_preds = {}
        for path, rid, vname in onnx_specs:
            R.onnx_eval_run(store, path, sf_data, sisfall_split, mean, std, run_id=rid, variant_name=vname, seed=0)
            aud = Q.audit_onnx(path)
            logits = Q.run_logits(path, Xte_norm[:200], bs=1 if aud["has_native_gru_op"] else 200).ravel()
            host_preds[os.path.basename(path)] = logits

        print(f"\n[Stage 5B] Running Hybrid QAT (`cnn_only`) and Full Manual-GRU QAT (`full_manual`)...")
        for s in ab_seeds:
            base_s = f"sisfall_pt_hn_s{s}"
            if os.path.exists(store.ckpt_path(base_s)):
                R.qat_run(store, sf_data, sisfall_split, base_s, run_id=f"qat_cnn_only_s{s}",
                          seed=s, scope="cnn_only", save_onnx_dir=pi_dir, device=device)
                R.qat_run(store, sf_data, sisfall_split, base_s, run_id=f"qat_full_manual_s{s}",
                          seed=s, scope="full_manual", save_onnx_dir=pi_dir, device=device)

        print("\n[Stage 5C] Per-Block Quantization Sensitivity Sweep...")
        sens = Q.layer_sensitivity_sweep(
            fp32_pre, calib_X, Xte_norm, te_sf.y, os.path.join(out_dir, "sens_onnx"))
        with open(os.path.join(out_dir, "layer_sensitivity.json"), "w") as f:
            json.dump(sens, f, indent=2)

        print("\n[Stage 5D] Sensor Noise & 3D Axis Rotation Robustness Sweep (mean over seeds)...")
        rob_list = []
        for s in ab_seeds:
            ck_s = f"sisfall_pt_hn_s{s}"
            if os.path.exists(store.ckpt_path(ck_s)):
                rob_list.append(R.robustness_sweep(
                    store, ck_s, sf_data, sisfall_split, os.path.join(out_dir, f"robustness_s{s}.json")))
        if rob_list:
            agg = {"n_seeds": len(rob_list)}
            for sweep in ("noise_sweep", "rotation_sweep"):
                agg[sweep] = {}
                for lvl in rob_list[0][sweep]:
                    agg[sweep][lvl] = {
                        grp: {k: float(np.mean([r[sweep][lvl][grp][k] for r in rob_list]))
                              for k in rob_list[0][sweep][lvl][grp]}
                        for grp in ("window", "trial_n2")}
            with open(os.path.join(out_dir, "robustness.json"), "w") as f:
                json.dump(agg, f, indent=2)

        # Save test data + host reference logits for Pi-vs-Host verification
        np.save(os.path.join(pi_dir, "X_test_sisfall.npy"), Xte_norm)
        np.save(os.path.join(pi_dir, "y_test_sisfall.npy"), te_sf.y)
        np.savez(os.path.join(pi_dir, "norm_stats.npz"), mean=mean, std=std)
        np.savez(os.path.join(pi_dir, "host_reference_logits.npz"), **host_preds)
        src_pi = os.path.join(os.path.dirname(__file__), "pi_benchmark.py")
        if not os.path.exists(src_pi):
            src_pi = os.path.join(os.path.dirname(__file__), "code", "pi_benchmark.py")
        if os.path.exists(src_pi):
            shutil.copy2(src_pi, os.path.join(pi_dir, "pi_benchmark.py"))

    # ------------------------------------------------------------------ Stage 6: Tables & Plots
    if _on(stage, "tables"):
        print("\n[Stage 6] Generating Manuscript Tables & Figures...")
        md_out = os.path.join(out_dir, "generated_tables.md")
        md = make_tables.build_all_markdown(store)
        with open(md_out, "w", encoding="utf-8") as f:
            f.write(md)
        make_tables.generate_figures(store, os.path.join(out_dir, "figures"))
        print(md)
        print(f"\nSaved complete markdown tables to: {md_out}")

    print(f"\nPipeline stage '{stage}' completed in {(time.time() - t_start)/60:.1f} minutes.")


def main():
    parser = argparse.ArgumentParser(description="FallNet Master Kaggle Pipeline")
    parser.add_argument("--stage", default="all",
                        help="all | comma-separated subset of: " + ", ".join(STAGES))
    parser.add_argument("--parallel", action="store_true",
                        help="Run both GPUs concurrently (worker A: pretrain+transfer, worker B: baselines+kfall)")
    parser.add_argument("--seeds", type=int, default=10, help="Number of primary transfer seeds")
    parser.add_argument("--ablation_seeds", type=int, default=5, help="Number of ablation seeds")
    parser.add_argument("--sisfall", default=None, help="Optional SisFall dataset root directory")
    parser.add_argument("--unimib", default=None, help="Optional UniMiB SHAR dataset directory")
    parser.add_argument("--kfall", default=None, help="Optional KFall dataset directory")
    parser.add_argument("--out", default=None, help="Optional output directory")
    args = parser.parse_args()

    if args.sisfall:
        C.SISFALL_ROOT = args.sisfall
    if args.unimib:
        C.UNIMIB_PATH = args.unimib
    if args.kfall:
        C.KFALL_ROOT = args.kfall
    if args.out:
        C.OUT_DIR = args.out

    if args.parallel:
        run_parallel(n_seeds=args.seeds, n_ablation_seeds=args.ablation_seeds)
    else:
        run_pipeline(stage=args.stage, n_seeds=args.seeds, n_ablation_seeds=args.ablation_seeds)


if __name__ == "__main__":
    main()
