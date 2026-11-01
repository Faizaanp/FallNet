# FallNet Overhaul — Step-by-Step Execution Walkthrough

This walkthrough explains what has already been completed locally and the exact commands to run on **Kaggle** (for multi-seed GPU training), on the **Raspberry Pi 4** (for hardware benchmarking), and on your **local Windows PC** (for table/figure generation and final manuscript compilation).

---

## 1. What Is Already Done Locally

1. **Backup Archive**: Saved at `e:\project\paper1_backup_2026-11-01.zip` (246.3 MB, 212 entries).
2. **Repository Cleanup & Git Tags**:
   - Tagged initial state as `v1-submitted-jec`.
   - Archived the submitted `.docx`, `.pdf`, and pandoc-extracted text in [`docs/submitted/`](file:///e:/project/paper1/docs/submitted/).
   - Organized all 5 referee reports and extension plans in [`docs/reviews/`](file:///e:/project/paper1/docs/reviews/).
3. **Complete Modular Codebase ([`fallnet/`](file:///e:/project/paper1/fallnet/))**:
   - [`fallnet/config.py`](file:///e:/project/paper1/fallnet/config.py): Paths, strict parameter budget (`PARAM_BUDGET = 19_935`), 12 seeds (`SEEDS_12`), checkpoint selection rule (`val_auprc`), operating points (`t05`, `topt`, `ts95`), TOST margin ($\pm 2.0\text{ pp}$ F1).
   - [`fallnet/models.py`](file:///e:/project/paper1/fallnet/models.py):
     - `FallNet` with corrected bidirectional GRU readout (`readout='hn'`, concatenating terminal forward $h_T^{\rightarrow}$ and backward $h_0^{\leftarrow}$ states) plus legacy `readout='last'` and `readout='mean'` for ablation.
     - `ManualBiGRU`: Explicit cell-level `MatMul`/`Gemm`/`Sigmoid`/`Tanh` BiGRU exportable to ONNX so ONNX Runtime quantizes **both** the CNN and BiGRU (86.5%–88.3% INT8 weight share vs. 18.4% in the v1 native `GRU` export).
     - All 10 architectures & ablations: `fallnet` (19,631 binary / 19,935 17-class), `fallnet_S` (10,651), `fallnet_XS` (5,219), `fallnet_no_se` (19,015), `fallnet_no_gru` (9,731), `fallnet_std_conv` (19,055), `fallnet_std_conv_unscaled` (29,679 reference), `baseline_cnn` (18,441), and `cnn_lstm` (18,025).
     - Straight-Through Estimator Quantization-Aware Training (`prepare_qat_model`, `strip_qat_model`) supporting both `scope="cnn_only"` and `scope="full_manual"`.
     - Analytical hardware profiler (`hardware_profile`) reporting MACs, FP32/INT8 weight KB, ping-pong activation SRAM KB, memory traffic KB, and cycle/latency projections on STM32L476 (80 MHz), STM32F407 (168 MHz), and STM32F746 (216 MHz).
   - [`fallnet/data.py`](file:///e:/project/paper1/fallnet/data.py): Loaders for UniMiB-SHAR (with automatic $\text{m/s}^2 \to g$ check), SisFall (with 5-fold subject-grouped stratified CV), and KFall (`load_kfall`, `kfall_subject_split`).
   - [`fallnet/train.py`](file:///e:/project/paper1/fallnet/train.py): Deterministic training loop, `FocalLoss`, and 5 transfer-learning recipes (`full`, `freeze10`, `frozen_cnn`, `linear_probe`, `lowlr_backbone`).
   - [`fallnet/quant.py`](file:///e:/project/paper1/fallnet/quant.py): ONNX export, structural weight-dtype auditor (`audit_onnx`), PTQ variants (`static_qop`, `static_qdq`, `dynamic` with `MinMax`, `Entropy`, `Percentile`), per-operator profiler (`profile_ops`), and per-block INT8 sensitivity sweep (`layer_sensitivity_sweep`).
   - [`fallnet/evaluate.py`](file:///e:/project/paper1/fallnet/evaluate.py): Window & trial metrics ($n \in \{1,2,3\}$), validation threshold selection, ECE (`expected_calibration_error`), false alarms per hour (`false_alarms_per_hour`), activity/cohort breakdowns, paired subject-cluster bootstrap, TOST, Wilcoxon signed-rank, classical baselines (`threshold_detector_probs`, `classical_rf_probs`), and 3D rotation / Gaussian noise perturbations (`perturb_windows`).
   - [`fallnet/runner.py`](file:///e:/project/paper1/fallnet/runner.py): Resumable `Store` that skips any already-completed run on Kaggle restart.
4. **Unit Tests & Post-Hoc Local Verification**:
   - 27 unit tests in [`tests/test_models.py`](file:///e:/project/paper1/tests/test_models.py) and [`tests/test_evaluate.py`](file:///e:/project/paper1/tests/test_evaluate.py) (`.\.venv\Scripts\python.exe -m pytest tests -v`).
   - Local post-hoc audit and quantization evaluation in [`experiments/run_local_posthoc.py`](file:///e:/project/paper1/experiments/run_local_posthoc.py), generating [`docs/manuscript_v2/local_audit_and_hardware_profile.md`](file:///e:/project/paper1/docs/manuscript_v2/local_audit_and_hardware_profile.md) and `results/local_posthoc.json`.
5. **Manuscript v2 Deliverables ([`docs/manuscript_v2/`](file:///e:/project/paper1/docs/manuscript_v2/))**:
   - [`docs/manuscript_v2/JEC_Manuscript_v2.md`](file:///e:/project/paper1/docs/manuscript_v2/JEC_Manuscript_v2.md): Complete overhauled manuscript in JEC IMRaD style.
   - [`docs/manuscript_v2/response_to_reviewers.md`](file:///e:/project/paper1/docs/manuscript_v2/response_to_reviewers.md): Point-by-point response to all 3 referee reports.
   - [`docs/manuscript_v2/what_changed_and_preprint_checklist.md`](file:///e:/project/paper1/docs/manuscript_v2/what_changed_and_preprint_checklist.md): Manuscript reconciliation, v1 $\to$ v2 diff, JEC Editor cover letter, and preprint checklist.

---

## 2. Step-by-Step: Running the Multi-Seed GPU Experiments on Kaggle

You have **45 GPU hours** on Kaggle; the full 6-stage suite takes **~4.5–5.5 GPU hours** total on a Kaggle T4/P100 and is 100% resumable (if a session stops, re-running skips every completed run in `results/index.json`).

### Step 2.1: Upload the Codebase & Attach Datasets on Kaggle
1. Zip the code folder (`fallnet/`, `code/`, `experiments/`, `requirements.txt`):
   ```powershell
   Compress-Archive -Path fallnet, code, experiments, requirements.txt -DestinationPath e:\project\fallnet_kaggle_code.zip -Force
   ```
2. Create a new Kaggle Notebook with **Accelerator: GPU T4 x2 (or P100)** and attach three datasets:
   - Your **SisFall** dataset (containing `SisFall_dataset/`)
   - Your **UniMiB-SHAR** dataset (containing `data/adl_data.mat`, etc.)
   - **KFall** dataset: `https://www.kaggle.com/datasets/usmanabbasi2002/kfall-dataset` (contains both `SensorData` and `LabelData`)
   - Your uploaded `fallnet_kaggle_code.zip`

### Step 2.2: Run Stages 1–6 in the Kaggle Notebook
In the first notebook cell:
```bash
!unzip -q -o /kaggle/input/fallnet-kaggle-code/fallnet_kaggle_code.zip -d /kaggle/working/
%cd /kaggle/working
!pip install -q onnx onnxruntime
```
Then run the stages (either all at once via `--stage all`, or one stage per cell so you can download intermediate checkpoints):

```bash
# Stage 1: Pre-train 17-class FallNet, FallNet-S, FallNet-XS, ablations & baselines on UniMiB-SHAR (~25 min)
!python code/kaggle_run_all.py \
  --sisfall /kaggle/input/sisfall/SisFall_dataset \
  --unimib  "/kaggle/input/unimib-shar/UniMiB-SHAR/data" \
  --kfall   "/kaggle/input/kfall-dataset/KFall Dataset" \
  --out     /kaggle/working/results \
  --stage   pretrain

# Stage 2: 12-seed Pre-trained vs Scratch + 5-fold Subject CV + Low-Data (10/25/50/100%) + 5 FT Recipes (~2.2 hrs)
!python code/kaggle_run_all.py \
  --sisfall /kaggle/input/sisfall/SisFall_dataset \
  --unimib  "/kaggle/input/unimib-shar/UniMiB-SHAR/data" \
  --out     /kaggle/working/results \
  --stage   transfer

# Stage 3: Baselines (Peak-|a|, RF, BaselineCNN, CNNLSTM), Ablations (no_se, no_gru, std_conv, readouts) & Scaling (XS/S) (~1.2 hrs)
!python code/kaggle_run_all.py \
  --sisfall /kaggle/input/sisfall/SisFall_dataset \
  --unimib  "/kaggle/input/unimib-shar/UniMiB-SHAR/data" \
  --out     /kaggle/working/results \
  --stage   baselines_ablations

# Stage 4: KFall 6-seed Pre-trained vs Scratch + Zero-Shot SisFall <-> KFall (~35 min)
!python code/kaggle_run_all.py \
  --sisfall /kaggle/input/sisfall/SisFall_dataset \
  --unimib  "/kaggle/input/unimib-shar/UniMiB-SHAR/data" \
  --kfall   "/kaggle/input/kfall-dataset/KFall Dataset" \
  --out     /kaggle/working/results \
  --stage   kfall

# Stage 5: ONNX PTQ (ManualBiGRU vs Native GRU), QAT (cnn_only & full_manual), Layer Sensitivity & Noise/Rotation Robustness (~45 min)
!python code/kaggle_run_all.py \
  --sisfall /kaggle/input/sisfall/SisFall_dataset \
  --unimib  "/kaggle/input/unimib-shar/UniMiB-SHAR/data" \
  --out     /kaggle/working/results \
  --stage   quant_qat_robustness

# Stage 6: Generate all CSVs, Markdown tables, and ROC/PR figures
!python code/kaggle_run_all.py \
  --sisfall /kaggle/input/sisfall/SisFall_dataset \
  --unimib  "/kaggle/input/unimib-shar/UniMiB-SHAR/data" \
  --out     /kaggle/working/results \
  --stage   tables
```

Zip and download `/kaggle/working/results` back to `e:\project\paper1\results\`:
```bash
!zip -r -q /kaggle/working/results_bundle.zip /kaggle/working/results
```

---

## 3. Step-by-Step: Benchmarking on Raspberry Pi 4 (4 GB)

1. Copy the exported ONNX models (`results/onnx/seed42/*.onnx`), test windows, host reference logits (`results/onnx/seed42/host_reference_logits.npz`), and [`code/pi_benchmark.py`](file:///e:/project/paper1/code/pi_benchmark.py) onto your Raspberry Pi 4.
2. On the Raspberry Pi 4 terminal, run:
   ```bash
   # Lock CPU governor to performance for reproducible latency
   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

   # Run full benchmark (1-thread vs 4-thread, io_binding, per-op ORT profiling, host-vs-Pi logit verification, vcgencmd telemetry)
   python3 pi_benchmark.py \
     --models_dir ./seed42 \
     --x_test ./X_test_sisfall.npy \
     --y_test ./y_test_sisfall.npy \
     --host_ref ./seed42/host_reference_logits.npz \
     --target_freq_mhz 1500 \
     --out pi4_benchmark_results.json
   ```
3. Copy `pi4_benchmark_results.json` back to `e:\project\paper1\results\pi4_benchmark_results.json`.

---

## 4. Step-by-Step: Regenerating All Tables & Figures Locally

Once `results/` is downloaded to `e:\project\paper1\results\`, run:
```powershell
.\.venv\Scripts\python.exe experiments\make_tables.py --results_dir results --write_md --plots
```
This writes:
- `results/tables_and_figures/all_tables.md` (ready-to-paste Markdown tables for Tables II, II-B, III, III-B, IV, IV-B, V, VI, and VII)
- Individual CSVs for every table
- High-resolution (300 DPI) ROC and PR curves (`fig_roc_pr.png` / `.pdf`).
