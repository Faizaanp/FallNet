# FallNet Raspberry Pi 4 Edge Benchmark Suite

This folder contains all artifacts, data, models, and scripts required to reproduce the Raspberry Pi 4 (Broadcom BCM2711, quad-core Cortex-A72) deployment benchmark for **Table IV**, **Table IV-B**, and **Table V** of the manuscript.

---

## 1. Quick Start (Turnkey Execution)

1. **Transfer this entire directory to your Raspberry Pi 4**:
   ```bash
   scp -r to_put_on_pi pi@<pi-ip-address>:~/fallnet_benchmark
   ```
2. **SSH into the Pi**:
   ```bash
   ssh pi@<pi-ip-address>
   cd ~/fallnet_benchmark
   ```
3. **Run the automated benchmark script**:
   ```bash
   chmod +x run_pi.sh
   ./run_pi.sh
   ```
   *This script automatically configures the CPU performance governor, creates a Python virtual environment, installs required packages (`onnxruntime`, `numpy`, `onnx`), runs 100 warmup iterations and 1,000 timed trials per model (both 1-thread and 4-threads, plus the complete end-to-end streaming pipeline from raw 3-axis windows), verifies on-device window-level and trial-level ($n=2$) metrics, and saves `pi_benchmark_results.json`.*

4. **Copy `pi_benchmark_results.json` back to your host PC**:
   ```bash
   # On host PC
   scp pi@<pi-ip-address>:~/fallnet_benchmark/pi_benchmark_results.json results/
   ```
5. **Regenerate Manuscript Tables**:
   ```bash
   python -m experiments.make_tables --results_dir results --write_md docs/manuscript_v2/generated_tables.md
   ```

---

## 2. Models & Artifacts Included

1. **True FP32 (`ManualBiGRU`)**: `fallnet_manual_fp32.onnx`
2. **True INT8 Static (`QOp` Per-Tensor)**: `fallnet_manual_int8_qop.onnx`
3. **True INT8 Static (`QOp` Per-Channel)**: `fallnet_manual_int8_qop_pc.onnx`
4. **True INT8 Static (`QDQ` Per-Channel)**: `fallnet_manual_int8_qdq_pc.onnx`
5. **True INT8-DR (Dynamic-Range)**: `fallnet_manual_int8dr.onnx`
6. **Full QAT-INT8 (`ManualBiGRU`)**: `qat_full_manual_s0_int8.onnx` (plus seeds `s0..s4`)
7. **Hybrid QAT-INT8 (`CNN-only`)**: `qat_cnn_only_s0_int8.onnx` (plus seeds `s0..s4`)
8. **Legacy FP32 (`Native GRU`)**: `fallnet_preprocessed.onnx`
9. **Legacy INT8 Static (`FP32 GRU`)**: `fallnet_int8.onnx`
10. **Legacy INT8-DR (`FP32 GRU`)**: `fallnet_int8dr.onnx`
11. **Table V Scaled & Baselines (FP32 & Static INT8 `QOp`)**:
    - `fallnet_S.onnx`, `fallnet_S_int8_qop.onnx`
    - `fallnet_XS.onnx`, `fallnet_XS_int8_qop.onnx`
    - `baseline_cnn.onnx`, `baseline_cnn_int8_qop.onnx`
    - `cnn_lstm.onnx`
12. **TFLite Baseline Models**: `model_fp32.tflite`, `model_int8.tflite`
13. **Verification & Streaming Data**:
    - `X_test_sisfall.npy`, `y_test_sisfall.npy`: Held-out test windows ($N=5{,}953$)
    - `test_trial_meta.npz`: Trial IDs, window indices, subject & activity codes, and trial durations for on-device trial-level ($n=2$) verification
    - `X_raw3_sample.npy`, `norm_stats.npz`: Raw 3-axis windows `(256, 80, 3)` and training normalization statistics for end-to-end streaming latency benchmarking
    - `host_reference_logits.npz`: Reference host logits across all 17 ONNX models for bit-level numerical equivalence checks
