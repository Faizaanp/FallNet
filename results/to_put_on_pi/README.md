# FallNet Raspberry Pi 4 Edge Benchmark Suite

This folder contains all artifacts, data, models, and scripts required to reproduce the Raspberry Pi 4 (Broadcom BCM2711, quad-core Cortex-A72) deployment benchmark for **Table IV** and **Table IV-B** of the manuscript.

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
   *This script automatically configures the CPU performance governor, creates a Python virtual environment, installs required packages (`onnxruntime`, `numpy`), runs 100 warmup iterations and 1,000 timed trials per model for both 1-thread and 4-threads, and saves `pi_benchmark_results.json`.*

4. **Copy `pi_benchmark_results.json` back to your host PC**:
   ```bash
   # On host PC
   scp pi@<pi-ip-address>:~/fallnet_benchmark/pi_benchmark_results.json results/
   ```
5. **Regenerate Manuscript Table IV**:
   ```bash
   python -m experiments.make_tables --out_dir results --write_md docs/manuscript_v2/generated_tables.md
   ```

---

## 2. Models Included

1. **True FP32 (ManualBiGRU)**: `fallnet_manual_fp32.onnx`
2. **True INT8 Static (QOp Per-Tensor)**: `fallnet_manual_int8_qop.onnx`
3. **True INT8 Static (QOp Per-Channel)**: `fallnet_manual_int8_qop_pc.onnx`
4. **True INT8 Static (QDQ Per-Channel)**: `fallnet_manual_int8_qdq_pc.onnx`
5. **True INT8-DR (Dynamic-Range)**: `fallnet_manual_int8dr.onnx`
6. **Full QAT-INT8 (ManualBiGRU)**: `qat_full_manual_s0_int8.onnx`
7. **Hybrid QAT-INT8 (CNN-only)**: `qat_cnn_only_s0_int8.onnx`
8. **Legacy FP32 (Native GRU)**: `fallnet_preprocessed.onnx`
9. **Legacy INT8 Static (FP32 GRU)**: `fallnet_int8.onnx`
10. **Legacy INT8-DR (FP32 GRU)**: `fallnet_int8dr.onnx`
11. **Table V Scaled & Baselines**: `fallnet_S.onnx`, `fallnet_XS.onnx`, `baseline_cnn.onnx`, `cnn_lstm.onnx`
12. **TFLite Baseline Models**: `model_fp32.tflite`, `model_int8.tflite`

