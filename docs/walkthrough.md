# Step-by-Step Walkthrough: FallNet Paper Overhaul & Experimental Execution

This guide provides the complete, step-by-step walkthrough to reproduce, run, benchmark, and compile the extended FallNet paper.

---

## 1. Overview of Changes

1. **Bidirectional GRU Readout Corrected**:
   - The legacy model sliced `x[:, -1, :]`, which gave the reverse direction only a single timestep of context.
   - The corrected model concatenates the final forward and backward hidden states `[h_fwd, h_bwd]` (`readout='hn'`). Parameter count is strictly preserved at 19,631 (binary) and 19,935 (17-class).
2. **True INT8 Quantization**:
   - `ManualBiGRU` unrolls the GRU loop as standard GEMM / MatMul and elementwise activations so that ONNX Runtime quantizes the recurrent weights.
   - Verified audit: **86.5% of total model weights in INT8** (vs only 18.4% in the legacy model where ~40 KB was trapped in FP32 inside the opaque `GRU` operator).
3. **Statistical Power**:
   - 10 independent random seeds.
   - Wilcoxon signed-rank test + Two One-Sided Tests (TOST) with pre-specified equivalence margin $\pm 0.02$ F1.
4. **Architectural Baseline**:
   - `BaselineCNN` parameter-matched at ~18.4K parameters (3 Conv1D blocks + Global Average Pool, no SE, no GRU).
5. **Model Size Scaling**:
   - FallNet-XS (~5.2K params), FallNet-S (~10.7K params), FallNet-Full (~19.6K params).
6. **Hardware Benchmarking**:
   - Benchmarking on Raspberry Pi 4 with 1 thread (embedded edge baseline) vs 4 threads, with telemetry logging (CPU clock, throttling status, temperature).

---

## 2. Running on Kaggle

### A. Environment & Attached Datasets
Create or open a Kaggle Notebook with **GPU acceleration enabled (T4 or P100)**.
Attach the following datasets:
1. **SisFall**: `nvnikhil0001/sis-fall-original-dataset` (or search `SisFall Dataset`)
2. **UniMiB SHAR**: `wangboluo/unimib-shar-dataset` (or search `UniMiB SHAR`)
3. **KFall**: `usmanabbasi2002/kfall-dataset`

### B. Executing the Pipeline
Upload the code folder or paste `code/kaggle_run_all.py` into the notebook.
You can execute the entire pipeline with:

```bash
python code/kaggle_run_all.py
```

Or from within a notebook cell:
```python
import sys
sys.path.append('.')
from code.kaggle_run_all import main
main()
```

### C. Estimated Runtime
- UniMiB 17-class pre-training (10 seeds): ~12–15 minutes total on GPU.
- SisFall fine-tuning (10 seeds pretrained + 10 seeds scratch): ~15–20 minutes.
- BaselineCNN + Scaled variants: ~8–10 minutes.
- ONNX export & quantization: ~2 minutes.
- Total Kaggle GPU time: **~35–45 minutes** (well within your 45-hour GPU quota).

---

## 3. Retrieving Output Artifacts

After the script completes, download the following output folder from `/kaggle/working/fallnet_out`:
1. `summary.jsonl` — Metrics summary for every seed, condition, and model.
2. `runs/*.npz` — Per-window test and validation predictions with metadata.
3. `to_put_on_pi/` — Deployment directory containing:
   - `fallnet_manual_int8_qop.onnx` (True INT8 Static PTQ model)
   - `fallnet_manual_int8dr.onnx` (True INT8 Dynamic model)
   - `fallnet_manual_fp32.onnx` (True FP32 model)
   - `X_test_sisfall.npy` & `y_test_sisfall.npy`
   - `norm_stats.npz`

---

## 4. Raspberry Pi 4 Benchmarking

Copy the contents of `to_put_on_pi/` along with `code/pi_benchmark.py` onto your Raspberry Pi 4.

### A. Pi Setup
```bash
sudo apt-get update && sudo apt-get install -y python3-pip python3-numpy
pip install onnx onnxruntime
```

### B. Run Benchmark
```bash
python3 pi_benchmark.py --trials 1000 --warmup 100 --out pi_benchmark_results.json
```

The script will automatically:
- Set CPU governor to `performance`.
- Log current frequency, CPU temperature, and `vcgencmd get_throttled`.
- Benchmark 1-thread and 4-thread execution for all models.
- Output high-precision latency statistics (mean, P95, P99) and exact weight memory footprint.

---

## 5. Generating Manuscript Tables

On your local workstation, run:
```bash
python -m experiments.make_tables --out_dir path/to/downloaded/fallnet_out
```

This will automatically format all publication-ready tables:
- **Table II**: Transfer Learning Ablation with Wilcoxon p-values and TOST equivalence testing.
- **Table III**: Quantization Benchmark comparing True INT8 vs Legacy INT8 vs FP32.
- **Table IV**: Pi 4 Deployment Benchmark across single-thread and multi-thread configurations.
- **Table V**: Baseline and Architectural Ablations (SE attention, BiGRU contribution, and size scaling).
- **Table VI**: Window Aggregation Sensitivity ($n \in \{1, 2, 3\}$ consecutive windows).
