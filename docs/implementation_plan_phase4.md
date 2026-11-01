# Phase 4 — Raspberry Pi 4 Deployment Benchmarks & MCU Projections

This detailed plan covers the precise step-by-step execution for Phase 4. Because real hardware metrics (latency, RAM, power) depend entirely on the physical processor, these final benchmarks must be executed on your Raspberry Pi 4 (Cortex-A72).

## User Review Required

> [!IMPORTANT]
> Please review the corrected sequence of steps below, tailored specifically for the Raspberry Pi 4. You will be responsible for running the export cell on Kaggle, transferring the files to your Pi, and running the final benchmarking script.

## Step-by-Step Execution Plan

### Step 1: Export Data from Kaggle
Before leaving the Kaggle environment, you need to extract a test dataset and download your models. I will provide a Python cell to append to your notebook that does the following:
1. Extracts exactly **200 representative test windows** (100 ADL and 100 Falls).
2. Saves them as `sample_X_test.npy`.
You will then download the following four files to your computer:
*   `model_fp32.tflite`
*   `model_int8.tflite`
*   `model_int4.tflite`
*   `sample_X_test.npy`

### Step 2: Transfer to Raspberry Pi 4
1. Turn on your Raspberry Pi 4.
2. Create a new directory: `~/sisfall_benchmark/`.
3. Transfer all 4 files downloaded in Step 1 into this directory using SCP, a USB drive, or direct browser download.

### Step 3: Install Dependencies on Pi 4
You will need to install the correct dependencies. Since the standard `tflite-runtime` pip wheel can sometimes fail on Pi 4, the installation steps will be:
```bash
sudo apt-get update
sudo apt-get install python3-pip python3-numpy -y
# Attempt Coral repo installation to avoid wheel ABI mismatch
pip install tflite-runtime --extra-index-url https://google-coral.github.io/py-repo/ psutil numpy
```

### Step 4: Run the Benchmarking Script (`pi_benchmark.py`)
I will write a highly optimized Python script specifically for your Raspberry Pi 4 (Cortex-A72). The script will:
*   **Load Models:** Iteratively load the FP32, INT8, and INT4 models using `tflite_runtime` (with a fallback to full `tensorflow`).
*   **Measure Latency:** Perform **20 warm-up passes** for cache stability, followed by **600 timed passes** (cycling through the 200 windows 3 times). This ensures realistic cache variation.
*   **Measure Peak RAM:** Use `psutil` to track memory footprint before and during inference.
*   **Measure Power & Energy:** Since the Pi 4 does not expose per-rail current sensors like the Pi 5, the script will use a standard software interpolation method. It will sample the CPU load and map it between the Pi 4's published TDP (3W idle to 7W full load) to estimate power draw and energy per inference in millijoules (mJ).
*   **Export to Markdown:** The script will automatically generate the final Table 3 and save it as `pi_benchmark_results.json` and print a markdown-ready table.

### Step 5: MCU Projections (Table 5)
For Contribution C4, we will project performance onto Cortex-M4 and Cortex-M7:
1. I will provide a short Kaggle cell using `torchinfo` to calculate the exact **MAC count** of the `FallCNN`.
2. Using the MAC count, we will calculate the latency projection based on standard STM32 clock speeds (80 MHz and 216 MHz). This data will fill Table 5 of your paper.

## Open Questions

> [!WARNING]
> If you are ready, please approve this plan. I will immediately write the code for the Kaggle export cell (Step 1), the full `pi_benchmark.py` script (Step 4), and the MAC counting code (Step 5).

---
## Kaggle Code (Append to your Kaggle Notebook)

```python
# ============================================================
# CELL 27 — EXPORT TEST DATA FOR PI 4 BENCHMARK
# ============================================================
import numpy as np

print("\n" + "="*80)
print("  PHASE 4 PREP — Exporting Data for Pi 4 Benchmark")
print("="*80)

# Save 200 representative test windows (mix of ADL and fall)
# We'll cycle through these on the Pi for 600 total timed passes
adl_idx  = np.where(y_test == 0)[0][:100]
fall_idx = np.where(y_test == 1)[0][:100]
export_idx = np.concatenate([adl_idx, fall_idx])
np.random.shuffle(export_idx)

sample_windows = X_test[export_idx].astype(np.float32)
np.save('sample_X_test.npy', sample_windows)
print(f"Saved {len(sample_windows)} windows: {sample_windows.shape}")
print(f"ADL: {np.sum(y_test[export_idx]==0)}, Fall: {np.sum(y_test[export_idx]==1)}")
print("📁 Download: sample_X_test.npy, model_fp32.tflite, model_int8.tflite, model_int4.tflite")


# ============================================================
# CELL 28 — MAC COUNT & MCU PROJECTION (TABLE 5)
# ============================================================
# Requires: !pip install torchinfo
try:
    from torchinfo import summary
    
    print("\n" + "="*80)
    print("  MCU PROJECTIONS (Cortex-M4 / Cortex-M7)")
    print("="*80)

    model_mac = FallCNN(num_classes=1).to('cpu')
    model_mac.load_state_dict(torch.load('sisfall_pretrained_best.pth', map_location='cpu'))
    model_mac.eval()

    s = summary(model_mac, input_size=(1, 40, 3),
                col_names=["output_size", "num_params", "mult_adds"],
                verbose=0)
    total_macs = s.total_mult_adds
    print(f"Total MACs (Multiply-Accumulates): {total_macs:,}")
    
    # CMSIS-NN typically achieves 1 MAC per 2-4 cycles on Cortex-M. 
    # Using an optimistic 2 cycles/MAC for projection:
    cycles_per_mac = 2
    
    # Cortex-M4 (STM32F4) @ 80 MHz
    clock_m4 = 80_000_000 
    latency_m4 = (total_macs * cycles_per_mac) / clock_m4 * 1000
    
    # Cortex-M7 (STM32F7) @ 216 MHz
    clock_m7 = 216_000_000
    latency_m7 = (total_macs * cycles_per_mac) / clock_m7 * 1000
    
    print(f"\n  Projected Latency (Assuming {cycles_per_mac} cycles/MAC with CMSIS-NN):")
    print(f"  STM32F4 (Cortex-M4, 80 MHz):   {latency_m4:.2f} ms")
    print(f"  STM32F7 (Cortex-M7, 216 MHz):  {latency_m7:.2f} ms")
    
except ImportError:
    print("\n⚠ 'torchinfo' not installed. Run !pip install torchinfo to calculate MACs.")
```
