# FallNet: Pre-training and Quantization of a Sub-20K-Parameter Fall Detector on Raspberry Pi 4

> **Paper**: *Pre-training and Quantization of a Sub-20K-Parameter Fall Detector on Raspberry Pi 4*  
> **Status**: Comprehensive experimental extension of the manuscript under review at *Journal of Edge Computing (JEC)*  
> **Target Release**: Preprint & Revised Manuscript Submission

---

## 1. Overview

FallNet is a compact, sub-20K-parameter neural network (~19.6K parameters) designed for wearable accelerometer-based fall detection:
- **Depthwise-separable 1D convolutions** (MobileNet-style feature extraction)
- **Squeeze-and-Excitation (SE) channel attention** for sensor axis recalibration
- **Bidirectional GRU** for capturing pre-impact, impact, and post-fall phases
- **Parameter budget strictly capped at $\le 19,935$ parameters** across all variants

This repository contains the overhauled research suite, addressing referee feedback on:
1. **BiGRU Readout**: Corrected concatenation of both forward and backward hidden states (`[h_fwd, h_bwd]`).
2. **True INT8 Quantization**: Audited graph export (`ManualBiGRU`) where recurrent operators are unrolled into standard quantizable GEMM/MatMul layers, achieving **86.5% true INT8 weight representation** (versus 18.4% in legacy models where the GRU remained in FP32).
3. **Statistical Power**: 10 independent random seeds, Wilcoxon signed-rank tests, and Two One-Sided Tests (TOST) for equivalence testing.
4. **Architectural Baselines & Ablations**: Parameter-matched `BaselineCNN` (~18.4K params), architectural component ablations (SE attention, BiGRU), and size scaling (FallNet-XS at ~5.2K, FallNet-S at ~10.7K, FallNet-Full at ~19.6K).
5. **Cross-Dataset Validation**: Multi-dataset evaluation on SisFall and KFall.
6. **Edge Hardware Benchmarking**: Benchmarking on a Raspberry Pi 4 Model B (4 GB) evaluating 1-thread vs 4-threads execution and CPU throttling telemetry.

---

## 2. Key Results

- **SisFall (subject-disjoint, 6 seeds):** **98.12% ± 0.69%** window-level accuracy, **0.9757 F1** (pretrained on UniMiB SHAR, cross-tested on KFall).
- **Raspberry Pi 4 (Cortex-A72, ONNX Runtime) quantization finding:** At sub-20K parameter scale, **FP32 was fastest (0.399 ms)** while **INT8 dynamic-range was slowest (0.912 ms)** — quantization overhead outweighed compute savings on this hardware/model scale.

---

## 3. Repository Structure

```
FallNet/
├── fallnet/                     # Core reusable library
│   ├── config.py                # Hyperparameters, splits, paths
│   ├── models.py                # FallNet, ManualBiGRU, BaselineCNN, scaled models
│   ├── data.py                  # SisFall, UniMiB, and KFall data loaders
│   ├── train.py                 # Training loops, mixed precision, fine-tuning recipes
│   ├── quant.py                 # ONNX export, quantization, and graph auditing
│   ├── evaluate.py              # Window & trial metrics, TOST, Wilcoxon, calibration
│   └── runner.py                # Resumable experiment execution & artifact logging
├── experiments/
│   ├── audit_quant_structure.py # Graph inspection verifying INT8 operator coverage
│   └── make_tables.py           # Automated manuscript table generator
├── tests/                       # Unit test suite (29 passing tests)
│   ├── test_models.py           # Model parameter counts, MACs, equivalence checks
│   └── test_evaluate.py         # Metric calculation, trial aggregation, TOST tests
├── code/
│   ├── kaggle_run_all.py        # Master pipeline script for Kaggle execution
│   └── pi_benchmark.py          # Benchmark suite for Raspberry Pi 4
├── docs/
│   ├── walkthrough.md           # Step-by-step reproduction and execution guide
│   ├── reviews/                 # Referee reports and architectural audits
│   └── submitted/               # Version of record submitted to JEC
└── images/                      # Generated figures and diagrams
```

---

## 4. Quick Start & Execution

For detailed instructions, refer to the [Walkthrough Guide](docs/walkthrough.md).

### Run Local Unit Tests:
```bash
python -m pytest tests -v
```

### Run Quantization Graph Audit:
```bash
python -m experiments.audit_quant_structure
```

### Execute on Kaggle:
Attach **SisFall**, **UniMiB SHAR**, and **KFall** datasets to a Kaggle GPU notebook, then run:
```bash
python code/kaggle_run_all.py
```

### Benchmark on Raspberry Pi 4:
Copy the exported `to_put_on_pi/` directory and `code/pi_benchmark.py` to the Pi, then run:
```bash
python3 pi_benchmark.py --trials 1000 --warmup 100
```

---

## 5. License

This project is made available for academic research and peer review.
