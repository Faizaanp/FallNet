# Generated Manuscript & Supplementary Tables (Single-Source Report)


---

*(No paired `sisfall` runs for readout=`hn` found yet.)*

---

### Table II-B — Transfer Redesign: K-Fold CV, Fine-Tuning Recipes, Low-Data Regimes & Readout Ablation

---

### Table III — Quantization & Graph Audit Benchmark (SisFall Test)
*(No ONNX/QAT evaluation runs found yet.)*

---

### Table IV — Raspberry Pi 4 Deployment Benchmark (Broadcom BCM2711, Cortex-A72)
*(Copy `pi_benchmark_results.json` from the Raspberry Pi 4 into the output directory to populate Table IV.)*

---

### Table V — Architectural Baselines, Component Ablations, Size Scaling & Analytical Hardware Profile
| Model / Ablation | Params | MACs | FP32 / INT8 Wt (KB) | Peak Act SRAM FP32/INT8 (KB) | Bytes Moved FP32/INT8 (KB) | STM32F407 168MHz Opt/Real (ms) | Window F1 | Window AUPRC | Trial F1 (n=2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FallNet (Full, Proposed) | 19,631 | 373,318 | 76.7 / 21.9 | 16.9 / 4.2 | 193.2 / 51.9 | 4.44 / 9.07 | *(ref only)* | — | — |
| FallNet-S (Scaled ~10.7K) | 10,651 | 201,503 | 41.6 / 12.4 | 12.2 / 3.0 | 127.6 / 34.5 | 2.40 / 4.81 | *(ref only)* | — | — |
| FallNet-XS (Scaled ~5.2K) | 5,219 | 99,259 | 20.4 / 6.5 | 8.4 / 2.1 | 80.5 / 21.9 | 1.18 / 2.34 | *(ref only)* | — | — |
| FallNet w/o SE Attention | 17,467 | 371,266 | 68.2 / 19.4 | 16.9 / 4.2 | 163.8 / 44.1 | 4.42 / 9.05 | *(ref only)* | — | — |
| FallNet w/o BiGRU | 12,323 | 181,510 | 48.1 / 14.2 | 16.9 / 4.2 | 156.6 / 42.1 | 2.16 / 2.16 | *(ref only)* | — | — |
| FallNet Standard-Conv (≤20K) | 16,668 | 378,658 | 65.1 / 18.0 | 11.2 / 2.8 | 130.6 / 35.0 | 4.51 / 7.15 | *(ref only)* | — | — |
| FallNet Standard-Conv (Unscaled Ref) | 31,487 | 721,278 | 123.0 / 33.2 | 16.9 / 4.2 | 217.3 / 57.6 | 8.59 / 13.22 | *(ref only)* | — | — |
| BaselineCNN (Plain 1D-CNN) | 18,441 | 445,216 | 72.0 / 19.4 | 15.0 / 3.8 | 136.7 / 36.1 | 5.30 / 5.30 | *(ref only)* | — | — |
| CNN-BiLSTM (Duan-style ≤20K) | 17,573 | 410,128 | 68.6 / 18.9 | 11.2 / 2.8 | 118.7 / 32.0 | 4.88 / 8.78 | *(ref only)* | — | — |

---

### Table VI — Consecutive-Window Aggregation Sensitivity (n ∈ {1, 2, 3}, N = 788 Trials)
| Model / Variant | n_consec | Acc (0.5) | F1 (0.5) | Sens (0.5) | Spec (0.5) | FA/hr (0.5) | F1 (Val-Opt) | FA/hr (Val-Opt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

---

### Table VII — Cross-Dataset (KFall Control Source), Cohort, Per-ADL Error & Robustness Analysis
