# Generated Manuscript & Supplementary Tables (Single-Source Report)


---

### Table II — Transfer Learning Ablation (SisFall Test, n = 10 seeds, readout = `hn`)

#### A. Threshold-Free & Calibration Metrics (Window-Level)
| Condition | AUROC | AUPRC | ECE |
|---|---:|---:|---:|
| Scratch (No pre-train) | 0.9554 ± 0.0038 | 0.8870 ± 0.0073 | 0.0480 ± 0.0142 |
| Pre-trained (UniMiB) | 0.9563 ± 0.0036 | 0.8889 ± 0.0079 | 0.0465 ± 0.0094 |
| **Δ (pretrain − scratch)** | 0.0009 ± 0.0034 | **0.0018 ± 0.0070** (p=0.432) | -0.0014 ± 0.0189 |

#### B. Window-Level (Fixed Threshold = 0.5)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision |
|---|---:|---:|---:|---:|---:|
| Scratch | 89.24 ± 0.58% | 0.7493 ± 0.0143 | 0.6910 ± 0.0351 | 0.9536 ± 0.0127 | 0.8215 ± 0.0356 |
| Pre-trained | 89.24 ± 0.72% | 0.7469 ± 0.0168 | 0.6825 ± 0.0335 | 0.9561 ± 0.0126 | 0.8278 ± 0.0377 |
| **Δ (pretrain − scratch)** | -0.00 ± 0.86% | -0.0023 ± 0.0152 | -0.0085 ± 0.0449 | 0.0025 ± 0.0208 | 0.0064 ± 0.0615 |
| Wilcoxon two-sided p | 0.922 | 0.625 | 0.652 | 1.000 | 1.000 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0026, 90% CI = [-0.0112, +0.0065], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

#### C. Window-Level (Validation F1-Optimal Threshold)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision |
|---|---:|---:|---:|---:|---:|
| Scratch | 89.26 ± 0.68% | 0.7774 ± 0.0135 | 0.8054 ± 0.0280 | 0.9191 ± 0.0108 | 0.7522 ± 0.0217 |
| Pre-trained | 89.21 ± 0.77% | 0.7763 ± 0.0150 | 0.8041 ± 0.0286 | 0.9188 ± 0.0120 | 0.7514 ± 0.0237 |
| **Δ (pretrain − scratch)** | -0.05 ± 0.88% | -0.0011 ± 0.0174 | -0.0013 ± 0.0468 | -0.0003 ± 0.0184 | -0.0008 ± 0.0340 |
| Wilcoxon two-sided p | 0.922 | 0.695 | 0.846 | 1.000 | 0.922 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0037, 90% CI = [-0.0112, +0.0090], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

#### D. Window-Level (Matched 95% Validation Sensitivity Threshold)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision |
|---|---:|---:|---:|---:|---:|
| Scratch | 82.23 ± 1.90% | 0.7157 ± 0.0205 | 0.9572 ± 0.0095 | 0.7813 ± 0.0259 | 0.5721 ± 0.0268 |
| Pre-trained | 81.75 ± 1.68% | 0.7116 ± 0.0177 | 0.9638 ± 0.0123 | 0.7731 ± 0.0247 | 0.5646 ± 0.0261 |
| **Δ (pretrain − scratch)** | -0.48 ± 2.14% | -0.0041 ± 0.0224 | 0.0066 ± 0.0140 | -0.0082 ± 0.0314 | -0.0074 ± 0.0328 |
| Wilcoxon two-sided p | 0.375 | 0.375 | 0.201 | 0.322 | 0.322 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0259, 90% CI = [-0.0171, +0.0089], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

#### E. Primary Endpoint: Trial-Level (≥2 Consecutive Windows, Threshold = 0.5)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision | FA/hr |
|---|---:|---:|---:|---:|---:|---:|
| Scratch | 98.48 ± 0.41% | 0.9801 ± 0.0053 | 0.9933 ± 0.0085 | 0.9796 ± 0.0068 | 0.9675 ± 0.0103 | 9.77 ± 3.52 |
| Pre-trained | 98.59 ± 0.81% | 0.9817 ± 0.0103 | 0.9940 ± 0.0059 | 0.9810 ± 0.0121 | 0.9699 ± 0.0185 | 8.54 ± 3.62 |
| **Δ (pretrain − scratch)** | 0.11 ± 1.00% | 0.0015 ± 0.0128 | 0.0007 ± 0.0113 | 0.0014 ± 0.0152 | 0.0024 ± 0.0233 | -1.23 ± 5.96 |
| Wilcoxon two-sided p | 0.754 | 0.625 | 1.000 | 0.840 | 0.695 | 0.570 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0007, 90% CI = [-0.0059, +0.0090], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

#### F. Trial-Level (≥2 Consecutive Windows, Validation F1-Optimal Threshold)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision | FA/hr |
|---|---:|---:|---:|---:|---:|---:|
| Scratch | 97.12 ± 0.38% | 0.9632 ± 0.0047 | 0.9963 ± 0.0046 | 0.9559 ± 0.0064 | 0.9323 ± 0.0091 | 14.36 ± 2.76 |
| Pre-trained | 97.23 ± 0.46% | 0.9646 ± 0.0057 | 0.9966 ± 0.0045 | 0.9576 ± 0.0080 | 0.9347 ± 0.0115 | 14.06 ± 3.03 |
| **Δ (pretrain − scratch)** | 0.11 ± 0.61% | 0.0014 ± 0.0075 | 0.0003 ± 0.0070 | 0.0016 ± 0.0107 | 0.0024 ± 0.0154 | -0.31 ± 5.49 |
| Wilcoxon two-sided p | 0.586 | 0.492 | 0.844 | 0.742 | 0.557 | 0.770 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0000, 90% CI = [-0.0029, +0.0058], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

*Subject-cluster paired bootstrap (2,000 resamples over test subjects): 10-seed ensemble ΔF1_trial = +0.0000, 95% CI = [+0.0000, +0.0000] (representative export checkpoint seed 0: ΔF1_trial = +0.0161, 95% CI = [+0.0076, +0.0362]).*

---

### Table II-B — Transfer Redesign: K-Fold CV, Fine-Tuning Recipes, Low-Data Regimes & Readout Ablation

#### 1. BiGRU Readout Ablation (`hn` Concatenated Final States vs Legacy `last` Step)
*Stage 1 UniMiB-SHAR Pre-Training (10 seeds): Corrected `hn` 17-Class Val Acc = 89.12 ± 1.11%, 17-Class Test Acc = **88.74 ± 1.13%**, Binary Fall-vs-ADL Test Acc = **98.76 ± 0.34%** (F1 = 0.9820 ± 0.0050) vs. Legacy `last` 17-Class Val Acc = 86.58 ± 1.35%, 17-Class Test Acc = **86.92 ± 1.66%**, Binary Fall-vs-ADL Test Acc = **98.75 ± 0.29%** (F1 = 0.9819 ± 0.0043).*
| Readout | Condition | Seeds | Window F1 | Window Sens | Window AUPRC | Trial Acc (n=2) | Trial F1 (n=2) |
|---|---|---:|---:|---:|---:|---:|---:|
| Corrected `hn` | Corrected `hn` (`[h_fwd, h_bwd]`) | 10 | 0.7493 ± 0.0143 | 0.6910 ± 0.0351 | 0.8870 ± 0.0073 | 98.48 ± 0.41% | 0.9801 ± 0.0053 |
| Legacy `last` | Legacy `last` (`out[:, -1, :]`) | 10 | 0.7413 ± 0.0105 | 0.6763 ± 0.0218 | 0.8803 ± 0.0081 | 98.64 ± 0.37% | 0.9823 ± 0.0048 |
| Corrected `hn` | Corrected `hn` (Pre-trained) | 10 | 0.7469 ± 0.0168 | 0.6825 ± 0.0335 | 0.8889 ± 0.0079 | 98.59 ± 0.81% | 0.9817 ± 0.0103 |
| Legacy `last` | Legacy `last` (Pre-trained) | 10 | 0.7542 ± 0.0127 | 0.6941 ± 0.0205 | 0.8917 ± 0.0080 | 98.86 ± 0.34% | 0.9851 ± 0.0045 |

*Paired Δ(hn − last), scratch, 10 matched seeds, Window F1: +0.0080 ± 0.0151 (Wilcoxon p = 0.105).*

*Paired Δ(hn − last), scratch, 10 matched seeds, Trial Acc (n=2): -0.0016 ± 0.0068 (Wilcoxon p = 0.479).*

#### 2. Stratified 5-Fold Subject-Independent Cross-Validation (38 Subjects)
| Condition | Folds | Window F1 | Window AUPRC | Trial Acc (n=2) | Trial F1 (n=2) | Trial Sens | Trial Spec |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch (5-fold CV) | 5 | 0.7579 ± 0.0187 | 0.8847 ± 0.0124 | 98.45 ± 0.41% | 0.9807 ± 0.0047 | 0.9861 ± 0.0117 | 0.9838 ± 0.0095 |
| Pre-trained (5-fold CV) | 5 | 0.7627 ± 0.0103 | 0.8859 ± 0.0083 | 98.47 ± 0.57% | 0.9811 ± 0.0062 | 0.9915 ± 0.0111 | 0.9806 ± 0.0053 |

#### 3. Fine-Tuning Recipe Comparison (Pre-trained UniMiB → SisFall)
| Recipe | Seeds | Window F1 | Window AUPRC | Trial Acc (n=2) | Trial F1 (n=2) | FA/hr |
|---|---:|---:|---:|---:|---:|---:|
| `full` | 5 | 0.7411 ± 0.0116 | 0.8855 ± 0.0083 | 98.63 ± 1.02% | 0.9822 ± 0.0130 | 9.65 ± 4.80 |
| `freeze10` | 5 | 0.7436 ± 0.0118 | 0.8874 ± 0.0101 | 98.88 ± 0.30% | 0.9854 ± 0.0039 | 6.74 ± 2.13 |
| `frozen_cnn` | 5 | 0.7047 ± 0.0116 | 0.8589 ± 0.0142 | 98.68 ± 0.33% | 0.9826 ± 0.0044 | 7.81 ± 2.82 |
| `linear_probe` | 5 | 0.5807 ± 0.0142 | 0.7546 ± 0.0152 | 94.34 ± 1.59% | 0.9200 ± 0.0237 | 1.61 ± 0.83 |
| `lowlr_backbone` | 5 | 0.7299 ± 0.0137 | 0.8775 ± 0.0085 | 98.83 ± 0.36% | 0.9847 ± 0.0048 | 6.59 ± 2.63 |

#### 4. Low-Data Regime Transfer (10%, 25%, 50% of SisFall Training Subjects)
| Training Subjects Fraction | Scratch Window F1 | Pre-trained Window F1 | Scratch Trial F1 | Pre-trained Trial F1 | Δ Trial F1 |
|---:|---:|---:|---:|---:|---:|
| 10% (3 subj) | 0.6543 ± 0.0216 | 0.6473 ± 0.0102 | 0.9647 ± 0.0095 | 0.9715 ± 0.0099 | +0.0068 |
| 25% (6 subj) | 0.6901 ± 0.0137 | 0.6812 ± 0.0223 | 0.9820 ± 0.0032 | 0.9726 ± 0.0133 | -0.0094 |
| 50% (12 subj) | 0.7194 ± 0.0267 | 0.7178 ± 0.0211 | 0.9776 ± 0.0148 | 0.9746 ± 0.0097 | -0.0030 |

---

### Table III — Quantization & Graph Audit Benchmark (SisFall Test)
| Variant | File (KB) | INT8 Weight Share | Native GRU Op | Win F1 (0.5) | Win Sens | Win Spec | Win AUPRC | Trial Acc (n=2) | Trial F1 (n=2) | Trial Sens | Trial Spec |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| True FP32 (ManualBiGRU) | 276.1 | 0.0% | No (Quantized) | 0.7563 | 0.6691 | 0.9696 | 0.8966 | 99.24% | 0.9900 | 0.9966 | 0.9898 |
| True INT8 Static (QOp Per-Tensor) | 477.4 | 85.9% | No (Quantized) | 0.7392 | 0.6878 | 0.9474 | 0.8771 | 99.11% | 0.9884 | 0.9966 | 0.9878 |
| True INT8 Static (QOp Per-Channel) | 480.3 | 78.5% | No (Quantized) | 0.7493 | 0.6799 | 0.9590 | 0.8804 | 99.24% | 0.9900 | 0.9966 | 0.9898 |
| True INT8 Static (QDQ Per-Channel) | 682.0 | 76.5% | No (Quantized) | 0.6597 | 0.5681 | 0.9531 | 0.7820 | 96.19% | 0.9505 | 0.9664 | 0.9592 |
| True INT8-DR (Dynamic) | 267.4 | 88.3% | No (Quantized) | 0.7459 | 0.6763 | 0.9584 | 0.8839 | 98.86% | 0.9851 | 0.9966 | 0.9837 |
| Legacy FP32 (Native GRU Op) | 83.3 | 0.0% | Yes (FP32 GRU) | 0.7563 | 0.6691 | 0.9696 | 0.8966 | 99.24% | 0.9900 | 0.9966 | 0.9898 |
| Legacy INT8 Static (v1, FP32 GRU) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7454 | 0.6756 | 0.9584 | 0.8813 | 99.37% | 0.9917 | 0.9966 | 0.9918 |
| Legacy INT8-DR (v1, FP32 GRU) | 69.7 | 17.8% | Yes (FP32 GRU) | 0.7516 | 0.6676 | 0.9669 | 0.8952 | 99.11% | 0.9884 | 0.9966 | 0.9878 |
| QAT (cnn_only, seed 0) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7318 | 0.6128 | 0.9812 | 0.8842 | 99.24% | 0.9900 | 0.9933 | 0.9918 |
| QAT (full_manual, seed 0) | 477.3 | 85.9% | No (Quantized) | 0.7283 | 0.6309 | 0.9691 | 0.8750 | 99.11% | 0.9884 | 0.9966 | 0.9878 |
| QAT (cnn_only, seed 1) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7195 | 0.6092 | 0.9744 | 0.8753 | 98.98% | 0.9867 | 0.9933 | 0.9878 |
| QAT (full_manual, seed 1) | 476.8 | 85.9% | No (Quantized) | 0.7090 | 0.5840 | 0.9807 | 0.8735 | 99.24% | 0.9899 | 0.9866 | 0.9959 |
| QAT (cnn_only, seed 2) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7206 | 0.6200 | 0.9693 | 0.8709 | 99.11% | 0.9884 | 0.9966 | 0.9878 |
| QAT (full_manual, seed 2) | 477.1 | 85.9% | No (Quantized) | 0.7254 | 0.6352 | 0.9647 | 0.8670 | 99.24% | 0.9900 | 0.9966 | 0.9898 |
| QAT (cnn_only, seed 3) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7294 | 0.6597 | 0.9547 | 0.8697 | 98.86% | 0.9851 | 1.0000 | 0.9816 |
| QAT (full_manual, seed 3) | 477.3 | 85.9% | No (Quantized) | 0.7297 | 0.6345 | 0.9682 | 0.8779 | 98.98% | 0.9868 | 1.0000 | 0.9837 |
| QAT (cnn_only, seed 4) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7233 | 0.6078 | 0.9779 | 0.8788 | 98.98% | 0.9866 | 0.9866 | 0.9918 |
| QAT (full_manual, seed 4) | 477.1 | 85.9% | No (Quantized) | 0.7234 | 0.6316 | 0.9652 | 0.8708 | 98.98% | 0.9866 | 0.9899 | 0.9898 |
| **QAT (`cnn_only`, Mean ± SD)** (n=5) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7249 ± 0.0054 | 0.6219 ± 0.0216 | 0.9715 ± 0.0104 | 0.8758 ± 0.0059 | 99.04 ± 0.14% | 0.9873 ± 0.0019 | 0.9940 ± 0.0050 | 0.9882 ± 0.0042 |
| **QAT (`full_manual`, Mean ± SD)** (n=5) | 477.1 | 85.9% | No (Quantized) | 0.7231 ± 0.0083 | 0.6232 ± 0.0220 | 0.9696 ± 0.0065 | 0.8728 ± 0.0042 | 99.11 ± 0.13% | 0.9883 ± 0.0016 | 0.9940 ± 0.0055 | 0.9894 ± 0.0044 |

#### Table III-B — Per-Block Quantization Sensitivity (Single Block Quantized to INT8, Others FP32)
*FP32 Baseline Window F1 = 0.7563, AUPRC = 0.8966*
| Architectural Block | Quantized Nodes | Block INT8 Share | Window F1 | ΔF1 vs FP32 | Window AUPRC | ΔAUPRC |
|---|---:|---:|---:|---:|---:|---:|
| `conv1` | 2 | 0.2% | 0.7469 | -0.0094 | 0.8891 | -0.0075 |
| `conv2` | 2 | 2.9% | 0.7530 | -0.0033 | 0.8911 | -0.0055 |
| `conv3` | 2 | 6.3% | 0.7532 | -0.0031 | 0.8950 | -0.0015 |
| `se1` | 2 | 0.9% | 0.7550 | -0.0013 | 0.8964 | -0.0002 |
| `se2` | 2 | 1.9% | 0.7555 | -0.0008 | 0.8963 | -0.0003 |
| `gru_input_proj` | 2 | 14.4% | 0.7591 | +0.0028 | 0.8970 | +0.0004 |
| `gru_recurrent_proj` | 40 | 2.8% | 0.7548 | -0.0015 | 0.8964 | -0.0001 |
| `classifier` | 2 | 0.9% | 0.7558 | -0.0006 | 0.8917 | -0.0049 |

---

### Table IV — Raspberry Pi 4 Deployment Benchmark (Broadcom BCM2711, Cortex-A72)
*(Copy `pi_benchmark_results.json` from the Raspberry Pi 4 into the output directory to populate Table IV.)*

---

### Table V — Architectural Baselines, Component Ablations, Size Scaling & Analytical Hardware Profile
| Model / Ablation | Params | MACs | FP32 / INT8 Wt (KB) | Peak Act SRAM FP32/INT8 (KB) | Bytes Moved FP32/INT8 (KB) | STM32F407 168MHz Opt/Real (ms) | Window F1 | Window AUPRC | Trial F1 (n=2) | Trial Acc (n=2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FallNet (Full, Proposed) | 19,631 | 373,318 | 76.7 / 21.9 | 16.9 / 4.2 | 193.2 / 51.9 | 4.44 / 9.07 | 0.7493 ± 0.0143 | 0.8870 ± 0.0073 | 0.9801 ± 0.0053 | 98.48 ± 0.41% |
| FallNet-S (Scaled ~10.7K) | 10,651 | 201,503 | 41.6 / 12.4 | 12.2 / 3.0 | 127.6 / 34.5 | 2.40 / 4.81 | 0.7472 ± 0.0162 | 0.8859 ± 0.0118 | 0.9829 ± 0.0070 | 98.69 ± 0.54% |
| FallNet-XS (Scaled ~5.2K) | 5,219 | 99,259 | 20.4 / 6.5 | 8.4 / 2.1 | 80.5 / 21.9 | 1.18 / 2.34 | 0.7349 ± 0.0147 | 0.8787 ± 0.0101 | 0.9835 ± 0.0062 | 98.74 ± 0.47% |
| FallNet w/o SE Attention | 17,467 | 371,266 | 68.2 / 19.4 | 16.9 / 4.2 | 163.8 / 44.1 | 4.42 / 9.05 | 0.7452 ± 0.0147 | 0.8875 ± 0.0063 | 0.9826 ± 0.0045 | 98.67 ± 0.34% |
| FallNet w/o BiGRU | 12,323 | 181,510 | 48.1 / 14.2 | 16.9 / 4.2 | 156.6 / 42.1 | 2.16 / 2.16 | 0.7416 ± 0.0175 | 0.8780 ± 0.0097 | 0.9834 ± 0.0031 | 98.73 ± 0.24% |
| FallNet Standard-Conv (≤20K) | 16,668 | 378,658 | 65.1 / 18.0 | 11.2 / 2.8 | 130.6 / 35.0 | 4.51 / 7.15 | 0.7568 ± 0.0085 | 0.8910 ± 0.0040 | 0.9847 ± 0.0042 | 98.83 ± 0.32% |
| FallNet Standard-Conv (Unscaled Ref) | 31,487 | 721,278 | 123.0 / 33.2 | 16.9 / 4.2 | 217.3 / 57.6 | 8.59 / 13.22 | *(ref only)* | — | — | — |
| BaselineCNN (Plain 1D-CNN) | 18,441 | 445,216 | 72.0 / 19.4 | 15.0 / 3.8 | 136.7 / 36.1 | 5.30 / 5.30 | 0.7524 ± 0.0133 | 0.8848 ± 0.0067 | 0.9808 ± 0.0037 | 98.54 ± 0.28% |
| CNN-BiLSTM (Duan-style ≤20K) | 17,573 | 410,128 | 68.6 / 18.9 | 11.2 / 2.8 | 118.7 / 32.0 | 4.88 / 8.78 | 0.7595 ± 0.0125 | 0.8955 ± 0.0066 | 0.9853 ± 0.0033 | 98.87 ± 0.26% |
| Random Forest (36 Engineered Features) | — | — | — | — | — | — | 0.7647 ± 0.0018 | 0.8688 ± 0.0013 | 0.9688 ± 0.0014 | 97.58 ± 0.11% |
| Peak-|a| Threshold Detector | — | — | — | — | — | — | 0.4213 | 0.4288 | 0.8158 | 83.38% |

---

### Table VI — Consecutive-Window Aggregation Sensitivity (n ∈ {1, 2, 3}, N = 788 Trials)
| Model / Variant | n_consec | Acc (0.5) | F1 (0.5) | Sens (0.5) | Spec (0.5) | FA/hr (0.5) | F1 (Val-Opt) | FA/hr (Val-Opt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sisfall_baseline_cnn_s0` | 1 | 92.01% | 0.9044 | 1.0000 | 0.8714 | 35.24 | 0.7760 | 80.43 |
| `sisfall_baseline_cnn_s0` | 2 | 98.98% | 0.9866 | 0.9899 | 0.9898 | 9.19 | 0.9688 | 13.79 |
| `sisfall_baseline_cnn_s0` | 3 | 92.26% | 0.8877 | 0.8087 | 0.9918 | 4.98 | 0.9293 | 6.13 |
| `sisfall_pt_hn_s0` | 1 | 91.37% | 0.8976 | 1.0000 | 0.8612 | 35.62 | 0.7873 | 76.60 |
| `sisfall_pt_hn_s0` | 2 | 99.24% | 0.9900 | 0.9966 | 0.9898 | 3.06 | 0.9582 | 11.87 |
| `sisfall_pt_hn_s0` | 3 | 90.86% | 0.8647 | 0.7718 | 0.9918 | 1.53 | 0.9274 | 2.30 |
| `sisfall_sc_hn_s0` | 1 | 84.52% | 0.8301 | 1.0000 | 0.7510 | 65.88 | 0.7926 | 80.81 |
| `sisfall_sc_hn_s0` | 2 | 97.97% | 0.9739 | 1.0000 | 0.9673 | 14.55 | 0.9597 | 17.62 |
| `sisfall_sc_hn_s0` | 3 | 92.51% | 0.8929 | 0.8255 | 0.9857 | 6.51 | 0.9133 | 8.04 |
| `True FP32 (ManualBiGRU)` | 1 | 91.37% | 0.8976 | 1.0000 | 0.8612 | 35.62 | 0.7873 | 76.60 |
| `True FP32 (ManualBiGRU)` | 2 | 99.24% | 0.9900 | 0.9966 | 0.9898 | 3.06 | 0.9582 | 11.87 |
| `True FP32 (ManualBiGRU)` | 3 | 90.86% | 0.8647 | 0.7718 | 0.9918 | 1.53 | 0.9274 | 2.30 |
| `True INT8 Static (QOp Per-Tensor)` | 1 | 87.82% | 0.8613 | 1.0000 | 0.8041 | 53.24 | 0.8011 | 76.98 |
| `True INT8 Static (QOp Per-Tensor)` | 2 | 99.11% | 0.9884 | 0.9966 | 0.9878 | 4.98 | 0.9754 | 8.04 |
| `True INT8 Static (QOp Per-Tensor)` | 3 | 90.86% | 0.8636 | 0.7651 | 0.9959 | 1.15 | 0.9170 | 1.15 |
| `True INT8-DR (Dynamic)` | 1 | 88.45% | 0.8675 | 1.0000 | 0.8143 | 47.87 | 0.7592 | 93.45 |
| `True INT8-DR (Dynamic)` | 2 | 98.86% | 0.9851 | 0.9966 | 0.9837 | 5.36 | 0.9582 | 14.17 |
| `True INT8-DR (Dynamic)` | 3 | 90.61% | 0.8604 | 0.7651 | 0.9918 | 1.53 | 0.9368 | 2.68 |
| `qat_cnn_only_s0` | 1 | 94.16% | 0.9283 | 1.0000 | 0.9061 | 23.75 | 0.7968 | 75.45 |
| `qat_cnn_only_s0` | 2 | 99.24% | 0.9900 | 0.9933 | 0.9918 | 1.91 | 0.9612 | 12.26 |
| `qat_cnn_only_s0` | 3 | 87.56% | 0.8032 | 0.6711 | 1.0000 | 0.00 | 0.9326 | 1.53 |
| `qat_full_manual_s0` | 1 | 92.13% | 0.9058 | 1.0000 | 0.8735 | 36.77 | 0.7720 | 86.56 |
| `qat_full_manual_s0` | 2 | 99.11% | 0.9884 | 0.9966 | 0.9878 | 5.74 | 0.9581 | 15.32 |
| `qat_full_manual_s0` | 3 | 88.32% | 0.8196 | 0.7013 | 0.9939 | 1.53 | 0.9217 | 5.74 |

---

### Table VII — Cross-Dataset (KFall Control Source), Cohort, Per-ADL Error & Robustness Analysis

#### 1. KFall In-Domain & Waist-to-Waist Control-Source Transfer (KFall → SisFall)
| Experiment | Seeds | Window F1 | Window AUPRC | Trial Acc (n=2) | Trial F1 (n=2) | Trial Sens | Trial Spec |
|---|---:|---:|---:|---:|---:|---:|---:|
| KFall In-Domain (Scratch) | 10 | 0.9877 ± 0.0032 | 0.9985 ± 0.0003 | 99.93 ± 0.11% | 0.9993 ± 0.0011 | 0.9986 ± 0.0022 | 1.0000 ± 0.0000 |
| SisFall Fine-Tuned from KFall (Waist Control Source) | 10 | 0.7543 ± 0.0180 | 0.8882 ± 0.0099 | 98.62 ± 0.42% | 0.9820 ± 0.0055 | 0.9956 ± 0.0065 | 0.9804 ± 0.0050 |
| Zero-Shot (SisFall → KFall) | 5 | 0.8977 ± 0.0114 | 0.9747 ± 0.0023 | 96.12 ± 0.84% | 0.9597 ± 0.0083 | 0.9607 ± 0.0075 | 0.9617 ± 0.0203 |
| Zero-Shot (KFall → SisFall) | 5 | 0.6454 ± 0.0067 | 0.7563 ± 0.0058 | 94.82 ± 0.71% | 0.9352 ± 0.0082 | 0.9866 ± 0.0089 | 0.9249 ± 0.0142 |
| Zero-Shot Cross-Dataset (Pooled) | 10 | 0.7715 ± 0.1333 | 0.8655 ± 0.1152 | 95.47 ± 1.00% | 0.9475 ± 0.0151 | 0.9737 ± 0.0157 | 0.9433 ± 0.0255 |

#### 2. SisFall Demographic Cohort Performance (Young `SA` vs Elderly `SE`, Trial n=2)
*SisFall elderly participants in the test split (`SE13–SE15`) performed ADLs only (no fall trials): sensitivity / F1 / precision are undefined (n/a) and only specificity / accuracy are reported for them.*
| Cohort / Condition | Trials (Falls) | Accuracy | F1 | Sensitivity | Specificity | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Young (Pre-trained Seed 0) | 612 (298) | 99.35% | 0.9933 | 0.9966 | 0.9904 | 0.9900 |
| Elderly (Pre-trained Seed 0) | 176 (0) | 98.86% | n/a | n/a | 0.9886 | n/a |
| Young — Pre-trained (10-Seed Mean ± SD) | 612 (298) | 98.73 ± 0.79% | 0.9870 ± 0.0079 | 0.9940 ± 0.0059 | 0.9809 ± 0.0134 | 0.9803 ± 0.0135 |
| Elderly — Pre-trained (10-Seed Mean ± SD) | 176 (0) | 98.12 ± 1.26% | n/a | n/a | 0.9812 ± 0.0126 | n/a |
| Young — Scratch (10-Seed Mean ± SD) | 612 (298) | 98.59 ± 0.34% | 0.9857 ± 0.0034 | 0.9933 ± 0.0085 | 0.9790 ± 0.0092 | 0.9783 ± 0.0091 |
| Elderly — Scratch (10-Seed Mean ± SD) | 176 (0) | 98.07 ± 0.81% | n/a | n/a | 0.9807 ± 0.0081 | n/a |

#### 3A. Per-ADL False-Positive Breakdown Across 10 Seeds (Test Set ADL Activities D01–D19, n=2, τ=0.5)
| ADL Code | Activity Description | Trials / Seed | Pre-trained FP Rate (Mean ± SD) | Pre-trained Total FP (10 Seeds) | Pre-trained Seed 0 FP | Scratch FP Rate (Mean ± SD) | Scratch Total FP (10 Seeds) | Scratch Seed 0 FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `D01` | Walking slowly (100 s) | 7 | 51.4 ± 18.1% | 36 / 70 | 3 / 7 | 41.4 ± 14.2% | 29 / 70 | 4 / 7 |
| `D02` | Walking quickly (100 s) | 7 | 28.6 ± 0.0% | 20 / 70 | 2 / 7 | 24.3 ± 6.9% | 17 / 70 | 2 / 7 |
| `D03` | Jogging slowly (100 s) | 7 | 0.0 ± 0.0% | 0 / 70 | 0 / 7 | 4.3 ± 6.9% | 3 / 70 | 1 / 7 |
| `D04` | Jogging quickly (100 s) | 6 | 0.0 ± 0.0% | 0 / 60 | 0 / 6 | 1.7 ± 5.3% | 1 / 60 | 0 / 6 |
| `D05` | Walking upstairs and downstairs slowly | 35 | 0.9 ± 1.9% | 3 / 350 | 0 / 35 | 1.1 ± 2.0% | 4 / 350 | 0 / 35 |
| `D11` | Sitting a moment, trying to get up, collapse into chair | 35 | 3.4 ± 7.4% | 12 / 350 | 0 / 35 | 4.6 ± 4.7% | 16 / 350 | 4 / 35 |
| `D12` | Sitting a moment, lying slowly, wait, sit again | 35 | 0.0 ± 0.0% | 0 / 350 | 0 / 35 | 0.3 ± 0.9% | 1 / 350 | 0 / 35 |
| `D13` | Sitting a moment, lying quickly, wait, sit again | 20 | 0.0 ± 0.0% | 0 / 200 | 0 / 20 | 1.0 ± 2.1% | 2 / 200 | 0 / 20 |
| `D14` | Lying on back, change to lateral position, wait, return | 35 | 0.3 ± 0.9% | 1 / 350 | 0 / 35 | 0.3 ± 0.9% | 1 / 350 | 0 / 35 |
| `D16` | Standing, slowly bending without bending knees, getting up | 35 | 0.9 ± 2.7% | 3 / 350 | 0 / 35 | 1.7 ± 2.8% | 6 / 350 | 3 / 35 |
| `D17` | Standing, get into a car, remain seated, and get out | 34 | 0.9 ± 2.0% | 3 / 340 | 0 / 34 | 0.0 ± 0.0% | 0 / 340 | 0 / 34 |
| `D18` | Stumble while walking | 20 | 7.5 ± 6.8% | 15 / 200 | 0 / 20 | 10.0 ± 7.1% | 20 / 200 | 2 / 20 |
| **All ADLs (`D01–D19`)** | **Total across all 19 ADL categories** | **490** | **1.90 ± 1.21%** | **93 / 4900** | **5 / 490** | **2.04 ± 0.68%** | **100 / 4900** | **16 / 490** |

*Zero-FP ADL Categories (0.0 ± 0.0% false alarms across all 10 seeds): Pre-trained achieves zero false alarms on **11/19** ADL types (`D03`, `D04`, `D06`, `D07`, `D08`, `D09`, `D10`, `D12`, `D13`, `D15`, `D19`); Scratch achieves zero false alarms on **8/19** ADL types (`D06`, `D07`, `D08`, `D09`, `D10`, `D15`, `D17`, `D19`). Note that `D01` and `D02` are continuous 100-second locomotion recordings (1 trial per test subject = 7 trials total, ~49 windows/trial), so any single two-window alarm during a 100 s walk flags the trial; among short high-impact ADLs (20–35 trials/seed), false alarms concentrate in `D18` (stumble while walking) and `D11` (collapsing into a chair).*

#### 3B. Per-Fall-Category (`F01–F15`) Trial Sensitivity Breakdown Across 10 Seeds (n=2, τ=0.5)
| Fall Code | Fall Biomechanics Description | Trials / Seed | Pre-trained Sens (Mean ± SD) | Pre-trained Seed 0 (TP / N) | Pre-trained Missed (10 Seeds) | Scratch Sens (Mean ± SD) | Scratch Seed 0 (TP / N) | Scratch Missed (10 Seeds) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `F01` | Fall forward while walking caused by a slip | 19 | 100.0 ± 0.0% | 19 / 19 | 0 / 190 | 100.0 ± 0.0% | 19 / 19 | 0 / 190 |
| `F02` | Fall backward while walking caused by a slip | 20 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 |
| `F03` | Lateral fall while walking caused by a slip | 20 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 |
| `F04` | Fall forward while walking caused by a trip | 20 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 |
| `F05` | Fall forward while jogging caused by a trip | 20 | 96.5 ± 5.8% | 20 / 20 | 7 / 200 | 95.5 ± 6.4% | 20 / 20 | 9 / 200 |
| `F06` | Vertical (syncope) fall while walking | 20 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 |
| `F07` | Fall while walking, dampening impact with hands on table | 20 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 | 98.5 ± 3.4% | 20 / 20 | 3 / 200 |
| `F08` | Fall forward when trying to get up | 20 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 |
| `F09` | Lateral fall when trying to get up | 20 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 |
| `F10` | Fall forward when trying to sit down | 19 | 100.0 ± 0.0% | 19 / 19 | 0 / 190 | 100.0 ± 0.0% | 19 / 19 | 0 / 190 |
| `F11` | Fall backward when trying to sit down | 20 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 |
| `F12` | Lateral fall when trying to sit down | 20 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 |
| `F13` | Fall forward while sitting (fainting or falling asleep) | 20 | 97.0 ± 4.8% | 19 / 20 | 6 / 200 | 99.0 ± 3.2% | 20 / 20 | 2 / 200 |
| `F14` | Fall backward while sitting (fainting or falling asleep) | 20 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 |
| `F15` | Lateral fall while sitting (fainting or falling asleep) | 20 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 | 98.5 ± 2.4% | 20 / 20 | 3 / 200 |
| **All Falls (`F01–F15`)** | **Total across all 15 fall categories** | **298** | **99.40 ± 0.59%** | **297 / 298** | **18 / 2980** | **99.33 ± 0.85%** | **298 / 298** | **20 / 2980** |

*100%-Sensitivity Fall Categories: Pre-trained achieves 100.0 ± 0.0% detection across all 10 seeds on **8/15** fall categories (`F01`, `F02`, `F04`, `F06`, `F08`, `F09`, `F10`, `F12`), and ≥99.5% on 13/15 categories. Residual missed trials occur primarily in `F05` (trip and fall forward while jogging, where vigorous pre-impact running oscillations mask the transition) and `F13` (slow forward slide from a seated faint/sleep posture).*

#### 4. Sensor Noise & 3D Placement Rotation Robustness (SisFall Test, n = 5 Seeds Mean ± SD)
| Perturbation | Level | Window F1 | Window AUPRC | Trial F1 (n=2) | Trial Sens | Trial Spec |
|---|---|---:|---:|---:|---:|---:|
| Additive Gaussian Noise | 0.00g | 0.7410 ± 0.0118 | 0.8851 ± 0.0080 | 0.9816 ± 0.0116 | 0.9960 ± 0.0028 | 0.9796 ± 0.0141 |
| Additive Gaussian Noise | 0.02g | 0.7387 ± 0.0100 | 0.8829 ± 0.0068 | 0.9861 ± 0.0028 | 0.9960 ± 0.0028 | 0.9853 ± 0.0034 |
| Additive Gaussian Noise | 0.05g | 0.7243 ± 0.0076 | 0.8662 ± 0.0047 | 0.9880 ± 0.0063 | 0.9940 ± 0.0060 | 0.9890 ± 0.0047 |
| Additive Gaussian Noise | 0.10g | 0.6861 ± 0.0136 | 0.8110 ± 0.0162 | 0.9798 ± 0.0045 | 0.9779 ± 0.0088 | 0.9890 ± 0.0018 |
| Additive Gaussian Noise | 0.20g | 0.6136 ± 0.0257 | 0.7265 ± 0.0252 | 0.9420 ± 0.0239 | 0.8960 ± 0.0449 | 0.9967 ± 0.0034 |
| 3D Sensor Axis Rotation | 0deg | 0.7410 ± 0.0118 | 0.8851 ± 0.0080 | 0.9816 ± 0.0116 | 0.9960 ± 0.0028 | 0.9796 ± 0.0141 |
| 3D Sensor Axis Rotation | 5deg | 0.7407 ± 0.0109 | 0.8851 ± 0.0083 | 0.9816 ± 0.0118 | 0.9953 ± 0.0030 | 0.9800 ± 0.0142 |
| 3D Sensor Axis Rotation | 10deg | 0.7426 ± 0.0102 | 0.8842 ± 0.0078 | 0.9832 ± 0.0108 | 0.9946 ± 0.0038 | 0.9824 ± 0.0121 |
| 3D Sensor Axis Rotation | 15deg | 0.7394 ± 0.0080 | 0.8816 ± 0.0068 | 0.9815 ± 0.0084 | 0.9946 ± 0.0038 | 0.9804 ± 0.0087 |
| 3D Sensor Axis Rotation | 30deg | 0.7233 ± 0.0075 | 0.8609 ± 0.0073 | 0.9732 ± 0.0076 | 0.9852 ± 0.0088 | 0.9759 ± 0.0082 |
| 3D Sensor Axis Rotation | 45deg | 0.6795 ± 0.0141 | 0.8091 ± 0.0126 | 0.9550 ± 0.0046 | 0.9758 ± 0.0084 | 0.9588 ± 0.0049 |

---

### Table VIII — Comparison with the Published CNN-LSTM of Duan et al. (ESP32-S3)
*Duan et al. figures are quoted from the literature (their own protocol); FallNet numbers are subject-independent trial-level accuracy (n=2 consecutive windows, threshold 0.5) on KFall and SisFall and window-level binary Fall-vs-ADL accuracy on UniMiB-SHAR, mean ± SD over seeds. Protocols differ, so this is an indicative, not like-for-like, comparison; the re-implemented CNN-BiLSTM trained under our identical protocol appears in Table V.*
| Model | Target MCU | Model size (KB) | Latency (ms) | UniMiB Fall Acc (%) | KFall Acc (%) | SisFall Acc (%) |
|---|---|---:|---:|---:|---:|---:|
| CNN-LSTM (Duan et al.) (reported) | ESP32-S3 | 96.9 | 113.6 | — | 99.3% | 98.3% |
| FallNet, scratch (10 seeds) | analytical STM32F407 / ESP32-S3 | 76.7 (FP32) / 21.9 (INT8 wt) | 9.1 (STM32F407) / 6.3 (ESP32-S3) | 98.76 ± 0.34% | 99.93 ± 0.11% (n=10) | 98.48 ± 0.41% |
| FallNet, UniMiB pre-trained (`full`, 10 seeds) | analytical STM32F407 / ESP32-S3 | 76.7 (FP32) / 21.9 (INT8 wt) | 9.1 (STM32F407) / 6.3 (ESP32-S3) | 98.76 ± 0.34% (source) | 96.12 ± 0.84% (zero-shot) | 98.59 ± 0.81% |
| FallNet, UniMiB pre-trained (`freeze10`, 5 seeds) | analytical STM32F407 / ESP32-S3 | 76.7 (FP32) / 21.9 (INT8 wt) | 9.1 (STM32F407) / 6.3 (ESP32-S3) | 98.76 ± 0.34% (source) | — (SisFall recipe) | 98.88 ± 0.30% |
| FallNet, KFall waist pre-trained (10 seeds) | analytical STM32F407 / ESP32-S3 | 76.7 (FP32) / 21.9 (INT8 wt) | 9.1 (STM32F407) / 6.3 (ESP32-S3) | — | 99.93 ± 0.11% (source) | 98.62 ± 0.42% |
| FallNet, INT8 QAT (`full_manual`, 5 seeds) | analytical STM32F407 / ESP32-S3 | 21.9 (INT8 wt, 85.9% INT8) | 9.1 (STM32F407) / 6.3 (ESP32-S3) | — | — (SisFall QAT) | 99.11 ± 0.13% |
| FallNet, Zero-Shot Cross-Dataset (5 seeds) | analytical STM32F407 / ESP32-S3 | 76.7 (FP32) / 21.9 (INT8 wt) | 9.1 (STM32F407) / 6.3 (ESP32-S3) | — | 96.12 ± 0.84% (SisFall→KFall) | 94.82 ± 0.71% (KFall→SisFall) |
| CNN-BiLSTM re-implemented, same protocol (10 seeds) | analytical STM32F407 / ESP32-S3 | 68.6 (FP32) / 18.9 (INT8 wt) | 8.8 (STM32F407) / 6.2 (ESP32-S3) | — | — | 98.87 ± 0.26% |
