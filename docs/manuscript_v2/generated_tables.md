# Generated Manuscript & Supplementary Tables (Single-Source Report)


---

### Table II — Transfer Learning Ablation (SisFall Test, n = 10 seeds, readout = `hn`)

#### A. Threshold-Free & Calibration Metrics (Window-Level)
| Condition | AUROC | AUPRC | ECE |
|---|---:|---:|---:|
| Scratch (No pre-train) | 0.9524 ± 0.0043 | 0.8826 ± 0.0070 | 0.0337 ± 0.0090 |
| Pre-trained (UniMiB) | 0.9522 ± 0.0034 | 0.8808 ± 0.0078 | 0.0303 ± 0.0053 |
| **Δ (pretrain − scratch)** | -0.0002 ± 0.0040 | **-0.0017 ± 0.0077** (p=0.275) | -0.0033 ± 0.0074 |

#### B. Window-Level (Fixed Threshold = 0.5)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision |
|---|---:|---:|---:|---:|---:|
| Scratch | 89.07 ± 0.42% | 0.7278 ± 0.0183 | 0.6296 ± 0.0438 | 0.9700 ± 0.0124 | 0.8688 ± 0.0464 |
| Pre-trained | 88.98 ± 0.44% | 0.7270 ± 0.0100 | 0.6304 ± 0.0279 | 0.9686 ± 0.0117 | 0.8622 ± 0.0413 |
| **Δ (pretrain − scratch)** | -0.09 ± 0.54% | -0.0009 ± 0.0166 | 0.0007 ± 0.0466 | -0.0014 ± 0.0169 | -0.0066 ± 0.0631 |
| Wilcoxon two-sided p | 0.557 | 0.492 | 0.557 | 0.922 | 0.922 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0026, 90% CI = [-0.0105, +0.0088], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

#### C. Window-Level (Validation F1-Optimal Threshold)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision |
|---|---:|---:|---:|---:|---:|
| Scratch | 89.04 ± 0.60% | 0.7706 ± 0.0143 | 0.7919 ± 0.0493 | 0.9203 ± 0.0176 | 0.7537 ± 0.0305 |
| Pre-trained | 88.86 ± 0.62% | 0.7674 ± 0.0110 | 0.7889 ± 0.0291 | 0.9188 ± 0.0129 | 0.7483 ± 0.0251 |
| **Δ (pretrain − scratch)** | -0.18 ± 0.51% | -0.0033 ± 0.0120 | -0.0030 ± 0.0474 | -0.0014 ± 0.0174 | -0.0054 ± 0.0297 |
| Wilcoxon two-sided p | 0.275 | 0.375 | 0.846 | 0.770 | 0.695 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0008, 90% CI = [-0.0102, +0.0037], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

#### D. Window-Level (Matched 95% Validation Sensitivity Threshold)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision |
|---|---:|---:|---:|---:|---:|
| Scratch | 79.86 ± 1.86% | 0.6908 ± 0.0196 | 0.9636 ± 0.0072 | 0.7484 ± 0.0242 | 0.5387 ± 0.0234 |
| Pre-trained | 79.13 ± 2.82% | 0.6848 ± 0.0269 | 0.9676 ± 0.0098 | 0.7378 ± 0.0388 | 0.5307 ± 0.0336 |
| **Δ (pretrain − scratch)** | -0.72 ± 2.81% | -0.0060 ± 0.0264 | 0.0040 ± 0.0100 | -0.0106 ± 0.0391 | -0.0080 ± 0.0335 |
| Wilcoxon two-sided p | 0.625 | 0.625 | 0.168 | 0.625 | 0.695 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0645, 90% CI = [-0.0214, +0.0093], equivalent = False. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

#### E. Primary Endpoint: Trial-Level (≥2 Consecutive Windows, Threshold = 0.5)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision | FA/hr |
|---|---:|---:|---:|---:|---:|---:|
| Scratch | 98.87 ± 0.39% | 0.9852 ± 0.0051 | 0.9916 ± 0.0060 | 0.9869 ± 0.0057 | 0.9789 ± 0.0091 | 7.32 ± 3.75 |
| Pre-trained | 98.88 ± 0.41% | 0.9853 ± 0.0054 | 0.9909 ± 0.0053 | 0.9876 ± 0.0048 | 0.9798 ± 0.0076 | 6.70 ± 3.70 |
| **Δ (pretrain − scratch)** | 0.01 ± 0.44% | 0.0002 ± 0.0058 | -0.0007 ± 0.0072 | 0.0006 ± 0.0065 | 0.0009 ± 0.0103 | -0.61 ± 5.24 |
| Wilcoxon two-sided p | 0.848 | 1.000 | 0.779 | 0.711 | 0.625 | 0.262 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0000, 90% CI = [-0.0032, +0.0035], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

#### F. Trial-Level (≥2 Consecutive Windows, Validation F1-Optimal Threshold)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision | FA/hr |
|---|---:|---:|---:|---:|---:|---:|
| Scratch | 97.31 ± 1.00% | 0.9657 ± 0.0124 | 0.9970 ± 0.0033 | 0.9586 ± 0.0162 | 0.9366 ± 0.0234 | 13.94 ± 4.54 |
| Pre-trained | 97.65 ± 0.66% | 0.9698 ± 0.0082 | 0.9953 ± 0.0039 | 0.9651 ± 0.0099 | 0.9457 ± 0.0146 | 13.06 ± 3.35 |
| **Δ (pretrain − scratch)** | 0.34 ± 1.13% | 0.0041 ± 0.0139 | -0.0017 ± 0.0040 | 0.0065 ± 0.0194 | 0.0091 ± 0.0279 | -0.88 ± 5.22 |
| Wilcoxon two-sided p | 0.604 | 0.625 | 0.219 | 0.471 | 0.625 | 0.625 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0028, 90% CI = [-0.0039, +0.0122], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

*Subject-cluster paired bootstrap (2,000 resamples over test subjects, seed 0): ΔF1_trial = +0.0066, 95% CI = [-0.0001, +0.0196].*

---

### Table II-B — Transfer Redesign: K-Fold CV, Fine-Tuning Recipes, Low-Data Regimes & Readout Ablation

#### 1. BiGRU Readout Ablation (`hn` Concatenated Final States vs Legacy `last` Step)
| Readout | Condition | Seeds | Window F1 | Window Sens | Window AUPRC | Trial F1 (n=2) |
|---|---|---:|---:|---:|---:|---:|
| Corrected `hn` | Corrected `hn` (`[h_fwd, h_bwd]`) | 10 | 0.7278 ± 0.0183 | 0.6296 ± 0.0438 | 0.8826 ± 0.0070 | 0.9852 ± 0.0051 |
| Legacy `last` | Legacy `last` (`out[:, -1, :]`) | 6 | 0.7248 ± 0.0074 | 0.6265 ± 0.0194 | 0.8797 ± 0.0042 | 0.9866 ± 0.0048 |
| Corrected `hn` | Corrected `hn` (Pre-trained) | 10 | 0.7270 ± 0.0100 | 0.6304 ± 0.0279 | 0.8808 ± 0.0078 | 0.9853 ± 0.0054 |
| Legacy `last` | Legacy `last` (Pre-trained) | 6 | 0.7254 ± 0.0124 | 0.6198 ± 0.0239 | 0.8817 ± 0.0073 | 0.9819 ± 0.0039 |

#### 2. Stratified 5-Fold Subject-Independent Cross-Validation (38 Subjects)
| Condition | Folds | Window F1 | Window AUPRC | Trial F1 (n=2) | Trial Sens | Trial Spec |
|---|---:|---:|---:|---:|---:|---:|
| Scratch (5-fold CV) | 5 | 0.7217 ± 0.0084 | 0.8754 ± 0.0067 | 0.9862 ± 0.0057 | 0.9869 ± 0.0075 | 0.9902 ± 0.0072 |
| Pre-trained (5-fold CV) | 5 | 0.7120 ± 0.0160 | 0.8679 ± 0.0088 | 0.9864 ± 0.0047 | 0.9888 ± 0.0078 | 0.9893 ± 0.0068 |

#### 3. Fine-Tuning Recipe Comparison (Pre-trained UniMiB → SisFall)
| Recipe | Seeds | Window F1 | Window AUPRC | Trial F1 (n=2) |
|---|---:|---:|---:|---:|
| `full` | 3 | 0.7258 ± 0.0143 | 0.8818 ± 0.0091 | 0.9883 ± 0.0050 |
| `freeze10` | 3 | 0.7136 ± 0.0151 | 0.8777 ± 0.0120 | 0.9861 ± 0.0042 |
| `frozen_cnn` | 3 | 0.6738 ± 0.0142 | 0.8488 ± 0.0181 | 0.9838 ± 0.0048 |
| `linear_probe` | 3 | 0.5190 ± 0.0076 | 0.7402 ± 0.0133 | 0.8080 ± 0.0032 |
| `lowlr_backbone` | 3 | 0.6874 ± 0.0197 | 0.8633 ± 0.0067 | 0.9832 ± 0.0078 |

#### 4. Low-Data Regime Transfer (10%, 25%, 50% of SisFall Training Subjects)
| Training Subjects Fraction | Scratch Window F1 | Pre-trained Window F1 | Scratch Trial F1 | Pre-trained Trial F1 | Δ Trial F1 |
|---:|---:|---:|---:|---:|---:|
| 10% (3 subj) | 0.6297 ± 0.0247 | 0.6457 ± 0.0197 | 0.9624 ± 0.0093 | 0.9729 ± 0.0186 | +0.0105 |
| 25% (6 subj) | 0.6566 ± 0.0300 | 0.6683 ± 0.0104 | 0.9688 ± 0.0160 | 0.9775 ± 0.0038 | +0.0087 |
| 50% (12 subj) | 0.6887 ± 0.0087 | 0.7012 ± 0.0048 | 0.9849 ± 0.0017 | 0.9811 ± 0.0026 | -0.0038 |

---

### Table III — Quantization & Graph Audit Benchmark (SisFall Test)
| Variant | File (KB) | INT8 Weight Share | Native GRU Op | Win F1 (0.5) | Win Sens | Win Spec | Win AUPRC | Trial F1 (n=2) | Trial Sens | Trial Spec |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| True FP32 (ManualBiGRU) | 276.1 | 0.0% | No (Quantized) | 0.7392 | 0.6316 | 0.9766 | 0.8923 | 0.9933 | 0.9966 | 0.9939 |
| True INT8 Static (QOp Per-Tensor) | 477.3 | 85.9% | No (Quantized) | 0.7303 | 0.6179 | 0.9774 | 0.8776 | 0.9933 | 0.9966 | 0.9939 |
| True INT8 Static (QOp Per-Channel) | 480.3 | 78.5% | No (Quantized) | 0.7363 | 0.6172 | 0.9820 | 0.8764 | 0.9916 | 0.9933 | 0.9939 |
| True INT8 Static (QDQ Per-Channel) | 682.1 | 76.5% | No (Quantized) | 0.7329 | 0.6172 | 0.9796 | 0.8742 | 0.9933 | 0.9933 | 0.9959 |
| True INT8-DR (Dynamic) | 267.4 | 88.3% | No (Quantized) | 0.7376 | 0.6547 | 0.9634 | 0.8803 | 0.9851 | 0.9966 | 0.9837 |
| Legacy FP32 (Native GRU Op) | 83.3 | 0.0% | Yes (FP32 GRU) | 0.7392 | 0.6316 | 0.9766 | 0.8923 | 0.9933 | 0.9966 | 0.9939 |
| Legacy INT8 Static (v1, FP32 GRU) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7394 | 0.6373 | 0.9737 | 0.8790 | 0.9917 | 0.9966 | 0.9918 |
| Legacy INT8-DR (v1, FP32 GRU) | 69.7 | 17.8% | Yes (FP32 GRU) | 0.7406 | 0.6453 | 0.9704 | 0.8896 | 0.9917 | 0.9966 | 0.9918 |
| QAT (cnn_only) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7332 | 0.6200 | 0.9783 | 0.8789 | 0.9900 | 0.9966 | 0.9898 |
| QAT (full_manual) | 477.4 | 85.9% | No (Quantized) | 0.7291 | 0.6035 | 0.9842 | 0.8839 | 0.9933 | 0.9966 | 0.9939 |
| QAT (cnn_only) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7172 | 0.5905 | 0.9829 | 0.8733 | 0.9884 | 0.9966 | 0.9878 |
| QAT (full_manual) | 475.9 | 85.9% | No (Quantized) | 0.7099 | 0.5883 | 0.9790 | 0.8633 | 0.9850 | 0.9899 | 0.9878 |
| QAT (cnn_only) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7251 | 0.6265 | 0.9691 | 0.8748 | 0.9833 | 0.9866 | 0.9878 |
| QAT (full_manual) | 477.2 | 85.9% | No (Quantized) | 0.7192 | 0.6251 | 0.9656 | 0.8670 | 0.9816 | 0.9832 | 0.9878 |

#### Table III-B — Per-Block Quantization Sensitivity (Single Block Quantized to INT8, Others FP32)
*FP32 Baseline Window F1 = 0.7392, AUPRC = 0.8923*
| Architectural Block | Quantized Nodes | Block INT8 Share | Window F1 | ΔF1 vs FP32 | Window AUPRC | ΔAUPRC |
|---|---:|---:|---:|---:|---:|---:|
| `conv1` | 2 | 0.2% | 0.7448 | +0.0055 | 0.8937 | +0.0014 |
| `conv2` | 2 | 2.9% | 0.7324 | -0.0068 | 0.8818 | -0.0106 |
| `conv3` | 2 | 6.3% | 0.7422 | +0.0030 | 0.8896 | -0.0027 |
| `se1` | 2 | 0.9% | 0.7386 | -0.0006 | 0.8923 | -0.0000 |
| `se2` | 2 | 1.9% | 0.7383 | -0.0009 | 0.8922 | -0.0001 |
| `gru_input_proj` | 2 | 14.4% | 0.7408 | +0.0016 | 0.8915 | -0.0009 |
| `gru_recurrent_proj` | 40 | 2.8% | 0.7401 | +0.0008 | 0.8921 | -0.0002 |
| `classifier` | 2 | 0.9% | 0.7400 | +0.0008 | 0.8887 | -0.0036 |

---

### Table IV — Raspberry Pi 4 Deployment Benchmark (Broadcom BCM2711, Cortex-A72)
*(Copy `pi_benchmark_results.json` from the Raspberry Pi 4 into the output directory to populate Table IV.)*

---

### Table V — Architectural Baselines, Component Ablations, Size Scaling & Analytical Hardware Profile
| Model / Ablation | Params | MACs | FP32 / INT8 Wt (KB) | Peak Act SRAM FP32/INT8 (KB) | Bytes Moved FP32/INT8 (KB) | STM32F407 168MHz Opt/Real (ms) | Window F1 | Window AUPRC | Trial F1 (n=2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FallNet (Full, Proposed) | 19,631 | 373,318 | 76.7 / 21.9 | 16.9 / 4.2 | 193.2 / 51.9 | 4.44 / 9.07 | 0.7278 ± 0.0183 | 0.8826 ± 0.0070 | 0.9852 ± 0.0051 |
| FallNet-S (Scaled ~10.7K) | 10,651 | 201,503 | 41.6 / 12.4 | 12.2 / 3.0 | 127.6 / 34.5 | 2.40 / 4.81 | 0.7027 ± 0.0245 | 0.8770 ± 0.0121 | 0.9853 ± 0.0095 |
| FallNet-XS (Scaled ~5.2K) | 5,219 | 99,259 | 20.4 / 6.5 | 8.4 / 2.1 | 80.5 / 21.9 | 1.18 / 2.34 | 0.6923 ± 0.0114 | 0.8667 ± 0.0094 | 0.9859 ± 0.0068 |
| FallNet w/o SE Attention | 17,467 | 371,266 | 68.2 / 19.4 | 16.9 / 4.2 | 163.8 / 44.1 | 4.42 / 9.05 | 0.7156 ± 0.0028 | 0.8752 ± 0.0064 | 0.9877 ± 0.0025 |
| FallNet w/o BiGRU | 12,323 | 181,510 | 48.1 / 14.2 | 16.9 / 4.2 | 156.6 / 42.1 | 2.16 / 2.16 | 0.7045 ± 0.0117 | 0.8679 ± 0.0073 | 0.9844 ± 0.0026 |
| FallNet Standard-Conv (≤20K) | 16,668 | 378,658 | 65.1 / 18.0 | 11.2 / 2.8 | 130.6 / 35.0 | 4.51 / 7.15 | 0.7265 ± 0.0199 | 0.8795 ± 0.0079 | 0.9844 ± 0.0042 |
| FallNet Standard-Conv (Unscaled Ref) | 31,487 | 721,278 | 123.0 / 33.2 | 16.9 / 4.2 | 217.3 / 57.6 | 8.59 / 13.22 | *(ref only)* | — | — |
| BaselineCNN (Plain 1D-CNN) | 18,441 | 445,216 | 72.0 / 19.4 | 15.0 / 3.8 | 136.7 / 36.1 | 5.30 / 5.30 | 0.7138 ± 0.0195 | 0.8809 ± 0.0130 | 0.9782 ± 0.0074 |
| CNN-BiLSTM (Duan-style ≤20K) | 17,573 | 410,128 | 68.6 / 18.9 | 11.2 / 2.8 | 118.7 / 32.0 | 4.88 / 8.78 | 0.7218 ± 0.0211 | 0.8840 ± 0.0049 | 0.9880 ± 0.0060 |
| Random Forest (36 Engineered Features) | — | — | — | — | — | — | 0.7641 ± 0.0021 | 0.8681 ± 0.0012 | 0.9685 ± 0.0016 |
| Peak-|a| Threshold Detector | — | — | — | — | — | — | 0.4213 | 0.4288 | 0.8158 |

---

### Table VI — Consecutive-Window Aggregation Sensitivity (n ∈ {1, 2, 3}, N = 788 Trials)
| Model / Variant | n_consec | Acc (0.5) | F1 (0.5) | Sens (0.5) | Spec (0.5) | FA/hr (0.5) | F1 (Val-Opt) | FA/hr (Val-Opt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sisfall_pt_hn_s0` | 1 | 93.91% | 0.9255 | 1.0000 | 0.9020 | 27.19 | 0.8065 | 70.47 |
| `sisfall_pt_hn_s0` | 2 | 99.49% | 0.9933 | 0.9966 | 0.9939 | 3.45 | 0.9770 | 8.43 |
| `sisfall_pt_hn_s0` | 3 | 87.82% | 0.8095 | 0.6846 | 0.9959 | 1.91 | 0.9362 | 2.30 |
| `sisfall_sc_hn_s0` | 1 | 94.16% | 0.9283 | 1.0000 | 0.9061 | 31.02 | 0.8312 | 63.58 |
| `sisfall_sc_hn_s0` | 2 | 98.98% | 0.9868 | 1.0000 | 0.9837 | 8.43 | 0.9691 | 14.55 |
| `sisfall_sc_hn_s0` | 3 | 90.74% | 0.8625 | 0.7685 | 0.9918 | 3.83 | 0.9497 | 5.36 |
| `sisfall_baseline_cnn_s0` | 1 | 97.84% | 0.9722 | 0.9966 | 0.9673 | 14.17 | 0.7478 | 90.77 |
| `sisfall_baseline_cnn_s0` | 2 | 98.60% | 0.9815 | 0.9799 | 0.9898 | 6.89 | 0.9737 | 11.49 |
| `sisfall_baseline_cnn_s0` | 3 | 78.68% | 0.6129 | 0.4463 | 0.9939 | 4.21 | 0.9296 | 6.51 |
| `True FP32 (ManualBiGRU)` | 1 | 93.91% | 0.9255 | 1.0000 | 0.9020 | 27.19 | 0.8065 | 70.47 |
| `True FP32 (ManualBiGRU)` | 2 | 99.49% | 0.9933 | 0.9966 | 0.9939 | 3.45 | 0.9770 | 8.43 |
| `True FP32 (ManualBiGRU)` | 3 | 87.82% | 0.8095 | 0.6846 | 0.9959 | 1.91 | 0.9362 | 2.30 |
| `True INT8 Static (QOp Per-Tensor)` | 1 | 93.27% | 0.9183 | 1.0000 | 0.8918 | 24.89 | 0.9030 | 32.17 |
| `True INT8 Static (QOp Per-Tensor)` | 2 | 99.49% | 0.9933 | 0.9966 | 0.9939 | 1.91 | 0.9900 | 3.45 |
| `True INT8 Static (QOp Per-Tensor)` | 3 | 86.42% | 0.7821 | 0.6443 | 0.9980 | 0.77 | 0.8366 | 0.77 |
| `True INT8-DR (Dynamic)` | 1 | 92.51% | 0.9099 | 1.0000 | 0.8796 | 36.00 | 0.7690 | 91.92 |
| `True INT8-DR (Dynamic)` | 2 | 98.86% | 0.9851 | 0.9966 | 0.9837 | 8.04 | 0.9723 | 14.55 |
| `True INT8-DR (Dynamic)` | 3 | 88.83% | 0.8295 | 0.7181 | 0.9918 | 3.06 | 0.9589 | 4.98 |
| `qat_cnn_only_s0` | 1 | 93.65% | 0.9226 | 1.0000 | 0.8980 | 26.04 | 0.8032 | 67.41 |
| `qat_cnn_only_s0` | 2 | 99.24% | 0.9900 | 0.9966 | 0.9898 | 3.45 | 0.9706 | 9.57 |
| `qat_cnn_only_s0` | 3 | 86.55% | 0.7837 | 0.6443 | 1.0000 | 0.00 | 0.9253 | 2.68 |
| `qat_full_manual_s0` | 1 | 94.92% | 0.9371 | 1.0000 | 0.9184 | 19.53 | 0.8153 | 62.43 |
| `qat_full_manual_s0` | 2 | 99.49% | 0.9933 | 0.9966 | 0.9939 | 1.53 | 0.9819 | 6.51 |
| `qat_full_manual_s0` | 3 | 85.53% | 0.7635 | 0.6174 | 1.0000 | 0.00 | 0.9399 | 0.77 |

---

### Table VII — Cross-Dataset (KFall Control Source), Cohort, Per-ADL Error & Robustness Analysis

#### 1. KFall In-Domain & Waist-to-Waist Control-Source Transfer (KFall → SisFall)
| Experiment | Seeds | Window F1 | Window AUPRC | Trial F1 (n=2) | Trial Sens | Trial Spec |
|---|---:|---:|---:|---:|---:|---:|
| KFall In-Domain (Scratch) | 3 | 0.9864 ± 0.0008 | 0.9984 ± 0.0002 | 0.9973 ± 0.0018 | 0.9954 ± 0.0046 | 0.9993 ± 0.0012 |
| SisFall Fine-Tuned from KFall (Waist Control Source) | 3 | 0.7129 ± 0.0092 | 0.8764 ± 0.0121 | 0.9927 ± 0.0035 | 0.9944 ± 0.0039 | 0.9946 ± 0.0031 |
| Zero-Shot Cross-Dataset | 2 | 0.7658 ± 0.1964 | 0.8544 ± 0.1714 | 0.9413 ± 0.0339 | 0.9693 ± 0.0244 | 0.9405 ± 0.0573 |

#### 2. SisFall Demographic Cohort Performance (Young `SA` vs Elderly `SE`, Trial n=2)
| Cohort | Accuracy | F1 | Sensitivity | Specificity | Precision |
|---|---:|---:|---:|---:|---:|
| Young | 99.51% | 0.9950 | 0.9966 | 0.9936 | 0.9933 |
| Elderly | 99.43% | 0.0000 | 0.0000 | 0.9943 | 0.0000 |

#### 3. Per-ADL False-Positive Breakdown (Test Set ADL Activities D01–D19)
| ADL Code | False Alarms (Trials) | Total Trials | FP Rate |
|---|---:|---:|---:|
| `D01` | 1 | 7 | 14.3% |
| `D02` | 2 | 7 | 28.6% |

#### 4. Sensor Noise & 3D Placement Rotation Robustness (SisFall Test)
| Perturbation | Level | Window F1 | Window AUPRC | Trial F1 (n=2) | Trial Sens | Trial Spec |
|---|---|---:|---:|---:|---:|---:|
| Additive Gaussian Noise | 0.00g | 0.7359 | 0.8912 | 0.9933 | 0.9966 | 0.9939 |
| Additive Gaussian Noise | 0.02g | 0.7351 | 0.8884 | 0.9950 | 0.9966 | 0.9959 |
| Additive Gaussian Noise | 0.05g | 0.7309 | 0.8696 | 0.9916 | 0.9933 | 0.9939 |
| Additive Gaussian Noise | 0.10g | 0.7039 | 0.8295 | 0.9966 | 0.9966 | 0.9980 |
| Additive Gaussian Noise | 0.20g | 0.6434 | 0.7579 | 0.9848 | 0.9765 | 0.9959 |
| 3D Sensor Axis Rotation | 0deg | 0.7359 | 0.8912 | 0.9933 | 0.9966 | 0.9939 |
| 3D Sensor Axis Rotation | 5deg | 0.7373 | 0.8889 | 0.9933 | 1.0000 | 0.9918 |
| 3D Sensor Axis Rotation | 10deg | 0.7358 | 0.8843 | 0.9950 | 1.0000 | 0.9939 |
| 3D Sensor Axis Rotation | 15deg | 0.7288 | 0.8757 | 0.9950 | 1.0000 | 0.9939 |
| 3D Sensor Axis Rotation | 30deg | 0.6980 | 0.8410 | 0.9883 | 0.9933 | 0.9898 |
| 3D Sensor Axis Rotation | 45deg | 0.6359 | 0.7696 | 0.9630 | 0.9597 | 0.9796 |
