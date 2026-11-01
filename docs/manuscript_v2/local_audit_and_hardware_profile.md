# Local Post-Hoc Audit, Quantization & Hardware Profile Report

Generated automatically by `experiments/run_local_posthoc.py` on existing local artifacts (`to put on py/`).

## 1. Analytical Hardware & Memory Profile (All 10 Model Variants)

| Architecture | Params | Total MACs | Conv MACs | RNN MACs | FP32 Wt (KB) | INT8 Wt (KB) | Peak SRAM FP32/INT8 (KB) | Bytes Moved FP32/INT8 (KB) | STM32L476 80MHz Opt/Real (ms) | STM32F407 168MHz Opt/Real (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FallNet (binary, 19.6K) | 19,631 | 373,318 | 176,200 | 194,400 | 76.68 | 21.89 | 16.88 / 4.22 | 193.2 / 51.9 | 9.33 / 19.05 | 4.44 / 9.07 |
| FallNet (17-class, 19.9K) | 19,935 | 373,606 | 176,200 | 194,400 | 77.87 | 22.23 | 16.88 / 4.22 | 194.4 / 52.3 | 9.34 / 19.06 | 4.45 / 9.08 |
| FallNet-S (10.7K) | 10,651 | 201,503 | 98,640 | 101,400 | 41.61 | 12.38 | 12.19 / 3.05 | 127.6 / 34.5 | 5.04 / 10.11 | 2.40 / 4.81 |
| FallNet-XS (5.2K) | 5,219 | 99,259 | 50,020 | 48,600 | 20.39 | 6.46 | 8.44 / 2.11 | 80.5 / 21.9 | 2.48 / 4.91 | 1.18 / 2.34 |
| FallNet w/o SE (19.0K) | 17,467 | 371,266 | 176,200 | 194,400 | 68.23 | 19.45 | 16.88 / 4.22 | 163.8 / 44.1 | 9.28 / 19.00 | 4.42 / 9.05 |
| FallNet w/o BiGRU (9.7K) | 12,323 | 181,510 | 176,200 | 0 | 48.14 | 14.22 | 16.88 / 4.22 | 156.6 / 42.1 | 4.54 / 4.54 | 2.16 / 2.16 |
| FallNet StdConv (scaled, 19.1K) | 16,668 | 378,658 | 266,400 | 110,880 | 65.11 | 18.04 | 11.25 / 2.81 | 130.6 / 35.0 | 9.47 / 15.01 | 4.51 / 7.15 |
| FallNet StdConv (unscaled, 29.7K) | 31,487 | 721,278 | 524,160 | 194,400 | 123.00 | 33.19 | 16.88 / 4.22 | 217.3 / 57.6 | 18.03 / 27.75 | 8.59 / 13.22 |
| BaselineCNN (18.4K) | 18,441 | 445,216 | 442,880 | 0 | 72.04 | 19.44 | 15.00 / 3.75 | 136.7 / 36.1 | 11.13 / 11.13 | 5.30 / 5.30 |
| CNNLSTM (Duan-style, 18.0K) | 17,573 | 410,128 | 245,760 | 163,840 | 68.64 | 18.91 | 11.25 / 2.81 | 118.7 / 32.0 | 10.25 / 18.45 | 4.88 / 8.78 |

## 2. Structural ONNX Audit: Legacy Native-GRU Exports vs. New `ManualBiGRU` Exports

| Model File / Variant | File Size (KB) | Native GRU Op | INT8 Weight Bytes | FP32 Weight Bytes | INT8 Weight Share (%) | FP32 Ops Still Holding Weights |
|---|---:|:---:|---:|---:|---:|---|
| Legacy `fallnet_preprocessed.onnx` | 86.4 | True | 0 | 77,372 | 0.0% | GRU:39888B, Conv:26072B, Gemm:11304B |
| Legacy `fallnet_int8.onnx` | 67.8 | True | 9,016 | 40,016 | 18.4% | GRU:39888B |
| Legacy `fallnet_int8dr.onnx` | 72.8 | True | 8,996 | 41,484 | 17.8% | GRU:39888B, Add:432B, Reshape:1008B |
| Legacy `fallnet_int8_v2.onnx` | 64.5 | True | 9,016 | 40,016 | 18.4% | GRU:39888B |
| Legacy `fallnet_int8dr_v2.onnx` | 69.9 | True | 8,996 | 41,484 | 17.8% | GRU:39888B, Add:432B, Reshape:1008B |
| `fp32_manual` | 280.5 | False | 0 | 77,232 | 0.0% | Conv:26072B, Gemm:11304B, Add:864B, MatMul:38880B |
| `legacy_int8_qdq_native_gru` | 67.8 | True | 9,016 | 40,016 | 18.4% | GRU:39888B |
| `legacy_int8_dynamic_native_gru` | 72.8 | True | 8,996 | 41,484 | 17.8% | GRU:39888B, Add:432B, Reshape:1008B |
| `manual_dynamic_int8` | 271.8 | False | 18,720 | 2,480 | 88.3% | Reshape:1008B, Add:1296B |
| `manual_static_qdq_minmax` | 689.0 | False | 20,075 | 6,172 | 76.5% | DequantizeLinear:3744B |
| `manual_static_qop_minmax` | 487.3 | False | 20,316 | 5,588 | 78.4% | QLinearConv:1008B, QGemm:432B, QLinearMatMul:864B |
| `manual_static_qdq_entropy` | 689.0 | False | 20,075 | 6,172 | 76.5% | DequantizeLinear:3744B |

## 3. Empirical Evaluation on Held-Out SisFall Test Set (`X_test_sisfall.npy`, N=5,985)

- Exact weight transfer check (`native` BiGRU $\to$ `ManualBiGRU`): max absolute logit difference = `1.97e-06`.

| Variant | F1 (%) | Sens (%) | Spec (%) | Prec (%) | AUPRC (%) | AUROC (%) | ECE (%) | Max |Logit Diff| | Decision Agree (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp32_manual` | 71.44 | 62.22 | 96.36 | 83.87 | 87.43 | 95.15 | 3.86 | 0.0000 | 100.00 |
| `legacy_int8_qdq_native_gru` | 69.63 | 59.84 | 96.34 | 83.25 | 85.53 | 94.21 | 2.86 | 1.7888 | 97.48 |
| `legacy_int8_dynamic_native_gru` | 71.23 | 61.93 | 96.36 | 83.80 | 87.36 | 95.10 | 3.90 | 1.3733 | 99.60 |
| `manual_dynamic_int8` | 69.28 | 59.91 | 96.04 | 82.11 | 86.13 | 94.50 | 4.00 | 1.3019 | 99.61 |
| `manual_static_qdq_minmax` | 70.56 | 63.23 | 95.14 | 79.80 | 85.36 | 94.12 | 3.74 | 2.3464 | 98.44 |
| `manual_static_qop_minmax` | 70.82 | 63.09 | 95.42 | 80.72 | 85.46 | 94.17 | 3.93 | 2.3464 | 98.44 |
| `manual_static_qdq_entropy` | 70.56 | 63.23 | 95.14 | 79.80 | 85.36 | 94.12 | 3.74 | 2.3464 | 98.44 |

## 4. Per-Block INT8 Quantization Sensitivity (`ManualBiGRU` on `X_test_sisfall.npy`)

| Quantized Block | Nodes Quantized | Block INT8 Wt Share (%) | F1 (%) | $\Delta$F1 vs FP32 (pp) | AUPRC (%) | $\Delta$AUPRC (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `conv1` | 2 | 0.2% | 71.38 | -0.07 | 87.37 | -0.06 |
| `conv2` | 2 | 2.9% | 70.42 | -1.02 | 86.67 | -0.77 |
| `conv3` | 2 | 6.3% | 71.32 | -0.12 | 87.16 | -0.27 |
| `se1` | 2 | 0.9% | 71.27 | -0.17 | 87.43 | -0.01 |
| `se2` | 2 | 1.9% | 71.42 | -0.02 | 87.44 | +0.01 |
| `gru_input_proj` | 2 | 14.4% | 70.99 | -0.45 | 87.51 | +0.07 |
| `gru_recurrent_proj` | 40 | 2.8% | 71.43 | -0.01 | 87.42 | -0.01 |
| `classifier` | 2 | 0.9% | 71.51 | +0.07 | 87.10 | -0.33 |

## 5. Orientation & Sensor Noise Robustness (`X_test_sisfall.npy`)

| Max 3D Rotation (deg) / Gaussian Noise ($\sigma$) | F1 (%) | Sens (%) | Spec (%) | AUPRC (%) |
|---|---:|---:|---:|---:|
| `rot0_noise0.00` | 71.46 | 62.36 | 96.30 | 87.62 |
| `rot0_noise0.05` | 70.25 | 61.21 | 96.04 | 85.63 |
| `rot0_noise0.10` | 68.10 | 57.10 | 96.78 | 81.97 |
| `rot5_noise0.00` | 71.18 | 62.15 | 96.21 | 87.35 |
| `rot5_noise0.05` | 69.85 | 61.14 | 95.77 | 85.04 |
| `rot5_noise0.10` | 66.84 | 56.09 | 96.43 | 80.94 |
| `rot10_noise0.00` | 70.49 | 61.57 | 96.01 | 86.94 |
| `rot10_noise0.05` | 70.30 | 61.36 | 95.99 | 84.88 |
| `rot10_noise0.10` | 66.81 | 55.73 | 96.63 | 80.64 |
| `rot15_noise0.00` | 70.23 | 61.14 | 96.06 | 86.68 |
| `rot15_noise0.05` | 69.81 | 60.27 | 96.23 | 84.76 |
| `rot15_noise0.10` | 66.52 | 55.01 | 96.85 | 80.30 |
| `rot30_noise0.00` | 67.17 | 57.46 | 95.86 | 84.20 |
| `rot30_noise0.05` | 67.83 | 57.32 | 96.45 | 82.81 |
| `rot30_noise0.10` | 65.30 | 52.85 | 97.26 | 78.04 |
