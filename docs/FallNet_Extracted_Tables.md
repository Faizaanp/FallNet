# FallNet — Real Tables Extracted from Logs (downloadv1–v6.txt + Pi 4 benchmark)

All values below are computed directly from the six raw training logs and the Raspberry Pi 4 benchmark run — nothing is hardcoded or copied from the manuscript. n = 6 independent runs (seeds), mean ± sample std (ddof=1).

---

## Table II — Transfer Learning Ablation (SisFall Test)

**Window-level**

| Condition | Accuracy (%) | F1 | Sensitivity | Specificity | Precision |
|---|---|---|---|---|---|
| No pre-train | 88.27 ± 0.53 | 0.7633 ± 0.0097 | 0.8124 ± 0.0344 | 0.9040 ± 0.0138 | 0.7212 ± 0.0233 |
| With pre-train | 88.42 ± 1.31 | 0.7546 ± 0.0173 | 0.7641 ± 0.0631 | 0.9207 ± 0.0321 | 0.7524 ± 0.0551 |
| Δ (pretrain − scratch) | +0.16 ± 1.31 | **−0.0087 ± 0.0147** | −0.0483 ± 0.0692 | +0.0167 ± 0.0287 | +0.0312 ± 0.0538 |

**Trial-level (Duan protocol, N=788 trials)**

| Condition | Accuracy (%) | F1 | Sensitivity | Specificity | Precision |
|---|---|---|---|---|---|
| No pre-train | 97.48 ± 0.47 | 0.9678 ± 0.0056 | 0.9972 ± 0.0025 | 0.9612 ± 0.0085 | 0.9401 ± 0.0122 |
| With pre-train | 98.12 ± 0.69 | 0.9757 ± 0.0086 | 0.9961 ± 0.0054 | 0.9721 ± 0.0118 | 0.9563 ± 0.0176 |
| Δ (pretrain − scratch) | +0.63 ± 0.83 | **+0.0080 ± 0.0117** | −0.0011 ± 0.0055 | +0.0109 ± 0.0102 | +0.0163 ± 0.0139 |

**Per-run raw values** (window-level F1, no-pretrain → with-pretrain, ΔF1):

| Run | No-pretrain F1 | With-pretrain F1 | Δ F1 (window) | Δ F1 (trial) |
|---|---|---|---|---|
| v1 | 0.7629 | 0.7753 | +0.0124 | +0.0079 |
| v2 | 0.7507 | 0.7459 | −0.0048 | +0.0079 |
| v3 | 0.7550 | 0.7425 | −0.0125 | +0.0033 |
| v4 | 0.7633 | 0.7417 | −0.0216 | −0.0110 |
| v5 | 0.7709 | 0.7439 | −0.0270 | +0.0162 |
| v6 | 0.7770 | 0.7783 | +0.0013 | +0.0235 |

Note: at the window level, pre-training shows a **negative** mean ΔF1 (−0.0087 ± 0.0147, 4 of 6 runs regressed), while at the trial level it flips **positive** (+0.0080 ± 0.0117, 4 of 6 runs improved). Both intervals straddle zero — consistent with "no significant transfer benefit" — but the sign flips depending on which aggregation level you read, so this is worth resolving before quoting a single headline number in the manuscript.

---

## Table III — Quantization Benchmark [ONNX Runtime] (SisFall Test, threshold = 0.5)

**Window-level**

| Variant | File (KB) | Wt (KB) | Accuracy (%) | F1 | Sensitivity | Specificity | Precision |
|---|---|---|---|---|---|---|---|
| ONNX FP32 | 86.4 | 75.6 | 88.71 ± 0.55 | 0.7157 ± 0.0150 | 0.6106 ± 0.0257 | 0.9711 ± 0.0087 | 0.8667 ± 0.0333 |
| ONNX INT8 (PTQ) | 67.8 | 49.3 | 88.61 ± 0.36 | 0.7111 ± 0.0102 | 0.6024 ± 0.0204 | 0.9722 ± 0.0071 | 0.8694 ± 0.0279 |
| ONNX INT8-DR | 72.8 | 49.3 | 88.74 ± 0.55 | 0.7157 ± 0.0147 | 0.6088 ± 0.0267 | 0.9720 ± 0.0097 | 0.8705 ± 0.0365 |

Quantization impact (ΔF1 vs. FP32, mean ± std across 6 runs):
- ONNX INT8 (PTQ): **−0.0046 ± 0.0080**
- ONNX INT8-DR: **−0.00002 ± 0.0031** (essentially zero)

**Trial-level (N=788 trials)**

| Variant | Accuracy (%) | F1 | Sensitivity | Specificity |
|---|---|---|---|---|
| ONNX FP32 | 99.18 ± 0.23 | 0.9892 ± 0.0029 | 0.9955 ± 0.0050 | 0.9894 ± 0.0030 |
| ONNX INT8 (PTQ) | 99.03 ± 0.36 | 0.9872 ± 0.0047 | 0.9899 ± 0.0070 | 0.9905 ± 0.0030 |
| ONNX INT8-DR | 99.11 ± 0.24 | 0.9883 ± 0.0032 | 0.9922 ± 0.0072 | 0.9905 ± 0.0036 |

**Per-run raw values (window-level F1):**

| Run | FP32 F1 | INT8 F1 | INT8-DR F1 | Δ INT8 | Δ INT8-DR |
|---|---|---|---|---|---|
| v1 | 0.7275 | 0.7246 | 0.7286 | −0.0029 | +0.0011 |
| v2 | 0.7071 | 0.7000 | 0.7028 | −0.0071 | −0.0043 |
| v3 | 0.7061 | 0.7101 | 0.7067 | +0.0040 | +0.0006 |
| v4 | 0.6950 | 0.6998 | 0.6981 | +0.0048 | +0.0031 |
| v5 | 0.7328 | 0.7206 | 0.7295 | −0.0122 | −0.0032 |
| v6 | 0.7259 | 0.7118 | 0.7286 | −0.0142 | +0.0027 |

Note: this is the real ONNX Runtime data, and it tells a **different story than the manuscript's TFLite numbers**. Here, both INT8 variants track FP32 closely, and INT8-DR (−0.00002) is actually slightly *closer* to FP32 than full INT8 (−0.0046) — the opposite ordering isn't dramatic, but there's no INT8-DR "free lunch" narrative to invalidate here since both are within noise of FP32. File/weight sizes (86.4/67.8/72.8 KB) are identical across all 6 runs — quantization is deterministic given fixed calibration data.

---

## Table IV — Raspberry Pi 4 Deployment Benchmark (Cortex-A72, ONNX Runtime 1.27.0)

Single locked-governor run, CPU **overclocked to 1800 MHz** (stock is 1500 MHz — flag this if the manuscript claims stock clock), `performance` governor, 4 intra-op threads, real-time budget 2000 ms.

| Variant | Size (KB) | Mean Lat. (ms) | P95 (ms) | P99 (ms) | Margin | RAM warm (MB) | RAM run (MB) | Power (W) | Energy (mJ) | F1 | Sens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ONNX FP32 | 86.4 | 0.3830 | 0.4937 | 0.7596 | 5222× | 52.81 | 53.14 | 5.18 | 1.9851 | 0.7144 | 0.622 |
| ONNX INT8 | 67.8 | 0.5138 | 0.7309 | 1.2581 | 3892× | 52.88 | 53.16 | 4.95 | 2.5428 | 0.6963 | 0.598 |
| ONNX INT8-DR | 72.8 | 0.9023 | 0.9864 | 1.2629 | 2217× | 53.45 | 53.73 | 4.95 | 4.4668 | 0.7123 | 0.619 |

Cold start: FP32 205.12 ms, INT8 34.40 ms, INT8-DR 43.93 ms. CPU frequency held flat at 1800 MHz throughout all three runs (no throttling).

Important discrepancies vs. the manuscript's Table IIV, which reports TFLite numbers (162.3/54.7/51.3 KB, ~0.11/0.07/0.08 ms, 38.3/40.2/40.2 MB, ~3.0 W):
- This is **ONNX Runtime**, not TFLite — different runtime, different file sizes, different latencies entirely. The manuscript table can't be sourced from this benchmark as-is.
- On real hardware here, **FP32 is fastest** (0.38 ms) and **INT8-DR is slowest** (0.90 ms) — INT8 sits in between (0.51 ms). This does *not* reproduce the manuscript's claim that "full INT8 is Pareto-optimal" or that INT8-DR is "~13% slower than full INT8" (here it's ~76% slower than INT8, and both quantized variants are slower than FP32, not faster).
- Power estimates here (4.95–5.18 W) are noticeably higher than the manuscript's ≈3.0 W — consistent with the 1800 MHz overclock (manuscript describes 1.8 GHz too, but reports ≈3.0 W, which looks inconsistent with a locked `performance` governor at 1.8 GHz pulling more than idle power).

If this Pi 4 run is meant to replace Table IIV in the manuscript, the current draft's numbers (runtime, sizes, latency ordering, and power) will all need to be rewritten to match — they describe a different quantization runtime.

---

## Table V — Projected On-Device Latency (CMSIS-NN)

Identical across all 6 runs (deterministic calculation, not sampled):

| Platform | CPU | Clock | Projected Latency (ms) |
|---|---|---|---|
| STM32F4 | Cortex-M4 | 80 MHz | 10.01 |
| STM32F7 | Cortex-M7 | 216 MHz | 3.71 |

Assumptions: 400,449 MACs, 2 cycles/MAC. This matches the manuscript's Table V exactly.

---

## Summary of what to fix in the manuscript

1. **Table II**: manuscript claims Δ F1 = −0.003 ± 0.017 (window, threshold-optimal) — the real per-run window-level ΔF1 mean is **−0.0087 ± 0.0147** at the optimal threshold used by the logs, and the sign flips to positive at the trial level (+0.0080 ± 0.0117). Neither matches the manuscript's number exactly, and the manuscript doesn't distinguish window vs. trial level for this specific claim — worth clarifying which one is being reported.
2. **Table III/IIII (quantization)**: the manuscript's TFLite figures (54.7 KB / 51.3 KB, F1 0.708 vs 0.731) don't match the actual ONNX Runtime logs (67.8 KB / 72.8 KB, F1 0.7111 vs 0.7157). These appear to be two different export pipelines — the manuscript needs to state clearly which runtime (TFLite vs ONNX Runtime) the reported numbers came from, and the numbers in the current draft don't trace back to these 6 logs.
3. **Table IV/IIV (Pi 4 hardware)**: same issue — manuscript's runtime, file sizes, and the "INT8 is fastest, INT8-DR is 13% slower" claim are not supported by this ONNX Runtime benchmark, where FP32 is fastest and INT8-DR is slowest by a wide margin. This is the most important one to fix since it's a central claim (Discussion §5.2, the "Dynamic Range Quantization Paradox").
4. **Table V**: verified correct, consistent across all 6 logs.
