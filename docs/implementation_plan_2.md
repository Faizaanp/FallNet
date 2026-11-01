# Phase 3 — Quantization Pipeline (FP32 → INT8 → INT4)

## Are the Current Phase 2 Results Acceptable?

**Yes.** Here's the honest breakdown:

| What | Value | Verdict |
|------|-------|---------|
| Pretrained test F1 | 0.7257 | Acceptable for a 40K-param model |
| Scratch test F1 | 0.7389 | Slightly better than pretrained |
| Accuracy | 93.85%–94.33% | Strong — model rejects ADL well |
| Sensitivity | 0.71–0.72 | Catches ~71% of falls |
| Transfer Δ F1 | -0.013 | Negative — valid finding, report honestly |

> [!IMPORTANT]
> **The paper's novelty is NOT raw F1.** It's the quantization benchmark (C2), ARM deployment study (C3), and MCU projection (C4). These results are sufficient to proceed. The negative transfer learning result is interesting and publishable — it shows SisFall is large enough (50K windows) that pre-training from UniMiB doesn't add value, which IS a finding.

### Optional: One More Improvement to Try (peak_radius=3)

If you want to try one more thing before committing to these numbers, change `peak_radius=2` → `peak_radius=3` in [nodebookcode.py](file:///e:/project/paper1/code/nodebookcode.py#L74). This gives 7 fall windows per file instead of 5, which:
- Reduces class imbalance from ~90:10 to ~85:15
- Gives the model more positive examples to learn from
- May push F1 up by 2-5 percentage points

**But this is optional.** The current results are sufficient to proceed with Phase 3.

---

## Proposed Changes — Phase 3 Quantization Code

### Overview

The pipeline per [briefing Section 4.3](file:///e:/project/paper1/docs/Opus47_Briefing_Prompt.md#L61-L67):

```
PyTorch (.pth) → ONNX (opset 13) → TFLite via onnx2tf → 3 variants:
  ├── model_fp32.tflite    — FP32 baseline (verify accuracy matches PyTorch ±0.5%)
  ├── model_int8.tflite    — Full integer PTQ with representative dataset (100 val samples)
  └── model_int4.tflite    — Dynamic range weight-only quantization
```

> [!IMPORTANT]
> **Why onnx2tf instead of onnx-tf?** The `onnx-tf` package has known compatibility issues with newer TensorFlow versions and is poorly maintained. `onnx2tf` is the actively maintained replacement — it handles BatchNorm, AdaptiveAvgPool1d, and the permute op correctly.

### Cell-by-Cell Breakdown

#### [NEW] Cell 22 — Install Quantization Dependencies
- `pip install onnx onnx2tf onnxruntime onnxsim sng4onnx`
- These are needed on Kaggle (not pre-installed)

#### [NEW] Cell 23 — Export PyTorch → ONNX
- Load `sisfall_pretrained_best.pth` into FallCNN(num_classes=1)
- Replace classifier head to match Phase 2 architecture
- Export with `torch.onnx.export()` using opset 13
- Input shape: `(1, 40, 3)` — single window, time-first
- Verify ONNX output matches PyTorch output using `onnxruntime`

#### [NEW] Cell 24 — Convert ONNX → TFLite (3 variants)
- Use `onnx2tf` to convert ONNX → TF SavedModel
- Then `tf.lite.TFLiteConverter` to produce:
  1. **FP32**: No optimization — baseline reference
  2. **INT8**: Full integer PTQ with representative dataset (100 val samples)
  3. **INT4**: Weight-only quantization (dynamic range)
- Print model sizes for each variant

#### [NEW] Cell 25 — Evaluate TFLite Models on Test Set
- Run each `.tflite` model through the SisFall test set using `tf.lite.Interpreter`
- Compute accuracy, F1, sensitivity, specificity, precision for each
- Compare against PyTorch baseline to verify quantization accuracy drop

#### [NEW] Cell 26 — Quantization Summary Table (Table 3 in Paper)
- Side-by-side comparison: FP32 vs INT8 vs INT4
- Metrics: accuracy, F1, sensitivity, specificity, model size, compression ratio
- This becomes **Table 3** in the paper

> [!WARNING]
> **INT4 key finding (from briefing):** Cortex-A76 (Pi 5) has NO native 4-bit SIMD. TFLite unpacks INT4 weights to INT8 at runtime. Result: INT4 model size is ~50% smaller than INT8, but inference latency is IDENTICAL or slightly slower. This will be documented in Cell 26 and later confirmed with Pi 5 benchmarks.

---

## Verification Plan

### Automated Checks
1. **ONNX verification**: Compare ONNX output to PyTorch output on same input — must match within `atol=1e-5`
2. **FP32 TFLite accuracy**: Must match PyTorch accuracy within ±0.5% (briefing requirement)
3. **INT8 accuracy drop**: Expect ≤1% F1 drop (typical for well-calibrated PTQ)
4. **Model sizes**: FP32 should be ~161 KB, INT8 ~40 KB, INT4 ~20 KB

### Manual Verification
- User runs on Kaggle and pastes outputs back

