#cell 21 — Generate 3 Model Variants (FP32 + INT8 + INT8-DR) + Evaluation
# ═══════════════════════════════════════════════════════════════════════════════
# Prerequisites from earlier cells:
#   model_fp32_cpu  — FallNet loaded on CPU (cell 19)
#   X_test, y_test  — SisFall test data (cell 3)
#   X_val, y_val    — SisFall validation data (cell 3)
#   ids_test        — file IDs for trial-level eval (cell 3)
#   evaluate_trial_level — function from cell 13
# ═══════════════════════════════════════════════════════════════════════════════

import subprocess, sys, os, glob
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

# ── 1. Fix ONNX Export — Explicit h0 for BiGRU ─────────────────────────────

class FallNetExportWrapper(nn.Module):
    """Wrapper that passes explicit h0 to GRU so ONNX encodes the correct shape."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer('h0', torch.zeros(2, 1, 18))  # [num_dirs, batch, hidden]

    def forward(self, x):
        m = self.model
        x = x.permute(0, 2, 1)
        x = m.dw1(x); x = m.pw1(x)
        x = torch.relu(m.bn1(x)); x = m.se1(x); x = m.pool1(x)
        x = m.dw2(x); x = m.pw2(x)
        x = torch.relu(m.bn2(x)); x = m.se2(x); x = m.pool2(x)
        x = m.dw3(x); x = m.pw3(x)
        x = torch.relu(m.bn3(x))
        x = x.permute(0, 2, 1)
        x, _ = m.gru(x, self.h0)
        x = x[:, -1, :]
        return m.classifier(x)

wrapper = FallNetExportWrapper(model_fp32_cpu)
wrapper.eval()

# Sanity: wrapper == original
with torch.no_grad():
    test_in = torch.from_numpy(X_val[0:1]).float()
    diff = (model_fp32_cpu(test_in) - wrapper(test_in)).abs().max().item()
    assert diff < 1e-6, f"Wrapper mismatch: {diff}"
    print(f"✅ Wrapper verified (diff={diff:.2e})")

# Export
dummy = torch.randn(1, 80, 4)
torch.onnx.export(
    wrapper, dummy, "fallnet_fixed.onnx",
    input_names=["input"], output_names=["output"],
    opset_version=13, do_constant_folding=True,
    dynamo=False
)
print(f"✅ Exported fallnet_fixed.onnx ({os.path.getsize('fallnet_fixed.onnx')/1024:.1f} KB)")

# Verify ONNX == PyTorch
sess_v = ort.InferenceSession("fallnet_fixed.onnx", providers=["CPUExecutionProvider"])
with torch.no_grad():
    for i in range(5):
        s = X_val[i:i+1].astype(np.float32)
        pt = model_fp32_cpu(torch.from_numpy(s).float()).item()
        ox = sess_v.run(None, {"input": s})[0].flatten()[0]
        assert abs(pt - float(ox)) < 1e-5
print("✅ ONNX FP32 matches PyTorch (5 samples)")


# ── 2. Preprocess ONNX for quantization ─────────────────────────────────────
# This fuses Conv+BN, removes unused nodes, and prepares the graph.
# Without this, quantization adds Q/DQ nodes around unfused BN ops → bloat.

from onnxruntime.quantization import quant_pre_process

quant_pre_process(
    input_model_path="fallnet_fixed.onnx",
    output_model_path="fallnet_preprocessed.onnx"
)
print(f"✅ Preprocessed: fallnet_preprocessed.onnx ({os.path.getsize('fallnet_preprocessed.onnx')/1024:.1f} KB)")


# ── 3. Generate 3 ONNX Variants ────────────────────────────────────────────
from onnxruntime.quantization import (
    quantize_static, quantize_dynamic,
    QuantType, QuantFormat, CalibrationDataReader
)

# --- 3a. FP32 (already done — use preprocessed version for consistency) ---
# The FP32 model is fallnet_preprocessed.onnx (BN fused, optimized)
fp32_path = "fallnet_preprocessed.onnx"

# --- 3b. INT8 Static (Full PTQ) ---
class CalibReader(CalibrationDataReader):
    def __init__(self, X_calib, batch_size=1):
        self.X = X_calib.astype(np.float32)
        self.idx = 0
        self.batch_size = batch_size
    def get_next(self):
        if self.idx >= len(self.X):
            return None
        batch = self.X[self.idx : self.idx + self.batch_size]
        self.idx += self.batch_size
        return {'input': batch}

np.random.seed(42)
adl_idx = np.where(y_val == 0)[0]
fall_idx = np.where(y_val == 1)[0]
calib_idx = np.concatenate([
    np.random.choice(adl_idx, min(250, len(adl_idx)), replace=False),
    np.random.choice(fall_idx, min(250, len(fall_idx)), replace=False)
])
np.random.shuffle(calib_idx)

int8_path = "fallnet_int8_v2.onnx"
quantize_static(
    model_input="fallnet_preprocessed.onnx",
    model_output=int8_path,
    calibration_data_reader=CalibReader(X_val[calib_idx], batch_size=1),
    quant_format=QuantFormat.QOperator,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    per_channel=False
)
print(f"✅ INT8 Static: {int8_path} ({os.path.getsize(int8_path)/1024:.1f} KB)")

# --- 3c. INT8-DR (Dynamic Range) ---
int8dr_path = "fallnet_int8dr_v2.onnx"
quantize_dynamic(
    model_input="fallnet_preprocessed.onnx",
    model_output=int8dr_path,
    weight_type=QuantType.QInt8,
    op_types_to_quantize=['MatMul', 'Gemm', 'Conv']
)
print(f"✅ INT8-DR: {int8dr_path} ({os.path.getsize(int8dr_path)/1024:.1f} KB)")


# ── 4. Evaluate All 3 Models ───────────────────────────────────────────────
def evaluate_onnx(model_path, X_data, y_data, threshold=0.5, name="Model"):
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    all_probs = []
    for i in range(len(X_data)):
        out = sess.run(None, {inp_name: X_data[i:i+1].astype(np.float32)})[0]
        logit = float(out.flatten()[0])
        all_probs.append(1.0 / (1.0 + np.exp(-logit)))
    probs = np.array(all_probs)
    preds = (probs >= threshold).astype(int)
    return {
        'name': name,
        'size_kb': os.path.getsize(model_path) / 1024,
        'accuracy': accuracy_score(y_data, preds),
        'f1': f1_score(y_data, preds, zero_division=0),
        'sensitivity': recall_score(y_data, preds, zero_division=0),
        'specificity': recall_score(y_data, preds, pos_label=0, zero_division=0),
        'precision': precision_score(y_data, preds, zero_division=0),
        'probs': probs
    }

models = [
    (fp32_path,    "ONNX FP32"),
    (int8_path,    "ONNX INT8 (full PTQ)"),
    (int8dr_path,  "ONNX INT8-DR"),
]

results = []
for path, name in models:
    print(f"  Evaluating {name} ({path})...")
    r = evaluate_onnx(path, X_test, y_test, 0.5, name)
    results.append(r)


# ── 5. Also compute actual weight-only sizes ────────────────────────────────
# ONNX file size != model weight size. ONNX includes graph metadata,
# node definitions, and (for quantized models) scale/zero-point tensors.
# Report actual parameter memory for the paper.
import onnx

def get_weight_bytes(onnx_path):
    """Sum the raw byte size of all initializer tensors (= actual weights)."""
    model = onnx.load(onnx_path)
    total = 0
    for init in model.graph.initializer:
        total += len(init.raw_data) if init.raw_data else 0
    return total

for r, (path, _) in zip(results, models):
    wb = get_weight_bytes(path)
    r['weight_kb'] = wb / 1024

# ── 6. Print Results ────────────────────────────────────────────────────────
print(f"\n{'='*120}")
print(f"  TABLE 3 — Quantization Benchmark [ONNX Runtime] (SisFall Test, threshold = 0.5)")
print(f"{'='*120}")
print(f"{'Variant':<28} | {'File (KB)':>9} | {'Wt (KB)':>8} | {'Accuracy':>9} | {'F1':>7} | {'Sens':>6} | {'Spec':>6} | {'Prec':>6}")
print(f"{'-'*120}")

for r in results:
    print(f"{r['name']:<28} | {r['size_kb']:>9.1f} | {r['weight_kb']:>8.1f} | {r['accuracy']:>8.2%} | "
          f"{r['f1']:>6.4f} | {r['sensitivity']:>5.4f} | {r['specificity']:>5.4f} | {r['precision']:>5.4f}")

print(f"{'='*120}")
print(f"  File (KB) = total .onnx file including graph metadata")
print(f"  Wt (KB)   = actual weight tensor bytes (what matters for on-device RAM)")

if len(results) >= 2:
    fp32_f1 = results[0]['f1']
    print(f"\n  Quantization Impact (vs {results[0]['name']}):")
    for r in results[1:]:
        delta = r['f1'] - fp32_f1
        print(f"    {r['name']}: ΔF1 = {delta:+.4f}")


# ── 7. Trial-Level Evaluation ───────────────────────────────────────────────
print(f"\n{'='*120}")
print(f"  TRIAL-LEVEL EVALUATION (Duan protocol: ≥2 consecutive fall windows)")
print(f"{'='*120}")

for r in results:
    preds_window = (r['probs'] >= 0.5).astype(int)
    evaluate_trial_level(y_test, preds_window, ids_test, 2, r['name'])


# ── 8. Save for Pi 4 transfer ──────────────────────────────────────────────
np.save("X_test_sisfall.npy", X_test)
print(f"\n📁 Saved X_test_sisfall.npy ({X_test.shape}, {X_test.nbytes/1024:.0f} KB)")

print(f"\n📁 ONNX files for Pi 4 transfer:")
for path, name in models:
    if os.path.exists(path):
        wb = get_weight_bytes(path)
        print(f"   {path}: {os.path.getsize(path)/1024:.1f} KB file / {wb/1024:.1f} KB weights — {name}")

print(f"\n   Install onnxruntime on Pi:  pip install onnxruntime")
print(f"   Copy the 3 .onnx files + X_test_sisfall.npy to the Pi for benchmarking.")
