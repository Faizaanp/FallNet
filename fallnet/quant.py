"""ONNX export, quantization audit and quantization variants.

Why this module exists: the submitted paper exported ``nn.GRU`` as the ONNX ``GRU`` operator.
ONNX Runtime's quantizer does not quantize that operator, so the "INT8" models kept ~half of
the weights (the BiGRU) in FP32. Here the GRU is exported as explicit MatMul/Gemm/Sigmoid/Tanh
nodes (``ManualBiGRU``) and every exported graph is audited (op types, weight dtypes).
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quant_pre_process, quantize_dynamic, quantize_static)

_DT = {TensorProto.FLOAT: "fp32", TensorProto.INT8: "int8", TensorProto.UINT8: "uint8",
       TensorProto.INT32: "int32", TensorProto.INT64: "int64", TensorProto.FLOAT16: "fp16"}


# ------------------------------------------------------------------ export
def export_onnx(model, path, seq_len=80, channels=4, opset=13):
    """Export a FallNet whose GRU is the ManualBiGRU (use ``model.to_manual_gru()``)."""
    model = model.cpu().eval()
    dummy = torch.randn(1, seq_len, channels)
    torch.onnx.export(model, dummy, path, input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
                      opset_version=opset, do_constant_folding=True, dynamo=False)
    return path


def preprocess(path_in, path_out):
    quant_pre_process(input_model_path=path_in, output_model_path=path_out)
    return path_out


# ------------------------------------------------------------------ audit
def audit_onnx(path) -> dict:
    """Report which operators exist and which weights are INT8 vs FP32.

    Returns: op_counts, weight bytes by dtype, bytes by consuming op type, quantized_fraction
    (share of weight bytes stored as int8/uint8) and fp32_op_types_with_weights.
    """
    m = onnx.load(path)
    init = {i.name: i for i in m.graph.initializer}
    consumers = defaultdict(set)
    for n in m.graph.node:
        for inp in n.input:
            if inp in init:
                consumers[inp].add(n.op_type)
    bytes_by_dtype, bytes_by_op, fp32_ops = Counter(), Counter(), Counter()
    for name, t in init.items():
        arr = numpy_helper.to_array(t)
        dt = _DT.get(t.data_type, str(t.data_type))
        b = arr.nbytes
        bytes_by_dtype[dt] += b
        for op in consumers.get(name, {"(unused/const)"}):
            bytes_by_op[(op, dt)] += b
            if dt == "fp32" and b > 64:
                fp32_ops[op] += b
    w_int = bytes_by_dtype["int8"] + bytes_by_dtype["uint8"]
    w_fp = bytes_by_dtype["fp32"]
    ops = Counter(n.op_type for n in m.graph.node)
    return dict(
        file_kb=os.path.getsize(path) / 1024,
        op_counts=dict(ops),
        weight_bytes_by_dtype=dict(bytes_by_dtype),
        weight_bytes_by_op={f"{o}:{d}": b for (o, d), b in bytes_by_op.items()},
        quantized_fraction=w_int / max(1, w_int + w_fp),
        fp32_weight_ops_over_64B=dict(fp32_ops),
        has_native_gru_op="GRU" in ops,
    )


def print_audit(name, a):
    print(f"--- {name}: {a['file_kb']:.1f} KB file | native GRU op: {a['has_native_gru_op']} | "
          f"int8 share of weight bytes: {a['quantized_fraction']:.1%}")
    print("    weight bytes by dtype:", a["weight_bytes_by_dtype"])
    print("    ops:", a["op_counts"])
    print("    FP32 weights still consumed by:", a["fp32_weight_ops_over_64B"])


# ------------------------------------------------------------------ quantization
class _Calib(CalibrationDataReader):
    def __init__(self, X, name="input"):
        self.X, self.name, self.i = X.astype(np.float32), name, 0

    def get_next(self):
        if self.i >= len(self.X):
            return None
        b = self.X[self.i:self.i + 1]
        self.i += 1
        return {self.name: b}

    def rewind(self):
        self.i = 0


def calibration_set(X_val, y_val, n=500, balanced=True, seed=42):
    rng = np.random.RandomState(seed)
    if balanced:
        a, f = np.where(y_val == 0)[0], np.where(y_val == 1)[0]
        idx = np.concatenate([rng.choice(a, min(n // 2, len(a)), replace=False),
                              rng.choice(f, min(n // 2, len(f)), replace=False)])
    else:
        idx = rng.choice(len(X_val), min(n, len(X_val)), replace=False)
    rng.shuffle(idx)
    return X_val[idx]


def quantize_variant(fp32_path, out_path, kind, calib_X=None, calibrate="minmax", **kw):
    """kind: 'static_qop' | 'static_qdq' | 'dynamic'. per_channel / nodes_to_quantize via kw."""
    method = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
              "percentile": CalibrationMethod.Percentile}[calibrate]
    if kind.startswith("static"):
        quantize_static(fp32_path, out_path, _Calib(calib_X),
                        quant_format=QuantFormat.QDQ if kind == "static_qdq" else QuantFormat.QOperator,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        per_channel=kw.get("per_channel", False), calibrate_method=method,
                        nodes_to_quantize=kw.get("nodes_to_quantize"),
                        extra_options=kw.get("extra_options"))
    elif kind == "dynamic":
        extra = {"DefaultTensorType": TensorProto.FLOAT}
        if kw.get("extra_options"):
            extra.update(kw["extra_options"])
        quantize_dynamic(fp32_path, out_path, weight_type=QuantType.QInt8,
                         op_types_to_quantize=kw.get("op_types", ["MatMul", "Gemm", "Conv"]),
                         per_channel=kw.get("per_channel", False),
                         extra_options=extra)
    else:
        raise ValueError(kind)
    return out_path


# ------------------------------------------------------------------ running
def make_session(path, threads=1, opt_level="all", profiling=False):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = {"all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
                                   "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                                   "none": ort.GraphOptimizationLevel.ORT_DISABLE_ALL}[opt_level]
    so.enable_profiling = profiling
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def run_logits(path_or_sess, X, bs=512, threads=1):
    sess = make_session(path_or_sess, threads) if isinstance(path_or_sess, str) else path_or_sess
    name = sess.get_inputs()[0].name
    return np.concatenate([sess.run(None, {name: X[i:i + bs].astype(np.float32)})[0]
                           for i in range(0, len(X), bs)]).reshape(len(X), -1)


def check_equivalence(torch_model, onnx_path, X, n=500, logit_tol=1e-4):
    """FP32 export must match PyTorch; returns max|diff| (assert for FP32, report for INT8)."""
    from .train import predict_logits
    ref = predict_logits(torch_model.cpu(), X[:n], torch.device("cpu"))
    got = run_logits(onnx_path, X[:n])
    d = float(np.abs(ref - got).max())
    agree = float(((ref > 0) == (got > 0)).mean())
    return dict(max_abs_logit_diff=d, decision_agreement=agree, ok_fp32=d < logit_tol)


def profile_ops(path, X, runs=200, threads=1):
    """Per-operator time (ms/inference) using ORT profiling."""
    sess = make_session(path, threads, profiling=True)
    name = sess.get_inputs()[0].name
    for i in range(runs):
        sess.run(None, {name: X[i % len(X):i % len(X) + 1].astype(np.float32)})
    prof = sess.end_profiling()
    ev = json.load(open(prof))
    os.remove(prof)
    per_op = defaultdict(float)
    for e in ev:
        if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time"):
            per_op[e["args"]["op_name"]] += e["dur"] / 1000.0   # us -> ms
    return {k: v / runs for k, v in sorted(per_op.items(), key=lambda kv: -kv[1])}


# ------------------------------------------------------------------ per-layer sensitivity
GROUPS = {
    "conv1": r"(dw1|pw1)", "conv2": r"(dw2|pw2)", "conv3": r"(dw3|pw3)",
    "se1": r"se1", "se2": r"se2",
    "gru_input_proj": r"gru/ih_", "gru_recurrent_proj": r"gru/hh_",
    "classifier": r"classifier",
}


def group_nodes(onnx_path):
    m = onnx.load(onnx_path)
    out = {g: [] for g in GROUPS}
    for n in m.graph.node:
        if n.op_type not in ("Conv", "MatMul", "Gemm"):
            continue
        for g, pat in GROUPS.items():
            if re.search(pat, n.name):
                out[g].append(n.name)
                break
    return out


class _NativeGRUExportWrapper(torch.nn.Module):
    """Export wrapper with a static batch=1 h0 buffer for native nn.GRU (legacy / hybrid QAT)."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        gh = model.widths[3]
        self.register_buffer("h0", torch.zeros(2, 1, gh))

    def forward(self, x):
        m = self.model
        f = m.features(x)
        out, h_n = m.gru(f, self.h0)
        if m.readout == "hn":
            rep = torch.cat([h_n[0], h_n[1]], dim=1)
        elif m.readout == "last":
            rep = out[:, -1, :]
        else:
            rep = out.mean(dim=1)
        return m.classifier(rep)


def export_native_gru_onnx(model, path, seq_len=80, channels=4, opset=13):
    """Export a FallNet keeping the native ONNX GRU op (batch=1) for hybrid-QAT / legacy audit."""
    wrapper = _NativeGRUExportWrapper(model.cpu().eval()).eval()
    dummy = torch.randn(1, seq_len, channels)
    torch.onnx.export(wrapper, dummy, path, input_names=["input"], output_names=["output"],
                      opset_version=opset, do_constant_folding=True, dynamo=False)
    return path


def layer_sensitivity_sweep(fp32_preprocessed_path: str, calib_X: np.ndarray,
                            X_test: np.ndarray, y_test: np.ndarray, out_dir: str) -> dict:
    """Quantize one architectural block at a time (all others FP32) to measure per-block F1 cost."""
    from . import evaluate as E
    from .train import sigmoid

    os.makedirs(out_dir, exist_ok=True)
    base_probs = sigmoid(run_logits(fp32_preprocessed_path, X_test)).ravel()
    base_m = E.window_metrics(y_test, base_probs, 0.5)
    groups = group_nodes(fp32_preprocessed_path)
    results = {"fp32_baseline": base_m, "blocks": {}}
    for g_name, nodes in groups.items():
        if not nodes:
            continue
        out_p = os.path.join(out_dir, f"sens_only_{g_name}.onnx")
        quantize_variant(fp32_preprocessed_path, out_p, "static_qop", calib_X=calib_X,
                         per_channel=False, nodes_to_quantize=nodes)
        aud = audit_onnx(out_p)
        probs = sigmoid(run_logits(out_p, X_test)).ravel()
        m = E.window_metrics(y_test, probs, 0.5)
        results["blocks"][g_name] = dict(
            n_nodes=len(nodes),
            int8_weight_share=aud["quantized_fraction"],
            f1=m["f1"],
            delta_f1=m["f1"] - base_m["f1"],
            auprc=m["auprc"],
            delta_auprc=m["auprc"] - base_m["auprc"],
            sensitivity=m["sensitivity"],
            specificity=m["specificity"],
        )
    return results

