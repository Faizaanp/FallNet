"""Structure-only quantization audit (random weights; no data needed).

Reproduces the reviewers' hypothesis: exporting nn.GRU as the ONNX GRU operator leaves the
BiGRU in FP32 after ONNX Runtime quantization, whereas the manual (MatMul/Gemm) GRU is
quantized. Run:  python -m experiments.audit_quant_structure
"""
import os
import tempfile

import numpy as np
import torch

from fallnet import models as M
from fallnet import quant as Q


class LegacyWrapper(torch.nn.Module):
    """Export wrapper of the submitted notebook: native nn.GRU with a static h0 buffer."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("h0", torch.zeros(2, 1, 18))

    def forward(self, x):
        m = self.m
        f = m.features(x)
        out, _ = m.gru(f, self.h0)
        return m.classifier(out[:, -1, :])


def main(out_dir=None):
    out = out_dir or tempfile.mkdtemp()
    torch.manual_seed(0)
    X = np.random.RandomState(0).randn(300, 80, 4).astype(np.float32)
    rows = {}

    legacy = M.FallNet(1, readout="last").eval()
    p = os.path.join(out, "legacy_fp32.onnx")
    torch.onnx.export(LegacyWrapper(legacy), torch.randn(1, 80, 4), p, input_names=["input"],
                      output_names=["output"], opset_version=13, dynamo=False)
    pp = Q.preprocess(p, os.path.join(out, "legacy_pre.onnx"))
    rows["legacy FP32 (native GRU op)"] = Q.audit_onnx(pp)
    q = Q.quantize_variant(pp, os.path.join(out, "legacy_int8.onnx"), "static_qop", X[:200], per_channel=False)
    rows["legacy INT8 static (as submitted)"] = Q.audit_onnx(q)
    d = Q.quantize_variant(pp, os.path.join(out, "legacy_dr.onnx"), "dynamic")
    rows["legacy INT8-DR (as submitted)"] = Q.audit_onnx(d)

    man = M.FallNet(1, readout="hn").eval().to_manual_gru()
    p2 = Q.export_onnx(man, os.path.join(out, "manual_fp32.onnx"))
    pp2 = Q.preprocess(p2, os.path.join(out, "manual_pre.onnx"))
    rows["manual-GRU FP32"] = Q.audit_onnx(pp2)
    for kind, pc in (("static_qop", False), ("static_qdq", True), ("static_qop", True)):
        name = f"manual_{kind}_{'pc' if pc else 'pt'}.onnx"
        qq = Q.quantize_variant(pp2, os.path.join(out, name), kind, X[:200], per_channel=pc)
        rows[f"manual-GRU INT8 {kind} {'per-channel' if pc else 'per-tensor'}"] = Q.audit_onnx(qq)
    dd = Q.quantize_variant(pp2, os.path.join(out, "manual_dr.onnx"), "dynamic")
    rows["manual-GRU INT8-DR"] = Q.audit_onnx(dd)

    print(f"\n{'variant':<48}{'file KB':>9}{'int8 share':>12}{'native GRU':>12}")
    for k, a in rows.items():
        print(f"{k:<48}{a['file_kb']:>9.1f}{a['quantized_fraction']:>12.1%}{str(a['has_native_gru_op']):>12}")
    for k, a in rows.items():
        Q.print_audit(k, a)
    return rows


if __name__ == "__main__":
    main()

