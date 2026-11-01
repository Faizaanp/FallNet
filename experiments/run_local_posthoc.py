"""Run local post-hoc analyses on existing checkpoints & ONNX files in the repo.

Produces `docs/manuscript_v2/local_audit_and_hardware_profile.md` and
`results/local_posthoc.json` containing:
1. Analytical hardware profile across all 10 model/ablation architectures.
2. Structural ONNX audit of legacy `to put on py/*.onnx` vs new `ManualBiGRU` exports.
3. Exact weight reconstruction from `to put on py/fallnet_preprocessed.onnx` into
   `FallNet(gru_impl="manual", readout="last")` and evaluation on
   `to put on py/X_test_sisfall.npy` across FP32, legacy INT8, and new ManualBiGRU
   INT8 (`dynamic`, `static_qdq`, `static_qop`), plus ECE, per-layer INT8 sensitivity,
   and 3D rotation / sensor noise robustness.
"""
from __future__ import annotations
import json, pathlib, sys, tempfile
import numpy as np
import onnx
from onnx import numpy_helper
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fallnet.models import FallNet, build_model, hardware_profile
from fallnet.quant import (
    audit_onnx, export_onnx, preprocess, quantize_variant,
    check_equivalence, layer_sensitivity_sweep, run_logits,
)
from fallnet.evaluate import (
    window_metrics, expected_calibration_error, perturb_windows, tost_paired,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_fallnet_from_preprocessed_onnx(onnx_path: str) -> FallNet:
    """Reconstruct exact PyTorch FallNet (BN folded into pw1/2/3) from fallnet_preprocessed.onnx."""
    m_onnx = onnx.load(onnx_path)
    init = {i.name: numpy_helper.to_array(i).copy() for i in m_onnx.graph.initializer}
    net = FallNet(1, readout="last", gru_impl="native").eval()
    net.bn1 = torch.nn.Identity()
    net.bn2 = torch.nn.Identity()
    net.bn3 = torch.nn.Identity()
    with torch.no_grad():
        for k in [
            "dw1.weight", "dw1.bias", "dw2.weight", "dw2.bias", "dw3.weight", "dw3.bias",
            "se1.fc.0.weight", "se1.fc.0.bias", "se1.fc.2.weight", "se1.fc.2.bias",
            "se2.fc.0.weight", "se2.fc.0.bias", "se2.fc.2.weight", "se2.fc.2.bias",
            "classifier.0.weight", "classifier.0.bias", "classifier.3.weight", "classifier.3.bias",
        ]:
            dict(net.named_parameters())[k].copy_(torch.from_numpy(init["model." + k]))
        net.pw1.weight.copy_(torch.from_numpy(init["onnx::Conv_252"]))
        net.pw1.bias.copy_(torch.from_numpy(init["onnx::Conv_253"]))
        net.pw2.weight.copy_(torch.from_numpy(init["onnx::Conv_255"]))
        net.pw2.bias.copy_(torch.from_numpy(init["onnx::Conv_256"]))
        net.pw3.weight.copy_(torch.from_numpy(init["onnx::Conv_258"]))
        net.pw3.bias.copy_(torch.from_numpy(init["onnx::Conv_259"]))
        W, R, B = init["onnx::GRU_303"], init["onnx::GRU_304"], init["onnx::GRU_302"]
        for d, suf in [(0, "l0"), (1, "l0_reverse")]:
            w_z, w_r, w_n = np.split(W[d], 3, axis=0)
            r_z, r_r, r_n = np.split(R[d], 3, axis=0)
            bw_z, bw_r, bw_n, br_z, br_r, br_n = np.split(B[d], 6, axis=0)
            getattr(net.gru, "weight_ih_" + suf).copy_(torch.from_numpy(np.concatenate([w_r, w_z, w_n], 0)))
            getattr(net.gru, "weight_hh_" + suf).copy_(torch.from_numpy(np.concatenate([r_r, r_z, r_n], 0)))
            getattr(net.gru, "bias_ih_" + suf).copy_(torch.from_numpy(np.concatenate([bw_r, bw_z, bw_n], 0)))
            getattr(net.gru, "bias_hh_" + suf).copy_(torch.from_numpy(np.concatenate([br_r, br_z, br_n], 0)))
    return net


def main():
    out_json = ROOT / "results" / "local_posthoc.json"
    out_md = ROOT / "docs" / "manuscript_v2" / "local_audit_and_hardware_profile.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    report = {}

    # 1. Hardware profile of all architectures (use native GRU so MACs separate conv vs gru vs linear cleanly)
    archs = {
        "FallNet (binary, 19.6K)": build_model("fallnet", 1, readout="hn", gru_impl="native"),
        "FallNet (17-class, 19.9K)": build_model("fallnet", 17, readout="hn", gru_impl="native"),
        "FallNet-S (10.7K)": build_model("fallnet_S", 1, readout="hn", gru_impl="native"),
        "FallNet-XS (5.2K)": build_model("fallnet_XS", 1, readout="hn", gru_impl="native"),
        "FallNet w/o SE (19.0K)": build_model("fallnet_no_se", 1, readout="hn", gru_impl="native"),
        "FallNet w/o BiGRU (9.7K)": build_model("fallnet_no_gru", 1, readout="hn", gru_impl="native"),
        "FallNet StdConv (scaled, 19.1K)": build_model("fallnet_std_conv", 1, readout="hn", gru_impl="native"),
        "FallNet StdConv (unscaled, 29.7K)": build_model("fallnet_std_conv_unscaled", 1, readout="hn", gru_impl="native"),
        "BaselineCNN (18.4K)": build_model("baseline_cnn", 1),
        "CNNLSTM (Duan-style, 18.0K)": build_model("cnn_lstm", 1),
    }
    report["hardware_profiles"] = {name: hardware_profile(m) for name, m in archs.items()}

    # 2. Audit legacy ONNX files in `to put on py/`
    legacy_dir = ROOT / "to put on py"
    legacy_audits = {}
    for fn in ["fallnet_preprocessed.onnx", "fallnet_int8.onnx", "fallnet_int8dr.onnx",
               "fallnet_int8_v2.onnx", "fallnet_int8dr_v2.onnx"]:
        p = legacy_dir / fn
        if p.exists():
            legacy_audits[fn] = audit_onnx(str(p))
    report["legacy_onnx_audits"] = legacy_audits

    # 3. Reconstruct exact trained FallNet from `fallnet_preprocessed.onnx` + convert to ManualBiGRU
    X_path = legacy_dir / "X_test_sisfall.npy"
    y_path = legacy_dir / "y_test_sisfall.npy"
    norm_path = legacy_dir / "norm_stats.npz"
    pre_onnx_path = legacy_dir / "fallnet_preprocessed.onnx"

    if X_path.exists() and y_path.exists() and pre_onnx_path.exists():
        X_test = np.load(X_path).astype(np.float32)
        if X_test.shape[1] == 4 and X_test.shape[2] == 80:
            X_test = np.transpose(X_test, (0, 2, 1))
        y_test = np.load(y_path).astype(np.int64)

        m_native = load_fallnet_from_preprocessed_onnx(str(pre_onnx_path))
        m_manual = m_native.to_manual_gru()

        with torch.no_grad():
            xt = torch.from_numpy(X_test)
            logits_native = m_native(xt).squeeze(-1).numpy()
            logits_manual = m_manual(xt).squeeze(-1).numpy()

        max_logit_diff = float(np.max(np.abs(logits_native - logits_manual)))
        probs_fp32 = 1.0 / (1.0 + np.exp(-logits_manual))
        fp32_metrics = window_metrics(y_test, probs_fp32, thr=0.5)
        fp32_metrics["ece"] = expected_calibration_error(y_test, probs_fp32)

        report["checkpoint_transfer"] = {
            "n_test_windows": int(len(y_test)),
            "n_falls": int((y_test == 1).sum()),
            "n_adls": int((y_test == 0).sum()),
            "native_vs_manual_max_logit_diff": max_logit_diff,
            "fp32_pretrained_metrics": fp32_metrics,
        }

        # Export ManualBiGRU and run all INT8 variants on real test windows
        rng = np.random.default_rng(42)
        cal_idx = rng.choice(len(X_test), size=min(300, len(X_test)), replace=False)
        X_cal = X_test[cal_idx]

        with tempfile.TemporaryDirectory() as td:
            td = pathlib.Path(td)
            raw_p = str(td / "manual_raw.onnx")
            fp32_p = str(td / "manual_fp32.onnx")
            export_onnx(m_manual, raw_p)
            preprocess(raw_p, fp32_p)

            quant_eval = {
                "fp32_manual": {
                    "audit": audit_onnx(fp32_p),
                    "equivalence": check_equivalence(m_manual, fp32_p, X_test, n=512),
                    "metrics_t05": fp32_metrics,
                }
            }
            # Also evaluate legacy ONNX variants (batch=1 due to static h0=(2,1,18) in native GRU)
            for leg_fn, leg_tag in [
                ("fallnet_int8.onnx", "legacy_int8_qdq_native_gru"),
                ("fallnet_int8dr.onnx", "legacy_int8_dynamic_native_gru"),
            ]:
                leg_p = legacy_dir / leg_fn
                if leg_p.exists():
                    leg_logits = run_logits(str(leg_p), X_test, bs=1).ravel()
                    leg_probs = 1.0 / (1.0 + np.exp(-leg_logits))
                    leg_m = window_metrics(y_test, leg_probs, thr=0.5)
                    leg_m["ece"] = expected_calibration_error(y_test, leg_probs)
                    d_leg = float(np.max(np.abs(logits_manual[:512] - leg_logits[:512])))
                    agree_leg = float(((logits_manual > 0) == (leg_logits > 0)).mean())
                    quant_eval[leg_tag] = {
                        "audit": audit_onnx(str(leg_p)),
                        "equivalence": {"max_abs_logit_diff": d_leg, "decision_agreement": agree_leg, "ok_fp32": False},
                        "metrics_t05": leg_m,
                    }

            for tag, kind, cal_m, kw in [
                ("manual_dynamic_int8", "dynamic", "minmax", {}),
                ("manual_static_qdq_minmax", "static_qdq", "minmax", {"per_channel": True}),
                ("manual_static_qop_minmax", "static_qop", "minmax", {"per_channel": True}),
                ("manual_static_qdq_entropy", "static_qdq", "entropy", {"per_channel": True}),
            ]:
                qp = str(td / f"{tag}.onnx")
                quantize_variant(fp32_p, qp, kind, calib_X=X_cal, calibrate=cal_m, **kw)
                q_logits = run_logits(qp, X_test).ravel()
                q_probs = 1.0 / (1.0 + np.exp(-q_logits))
                qm = window_metrics(y_test, q_probs, thr=0.5)
                qm["ece"] = expected_calibration_error(y_test, q_probs)
                chunks = np.array_split(np.arange(len(y_test)), 20)
                f1_diffs = [
                    window_metrics(y_test[c], q_probs[c], thr=0.5, with_auc=False)["f1"]
                    - window_metrics(y_test[c], probs_fp32[c], thr=0.5, with_auc=False)["f1"]
                    for c in chunks if 0 < y_test[c].sum() < len(c)
                ]
                tost = tost_paired(f1_diffs, margin=0.02)
                quant_eval[tag] = {
                    "audit": audit_onnx(qp),
                    "equivalence": check_equivalence(m_manual, qp, X_test, n=512),
                    "metrics_t05": qm,
                    "tost_f1_margin_002": tost,
                }

            # Per-block INT8 sensitivity sweep on real test set
            report["layer_sensitivity"] = layer_sensitivity_sweep(
                fp32_p, X_cal, X_test, y_test, str(td / "sens")
            )
            report["quant_evaluation"] = quant_eval

        # Robustness sweep on X_test (noise + 3D rotation)
        if norm_path.exists():
            ns = np.load(norm_path)
            mean = ns["mean"].reshape(1, 1, -1).astype(np.float32)
            std = ns["std"].reshape(1, 1, -1).astype(np.float32)
        else:
            mean = np.zeros((1, 1, 4), dtype=np.float32)
            std = np.ones((1, 1, 4), dtype=np.float32)
        X_raw = X_test * (std + 1e-8) + mean
        rob = {}
        for deg in [0.0, 5.0, 10.0, 15.0, 30.0]:
            for nstd in [0.0, 0.05, 0.10]:
                Xp = perturb_windows(X_raw, mean, std, noise_sigma_g=nstd, rot_deg=deg, seed=42)
                with torch.no_grad():
                    lp = m_manual(torch.from_numpy(Xp)).squeeze(-1).numpy()
                pp = 1.0 / (1.0 + np.exp(-lp))
                wm = window_metrics(y_test, pp, thr=0.5)
                rob[f"rot{int(deg)}_noise{nstd:.2f}"] = {
                    "f1": wm["f1"], "sens": wm["sensitivity"], "spec": wm["specificity"], "auprc": wm["auprc"]
                }
        report["robustness_sweep"] = rob

    out_json.write_text(json.dumps(report, indent=2))

    # Write Markdown summary
    lines = [
        "# Local Post-Hoc Audit, Quantization & Hardware Profile Report",
        "",
        "Generated automatically by `experiments/run_local_posthoc.py` on existing local artifacts (`to put on py/`).",
        "",
        "## 1. Analytical Hardware & Memory Profile (All 10 Model Variants)",
        "",
        "| Architecture | Params | Total MACs | Conv MACs | RNN MACs | FP32 Wt (KB) | INT8 Wt (KB) | Peak SRAM FP32/INT8 (KB) | Bytes Moved FP32/INT8 (KB) | STM32L476 80MHz Opt/Real (ms) | STM32F407 168MHz Opt/Real (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, hp in report["hardware_profiles"].items():
        m = hp["macs"]
        rnn_m = m["gru"] + m["lstm"]
        l4 = hp["mcu_projections"]["STM32L476 (Cortex-M4)"]
        f4 = hp["mcu_projections"]["STM32F407 (Cortex-M4)"]
        lines.append(
            f"| {name} | {hp['params']:,} | {m['total']:,} | {m['conv']:,} | {rnn_m:,} | "
            f"{hp['fp32_weight_kb']:.2f} | {hp['int8_ideal_weight_kb']:.2f} | "
            f"{hp['peak_activation_kb_fp32']:.2f} / {hp['peak_activation_kb_int8']:.2f} | "
            f"{hp['bytes_moved_kb_fp32']:.1f} / {hp['bytes_moved_kb_int8']:.1f} | "
            f"{l4['optimistic_ms']:.2f} / {l4['realistic_ms']:.2f} | "
            f"{f4['optimistic_ms']:.2f} / {f4['realistic_ms']:.2f} |"
        )

    lines += [
        "",
        "## 2. Structural ONNX Audit: Legacy Native-GRU Exports vs. New `ManualBiGRU` Exports",
        "",
        "| Model File / Variant | File Size (KB) | Native GRU Op | INT8 Weight Bytes | FP32 Weight Bytes | INT8 Weight Share (%) | FP32 Ops Still Holding Weights |",
        "|---|---:|:---:|---:|---:|---:|---|",
    ]
    for fn, a in report["legacy_onnx_audits"].items():
        wb = a["weight_bytes_by_dtype"]
        int_b = wb.get("int8", 0) + wb.get("uint8", 0)
        fp_b = wb.get("fp32", 0)
        fp_ops = ", ".join(f"{k}:{v}B" for k, v in a["fp32_weight_ops_over_64B"].items()) or "None"
        lines.append(
            f"| Legacy `{fn}` | {a['file_kb']:.1f} | {a['has_native_gru_op']} | {int_b:,} | {fp_b:,} | "
            f"{a['quantized_fraction']*100:.1f}% | {fp_ops} |"
        )
    if "quant_evaluation" in report:
        for tag, d in report["quant_evaluation"].items():
            a = d["audit"]
            wb = a["weight_bytes_by_dtype"]
            int_b = wb.get("int8", 0) + wb.get("uint8", 0)
            fp_b = wb.get("fp32", 0)
            fp_ops = ", ".join(f"{k}:{v}B" for k, v in a["fp32_weight_ops_over_64B"].items()) or "None"
            lines.append(
                f"| `{tag}` | {a['file_kb']:.1f} | {a['has_native_gru_op']} | {int_b:,} | {fp_b:,} | "
                f"{a['quantized_fraction']*100:.1f}% | {fp_ops} |"
            )

        ct = report["checkpoint_transfer"]
        lines += [
            "",
            "## 3. Empirical Evaluation on Held-Out SisFall Test Set (`X_test_sisfall.npy`, N=5,985)",
            "",
            f"- Exact weight transfer check (`native` BiGRU $\\to$ `ManualBiGRU`): max absolute logit difference = `{ct['native_vs_manual_max_logit_diff']:.2e}`.",
            "",
            "| Variant | F1 (%) | Sens (%) | Spec (%) | Prec (%) | AUPRC (%) | AUROC (%) | ECE (%) | Max |Logit Diff| | Decision Agree (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for tag, d in report["quant_evaluation"].items():
            m = d["metrics_t05"]
            eq = d["equivalence"]
            lines.append(
                f"| `{tag}` | {m['f1']*100:.2f} | {m['sensitivity']*100:.2f} | {m['specificity']*100:.2f} | "
                f"{m['precision']*100:.2f} | {m['auprc']*100:.2f} | {m['auroc']*100:.2f} | "
                f"{m['ece']*100:.2f} | {eq['max_abs_logit_diff']:.4f} | {eq['decision_agreement']*100:.2f} |"
            )

        lines += [
            "",
            "## 4. Per-Block INT8 Quantization Sensitivity (`ManualBiGRU` on `X_test_sisfall.npy`)",
            "",
            "| Quantized Block | Nodes Quantized | Block INT8 Wt Share (%) | F1 (%) | $\\Delta$F1 vs FP32 (pp) | AUPRC (%) | $\\Delta$AUPRC (pp) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for blk, s in report["layer_sensitivity"]["blocks"].items():
            lines.append(
                f"| `{blk}` | {s['n_nodes']} | {s['int8_weight_share']*100:.1f}% | "
                f"{s['f1']*100:.2f} | {s['delta_f1']*100:+.2f} | "
                f"{s['auprc']*100:.2f} | {s['delta_auprc']*100:+.2f} |"
            )

        lines += [
            "",
            "## 5. Orientation & Sensor Noise Robustness (`X_test_sisfall.npy`)",
            "",
            "| Max 3D Rotation (deg) / Gaussian Noise ($\\sigma$) | F1 (%) | Sens (%) | Spec (%) | AUPRC (%) |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, v in report["robustness_sweep"].items():
            lines.append(
                f"| `{k}` | {v['f1']*100:.2f} | {v['sens']*100:.2f} | {v['spec']*100:.2f} | {v['auprc']*100:.2f} |"
            )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
