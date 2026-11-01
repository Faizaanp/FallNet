import numpy as np
import pytest
import torch

from fallnet import models as M


def test_param_counts_match_manuscript_and_fix_swap():
    # Binary head = 19,631; 17-class head = 19,935 (submitted manuscript had these swapped).
    assert M.count_params(M.FallNet(num_classes=1)) == 19_631
    assert M.count_params(M.FallNet(num_classes=17)) == 19_935


@pytest.mark.parametrize("name", list(M.ALL_MODEL_NAMES))
def test_budget_and_shapes(name):
    m = M.build_model(name)
    M.assert_budget(m, name)
    assert m(torch.randn(3, 80, 4)).shape == (3, 1)


def test_unscaled_std_conv_exceeds_budget():
    m = M.build_model("fallnet_std_conv_unscaled")
    assert M.count_params(m) > M.PARAM_BUDGET


@pytest.mark.parametrize("scope", ["cnn_only", "full_manual"])
def test_qat_wrap_and_strip(scope):
    torch.manual_seed(0)
    base = M.FallNet(1)
    q = M.prepare_qat_model(base, scope=scope)
    assert M.count_params(q) == M.count_params(base)
    x = torch.randn(4, 80, 4)
    out = q(x)
    out.sum().backward()
    stripped = M.strip_qat_model(q).eval()
    assert M.count_params(stripped) == M.count_params(base)


def test_hardware_profile():
    hp = M.hardware_profile(M.FallNet(1))
    assert hp["params"] == 19_631
    assert hp["peak_activation_kb_int8"] < hp["peak_activation_kb_fp32"]
    assert hp["bytes_moved_kb_int8"] < hp["bytes_moved_kb_fp32"]
    assert hp["mcu_projections"]["STM32F407 (Cortex-M4)"]["clock_mhz"] == 168


def test_scaled_variants_are_smaller():
    full = M.count_params(M.build_model("fallnet"))
    s = M.count_params(M.build_model("fallnet_S"))
    xs = M.count_params(M.build_model("fallnet_XS"))
    assert xs < s < full
    print(f"params full={full} S={s} XS={xs} baseline={M.count_params(M.build_model('baseline_cnn'))}")
    assert 4_000 <= xs <= 6_500 and 8_500 <= s <= 11_500


def test_baseline_param_matched():
    n = M.count_params(M.build_model("baseline_cnn"))
    assert abs(n - 19_631) <= 2_000


@pytest.mark.parametrize("readout", ["hn", "last", "mean"])
def test_manual_gru_equals_native(readout):
    torch.manual_seed(0)
    m = M.FallNet(1, readout=readout).eval()
    mm = m.to_manual_gru()
    x = torch.randn(7, 80, 4)
    with torch.no_grad():
        assert torch.allclose(m(x), mm(x), atol=1e-5)
    assert M.count_params(m) == M.count_params(mm)


def test_readouts_differ_and_hn_uses_both_directions():
    torch.manual_seed(1)
    m = M.FallNet(1, readout="hn").eval()
    x = torch.randn(4, 80, 4)
    feats = m.features(x)
    out, h_n = m.gru(feats)
    # final backward state equals backward output at t=0, NOT at t=T-1
    assert torch.allclose(h_n[1], out[:, 0, 18:], atol=1e-6)
    assert not torch.allclose(h_n[1], out[:, -1, 18:], atol=1e-3)


def test_macs_gru_is_about_half():
    macs = M.count_macs(M.FallNet(1))
    print(macs)
    assert 0.40 < macs["gru"] / macs["total"] < 0.60
    assert macs["gru"] == 194_400


def test_onnx_export_and_quantize_variants(tmp_path):
    import numpy as np
    from fallnet import quant as Q
    torch.manual_seed(0)
    m = M.FallNet(1, readout="hn", gru_impl="manual").eval()
    X = np.random.randn(8, 80, 4).astype(np.float32)
    raw = str(tmp_path / "raw.onnx")
    fp32 = str(tmp_path / "fp32.onnx")
    Q.export_onnx(m, raw)
    Q.preprocess(raw, fp32)
    eq = Q.check_equivalence(m, fp32, X, n=8)
    assert eq["ok_fp32"]
    for kind in ("dynamic", "static_qdq", "static_qop"):
        qp = str(tmp_path / f"{kind}.onnx")
        Q.quantize_variant(fp32, qp, kind, calib_X=X)
        aud = Q.audit_onnx(qp)
        assert not aud["has_native_gru_op"]
        assert aud["quantized_fraction"] > 0.70
        out = Q.run_logits(qp, X)
        assert out.shape == (8, 1)


