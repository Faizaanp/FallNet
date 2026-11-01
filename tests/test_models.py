import numpy as np
import pytest
import torch

from fallnet import models as M


def test_param_counts_match_manuscript_and_fix_swap():
    # Binary head = 19,631; 17-class head = 19,935 (submitted manuscript had these swapped).
    assert M.count_params(M.FallNet(num_classes=1)) == 19_631
    assert M.count_params(M.FallNet(num_classes=17)) == 19_935


@pytest.mark.parametrize("name", ["fallnet", "fallnet_S", "fallnet_XS", "baseline_cnn"])
def test_budget_and_shapes(name):
    m = M.build_model(name)
    M.assert_budget(m, name)
    assert m(torch.randn(3, 80, 4)).shape == (3, 1)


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

