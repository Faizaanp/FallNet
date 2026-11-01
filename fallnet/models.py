"""Model definitions for the FallNet paper extension.

Differences from the version of record (``code/fallnet_notebook.py``):

* ``readout`` option. The submitted model used ``out[:, -1, :]`` of the BiGRU,
  which gives the backward direction a view of a single sample. The corrected
  default concatenates the *final hidden state of each direction*
  (``readout='hn'``). Parameter count is unchanged (36-dim classifier input).
* ``ManualBiGRU``: a numerically identical GRU written with ``nn.Linear`` layers
  and an unrolled loop, so that ONNX export yields ordinary MatMul/Gemm,
  Sigmoid and Tanh nodes that ONNX Runtime's quantizer can see.
* Width-configurable variants (XS/S/full) for a size-scaling study.
* ``BaselineCNN``: parameter-matched plain 1D-CNN (no SE, no recurrence).

Parameter budget: every model in this file must stay <= ``PARAM_BUDGET``.
"""
from __future__ import annotations

import torch
import torch.nn as nn

# Binary FallNet = 19,631 params; 17-class pre-training head = 19,935 params.
# (The submitted manuscript had these two numbers swapped.)
PARAM_BUDGET = 19_935

# name -> (c1, c2, c3, gru_hidden, classifier_hidden)
WIDTHS = {
    "full": (36, 54, 72, 18, 18),
    "S": (26, 40, 52, 13, 13),
    "XS": (18, 27, 36, 9, 9),
}


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D conv features."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden), nn.ReLU(),
            nn.Linear(hidden, channels), nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        return x * self.fc(y).view(b, c, 1)


class ManualBiGRU(nn.Module):
    """Bidirectional single-layer GRU built from Linear layers (same maths as nn.GRU).

    Gate order follows PyTorch: (reset, update, new).
    ``forward`` returns (outputs (B,T,2H), h_fwd_final (B,H), h_bwd_final (B,H)).
    The input projection for all timesteps is a single matmul; only the
    recurrent projection sits inside the loop.
    """

    def __init__(self, input_size: int, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.ih_f = nn.Linear(input_size, 3 * hidden)
        self.hh_f = nn.Linear(hidden, 3 * hidden)
        self.ih_r = nn.Linear(input_size, 3 * hidden)
        self.hh_r = nn.Linear(hidden, 3 * hidden)

    @classmethod
    def from_nn_gru(cls, gru: nn.GRU) -> "ManualBiGRU":
        assert gru.bidirectional and gru.num_layers == 1 and gru.batch_first
        m = cls(gru.input_size, gru.hidden_size)
        with torch.no_grad():
            m.ih_f.weight.copy_(gru.weight_ih_l0); m.ih_f.bias.copy_(gru.bias_ih_l0)
            m.hh_f.weight.copy_(gru.weight_hh_l0); m.hh_f.bias.copy_(gru.bias_hh_l0)
            m.ih_r.weight.copy_(gru.weight_ih_l0_reverse); m.ih_r.bias.copy_(gru.bias_ih_l0_reverse)
            m.hh_r.weight.copy_(gru.weight_hh_l0_reverse); m.hh_r.bias.copy_(gru.bias_hh_l0_reverse)
        return m

    def _step(self, gi_t, h, hh):
        H = self.hidden
        gh = hh(h)
        r = torch.sigmoid(gi_t[:, :H] + gh[:, :H])
        z = torch.sigmoid(gi_t[:, H:2 * H] + gh[:, H:2 * H])
        n = torch.tanh(gi_t[:, 2 * H:] + r * gh[:, 2 * H:])
        return (1.0 - z) * n + z * h

    def forward(self, x):
        B, T, _ = x.shape
        H = self.hidden
        gi_f = self.ih_f(x)
        gi_r = self.ih_r(x)
        h_f = x.new_zeros(B, H)
        h_r = x.new_zeros(B, H)
        out_f, out_r = [], [None] * T
        for t in range(T):
            h_f = self._step(gi_f[:, t], h_f, self.hh_f)
            out_f.append(h_f)
        for t in range(T - 1, -1, -1):
            h_r = self._step(gi_r[:, t], h_r, self.hh_r)
            out_r[t] = h_r
        out = torch.cat([torch.stack(out_f, 1), torch.stack(out_r, 1)], dim=2)
        return out, h_f, h_r


class FallNet(nn.Module):
    """Depthwise-separable CNN + SE attention + BiGRU.

    readout: 'hn'   -> concat(final fwd state, final bwd state)   [default, correct]
             'last' -> out[:, -1, :] (legacy behaviour of the submitted paper)
             'mean' -> mean over time of BiGRU outputs
    gru_impl: 'native' (nn.GRU, fast training) or 'manual' (ManualBiGRU, export-friendly).
    """

    def __init__(self, num_classes: int = 1, in_channels: int = 4,
                 widths=WIDTHS["full"], readout: str = "hn", gru_impl: str = "native"):
        super().__init__()
        c1, c2, c3, gh, ch = widths
        self.readout = readout
        self.gru_impl = gru_impl
        self.widths = tuple(widths)
        self.dw1 = nn.Conv1d(in_channels, in_channels, 5, padding=2, groups=in_channels)
        self.pw1 = nn.Conv1d(in_channels, c1, 1)
        self.bn1 = nn.BatchNorm1d(c1)
        self.se1 = SEBlock1D(c1)
        self.pool1 = nn.MaxPool1d(2)
        self.dw2 = nn.Conv1d(c1, c1, 3, padding=1, groups=c1)
        self.pw2 = nn.Conv1d(c1, c2, 1)
        self.bn2 = nn.BatchNorm1d(c2)
        self.se2 = SEBlock1D(c2)
        self.pool2 = nn.MaxPool1d(2)
        self.dw3 = nn.Conv1d(c2, c2, 3, padding=1, groups=c2)
        self.pw3 = nn.Conv1d(c2, c3, 1)
        self.bn3 = nn.BatchNorm1d(c3)
        if gru_impl == "native":
            self.gru = nn.GRU(c3, gh, batch_first=True, bidirectional=True)
        else:
            self.gru = ManualBiGRU(c3, gh)
        self.classifier = nn.Sequential(
            nn.Linear(2 * gh, ch), nn.ReLU(), nn.Dropout(0.3), nn.Linear(ch, num_classes))

    # -- helpers ------------------------------------------------------------
    def features(self, x):
        x = x.permute(0, 2, 1)
        x = self.pool1(self.se1(torch.relu(self.bn1(self.pw1(self.dw1(x))))))
        x = self.pool2(self.se2(torch.relu(self.bn2(self.pw2(self.dw2(x))))))
        x = torch.relu(self.bn3(self.pw3(self.dw3(x))))
        return x.permute(0, 2, 1)                       # (B, T/4, c3)

    def temporal(self, x):
        if self.gru_impl == "native":
            out, h_n = self.gru(x)                      # h_n: (2, B, H)
            h_f, h_r = h_n[0], h_n[1]
        else:
            out, h_f, h_r = self.gru(x)
        if self.readout == "hn":
            return torch.cat([h_f, h_r], dim=1)
        if self.readout == "last":
            return out[:, -1, :]
        if self.readout == "mean":
            return out.mean(dim=1)
        raise ValueError(self.readout)

    def forward(self, x):
        return self.classifier(self.temporal(self.features(x)))

    def to_manual_gru(self) -> "FallNet":
        """Return a copy whose GRU is the export-friendly ManualBiGRU (same weights)."""
        if self.gru_impl == "manual":
            return self
        import copy
        m = copy.deepcopy(self)
        m.gru = ManualBiGRU.from_nn_gru(self.gru)
        m.gru_impl = "manual"
        return m.eval()

    def replace_head(self, num_classes: int):
        in_f = self.classifier[0].in_features
        hid = self.classifier[0].out_features
        self.classifier = nn.Sequential(
            nn.Linear(in_f, hid), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hid, num_classes))
        return self


class BaselineCNN(nn.Module):
    """Plain 3-block 1D CNN + global average pool; no SE, no recurrence (~18.4K params)."""

    def __init__(self, num_classes: int = 1, in_channels: int = 4, widths=(32, 48, 72, 32)):
        super().__init__()
        a, b, c, h = widths
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, a, 5, padding=2), nn.BatchNorm1d(a), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(a, b, 3, padding=1), nn.BatchNorm1d(b), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(b, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(c, h), nn.ReLU(), nn.Dropout(0.3), nn.Linear(h, num_classes))

    def forward(self, x):
        return self.net(x.permute(0, 2, 1))


# --------------------------------------------------------------------------
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def assert_budget(model: nn.Module, name: str = "model") -> int:
    n = count_params(model)
    assert n <= PARAM_BUDGET, f"{name} has {n:,} params > budget {PARAM_BUDGET:,}"
    return n


def count_macs(model: nn.Module, seq_len: int = 80, in_channels: int = 4) -> dict:
    """Analytic multiply-accumulate count (conv, linear, GRU) for one window."""
    macs = {"conv": 0, "linear": 0, "gru": 0}
    hooks = []

    def conv_hook(m, inp, out):
        macs["conv"] += out.shape[-1] * m.out_channels * (m.in_channels // m.groups) * m.kernel_size[0]

    def lin_hook(m, inp, out):
        macs["linear"] += m.in_features * m.out_features * (out.numel() // out.shape[-1])

    def gru_hook(m, inp, out):
        T = inp[0].shape[1]
        I, H = m.input_size, m.hidden_size
        macs["gru"] += 2 * T * 3 * (I * H + H * H)

    for mod in model.modules():
        if isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            # ManualBiGRU's Linear layers are counted as 'linear'; merge below
            hooks.append(mod.register_forward_hook(lin_hook))
        elif isinstance(mod, nn.GRU):
            hooks.append(mod.register_forward_hook(gru_hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, seq_len, in_channels))
    model.train(was_training)
    for h in hooks:
        h.remove()
    macs["total"] = macs["conv"] + macs["linear"] + macs["gru"]
    return macs


def build_model(name: str, num_classes: int = 1, readout: str = "hn",
                gru_impl: str = "native") -> nn.Module:
    """name in {'fallnet','fallnet_S','fallnet_XS','baseline_cnn'}."""
    if name == "fallnet":
        return FallNet(num_classes, widths=WIDTHS["full"], readout=readout, gru_impl=gru_impl)
    if name == "fallnet_S":
        return FallNet(num_classes, widths=WIDTHS["S"], readout=readout, gru_impl=gru_impl)
    if name == "fallnet_XS":
        return FallNet(num_classes, widths=WIDTHS["XS"], readout=readout, gru_impl=gru_impl)
    if name == "baseline_cnn":
        return BaselineCNN(num_classes)
    raise ValueError(name)

