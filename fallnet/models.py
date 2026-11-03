"""Model definitions, ablations, QAT wrappers and analytical hardware profiler.

Differences from the version of record (``code/fallnet_notebook.py``):

* ``readout`` option. The submitted model used ``out[:, -1, :]`` of the BiGRU,
  which gives the backward direction a view of a single sample. The corrected
  default concatenates the *final hidden state of each direction*
  (``readout='hn'``). Parameter count is unchanged (36-dim classifier input).
* ``ManualBiGRU``: a numerically identical GRU written with ``nn.Linear`` layers
  and an unrolled loop, so that ONNX export yields ordinary MatMul/Gemm,
  Sigmoid and Tanh nodes that ONNX Runtime's quantizer can see.
* Width-configurable variants (XS/S/full) for the size-scaling study.
* Component ablations: ``fallnet_no_se``, ``fallnet_no_gru``, ``fallnet_std_conv``
  (budget-matched) and ``fallnet_std_conv_unscaled`` (shows the parameter cost of
  standard convolutions without depthwise separability).
* Baselines: ``baseline_cnn`` (~18.4K params) and ``cnn_lstm`` (Duan-style
  CNN+BiLSTM scaled to <= 19,935 params).
* Straight-through-estimator QAT wrappers supporting both ``scope='cnn_only'``
  (Hybrid QAT: CNN+SE+head fake-quantized, native BiGRU in FP32) and
  ``scope='full_manual'`` (all layers including ManualBiGRU fake-quantized).
* ``hardware_profile``: analytical MACs, peak activation SRAM (double-buffer
  arena), total bytes moved per inference (relative energy proxy) and corrected
  Cortex-M cycle budgets.

Parameter budget: every deployable model in ``build_model`` must stay <= ``PARAM_BUDGET``.
"""
from __future__ import annotations

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

# Binary FallNet = 19,631 params; 17-class pre-training head = 19,935 params.
# (The submitted manuscript had these two numbers swapped.)
PARAM_BUDGET = 19_935

# name -> (c1, c2, c3, gru_hidden, classifier_hidden)
WIDTHS = {
    "full": (36, 54, 72, 18, 18),
    "S": (26, 40, 52, 13, 13),
    "XS": (18, 27, 36, 9, 9),
    "std_conv": (24, 38, 52, 14, 14),  # standard-conv ablation kept within PARAM_BUDGET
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
        self.input_size = input_size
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
        # Use 3D (B, 1, H) input so ONNX exports MatMul+Add instead of Gemm(transB=1),
        # avoiding ORT quantize_dynamic's shared-initializer double-transpose bug.
        gh = hh(h.unsqueeze(1)).squeeze(1)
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
    """Depthwise-separable CNN + SE attention + BiGRU (with ablation switches).

    readout:   'hn'   -> concat(final fwd state, final bwd state)   [default, correct]
               'last' -> out[:, -1, :] (legacy behaviour of the submitted paper)
               'mean' -> mean over time of BiGRU outputs
    gru_impl:  'native' (nn.GRU, fast training) or 'manual' (ManualBiGRU, export-friendly).
    use_se:    False removes SE blocks (component ablation).
    use_gru:   False replaces BiGRU with temporal mean pool + Linear projection (ablation).
    depthwise: False uses standard Conv1d instead of depthwise-separable Conv1d (ablation).
    """

    def __init__(self, num_classes: int = 1, in_channels: int = 4,
                 widths=WIDTHS["full"], readout: str = "hn", gru_impl: str = "native",
                 use_se: bool = True, use_gru: bool = True, depthwise: bool = True):
        super().__init__()
        c1, c2, c3, gh, ch = widths
        self.readout = readout
        self.gru_impl = gru_impl
        self.widths = tuple(widths)
        self.use_se = use_se
        self.use_gru = use_gru
        self.depthwise = depthwise

        if depthwise:
            self.dw1 = nn.Conv1d(in_channels, in_channels, 5, padding=2, groups=in_channels)
            self.pw1 = nn.Conv1d(in_channels, c1, 1)
            self.dw2 = nn.Conv1d(c1, c1, 3, padding=1, groups=c1)
            self.pw2 = nn.Conv1d(c1, c2, 1)
            self.dw3 = nn.Conv1d(c2, c2, 3, padding=1, groups=c2)
            self.pw3 = nn.Conv1d(c2, c3, 1)
        else:
            self.dw1 = nn.Conv1d(in_channels, c1, 5, padding=2)
            self.pw1 = nn.Identity()
            self.dw2 = nn.Conv1d(c1, c2, 3, padding=1)
            self.pw2 = nn.Identity()
            self.dw3 = nn.Conv1d(c2, c3, 3, padding=1)
            self.pw3 = nn.Identity()

        self.bn1 = nn.BatchNorm1d(c1)
        self.se1 = SEBlock1D(c1) if use_se else nn.Identity()
        self.pool1 = nn.MaxPool1d(2)
        self.bn2 = nn.BatchNorm1d(c2)
        self.se2 = SEBlock1D(c2) if use_se else nn.Identity()
        self.pool2 = nn.MaxPool1d(2)
        self.bn3 = nn.BatchNorm1d(c3)

        if use_gru:
            if gru_impl == "native":
                self.gru = nn.GRU(c3, gh, batch_first=True, bidirectional=True)
            else:
                self.gru = ManualBiGRU(c3, gh)
            self.temporal_proj = None
        else:
            self.gru = None
            self.temporal_proj = nn.Sequential(nn.Linear(c3, 2 * gh), nn.ReLU())

        head = nn.Linear(ch, num_classes)
        self.classifier = nn.Sequential(
            nn.Linear(2 * gh, ch),
            nn.ReLU(),
            nn.Dropout(0.3),
            head,
        )

    # -- helpers ------------------------------------------------------------
    def features(self, x):
        x = x.permute(0, 2, 1)
        x = self.pool1(self.se1(torch.relu(self.bn1(self.pw1(self.dw1(x))))))
        x = self.pool2(self.se2(torch.relu(self.bn2(self.pw2(self.dw2(x))))))
        x = torch.relu(self.bn3(self.pw3(self.dw3(x))))
        return x.permute(0, 2, 1)                       # (B, T/4, c3)

    def temporal(self, x):
        if not self.use_gru:
            return self.temporal_proj(x.mean(dim=1))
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
        if not self.use_gru or self.gru_impl == "manual":
            return self
        m = copy.deepcopy(self)
        m.gru = ManualBiGRU.from_nn_gru(self.gru)
        m.gru_impl = "manual"
        return m.eval()

    def replace_head(self, num_classes: int, keep_fc1: bool = False):
        in_f = self.classifier[0].in_features
        hid = self.classifier[0].out_features
        fc1 = self.classifier[0] if keep_fc1 else nn.Linear(in_f, hid)
        head = nn.Linear(hid, num_classes)
        self.classifier = nn.Sequential(
            fc1,
            nn.ReLU(),
            nn.Dropout(0.3),
            head,
        )
        try:
            device = next(self.parameters()).device
            self.classifier.to(device)
        except StopIteration:
            pass
        return self


class BaselineCNN(nn.Module):
    """Plain 3-block 1D CNN + global average pool; no SE, no recurrence (~18.4K params)."""

    def __init__(self, num_classes: int = 1, in_channels: int = 4, widths=(32, 48, 72, 32)):
        super().__init__()
        a, b, c, h = widths
        head = nn.Linear(h, num_classes)
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, a, 5, padding=2), nn.BatchNorm1d(a), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(a, b, 3, padding=1), nn.BatchNorm1d(b), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(b, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(c, h), nn.ReLU(), nn.Dropout(0.3), head,
        )

    def forward(self, x):
        return self.net(x.permute(0, 2, 1))

    def replace_head(self, num_classes: int, keep_fc1: bool = False):
        fc1 = self.net[10]
        c = fc1.in_features
        h = fc1.out_features
        new_fc1 = fc1 if keep_fc1 else nn.Linear(c, h)
        new_head = nn.Linear(h, num_classes)
        try:
            device = next(self.parameters()).device
            new_fc1.to(device)
            new_head.to(device)
        except StopIteration:
            pass
        self.net[10] = new_fc1
        self.net[13] = new_head
        return self


class CNNLSTM(nn.Module):
    """Duan et al.-style 1D-CNN + BiLSTM baseline scaled to the sub-20K budget (~19.1K params)."""

    def __init__(self, num_classes: int = 1, in_channels: int = 4, widths=(24, 36, 48, 16, 16)):
        super().__init__()
        a, b, c, lh, ch = widths
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, a, 5, padding=2), nn.BatchNorm1d(a), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(a, b, 3, padding=1), nn.BatchNorm1d(b), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(b, c, 3, padding=1), nn.BatchNorm1d(c), nn.ReLU(),
        )
        self.lstm = nn.LSTM(c, lh, batch_first=True, bidirectional=True)
        head = nn.Linear(ch, num_classes)
        self.classifier = nn.Sequential(
            nn.Linear(2 * lh, ch),
            nn.ReLU(),
            nn.Dropout(0.3),
            head,
        )

    def forward(self, x):
        f = self.conv(x.permute(0, 2, 1)).permute(0, 2, 1)
        _, (h_n, _) = self.lstm(f)
        h = torch.cat([h_n[0], h_n[1]], dim=1)
        return self.classifier(h)

    def replace_head(self, num_classes: int, keep_fc1: bool = False):
        in_f = self.classifier[0].in_features
        hid = self.classifier[0].out_features
        fc1 = self.classifier[0] if keep_fc1 else nn.Linear(in_f, hid)
        head = nn.Linear(hid, num_classes)
        self.classifier = nn.Sequential(
            fc1,
            nn.ReLU(),
            nn.Dropout(0.3),
            head,
        )
        try:
            device = next(self.parameters()).device
            self.classifier.to(device)
        except StopIteration:
            pass
        return self


# --------------------------------------------------------------------------
# Fake-quantization (Straight-Through Estimator) for QAT
def _ste_fake_quant_sym(t: torch.Tensor, qmax: int = 127) -> torch.Tensor:
    """Symmetric per-tensor INT8 fake quantization with straight-through estimator."""
    amax = t.detach().abs().max().clamp(min=1e-8)
    scale = amax / qmax
    q = torch.clamp(torch.round(t / scale), -qmax, qmax) * scale
    return t + (q - t).detach()


class FakeQuantConv1d(nn.Conv1d):
    """Conv1d with STE fake quantization on weights and output activations during QAT."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.qat_enabled = True

    @classmethod
    def from_conv(cls, m: nn.Conv1d) -> "FakeQuantConv1d":
        q = cls(m.in_channels, m.out_channels, m.kernel_size, stride=m.stride,
                padding=m.padding, dilation=m.dilation, groups=m.groups,
                bias=(m.bias is not None), padding_mode=m.padding_mode)
        with torch.no_grad():
            q.weight.copy_(m.weight)
            if m.bias is not None:
                q.bias.copy_(m.bias)
        return q

    def to_conv(self) -> nn.Conv1d:
        c = nn.Conv1d(self.in_channels, self.out_channels, self.kernel_size, stride=self.stride,
                      padding=self.padding, dilation=self.dilation, groups=self.groups,
                      bias=(self.bias is not None), padding_mode=self.padding_mode)
        with torch.no_grad():
            c.weight.copy_(self.weight)
            if self.bias is not None:
                c.bias.copy_(self.bias)
        return c

    def forward(self, x):
        if not self.qat_enabled:
            return super().forward(x)
        w = _ste_fake_quant_sym(self.weight, 127)
        y = F.conv1d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return _ste_fake_quant_sym(y, 127)


class FakeQuantLinear(nn.Linear):
    """Linear with STE fake quantization on weights and output activations during QAT."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.qat_enabled = True

    @classmethod
    def from_linear(cls, m: nn.Linear) -> "FakeQuantLinear":
        q = cls(m.in_features, m.out_features, bias=(m.bias is not None))
        with torch.no_grad():
            q.weight.copy_(m.weight)
            if m.bias is not None:
                q.bias.copy_(m.bias)
        return q

    def to_linear(self) -> nn.Linear:
        l = nn.Linear(self.in_features, self.out_features, bias=(self.bias is not None))
        with torch.no_grad():
            l.weight.copy_(self.weight)
            if self.bias is not None:
                l.bias.copy_(self.bias)
        return l

    def forward(self, x):
        if not self.qat_enabled:
            return super().forward(x)
        w = _ste_fake_quant_sym(self.weight, 127)
        y = F.linear(x, w, self.bias)
        return _ste_fake_quant_sym(y, 127)


def prepare_qat_model(model: FallNet, scope: str = "cnn_only") -> FallNet:
    """Return a copy of ``model`` with Conv1d/Linear replaced by STE fake-quant modules.

    scope='cnn_only'    : Hybrid QAT (CNN + SE + classifier fake-quantized; native BiGRU stays FP32).
    scope='full_manual' : Full QAT (converts BiGRU to ManualBiGRU first, then fake-quantizes all
                          Conv1d and Linear layers including the GRU projections).
    """
    if scope == "full_manual":
        m = model.to_manual_gru()
    elif scope == "cnn_only":
        m = copy.deepcopy(model)
    else:
        raise ValueError(f"Unknown QAT scope: {scope}")

    def _convert(mod: nn.Module, prefix: str = ""):
        for name, child in list(mod.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if scope == "cnn_only" and full.startswith("gru"):
                continue
            if isinstance(child, nn.Conv1d) and not isinstance(child, FakeQuantConv1d):
                setattr(mod, name, FakeQuantConv1d.from_conv(child))
            elif isinstance(child, nn.Linear) and not isinstance(child, FakeQuantLinear):
                setattr(mod, name, FakeQuantLinear.from_linear(child))
            else:
                _convert(child, full)

    _convert(m)
    m.qat_scope = scope
    return m


def strip_qat_model(model: FallNet) -> FallNet:
    """Replace FakeQuantConv1d/Linear back with standard nn.Conv1d/Linear for clean ONNX export."""
    m = copy.deepcopy(model)

    def _strip(mod: nn.Module):
        for name, child in list(mod.named_children()):
            if isinstance(child, FakeQuantConv1d):
                setattr(mod, name, child.to_conv())
            elif isinstance(child, FakeQuantLinear):
                setattr(mod, name, child.to_linear())
            else:
                _strip(child)

    _strip(m)
    return m


# --------------------------------------------------------------------------
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def assert_budget(model: nn.Module, name: str = "model") -> int:
    n = count_params(model)
    assert n <= PARAM_BUDGET, f"{name} has {n:,} params > budget {PARAM_BUDGET:,}"
    return n


def count_macs(model: nn.Module, seq_len: int = 80, in_channels: int = 4) -> dict:
    """Analytic multiply-accumulate count (conv, linear, gru, lstm) for one window."""
    macs = {"conv": 0, "linear": 0, "gru": 0, "lstm": 0}
    hooks = []

    def conv_hook(m, inp, out):
        macs["conv"] += out.shape[-1] * m.out_channels * (m.in_channels // m.groups) * m.kernel_size[0]

    def lin_hook(m, inp, out):
        macs["linear"] += m.in_features * m.out_features * (out.numel() // out.shape[-1])

    def gru_hook(m, inp, out):
        T = inp[0].shape[1]
        I, H = m.input_size, m.hidden_size
        dirs = 2 if m.bidirectional else 1
        macs["gru"] += dirs * T * 3 * (I * H + H * H)

    def lstm_hook(m, inp, out):
        T = inp[0].shape[1]
        I, H = m.input_size, m.hidden_size
        dirs = 2 if m.bidirectional else 1
        macs["lstm"] += dirs * T * 4 * (I * H + H * H)

    for mod in model.modules():
        if isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(lin_hook))
        elif isinstance(mod, nn.GRU):
            hooks.append(mod.register_forward_hook(gru_hook))
        elif isinstance(mod, nn.LSTM):
            hooks.append(mod.register_forward_hook(lstm_hook))
    was_training = model.training
    dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, seq_len, in_channels, device=dev))
    model.train(was_training)
    for h in hooks:
        h.remove()
    macs["total"] = macs["conv"] + macs["linear"] + macs["gru"] + macs["lstm"]
    return macs


def hardware_profile(model: nn.Module, seq_len: int = 80, in_channels: int = 4) -> dict:
    """Analytical hardware resource profile (memory, traffic, and corrected MCU cycle budget).

    * ``peak_activation_kb_fp32`` / ``_int8``: peak ping-pong buffer (input + output of the
      widest layer), which determines the minimum tensor arena in TFLite Micro / CMSIS-NN.
    * ``bytes_moved_fp32`` / ``_int8``: sum of weight reads + activation reads + writes per
      inference, used as an explicit hardware-agnostic relative energy proxy.
    * ``mcu_projections``: analytical latency on STM32L476 (80 MHz Cortex-M4), STM32F407
      (168 MHz Cortex-M4) and STM32F746 (216 MHz Cortex-M7) under both an optimistic
      2-cycles/MAC bound and a realistic split (2 cyc/MAC Conv/FC + 6 cyc/MAC recurrent/gates).
    """
    macs = count_macs(model, seq_len, in_channels)
    n_params = count_params(model)
    quant_weight_elems = 0
    fp32_param_elems = 0
    for mod in model.modules():
        if isinstance(mod, (nn.Conv1d, nn.Linear)):
            quant_weight_elems += mod.weight.numel()
            if mod.bias is not None:
                fp32_param_elems += mod.bias.numel()
        elif isinstance(mod, (nn.GRU, nn.LSTM)):
            for name, p in mod.named_parameters():
                if "weight" in name:
                    quant_weight_elems += p.numel()
                else:
                    fp32_param_elems += p.numel()
        elif isinstance(mod, nn.BatchNorm1d):
            fp32_param_elems += sum(p.numel() for p in mod.parameters())

    layer_io = []
    hooks = []

    def io_hook(m, inp, out):
        in_t = inp[0] if isinstance(inp, tuple) else inp
        out_t = out[0] if isinstance(out, tuple) else out
        if isinstance(in_t, torch.Tensor) and isinstance(out_t, torch.Tensor):
            w_el = sum(p.numel() for p in m.parameters(recurse=False))
            layer_io.append((int(in_t.numel()), int(out_t.numel()), int(w_el)))

    for mod in model.modules():
        if isinstance(mod, (nn.Conv1d, nn.Linear, nn.GRU, nn.LSTM, nn.MaxPool1d, nn.AdaptiveAvgPool1d)):
            hooks.append(mod.register_forward_hook(io_hook))

    was_training = model.training
    dev = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, seq_len, in_channels, device=dev))
    model.train(was_training)
    for h in hooks:
        h.remove()

    peak_elems = max((i + o for i, o, _ in layer_io), default=seq_len * in_channels)
    act_io_elems = sum(i + o for i, o, _ in layer_io)
    wt_read_elems = sum(w for _, _, w in layer_io)

    bytes_fp32 = (wt_read_elems + act_io_elems) * 4
    bytes_int8 = wt_read_elems * 1 + act_io_elems * 1 + fp32_param_elems * 4

    non_rnn_macs = macs["conv"] + macs["linear"]
    rnn_macs = macs["gru"] + macs["lstm"]
    cycles_opt = 2 * macs["total"]
    cycles_real = 2 * non_rnn_macs + 6 * rnn_macs

    mcus = [
        ("STM32L476 (Cortex-M4)", 80),
        ("STM32F407 (Cortex-M4)", 168),
        ("STM32F746 (Cortex-M7)", 216),
        ("ESP32-S3 (Xtensa LX7)", 240),
    ]
    proj = {
        name: dict(
            clock_mhz=mhz,
            optimistic_ms=round(cycles_opt / (mhz * 1e3), 2),
            realistic_ms=round(cycles_real / (mhz * 1e3), 2),
        )
        for name, mhz in mcus
    }
    return dict(
        params=n_params,
        macs=macs,
        fp32_weight_kb=round(n_params * 4 / 1024, 2),
        int8_ideal_weight_kb=round((quant_weight_elems * 1 + fp32_param_elems * 4) / 1024, 2),
        peak_activation_kb_fp32=round(peak_elems * 4 / 1024, 2),
        peak_activation_kb_int8=round(peak_elems * 1 / 1024, 2),
        bytes_moved_kb_fp32=round(bytes_fp32 / 1024, 2),
        bytes_moved_kb_int8=round(bytes_int8 / 1024, 2),
        cycles_optimistic=cycles_opt,
        cycles_realistic=cycles_real,
        mcu_projections=proj,
    )


ALL_MODEL_NAMES = (
    "fallnet",
    "fallnet_S",
    "fallnet_XS",
    "fallnet_no_se",
    "fallnet_no_gru",
    "fallnet_std_conv",
    "baseline_cnn",
    "cnn_lstm",
)


def build_model(name: str, num_classes: int = 1, readout: str = "hn",
                gru_impl: str = "native") -> nn.Module:
    """Build any model or ablation variant by name (all <= PARAM_BUDGET except unscaled reference)."""
    if name == "fallnet":
        return FallNet(num_classes, widths=WIDTHS["full"], readout=readout, gru_impl=gru_impl)
    if name == "fallnet_S":
        return FallNet(num_classes, widths=WIDTHS["S"], readout=readout, gru_impl=gru_impl)
    if name == "fallnet_XS":
        return FallNet(num_classes, widths=WIDTHS["XS"], readout=readout, gru_impl=gru_impl)
    if name == "fallnet_no_se":
        return FallNet(num_classes, widths=WIDTHS["full"], readout=readout, gru_impl=gru_impl, use_se=False)
    if name == "fallnet_no_gru":
        return FallNet(num_classes, widths=WIDTHS["full"], readout=readout, gru_impl=gru_impl, use_gru=False)
    if name == "fallnet_std_conv":
        return FallNet(num_classes, widths=WIDTHS["std_conv"], readout=readout, gru_impl=gru_impl, depthwise=False)
    if name == "fallnet_std_conv_unscaled":
        # Reference-only (exceeds sub-20K budget; shows why depthwise separability is needed)
        return FallNet(num_classes, widths=WIDTHS["full"], readout=readout, gru_impl=gru_impl, depthwise=False)
    if name == "baseline_cnn":
        return BaselineCNN(num_classes)
    if name == "cnn_lstm":
        return CNNLSTM(num_classes)
    raise ValueError(f"Unknown model name: {name}")
