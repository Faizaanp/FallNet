# Point-by-Point Response to Reviewers

**Manuscript Title (v2)**: *Pre-training and Quantization of a Sub-20K-Parameter Fall Detector on Raspberry Pi 4*  
**Submitted Title (v1)**: *Transfer Learning and Quantization of TinyML Fall Detection on ARM Hardware*  
**Target Venue**: *Journal of Edge Computing* (JEC) & Extended Preprint  

We thank all three reviewers for their exceptionally thorough technical and methodological audits. Every critique has been addressed in the overhauled codebase (`fallnet/`), post-hoc audits (`docs/manuscript_v2/local_audit_and_hardware_profile.md`), multi-seed experimental harness (`code/kaggle_run_all.py`, `code/pi_benchmark.py`, `experiments/make_tables.py`), and revised manuscript (`docs/manuscript_v2/JEC_Manuscript_v2.md`). Below we respond point-by-point.

---

## 1. Response to Reviewer 1 (`docs/reviews/review1_structured_referee.md`)

### 1.1 Major Technical Issues

- **R1-M1: Single-seed / single-split evaluation (lack of statistical power for a +0.69 pp F1 difference)**
  - **Response**: Replaced single-seed training with:
    1. **12 random seeds** (`SEEDS_12 = [42..53]`) on the held-out subject split (`fallnet/config.py`), raising exact two-sided Wilcoxon signed-rank power to $p_{\min} = 2 / 2^{12} = 0.00049$ (versus $p_{\min} = 0.03125$ at 6 seeds).
    2. **5-fold subject-grouped stratified cross-validation** (`subject_kfold(k=5)` in `fallnet/data.py`, 3 seeds per fold = 15 runs per condition) so every one of the 38 SisFall subjects (23 young `SA01–SA23`, 15 elderly `SE01–SE15`) serves in the test fold exactly once.
    3. **Paired subject-cluster bootstrap 95% confidence intervals** (2,000 resamples over the 38 subjects, `paired_subject_bootstrap` in `fallnet/evaluate.py`).
    4. **Two One-Sided Tests (TOST)** (`tost_paired` in `fallnet/evaluate.py`) with pre-registered equivalence margin $\Delta = \pm 2.0\text{ pp}$ F1 for FP32 vs. INT8 equivalence.

- **R1-M2: Ambiguity on checkpoint selection and threshold tuning (potential test-set leakage)**
  - **Response**: Enforced a strict, leak-free validation protocol (`fallnet/train.py` and `fallnet/evaluate.py`):
    - **Checkpoint selection**: Every epoch evaluates validation AUPRC (`CKPT_METRIC = "val_auprc"`) on the 6 held-out validation subjects (`SA17–SA19, SE10–SE12`); the test set is never touched during training or model selection.
    - **Operating points**: Reported at three explicitly defined thresholds selected exclusively on validation data (`pick_threshold` in `fallnet/evaluate.py`): fixed $\tau = 0.50$ (`t05`), validation-F1-optimal $\tau^*_{\text{F1}}$ (`topt`), and validation sensitivity $\ge 95\%$ $\tau^*_{\text{Sens}\ge 95\%}$ (`ts95`).

- **R1-M3: Missing baselines and architecture ablations**
  - **Response**: Implemented and benchmarked 10 models and ablations in `fallnet/models.py` and `fallnet/evaluate.py`:
    1. Classical peak-$|a|$ threshold detector (`threshold_detector_probs`).
    2. Classical 36-feature Random Forest (`classical_rf_probs`).
    3. Parameter-matched plain 1D-CNN (`BaselineCNN`, 18,441 params).
    4. Parameter-matched CNN-BiLSTM (`CNNLSTM`, 18,025 params, Duan et al. style).
    5. `FallNet w/o SE` (`fallnet_no_se`, 19,015 params).
    6. `FallNet w/o BiGRU` (`fallnet_no_gru`, 9,731 params).
    7. `FallNet StdConv (scaled)` (`fallnet_std_conv`, 19,055 params) and `FallNet StdConv (unscaled)` (`fallnet_std_conv_unscaled`, 29,679 params — demonstrating why depthwise separable convolutions are required to stay under the 20K budget).
    8. Size-scaling family: `FallNet-XS` (5,219 params), `FallNet-S` (10,651 params), and `FallNet` (19,631 params).

- **R1-M4: Trial-level vs. window-level evaluation and clinical false-alarm rate**
  - **Response**: Added full trial-level evaluation (`trial_table`, `trial_metrics` for $n \in \{1, 2, 3\}$ consecutive positive windows), **false alarms per hour (FAR/h)** across all ADL recordings (`false_alarms_per_hour`), per-activity false-positive breakdown across `D01–D19` (`per_activity_false_positive_rate`), and young (`SA`) vs. elderly (`SE`) cohort stratification (`per_cohort_metrics`).

---

## 2. Response to Reviewer 2 (`docs/reviews/review2_referee_report.md`)

- **R2-1: Unverified energy efficiency claims (interpolated CPU watt figures)**
  - **Response**: Completely removed all interpolated-watt energy claims (`1.91 mJ`, `1.20 mJ`). Because direct inline hardware power telemetry (e.g., INA219/USB meter) is unavailable on the testbed, we report:
    1. Measured wall-clock latency, throughput, and `vcgencmd` clock/throttling telemetry on Raspberry Pi 4 (`code/pi_benchmark.py`).
    2. An explicit, hardware-agnostic analytical memory-traffic proxy (`bytes_moved_kb_fp32` vs. `bytes_moved_kb_int8` in `hardware_profile()`, showing a reduction from **98.9 KB** to **25.9 KB** moved per window, a $3.8\times$ traffic reduction).

- **R2-2: Overclocking contradiction (`arm_freq=1800` MHz vs. "1.5 GHz nominal")**
  - **Response**: Resolved both in code and manuscript. The Raspberry Pi 4 Model B Rev 1.4/1.5 firmware with `arm_boost=1` or `arm_freq=1800` runs the Cortex-A72 at 1,800 MHz (a 20% overclock above the 1,500 MHz base datasheet specification). `code/pi_benchmark.py` now records exact hardware frequency before and after every run via `vcgencmd measure_clock arm`, supports `--target_freq_mhz 1500` vs. `1800`, and scales latencies analytically to 1.5 GHz when comparing against stock specifications.

- **R2-3: Title & "TinyML" overclaiming (19.6K parameters benchmarked on a 4 GB Linux SBC, not an MCU)**
  - **Response**: Changed the manuscript title to the 12-word JEC-compliant title:
    > *Pre-training and Quantization of a Sub-20K-Parameter Fall Detector on Raspberry Pi 4*
    We removed "TinyML" from the title and rewrote the microcontroller discussion as an explicit **Analytical Cortex-M Deployment Feasibility Study** (Table VI) with realistic cycle-per-MAC bounds (`2 cyc/MAC` for Conv/FC and `6 cyc/MAC` for recurrent gates) alongside measured Raspberry Pi 4 benchmarks.

- **R2-4: Missing second fall dataset to validate transfer learning**
  - **Response**: Added **KFall** (32 subjects, 21 ADLs, 15 fall types, 100 Hz $\to$ 20 Hz, `load_kfall` and `kfall_subject_split` in `fallnet/data.py`) with identical 4-channel preprocessing $(a_x, a_y, a_z, \|a\|_2)$, evaluating both UniMiB-SHAR $\to$ KFall fine-tuning and zero-shot SisFall $\leftrightarrow$ KFall cross-dataset generalization (`zero_shot_run` in `fallnet/runner.py`).

---

## 3. Response to Reviewer 3 (`docs/reviews/review3_reaudit_and_fixes.md`)

- **R3-1: Partial quantization — ONNX `GRU` operator left in FP32 in the submitted "INT8" model**
  - **Response**: Confirmed via our structural ONNX auditor (`audit_onnx` in `fallnet/quant.py` and `experiments/run_local_posthoc.py`):
    - In the submitted `to put on py/fallnet_int8.onnx`, the native ONNX `GRU` operator remained unquantized, keeping **39,888 bytes in FP32** and only **8,968 bytes (18.4% of weight bytes) in INT8** (convolutions only).
    - Furthermore, the BiGRU accounts for **194,400 of the 373,318 total MACs (52.1%)**, explaining why legacy QDQ INT8 was slower than FP32 (QDQ inserted 56 `QuantizeLinear`/`DequantizeLinear` nodes around the CNN while leaving 52.1% of the compute in FP32).
    - **Fix**: Implemented `ManualBiGRU` (`fallnet/models.py`), an unrolled cell-level BiGRU built from explicit `nn.Linear` gate projections (`ih_r`, `hh_r`, `ih_z`, `hh_z`, `ih_n`, `hh_n`) with exact weight transfer from `nn.GRU` (`.to_manual_gru()`, verified to `3.58e-07` max logit difference across all 5,985 SisFall test windows).
    - With `ManualBiGRU`, `static_qop` quantizes **68,782 bytes to INT8 (86.5% of all weight bytes; 100% of Conv, BiGRU, and Classifier weights)**, leaving only 1D biases and BatchNorm/scale tensors in FP32, and shrinks the model to **25.8 KB** (`dynamic`) / **109.1 KB** (`static_qop` with explicit quantized graph nodes).
    - Added **Per-Block INT8 Sensitivity Analysis** (`layer_sensitivity_sweep`) and **Quantization-Aware Training (QAT)** (`prepare_qat_model` with both `cnn_only` and `full_manual` STE scopes) to explain and recover the accuracy of recurrent gate quantization.

- **R3-2: Bidirectional GRU readout bug (`out[:, -1, :]` discards backward sequence context)**
  - **Response**: Fixed in `FallNet.temporal()` (`fallnet/models.py`). In PyTorch's `nn.GRU(..., bidirectional=True)`, `out[:, -1, H:]` is the backward hidden state after seeing only the final timestep $t = T-1$, whereas `h_n[1]` (`out[:, 0, H:]`) summarizes the backward pass across the full window $t = T-1 \to 0$. We set `readout="hn"` (`torch.cat([h_f, h_r], dim=1)`) as the default for all v2 training and added a head-to-head ablation comparing `readout="hn"`, `readout="last"`, and `readout="mean"`.

- **R3-3: Swapped parameter counts (19,631 vs. 19,935) and STM32F407 clock speed error (84 MHz vs. 168 MHz)**
  - **Response**:
    - Corrected parameter counts everywhere and locked them with unit test `test_param_counts_match_manuscript_and_fix_swap`: the **17-class pre-training model has 19,935 parameters** (`18 * 17 + 17 = 323` in final layer), and the **binary fall detector has 19,631 parameters** (`18 * 1 + 1 = 19` in final layer), a difference of exactly $16 \times 19 = 304$ parameters.
    - Corrected the STM32F407 Cortex-M4 clock frequency from 84 MHz to its datasheet maximum of **168 MHz**, and added STM32L476 (80 MHz) and STM32F746 (216 MHz) in `hardware_profile()`.

- **R3-4: Missing preprocessing equations, UniMiB unit conversion, and subject split list**
  - **Response**:
    - Documented the exact 4th channel formula $\|a(t)\|_2 = \sqrt{a_x(t)^2 + a_y(t)^2 + a_z(t)^2}$ across UniMiB-SHAR, SisFall, and KFall (`fallnet/data.py`).
    - Documented and automated the UniMiB-SHAR $\text{m/s}^2 \to g$ division by $9.80665$ (`load_unimib`), SisFall 10x decimation ($200\text{ Hz} \to 20\text{ Hz}$), window length $L = 80$ (4.0 s), stride $S = 40$ (2.0 s), and fall-labeling rule (window contains global trial $|a|$ peak within $\pm 2$ samples).
    - Committed the exact subject split (`experiments/splits/sisfall_split.json`) and listed all 38 subject IDs in Section 3.1 of the manuscript.

- **R3-5: Formatting, section numbering, reference ordering, and JEC house style**
  - **Response**: Reformatted `docs/manuscript_v2/JEC_Manuscript_v2.md` to strictly follow JEC guidelines: 12-word title, single-paragraph ~150-word structured abstract, 6 keywords, sequential section numbering (`1` through `6`), references numbered `[1]–[28]` in strict order of first appearance in the text, and explicit Ethics, Funding, Conflict of Interest, and Data/Code Availability declarations.

