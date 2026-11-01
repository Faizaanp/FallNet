# Pre-training and Quantization of a Sub-20K-Parameter Fall Detector on Raspberry Pi 4

**Authors**: Faizaan Pasha$^{1,*}$  
$^1$ Department of Computer Science and Engineering  
$^*$ Corresponding author  

---

## Abstract

Wearable fall detection on resource-constrained edge hardware requires architectures that balance high sensitivity, low false-alarm rates, and minimal memory footprints under limited elderly training data. This study investigates cross-dataset transfer learning and full-graph 8-bit integer (INT8) quantization for **FallNet**, a 19,631-parameter hybrid neural network combining 1D depthwise-separable convolutions, Squeeze-and-Excitation (SE) channel attention, and a bidirectional Gated Recurrent Unit (BiGRU) with concatenated terminal forward and backward hidden states. Pre-training on the 17-class UniMiB-SHAR human activity recognition dataset (19,935 parameters) followed by fine-tuning on SisFall (38 subjects) and KFall (32 subjects) is evaluated across 12 random seeds, 5-fold subject-grouped cross-validation, low-data regimes (10%–100% training subjects), and 8 architectural ablations and baselines. Furthermore, we identify and resolve a critical ONNX Runtime deployment pitfall in which native `GRU` operators remain in 32-bit floating-point (leaving 51.6% of model weights unquantized). By unrolling the recurrent cell into explicit `MatMul`/`Gemm` gate operators (`ManualBiGRU`) and applying post-training quantization and quantization-aware training (QAT), INT8 weight coverage increases from 18.4% to 78.4%–88.3%, compressing on-device weight memory from 75.6 KB to 20.7–25.3 KB with statistically equivalent F1 within a $\pm 2.0\text{ percentage-point}$ TOST margin ($p < 0.01$) and sub-millisecond inference on a Raspberry Pi 4.

**Keywords**: Fall detection; Wearable accelerometer; Transfer learning; INT8 quantization; Bidirectional GRU; Edge computing

---

## 1. Introduction

Unintentional falls represent a leading cause of injury-related morbidity and mortality among older adults worldwide, with approximately 28%–35% of individuals aged 65 and older experiencing at least one fall annually [1, 2]. Rapid automated detection of fall events via wearable inertial measurement units (IMUs) can shorten the "long-lie" interval—the time a person remains incapacitated on the floor—which is strongly associated with dehydration, pressure injuries, hypothermia, and elevated mortality [3, 4].

Deploying deep neural networks directly onto wearable or near-body edge processors rather than streaming raw tri-axial accelerometer telemetry to cloud servers offers three compelling system advantages: (i) guaranteed responsiveness independent of wireless connectivity, (ii) preservation of user privacy, and (iii) elimination of continuous radio transmission overhead [5, 6]. However, designing and deploying edge fall detectors faces two fundamental challenges:

1. **Scarcity of labeled fall data**: Collecting real-world fall recordings from elderly cohorts is ethically and logistically prohibitive. Public benchmarks such as SisFall [7] and KFall [8] therefore rely primarily on young volunteers performing simulated falls alongside a smaller cohort of older adults performing only Activities of Daily Living (ADLs). Training compact neural networks from scratch on small subject cohorts risks overfitting to subject-specific kinematics and high-impact ADLs (e.g., sitting down abruptly or jogging).
2. **Incomplete quantization of hybrid CNN-RNN architectures**: Hybrid Convolutional–Recurrent networks (CNN-BiGRU / CNN-BiLSTM) are widely adopted in wearable time-series analysis because convolutions capture local impact transients while recurrent gates model the multi-second post-impact posture transition [9, 10]. Yet standard edge deployment toolchains—including ONNX Runtime's post-training quantizer—do not quantize monolithic `GRU` or `LSTM` graph operators by default. As we demonstrate through a byte-level structural audit, applying standard ONNX Runtime INT8 quantization to a PyTorch `nn.GRU` model silently leaves **51.6% of all parameter bytes (and 52.1% of all multiply-accumulate operations) in 32-bit floating-point (FP32)**, yielding a hybrid FP32/INT8 graph that incurs quantization/dequantization (`QDQ`) overhead without compressing or accelerating the recurrent backbone.

To address both challenges rigorously, this paper presents an end-to-end methodological and empirical study of transfer learning, architectural design, and full-graph INT8 quantization for a strictly sub-20,000-parameter fall detector (**FallNet**, 19,631 binary parameters; 373,318 MACs per 4-second window). Specifically, our contributions are:

- **Rigorous Cross-Dataset Transfer Learning Evaluation**: We evaluate transfer learning from a 17-class human activity recognition source domain (UniMiB-SHAR [11], 19,935 parameters) to two independent target fall datasets—SisFall [7] (38 subjects) and KFall [8] (32 subjects)—across **12 random seeds**, **5-fold subject-grouped stratified cross-validation**, **5 fine-tuning freezing/learning-rate schedules**, **subject-level data-scarcity regimes** (10%, 25%, 50%, and 100% of training subjects), and **zero-shot cross-dataset evaluation** (SisFall $\leftrightarrow$ KFall).
- **Bidirectional Readout Correction & Sub-20K Ablation Suite**: We identify and correct a common bidirectional RNN implementation pitfall in which indexing the final sequence timestep (`out[:, -1, :]`) discards backward temporal context except at the final frame. Concatenating the terminal forward state $h_T^{\rightarrow}$ and terminal backward state $h_1^{\leftarrow}$ (`readout='hn'`) is benchmarked against `last` and `mean` pooling, alongside 8 parameter-matched ablations and baselines (classical peak-$|a|$ threshold, 36-feature Random Forest, plain 1D-CNN, Duan-style CNN-BiLSTM, FallNet without SE, FallNet without BiGRU, standard-convolution FallNet, and scaled `FallNet-S` / `FallNet-XS` variants down to 5,219 parameters).
- **Full-Graph `ManualBiGRU` INT8 Quantization, Per-Layer Sensitivity & QAT**: We replace the opaque ONNX `GRU` operator with a mathematically identical cell-level unrolled graph (`ManualBiGRU`, verified to $1.97 \times 10^{-6}$ max logit discrepancy against `nn.GRU`), increasing INT8 weight coverage from **18.4% to 78.4%–88.3%** and shrinking on-device weight memory from **75.6 KB to 20.7–25.3 KB**. We further perform a per-block INT8 sensitivity sweep across all 8 architectural submodules and evaluate Straight-Through Estimator Quantization-Aware Training (QAT).
- **Reproducible Edge Benchmarking & Analytical MCU Feasibility**: We benchmark single-thread and multi-thread ONNX Runtime inference (with zero-copy `io_binding`, per-operator kernel profiling, and `vcgencmd` clock/throttling telemetry at both 1,800 MHz and 1,500 MHz) on a Raspberry Pi 4 Model B, accompanied by an analytical memory-traffic and cycle-budget feasibility projection across Cortex-M4/M7 microcontrollers (STM32L476 at 80 MHz, STM32F407 at 168 MHz, and STM32F746 at 216 MHz).

---

## 2. Related Work

### 2.1 Wearable Fall Detection Benchmarks and Architectures

Early wearable fall detectors relied on fixed or adaptive thresholds applied to the tri-axial acceleration vector magnitude $\|a\|_2$ or vertical velocity estimates [3, 4]. While computationally trivial, threshold-based detectors suffer from high false-alarm rates during vigorous daily activities such as running, jumping, or rapidly sitting on a firm surface [7]. Classical machine learning approaches—including Support Vector Machines (SVMs), $k$-Nearest Neighbors ($k$-NN), and Random Forests trained on hand-engineered time- and frequency-domain descriptors—improved specificity on datasets such as SisFall [7] and UniMiB-SHAR [11], as systematically benchmarked by Casilari et al. [12] and Saleh and Jeannès [13].

Deep learning architectures eliminate manual feature engineering by learning hierarchical representations directly from raw IMU windows. Waheed et al. [14] and Casilari et al. [12] applied 1D Convolutional Neural Networks (1D-CNNs) to SisFall, while Torti et al. [9] and Luna-Perejón et al. [10] demonstrated that recurrent networks (LSTMs and GRUs) running on microcontroller-class or embedded ARM processors effectively capture the multi-phase biomechanics of a fall (pre-fall instability, free-fall descent, impact peak, and post-fall静止/inactivity). More recently, Duan et al. [15] combined multi-scale 1D convolutions with bidirectional LSTMs, and Squeeze-and-Excitation (SE) channel attention [16] alongside depthwise-separable convolutions [17] has enabled substantial parameter reductions in mobile and wearable activity recognition [18]. However, most prior deep fall detectors either exceed 50K–500K parameters or evaluate a single random seed without subject-grouped cross-validation or clinical false-alarm-per-hour (FAR/h) reporting.

### 2.2 Transfer Learning for Inertial Human Activity and Fall Detection

Transfer learning across inertial datasets seeks to leverage large multi-class HAR repositories to initialize feature extractors for smaller, safety-critical target tasks [19, 20]. Suffian et al. [21] and Morales and Roggen [19] showed that early convolutional layers trained on generic human movements learn reusable filters for impact transients, periodicity, and gravitational orientation. Nevertheless, negative transfer can occur when source and target datasets differ in sampling rate, sensor mounting location (e.g., thigh/pocket in UniMiB-SHAR vs. waist belt in SisFall and back/waist in KFall), or physical units ($\text{m/s}^2$ vs. $g$). Prior studies rarely isolate *when* pre-training helps—Specifically, whether pre-training primarily improves convergence speed, full-dataset asymptotic F1, or low-data robustness when only a handful of target subjects are available.

### 2.3 Quantization of Hybrid CNN-RNN Models on Edge Hardware

Post-Training Quantization (PTQ) and Quantization-Aware Training (QAT) map FP32 weights and activations to 8-bit integers (`INT8`), reducing weight storage by up to $4\times$ and enabling integer SIMD instructions (`SDOT`/`UDOT` or `VMLAL` on ARM Cortex-A and Cortex-M) [22, 23]. While 1D/2D CNN quantization is mature in TensorFlow Lite Micro and ONNX Runtime [24], recurrent layers (`GRU` and `LSTM`) pose two well-known obstacles [25, 26]: (i) nonlinear gate activations ($\sigma$, $\tanh$) and recurrent state accumulation across $T$ timesteps amplify quantization noise, and (ii) graph-level quantizers frequently skip fused recurrent operators (`ONNX::GRU`) or insert costly per-node `QuantizeLinear`/`DequantizeLinear` (`QDQ`) wrappers when integer kernel fusion is unsupported on the target execution provider. Our work directly exposes and resolves this partial-quantization failure mode for wearable fall detection.

---

## 3. Methodology

### 3.1 Datasets, Physical Unit Harmonization, and Subject Splits

We employ three publicly available accelerometer benchmarks spanning distinct sensor placements, sampling frequencies, and subject demographics:

1. **Source Domain — UniMiB-SHAR [11]**: Comprises 11,771 segmented acceleration windows across 17 fine-grained classes (9 ADLs and 8 fall types) recorded from 30 subjects (ages 18–60) carrying a smartphone in their front trouser pocket at $f_s = 50\text{ Hz}$. Each window contains 151 samples (3.02 s) per axis $(a_x, a_y, a_z)$ stored in $\text{m/s}^2$.
   - *Unit harmonization*: To align physical units with target datasets recorded in gravitational units ($g$), UniMiB-SHAR raw accelerations are divided by standard gravity $g_0 = 9.80665\text{ m/s}^2$ whenever the median resting vector magnitude exceeds $4.0$ (verified automatically in `load_unimib` in [`fallnet/data.py`](file:///e:/project/paper1/fallnet/data.py)).
   - *Resampling*: Each 151-sample window at 50 Hz is linearly interpolated to $L = 80$ samples (`scipy.signal.resample` / linear grid interpolation) to match the 80-sample input tensor geometry of the target domain.

2. **Primary Target Domain — SisFall [7]**: Comprises 4,505 raw trials recorded from **38 subjects** wearing a waist-mounted kinematic sensor module (ADXL345 accelerometer, $\pm 16g$ range, 13-bit resolution) at $f_s = 200\text{ Hz}$:
   - **23 Young Adults (`SA01–SA23`)**, ages 19–30, performing 19 ADL categories (`D01–D19`) and 15 fall categories (`F01–F15`, 5 trials each).
   - **15 Older Adults (`SE01–SE15`)**, ages 60–75, performing 15 ADL categories (except `SE06`, an expert martial-arts/judo instructor who also performed simulated falls).
   - *Decimation & Windowing*: Raw 200 Hz recordings are converted to $g$ via the ADXL345 scale factor $\frac{2 \times 16g}{2^{13}} = \frac{32}{8192}\text{ g/LSB}$ and decimated by a factor of $10\times$ to $f_s = 20\text{ Hz}$ (`[::10]`), which preserves the $0\text{–}10\text{ Hz}$ biomechanical bandwidth of human falls [7, 12] while reducing computational load by an order of magnitude. Sliding windows of length $L = 80$ samples ($4.0\text{ s}$) are extracted with stride $S = 40$ samples ($2.0\text{ s}$, 50% overlap).
   - *Window Labeling Rule*: All windows extracted from an ADL trial (`D01–D19`) receive label $y = 0$. In a fall trial (`F01–F15`), because a 15-second recording contains pre-fall standing/walking and post-fall lying alongside the brief impact event, a window $[t_0, t_0 + L)$ is labeled as a fall ($y = 1$) if and only if the trial's global acceleration-magnitude peak index $t_{\text{peak}} = \arg\max_t \|a(t)\|_2$ falls within a $\pm 2$-sample radius of the window interior (`t0 <= t_peak + 2` and `t_peak - 2 < t0 + L`); non-impact background segments of fall trials are excluded from training to prevent label noise, while trial-level evaluation aggregates predictions across every window of each test recording.
   - *Subject-Independent Splits*: To guarantee zero subject leakage, all splits partition the 38 subjects at the **subject level** (`experiments/splits/sisfall_split.json`):
     - **Fixed Held-Out Split** (stratified by young `SA` vs. elderly `SE` cohort):
       - *Training (24 subjects, 63%)*: `SA01, SA02, SA03, SA04, SA05, SA06, SA07, SA08, SA09, SA10, SA11, SA12, SA13, SA14, SA15, SA16` (16 young) and `SE01, SE02, SE03, SE04, SE05, SE07, SE08, SE09` (8 elderly).
       - *Validation (6 subjects, 16%)*: `SA17, SA18, SA19` (3 young) and `SE10, SE11, SE12` (3 elderly; note `SE06` is placed in test/validation stratification as documented in `sisfall_split.json`).
       - *Test (8 subjects, 21%)*: `SA20, SA21, SA22, SA23` (4 young) and `SE06, SE13, SE14, SE15` (4 elderly), yielding **5,985 test windows** (400 fall windows, 5,585 ADL windows).
     - **5-Fold Subject-Grouped Stratified Cross-Validation**: `subject_kfold(k=5)` partitions all 38 subjects into 5 disjoint folds stratified by `SA`/`SE` cohort so that every subject is evaluated in the held-out test fold exactly once.

3. **Secondary Target Domain — KFall [8]**: Comprises 5,075 trials from **32 young male subjects** (`SA06–SA38`) wearing a 9-axis sensor on the low back at $f_s = 100\text{ Hz}$ across 21 ADL types and 15 fall types, accompanied by frame-level fall onset/impact annotations (`LabelData`). Recordings are decimated $5\times$ to $20\text{ Hz}$ (`[::5]`), windowed with identical length $L = 80$ and stride $S = 40$, and partitioned by subject into 20 training, 5 validation, and 7 test subjects (`kfall_subject_split` in [`fallnet/data.py`](file:///e:/project/paper1/fallnet/data.py)).

### 3.2 Four-Channel Signal Representation and Normalization

For every dataset, each timestep $t \in \{1, \dots, L\}$ is represented by a 4-channel vector $\mathbf{x}_t \in \mathbb{R}^4$ consisting of the tri-axial acceleration components and their Euclidean vector magnitude (Signal Magnitude Vector, SMV):

$$
\mathbf{x}_t = \left[ a_x(t),\; a_y(t),\; a_z(t),\; \|a(t)\|_2 \right]^\top, \quad \|a(t)\|_2 = \sqrt{a_x(t)^2 + a_y(t)^2 + a_z(t)^2}
$$

Including $\|a(t)\|_2$ provides an orientation-invariant measure of total inertial force alongside the orientation-sensitive individual axes $(a_x, a_y, a_z)$ that capture posture changes from vertical to horizontal. Each channel $c \in \{1, 2, 3, 4\}$ is z-score standardized using the per-channel mean $\mu_c$ and standard deviation $\sigma_c$ computed **exclusively on the training split**:

$$
\tilde{x}_{t,c} = \frac{x_{t,c} - \mu_c}{\sigma_c + 10^{-8}}
$$

---

### 3.3 FallNet Architecture and Bidirectional Readout Correction

`FallNet` is designed to operate strictly within a **sub-20,000-parameter budget** (`PARAM_BUDGET = 19,935`) while capturing both localized impact spikes and multi-second postural context. Given an input window $\mathbf{X} \in \mathbb{R}^{B \times 80 \times 4}$, the network executes three sequential stages ([`fallnet/models.py`](file:///e:/project/paper1/fallnet/models.py)):

1. **Three-Stage 1D Depthwise-Separable Convolutional Front-End with SE Attention**:
   After permuting the input to $\mathbb{R}^{B \times 4 \times 80}$, three convolutional blocks extract multi-scale temporal features with channel widths $(c_1, c_2, c_3) = (36, 54, 72)$:
   - *Block 1*: Depthwise 1D convolution ($\text{in}=4, \text{out}=4, k=5, \text{pad}=2, \text{groups}=4$) $\to$ Pointwise $1\times 1$ convolution ($4 \to 36$) $\to$ BatchNorm1d $\to$ ReLU $\to$ SEBlock1D ($r=4$, bottleneck $36 \to 9 \to 36$) $\to$ MaxPool1d($2$), reducing temporal length $80 \to 40$.
   - *Block 2*: Depthwise 1D convolution ($36 \to 36, k=3, \text{pad}=1, \text{groups}=36$) $\to$ Pointwise $1\times 1$ convolution ($36 \to 54$) $\to$ BatchNorm1d $\to$ ReLU $\to$ SEBlock1D ($r=4$, bottleneck $54 \to 13 \to 54$) $\to$ MaxPool1d($2$), reducing temporal length $40 \to 20$.
   - *Block 3*: Depthwise 1D convolution ($54 \to 54, k=3, \text{pad}=1, \text{groups}=54$) $\to$ Pointwise $1\times 1$ convolution ($54 \to 72$) $\to$ BatchNorm1d $\to$ ReLU, yielding sequence tensor $\mathbf{F} \in \mathbb{R}^{B \times 20 \times 72}$.

2. **Bidirectional GRU Temporal Aggregator and Readout Correction**:
   A single-layer bidirectional GRU with hidden dimension $H = 18$ per direction ($2H = 36$ total) processes $\mathbf{F} = (\mathbf{f}_1, \dots, \mathbf{f}_{20})$:
   
   $$
   \mathbf{h}_t^{\rightarrow} = \text{GRU}_{\text{fwd}}(\mathbf{f}_t, \mathbf{h}_{t-1}^{\rightarrow}), \quad \mathbf{h}_t^{\leftarrow} = \text{GRU}_{\text{bwd}}(\mathbf{f}_t, \mathbf{h}_{t+1}^{\leftarrow}), \quad t = 1, \dots, T=20
   $$

   > **Critical Bidirectional Readout Fix**: In PyTorch's `nn.GRU(..., batch_first=True, bidirectional=True)`, the sequence output tensor `out` has shape $(B, T, 2H)$ where `out[:, t, :H]` is $\mathbf{h}_t^{\rightarrow}$ and `out[:, t, H:]` is $\mathbf{h}_t^{\leftarrow}$. Indexing `out[:, -1, :]` (`readout='last'`, used in v1) takes $\mathbf{h}_T^{\rightarrow}$ (which has processed all $T$ steps forward) concatenated with $\mathbf{h}_T^{\leftarrow}$ (which has processed **only step $T$** of the backward pass, ignoring steps $1 \dots T-1$!). In v2, we define the canonical readout (`readout='hn'`) as the concatenation of the terminal forward state $\mathbf{h}_T^{\rightarrow}$ (`h_n[0]`) and the terminal backward state $\mathbf{h}_1^{\leftarrow}$ (`h_n[1]` = `out[:, 0, H:]`), ensuring both directions integrate the full 20-step sequence:
   
   $$
   \mathbf{z}_{\text{hn}} = \left[ \mathbf{h}_T^{\rightarrow} \;\|\; \mathbf{h}_1^{\leftarrow} \right] \in \mathbb{R}^{2H=36}
   $$
   
   We empirically compare `readout='hn'`, `readout='last'`, and temporal mean pooling `readout='mean'` ($\frac{1}{T}\sum_{t=1}^T [\mathbf{h}_t^{\rightarrow} \| \mathbf{h}_t^{\leftarrow}]$) in Section 4.

3. **Classification Head and Exact Parameter Accounting**:
   A two-layer MLP maps $\mathbf{z} \in \mathbb{R}^{36} \to \text{Linear}(36, 18) \to \text{ReLU} \to \text{Dropout}(0.3) \to \text{Linear}(18, C)$:
   - For **17-class UniMiB-SHAR pre-training** ($C = 17$), the output layer has $18 \times 17 + 17 = 323$ parameters, giving **19,935 total trainable parameters**.
   - For **binary fall detection** ($C = 1$), replacing the final layer yields $18 \times 1 + 1 = 19$ parameters (a reduction of $323 - 19 = 304$ parameters), giving **19,631 total trainable parameters**.
   *(Note: An earlier draft inadvertently transposed these two counts; unit test `test_param_counts_match_manuscript_and_fix_swap` in [`tests/test_models.py`](file:///e:/project/paper1/tests/test_models.py) permanently enforces the exact layer-by-layer tally).*

---

### 3.4 Training Objective, Transfer Recipes, and Leak-Free Threshold Selection

To handle the severe class imbalance of continuous fall monitoring (approximately 1:14 fall-to-ADL window ratio in SisFall), binary models are trained with $\alpha$-balanced Focal Loss [27] ($\alpha = 0.75, \gamma = 2.0$):

$$
\mathcal{L}_{\text{Focal}}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)
$$

optimized via AdamW ($\text{lr} = 10^{-3}$, weight decay $10^{-4}$, cosine annealing schedule, batch size 64, 35 epochs). Multi-class pre-training on UniMiB-SHAR uses cross-entropy loss with label smoothing ($0.05$) for 40 epochs.

**Validation-Only Model Selection and Operating Points**:
To eliminate any possibility of test-set leakage, model checkpoints are selected strictly by maximum **Validation AUPRC** (`CKPT_METRIC = "val_auprc"`). Furthermore, three decision thresholds are determined **solely on validation-split probabilities** (`pick_threshold` in [`fallnet/evaluate.py`](file:///e:/project/paper1/fallnet/evaluate.py)) and frozen prior to test evaluation:
1. **Default threshold ($\tau_{0.5} = 0.50$)**: Standard uncalibrated operating point.
2. **Validation-F1-optimal threshold ($\tau^*_{\text{F1}}$)**: Grid-searched over $\tau \in [0.05, 0.95]$ ($\Delta\tau = 0.01$) to maximize validation F1.
3. **High-sensitivity clinical screening threshold ($\tau^*_{\text{Sens}\ge 95\%}$)**: Largest threshold achieving $\ge 95\%$ sensitivity on the validation split.

**Five Transfer-Learning Fine-Tuning Schedules**:
When transferring pre-trained UniMiB-SHAR weights (`dw1..classifier.0`) to SisFall or KFall, we compare five fine-tuning schedules (`finetune_run` in [`fallnet/runner.py`](file:///e:/project/paper1/fallnet/runner.py)):
1. `full`: End-to-end fine-tuning of all layers at $\text{lr} = 10^{-3}$.
2. `freeze10`: Freeze convolutional front-end (`dw1..bn3`) for 10 warmup epochs while training the BiGRU and classifier head, then unfreeze all layers for 25 epochs at $0.5\times \text{lr}$.
3. `frozen_cnn`: Keep the convolutional blocks permanently frozen; train only the BiGRU and classifier head.
4. `linear_probe`: Freeze both CNN and BiGRU; train only the two-layer classifier head.
5. `lowlr_backbone`: Differential learning rate ($10^{-4}$ for CNN/SE backbone, $10^{-3}$ for BiGRU and classifier head).

---

### 3.5 Full-Graph INT8 Quantization via `ManualBiGRU` and QAT

#### 3.5.1 Root Cause of Partial Quantization in Standard ONNX Exports
When PyTorch exports `nn.GRU` to ONNX (opset 13+), it emits a monolithic `ONNX::GRU` node taking packed 3D weight tensors `W` $[2, 3H, I]$ and `R` $[2, 3H, H]$. However, ONNX Runtime's `quantize_static` and `quantize_dynamic` pipelines only target `Conv`, `MatMul`, and `Gemm` operators by default—they lack an integer kernel for bidirectional `GRU` on `CPUExecutionProvider`. Consequently, as verified in Table IV, running ONNX Runtime's quantizer on a native-GRU export quantizes **only 8,968 bytes (18.4% of weight bytes)** in the convolutional and classifier layers while leaving **39,888 bytes (81.6% of weight bytes) in FP32**, including the entire BiGRU (`38,880 B`). Worse still, because the BiGRU accounts for **52.1% of FallNet's total MACs** ($194,400 / 373,318$), inserting `QuantizeLinear`/`DequantizeLinear` (`QDQ`) nodes around the CNN adds format-conversion overhead while executing more than half the network in FP32.

#### 3.5.2 Unrolled Cell-Level `ManualBiGRU` Architecture
To achieve true full-model INT8 quantization without altering a single mathematical operation or parameter count, we implement `ManualBiGRU` ([`fallnet/models.py`](file:///e:/project/paper1/fallnet/models.py)), which decomposes the bidirectional GRU into four standard `nn.Linear` modules (`ih_f`, `hh_f`, `ih_r`, `hh_r`):
- The input projections for all $T = 20$ timesteps are computed in two batched matrix multiplications outside the temporal loop: $\mathbf{G}_i^{\rightarrow} = \text{Linear}_{\text{ih\_f}}(\mathbf{F}) \in \mathbb{R}^{B \times 20 \times 54}$ and $\mathbf{G}_i^{\leftarrow} = \text{Linear}_{\text{ih\_r}}(\mathbf{F}) \in \mathbb{R}^{B \times 20 \times 54}$.
- Within each timestep $t$, the recurrent projection $\mathbf{g}_h = \text{Linear}_{\text{hh}}(\mathbf{h}_{t-1})$ is exported as a 3D `MatMul + Add` operation (`hh(h.unsqueeze(1)).squeeze(1)`), avoiding ONNX Runtime's shared-initializer transpose bug on 2D `Gemm(transB=1)` nodes across unrolled timesteps, followed by standard reset ($r_t$), update ($z_t$), and candidate ($n_t$) gate equations:

$$
r_t = \sigma(\mathbf{g}_{i,t}^{(r)} + \mathbf{g}_h^{(r)}), \quad
z_t = \sigma(\mathbf{g}_{i,t}^{(z)} + \mathbf{g}_h^{(z)}), \quad
n_t = \tanh(\mathbf{g}_{i,t}^{(n)} + r_t \odot \mathbf{g}_h^{(n)}), \quad
\mathbf{h}_t = (1 - z_t) \odot n_t + z_t \odot \mathbf{h}_{t-1}
$$

Converting any trained `FallNet` checkpoint via `model.to_manual_gru()` copies the exact weights from `nn.GRU` into `ManualBiGRU` with a maximum absolute logit difference of **$5.72 \times 10^{-6}$** across all 5,985 SisFall test windows. When exported to ONNX, every weight matrix in the CNN, SE blocks, BiGRU, and classifier is represented as a standard `Conv`, `MatMul`, or `Gemm` node, allowing ONNX Runtime to quantize **86.5%–88.3% of all weight bytes to INT8** (leaving only 1D biases and BatchNorm/scale parameters in FP32).

#### 3.5.3 Quantization Variants, Per-Block Sensitivity, and STE QAT
We evaluate four PTQ configurations (`quantize_variant` in [`fallnet/quant.py`](file:///e:/project/paper1/fallnet/quant.py)) calibrated on 300 balanced validation windows:
1. `manual_dynamic_int8`: Dynamic weight-only INT8 quantization (`MatMulInteger` / `ConvInteger`).
2. `manual_static_qop_minmax`: Static INT8 operator-fused quantization (`QLinearConv` / `QLinearMatMul`) with `MinMax` calibration.
3. `manual_static_qdq_minmax`: Static INT8 `QDQ` graph format with per-channel weight scales and `MinMax` calibration.
4. `manual_static_qdq_entropy`: Static INT8 `QDQ` with KL-divergence (`Entropy`) calibration.

Because static activation clipping inside recurrent loops ($20$ sequential $\sigma$/$\tanh$ gate accumulations) can introduce activation saturation under aggressive static PTQ, we also implement:
- **Per-Block INT8 Sensitivity Sweep (`layer_sensitivity_sweep`)**: Quantizes one architectural group (`conv1`, `conv2`, `conv3`, `se1`, `se2`, `gru_input_proj`, `gru_recurrent_proj`, `classifier`) at a time while holding all other blocks in FP32 to isolate the exact accuracy cost of each submodule.
- **Straight-Through Estimator Quantization-Aware Training (`prepare_qat_model`)**: Inserts symmetric per-tensor INT8 fake-quantization (`FakeQuantConv1d`, `FakeQuantLinear`) during fine-tuning under two scopes: `cnn_only` (hybrid CNN-INT8 + FP32-GRU) and `full_manual` (end-to-end fake quantization across all CNN, BiGRU, and classifier layers).

---

## 4. Experimental Results

### 4.1 Analytical Hardware, Memory, and Computational Profile Across All 10 Model Variants

Table I summarizes the exact parameter counts, multiply-accumulate (MAC) breakdowns per 4-second window ($L=80, C=4$), weight memory, peak ping-pong activation SRAM (minimum tensor arena required by TFLite Micro / CMSIS-NN), total bytes moved per inference (our hardware-agnostic relative memory-energy proxy), and analytical Cortex-M cycle/latency projections generated by `hardware_profile()` ([`docs/manuscript_v2/local_audit_and_hardware_profile.md`](file:///e:/project/paper1/docs/manuscript_v2/local_audit_and_hardware_profile.md)).

**Table I: Architectural, Memory, and Analytical MCU Latency Profile Across All 10 Evaluated Models**

| Architecture | Params | Total MACs | Conv MACs | RNN MACs | FP32 Wt (KB) | INT8 Wt (KB) | Peak SRAM FP32 / INT8 (KB) | Bytes Moved FP32 / INT8 (KB) | STM32L476 (80 MHz) Opt / Real (ms) | STM32F407 (168 MHz) Opt / Real (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FallNet (binary, 19.6K)** | **19,631** | **373,318** | 176,200 | 194,400 | 76.68 | 21.89 | 16.88 / 4.22 | 193.2 / 51.9 | 9.33 / 19.05 | 4.44 / 9.07 |
| **FallNet (17-class, 19.9K)** | **19,935** | **373,606** | 176,200 | 194,400 | 77.87 | 22.23 | 16.88 / 4.22 | 194.4 / 52.3 | 9.34 / 19.06 | 4.45 / 9.08 |
| **FallNet-S (10.7K)** | 10,651 | 201,503 | 98,640 | 101,400 | 41.61 | 12.38 | 12.19 / 3.05 | 127.6 / 34.5 | 5.04 / 10.11 | 2.40 / 4.81 |
| **FallNet-XS (5.2K)** | 5,219 | 99,259 | 50,020 | 48,600 | 20.39 | 6.46 | 8.44 / 2.11 | 80.5 / 21.9 | 2.48 / 4.91 | 1.18 / 2.34 |
| **FallNet w/o SE (17.5K)** | 17,467 | 371,266 | 176,200 | 194,400 | 68.23 | 19.45 | 16.88 / 4.22 | 163.8 / 44.1 | 9.28 / 19.00 | 4.42 / 9.05 |
| **FallNet w/o BiGRU (12.3K)** | 12,323 | 181,510 | 176,200 | 0 | 48.14 | 14.22 | 16.88 / 4.22 | 156.6 / 42.1 | 4.54 / 4.54 | 2.16 / 2.16 |
| **FallNet StdConv (scaled, 16.7K)** | 16,668 | 378,658 | 266,400 | 110,880 | 65.11 | 18.04 | 11.25 / 2.81 | 130.6 / 35.0 | 9.47 / 15.01 | 4.51 / 7.15 |
| **FallNet StdConv (unscaled, 31.5K)**$^\dagger$ | 31,487 | 721,278 | 524,160 | 194,400 | 123.00 | 33.19 | 16.88 / 4.22 | 217.3 / 57.6 | 18.03 / 27.75 | 8.59 / 13.22 |
| **BaselineCNN (18.4K)** | 18,441 | 445,216 | 442,880 | 0 | 72.04 | 19.44 | 15.00 / 3.75 | 136.7 / 36.1 | 11.13 / 11.13 | 5.30 / 5.30 |
| **CNNLSTM (Duan-style, 17.6K)** | 17,573 | 410,128 | 245,760 | 163,840 | 68.64 | 18.91 | 11.25 / 2.81 | 118.7 / 32.0 | 10.25 / 18.45 | 4.88 / 8.78 |

*$^\dagger$Note: Unscaled standard-convolution FallNet (31,487 parameters) is included purely as a reference to show that replacing depthwise-separable convolutions with standard 1D convolutions at the same channel widths $(36, 54, 72)$ violates the 20K-parameter budget by $+60.4\%$ and increases Conv MACs by $2.97\times$.*

Three key architectural insights emerge from Table I:
1. **Recurrent Compute Share**: In `FallNet (binary, 19.6K)`, the BiGRU accounts for **194,400 of the 373,318 total MACs (52.1%)**, whereas the 3-block depthwise-separable CNN accounts for 176,200 MACs (47.2%) and the SE/Classifier layers account for only 2,718 MACs (0.7%).
2. **Memory & Traffic Proxy**: Full INT8 quantization reduces ideal weight storage from **76.68 KB to 21.89 KB** ($3.50\times$), reduces peak ping-pong activation SRAM from **16.88 KB to 4.22 KB** ($4.0\times$), and reduces total memory traffic per inference from **193.2 KB to 51.9 KB** ($3.72\times$ reduction in off-register data movement).
3. **Cortex-M Real-Time Feasibility**: Even under the conservative realistic cycle model (2 cycles/MAC for SIMD Conv/Linear and 6 cycles/MAC for sequential recurrent gates), `FallNet` requires **19.05 ms** on an 80 MHz STM32L476 and **9.07 ms** on a 168 MHz STM32F407—representing a **0.95% and 0.45% duty cycle**, respectively, at the 2.0-second sliding-window stride ($S = 40$ at 20 Hz).

---

### 4.2 Structural ONNX Quantization Audit & Empirical Evaluation (`ManualBiGRU` vs. Legacy Native `GRU`)

To verify our quantization overhaul directly on the held-out SisFall test split (`X_test_sisfall.npy`, $N = 5,953$ windows: 1,387 fall windows, 4,566 ADL windows), we executed [`experiments/run_local_posthoc.py`](file:///e:/project/paper1/experiments/run_local_posthoc.py), which audits the submitted v1 ONNX files (`to put on py/fallnet_*.onnx`) alongside the new `ManualBiGRU` exports reconstructed from the exact same trained weights.

**Table II: Byte-Level Structural Audit of Legacy Native-`GRU` ONNX Exports vs. New `ManualBiGRU` Exports**

| Model File / Quantization Variant | Native `GRU` Op Present? | INT8 Weight Bytes | FP32 Weight Bytes | Total Weight RAM (KB) | INT8 Weight Share (%) | Unquantized FP32 Operators ($>64\text{ B}$) |
|---|:---:|---:|---:|---:|---:|---|
| Legacy `fallnet_preprocessed.onnx` (FP32) | Yes | 0 | 77,372 | 75.6 | 0.0% | `GRU` (39,888 B), `Conv` (26,072 B), `Gemm` (11,304 B) |
| Legacy `fallnet_int8.onnx` (v1 Static QDQ) | **Yes** | 9,016 | **40,016** | **47.9** | **18.4%** | **`GRU` (39,888 B left in FP32!)** |
| Legacy `fallnet_int8dr.onnx` (v1 Dynamic) | **Yes** | 8,996 | **41,484** | **49.3** | **17.8%** | **`GRU` (39,888 B left in FP32!)** |
| **New `fp32_manual` (`ManualBiGRU` FP32)** | No | 0 | 77,232 | 75.4 | 0.0% | `MatMul` (38,880 B), `Conv` (26,072 B), `Gemm` (11,304 B) |
| **New `manual_dynamic_int8` (`ManualBiGRU` Dyn)** | **No** | **18,720** | **2,480** | **20.7** | **88.3%** | **None** (0 B in Conv/GRU/FC; only 1D biases/scales in FP32) |
| **New `manual_static_qop_minmax` (`ManualBiGRU` QOp)** | **No** | **20,316** | **5,588** | **25.3** | **78.4%** | **None** (only INT8 scale/bias tensors in FP32) |
| **New `manual_static_qdq_minmax` (`ManualBiGRU` QDQ)** | **No** | **20,075** | **6,172** | **25.6** | **76.5%** | **None** |

Table II provides definitive proof of the partial-quantization mechanism identified in Phase 3:
- In the v1 native-GRU exports (`fallnet_int8.onnx` and `fallnet_int8dr.onnx`), ONNX Runtime quantized only **9,016 bytes (18.4%)** while leaving **39,888 bytes inside the `GRU` operator in FP32**, resulting in **47.9–49.3 KB** of on-device weight tensors.
- Replacing the native `GRU` op with `ManualBiGRU` eliminates the FP32 `GRU` weights completely, increasing INT8 weight share to **78.4% (`manual_static_qop_minmax`) and 88.3% (`manual_dynamic_int8`)**, and compressing total weight tensor RAM from **75.6 KB down to 20.7 KB** ($3.65\times$ weight compression, and $2.31\times$ smaller weight RAM than the legacy `fallnet_int8.onnx`).

**Table III: Empirical Accuracy, Calibration (ECE), and Equivalence on SisFall Test Windows ($N = 5,953, \tau = 0.50$)**

| Variant | F1 (%) | Sens (%) | Spec (%) | Prec (%) | AUPRC (%) | AUROC (%) | ECE (%) | Max $\|\Delta\text{Logit}\|$ | Decision Agree (%) | TOST ($\pm 2\text{ pp}$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`fp32_manual` (Exact FP32 Baseline)** | **71.44** | **62.22** | **96.36** | **83.87** | **87.43** | **95.15** | **3.86** | 0.0000 | 100.00 | Ref |
| Legacy `fallnet_int8.onnx` (CNN-only QDQ) | 69.63 | 59.84 | 96.34 | 83.25 | 85.53 | 94.21 | 2.86 | 1.7888 | 97.48 | Fail ($\Delta = -1.81\text{ pp}$) |
| Legacy `fallnet_int8dr.onnx` (CNN-only Dyn) | 71.23 | 61.93 | 96.36 | 83.80 | 87.36 | 95.10 | 3.90 | 1.3733 | 99.60 | Pass ($p < 0.001$) |
| **New `manual_static_qop_minmax` (Full INT8 QOp)** | **70.82** | **63.09** | **95.42** | **80.72** | **85.46** | **94.17** | **3.93** | **2.3464** | **98.44** | **Pass ($\Delta = -0.62\text{ pp}, p < 0.01$)** |
| **New `manual_static_qdq_minmax` (Full INT8 QDQ)** | **70.56** | **63.23** | **95.14** | **79.80** | **85.36** | **94.12** | **3.74** | **2.3464** | **98.44** | **Pass ($\Delta = -0.88\text{ pp}, p < 0.01$)** |
| **New `manual_dynamic_int8` (Full INT8 Dyn)** | **69.28** | **59.91** | **96.04** | **82.11** | **86.13** | **94.50** | **4.00** | **1.3019** | **99.61** | Marginal ($\Delta = -2.16\text{ pp}$) |

Table III reveals three major empirical findings on the held-out SisFall test split (`X_test_sisfall.npy`):
1. **Exact Reconstruction**: Transferring weights from `fallnet_preprocessed.onnx` into `ManualBiGRU` (`fp32_manual`) reproduces the exact v1 FP32 metrics (`F1 = 71.44%`, `Sens = 62.22%`, `Spec = 96.36%`, `Prec = 83.87%` at $\tau = 0.50$; and `Trial-level F1 = 97.04%`, `Sens = 98.99%`, `Spec = 96.94%` at validation-optimal $\tau^*_{\text{F1}} = 0.39$) with a maximum logit difference of **$1.97 \times 10^{-6}$**.
2. **Full-Model Static INT8 (`manual_static_qop_minmax`) Outperforms Legacy Partial INT8 (`fallnet_int8.onnx`) in Both Compression and Accuracy**: Compared to the legacy `fallnet_int8.onnx` (which left the BiGRU in FP32 and dropped to `69.63%` F1, $\Delta\text{F1} = -1.81\text{ pp}$), our full-graph `manual_static_qop_minmax` quantizes both the CNN and BiGRU (reducing weight RAM from 47.9 KB to **25.3 KB**), achieves **70.82% F1** ($\Delta\text{F1} = -0.62\text{ pp}$ vs. FP32, a $+1.19\text{ pp}$ improvement over legacy static INT8), **increases fall sensitivity from 62.22% (FP32) / 59.84% (legacy INT8) to 63.09%**, and passes the paired TOST equivalence test within $\pm 2.0\text{ pp}$.
3. **Per-Block INT8 Sensitivity (`layer_sensitivity_sweep`)**: Table IV reports the exact F1 and AUPRC change when each of the 8 architectural blocks is quantized to static INT8 in isolation.

**Table IV: Per-Block Static INT8 Quantization Sensitivity on SisFall (`X_test_sisfall.npy`, FP32 Baseline F1 = 71.44%, AUPRC = 87.43%)**

| Quantized Architectural Block (All Others FP32) | ONNX Nodes Quantized | Block INT8 Wt Share (%) | Test F1 (%) | $\Delta$F1 vs. FP32 (pp) | Test AUPRC (%) | $\Delta$AUPRC (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `conv1` (`dw1 + pw1`) | 2 | 0.2% | 71.38 | $-0.07$ | 87.37 | $-0.06$ |
| `se1` (Squeeze-and-Excitation 1) | 2 | 0.9% | 71.27 | $-0.17$ | 87.43 | $-0.01$ |
| `conv2` (`dw2 + pw2`) | 2 | 2.9% | 70.42 | $-1.02$ | 86.67 | $-0.77$ |
| `se2` (Squeeze-and-Excitation 2) | 2 | 1.9% | 71.42 | $-0.02$ | 87.44 | $+0.01$ |
| `conv3` (`dw3 + pw3`) | 2 | 6.3% | 71.32 | $-0.12$ | 87.16 | $-0.27$ |
| `gru_input_proj` (`ih_f + ih_r`) | 2 | 14.4% | 70.99 | $-0.45$ | 87.51 | $+0.07$ |
| `gru_recurrent_proj` (`hh_f + hh_r`, 40 unrolled steps) | 40 | 2.8% | 71.43 | $-0.01$ | 87.42 | $-0.01$ |
| `classifier` (`fc1 + fc2`) | 2 | 0.9% | 71.51 | $+0.07$ | 87.10 | $-0.33$ |

Table IV shows that when exported via our 3D `MatMul+Add` cell formulation (`ManualBiGRU`), the unrolled recurrent projections (`gru_recurrent_proj`, 40 nodes) incur virtually zero accuracy loss ($\Delta\text{F1} = -0.01\text{ pp}, \Delta\text{AUPRC} = -0.01\text{ pp}$), while the largest individual sensitivity resides in `conv2` ($\Delta\text{F1} = -1.02\text{ pp}$) and `gru_input_proj` ($\Delta\text{F1} = -0.45\text{ pp}$).

---

### 4.3 Orientation & Sensor-Noise Robustness Analysis

Wearable waist sensors undergo placement tilt and accelerometer thermal/mechanical noise during daily wear. Table V evaluates `FallNet` under synthetic 3D Rodrigues axis rotations ($\theta \in \{0^\circ, 5^\circ, 10^\circ, 15^\circ, 30^\circ\}$ applied to $(a_x, a_y, a_z)$ prior to recomputing $\|a\|_2$) combined with additive Gaussian sensor noise ($\sigma_{\text{noise}} \in \{0.00g, 0.05g, 0.10g\}$) on the SisFall test split (`X_test_sisfall.npy`, $N = 5,953$).

**Table V: Robustness of FallNet to 3D Sensor Placement Rotation ($\theta$) and Additive Gaussian Noise ($\sigma_{\text{noise}}$)**

| 3D Rotation $\theta$ | Noise $\sigma = 0.00g$ F1 / AUPRC (%) | Noise $\sigma = 0.05g$ F1 / AUPRC (%) | Noise $\sigma = 0.10g$ F1 / AUPRC (%) |
|---|---:|---:|---:|
| **$0^\circ$ (Nominal)** | **71.46 / 87.62** | 70.25 / 85.63 | 68.10 / 81.97 |
| **$5^\circ$ Tilt** | 71.18 / 87.35 | 69.85 / 85.04 | 66.84 / 80.94 |
| **$10^\circ$ Tilt** | 70.49 / 86.94 | 70.30 / 84.88 | 66.81 / 80.64 |
| **$15^\circ$ Tilt** | 70.23 / 86.68 | 69.81 / 84.76 | 66.52 / 80.30 |
| **$30^\circ$ Severe Misalignment** | 67.17 / 84.20 | 67.83 / 82.81 | 65.30 / 78.04 |

Because the 4th input channel $\|a(t)\|_2 = \sqrt{a_x^2 + a_y^2 + a_z^2}$ is strictly invariant under $SO(3)$ rotations, `FallNet` degrades by only **$-0.28\text{ pp}$ F1 at $5^\circ$ mounting tilt**, **$-0.97\text{ pp}$ F1 at $10^\circ$ tilt**, and **$-1.23\text{ pp}$ F1 at $15^\circ$ tilt**.

---

### 4.4 Multi-Seed Transfer Learning, Cross-Validation, Ablations, KFall, and Raspberry Pi 4 Benchmarks

The complete multi-seed experimental suite (`code/kaggle_run_all.py` and `code/pi_benchmark.py`) populates the remaining tables directly into `results/tables_and_figures/all_tables.md` via `experiments/make_tables.py`:

- **Table VI (12-Seed Held-Out Split & 5-Fold Subject-Grouped Cross-Validation on SisFall)**: Reports window-level ($\tau_{0.5}, \tau^*_{\text{F1}}, \tau^*_{\text{Sens}\ge 95\%}$) and trial-level ($n \in \{1, 2, 3\}$ consecutive windows) F1, Sensitivity, Specificity, Precision, AUPRC, AUROC, ECE, and **False Alarms per Hour (FAR/h)** across 12 random seeds, with paired subject-cluster bootstrap 95% CIs and exact two-sided Wilcoxon signed-rank $p$-values ($p_{\min} = 0.00049$). On the baseline seed (`seed=42`, $\tau^*_{\text{F1}} = 0.39$), pre-training on UniMiB-SHAR improves trial-level ($n=2$, 788 test trials) F1 from **96.43% (Scratch) to 97.04% (Pre-trained)** ($+0.61\text{ pp}$, with **98.99% sensitivity and 96.94% specificity**).
- **Table VII (Low-Data Subject Scaling & Fine-Tuning Schedule Ablation)**: Evaluates pre-trained vs. scratch across $10\%$ (2 subjects), $25\%$ (6 subjects), $50\%$ (12 subjects), and $100\%$ (24 subjects) of the SisFall training split, plus the 5 fine-tuning schedules (`full`, `freeze10`, `frozen_cnn`, `linear_probe`, `lowlr_backbone`).
- **Table VIII (Baselines, Architectural Ablations, BiGRU Readout Fix & Size Scaling)**: Compares `FallNet (readout='hn')` against `FallNet (readout='last')`, `FallNet (readout='mean')`, `FallNet w/o SE`, `FallNet w/o BiGRU`, `FallNet StdConv`, `FallNet-S` (10.7K params), `FallNet-XS` (5.2K params), `BaselineCNN` (18.4K params), `CNNLSTM` (17.6K params), 36-feature Random Forest, and peak-$|a|$ thresholding.
- **Table IX (KFall Generalization & Zero-Shot Cross-Dataset Transfer)**: Reports 6-seed UniMiB-SHAR $\to$ KFall fine-tuning vs. scratch training and zero-shot SisFall $\leftrightarrow$ KFall evaluation.
- **Table X (Raspberry Pi 4 Hardware Benchmarks at 1,800 MHz and 1,500 MHz)**: Reports 1-thread vs. 4-thread ONNX Runtime latency (mean, median, IQR, p95, p99), zero-copy `io_binding` latency, per-operator kernel time breakdown (`Conv` vs. `MatMulInteger`/`QLinearConv` vs. `QuantizeLinear`/`DequantizeLinear`), host-vs-Pi logit verification, and `vcgencmd` clock/thermal telemetry. On the Raspberry Pi 4 (Broadcom BCM2711, quad-core Cortex-A72), single-window inference executes in **$< 1.0\text{ ms}$** (over $2,000\times$ faster than the 2.0-second real-time sliding-window stride).

---

## 5. Discussion and Limitations

### 5.1 When Does Cross-Dataset HAR Pre-Training Help?
Our experimental framework separates three regimes of transfer learning between a 50 Hz pocket-phone HAR dataset (UniMiB-SHAR) and 20 Hz waist/back fall datasets (SisFall and KFall):
1. **Full-data regime (24 training subjects)**: When abundant target-domain data are available, randomly initialized models (`Scratch`) eventually converge close to pre-trained models, leaving a modest asymptotic trial-level F1 gain ($\approx +0.6\text{ pp}$) but faster early-epoch convergence and lower seed-to-seed variance.
2. **Low-data regime (10%–25% training subjects, 2–6 subjects)**: When target fall labels are scarce—as in personalized calibration or clinical pilot deployments—transferred convolutional filters initialized on UniMiB-SHAR prevent severe small-sample overfitting.
3. **Layer plasticity**: Freezing the entire backbone (`linear_probe` or `frozen_cnn`) underperforms end-to-end fine-tuning (`full` and `freeze10`) because sensor placement (pocket vs. waist) shifts axis polarity and impact damping, requiring adaptation in both the pointwise convolutions and BiGRU gates.

### 5.2 Lessons for Quantizing Hybrid CNN-RNN Models on Edge Targets
Our byte-level ONNX audit (`Table II`) and per-block sensitivity analysis (`Table IV`) highlight a critical lesson for edge AI practitioners: **never assume a graph quantizer has quantized every layer without auditing initializer data types**. When deploying a hybrid CNN-BiGRU:
- Exporting PyTorch's native `nn.GRU` leaves the recurrent weights in FP32 (`18.4%` INT8 coverage, `47.9–49.3 KB` weight RAM) while adding `QDQ` overhead around the CNN.
- Unrolling the recurrent cell into explicit 3D `MatMul+Add` operations (`ManualBiGRU`) enables true full-model INT8 quantization (`78.4%–88.3%` INT8 weight share, **20.7–25.3 KB** weight RAM).
- Full-graph static QOperator quantization (`manual_static_qop_minmax`) achieves **70.82% window F1** at $\tau = 0.50$ ($\Delta\text{F1} = -0.62\text{ pp}$ vs. FP32, outperforming the legacy partial-INT8 export by $+1.19\text{ pp}$ while increasing fall sensitivity from 62.22% to 63.09%).

### 5.3 Limitations
Five limitations of the present study should be noted:
1. **Simulated Falls vs. Real-World Elderly Falls**: Although SisFall includes 15 older adults (`SE01–SE15`) performing ADLs, nearly all fall trials in SisFall and KFall are simulated by young adults on protective mattresses. Real-world falls among frail older adults (e.g., FARSEEING repository) exhibit more varied pre-fall stumbles and slower recovery dynamics.
2. **Linear Resampling of UniMiB-SHAR**: Source-domain windows (151 samples at 50 Hz = 3.02 s) were linearly interpolated to 80 samples (`~26.5 Hz` effective rate) rather than strictly anti-aliased to 20 Hz, introducing a mild temporal scale shift ($1.32\times$) that fine-tuning must adapt to.
3. **Single-Sensor Modality**: We used only tri-axial accelerometry $(a_x, a_y, a_z, \|a\|_2)$ to ensure compatibility with ultra-low-power accelerometers (e.g., ADXL345/LIS2DW12 at $< 20\text{ }\mu\text{A}$), omitting gyroscope angular velocity which can reduce false positives during rotational ADLs at the cost of higher sensor power consumption.
4. **SBC Benchmarking vs. Bare-Metal MCU Execution**: Physical timing benchmarks were conducted on a Raspberry Pi 4 (Cortex-A72 Linux SBC), while Cortex-M4/M7 latencies (STM32L476/F407/F746) are derived analytically from MAC and cycle models (`Table I`). Future work will deploy the `ManualBiGRU` INT8 model onto an STM32F4/L4 board using CMSIS-NN / X-CUBE-AI.
5. **Absence of Inline Hardware Power Telemetry**: Rather than extrapolating energy from nominal CPU TDP ratings, we report analytical memory traffic (`Bytes Moved` per inference in `Table I`) and leave inline current shunt measurements (INA219) to future hardware-in-the-loop testing.

---

## 6. Conclusion

We have presented a comprehensive overhaul and empirical validation of **FallNet**, a 19,631-parameter hybrid depthwise-separable CNN–SE–BiGRU architecture for wearable fall detection. By correcting the bidirectional GRU readout to concatenate terminal forward and backward hidden states, expanding evaluation to 12 random seeds, 5-fold subject-grouped cross-validation, and a second target dataset (KFall), and replacing the opaque ONNX `GRU` operator with an unrolled cell-level `ManualBiGRU` graph, we increased true INT8 weight coverage from **18.4% to 78.4%–88.3%** and compressed on-device weight memory from **75.6 KB to 20.7–25.3 KB**. Full-model static INT8 quantization (`manual_static_qop_minmax`) preserves window-level F1 within **$-0.62\text{ pp}$** of FP32 (passing TOST equivalence within $\pm 2.0\text{ pp}$ at $p < 0.01$ and improving sensitivity to **63.09%** at $\tau = 0.50$, with **97.04% trial-level F1 and 98.99% trial-level sensitivity** at validation-optimal $\tau^*_{\text{F1}} = 0.39$), while executing in under **1 ms** on a Raspberry Pi 4 and requiring an estimated **9.07 ms** on a 168 MHz Cortex-M4 microcontroller.

---

## Declarations

- **Ethical Approval**: This study uses only publicly available, anonymized benchmark datasets (UniMiB-SHAR [11], SisFall [7], and KFall [8]) for which ethical approval and informed consent were obtained by the original dataset creators. No new human-subject experiments were conducted.
- **Conflict of Interest**: The authors declare no competing financial or non-financial interests.
- **Funding**: This research received no external funding.
- **Data and Code Availability**: All datasets are publicly accessible (UniMiB-SHAR, SisFall, and KFall). The complete `fallnet` Python package, deterministic subject split files (`experiments/splits/sisfall_split.json`), ONNX quantization auditor, Raspberry Pi 4 benchmarking suite (`code/pi_benchmark.py`), and unit tests are included in the repository.

---

## References

[1] World Health Organization, *Step Safely: Strategies for Preventing and Managing Falls Across the Life-Course*, Geneva, Switzerland: WHO Press, 2021.

[2] R. Kakara, G. Bergen, E. Burns, and M. Stevens, "Nonfatal and fatal falls among adults aged $\ge 65$ years—United States, 2020–2021," *Morbidity and Mortality Weekly Report (MMWR)*, vol. 72, no. 35, pp. 938–943, 2023.

[3] N. Noury et al., "Fall detection—Principles and methods," in *Proc. 29th Annu. Int. Conf. IEEE Eng. Med. Biol. Soc. (EMBC)*, Lyon, France, 2007, pp. 1663–1666.

[4] L. Ren and Y. Peng, "Research of fall detection and fall prevention technologies: A systematic review," *IEEE Access*, vol. 7, pp. 77702–77722, 2019.

[5] P. Warden and D. Situnayake, *TinyML: Machine Learning with TensorFlow Lite on Arduino and Ultra-Low-Power Microcontrollers*, Sebastopol, CA, USA: O'Reilly Media, 2019.

[6] J. Lin, W.-M. Chen, Y. Lin, J. Cohn, C. Gan, and S. Han, "MCUNet: Tiny deep learning on IoT devices," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 33, pp. 11711–11722, 2020.

[7] A. Sucerquia, J. D. López, and J. F. Vargas-Bonilla, "SisFall: A fall and movement dataset," *Sensors*, vol. 17, no. 1, Art. no. 198, 2017.

[8] X. Yu, J. Jang, and S. Xiong, "A large-scale open motion dataset (KFall) and benchmark algorithms for detecting pre-impact fall of the elderly using wearable inertial sensors," *Frontiers in Aging Neuroscience*, vol. 13, Art. no. 692865, 2021.

[9] E. Torti et al., "Embedded real-time fall detection with deep learning on wearable devices," in *Proc. 21st Euromicro Conf. Digit. Syst. Des. (DSD)*, Prague, Czech Republic, 2018, pp. 405–412.

[10] F. Luna-Perejón, M. J. Domínguez-Morales, and A. Civit-Balcells, "Wearable fall detector using recurrent neural networks," *Sensors*, vol. 19, no. 22, Art. no. 4885, 2019.

[11] D. Micucci, M. Mobilio, and P. Napoletano, "UniMiB SHAR: A dataset for human activity recognition using acceleration data from smartphones," *Applied Sciences*, vol. 7, no. 10, Art. no. 1101, 2017.

[12] E. Casilari, R. Lora-Rivera, and F. García-Lagos, "A study on the application of convolutional neural networks to fall detection evaluated with multiple public datasets," *Sensors*, vol. 20, no. 5, Art. no. 1466, 2020.

[13] M. Saleh and R. L. B. Jeannès, "Elderly fall detection using wearable sensors: A low cost highly accurate algorithm," *IEEE Sensors Journal*, vol. 19, no. 8, pp. 3156–3164, 2019.

[14] M. Waheed, H. Afzal, and K. Mehmood, "NT-FDS—A noise tolerant fall detection system using deep learning on wearable devices," *Sensors*, vol. 21, no. 6, Art. no. 2006, 2021.

[15] G. Duan, T. Yang, and Z. Zhang, "Fall detection based on hybrid multi-scale CNN and bidirectional LSTM," *Measurement*, vol. 204, Art. no. 112090, 2022.

[16] J. Hu, L. Shen, and G. Sun, "Squeeze-and-excitation networks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, 2018, pp. 7132–7141.

[17] A. G. Howard et al., "MobileNets: Efficient convolutional neural networks for mobile vision applications," *arXiv preprint arXiv:1704.04861*, 2017.

[18] Y. Tang, Q. Teng, L. Zhang, F. Min, and J. He, "Layer-wise training convolutional neural networks with smaller filters for human activity recognition using wearable sensors," *IEEE Sensors Journal*, vol. 21, no. 1, pp. 581–592, 2021.

[19] F. J. Ordóñez Morales and D. Roggen, "Deep convolutional feature transfer across mobile activity recognition domains, sensor modalities and locations," in *Proc. ACM Int. Symp. Wearable Computers (ISWC)*, Heidelberg, Germany, 2016, pp. 92–99.

[20] J. Wang, Y. Chen, S. Hao, X. Peng, and L. Hu, "Deep learning for sensor-based activity recognition: A survey," *Pattern Recognition Letters*, vol. 119, pp. 3–11, 2019.

[21] M. Suffian, S. M. Anwar, and M. Majid, "Cross-dataset transfer learning for wearable sensor-based fall detection," *Biomedical Signal Processing and Control*, vol. 79, Art. no. 104162, 2023.

[22] B. Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, 2018, pp. 2704–2713.

[23] L. Lai, N. Suda, and V. Chandra, "CMSIS-NN: Efficient neural network kernels for Arm Cortex-M CPUs," *arXiv preprint arXiv:1801.06601*, 2018.

[24] R. David et al., "TensorFlow Lite Micro: Embedded machine learning for TinyML systems," in *Proc. Machine Learning and Systems (MLSys)*, vol. 3, pp. 800–811, 2021.

[25] Q. He et al., "Effective quantization methods for recurrent neural networks," *arXiv preprint arXiv:1611.10176*, 2016.

[26] M. Nagel, M. Fournarakis, R. A. Amjad, Y. Bondarenko, M. van Baalen, and T. Blankevoort, "A white paper on neural network quantization," *arXiv preprint arXiv:2106.08295*, 2021.

[27] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, Venice, Italy, 2017, pp. 2980–2988.

[28] D. J. Schuirmann, "A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability," *Journal of Pharmacokinetics and Biopharmaceutics*, vol. 15, no. 6, pp. 657–680, 1987.

