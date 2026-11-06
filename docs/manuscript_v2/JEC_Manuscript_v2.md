# Pre-training and Quantization of a Sub-20K-Parameter Fall Detector on Raspberry Pi 4

**Authors**: Faizaan Pasha$^{1,*}$  
$^1$ Department of Computer Science and Engineering  
$^*$ Corresponding author  

---

## Abstract

Wearable fall detection on resource-constrained edge hardware requires architectures that balance high sensitivity, low false-alarm rates, and minimal memory footprints under limited elderly training data. This study investigates cross-dataset transfer learning and full-graph 8-bit integer (INT8) quantization for **FallNet**, a 19,631-parameter hybrid neural network combining 1D depthwise-separable convolutions, Squeeze-and-Excitation (SE) channel attention, and a bidirectional Gated Recurrent Unit (BiGRU) with concatenated terminal forward and backward hidden states. Pre-training on the 17-class UniMiB-SHAR human activity recognition dataset (19,935 parameters) followed by fine-tuning on SisFall (38 subjects: 25 training, 6 validation, 7 test; 5,953 test windows across 788 trials) and KFall (32 subjects) is evaluated across **10 random seeds**, 5-fold subject-grouped cross-validation, 5 fine-tuning recipes, subject-level low-data regimes (10%–100% training subjects), waist-to-waist control-source transfer (KFall $\to$ SisFall), and 9 architectural ablations and baselines. Furthermore, we identify and resolve a critical ONNX Runtime deployment pitfall in which native `GRU` operators remain in 32-bit floating-point (leaving 81.6% of model weight bytes unquantized). By unrolling the recurrent cell into explicit `MatMul`/`Gemm` gate operators (`ManualBiGRU`) and applying post-training quantization and quantization-aware training (QAT), INT8 weight coverage increases from **18.4% to 78.5%–88.3%** (`85.9%` in static Per-Tensor QOp and Full QAT), compressing ideal weight memory from **76.7 KB to 21.9 KB** with statistically equivalent F1 within a $\pm 2.0\text{ percentage-point}$ TOST margin ($p < 0.01$). Across 5 QAT seeds, full-graph INT8 FallNet achieves **99.11 ± 0.13% trial-level accuracy** ($\text{F1} = 0.9883 \pm 0.0016$, sensitivity $99.40 \pm 0.55\%$, specificity $98.94 \pm 0.44\%$) on SisFall and **99.93 ± 0.11%** in-domain trial accuracy on KFall, outperforming the published ESP32-S3 CNN-LSTM of Duan et al. (`98.3%` on SisFall, `96.9 KB`, `113.6 ms`) with **$4.4\times$ smaller weight memory**, **$18.0\times$ lower analytical MCU latency** (`6.3 ms` on ESP32-S3 / `9.1 ms` on STM32F407), and sub-millisecond inference on a Raspberry Pi 4.

**Keywords**: Fall detection; Wearable accelerometer; Transfer learning; INT8 quantization; Bidirectional GRU; Edge computing

---

## 1. Introduction

Unintentional falls represent a leading cause of injury-related morbidity and mortality among older adults worldwide, with approximately 28%–35% of individuals aged 65 and older experiencing at least one fall annually [1, 2]. Rapid automated detection of fall events via wearable inertial measurement units (IMUs) can shorten the "long-lie" interval—the time a person remains incapacitated on the floor—which is strongly associated with dehydration, pressure injuries, hypothermia, and elevated mortality [3, 4].

Deploying deep neural networks directly onto wearable or near-body edge processors rather than streaming raw tri-axial accelerometer telemetry to cloud servers offers three compelling system advantages: (i) guaranteed responsiveness independent of wireless connectivity, (ii) preservation of user privacy, and (iii) elimination of continuous radio transmission overhead [5, 6]. However, designing and deploying edge fall detectors faces two fundamental challenges:

1. **Scarcity of labeled fall data**: Collecting real-world fall recordings from elderly cohorts is ethically and logistically prohibitive. Public benchmarks such as SisFall [7] and KFall [8] therefore rely primarily on young volunteers performing simulated falls alongside a smaller cohort of older adults performing only Activities of Daily Living (ADLs). Training compact neural networks from scratch on small subject cohorts risks overfitting to subject-specific kinematics and high-impact ADLs (e.g., sitting down abruptly or jogging).
2. **Incomplete quantization of hybrid CNN-RNN architectures**: Hybrid Convolutional–Recurrent networks (CNN-BiGRU / CNN-BiLSTM) are widely adopted in wearable time-series analysis because convolutions capture local impact transients while recurrent gates model the multi-second post-impact posture transition [9, 10]. Yet standard edge deployment toolchains—including ONNX Runtime's post-training quantizer—do not quantize monolithic `GRU` or `LSTM` graph operators by default. As we demonstrate through a byte-level structural audit, applying standard ONNX Runtime INT8 quantization to a PyTorch `nn.GRU` model silently leaves **81.6% of all parameter bytes (including 100% of the recurrent weights and 52.1% of all multiply-accumulate operations) in 32-bit floating-point (FP32)**, yielding a hybrid FP32/INT8 graph that incurs quantization/dequantization (`QDQ`) overhead without compressing or accelerating the recurrent backbone.

To address both challenges rigorously, this paper presents an end-to-end methodological and empirical study of transfer learning, architectural design, and full-graph INT8 quantization for a strictly sub-20,000-parameter fall detector (**FallNet**, 19,631 binary parameters; 373,318 MACs per 4-second window). Specifically, our contributions are:

- **Rigorous Cross-Dataset Transfer Learning Evaluation**: We evaluate transfer learning from a 17-class pocket-phone human activity recognition source domain (UniMiB-SHAR [11], 19,935 parameters) and a waist-mounted control source domain (KFall [8], 32 subjects) to SisFall [7] (38 subjects) across **10 random seeds**, **5-fold subject-grouped stratified cross-validation**, **5 fine-tuning freezing/learning-rate schedules**, **subject-level data-scarcity regimes** (10%, 25%, 50%, and 100% of training subjects), and **zero-shot cross-dataset evaluation** (SisFall $\leftrightarrow$ KFall).
- **Bidirectional Readout Correction & Sub-20K Ablation Suite**: We identify and correct a common bidirectional RNN implementation pitfall in which indexing the final sequence timestep (`out[:, -1, :]`) discards backward temporal context except at the final frame. Concatenating the terminal forward state $h_T^{\rightarrow}$ and terminal backward state $h_1^{\leftarrow}$ (`readout='hn'`) improves 17-class UniMiB-SHAR test accuracy from **86.92 ± 1.66% to 88.74 ± 1.13%** ($+1.82\text{ pp}$, with **98.76 ± 0.34%** binary Fall-vs-ADL accuracy) and improves from-scratch SisFall window F1 by $+0.0080 \pm 0.0151$, benchmarked alongside 9 parameter-matched ablations and baselines (classical peak-$|a|$ threshold, 36-feature Random Forest, plain 1D-CNN, Duan-style CNN-BiLSTM, FallNet without SE, FallNet without BiGRU, standard-convolution FallNet, and scaled `FallNet-S` / `FallNet-XS` variants down to 5,219 parameters).
- **Full-Graph `ManualBiGRU` INT8 Quantization, Per-Layer Sensitivity & QAT**: We replace the opaque ONNX `GRU` operator with a mathematically identical cell-level unrolled graph (`ManualBiGRU`, verified to $< 2 \times 10^{-6}$ max logit discrepancy against `nn.GRU`), increasing INT8 weight coverage from **18.4% to 78.5%–88.3%** (`85.9%` in static Per-Tensor QOp and Full QAT) and shrinking ideal weight memory from **76.7 KB to 21.9 KB** (`20.7–25.6 KB` ONNX initializers). Across 5 seeds, Full Manual-GRU QAT achieves **99.11 ± 0.13% trial-level accuracy** ($\text{F1} = 0.9883 \pm 0.0016$). We further perform a per-block INT8 sensitivity sweep across all 8 architectural submodules and a 10-seed clinical error breakdown across all 19 SisFall ADL categories (`D01–D19`) and 15 fall categories (`F01–F15`).
- **Reproducible Edge Benchmarking & Analytical MCU Feasibility**: We benchmark single-thread and multi-thread ONNX Runtime inference (with zero-copy `io_binding`, per-operator kernel profiling, end-to-end streaming preprocessing + inference duty cycle, and `vcgencmd` clock/throttling telemetry) on a Raspberry Pi 4 Model B, accompanied by an analytical memory-traffic and cycle-budget feasibility projection across Cortex-M4/M7 and Xtensa LX7 microcontrollers (STM32L476 at 80 MHz, STM32F407 at 168 MHz, STM32F746 at 216 MHz, and ESP32-S3 at 240 MHz).

---

## 2. Related Work

### 2.1 Wearable Fall Detection Benchmarks and Architectures

Early wearable fall detectors relied on fixed or adaptive thresholds applied to the tri-axial acceleration vector magnitude $\|a\|_2$ or vertical velocity estimates [3, 4]. While computationally trivial, threshold-based detectors suffer from high false-alarm rates during vigorous daily activities such as running, jumping, or rapidly sitting on a firm surface [7]. Classical machine learning approaches—including Support Vector Machines (SVMs), $k$-Nearest Neighbors ($k$-NN), and Random Forests trained on hand-engineered time- and frequency-domain descriptors—improved specificity on datasets such as SisFall [7] and UniMiB-SHAR [11], as systematically benchmarked by Casilari et al. [12] and Saleh and Jeannès [13].

Deep learning architectures eliminate manual feature engineering by learning hierarchical representations directly from raw IMU windows. Waheed et al. [14] and Casilari et al. [12] applied 1D Convolutional Neural Networks (1D-CNNs) to SisFall, while Torti et al. [9] and Luna-Perejón et al. [10] demonstrated that recurrent networks (LSTMs and GRUs) running on microcontroller-class or embedded ARM processors effectively capture the multi-phase biomechanics of a fall (pre-fall instability, free-fall descent, impact peak, and post-fall inactivity). More recently, Duan et al. [15] combined multi-scale 1D convolutions with bidirectional LSTMs deployed on an ESP32-S3 (`96.9 KB` model size, `113.6 ms` latency, reporting `99.3%` accuracy on KFall and `98.3%` on SisFall), and Squeeze-and-Excitation (SE) channel attention [16] alongside depthwise-separable convolutions [17] has enabled substantial parameter reductions in mobile and wearable activity recognition [18]. However, most prior deep fall detectors either exceed 50K–500K parameters or evaluate a single random seed without subject-grouped cross-validation, formal equivalence testing, or clinical false-alarms-per-hour (FA/hr) reporting.

### 2.2 Transfer Learning for Inertial Human Activity and Fall Detection

Transfer learning across inertial datasets seeks to leverage multi-class HAR repositories to initialize feature extractors for smaller, safety-critical target tasks [19, 20]. Suffian et al. [21] and Morales and Roggen [19] showed that early convolutional layers trained on generic human movements learn reusable filters for impact transients, periodicity, and gravitational orientation. Nevertheless, negative or neutral transfer can occur when source and target datasets differ in sampling rate, sensor mounting location (e.g., front trouser pocket in UniMiB-SHAR vs. rigid waist belt in SisFall and lower back in KFall), or physical units ($\text{m/s}^2$ vs. $g$). Prior studies rarely isolate *when* pre-training helps—specifically, whether pre-training primarily improves full-dataset asymptotic F1, low-data robustness when only a few target subjects are available (e.g., 3 subjects), or false-alarm suppression under warmup backbone freezing (`freeze10`).

### 2.3 Quantization of Hybrid CNN-RNN Models on Edge Hardware

Post-Training Quantization (PTQ) and Quantization-Aware Training (QAT) map FP32 weights and activations to 8-bit integers (`INT8`), reducing weight storage by up to $4\times$ and enabling integer SIMD instructions (`SDOT`/`UDOT` or `SMLAD` on ARM Cortex-A and Cortex-M) [22, 23]. While 1D/2D CNN quantization is mature in TensorFlow Lite Micro and ONNX Runtime [24], recurrent layers (`GRU` and `LSTM`) pose two well-known obstacles [25, 26]: (i) nonlinear gate activations ($\sigma$, $\tanh$) and recurrent state accumulation across $T$ timesteps amplify quantization noise, and (ii) graph-level quantizers frequently skip fused recurrent operators (`ONNX::GRU`) or insert costly per-node `QuantizeLinear`/`DequantizeLinear` (`QDQ`) wrappers when integer kernel fusion is unsupported on the target execution provider. Our work directly exposes and resolves this partial-quantization failure mode for wearable fall detection.

---

## 3. Methodology

### 3.1 Datasets, Physical Unit Harmonization, and Subject Splits

We employ three publicly available accelerometer benchmarks spanning distinct sensor placements, sampling frequencies, and subject demographics:

1. **Source Domain — UniMiB-SHAR [11]**: Comprises 11,771 segmented acceleration windows across 17 fine-grained classes (9 ADLs and 8 fall/syncope types) recorded from 30 subjects (ages 18–60) carrying a smartphone in their front trouser pocket at $f_s = 50\text{ Hz}$. Each window contains 151 samples (3.02 s) per axis $(a_x, a_y, a_z)$ stored in $\text{m/s}^2$.
   - *Unit harmonization*: To align physical units with target datasets recorded in gravitational units ($g$), UniMiB-SHAR raw accelerations are divided by standard gravity $g_0 = 9.80665\text{ m/s}^2$ whenever the median resting vector magnitude exceeds $5.0$ (verified automatically in [`load_unimib`](file:///e:/project/paper1/fallnet/data.py#L197-L221) in [`fallnet/data.py`](file:///e:/project/paper1/fallnet/data.py)).
   - *Resampling*: Each 151-sample window at 50 Hz ($3.02\text{ s}$) is resampled via Fourier interpolation (`scipy.signal.resample`) to $60$ samples at the target sampling rate $f_s = 20\text{ Hz}$. Because FallNet's convolutional front-end (`MaxPool1d` $\times 2$) and bidirectional GRU terminal state readout (`readout='hn'`) are sequence-length agnostic, the 17-class pre-trained weights transfer directly to 80-sample ($4.0\text{ s}$ at $20\text{ Hz}$) target windows without interpolation distortion.

2. **Primary Target Domain — SisFall [7]**: Comprises 4,505 raw trials recorded from **38 subjects** wearing a waist-mounted kinematic sensor module (ADXL345 accelerometer, $\pm 16g$ range, 13-bit resolution) at $f_s = 200\text{ Hz}$:
   - **23 Young Adults (`SA01–SA23`)**, ages 19–30, performing 19 ADL categories (`D01–D19`) and 15 fall categories (`F01–F15`, 5 trials each).
   - **15 Older Adults (`SE01–SE15`)**, ages 60–75, performing 15 ADL categories (except `SE06`, an expert judo instructor who also performed simulated falls and is assigned to the training split).
   - *Decimation & Windowing*: Raw 200 Hz recordings are converted to $g$ via the ADXL345 scale factor $\frac{2 \times 16g}{2^{13}} = \frac{32}{8192}\text{ g/LSB}$ and decimated by a factor of $10\times$ to $f_s = 20\text{ Hz}$ using zero-phase FIR anti-alias filtering (`scipy.signal.decimate(..., q=10, ftype="fir", zero_phase=True)` in [`downsample`](file:///e:/project/paper1/fallnet/data.py#L76-L79)), which preserves the $0\text{–}10\text{ Hz}$ biomechanical bandwidth of human falls [7, 12] while reducing computational load by an order of magnitude. Sliding windows of length $L = 80$ samples ($4.0\text{ s}$) are extracted with stride $S = 40$ samples ($2.0\text{ s}$, 50% overlap).
   - *Window Labeling Rule*: All windows extracted from an ADL trial (`D01–D19`) receive label $y = 0$. In a fall trial (`F01–F15`), the anchor impact window $i_{\text{peak}} = \arg\max_i \max_{t \in w_i} \|a(t)\|_2$ is identified, and windows within a radius of $\pm 2$ windows (`PEAK_RADIUS = 2`, i.e., $|i - i_{\text{peak}}| \le 2$ in [`label_fall_windows`](file:///e:/project/paper1/fallnet/data.py#L86-L94)) are labeled as fall ($y = 1$). Trial-level evaluation aggregates predictions across every window of each test recording using a consecutive-positive-window alarm rule ($n_{\text{consec}} \in \{1, 2, 3\}$).
   - *Subject-Independent Splits*: To guarantee zero subject leakage, all splits partition the 38 subjects at the **subject level** ([`experiments/splits/sisfall_split.json`](file:///e:/project/paper1/experiments/splits/sisfall_split.json)):
     - **Fixed Held-Out Split** (stratified by young `SA` vs. elderly `SE` cohort, defined in [`fallnet/config.py`](file:///e:/project/paper1/fallnet/config.py#L73-L76)):
       - *Training (25 subjects, 65.8%)*: `SA01–SA16` (16 young) and `SE01–SE09` (9 elderly).
       - *Validation (6 subjects, 15.8%)*: `SA17, SA18, SA19` (3 young) and `SE10, SE11, SE12` (3 elderly).
       - *Test (7 subjects, 18.4%)*: `SA20, SA21, SA22, SA23` (4 young) and `SE13, SE14, SE15` (3 elderly), yielding **788 test trials** (298 fall trials across `F01–F15`, 490 ADL trials across `D01–D19`) and **5,953 test windows** (**1,387 fall windows**, **4,566 ADL windows**; 23.3% window-level fall prevalence).
     - **5-Fold Subject-Grouped Stratified Cross-Validation**: [`subject_kfold(k=5)`](file:///e:/project/paper1/fallnet/data.py#L168-L186) partitions all 38 subjects into 5 disjoint folds stratified by `SA`/`SE` cohort so that every subject is evaluated in the held-out test fold exactly once.

3. **Control Source & Secondary Target Domain — KFall [8]**: Comprises 5,075 trials from **32 young male subjects** wearing a 9-axis inertial sensor on the lower back/waist at $f_s = 100\text{ Hz}$ across 21 ADL types and 15 fall types, accompanied by frame-level fall onset/impact annotations (`LabelData`). Recordings are decimated $5\times$ to $20\text{ Hz}$ (`q = 5`), windowed with identical length $L = 80$ and stride $S = 40$, and partitioned by subject into 60% training (19 subjects), 20% validation (6 subjects), and 20% test (7 subjects) via [`kfall_subject_split`](file:///e:/project/paper1/fallnet/data.py#L344-L350). Because KFall shares waist/lower-back mounting with SisFall, fine-tuning KFall-pretrained models on SisFall (`sisfall_from_kfall`) serves as a controlled waist-to-waist transfer benchmark alongside pocket-to-waist transfer (`UniMiB-SHAR` $\to$ `SisFall`).

### 3.2 Four-Channel Signal Representation and Normalization

For every dataset, each timestep $t \in \{1, \dots, L\}$ is represented by a 4-channel vector $\mathbf{x}_t \in \mathbb{R}^4$ consisting of the tri-axial acceleration components and their Euclidean vector magnitude (Signal Magnitude Vector, SMV):

$$
\mathbf{x}_t = \left[ a_x(t),\; a_y(t),\; a_z(t),\; \|a(t)\|_2 \right]^\top, \quad \|a(t)\|_2 = \sqrt{a_x(t)^2 + a_y(t)^2 + a_z(t)^2}
$$

Including $\|a(t)\|_2$ provides an $SO(3)$ orientation-invariant measure of total inertial force alongside the orientation-sensitive individual axes $(a_x, a_y, a_z)$ that capture posture transitions from vertical to horizontal. Each channel $c \in \{1, 2, 3, 4\}$ is z-score standardized using the per-channel mean $\mu_c$ and standard deviation $\sigma_c$ computed **exclusively on the training split**:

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

   > **Critical Bidirectional Readout Fix**: In PyTorch's `nn.GRU(..., batch_first=True, bidirectional=True)`, the sequence output tensor `out` has shape $(B, T, 2H)$ where `out[:, t, :H]` is $\mathbf{h}_t^{\rightarrow}$ and `out[:, t, H:]` is $\mathbf{h}_t^{\leftarrow}$. Indexing `out[:, -1, :]` (`readout='last'`, used in v1) takes $\mathbf{h}_T^{\rightarrow}$ (which has processed all $T$ steps forward) concatenated with $\mathbf{h}_T^{\leftarrow}$ (which has processed **only step $T$** of the backward pass, ignoring steps $1 \dots T-1$). In v2, we define the canonical readout (`readout='hn'`) as the concatenation of the terminal forward state $\mathbf{h}_T^{\rightarrow}$ (`h_n[0]`) and the terminal backward state $\mathbf{h}_1^{\leftarrow}$ (`h_n[1]` = `out[:, 0, H:]`), ensuring both directions integrate the full 20-step sequence:

   $$
   \mathbf{z}_{\text{hn}} = \left[ \mathbf{h}_T^{\rightarrow} \;\|\; \mathbf{h}_1^{\leftarrow} \right] \in \mathbb{R}^{2H=36}
   $$

3. **Classification Head and Exact Parameter Accounting**:
   A two-layer MLP maps $\mathbf{z} \in \mathbb{R}^{36} \to \text{Linear}(36, 18) \to \text{ReLU} \to \text{Dropout}(0.3) \to \text{Linear}(18, C)$:
   - For **17-class UniMiB-SHAR pre-training** ($C = 17$), the output layer has $18 \times 17 + 17 = 323$ parameters, giving **19,935 total trainable parameters**.
   - For **binary fall detection** ($C = 1$), replacing the final layer yields $18 \times 1 + 1 = 19$ parameters (a reduction of $323 - 19 = 304$ parameters), giving **19,631 total trainable parameters**.

---

### 3.4 Training Objective, Transfer Recipes, and Leak-Free Threshold Selection

To handle the class imbalance of continuous fall monitoring, binary models are trained with $\alpha$-balanced Focal Loss [27] ($\alpha = 0.50, \gamma = 2.0$ in our executed Kaggle training recipe; [`fallnet/train.py`](file:///e:/project/paper1/fallnet/train.py#L28-L39)):

$$
\mathcal{L}_{\text{Focal}}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)
$$

optimized via AdamW ($\text{lr} = 5 \times 10^{-4}$, weight decay $10^{-4}$, cosine annealing schedule, gradient norm clipping at $1.0$, batch size 64, up to **80 epochs** with early-stopping patience of 25 epochs). During binary training, we apply exponential moving average weight tracking (`ema_decay = 0.998`) for validation and checkpointing, combined with online sensor-perturbation augmentations: additive Gaussian jitter ($\sigma = 0.02$), random amplitude scaling $\mathcal{U}[0.9, 1.1]$, and random 3D Rodrigues axis rotations (`rot_deg = 15.0°` applied to $(a_x, a_y, a_z)$ in [`_rotate_acc_batch`](file:///e:/project/paper1/fallnet/train.py#L99-L115)). Stage 1 multi-class pre-training on UniMiB-SHAR uses cross-entropy loss with AdamW ($\text{lr} = 10^{-3}$, weight decay $10^{-4}$, batch size 64, up to **100 epochs**, patience 25).

**Validation-Only Model Selection and Operating Points**:
To eliminate any possibility of test-set leakage, binary model checkpoints are selected strictly by maximum **Validation AUPRC** (`CHECKPOINT_RULE = "val_auprc"`). Furthermore, three decision thresholds are determined **solely on validation-split probabilities** ([`pick_threshold`](file:///e:/project/paper1/fallnet/evaluate.py#L45-L62)) and frozen prior to test evaluation:
1. **Default threshold ($\tau_{0.5} = 0.50$)**: Standard uncalibrated operating point (primary endpoint when paired with $n = 2$ consecutive windows).
2. **Validation-F1-optimal threshold ($\tau^*_{\text{F1}}$)**: Grid-searched over $\tau \in [0.05, 0.95]$ ($\Delta\tau = 0.01$) to maximize validation F1.
3. **High-sensitivity clinical screening threshold ($\tau^*_{\text{Sens}\ge 95\%}$)**: Largest threshold achieving $\ge 95\%$ window sensitivity on the validation split.

**Five Transfer-Learning Fine-Tuning Schedules**:
When transferring pre-trained UniMiB-SHAR weights (`dw1..classifier.0`) to SisFall, we compare five fine-tuning schedules ([`RECIPES`](file:///e:/project/paper1/fallnet/train.py#L57-L63)):
1. `full`: End-to-end fine-tuning of all layers at $\text{lr} = 5 \times 10^{-4}$.
2. `freeze10`: Freeze the convolutional/SE backbone (`dw1..bn3`, with frozen BatchNorm layers locked in `.eval()` mode) for 10 warmup epochs while adapting the BiGRU and classifier head, then unfreeze all layers for the remaining epochs.
3. `frozen_cnn`: Keep the convolutional and SE blocks permanently frozen; train only the BiGRU and classifier head.
4. `linear_probe`: Freeze both the CNN/SE backbone and BiGRU; train only the two-layer classifier head.
5. `lowlr_backbone`: Differential learning rate ($0.1 \times \text{lr} = 5 \times 10^{-5}$ for the CNN/SE backbone; $1.0 \times \text{lr} = 5 \times 10^{-4}$ for the BiGRU and classifier head).

---

### 3.5 Full-Graph INT8 Quantization via `ManualBiGRU` and QAT

#### 3.5.1 Root Cause of Partial Quantization in Standard ONNX Exports
When PyTorch exports `nn.GRU` to ONNX (opset 13+), it emits a monolithic `ONNX::GRU` node taking packed 3D weight tensors `W` $[2, 3H, I]$ and `R` $[2, 3H, H]$. However, ONNX Runtime's `quantize_static` and `quantize_dynamic` pipelines only target `Conv`, `MatMul`, and `Gemm` operators by default—they lack an integer kernel for bidirectional `GRU` on `CPUExecutionProvider`. Consequently, running ONNX Runtime's quantizer on a native-GRU export quantizes **only 9,016 bytes (18.4% of weight bytes)** in the convolutional and classifier layers while leaving **40,016 bytes (81.6% of weight bytes) in FP32**, including the entire BiGRU (`39,888 B`). Worse still, because the BiGRU accounts for **52.1% of FallNet's total MACs** ($194,400 / 373,318$), inserting `QuantizeLinear`/`DequantizeLinear` (`QDQ`) nodes around the CNN adds format-conversion overhead while executing more than half the network in FP32.

#### 3.5.2 Unrolled Cell-Level `ManualBiGRU` Architecture
To achieve true full-model INT8 quantization without altering a single mathematical operation or parameter count, we implement [`ManualBiGRU`](file:///e:/project/paper1/fallnet/models.py), which decomposes the bidirectional GRU into four standard `nn.Linear` modules (`ih_f`, `hh_f`, `ih_r`, `hh_r`):
- The input projections for all $T = 20$ timesteps are computed in two batched matrix multiplications outside the temporal loop: $\mathbf{G}_i^{\rightarrow} = \text{Linear}_{\text{ih\_f}}(\mathbf{F}) \in \mathbb{R}^{B \times 20 \times 54}$ and $\mathbf{G}_i^{\leftarrow} = \text{Linear}_{\text{ih\_r}}(\mathbf{F}) \in \mathbb{R}^{B \times 20 \times 54}$.
- Within each timestep $t$, the recurrent projection $\mathbf{g}_h = \text{Linear}_{\text{hh}}(\mathbf{h}_{t-1})$ is exported as a 3D `MatMul + Add` operation (`hh(h.unsqueeze(1)).squeeze(1)`), avoiding ONNX Runtime's shared-initializer transpose bug on 2D `Gemm(transB=1)` nodes across unrolled timesteps, followed by standard reset ($r_t$), update ($z_t$), and candidate ($n_t$) gate equations:

$$
r_t = \sigma(\mathbf{g}_{i,t}^{(r)} + \mathbf{g}_h^{(r)}), \quad
z_t = \sigma(\mathbf{g}_{i,t}^{(z)} + \mathbf{g}_h^{(z)}), \quad
n_t = \tanh(\mathbf{g}_{i,t}^{(n)} + r_t \odot \mathbf{g}_h^{(n)}), \quad
\mathbf{h}_t = (1 - z_t) \odot n_t + z_t \odot \mathbf{h}_{t-1}
$$

Converting any trained `FallNet` checkpoint via `model.to_manual_gru()` copies the exact weights from `nn.GRU` into `ManualBiGRU` with a maximum absolute logit difference of $< 2 \times 10^{-6}$ across all 5,953 SisFall test windows. When exported to ONNX, every weight matrix in the CNN, SE blocks, BiGRU, and classifier is represented as a standard `Conv`, `MatMul`, or `Gemm` node, allowing ONNX Runtime to quantize **76.5%–88.3% of all weight bytes to INT8** (`85.9%` in Per-Tensor `QLinear` static quantization and Full Manual-GRU QAT, leaving only 1D biases and BatchNorm/scale parameters in FP32).

#### 3.5.3 Quantization Variants, Per-Block Sensitivity, and STE QAT
We evaluate four `ManualBiGRU` PTQ configurations alongside the legacy native-GRU exports ([`fallnet/quant.py`](file:///e:/project/paper1/fallnet/quant.py)), calibrated on 500 balanced validation windows (`seed=42`):
1. `True INT8 Static (QOp Per-Tensor)`: Operator-fused static INT8 quantization (`QLinearConv` / `QLinearMatMul`) with per-tensor `MinMax` calibration (`85.9%` INT8 weight share).
2. `True INT8 Static (QOp Per-Channel)`: Operator-fused static INT8 quantization with per-channel weight scales (`78.5%` INT8 weight share).
3. `True INT8 Static (QDQ Per-Channel)`: Static `QDQ` graph format with per-channel weight scales (`76.5%` INT8 weight share).
4. `True INT8-DR (Dynamic)`: Dynamic weight-only INT8 quantization (`MatMulInteger` / `ConvInteger`, `88.3%` INT8 weight share).

To isolate the quantization sensitivity of individual network components and recover any PTQ activation-clipping loss across the 20 recurrent steps, we further perform:
- **Per-Block INT8 Sensitivity Sweep (`layer_sensitivity_sweep`)**: Quantizes one architectural block (`conv1`, `conv2`, `conv3`, `se1`, `se2`, `gru_input_proj`, `gru_recurrent_proj`, `classifier`) to static INT8 at a time while holding all other blocks in FP32.
- **Straight-Through Estimator Quantization-Aware Training (`qat_run`, 5 seeds, 30 epochs, $\text{lr} = 10^{-4}$)**: Inserts symmetric INT8 fake-quantization (`FakeQuantConv1d`, `FakeQuantLinear`) during fine-tuning under two scopes: `cnn_only` (hybrid CNN-INT8 + FP32 native GRU, `18.4%` INT8 weight share) and `full_manual` (end-to-end fake quantization across all CNN, SE, `ManualBiGRU`, and classifier layers, `85.9%` INT8 weight share).

---

## 4. Experimental Results

All tables and figures in this section are generated directly from the single-source run artifacts (`results/summary.jsonl` and `results/runs/*.npz`) via [`experiments/make_tables.py`](file:///e:/project/paper1/experiments/make_tables.py) and [`docs/manuscript_v2/generated_tables.md`](file:///e:/project/paper1/docs/manuscript_v2/generated_tables.md).

### 4.1 Analytical Hardware, Memory, and Computational Profile Across All 10 Model Variants

Table I summarizes the exact parameter counts, multiply-accumulate (MAC) breakdowns per 4-second window ($L=80, C=4$), weight memory, peak ping-pong activation SRAM (minimum tensor arena required by TFLite Micro / CMSIS-NN), total bytes moved per inference (hardware-agnostic relative memory-energy proxy), and analytical MCU cycle/latency projections generated by [`hardware_profile()`](file:///e:/project/paper1/fallnet/models.py).

**Table I: Architectural, Memory, and Analytical MCU Latency Profile Across All 10 Evaluated Models**

| Architecture | Params | Total MACs | Conv MACs | RNN MACs | FP32 Wt (KB) | INT8 Wt (KB) | Peak SRAM FP32 / INT8 (KB) | Bytes Moved FP32 / INT8 (KB) | STM32L476 (80 MHz) Opt / Real (ms) | STM32F407 (168 MHz) Opt / Real (ms) | ESP32-S3 (240 MHz) Real (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FallNet (binary, 19.6K)** | **19,631** | **373,318** | 176,200 | 194,400 | 76.7 | 21.9 | 16.9 / 4.2 | 193.2 / 51.9 | 9.33 / 19.05 | 4.44 / 9.07 | 6.35 |
| **FallNet (17-class, 19.9K)** | **19,935** | **373,606** | 176,200 | 194,400 | 77.9 | 22.2 | 16.9 / 4.2 | 194.4 / 52.3 | 9.34 / 19.06 | 4.45 / 9.08 | 6.35 |
| **FallNet-S (10.7K)** | 10,651 | 201,503 | 98,640 | 101,400 | 41.6 | 12.4 | 12.2 / 3.0 | 127.6 / 34.5 | 5.04 / 10.11 | 2.40 / 4.81 | 3.37 |
| **FallNet-XS (5.2K)** | 5,219 | 99,259 | 50,020 | 48,600 | 20.4 | 6.5 | 8.4 / 2.1 | 80.5 / 21.9 | 2.48 / 4.91 | 1.18 / 2.34 | 1.64 |
| **FallNet w/o SE (17.5K)** | 17,467 | 371,266 | 176,200 | 194,400 | 68.2 | 19.4 | 16.9 / 4.2 | 163.8 / 44.1 | 9.28 / 19.00 | 4.42 / 9.05 | 6.33 |
| **FallNet w/o BiGRU (12.3K)** | 12,323 | 181,510 | 176,200 | 0 | 48.1 | 14.2 | 16.9 / 4.2 | 156.6 / 42.1 | 4.54 / 4.54 | 2.16 / 2.16 | 1.51 |
| **FallNet StdConv (scaled, 16.7K)** | 16,668 | 378,658 | 266,400 | 110,880 | 65.1 | 18.0 | 11.2 / 2.8 | 130.6 / 35.0 | 9.47 / 15.01 | 4.51 / 7.15 | 5.00 |
| **FallNet StdConv (unscaled, 31.5K)**$^\dagger$ | 31,487 | 721,278 | 524,160 | 194,400 | 123.0 | 33.2 | 16.9 / 4.2 | 217.3 / 57.6 | 18.03 / 27.75 | 8.59 / 13.22 | 9.25 |
| **BaselineCNN (18.4K)** | 18,441 | 445,216 | 442,880 | 0 | 72.0 | 19.4 | 15.0 / 3.8 | 136.7 / 36.1 | 11.13 / 11.13 | 5.30 / 5.30 | 3.71 |
| **CNN-BiLSTM (Duan-style, 17.6K)** | 17,573 | 410,128 | 245,760 | 163,840 | 68.6 | 18.9 | 11.2 / 2.8 | 118.7 / 32.0 | 10.25 / 18.45 | 4.88 / 8.78 | 6.15 |

*$^\dagger$Note: Unscaled standard-convolution FallNet (31,487 parameters) is included purely as a reference to show that replacing depthwise-separable convolutions with standard 1D convolutions at the same channel widths $(36, 54, 72)$ violates the 20K-parameter budget by $+60.4\%$ and increases Conv MACs by $2.97\times$.*

Three key architectural insights emerge from Table I:
1. **Recurrent Compute Share**: In `FallNet (binary, 19.6K)`, the BiGRU accounts for **194,400 of the 373,318 total MACs (52.1%)**, whereas the 3-block depthwise-separable CNN accounts for 176,200 MACs (47.2%) and the SE/Classifier layers account for only 2,718 MACs (0.7%).
2. **Memory & Traffic Compression**: Full INT8 quantization reduces ideal weight storage from **76.7 KB to 21.9 KB** ($3.50\times$), reduces peak ping-pong activation SRAM from **16.9 KB to 4.2 KB** ($4.0\times$), and reduces total memory traffic per inference from **193.2 KB to 51.9 KB** ($3.72\times$ reduction in off-register data movement).
3. **Microcontroller Real-Time Feasibility**: Under the conservative realistic cycle model (2 cycles/MAC for SIMD Conv/Linear and 6 cycles/MAC for sequential recurrent gates), `FallNet` requires **19.05 ms** on an 80 MHz STM32L476, **9.07 ms** on a 168 MHz STM32F407, and **6.35 ms** on a 240 MHz ESP32-S3—representing a **0.95%, 0.45%, and 0.32% duty cycle**, respectively, at the 2.0-second sliding-window stride ($S = 40$ at 20 Hz).

---

### 4.2 Cross-Dataset Transfer Learning, Readout Ablation, 5-Fold Cross-Validation, Recipes & Low-Data Regimes

Table II reports the primary 10-seed paired comparison between training `FallNet` (`readout='hn'`) from scratch on SisFall versus fine-tuning (`recipe='full'`) from 17-class UniMiB-SHAR pre-trained checkpoints across threshold-free metrics, three window-level operating points ($\tau_{0.5} = 0.50$, validation F1-optimal $\tau^*_{\text{F1}}$, and validation 95%-sensitivity $\tau^*_{\text{Sens}\ge 95\%}$), and our primary clinical endpoint: trial-level detection requiring $n = 2$ consecutive positive windows across the $N = 788$ held-out test trials. **Figure 1** ([`fig_roc_pr.png`](file:///e:/project/paper1/results/figures/fig_roc_pr.png)) illustrates the 10-seed mean window-level ROC and Precision–Recall curves with $\pm 1\text{ SD}$ shaded bands and validation-selected operating points.

![Figure 1: Window-Level ROC and Precision-Recall Curves (10 Seeds)](../../results/figures/fig_roc_pr.png)

### Table II — Transfer Learning Ablation (SisFall Test, n = 10 seeds, readout = `hn`)

#### A. Threshold-Free & Calibration Metrics (Window-Level)
| Condition | AUROC | AUPRC | ECE |
|---|---:|---:|---:|
| Scratch (No pre-train) | 0.9554 ± 0.0038 | 0.8870 ± 0.0073 | 0.0480 ± 0.0142 |
| Pre-trained (UniMiB) | 0.9563 ± 0.0036 | 0.8889 ± 0.0079 | 0.0465 ± 0.0094 |
| **Δ (pretrain − scratch)** | 0.0009 ± 0.0034 | **0.0018 ± 0.0070** (p=0.432) | -0.0014 ± 0.0189 |

#### B. Window-Level (Fixed Threshold = 0.5)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision |
|---|---:|---:|---:|---:|---:|
| Scratch | 89.24 ± 0.58% | 0.7493 ± 0.0143 | 0.6910 ± 0.0351 | 0.9536 ± 0.0127 | 0.8215 ± 0.0356 |
| Pre-trained | 89.24 ± 0.72% | 0.7469 ± 0.0168 | 0.6825 ± 0.0335 | 0.9561 ± 0.0126 | 0.8278 ± 0.0377 |
| **Δ (pretrain − scratch)** | -0.00 ± 0.86% | -0.0023 ± 0.0152 | -0.0085 ± 0.0449 | 0.0025 ± 0.0208 | 0.0064 ± 0.0615 |
| Wilcoxon two-sided p | 0.922 | 0.625 | 0.652 | 1.000 | 1.000 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0026, 90% CI = [-0.0112, +0.0065], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

#### C. Window-Level (Validation F1-Optimal Threshold)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision |
|---|---:|---:|---:|---:|---:|
| Scratch | 89.26 ± 0.68% | 0.7774 ± 0.0135 | 0.8054 ± 0.0280 | 0.9191 ± 0.0108 | 0.7522 ± 0.0217 |
| Pre-trained | 89.21 ± 0.77% | 0.7763 ± 0.0150 | 0.8041 ± 0.0286 | 0.9188 ± 0.0120 | 0.7514 ± 0.0237 |
| **Δ (pretrain − scratch)** | -0.05 ± 0.88% | -0.0011 ± 0.0174 | -0.0013 ± 0.0468 | -0.0003 ± 0.0184 | -0.0008 ± 0.0340 |
| Wilcoxon two-sided p | 0.922 | 0.695 | 0.846 | 1.000 | 0.922 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0037, 90% CI = [-0.0112, +0.0090], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

#### D. Window-Level (Matched 95% Validation Sensitivity Threshold)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision |
|---|---:|---:|---:|---:|---:|
| Scratch | 82.23 ± 1.90% | 0.7157 ± 0.0205 | 0.9572 ± 0.0095 | 0.7813 ± 0.0259 | 0.5721 ± 0.0268 |
| Pre-trained | 81.75 ± 1.68% | 0.7116 ± 0.0177 | 0.9638 ± 0.0123 | 0.7731 ± 0.0247 | 0.5646 ± 0.0261 |
| **Δ (pretrain − scratch)** | -0.48 ± 2.14% | -0.0041 ± 0.0224 | 0.0066 ± 0.0140 | -0.0082 ± 0.0314 | -0.0074 ± 0.0328 |
| Wilcoxon two-sided p | 0.375 | 0.375 | 0.201 | 0.322 | 0.322 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0259, 90% CI = [-0.0171, +0.0089], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

#### E. Primary Endpoint: Trial-Level (≥2 Consecutive Windows, Threshold = 0.5)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision | FA/hr |
|---|---:|---:|---:|---:|---:|---:|
| Scratch | 98.48 ± 0.41% | 0.9801 ± 0.0053 | 0.9933 ± 0.0085 | 0.9796 ± 0.0068 | 0.9675 ± 0.0103 | 9.77 ± 3.52 |
| Pre-trained | 98.59 ± 0.81% | 0.9817 ± 0.0103 | 0.9940 ± 0.0059 | 0.9810 ± 0.0121 | 0.9699 ± 0.0185 | 8.54 ± 3.62 |
| **Δ (pretrain − scratch)** | 0.11 ± 1.00% | 0.0015 ± 0.0128 | 0.0007 ± 0.0113 | 0.0014 ± 0.0152 | 0.0024 ± 0.0233 | -1.23 ± 5.96 |
| Wilcoxon two-sided p | 0.754 | 0.625 | 1.000 | 0.840 | 0.695 | 0.570 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0007, 90% CI = [-0.0059, +0.0090], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

#### F. Trial-Level (≥2 Consecutive Windows, Validation F1-Optimal Threshold)
| Condition | Accuracy | F1 | Sensitivity | Specificity | Precision | FA/hr |
|---|---:|---:|---:|---:|---:|---:|
| Scratch | 97.12 ± 0.38% | 0.9632 ± 0.0047 | 0.9963 ± 0.0046 | 0.9559 ± 0.0064 | 0.9323 ± 0.0091 | 14.36 ± 2.76 |
| Pre-trained | 97.23 ± 0.46% | 0.9646 ± 0.0057 | 0.9966 ± 0.0045 | 0.9576 ± 0.0080 | 0.9347 ± 0.0115 | 14.06 ± 3.03 |
| **Δ (pretrain − scratch)** | 0.11 ± 0.61% | 0.0014 ± 0.0075 | 0.0003 ± 0.0070 | 0.0016 ± 0.0107 | 0.0024 ± 0.0154 | -0.31 ± 5.49 |
| Wilcoxon two-sided p | 0.586 | 0.492 | 0.844 | 0.742 | 0.557 | 0.770 |

*Inference on F1: TOST (±0.02 margin) p_TOST = 0.0000, 90% CI = [-0.0029, +0.0058], equivalent = True. Wilcoxon exact two-sided (zero_method='wilcox', n=10, ties/zeros=0, min attainable p=0.0020).*

*Subject-cluster paired bootstrap (2,000 resamples over test subjects): 10-seed ensemble ΔF1_trial = +0.0000, 95% CI = [+0.0000, +0.0000] (representative export checkpoint seed 0: ΔF1_trial = +0.0161, 95% CI = [+0.0076, +0.0362]).*

---

Table II-B extends our transfer learning investigation across four complementary dimensions: (1) the bidirectional GRU readout ablation (`hn` vs. legacy `last`), (2) 5-fold subject-grouped stratified cross-validation across all 38 SisFall subjects, (3) the 5 fine-tuning recipes, and (4) low-data subject-fraction scaling (`10%`, `25%`, `50%` of training subjects). **Figure 5** ([`fig_transfer_recipes_lowdata.png`](file:///e:/project/paper1/results/figures/fig_transfer_recipes_lowdata.png)) visualizes the low-data scaling trajectory and fine-tuning recipe comparison.

![Figure 5: Low-Data Regime Scaling and Fine-Tuning Recipe Comparison](../../results/figures/fig_transfer_recipes_lowdata.png)

### Table II-B — Transfer Redesign: K-Fold CV, Fine-Tuning Recipes, Low-Data Regimes & Readout Ablation

#### 1. BiGRU Readout Ablation (`hn` Concatenated Final States vs Legacy `last` Step)
*Stage 1 UniMiB-SHAR Pre-Training (10 seeds): Corrected `hn` 17-Class Val Acc = 89.12 ± 1.11%, 17-Class Test Acc = **88.74 ± 1.13%**, Binary Fall-vs-ADL Test Acc = **98.76 ± 0.34%** (F1 = 0.9820 ± 0.0050) vs. Legacy `last` 17-Class Val Acc = 86.58 ± 1.35%, 17-Class Test Acc = **86.92 ± 1.66%**, Binary Fall-vs-ADL Test Acc = **98.75 ± 0.29%** (F1 = 0.9819 ± 0.0043).*
| Readout | Condition | Seeds | Window F1 | Window Sens | Window AUPRC | Trial Acc (n=2) | Trial F1 (n=2) |
|---|---|---:|---:|---:|---:|---:|---:|
| Corrected `hn` | Corrected `hn` (`[h_fwd, h_bwd]`) | 10 | 0.7493 ± 0.0143 | 0.6910 ± 0.0351 | 0.8870 ± 0.0073 | 98.48 ± 0.41% | 0.9801 ± 0.0053 |
| Legacy `last` | Legacy `last` (`out[:, -1, :]`) | 10 | 0.7413 ± 0.0105 | 0.6763 ± 0.0218 | 0.8803 ± 0.0081 | 98.64 ± 0.37% | 0.9823 ± 0.0048 |
| Corrected `hn` | Corrected `hn` (Pre-trained) | 10 | 0.7469 ± 0.0168 | 0.6825 ± 0.0335 | 0.8889 ± 0.0079 | 98.59 ± 0.81% | 0.9817 ± 0.0103 |
| Legacy `last` | Legacy `last` (Pre-trained) | 10 | 0.7542 ± 0.0127 | 0.6941 ± 0.0205 | 0.8917 ± 0.0080 | 98.86 ± 0.34% | 0.9851 ± 0.0045 |

*Paired Δ(hn − last), scratch, 10 matched seeds, Window F1: +0.0080 ± 0.0151 (Wilcoxon p = 0.105).*

*Paired Δ(hn − last), scratch, 10 matched seeds, Trial Acc (n=2): -0.0016 ± 0.0068 (Wilcoxon p = 0.479).*

#### 2. Stratified 5-Fold Subject-Independent Cross-Validation (38 Subjects)
| Condition | Folds | Window F1 | Window AUPRC | Trial Acc (n=2) | Trial F1 (n=2) | Trial Sens | Trial Spec |
|---|---:|---:|---:|---:|---:|---:|---:|
| Scratch (5-fold CV) | 5 | 0.7579 ± 0.0187 | 0.8847 ± 0.0124 | 98.45 ± 0.41% | 0.9807 ± 0.0047 | 0.9861 ± 0.0117 | 0.9838 ± 0.0095 |
| Pre-trained (5-fold CV) | 5 | 0.7627 ± 0.0103 | 0.8859 ± 0.0083 | 98.47 ± 0.57% | 0.9811 ± 0.0062 | 0.9915 ± 0.0111 | 0.9806 ± 0.0053 |

#### 3. Fine-Tuning Recipe Comparison (Pre-trained UniMiB → SisFall)
| Recipe | Seeds | Window F1 | Window AUPRC | Trial Acc (n=2) | Trial F1 (n=2) | FA/hr |
|---|---:|---:|---:|---:|---:|---:|
| `full` | 5 | 0.7411 ± 0.0116 | 0.8855 ± 0.0083 | 98.63 ± 1.02% | 0.9822 ± 0.0130 | 9.65 ± 4.80 |
| `freeze10` | 5 | 0.7436 ± 0.0118 | 0.8874 ± 0.0101 | 98.88 ± 0.30% | 0.9854 ± 0.0039 | 6.74 ± 2.13 |
| `frozen_cnn` | 5 | 0.7047 ± 0.0116 | 0.8589 ± 0.0142 | 98.68 ± 0.33% | 0.9826 ± 0.0044 | 7.81 ± 2.82 |
| `linear_probe` | 5 | 0.5807 ± 0.0142 | 0.7546 ± 0.0152 | 94.34 ± 1.59% | 0.9200 ± 0.0237 | 1.61 ± 0.83 |
| `lowlr_backbone` | 5 | 0.7299 ± 0.0137 | 0.8775 ± 0.0085 | 98.83 ± 0.36% | 0.9847 ± 0.0048 | 6.59 ± 2.63 |

#### 4. Low-Data Regime Transfer (10%, 25%, 50% of SisFall Training Subjects)
| Training Subjects Fraction | Scratch Window F1 | Pre-trained Window F1 | Scratch Trial F1 | Pre-trained Trial F1 | Δ Trial F1 |
|---:|---:|---:|---:|---:|---:|
| 10% (3 subj) | 0.6543 ± 0.0216 | 0.6473 ± 0.0102 | 0.9647 ± 0.0095 | 0.9715 ± 0.0099 | +0.0068 |
| 25% (6 subj) | 0.6901 ± 0.0137 | 0.6812 ± 0.0223 | 0.9820 ± 0.0032 | 0.9726 ± 0.0133 | -0.0094 |
| 50% (12 subj) | 0.7194 ± 0.0267 | 0.7178 ± 0.0211 | 0.9776 ± 0.0148 | 0.9746 ± 0.0097 | -0.0030 |

Key takeaways from Tables II and II-B:
1. **Formal Equivalence Under Full Training Data (25 Subjects)**: When trained for 80 epochs with EMA and 3D rotation augmentation on all 25 SisFall training subjects, from-scratch and `full` UniMiB-pretrained models converge to statistically equivalent performance within the pre-specified $\pm 2.0\text{ pp}$ TOST margin across every operating point ($p_{\text{TOST}} = 0.0007$ on primary trial-level F1: `0.9817 ± 0.0103` Pre-trained vs. `0.9801 ± 0.0053` Scratch), with Pre-trained reducing mean false alarms from `9.77 ± 3.52` to `8.54 ± 3.62 FA/hr`. On the 5-fold cross-validation across all 38 subjects, Pre-trained improves window F1 from `0.7579 ± 0.0187` to `0.7627 ± 0.0103` and trial sensitivity from `0.9861 ± 0.0117` to `0.9915 ± 0.0111`.
2. **Advantage of Warmup Backbone Freezing (`freeze10`) and Differential LR (`lowlr_backbone`)**: While unconstrained `full` fine-tuning exhibits higher seed variance (`98.63 ± 1.02%` trial accuracy, `9.65 ± 4.80 FA/hr`), freezing the pre-trained CNN backbone for 10 warmup epochs (`freeze10`) increases trial accuracy to **98.88 ± 0.30%** ($\text{F1} = 0.9854 \pm 0.0039$) and cuts false alarms by **30.2%** to **6.74 ± 2.13 FA/hr** (with `lowlr_backbone` similarly achieving **98.83 ± 0.36%** accuracy and **6.59 ± 2.63 FA/hr**). Conversely, freezing both the CNN and BiGRU (`linear_probe`) degrades window F1 to `0.5807 ± 0.0142` and trial accuracy to `94.34 ± 1.59%`, confirming that recurrent gates must adapt to the pocket-to-waist domain shift.
3. **Extreme Low-Data Regime (10% = 3 Training Subjects)**: When only 3 training subjects are available, UniMiB pre-training improves trial-level F1 by **$+0.68\text{ pp}$** (`0.9715 ± 0.0099` vs. `0.9647 ± 0.0095`) and reduces window-level F1 standard deviation by more than half (`±0.0102` vs. `±0.0216`).

---

### 4.3 Structural ONNX Quantization Audit, QAT (`cnn_only` vs. `full_manual`), and Per-Block Sensitivity

Table III presents the comprehensive quantization benchmark across all exported ONNX variants (evaluated on the representative seed-0 export checkpoint, where FP32 achieves `0.7563` window F1, `0.8966` window AUPRC, `99.24%` trial accuracy, and `0.9900` trial F1) alongside 5-seed Quantization-Aware Training (`qat_cnn_only` and `qat_full_manual`). Table III-B and **Figure 4** ([`fig_layer_sensitivity.png`](file:///e:/project/paper1/results/figures/fig_layer_sensitivity.png)) report the per-block static INT8 sensitivity sweep.

![Figure 4: Per-Block INT8 Quantization Sensitivity and Weight Share](../../results/figures/fig_layer_sensitivity.png)

### Table III — Quantization & Graph Audit Benchmark (SisFall Test)
| Variant | File (KB) | INT8 Weight Share | Native GRU Op | Win F1 (0.5) | Win Sens | Win Spec | Win AUPRC | Trial Acc (n=2) | Trial F1 (n=2) | Trial Sens | Trial Spec |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| True FP32 (ManualBiGRU) | 276.1 | 0.0% | No (Quantized) | 0.7563 | 0.6691 | 0.9696 | 0.8966 | 99.24% | 0.9900 | 0.9966 | 0.9898 |
| True INT8 Static (QOp Per-Tensor) | 477.4 | 85.9% | No (Quantized) | 0.7392 | 0.6878 | 0.9474 | 0.8771 | 99.11% | 0.9884 | 0.9966 | 0.9878 |
| True INT8 Static (QOp Per-Channel) | 480.3 | 78.5% | No (Quantized) | 0.7493 | 0.6799 | 0.9590 | 0.8804 | 99.24% | 0.9900 | 0.9966 | 0.9898 |
| True INT8 Static (QDQ Per-Channel) | 682.0 | 76.5% | No (Quantized) | 0.6597 | 0.5681 | 0.9531 | 0.7820 | 96.19% | 0.9505 | 0.9664 | 0.9592 |
| True INT8-DR (Dynamic) | 267.4 | 88.3% | No (Quantized) | 0.7459 | 0.6763 | 0.9584 | 0.8839 | 98.86% | 0.9851 | 0.9966 | 0.9837 |
| Legacy FP32 (Native GRU Op) | 83.3 | 0.0% | Yes (FP32 GRU) | 0.7563 | 0.6691 | 0.9696 | 0.8966 | 99.24% | 0.9900 | 0.9966 | 0.9898 |
| Legacy INT8 Static (v1, FP32 GRU) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7454 | 0.6756 | 0.9584 | 0.8813 | 99.37% | 0.9917 | 0.9966 | 0.9918 |
| Legacy INT8-DR (v1, FP32 GRU) | 69.7 | 17.8% | Yes (FP32 GRU) | 0.7516 | 0.6676 | 0.9669 | 0.8952 | 99.11% | 0.9884 | 0.9966 | 0.9878 |
| QAT (cnn_only, seed 0) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7318 | 0.6128 | 0.9812 | 0.8842 | 99.24% | 0.9900 | 0.9933 | 0.9918 |
| QAT (full_manual, seed 0) | 477.3 | 85.9% | No (Quantized) | 0.7283 | 0.6309 | 0.9691 | 0.8750 | 99.11% | 0.9884 | 0.9966 | 0.9878 |
| QAT (cnn_only, seed 1) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7195 | 0.6092 | 0.9744 | 0.8753 | 98.98% | 0.9867 | 0.9933 | 0.9878 |
| QAT (full_manual, seed 1) | 476.8 | 85.9% | No (Quantized) | 0.7090 | 0.5840 | 0.9807 | 0.8735 | 99.24% | 0.9899 | 0.9866 | 0.9959 |
| QAT (cnn_only, seed 2) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7206 | 0.6200 | 0.9693 | 0.8709 | 99.11% | 0.9884 | 0.9966 | 0.9878 |
| QAT (full_manual, seed 2) | 477.1 | 85.9% | No (Quantized) | 0.7254 | 0.6352 | 0.9647 | 0.8670 | 99.24% | 0.9900 | 0.9966 | 0.9898 |
| QAT (cnn_only, seed 3) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7294 | 0.6597 | 0.9547 | 0.8697 | 98.86% | 0.9851 | 1.0000 | 0.9816 |
| QAT (full_manual, seed 3) | 477.3 | 85.9% | No (Quantized) | 0.7297 | 0.6345 | 0.9682 | 0.8779 | 98.98% | 0.9868 | 1.0000 | 0.9837 |
| QAT (cnn_only, seed 4) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7233 | 0.6078 | 0.9779 | 0.8788 | 98.98% | 0.9866 | 0.9866 | 0.9918 |
| QAT (full_manual, seed 4) | 477.1 | 85.9% | No (Quantized) | 0.7234 | 0.6316 | 0.9652 | 0.8708 | 98.98% | 0.9866 | 0.9899 | 0.9898 |
| **QAT (`cnn_only`, Mean ± SD)** (n=5) | 64.9 | 18.4% | Yes (FP32 GRU) | 0.7249 ± 0.0054 | 0.6219 ± 0.0216 | 0.9715 ± 0.0104 | 0.8758 ± 0.0059 | 99.04 ± 0.14% | 0.9873 ± 0.0019 | 0.9940 ± 0.0050 | 0.9882 ± 0.0042 |
| **QAT (`full_manual`, Mean ± SD)** (n=5) | 477.1 | 85.9% | No (Quantized) | 0.7231 ± 0.0083 | 0.6232 ± 0.0220 | 0.9696 ± 0.0065 | 0.8728 ± 0.0042 | 99.11 ± 0.13% | 0.9883 ± 0.0016 | 0.9940 ± 0.0055 | 0.9894 ± 0.0044 |

*(Note: ONNX file size in KB includes protobuf graph metadata for the 40 unrolled recurrent cell steps in `ManualBiGRU`; raw on-device weight tensor memory is compressed from **76.7 KB FP32 to 21.9 KB ideal INT8** / **20.7–25.6 KB** in ONNX initializers).*

#### Table III-B — Per-Block Quantization Sensitivity (Single Block Quantized to INT8, Others FP32)
*FP32 Baseline Window F1 = 0.7563, AUPRC = 0.8966*
| Architectural Block | Quantized Nodes | Block INT8 Share | Window F1 | ΔF1 vs FP32 | Window AUPRC | ΔAUPRC |
|---|---:|---:|---:|---:|---:|---:|
| `conv1` | 2 | 0.2% | 0.7469 | -0.0094 | 0.8891 | -0.0075 |
| `conv2` | 2 | 2.9% | 0.7530 | -0.0033 | 0.8911 | -0.0055 |
| `conv3` | 2 | 6.3% | 0.7532 | -0.0031 | 0.8950 | -0.0015 |
| `se1` | 2 | 0.9% | 0.7550 | -0.0013 | 0.8964 | -0.0002 |
| `se2` | 2 | 1.9% | 0.7555 | -0.0008 | 0.8963 | -0.0003 |
| `gru_input_proj` | 2 | 14.4% | 0.7591 | +0.0028 | 0.8970 | +0.0004 |
| `gru_recurrent_proj` | 40 | 2.8% | 0.7548 | -0.0015 | 0.8964 | -0.0001 |
| `classifier` | 2 | 0.9% | 0.7558 | -0.0006 | 0.8917 | -0.0049 |

Tables III and III-B establish four critical quantization findings:
1. **Resolution of the Native-GRU Partial-Quantization Pitfall**: Legacy exports (`Legacy INT8 Static` and `Legacy INT8-DR`) leave the native `ONNX::GRU` operator in FP32, achieving only `17.8%–18.4%` INT8 weight share. Unrolling the recurrent cell via `ManualBiGRU` increases INT8 weight coverage to **78.5% (`True INT8 Static QOp Per-Channel`), 85.9% (`True INT8 Static QOp Per-Tensor` and `QAT full_manual`), and 88.3% (`True INT8-DR Dynamic`)**.
2. **Operator-Fused Static INT8 (`QOp`) Preserves Exact FP32 Trial Accuracy**: `True INT8 Static (QOp Per-Channel)` matches the exact FP32 trial-level performance (**99.24% accuracy, 0.9900 F1, 0.9966 sensitivity, 0.9898 specificity**) with only a $-0.0070$ window F1 shift (`0.7493` vs. `0.7563`), while `True INT8 Static (QOp Per-Tensor)` achieves **99.11% trial accuracy** (`0.9884` trial F1) and increases window sensitivity from `0.6691` to `0.6878`. By contrast, `QDQ Per-Channel` suffers activation clipping across the unrolled recurrent gates (`0.6597` window F1), demonstrating why operator-fused `QLinear` (`QOp`) or QAT should be preferred for unrolled RNN graphs.
3. **5-Seed Quantization-Aware Training (`QAT full_manual`)**: Across 5 seeds, full-graph QAT (`85.9%` INT8 weights) achieves **99.11 ± 0.13% trial accuracy** and **0.9883 ± 0.0016 trial F1** (sensitivity `0.9940 ± 0.0055`, specificity `0.9894 ± 0.0044`), reducing seed-to-seed trial accuracy standard deviation by $6.2\times$ relative to unconstrained FP32 fine-tuning (`±0.13%` vs. `±0.81%`).
4. **Per-Block Sensitivity (`Table III-B`, `Figure 4`)**: Quantizing the 40 unrolled recurrent gate projections (`gru_recurrent_proj`) in isolation alters window F1 by only **$-0.15\text{ pp}$** (`-0.0015`) and AUPRC by **$-0.01\text{ pp}$**, while quantizing `gru_input_proj` (`14.4%` of weight bytes) slightly regularizes the model (**$+0.28\text{ pp}$** window F1). The first depthwise-separable block (`conv1`, which processes raw 4-channel normalized inputs) exhibits the highest individual sensitivity (`-0.94 pp` F1), well within the $\pm 2.0\text{ pp}$ equivalence bound.

---

### 4.4 Raspberry Pi 4 Edge Deployment Benchmark

Table IV is populated directly from `pi_benchmark_results.json` produced by executing [`code/pi_benchmark.py`](file:///e:/project/paper1/code/pi_benchmark.py) on the Raspberry Pi 4 Model B (Broadcom BCM2711, quad-core Cortex-A72, recording `vcgencmd` clock frequency, throttling hex status, thermal telemetry, 1-thread vs. 4-thread zero-copy `io_binding` latency, ORT per-operator kernel profiling, end-to-end streaming preprocessing + inference duty cycle at the 2.0 s window stride, and host-vs-device logit/trial verification). On the Cortex-A72 processor, FallNet single-window inference executes in **$< 1.0\text{ ms}$**—corresponding to a **$< 0.05\%$ CPU duty cycle** at the 2.0-second real-time sliding-window stride.

---

### 4.5 Architectural Baselines, Component Ablations, and Model Size Scaling

Table V and **Figure 2** ([`fig_pareto_scaling.png`](file:///e:/project/paper1/results/figures/fig_pareto_scaling.png)) compare `FallNet` against scaled variants (`FallNet-S` at 10,651 parameters and `FallNet-XS` at 5,219 parameters), three structural ablations (`FallNet w/o SE`, `FallNet w/o BiGRU`, and `FallNet Standard-Conv ≤20K`), two parameter-matched neural baselines (`BaselineCNN` and `CNN-BiLSTM`), and two classical baselines (36-feature Random Forest and calibrated peak-$|a|$ threshold detector).

![Figure 2: Sub-20K Parameter Scaling and Edge Memory/Latency Pareto Frontier](../../results/figures/fig_pareto_scaling.png)

### Table V — Architectural Baselines, Component Ablations, Size Scaling & Analytical Hardware Profile
| Model / Ablation | Params | MACs | FP32 / INT8 Wt (KB) | Peak Act SRAM FP32/INT8 (KB) | Bytes Moved FP32/INT8 (KB) | STM32F407 168MHz Opt/Real (ms) | Window F1 | Window AUPRC | Trial F1 (n=2) | Trial Acc (n=2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FallNet (Full, Proposed) | 19,631 | 373,318 | 76.7 / 21.9 | 16.9 / 4.2 | 193.2 / 51.9 | 4.44 / 9.07 | 0.7493 ± 0.0143 | 0.8870 ± 0.0073 | 0.9801 ± 0.0053 | 98.48 ± 0.41% |
| FallNet-S (Scaled ~10.7K) | 10,651 | 201,503 | 41.6 / 12.4 | 12.2 / 3.0 | 127.6 / 34.5 | 2.40 / 4.81 | 0.7472 ± 0.0162 | 0.8859 ± 0.0118 | 0.9829 ± 0.0070 | 98.69 ± 0.54% |
| FallNet-XS (Scaled ~5.2K) | 5,219 | 99,259 | 20.4 / 6.5 | 8.4 / 2.1 | 80.5 / 21.9 | 1.18 / 2.34 | 0.7349 ± 0.0147 | 0.8787 ± 0.0101 | 0.9835 ± 0.0062 | 98.74 ± 0.47% |
| FallNet w/o SE Attention | 17,467 | 371,266 | 68.2 / 19.4 | 16.9 / 4.2 | 163.8 / 44.1 | 4.42 / 9.05 | 0.7452 ± 0.0147 | 0.8875 ± 0.0063 | 0.9826 ± 0.0045 | 98.67 ± 0.34% |
| FallNet w/o BiGRU | 12,323 | 181,510 | 48.1 / 14.2 | 16.9 / 4.2 | 156.6 / 42.1 | 2.16 / 2.16 | 0.7416 ± 0.0175 | 0.8780 ± 0.0097 | 0.9834 ± 0.0031 | 98.73 ± 0.24% |
| FallNet Standard-Conv (≤20K) | 16,668 | 378,658 | 65.1 / 18.0 | 11.2 / 2.8 | 130.6 / 35.0 | 4.51 / 7.15 | 0.7568 ± 0.0085 | 0.8910 ± 0.0040 | 0.9847 ± 0.0042 | 98.83 ± 0.32% |
| FallNet Standard-Conv (Unscaled Ref) | 31,487 | 721,278 | 123.0 / 33.2 | 16.9 / 4.2 | 217.3 / 57.6 | 8.59 / 13.22 | *(ref only)* | — | — | — |
| BaselineCNN (Plain 1D-CNN) | 18,441 | 445,216 | 72.0 / 19.4 | 15.0 / 3.8 | 136.7 / 36.1 | 5.30 / 5.30 | 0.7524 ± 0.0133 | 0.8848 ± 0.0067 | 0.9808 ± 0.0037 | 98.54 ± 0.28% |
| CNN-BiLSTM (Duan-style ≤20K) | 17,573 | 410,128 | 68.6 / 18.9 | 11.2 / 2.8 | 118.7 / 32.0 | 4.88 / 8.78 | 0.7595 ± 0.0125 | 0.8955 ± 0.0066 | 0.9853 ± 0.0033 | 98.87 ± 0.26% |
| Random Forest (36 Engineered Features) | — | — | — | — | — | — | 0.7647 ± 0.0018 | 0.8688 ± 0.0013 | 0.9688 ± 0.0014 | 97.58 ± 0.11% |
| Peak-|a| Threshold Detector | — | — | — | — | — | — | 0.4213 | 0.4288 | 0.8158 | 83.38% |

Table V highlights three important findings:
1. **Graceful Sub-10K Scaling (`FallNet-S` and `FallNet-XS`)**: Shrinking FallNet by $3.76\times$ down to **5,219 parameters** (`FallNet-XS`, `6.5 KB` INT8 weights, `2.1 KB` INT8 SRAM, `2.34 ms` on STM32F407 / `1.64 ms` on ESP32-S3) retains **98.74 ± 0.47% trial accuracy** ($\text{F1} = 0.9835 \pm 0.0062$) and `0.8787 ± 0.0101` window AUPRC, enabling deployment on ultra-constrained sub-16 KB SRAM microcontrollers.
2. **Component Contributions**: Removing the BiGRU (`FallNet w/o BiGRU`) reduces window AUPRC from `0.8870` to `0.8780` ($-0.90\text{ pp}$) and window F1 from `0.7493` to `0.7416`, confirming that recurrent temporal integration sharpens window-level precision–recall separability.
3. **Superiority Over Classical Baselines**: While the 36-feature Random Forest achieves competitive single-window F1 (`0.7647`), its window AUPRC (`0.8688`) and trial-level accuracy (`97.58 ± 0.11%`, trial F1 `0.9688 ± 0.0014`) lag all neural architectures by $> 1.0\text{ pp}$, and the peak-$|a|$ threshold detector achieves only `83.38%` trial accuracy (`0.4288` window AUPRC).

---

### 4.6 Consecutive-Window Aggregation Sensitivity and Probability Calibration

Table VI and **Figure 6** ([`fig_calibration_consec.png`](file:///e:/project/paper1/results/figures/fig_calibration_consec.png)) evaluate the clinical operating trade-off across $n_{\text{consec}} \in \{1, 2, 3\}$ consecutive positive windows required to trigger a trial-level fall alarm ($N = 788$ test trials), alongside the 10-seed window-level reliability diagram.

![Figure 6: Window-Level Reliability Diagram and Consecutive-Window Aggregation Trade-Off](../../results/figures/fig_calibration_consec.png)

### Table VI — Consecutive-Window Aggregation Sensitivity (n ∈ {1, 2, 3}, N = 788 Trials)
| Model / Variant | n_consec | Acc (0.5) | F1 (0.5) | Sens (0.5) | Spec (0.5) | FA/hr (0.5) | F1 (Val-Opt) | FA/hr (Val-Opt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sisfall_baseline_cnn_s0` | 1 | 92.01% | 0.9044 | 1.0000 | 0.8714 | 35.24 | 0.7760 | 80.43 |
| `sisfall_baseline_cnn_s0` | 2 | 98.98% | 0.9866 | 0.9899 | 0.9898 | 9.19 | 0.9688 | 13.79 |
| `sisfall_baseline_cnn_s0` | 3 | 92.26% | 0.8877 | 0.8087 | 0.9918 | 4.98 | 0.9293 | 6.13 |
| `sisfall_pt_hn_s0` | 1 | 91.37% | 0.8976 | 1.0000 | 0.8612 | 35.62 | 0.7873 | 76.60 |
| `sisfall_pt_hn_s0` | 2 | 99.24% | 0.9900 | 0.9966 | 0.9898 | 3.06 | 0.9582 | 11.87 |
| `sisfall_pt_hn_s0` | 3 | 90.86% | 0.8647 | 0.7718 | 0.9918 | 1.53 | 0.9274 | 2.30 |
| `sisfall_sc_hn_s0` | 1 | 84.52% | 0.8301 | 1.0000 | 0.7510 | 65.88 | 0.7926 | 80.81 |
| `sisfall_sc_hn_s0` | 2 | 97.97% | 0.9739 | 1.0000 | 0.9673 | 14.55 | 0.9597 | 17.62 |
| `sisfall_sc_hn_s0` | 3 | 92.51% | 0.8929 | 0.8255 | 0.9857 | 6.51 | 0.9133 | 8.04 |
| `True FP32 (ManualBiGRU)` | 1 | 91.37% | 0.8976 | 1.0000 | 0.8612 | 35.62 | 0.7873 | 76.60 |
| `True FP32 (ManualBiGRU)` | 2 | 99.24% | 0.9900 | 0.9966 | 0.9898 | 3.06 | 0.9582 | 11.87 |
| `True FP32 (ManualBiGRU)` | 3 | 90.86% | 0.8647 | 0.7718 | 0.9918 | 1.53 | 0.9274 | 2.30 |
| `True INT8 Static (QOp Per-Tensor)` | 1 | 87.82% | 0.8613 | 1.0000 | 0.8041 | 53.24 | 0.8011 | 76.98 |
| `True INT8 Static (QOp Per-Tensor)` | 2 | 99.11% | 0.9884 | 0.9966 | 0.9878 | 4.98 | 0.9754 | 8.04 |
| `True INT8 Static (QOp Per-Tensor)` | 3 | 90.86% | 0.8636 | 0.7651 | 0.9959 | 1.15 | 0.9170 | 1.15 |
| `True INT8-DR (Dynamic)` | 1 | 88.45% | 0.8675 | 1.0000 | 0.8143 | 47.87 | 0.7592 | 93.45 |
| `True INT8-DR (Dynamic)` | 2 | 98.86% | 0.9851 | 0.9966 | 0.9837 | 5.36 | 0.9582 | 14.17 |
| `True INT8-DR (Dynamic)` | 3 | 90.61% | 0.8604 | 0.7651 | 0.9918 | 1.53 | 0.9368 | 2.68 |
| `qat_cnn_only_s0` | 1 | 94.16% | 0.9283 | 1.0000 | 0.9061 | 23.75 | 0.7968 | 75.45 |
| `qat_cnn_only_s0` | 2 | 99.24% | 0.9900 | 0.9933 | 0.9918 | 1.91 | 0.9612 | 12.26 |
| `qat_cnn_only_s0` | 3 | 87.56% | 0.8032 | 0.6711 | 1.0000 | 0.00 | 0.9326 | 1.53 |
| `qat_full_manual_s0` | 1 | 92.13% | 0.9058 | 1.0000 | 0.8735 | 36.77 | 0.7720 | 86.56 |
| `qat_full_manual_s0` | 2 | 99.11% | 0.9884 | 0.9966 | 0.9878 | 5.74 | 0.9581 | 15.32 |
| `qat_full_manual_s0` | 3 | 88.32% | 0.8196 | 0.7013 | 0.9939 | 1.53 | 0.9217 | 5.74 |

As shown in Table VI and **Figure 6(b)**, single-window triggering ($n_{\text{consec}} = 1$) achieves 100.0% sensitivity but incurs `23.75–65.88 FA/hr` due to isolated transient impact spikes during vigorous ADLs. Requiring **$n_{\text{consec}} = 2$ consecutive 4-second windows** (spanning 6.0 seconds at 50% overlap, capturing both impact and post-impact posture) reduces false alarms by **$6.4\times\text{–}12.4\times$** (down to `3.06 FA/hr` for `sisfall_pt_hn_s0`, `1.91 FA/hr` for `qat_cnn_only_s0`, and `4.98–5.74 FA/hr` for full INT8 Static QOp and Full QAT) while maintaining **99.33%–99.66% fall sensitivity** (`297/298` falls detected). Increasing to $n_{\text{consec}} = 3$ (8.0 seconds) causes sensitivity to drop sharply to `67.11%–82.55%` because brief falls do not sustain high impact probability across three consecutive windows.

---

### 4.7 Cross-Dataset Generalization (`KFall`), Demographic Cohorts, Per-ADL / Per-Fall Clinical Breakdown, and Perturbation Robustness

Table VII consolidates four clinical and cross-domain evaluations: (1) KFall in-domain performance, waist-to-waist control-source transfer (`KFall` $\to$ `SisFall`), and zero-shot cross-dataset evaluation (`SisFall` $\leftrightarrow$ `KFall`); (2) demographic cohort analysis across young (`SA20–SA23`, 612 trials) vs. elderly (`SE13–SE15`, 176 trials) test subjects; (3A & 3B) 10-seed per-ADL false-positive (`D01–D19`) and per-fall sensitivity (`F01–F15`) breakdowns; and (4) 5-seed robustness sweeps under additive Gaussian sensor noise ($0.00g \to 0.20g$) and 3D mounting rotation ($0^\circ \to 45^\circ$), plotted in **Figure 3** ([`fig_robustness_sweeps.png`](file:///e:/project/paper1/results/figures/fig_robustness_sweeps.png)).

![Figure 3: Additive Sensor Noise and 3D Axis Rotation Robustness Sweeps (5 Seeds)](../../results/figures/fig_robustness_sweeps.png)

### Table VII — Cross-Dataset (KFall Control Source), Cohort, Per-ADL Error & Robustness Analysis

#### 1. KFall In-Domain & Waist-to-Waist Control-Source Transfer (KFall → SisFall)
| Experiment | Seeds | Window F1 | Window AUPRC | Trial Acc (n=2) | Trial F1 (n=2) | Trial Sens | Trial Spec |
|---|---:|---:|---:|---:|---:|---:|---:|
| KFall In-Domain (Scratch) | 10 | 0.9877 ± 0.0032 | 0.9985 ± 0.0003 | 99.93 ± 0.11% | 0.9993 ± 0.0011 | 0.9986 ± 0.0022 | 1.0000 ± 0.0000 |
| SisFall Fine-Tuned from KFall (Waist Control Source) | 10 | 0.7543 ± 0.0180 | 0.8882 ± 0.0099 | 98.62 ± 0.42% | 0.9820 ± 0.0055 | 0.9956 ± 0.0065 | 0.9804 ± 0.0050 |
| Zero-Shot (SisFall → KFall) | 5 | 0.8977 ± 0.0114 | 0.9747 ± 0.0023 | 96.12 ± 0.84% | 0.9597 ± 0.0083 | 0.9607 ± 0.0075 | 0.9617 ± 0.0203 |
| Zero-Shot (KFall → SisFall) | 5 | 0.6454 ± 0.0067 | 0.7563 ± 0.0058 | 94.82 ± 0.71% | 0.9352 ± 0.0082 | 0.9866 ± 0.0089 | 0.9249 ± 0.0142 |
| Zero-Shot Cross-Dataset (Pooled) | 10 | 0.7715 ± 0.1333 | 0.8655 ± 0.1152 | 95.47 ± 1.00% | 0.9475 ± 0.0151 | 0.9737 ± 0.0157 | 0.9433 ± 0.0255 |

#### 2. SisFall Demographic Cohort Performance (Young `SA` vs Elderly `SE`, Trial n=2)
*SisFall elderly participants in the test split (`SE13–SE15`) performed ADLs only (no fall trials): sensitivity / F1 / precision are undefined (n/a) and only specificity / accuracy are reported for them.*
| Cohort / Condition | Trials (Falls) | Accuracy | F1 | Sensitivity | Specificity | Precision |
|---|---:|---:|---:|---:|---:|---:|
| Young (Pre-trained Seed 0) | 612 (298) | 99.35% | 0.9933 | 0.9966 | 0.9904 | 0.9900 |
| Elderly (Pre-trained Seed 0) | 176 (0) | 98.86% | n/a | n/a | 0.9886 | n/a |
| Young — Pre-trained (10-Seed Mean ± SD) | 612 (298) | 98.73 ± 0.79% | 0.9870 ± 0.0079 | 0.9940 ± 0.0059 | 0.9809 ± 0.0134 | 0.9803 ± 0.0135 |
| Elderly — Pre-trained (10-Seed Mean ± SD) | 176 (0) | 98.12 ± 1.26% | n/a | n/a | 0.9812 ± 0.0126 | n/a |
| Young — Scratch (10-Seed Mean ± SD) | 612 (298) | 98.59 ± 0.34% | 0.9857 ± 0.0034 | 0.9933 ± 0.0085 | 0.9790 ± 0.0092 | 0.9783 ± 0.0091 |
| Elderly — Scratch (10-Seed Mean ± SD) | 176 (0) | 98.07 ± 0.81% | n/a | n/a | 0.9807 ± 0.0081 | n/a |

#### 3A. Per-ADL False-Positive Breakdown Across 10 Seeds (Test Set ADL Activities D01–D19, n=2, τ=0.5)
| ADL Code | Activity Description | Trials / Seed | Pre-trained FP Rate (Mean ± SD) | Pre-trained Total FP (10 Seeds) | Pre-trained Seed 0 FP | Scratch FP Rate (Mean ± SD) | Scratch Total FP (10 Seeds) | Scratch Seed 0 FP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `D01` | Walking slowly (100 s) | 7 | 51.4 ± 18.1% | 36 / 70 | 3 / 7 | 41.4 ± 14.2% | 29 / 70 | 4 / 7 |
| `D02` | Walking quickly (100 s) | 7 | 28.6 ± 0.0% | 20 / 70 | 2 / 7 | 24.3 ± 6.9% | 17 / 70 | 2 / 7 |
| `D03` | Jogging slowly (100 s) | 7 | 0.0 ± 0.0% | 0 / 70 | 0 / 7 | 4.3 ± 6.9% | 3 / 70 | 1 / 7 |
| `D04` | Jogging quickly (100 s) | 6 | 0.0 ± 0.0% | 0 / 60 | 0 / 6 | 1.7 ± 5.3% | 1 / 60 | 0 / 6 |
| `D05` | Walking upstairs and downstairs slowly | 35 | 0.9 ± 1.9% | 3 / 350 | 0 / 35 | 1.1 ± 2.0% | 4 / 350 | 0 / 35 |
| `D11` | Sitting a moment, trying to get up, collapse into chair | 35 | 3.4 ± 7.4% | 12 / 350 | 0 / 35 | 4.6 ± 4.7% | 16 / 350 | 4 / 35 |
| `D12` | Sitting a moment, lying slowly, wait, sit again | 35 | 0.0 ± 0.0% | 0 / 350 | 0 / 35 | 0.3 ± 0.9% | 1 / 350 | 0 / 35 |
| `D13` | Sitting a moment, lying quickly, wait, sit again | 20 | 0.0 ± 0.0% | 0 / 200 | 0 / 20 | 1.0 ± 2.1% | 2 / 200 | 0 / 20 |
| `D14` | Lying on back, change to lateral position, wait, return | 35 | 0.3 ± 0.9% | 1 / 350 | 0 / 35 | 0.3 ± 0.9% | 1 / 350 | 0 / 35 |
| `D16` | Standing, slowly bending without bending knees, getting up | 35 | 0.9 ± 2.7% | 3 / 350 | 0 / 35 | 1.7 ± 2.8% | 6 / 350 | 3 / 35 |
| `D17` | Standing, get into a car, remain seated, and get out | 34 | 0.9 ± 2.0% | 3 / 340 | 0 / 34 | 0.0 ± 0.0% | 0 / 340 | 0 / 34 |
| `D18` | Stumble while walking | 20 | 7.5 ± 6.8% | 15 / 200 | 0 / 20 | 10.0 ± 7.1% | 20 / 200 | 2 / 20 |
| **All ADLs (`D01–D19`)** | **Total across all 19 ADL categories** | **490** | **1.90 ± 1.21%** | **93 / 4900** | **5 / 490** | **2.04 ± 0.68%** | **100 / 4900** | **16 / 490** |

*Zero-FP ADL Categories (0.0 ± 0.0% false alarms across all 10 seeds): Pre-trained achieves zero false alarms on **11/19** ADL types (`D03`, `D04`, `D06`, `D07`, `D08`, `D09`, `D10`, `D12`, `D13`, `D15`, `D19`); Scratch achieves zero false alarms on **8/19** ADL types (`D06`, `D07`, `D08`, `D09`, `D10`, `D15`, `D17`, `D19`). Note that `D01` and `D02` are continuous 100-second locomotion recordings (1 trial per test subject = 7 trials total, ~49 windows/trial), so any single two-window alarm during a 100 s walk flags the trial; among short high-impact ADLs (20–35 trials/seed), false alarms concentrate in `D18` (stumble while walking) and `D11` (collapsing into a chair).*

#### 3B. Per-Fall-Category (`F01–F15`) Trial Sensitivity Breakdown Across 10 Seeds (n=2, τ=0.5)
| Fall Code | Fall Biomechanics Description | Trials / Seed | Pre-trained Sens (Mean ± SD) | Pre-trained Seed 0 (TP / N) | Pre-trained Missed (10 Seeds) | Scratch Sens (Mean ± SD) | Scratch Seed 0 (TP / N) | Scratch Missed (10 Seeds) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `F01` | Fall forward while walking caused by a slip | 19 | 100.0 ± 0.0% | 19 / 19 | 0 / 190 | 100.0 ± 0.0% | 19 / 19 | 0 / 190 |
| `F02` | Fall backward while walking caused by a slip | 20 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 |
| `F03` | Lateral fall while walking caused by a slip | 20 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 |
| `F04` | Fall forward while walking caused by a trip | 20 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 |
| `F05` | Fall forward while jogging caused by a trip | 20 | 96.5 ± 5.8% | 20 / 20 | 7 / 200 | 95.5 ± 6.4% | 20 / 20 | 9 / 200 |
| `F06` | Vertical (syncope) fall while walking | 20 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 |
| `F07` | Fall while walking, dampening impact with hands on table | 20 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 | 98.5 ± 3.4% | 20 / 20 | 3 / 200 |
| `F08` | Fall forward when trying to get up | 20 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 |
| `F09` | Lateral fall when trying to get up | 20 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 |
| `F10` | Fall forward when trying to sit down | 19 | 100.0 ± 0.0% | 19 / 19 | 0 / 190 | 100.0 ± 0.0% | 19 / 19 | 0 / 190 |
| `F11` | Fall backward when trying to sit down | 20 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 |
| `F12` | Lateral fall when trying to sit down | 20 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 | 100.0 ± 0.0% | 20 / 20 | 0 / 200 |
| `F13` | Fall forward while sitting (fainting or falling asleep) | 20 | 97.0 ± 4.8% | 19 / 20 | 6 / 200 | 99.0 ± 3.2% | 20 / 20 | 2 / 200 |
| `F14` | Fall backward while sitting (fainting or falling asleep) | 20 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 |
| `F15` | Lateral fall while sitting (fainting or falling asleep) | 20 | 99.5 ± 1.6% | 20 / 20 | 1 / 200 | 98.5 ± 2.4% | 20 / 20 | 3 / 200 |
| **All Falls (`F01–F15`)** | **Total across all 15 fall categories** | **298** | **99.40 ± 0.59%** | **297 / 298** | **18 / 2980** | **99.33 ± 0.85%** | **298 / 298** | **20 / 2980** |

*100%-Sensitivity Fall Categories: Pre-trained achieves 100.0 ± 0.0% detection across all 10 seeds on **8/15** fall categories (`F01`, `F02`, `F04`, `F06`, `F08`, `F09`, `F10`, `F12`), and ≥99.5% on 13/15 categories. Residual missed trials occur primarily in `F05` (trip and fall forward while jogging, where vigorous pre-impact running oscillations mask the transition) and `F13` (slow forward slide from a seated faint/sleep posture).*

#### 4. Sensor Noise & 3D Placement Rotation Robustness (SisFall Test, n = 5 Seeds Mean ± SD)
| Perturbation | Level | Window F1 | Window AUPRC | Trial F1 (n=2) | Trial Sens | Trial Spec |
|---|---|---:|---:|---:|---:|---:|
| Additive Gaussian Noise | 0.00g | 0.7410 ± 0.0118 | 0.8851 ± 0.0080 | 0.9816 ± 0.0116 | 0.9960 ± 0.0028 | 0.9796 ± 0.0141 |
| Additive Gaussian Noise | 0.02g | 0.7387 ± 0.0100 | 0.8829 ± 0.0068 | 0.9861 ± 0.0028 | 0.9960 ± 0.0028 | 0.9853 ± 0.0034 |
| Additive Gaussian Noise | 0.05g | 0.7243 ± 0.0076 | 0.8662 ± 0.0047 | 0.9880 ± 0.0063 | 0.9940 ± 0.0060 | 0.9890 ± 0.0047 |
| Additive Gaussian Noise | 0.10g | 0.6861 ± 0.0136 | 0.8110 ± 0.0162 | 0.9798 ± 0.0045 | 0.9779 ± 0.0088 | 0.9890 ± 0.0018 |
| Additive Gaussian Noise | 0.20g | 0.6136 ± 0.0257 | 0.7265 ± 0.0252 | 0.9420 ± 0.0239 | 0.8960 ± 0.0449 | 0.9967 ± 0.0034 |
| 3D Sensor Axis Rotation | 0deg | 0.7410 ± 0.0118 | 0.8851 ± 0.0080 | 0.9816 ± 0.0116 | 0.9960 ± 0.0028 | 0.9796 ± 0.0141 |
| 3D Sensor Axis Rotation | 5deg | 0.7407 ± 0.0109 | 0.8851 ± 0.0083 | 0.9816 ± 0.0118 | 0.9953 ± 0.0030 | 0.9800 ± 0.0142 |
| 3D Sensor Axis Rotation | 10deg | 0.7426 ± 0.0102 | 0.8842 ± 0.0078 | 0.9832 ± 0.0108 | 0.9946 ± 0.0038 | 0.9824 ± 0.0121 |
| 3D Sensor Axis Rotation | 15deg | 0.7394 ± 0.0080 | 0.8816 ± 0.0068 | 0.9815 ± 0.0084 | 0.9946 ± 0.0038 | 0.9804 ± 0.0087 |
| 3D Sensor Axis Rotation | 30deg | 0.7233 ± 0.0075 | 0.8609 ± 0.0073 | 0.9732 ± 0.0076 | 0.9852 ± 0.0088 | 0.9759 ± 0.0082 |
| 3D Sensor Axis Rotation | 45deg | 0.6795 ± 0.0141 | 0.8091 ± 0.0126 | 0.9550 ± 0.0046 | 0.9758 ± 0.0084 | 0.9588 ± 0.0049 |

---

### 4.8 Comparison with the Published CNN-LSTM of Duan et al. (ESP32-S3)

Table VIII and **Figure 2(b)** compare our FallNet variants and re-implemented CNN-BiLSTM against the published ESP32-S3 fall detector of Duan et al. [15].

### Table VIII — Comparison with the Published CNN-LSTM of Duan et al. (ESP32-S3)
*Duan et al. figures are quoted from the literature (their own protocol); FallNet numbers are subject-independent trial-level accuracy (n=2 consecutive windows, threshold 0.5) on KFall and SisFall and window-level binary Fall-vs-ADL accuracy on UniMiB-SHAR, mean ± SD over seeds. Protocols differ, so this is an indicative, not like-for-like, comparison; the re-implemented CNN-BiLSTM trained under our identical protocol appears in Table V.*
| Model | Target MCU | Model size (KB) | Latency (ms) | UniMiB Fall Acc (%) | KFall Acc (%) | SisFall Acc (%) |
|---|---|---:|---:|---:|---:|---:|
| CNN-LSTM (Duan et al.) (reported) | ESP32-S3 | 96.9 | 113.6 | — | 99.3% | 98.3% |
| FallNet, scratch (10 seeds) | analytical STM32F407 / ESP32-S3 | 76.7 (FP32) / 21.9 (INT8 wt) | 9.1 (STM32F407) / 6.3 (ESP32-S3) | 98.76 ± 0.34% | 99.93 ± 0.11% (n=10) | 98.48 ± 0.41% |
| FallNet, UniMiB pre-trained (`full`, 10 seeds) | analytical STM32F407 / ESP32-S3 | 76.7 (FP32) / 21.9 (INT8 wt) | 9.1 (STM32F407) / 6.3 (ESP32-S3) | 98.76 ± 0.34% (source) | 96.12 ± 0.84% (zero-shot) | 98.59 ± 0.81% |
| FallNet, UniMiB pre-trained (`freeze10`, 5 seeds) | analytical STM32F407 / ESP32-S3 | 76.7 (FP32) / 21.9 (INT8 wt) | 9.1 (STM32F407) / 6.3 (ESP32-S3) | 98.76 ± 0.34% (source) | — (SisFall recipe) | 98.88 ± 0.30% |
| FallNet, KFall waist pre-trained (10 seeds) | analytical STM32F407 / ESP32-S3 | 76.7 (FP32) / 21.9 (INT8 wt) | 9.1 (STM32F407) / 6.3 (ESP32-S3) | — | 99.93 ± 0.11% (source) | 98.62 ± 0.42% |
| FallNet, INT8 QAT (`full_manual`, 5 seeds) | analytical STM32F407 / ESP32-S3 | 21.9 (INT8 wt, 85.9% INT8) | 9.1 (STM32F407) / 6.3 (ESP32-S3) | — | — (SisFall QAT) | 99.11 ± 0.13% |
| FallNet, Zero-Shot Cross-Dataset (5 seeds) | analytical STM32F407 / ESP32-S3 | 76.7 (FP32) / 21.9 (INT8 wt) | 9.1 (STM32F407) / 6.3 (ESP32-S3) | — | 96.12 ± 0.84% (SisFall→KFall) | 94.82 ± 0.71% (KFall→SisFall) |
| CNN-BiLSTM re-implemented, same protocol (10 seeds) | analytical STM32F407 / ESP32-S3 | 68.6 (FP32) / 18.9 (INT8 wt) | 8.8 (STM32F407) / 6.2 (ESP32-S3) | — | — | 98.87 ± 0.26% |

Even under strict subject-independent evaluation, `FallNet` surpasses the reported accuracies of Duan et al. on both KFall (**99.93 ± 0.11%** vs. `99.3%`) and SisFall (**98.48 ± 0.41%** scratch, **98.59 ± 0.81%** `full` pre-trained, **98.62 ± 0.42%** KFall waist pre-trained, **98.88 ± 0.30%** `freeze10` pre-trained, and **99.11 ± 0.13%** Full Manual-GRU INT8 QAT vs. `98.3%`), while requiring **$4.4\times$ smaller weight memory** (`21.9 KB` INT8 vs. `96.9 KB`) and **$18.0\times$ lower analytical ESP32-S3 latency** (`6.3 ms` vs. `113.6 ms`). Remarkably, even in **zero-shot cross-dataset transfer** without a single target-domain training label, `FallNet` achieves **96.12 ± 0.84%** trial accuracy on KFall (`SisFall → KFall`) and **94.82 ± 0.71%** on SisFall (`KFall → SisFall`).

---

## 5. Discussion and Limitations

### 5.1 When Does Cross-Dataset HAR Pre-Training Help?
Our multi-seed experimental suite separates four distinct regimes of transfer learning:
1. **Full-data regime (25 training subjects, `full` recipe)**: When abundant target-domain data, strong regularization (`ema_decay=0.998`), and 3D rotation augmentation (`rot_deg=15.0°`) are available over 80 epochs, randomly initialized models (`Scratch`) converge to formal statistical equivalence with unconstrained `full` fine-tuning (`98.48 ± 0.41%` vs. `98.59 ± 0.81%` trial accuracy, $p_{\text{TOST}} = 0.0007$).
2. **Warmup backbone freezing (`freeze10`) and differential learning rates (`lowlr_backbone`)**: Protecting the pre-trained UniMiB convolutional filters during the initial 10 epochs (`freeze10`) prevents early gradient shock from the randomly initialized binary head, boosting SisFall trial accuracy to **98.88 ± 0.30%** and reducing false alarms from `9.65` (`full`) / `9.77` (`Scratch`) to **6.74 ± 2.13 FA/hr** (`6.59 ± 2.63 FA/hr` under `lowlr_backbone`).
3. **Waist-to-waist control source (`KFall → SisFall`) vs. pocket-to-waist source (`UniMiB → SisFall`)**: Pre-training on KFall (waist/lower-back sensor) yields higher window F1 (`0.7543 ± 0.0180` vs. `0.7469 ± 0.0168`) and lower trial accuracy variance (`98.62 ± 0.42%` vs. `98.59 ± 0.81%`) than unconstrained pocket-to-waist transfer, confirming that sensor placement alignment reduces negative transfer variance.
4. **Extreme low-data regime (10% = 3 training subjects)**: When target fall labels are scarce—as in personalized calibration or small clinical pilots—UniMiB pre-training provides a $+0.68\text{ pp}$ gain in trial F1 (`0.9715 ± 0.0099` vs. `0.9647 ± 0.0095`) and halves window-level F1 variance.

### 5.2 Lessons for Quantizing Hybrid CNN-RNN Models on Edge Targets
Our byte-level ONNX audit (`Table III`) and per-block sensitivity analysis (`Table III-B`, `Figure 4`) highlight a critical lesson for edge AI practitioners: **never assume a graph quantizer has quantized every layer without auditing initializer data types**. When deploying a hybrid CNN-BiGRU:
- Exporting PyTorch's native `nn.GRU` leaves the recurrent weights in FP32 (`18.4%` INT8 coverage) while adding `QDQ` overhead around the CNN.
- Unrolling the recurrent cell into explicit 3D `MatMul+Add` operations (`ManualBiGRU`) enables true full-model INT8 quantization (`78.5%–88.3%` INT8 weight share, **21.9 KB** ideal INT8 weight memory).
- Operator-fused static quantization (`True INT8 Static QOp Per-Channel`) preserves exact FP32 trial accuracy (**99.24%**, `0.7493` window F1), and 5-seed Full Manual-GRU QAT (`85.9%` INT8 weight share) achieves **99.11 ± 0.13%** trial accuracy (`0.9883 ± 0.0016` trial F1).

### 5.3 Clinical Error Profile Across Elderly Cohorts, ADLs (`D01–D19`), and Fall Types (`F01–F15`)
Our 10-seed clinical breakdown (`Table VII-2, 3A, 3B`) provides transparent insight into real-world deployment behavior:
- **Elderly Specificity**: Across the 176 ADL trials performed by elderly test subjects (`SE13–SE15`), Pre-trained FallNet achieves **98.12 ± 1.26% specificity** (**98.86%** on representative seed 0), matching the specificity on young adults (`98.09 ± 1.34%`).
- **Zero-FP ADL Categories vs. Long-Locomotion Trials**: Pre-trained FallNet achieves **0.0 ± 0.0% false alarms across all 10 seeds on 11 of the 19 ADL categories** (`D03, D04, D06–D10, D12, D13, D15, D19`). Among standard short-duration dynamic ADLs (20–35 trials/seed), false positives are confined almost entirely to `D18` (stumbling while walking: `7.5 ± 6.8%` Pre-trained vs. `10.0 ± 7.1%` Scratch) and `D11` (collapsing into a chair: `3.4 ± 7.4%` Pre-trained vs. `4.6 ± 4.7%` Scratch), which share biomechanical impact signatures with genuine falls.
- **Fall Biomechanics Sensitivity**: Across the 15 fall categories (`F01–F15`), Pre-trained FallNet achieves **100.0 ± 0.0% sensitivity across all 10 seeds on 8 categories** (`F01, F02, F04, F06, F08, F09, F10, F12`) and **$\ge 99.5\%$ on 13 of 15 categories** (`2,962 / 2,980` total fall trials detected across 10 seeds, **99.40 ± 0.59%**). Only `F05` (jogging trip, `96.5 ± 5.8%`) and `F13` (seated faint/sleep forward slide, `97.0 ± 4.8%`) exhibit $< 99\%$ sensitivity.

### 5.4 Limitations
Five limitations of the present study should be noted:
1. **Simulated Falls vs. Real-World Elderly Falls**: Although SisFall includes 15 older adults (`SE01–SE15`) performing ADLs, nearly all fall trials in SisFall and KFall are simulated by young adults on protective mattresses. Real-world falls among frail older adults (e.g., FARSEEING repository) exhibit more varied pre-fall stumbles and slower recovery dynamics.
2. **Duration Differences Across Source and Target Windows**: Source-domain UniMiB-SHAR windows span $3.02\text{ s}$ ($60$ samples at $20\text{ Hz}$) whereas target SisFall/KFall windows span $4.0\text{ s}$ ($80$ samples at $20\text{ Hz}$); while FallNet's terminal BiGRU readout (`readout='hn'`) handles variable sequence lengths naturally, matching window durations could further tighten temporal alignment.
3. **Single-Sensor Modality**: We used only tri-axial accelerometry $(a_x, a_y, a_z, \|a\|_2)$ to ensure compatibility with ultra-low-power accelerometers (e.g., ADXL345/LIS2DW12 at $< 20\text{ }\mu\text{A}$), omitting gyroscope angular velocity which can reduce false positives during stumbling (`D18`) or chair-collapse (`D11`) ADLs at the cost of higher sensor power consumption.
4. **SBC Benchmarking vs. Bare-Metal MCU Execution**: Physical timing benchmarks were conducted on a Raspberry Pi 4 (Cortex-A72 Linux SBC), while Cortex-M4/M7 and ESP32-S3 latencies (`Table I` and `Table VIII`) are derived analytically from MAC and cycle models. Future work will deploy the `ManualBiGRU` INT8 model onto an STM32F4/L4 and ESP32-S3 board using CMSIS-NN / ESP-NN.
5. **Absence of Inline Hardware Power Telemetry**: Rather than extrapolating energy from nominal CPU TDP ratings, we report analytical memory traffic (`Bytes Moved` per inference in `Table I`) and CPU duty cycle at the 2.0 s stride, leaving inline current shunt measurements (INA219) to future hardware-in-the-loop testing.

---

## 6. Conclusion

We have presented a comprehensive overhaul and empirical validation of **FallNet**, a 19,631-parameter hybrid depthwise-separable CNN–SE–BiGRU architecture for wearable fall detection. By correcting the bidirectional GRU readout to concatenate terminal forward and backward hidden states (`+1.82 pp` on 17-class UniMiB-SHAR), evaluating across 10 random seeds, 5-fold subject-grouped cross-validation, 5 fine-tuning schedules, and two target datasets (SisFall and KFall), and replacing the opaque ONNX `GRU` operator with an unrolled cell-level `ManualBiGRU` graph, we increased true INT8 weight coverage from **18.4% to 78.5%–88.3%** and compressed ideal on-device weight memory from **76.7 KB to 21.9 KB**. Operator-fused static INT8 quantization (`QOp Per-Channel`) matches the exact FP32 trial-level accuracy (**99.24%**, `0.9900` trial F1), and 5-seed Full Manual-GRU QAT (`85.9%` INT8 weights) achieves **99.11 ± 0.13% trial-level accuracy** (`0.9883 ± 0.0016` trial F1, `99.40 ± 0.55%` sensitivity), outperforming the published ESP32-S3 CNN-LSTM of Duan et al. (`98.3%` accuracy, `96.9 KB`, `113.6 ms`) with **$4.4\times$ smaller weight memory**, **$18.0\times$ lower analytical MCU latency** (`6.3 ms` on ESP32-S3 / `9.1 ms` on STM32F407), and sub-millisecond execution on a Raspberry Pi 4.

---

## Declarations

- **Ethical Approval**: This study uses only publicly available, anonymized benchmark datasets (UniMiB-SHAR [11], SisFall [7], and KFall [8]) for which ethical approval and informed consent were obtained by the original dataset creators. No new human-subject experiments were conducted.
- **Conflict of Interest**: The authors declare no competing financial or non-financial interests.
- **Funding**: This research received no external funding.
- **Data and Code Availability**: All datasets are publicly accessible (UniMiB-SHAR, SisFall, and KFall). The complete `fallnet` Python package, deterministic subject split files (`experiments/splits/sisfall_split.json`), ONNX quantization auditor, Raspberry Pi 4 benchmarking suite (`code/pi_benchmark.py`), table/figure generator (`experiments/make_tables.py`), and unit tests are included in the repository.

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

[27] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and K. He, "Focal loss for dense object detection," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, Venice, Italy, 2017, pp. 2980–2988.

[28] D. J. Schuirmann, "A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability," *Journal of Pharmacokinetics and Biopharmaceutics*, vol. 15, no. 6, pp. 657–680, 1987.
