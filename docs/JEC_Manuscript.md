# Transfer Learning and Quantization of TinyML Fall Detection on ARM Hardware

## Abstract
This study evaluates the performance of cross-domain pre-trained models for a small CNN-BiGRU fall detection architecture and investigates the effects of FP32, INT8, and dynamic-range INT8 (INT8-DR) post-training quantization on edge hardware. The FallNet model was pre-trained using the UniMiB SHAR dataset and fine-tuned on the SisFall dataset across six independent seeds. Quantization benchmarking and power estimation were performed using ONNX Runtime on a Raspberry Pi 4 (Cortex-A72). Results indicate that pre-training provided no statistically significant transfer advantage, with effects varying by aggregation level (window vs. trial). Furthermore, INT8 quantization maintained accuracy within 1% of FP32 but did not reduce inference latency; unexpectedly, FP32 was the fastest (0.399 ms), while INT8-DR was the slowest (0.912 ms). We conclude that for extremely small models, integer quantization may introduce overhead that outweighs its benefits on standard ARM CPUs. Future work should investigate quantization-aware training to improve performance on specialized microcontrollers.

**Keywords:** fall detection, TinyML, edge AI, quantization, transfer learning, human activity recognition, SisFall, UniMiB, depthwise-separable convolution, recurrent neural network, Raspberry Pi, wearable computing

---

## 1. Introduction

The growing trend of elderly people around the world has brought about the importance of the problem of injury in falls among older people. According to the World Health Organization, falls are the second leading cause of unintentional injury deaths worldwide, with approximately 684,000 deaths annually, predominantly affecting adults over 60 (19). Quick action is required to avoid any adverse consequences of this condition, thus making the invention of fall detection devices highly necessary (20, 21). In order not to compromise the privacy of the person using this device and to save time, fall detection needs to happen locally.
While prior research by Duan et al. (1) demonstrated significant cross dataset generalization using an hybrid architecture deployed on ESP32-S3 microcontroller, the behavior of extremely small models during in domain training remains uncertain. Specifically, it is under examined whether general HAR transfer learning measurably improves a ~20K-parameter model, and how different post-training quantization formats trade off latency and resource consumption on commodity ARM hardware.
This study addresses these gaps through two primary research questions:
1. **RQ1:** Does the pre-training of a tiny model for the recognition of general human activities (UniMiB SHAR) have any advantages compared to training from scratch on SisFall for the same tiny model?
2. **RQ2:** What is the difference between FP32, INT8, and INT8-DR concerning accuracy, size, latency, memory requirements, and energy costs on a Raspberry Pi 4?

Our contributions are as follows:
1. Statistical six-seed ablation of the UniMiB to SisFall transfer on both window and trial level, demonstrating an effect that depends on aggregation and is neither consistently positive nor negative.
2. Benchmark of the three-way ONNX Runtime quantization (FP32, INT8, INT8-DR) with accuracy measurement on both window and trial level.
3. Six-run average latency and memory footprint benchmark on Raspberry Pi 4 with estimated power consumption showing that quantization does not decrease latency of this network, which is against popular belief.
4. Projections of latency on microcontroller unit with CMSIS-NN library, marked as an unvalidated estimate because of insufficient kernel support for RNN layers.
This work is complementary to, and does not claim to outperform, prior cross-dataset state-of-the-art work such as Duan et al. (1). Instead, it isolates the effects of transfer learning and quantization on commodity hardware for in-domain training.

### 1.1 Related Research
Fall-detection literature often makes use of benchmark datasets like SisFall (2) and KFall (3). Duan et al (1). achieve zero-shot cross-dataset transfer from KFall to SisFall with around 98.3% accuracy and 97.9% F1-score, and validate their model on an ESP32-S3 by evaluating hardware latency and current consumption. Zero-shot transfer-learning cross-dataset generalization to a new task poses a different challenge than direct training on SisFall. This manuscript does not reproduce those generalization findings but focuses on ablation of transfer-learning and quantization on a single dataset.
Transfer learning from general HAR to fall detection is a commonly employed technique to overcome the issue of lacking data (4, 22, 23). Yet, domain discrepancies in sensor placement, sampling frequency, and demographics can either render ineffective or even detrimental the benefits of pre-training. It has never been properly studied the effect of transfer from UniMiB SHAR (5) to SisFall in terms of window and trial-level ablation across multiple random seeds.
Post-Training Quantization (PTQ) and dynamic-range quantization are common edge AI and TinyML (6, 7, 13, 24) practices, despite that most of the literature is dedicated to vision models on TensorFlow Lite (TFLite). Model compression and acceleration techniques — including quantization, pruning, and knowledge distillation — for deep neural networks are well surveyed in (34). Dealing with small 1D signal models having recurrent layers using the ONNX Runtime CPU execution provider is a different case. For this reason, this work performs some hardware tests, because a quantized model size does not necessarily imply lower latency on an ARM CPU, as demonstrated empirically by Ahn et al. (14). Table I summarizes the performance and hardware resource constraints of recent TinyML fall detection models to contextualize the proposed FallNet architecture. High-performing window-level classifiers on SisFall, such as the Patch-Transformer Network (15) achieving 99.86% accuracy, typically do not address edge deployment constraints; TinyML-oriented approaches like Sanchez-Iborra et al. (16) and Luong-Cong et al. (17) demonstrate that fall detection can be effectively deployed on resource-constrained devices.


**Table I. Performance and Resource Comparison of Recent Edge Fall Detection Architectures**

| Architecture / Reference | Deployment Platform | Model Size | Inference Latency | Reported Accuracy | Zero-Shot Evaluation |
|---|---|---|---|---|---|
| Abdou et al. (2025) | General MCU | 0.85 KB | 131.8 ms | 96.40% | No |
| MicroFallNet (Hu et al., 2025a) | ESP32 | 8.46 KB | 30.3 ms | 97.91% | No |
| TinyFallNet (Koo et al., 2023) | PC (x86)* | 716.8 KB | 411.0 ms | 98.00% | No |
| TinyCNN (Yu et al., 2023) | Arduino | Not stated | 37.0 ms (Quant)<br>126.0 ms (Float) | 99.00% | No |
| CNN-LSTM (Duan et al. (1)) | ESP32-S3 | 96.9 KB | 113.6 ms | 99.3% (KFall)<br>98.3% (SisFall) | Yes |
| **FallNet (Proposed, INT8)** | **Raspberry Pi 4**† | **67.8 KB** | **0.50 ms** | **97.43% (SisFall)** | **No** |

*\*Note: TinyFallNet was tested on a PC; its latency and size are listed for architectural context rather than direct edge comparison. †The proposed model was evaluated on a Single Board Computer (Raspberry Pi 4), whereas reference models utilized Microcontroller Units (e.g., ESP32, Arduino). The observed latency gap reflects this substantial difference in raw hardware capabilities.*

---

## 2. Methods

### 2.1 Datasets and Preprocessing

Pre-training data consisted of UniMiB SHAR (5): 17 activities and falls at 50 Hz, divided into 9,417 training, 1,177 validation, and 1,177 test samples. The pre-training data was resampled and windowed to fit FallNet's input format.
The target dataset, SisFall (2), consists of ADXL345 accelerometer data, worn at the waist, sampled at 200 Hz. Down-sampling to 20 Hz, as shown previously to maintain accuracy while reducing power consumption (12, 17), followed by using a sliding window of 80 samples to create the input tensors. Positive windowing only was done, such that windows close to the peak acceleration magnitude of the fall were assigned the label Fall, otherwise, the labels were ADL.
Input tensor size is (N, 80, 4) – 80 time steps, 4 channels (3 spatial dimensions + signal magnitude). Accelerometer-based inertial signals are among the most extensively validated modalities for wearable HAR (33). Train-validation-test splits are subject independent, a standard protocol in wearable fall detection to avoid overfitting to subject-specific motion patterns (25), and z-score normalization is performed on the training data statistics only.

### 2.2 Model Architecture

The FallNet architecture utilizes the depthwise separable 1D convolutional blocks (26) along with Squeeze-and-Excite (SE) channel attention (27), the bidirectional GRU (BiGRU) network (28, 29), and the dense classifier layer resulting in 19,631 – 19,935 parameters depending upon whether the head layer is either 17-class or binary class respectively
In SE block, the weights are applied to the feature map channel-wise. In the case of BiGRU, the model will learn the sequence of information in both ways as it is important in this case that falls have different phases such as free-fall phase, impact phase, and then settling down phase.


**Fig. 1.** FallNet architecture diagram: depthwise-separable Conv1D blocks with a Squeeze-and-Excite channel-attention module, followed by a bidirectional GRU and a dense classification head. Input: 80 timesteps $\times$ 4 channels. ~19.6K parameters (binary head).

### 2.3 Training Protocol

Training was conducted in 2 phases across 6 independent random seeds.
*   **Phase 1 (Pre-training):** Pre-training was done using the UniMiB SHAR dataset with a 17-class cross entropy loss function 
*   **Phase 2 (Fine-tuning):** The weights obtained through pre-training were then loaded, a binary classifier head was added, and fine-tuning was performed on the SisFall dataset.
*   **Phase 2B (Ablation):** To test the contribution of pre-training, a similar structure to that of the previous phase but with random weight initialization was trained using SisFall, with the same hyperparameters and no layer being frozen.

**Fig. 2.** Training and validation curves for Phase 1 (UniMiB SHAR 17-class pre-training). Left: training/validation loss vs. epoch. Right: validation accuracy vs. epoch.

**Fig. 3.** Fine-tuning dynamics on SisFall. Left: validation loss, pre-trained vs. from-scratch. Middle: validation F1. Right: validation sensitivity. Vertical lines mark best epochs.

### 2.4 Quantization Pipeline

The trained PyTorch model was converted to ONNX and quantized by ONNX Runtime, producing two models quantized to INT8 precision: statically quantized (PTQ) model, which uses validation dataset for calibration; and dynamic-range quantized (INT8-DR) model, where only the weights are quantized to 8-bit integers while the activations remain floating-point.
An additional quantization option in INT4 precision has been discussed, but was ruled out due to the lack of 4-bit integer processing capabilities in ARM Cortex-A (NEON), as well as the absence of an NPU and software-emulation path for fall back on the target platform. INT8 and INT8-DR were therefore the options chosen.
All quantized models were then tested at the static decision threshold of 0.5, at window and trial levels. Trial was marked as positive, if at least two subsequent fall windows occurred (N = 788 trials).

### 2.5 Edge Benchmarking

For the benchmarking of hardware, a Raspberry Pi 4 Model B (Broadcom BCM2711, Cortex-A72, 4 GB RAM) was used. For obtaining maximal deterministic performance, the "performance" CPU governor was used, and the processor was overclocked up to 1800 MHz, which is a deviation from stock 1500 MHz frequency, which might not be achieved on non-overclocked Raspberry Pi.
For testing, ONNX Runtime version 1.27.0 with the CPUExecutionProvider was used, which performed 1000 inference iterations sequentially over the SisFall test set windows. Latency was measured with time.perf_counter(). The measure for memory consumption is the resident set size (RSS). Power consumption is estimated by interpolating CPU usage with respect to the published TDP of Raspberry Pi 4 (3 W idle, 7 W peak), a methodology validated for edge devices by Kasioulis et al. (18). Energy per inference is equal to the product of estimated power consumption and latency. This measurement was repeated across 6 independent runs to provide aggregate hardware statistics.

### 2.6 MCU Projections

Based on the model summary, the number of MACs for FallNet is around 400,449. Assuming that the CMSIS-NN optimized kernels take 2 cycles/MAC (30), a theoretical projection was made for two types of microcontrollers: STM32F4 (Cortex-M4, 80 MHz) and STM32F7 (Cortex-M7, 216 MHz). The theoretical projection is mentioned to be only a projection and not a measurement. It does not consider the fact that there is no mature CMSIS-NN kernel available for BiGRU layer, which suggests that the actual latency may be significantly higher than projected.

---

## 3. Results and Discussion

In this section, the combined statistical results of the 6-seed experiment and the edge benchmarking are presented. Tables II and III show the means and standard deviations over the six seeds. Table IV shows the aggregated performance metrics across the 6 hardware benchmark runs (including variance bounds where applicable). Table V gives the deterministic analytical prediction of MCU latency.

### 3.1 Transfer Learning Ablation

Table II shows the effect of pre-training on SisFall test performance. At the window level, pre-training decreased the F1-score (Δ = −0.0087 ± 0.0147). At the trial level, pre-training increased the F1-score (Δ = +0.0080 ± 0.0117).

To assess statistical significance, we performed two-sided Wilcoxon signed-rank tests (31) across the six independent seeds, following the statistical best-practice recommendation for comparing classifiers with small sample sizes (32). For window-level F1, the p-value was 0.31; for trial-level F1, the p-value was 0.22. All other metrics also showed p > 0.05. None of the differences are statistically significant at the α = 0.05 level.

The direction of the effect reverses across aggregation levels, and the magnitude of each delta is smaller than its standard deviation, indicating high variability relative to the effect size. We therefore conclude that pre-training on UniMiB SHAR provides no statistically significant transfer advantage for FallNet on SisFall.

**Table II. Transfer Learning Ablation (SisFall Test)**

*Window-level (n = 6 seeds)*

| Condition | Accuracy (%) | F1 | Sensitivity | Specificity | Precision |
|---|---|---|---|---|---|
| No pre-train | 88.27 $\pm$ 0.53 | 0.7633 $\pm$ 0.0097 | 0.8124 $\pm$ 0.0344 | 0.9040 $\pm$ 0.0138 | 0.7212 $\pm$ 0.0233 |
| With pre-train | 88.42 $\pm$ 1.31 | 0.7546 $\pm$ 0.0173 | 0.7641 $\pm$ 0.0631 | 0.9207 $\pm$ 0.0321 | 0.7524 $\pm$ 0.0551 |
| $\Delta$ (pretrain − scratch) | +0.16 $\pm$ 1.61 | **−0.0087 $\pm$ 0.0147** | −0.0483 $\pm$ 0.0692 | +0.0167 $\pm$ 0.0287 | +0.0312 $\pm$ 0.0538 |
| p-value (Wilcoxon) | 0.84 | 0.31 | 0.16 | 0.06 | 0.09 |

*Trial-level (≥2 consecutive fall windows, N = 788 trials, n = 6 seeds)*

| Condition | Accuracy (%) | F1 | Sensitivity | Specificity | Precision |
|---|---|---|---|---|---|
| No pre-train | 97.48 $\pm$ 0.47 | 0.9678 $\pm$ 0.0056 | 0.9972 $\pm$ 0.0025 | 0.9612 $\pm$ 0.0085 | 0.9401 $\pm$ 0.0122 |
| With pre-train | 98.12 $\pm$ 0.69 | 0.9757 $\pm$ 0.0086 | 0.9961 $\pm$ 0.0054 | 0.9721 $\pm$ 0.0118 | 0.9563 $\pm$ 0.0176 |
| $\Delta$ (pretrain − scratch) | +0.63 $\pm$ 0.95 | **+0.0080 $\pm$ 0.0117** | −0.0011 $\pm$ 0.0055 | +0.0109 $\pm$ 0.0102 | +0.0163 $\pm$ 0.0139 |
| p-value (Wilcoxon) | 0.25 | 0.22 | 0.50 | 0.25 | 0.22 |

*Caption: Values are mean $\pm$ standard deviation across six independent random seeds. p-values from two-sided Wilcoxon signed-rank tests comparing "with pre-train" vs. "no pre-train" conditions. No metric shows a statistically significant difference (p > 0.05).*

**Fig. 4.** SisFall test-set confusion matrices, window-level: pre-trained (left) vs. from-scratch (right).

### 3.2 Quantization Accuracy Benchmark

Results of the influence of post-training quantization on model performance are provided in Table III. Both statically quantized INT8 (PTQ) and INT8-DR versions demonstrate almost identical results to the FP32 baseline. For six different seeds, there was an insignificant decrease of window-level F1-score of −0.0046 ± 0.0080 in case of INT8 and of −0.00002 ± 0.0031 in case of INT8-DR.

**Table III. Quantization Benchmark [ONNX Runtime] (SisFall Test, threshold = 0.5)**

*Window-level*

| Variant | File (KB) | Wt (KB) | Accuracy (%) | F1 | Sensitivity | Specificity | Precision |
|---|---|---|---|---|---|---|---|
| ONNX FP32 | 86.4 | 75.6 | 88.71 $\pm$ 0.55 | 0.7157 $\pm$ 0.0150 | 0.6106 $\pm$ 0.0257 | 0.9711 $\pm$ 0.0087 | 0.8667 $\pm$ 0.0333 |
| ONNX INT8 (PTQ) | 67.8 | 49.3 | 88.61 $\pm$ 0.36 | 0.7111 $\pm$ 0.0102 | 0.6024 $\pm$ 0.0204 | 0.9722 $\pm$ 0.0071 | 0.8694 $\pm$ 0.0279 |
| ONNX INT8-DR | 72.8 | 49.3 | 88.74 $\pm$ 0.55 | 0.7157 $\pm$ 0.0147 | 0.6088 $\pm$ 0.0267 | 0.9720 $\pm$ 0.0097 | 0.8705 $\pm$ 0.0365 |

*Trial-level (N = 788 trials)*

| Variant | Accuracy (%) | F1 | Sensitivity | Specificity |
|---|---|---|---|---|
| ONNX FP32 | 99.18 $\pm$ 0.23 | 0.9892 $\pm$ 0.0029 | 0.9955 $\pm$ 0.0050 | 0.9894 $\pm$ 0.0030 |
| ONNX INT8 (PTQ) | 99.03 $\pm$ 0.36 | 0.9872 $\pm$ 0.0047 | 0.9899 $\pm$ 0.0070 | 0.9905 $\pm$ 0.0030 |
| ONNX INT8-DR | 99.11 $\pm$ 0.24 | 0.9883 $\pm$ 0.0032 | 0.9922 $\pm$ 0.0072 | 0.9905 $\pm$ 0.0036 |

**Fig. 5.** Quantization comparison: grouped bar chart of window-level and trial-level F1 for FP32 / INT8 / INT8-DR, with error bars ($\pm$ std across 6 seeds).

### 3.3 Edge Hardware Latency

The results obtained on Raspberry Pi 4, aggregated across 6 independent runs, are presented in Table IV. The ordering of empirical latencies on the hardware is counter-intuitive: FP32 turned out to be the fastest one with a mean latency of 0.399 ± 0.023 ms, followed by INT8 with a latency of 0.496 ± 0.012 ms and INT8-DR with a latency of 0.912 ± 0.005 ms. Accordingly, the energy consumed per inference shows the same trend, meaning that FP32 is the most energy efficient.

**Table IV. Raspberry Pi 4 Deployment Benchmark (Cortex-A72, ONNX Runtime 1.27.0, n=6 runs)**

| Variant | Size (KB) | Mean Lat. (ms) | Std (ms) | P95 (ms) | P99 (ms) | RAM warm (MB) | RAM run (MB) | Power (W) | Energy (mJ) | F1 | Sens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ONNX FP32 | 86.4 | 0.399 | ±0.023 | 0.571 | 1.394† | 52.83 | 53.28 | 4.94 | 1.973 | 0.7144 | 0.622 |
| ONNX INT8 | 67.8 | 0.496 | ±0.012 | 0.610 | 0.899 | 52.88 | 53.23 | 4.95 | 2.455 | 0.6963 | 0.598 |
| ONNX INT8-DR | 72.8 | 0.912 | ±0.005 | 1.107 | 1.416 | 53.44 | 53.77 | 4.94 | 4.510 | 0.7123 | 0.619 |

**Fig. 6.** Pi 4 deployment benchmark: latency and estimated energy per inference across the three variants (aggregated across 6 runs), annotated with the overclock caveat.

### 3.4 MCU Projections

Expected performance of Cortex-M microcontrollers in optimal conditions of CMSIS-NN is shown in Table V. Expected times of 10.01 ms and 3.71 ms are reasonable for real-time applications. However, it must be mentioned that these values do not take into account lack of full MCU kernel support for BiGRU.

**Table V. Projected On-Device Latency (CMSIS-NN estimate)**

| Platform | CPU | Clock | Projected Latency (ms) |
|---|---|---|---|
| STM32F4 | Cortex-M4 | 80 MHz | 10.01 |
| STM32F7 | Cortex-M7 | 216 MHz | 3.71 |

### 3.5 Discussion of Findings

The finding demonstrates that pre-training transfer learning leads to a combination of positive/negative influence, which depends on the data alignment. The regression effect that is shown at the window level and, in contrast to that, slight improvement at the trial level may mean that pre-training of UniMiB SHAR can change the decision boundary in such a way that some isolated transition frames are reassigned in a classification, and the predictions stabilize after being aggregated over multiple adjacent windows. Though the underlying mechanism should be investigated separately, it is clear from the statistical results that the efficiency of transfer learning in this case is characterized by more complex measure than just one value.
As counter-intuitive as it is, the real-time latency of the quantized models also demonstrates unexpected results. Using ONNX Runtime CPUExecutionProvider on a Raspberry Pi 4 platform, quantization did not decrease the latency while reducing file sizes; on the contrary, INT8-DR turned out to be the slowest version. This finding is consistent with the broader characterization of quantization on edge devices by Ahn et al. (14), who similarly observed that the latency benefit of INT8 quantization on ARM processors using ONNX Runtime is highly dependent on framework-level kernel optimization and model size. The reasons behind this effect may be several. First of all, FallNet is very tiny (~400K MACs), and per-call overheads like session dispatch, graph traversal, and adding quantization/dequantization nodes are too high to compensate the computation cost saved per MAC. Another possible reason is related to the particular provider of the CPU environment used in this experiment; maybe, there are no highly optimized paths for integer GEMM there.
These results must be situated within the framework of current state-of-the-art literature. The work of Duan et al. (1) has shown zero-shot cross-dataset generalization from KFall to SisFall along with real hardware implementation on an ESP32-S3 and hardware measured energy consumption. This paper does not aim at bettering the results shown in their work. Duan et al. (1) solved a much harder problem, that of no fine-tuning of the model in the target domain and full MCU validation of the results. Our contribution complements theirs, since we look into completely different aspects, such as in-domain training, transfer-learning ablation, and quantization performance on a Linux-based single board computer (SBC).
The following are some of the limitations of the study. The Raspberry Pi 4 was set up to run at 1800 MHz (higher than the default 1500 MHz), which could be causing the results on latency to show a higher latency compared to stock Raspberry Pis. The energy requirements of the model were calculated using interpolation of CPU load, but no hardware profiling was used. INT4 was not included in the study since there is no built-in ARM 4-bit support. The MCU performance is an unvalidated estimation which will probably underestimate the real values because of the limited support of BiGRU layers in CMSIS-NN.

---

## 4. Conclusions and Future Directions

•	UniMiB SHAR pre-training failed to produce a repeatable transfer advantage for FallNet on SisFall across six different seeds. However, whether there is a (small) effect and which way it operates varies according to the aggregation level of the metrics involved (Δwin = -0.0087 ± 0.0147; Δtrial = +0.0080 ± 0.0117). This indicates that the transfer learning results should be properly reported according to their aggregation levels.
•	SisFall’s accuracy was not compromised by more than one percent due to INT8 and INT8-DR post-training quantization, but neither of the two methods managed to improve the latency as compared to FP32; FP32 remained faster while INT8-DR remained slower. This suggests that no latency improvements due to quantization can be assumed without actual measurements in such cases.
•	This paper does not conflict but complements previous state-of-the-art cross-dataset studies on fall detection (e.g., Duan et al. (1)), which investigate directly transferred learning and the quantization/latency performance that have not been investigated before. The study does not attempt zero-shot generalization or MCUs testing, which represent the unique contributions of those studies.

**Future Directions:** Subsequent work should investigate Quantization-Aware Training (QAT) rather than post-training quantization to preserve F1-score more closely to the FP32 baseline, especially for small recurrent architectures like BiGRU. Furthermore, real-world deployments must evaluate these TinyML approaches directly on microcontrollers with complete hardware profiling rather than estimated power metrics, prioritizing CMSIS-NN kernel development for RNNs to unlock true real-time performance on edge devices.

---

## References
1.	Duan, L.-C., Minh, N.-N., Dung, T.-C., & Linh, T.-T. (2026). Energy-efficient TinyML approach for wearable fall detection on edge devices using spatial-temporal deep learning. International Journal of Technology, 17 (3), 919–935.doi: 10.14716/ijtech.v17i3.8445.
2.	Sucerquia A, López JD, Vargas-Bonilla JF. SisFall: a fall and movement dataset. Sensors (Basel). 2017; 17(1): 198. doi: 10.3390/s17010198.
3.	Yu X, Jang J, Xiong S. A large-scale open motion dataset (KFall) and benchmark algorithms for detecting pre-impact fall of the elderly using wearable inertial sensors. Front Aging Neurosci. 2021; 13: 692865. doi: 10.3389/fnagi.2021.692865.
4.	Yosinski J, Clune J, Bengio Y, Lipson H. How transferable are features in deep neural networks? Adv Neural Inf Process Syst. 2014; 27: 3320-8. doi: 10.48550/arXiv.1411.1792
5.	Micucci D, Mobilio M, Napoletano P. UniMiB SHAR: a dataset for human activity recognition using acceleration data from smartphones. Appl Sci. 2017; 7(10): 1101. doi: 10.3390/app7101101.
6.	Nagel M, Fournarakis M, Amjad RA, Bondarenko Y, van Baalen M, Blankevoort T. A white paper on neural network quantization. arXiv [Preprint]. 2021. doi: 10.48550/arXiv.2106.08295
7.	Krishnamoorthi R. Quantizing deep convolutional networks for efficient inference: a whitepaper. arXiv [Preprint]. 2018. doi: 10.48550/arXiv.1806.08342.
8.	Abdou A, Mascret Q, Gurve D, Gosselin B, Krishnan S. Embedded TinyML approach for fall detection in geriatric care. TechRxiv. 2025. doi: 10.36227/techrxiv.174918043.39615584/v1.
9.	Hu J, Cheng F, Liu M, Xu X, Li X. MicroFallNet: a lightweight model for real-time fall detection on smart wristbands. Pervasive Mob Comput. 2025; 109: 102046. doi: 10.1016/j.pmcj.2025.102046.
10.	Koo B, Yu X, Lee S, Yang S, Kim D, Xiong S, et al. TinyFallNet: a lightweight pre-impact fall detection model. Sensors (Basel). 2023; 23(20): 8459. doi: 10.3390/s23208459.
11.	Yu X, Park S, Kim D, Kim E, Kim J, Kim W, et al. A practical wearable fall detection system based on tiny convolutional neural networks. Biomed Signal Process Control. 2023; 86: 105325. doi: 10.1016/j.bspc.2023.105325.
12.	Villa M, Casilari E. The impact of the accelerometer sampling rate on the performance of machine and deep learning models in wearable fall-detection systems. Sensors (Basel). 2026; 26(1): 162. doi: 10.3390/s26010162
13.	Somvanshi S, Islam MM, Chhetri G, Chakraborty R, Mimi MS, Shuvo SA, et al. From tiny machine learning to tiny deep learning: a survey. arXiv [Preprint]. 2025. doi: 10.48550/arXiv.2506.18927.
14.	Ahn H, Chen T, Alnaasan N, Shafi A, Abduljabbar M, Subramoni H, et al. Performance characterization of using quantization for DNN inference on edge devices. In: 2023 IEEE 7th International Conference on Fog and Edge Computing (ICFEC); 2023. doi: 10.1109/ICFEC57925.2023.00009.
15.	Wang S, Wu J. Patch-Transformer network: a wearable-sensor-based fall detection method. Sensors (Basel). 2023; 23(14): 6360. doi: 10.3390/s23146360.
16.	Sanchez-Iborra R, Bernal-Escobedo L, Santa J, Skarmeta A. TinyML-based fall detection for connected personal mobility vehicles. Comput Mater Continua. 2022; 71(2): 3869–3885. doi: 10.32604/cmc.2022.022610.
17.	Luong-Cong D, Nguyen-Ngoc M. A compact dual-IMU fall detection model for TinyML deployment at low sampling rates. In: 2025 10th International Conference on Applying New Technology in Green Buildings (ATiGB); 2025. doi: 10.1109/ATiGB66719.2025.11142208.
18.	Kasioulis M, Symeonides M, Pallis G, Dikaiakos MD. Power estimation models for edge computing devices. In: Euro-Par 2023: Parallel Processing Workshops. Lecture Notes in Computer Science, vol 14351. Springer; 2024. p. 257–269. doi: 10.1007/978-3-031-50684-0_20.
19.	World Health Organization. Falls [Fact sheet]. Geneva: WHO; 2021. Available from: https://www.who.int/news-room/fact-sheets/detail/falls
20.	Igual R, Medrano C, Plaza I. Challenges, issues and trends in fall detection systems. Biomed Eng Online. 2013; 12: 66. doi: 10.1186/1475-925X-12-66.
21.	Lara OD, Labrador MA. A survey on human activity recognition using wearable sensors. IEEE Commun Surv Tutor. 2013; 15(3): 1192–1209. doi: 10.1109/SURV.2012.110112.00192.
22.	Pan SJ, Yang Q. A survey on transfer learning. IEEE Trans Knowl Data Eng. 2010; 22(10): 1345–1359. doi: 10.1109/TKDE.2009.191.
23.	Casilari E, Santoyo-Ramón JA, Cano-García JM. Analysis of public datasets for wearable fall detection systems. Sensors (Basel). 2017; 17(7): 1513. doi: 10.3390/s17071513.
24.	Gholami A, Kim S, Dong Z, Yao Z, Mahoney MW, Keutzer K. A survey of quantization methods for efficient neural network inference. In: Low-Power Computer Vision. CRC Press; 2022. p. 291–326. doi: 10.1201/9781003162810-13.
25.	Shoaib M, Bosch S, Incel OD, Scholten H, Havinga PJM. A survey of online activity recognition using mobile phones. Sensors (Basel). 2015; 15(1): 2059–2085. doi: 10.3390/s150102059.
26.	Howard AG, Zhu M, Chen B, Kalenichenko D, Wang W, Weyand T, et al. MobileNets: efficient convolutional neural networks for mobile vision applications. arXiv [Preprint]. 2017. doi: 10.48550/arXiv.1704.04861.
27.	Hu J, Shen L, Sun G. Squeeze-and-excitation networks. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR); 2018. doi: 10.1109/CVPR.2018.00745.
28.	Cho K, van Merriënboer B, Gulcehre C, Bahdanau D, Bougares F, Schwenk H, et al. Learning phrase representations using RNN encoder-decoder for statistical machine translation. In: Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP); 2014. doi: 10.3115/v1/D14-1179.
29.	Schuster M, Paliwal KK. Bidirectional recurrent neural networks. IEEE Trans Signal Process. 1997; 45(11): 2673–2681. doi: 10.1109/78.650093.
30.	Lai L, Suda N, Chandra V. CMSIS-NN: efficient neural network kernels for Arm Cortex-M CPUs. arXiv [Preprint]. 2018. doi: 10.48550/arXiv.1801.06601.
31.	Wilcoxon F. Individual comparisons by ranking methods. Biom Bull. 1945; 1(6): 80–83. doi: 10.2307/3001968.
32.	Demšar J. Statistical comparisons of classifiers over multiple data sets. J Mach Learn Res. 2006; 7: 1–30. doi: 10.1162/jmlr.2006.7.1.1.
33.	Janidarmian M, Roshan Fekr A, Radecka K, Zilic Z. A comprehensive analysis on wearable acceleration sensors in human activity recognition. Sensors (Basel). 2017; 17(3): 529. doi: 10.3390/s17030529.
34.	Cheng Y, Wang D, Zhou P, Zhang T. A survey of model compression and acceleration for deep neural networks. IEEE Signal Process Mag. 2018; 35(1): 126–158. doi: 10.1109/MSP.2017.2765834.
