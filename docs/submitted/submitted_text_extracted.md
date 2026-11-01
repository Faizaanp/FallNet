Transfer Learning and Quantization of TinyML Fall Detection on ARM Hardware

Abstract

This study evaluates the performance of cross-domain pre-trained models for a small CNN-BiGRU fall detection architecture and investigates the effects of FP32, INT8, and dynamic-range INT8 (INT8-DR) post-training quantization on edge hardware. The FallNet model was pre-trained using the UniMiB SHAR dataset and fine-tuned on the SisFall dataset across six independent seeds. Quantization benchmarking and power estimation were performed using ONNX Runtime on a Raspberry Pi 4 (Cortex-A72). Results indicate that pre-training provided no statistically significant transfer advantage, with effects varying by aggregation level (window vs. trial). Furthermore, INT8 quantization-maintained accuracy within 1% of FP32 but did not reduce inference latency; unexpectedly, FP32 was the fastest (0.399 ms), while INT8-DR was the slowest (0.912 ms). We conclude that for extremely small models, integer quantization may introduce overhead that outweighs its benefits on standard ARM CPUs. Future work should investigate quantization-aware training to improve performance on specialized microcontrollers.

**Keywords** – fall detection, TinyML, edge AI, quantization, transfer learning, human activity recognition, SisFall, UniMiB, depthwise-separable convolution, recurrent neural network, Raspberry Pi, wearable computing

1.  **Introduction**

The growing trend of elderly people around the world has brought about the importance of the problem of injury in falls among older people. According to the World Health Organization, falls are the second leading cause of unintentional injury deaths worldwide, with approximately 684,000 deaths annually, predominantly affecting adults over 60 [\[19\]](#_Ref234525243). Quick action is required to avoid any adverse consequences of this condition, thus making the invention of fall detection devices highly necessary [\[20\]](#_Ref234525275), [\[21\]](#_Ref234525278). In order not to compromise the privacy of the person using this device and to save time, fall detection needs to happen locally.

While prior research by Duan et al. [\[1\]](#_Ref234344692) demonstrated significant cross dataset generalization using a hybrid architecture deployed on ESP32-S3 microcontroller, the behaviour of extremely small models during in domain training remains uncertain. Specifically, it is under examined whether general HAR transfer learning measurably improves a ~20K-parameter model, and how different post-training quantization formats trade off latency and resource consumption on commodity ARM hardware.

This study addresses these gaps through two primary research questions:

1\. **RQ1**: Does the pre-training of a tiny model for the recognition of general human activities (UniMiB SHAR) have any advantages compared to training from scratch on SisFall for the same tiny model?

2\. **RQ2**: What is the difference between FP32, INT8, and INT8-DR concerning accuracy, size, latency, memory requirements, and energy costs on a Raspberry Pi 4?

The contributions of this study are as follows:

1\. Statistical six-seed ablation of the UniMiB to SisFall transfer on both window and trial level, demonstrating an effect that depends on aggregation and is neither consistently positive nor negative.

2\. Benchmark of the three-way ONNX Runtime quantization (FP32, INT8, INT8-DR) with accuracy measurement on both window and trial level.

3\. Six run latency and memory footprint benchmark on Raspberry Pi 4 with estimated power consumption showing that quantization does not decrease latency of this network, which is against popular belief.

4\. Projections of latency on microcontroller unit with CMSIS-NN library, marked as an unvalidated estimate because of insufficient kernel support for RNN layers.

This work is complementary to, and does not claim to outperform, prior cross-dataset state-of-the-art work such as Duan et al. [\[1\]](#_Ref234344692), Instead, it isolates the effects of transfer learning and quantization on commodity hardware for in-domain training.

2.  Related Research

Fall-detection literature often makes use of benchmark datasets like SisFall [\[2\]](#_Ref234345043) and KFall [\[3\]](#_Ref234345083). Duan et al [\[1\]](#_Ref234344692). achieve zero-shot cross-dataset transfer from KFall to SisFall with around 98.3% accuracy and 97.9% F1-score, and validate their model on an ESP32-S3 by evaluating hardware latency and current consumption. Zero-shot transfer-learning cross-dataset generalization to a new task poses a different challenge than direct training on SisFall. This manuscript does not reproduce those generalization findings but focuses on ablation of transfer-learning and quantization on a single dataset.

Transfer learning from general HAR to fall detection is a commonly employed technique to overcome the issue of lacking data [\[4\]](#_Ref234345190), [\[22\]](#_Ref234585385), [\[23\]](#_Ref234585391). Yet, domain discrepancies in sensor placement, sampling frequency, and demographics can either render ineffective or even detrimental the benefits of pre-training. It has never been properly studied the effect of transfer from UniMiB SHAR [\[5\]](#_Ref234345207) to SisFall in terms of window and trial-level ablation across multiple random seeds.

Post-Training Quantization (PTQ) and dynamic-range quantization are common edge AI and TinyML [\[6\]](#_Ref234345227), [\[7\]](#_Ref234345247), [\[13\]](#_Ref234585452), [\[24\]](#_Ref234585462) practices, despite that most of the literature is dedicated to vision models on TensorFlow Lite (TFLite). Model compression and acceleration techniques — including quantization, pruning, and knowledge distillation — for deep neural networks are well surveyed in [\[34\]](#_Ref234585537). Dealing with small 1D signal models having recurrent layers using the ONNX Runtime CPU execution provider is a different case. For this reason, this work performs some hardware tests, because a quantized model size does not necessarily imply lower latency on an ARM CPU, as demonstrated empirically by Ahn et al. [\[14\]](#_Ref234585509). Table I summarizes the performance and hardware resource constraints of recent TinyML fall detection models to contextualize the proposed FallNet architecture. High-performing window-level classifiers on SisFall, such as the Patch-Transformer Network [\[15\]](#_Ref234585562) achieving 99.86% accuracy, typically do not address edge deployment constraints; TinyML-oriented approaches like Sanchez-Iborra et al. [\[16\]](#_Ref234585584) and Luong-Cong et al. [\[17\]](#_Ref234585588) demonstrate that fall detection can be effectively deployed on resource-constrained devices.

**\**

**Table I. Performance and Resource Comparison of Recent Edge Fall Detection Architectures**

<table>
<colgroup>
<col style="width: 20%" />
<col style="width: 18%" />
<col style="width: 11%" />
<col style="width: 15%" />
<col style="width: 15%" />
<col style="width: 17%" />
</colgroup>
<thead>
<tr>
<th style="text-align: center;"><strong>Architecture / Reference</strong></th>
<th style="text-align: center;"><strong>Deployment Platform</strong></th>
<th style="text-align: center;"><strong>Model Size</strong></th>
<th style="text-align: center;"><strong>Inference Latency</strong></th>
<th style="text-align: center;"><strong>Reported Accuracy</strong></th>
<th style="text-align: center;"><strong>Zero-Shot Evaluation</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;">Abdou et al. <a href="#_Ref234669429">[8]</a></td>
<td style="text-align: center;">General MCU</td>
<td style="text-align: center;">0.85 KB</td>
<td style="text-align: center;">131.8 ms</td>
<td style="text-align: center;">96.40%</td>
<td style="text-align: center;">No</td>
</tr>
<tr>
<td style="text-align: center;">MicroFallNet <a href="#_Ref234669431">[9]</a></td>
<td style="text-align: center;">ESP32</td>
<td style="text-align: center;">8.46 KB</td>
<td style="text-align: center;">30.3 ms</td>
<td style="text-align: center;">97.91%</td>
<td style="text-align: center;">No</td>
</tr>
<tr>
<td style="text-align: center;">TinyFallNet <a href="#_Ref234669441">[10]</a></td>
<td style="text-align: center;">PC (x86)*</td>
<td style="text-align: center;">716.8 KB</td>
<td style="text-align: center;">411.0 ms</td>
<td style="text-align: center;">98.00%</td>
<td style="text-align: center;">No</td>
</tr>
<tr>
<td style="text-align: center;">TinyCNN <a href="#_Ref234669444">[11]</a></td>
<td style="text-align: center;">Arduino</td>
<td style="text-align: center;">Not stated</td>
<td style="text-align: center;">37.0 ms (Quant)<br />
126.0 ms (Float)</td>
<td style="text-align: center;">99.00%</td>
<td style="text-align: center;">No</td>
</tr>
<tr>
<td style="text-align: center;">CNN-LSTM <a href="#_Ref234344692">[1]</a></td>
<td style="text-align: center;">ESP32-S3</td>
<td style="text-align: center;">96.9 KB</td>
<td style="text-align: center;">113.6 ms</td>
<td style="text-align: center;">99.3% (KFall)<br />
98.3% (SisFall)</td>
<td style="text-align: center;">Yes</td>
</tr>
<tr>
<td style="text-align: center;"><strong>FallNet (Proposed, INT8)</strong></td>
<td style="text-align: center;"><strong>Raspberry Pi 4</strong></td>
<td style="text-align: center;"><strong>67.8 KB</strong></td>
<td style="text-align: center;"><strong>0.50 ms</strong></td>
<td style="text-align: center;"><strong>99.03% (SisFall)</strong></td>
<td style="text-align: center;"><strong>No</strong></td>
</tr>
</tbody>
</table>

*\* Note: TinyFallNet evaluation was performed on a standard PC rather than an edge device.*

*\* Note: The proposed model was evaluated on a Single Board Computer (Raspberry Pi 4), whereas reference models utilized Microcontroller Units (e.g., ESP32, Arduino). The observed latency gap reflects this substantial difference in raw hardware capabilities.*

2.  **Methods**

    1.  Datasets and Preprocessing

The target dataset, SisFall [\[2\]](#_Ref234345043), consists of ADXL345 accelerometer data, worn at the waist, sampled at 200 Hz. Down-sampling to 20 Hz, as shown previously to maintain accuracy while reducing power consumption [\[12\]](#_Ref234346141), [\[17\]](#_Ref234585588), followed by using a sliding window of 80 samples to create the input tensors. Positive windowing only was done, such that windows close to the peak acceleration magnitude of the fall were assigned the label Fall, otherwise, the labels were ADL.

Input tensor size is (N, 80, 4) – 80 time steps, 4 channels (3 spatial dimensions + signal magnitude). Accelerometer-based inertial signals are among the most extensively validated modalities for wearable HAR [\[33\]](#_Ref234585720). Train-validation-test splits are subject independent, a standard protocol in wearable fall detection to avoid overfitting to subject-specific motion patterns [\[25\]](#_Ref234585645), and z-score normalization is performed on the training data statistics only.

*\*

2.  Model Architecture

The FallNet architecture utilizes the depthwise separable 1D convolutional blocks [\[26\]](#_Ref234585648) along with Squeeze-and-Excite (SE) channel attention [\[27\]](#_Ref234585725), the bidirectional GRU (BiGRU) network [\[28\]](#_Ref234585728), [\[29\]](#_Ref234585731), and the dense classifier layer resulting in 19,631 – 19,935 parameters depending upon whether the head layer is either 17-class or binary class respectively

In SE block, the weights are applied to the feature map channel-wise. In the case of BiGRU, the model will learn the sequence of information in both ways as it is important in this case that falls have different phases such as free-fall phase, impact phase, and then settling down phase.

<img src="media/image1.png" style="width:6.26806in;height:3.41042in" />

**Fig. 1.** FallNet architecture diagram: depthwise-separable Conv1D blocks with a Squeeze-and-Excite channel-attention module, followed by a bidirectional GRU and a dense classification head. Input: 80 timesteps $`\times`$ 4 channels. ~19.6K parameters (binary head).

3.  Training Protocol

Training was conducted in 2 phases across 6 independent random seeds.

**Phase 1 (Pre-training):** Pre-training was done using the UniMiB SHAR dataset with a 17-class cross entropy loss function

**Phase 2 (Fine-tuning):** The weights obtained through pre-training were then loaded, a binary classifier head was added, and fine-tuning was performed on the SisFall dataset.

**Phase 2B (Ablation):** To test the contribution of pre-training, a similar structure to that of the previous phase but with random weight initialization was trained using SisFall, with the same hyperparameters and no layer being frozen.

<img src="media/image2.png" style="width:6.26806in;height:2.38125in" />

**Fig. 2.** Training and validation curves for Phase 1 (UniMiB SHAR 17-class pre-training). Left: training/validation loss vs. epoch. Right: validation accuracy vs. epoch.

<img src="media/image3.png" style="width:6.26806in;height:1.74653in" />

**Fig. 3.** Fine-tuning dynamics on SisFall. Left: validation loss, pre-trained vs. from-scratch. Middle: validation F1. Right: validation sensitivity. Vertical lines mark best epochs.

4.  Quantization Pipeline

The trained PyTorch model was converted to ONNX and quantized by ONNX Runtime, producing two models quantized to INT8 precision: statically quantized (PTQ) model, which uses validation dataset for calibration; and dynamic-range quantized (INT8-DR) model, where only the weights are quantized to 8-bit integers while the activations remain floating-point.

An additional quantization option in INT4 precision has been discussed, but was ruled out due to the lack of 4-bit integer processing capabilities in ARM Cortex-A (NEON), as well as the absence of an NPU and software-emulation path for fall back on the target platform. INT8 and INT8-DR were therefore the options chosen.

All quantized models were then tested at the static decision threshold of 0.5, at window and trial levels. Trial was marked as positive, if at least two subsequent fall windows occurred (N = 788 trials).

*\*

5.  Edge Benchmarking

For the benchmarking of hardware, a Raspberry Pi 4 Model B (Broadcom BCM2711, Cortex-A72, 4 GB RAM) was used. For obtaining maximal deterministic performance, the "performance" CPU governor was used, and the processor was overclocked up to 1800 MHz, which is a deviation from stock 1500 MHz frequency, which might not be achieved on non-overclocked Raspberry Pi.

For testing, ONNX Runtime version 1.27.0 with the CPUExecutionProvider was used, which performed 1000 inference iterations sequentially over the SisFall test set windows. Latency was measured with time.perf_counter(). The measure for memory consumption is the resident set size (RSS). Power consumption is estimated by interpolating CPU usage with respect to the published TDP of Raspberry Pi 4 (3 W idle, 7 W peak), a methodology validated for edge devices by Kasioulis et al. [\[18\]](#_Ref234585806). Energy per inference is equal to the product of estimated power consumption and latency. This measurement was repeated across 6 independent runs to provide aggregate hardware statistics.

6.  MCU Projections

Based on the model summary, the number of MACs for FallNet is around 400,449. Assuming that the CMSIS-NN optimized kernels take 2 cycles/MAC, a theoretical projection was made for two types of microcontrollers: STM32F4 (Cortex-M4, 80 MHz) and STM32F7 (Cortex-M7, 216 MHz). The theoretical projection is mentioned to be only a projection and not a measurement. It does not consider the fact that there is no mature CMSIS-NN kernel available for BiGRU layer, which suggests that the actual latency may be significantly higher than projected.

2.  **Results and Discussion**

In this section, the combined statistical results of the 6-seed experiment and the edge benchmarking are presented. Tables II and III show the means and standard deviations over the six seeds. Table IV shows the aggregated performance metrics across the 6-hardware benchmark runs (including variance bounds where applicable). Table V gives the deterministic analytical prediction of MCU latency.

1.  Transfer Learning Ablation

Table II shows the effect of pre-training on SisFall test performance. At the window level, pre-training decreased the F1-score (Δ = −0.0087 ± 0.0147). At the trial level, pre-training increased the F1-score (Δ = +0.0080 ± 0.0117).

To assess statistical significance, we performed two-sided Wilcoxon signed-rank tests [\[31\]](#_Ref234585838) across the six independent seeds, following the statistical best-practice recommendation for comparing classifiers with small sample sizes [\[32\]](#_Ref234585842). For window-level F1, the p-value was 0.31; for trial-level F1, the p-value was 0.22. All other metrics also showed p \> 0.05. None of the differences are statistically significant at the α = 0.05 level.

The direction of the effect reverses across aggregation levels, and the magnitude of each delta is smaller than its standard deviation, indicating high variability relative to the effect size. We therefore conclude that pre-training on UniMiB SHAR provides no statistically significant transfer advantage for FallNet on SisFall.

**Table II. Transfer Learning Ablation (SisFall Test)**

*Window-level (n = 6 seeds)*

| **Condition** | **Accuracy (%)** | **F1** | **Sensitivity** | **Specificity** | **Precision** |
|:--:|:--:|:--:|:--:|:--:|:--:|
| No pre-train | 88.27 ± 0.53 | 0.7633 ± 0.0097 | 0.8124 ± 0.0344 | 0.9040 ± 0.0138 | 0.7212 ± 0.0233 |
| With pre-train | 88.42 ± 1.31 | 0.7546 ± 0.0173 | 0.7641 ± 0.0631 | 0.9207 ± 0.0321 | 0.7524 ± 0.0551 |
| Δ (pretrain − scratch) | +0.16 ± 1.61 | **−0.0087 ± 0.0147** | −0.0483 ± 0.0692 | +0.0167 ± 0.0287 | +0.0312 ± 0.0538 |
| p-value (Wilcoxon) | 0.84 | 0.31 | 0.16 | 0.06 | 0.09 |

*Trial-level (≥2 consecutive fall windows, N = 788 trials, n = 6 seeds)*

| **Condition** | **Accuracy (%)** | **F1** | **Sensitivity** | **Specificity** | **Precision** |
|:--:|:--:|:--:|:--:|:--:|:--:|
| No pre-train | 97.48 ± 0.47 | 0.9678 ± 0.0056 | 0.9972 ± 0.0025 | 0.9612 ± 0.0085 | 0.9401 ± 0.0122 |
| With pre-train | 98.12 ± 0.69 | 0.9757 ± 0.0086 | 0.9961 ± 0.0054 | 0.9721 ± 0.0118 | 0.9563 ± 0.0176 |
| Δ (pretrain − scratch) | +0.63 ± 0.95 | **+0.0080 ± 0.0117** | −0.0011 ± 0.0055 | +0.0109 ± 0.0102 | +0.0163 ± 0.0139 |
| p-value (Wilcoxon) | 0.25 | 0.22 | 0.50 | 0.25 | 0.22 |

*\*Note: Values are mean ± standard deviation across six independent random seeds. p-values from two-sided Wilcoxon signed-rank tests comparing "with pre-train" vs. "no pre-train" conditions. No metric shows a statistically significant difference (p \> 0.05).*

<img src="media/image4.png" style="width:6.26806in;height:2.60625in" />

**Fig. 4.** SisFall test-set confusion matrices, window-level: pre-trained (left) vs. from-scratch (right).

2.  Quantization Accuracy Benchmark

Results of the influence of post-training quantization on model performance are provided in Table III. Both statically quantized INT8 (PTQ) and INT8-DR versions demonstrate almost identical results to the FP32 baseline. For six different seeds, there was an insignificant decrease of window-level F1-score of −0.0046 ± 0.0080 in case of INT8 and of −0.00002 ± 0.0031 in case of INT8-DR.

**Table III. Quantization Benchmark ONNX Runtime (SisFall Test, threshold = 0.5)**

*Window-level*

<table>
<colgroup>
<col style="width: 10%" />
<col style="width: 6%" />
<col style="width: 6%" />
<col style="width: 12%" />
<col style="width: 15%" />
<col style="width: 15%" />
<col style="width: 15%" />
<col style="width: 11%" />
<col style="width: 4%" />
</colgroup>
<thead>
<tr>
<th style="text-align: center;"><strong>Variant</strong></th>
<th style="text-align: center;"><strong>File (KB)</strong></th>
<th style="text-align: center;"><strong>Wt (KB)</strong></th>
<th style="text-align: center;"><strong>Accuracy (%)</strong></th>
<th style="text-align: center;"><strong>F1</strong></th>
<th style="text-align: center;"><strong>Sensitivity</strong></th>
<th style="text-align: center;"><strong>Specificity</strong></th>
<th style="text-align: center;"><strong>Precision</strong></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;">ONNX FP32</td>
<td style="text-align: center;">86.4</td>
<td style="text-align: center;">75.6</td>
<td style="text-align: center;">88.71 ± 0.55</td>
<td style="text-align: center;">0.7157 ± 0.0150</td>
<td style="text-align: center;">0.6106 ± 0.0257</td>
<td style="text-align: center;">0.9711 ± 0.0087</td>
<td colspan="2" style="text-align: center;"><p>0.8667 ±</p>
<p>0.0333</p></td>
</tr>
<tr>
<td style="text-align: center;">ONNX INT8 (PTQ)</td>
<td style="text-align: center;">67.8</td>
<td style="text-align: center;">49.3</td>
<td style="text-align: center;">88.61 ± 0.36</td>
<td style="text-align: center;">0.7111 ± 0.0102</td>
<td style="text-align: center;">0.6024 ± 0.0204</td>
<td style="text-align: center;">0.9722 ± 0.0071</td>
<td colspan="2" style="text-align: center;"><p>0.8694 ±</p>
<p>0.0279</p></td>
</tr>
<tr>
<td style="text-align: center;">ONNX INT8-DR</td>
<td style="text-align: center;">72.8</td>
<td style="text-align: center;">49.3</td>
<td style="text-align: center;">88.74 ± 0.55</td>
<td style="text-align: center;">0.7157 ± 0.0147</td>
<td style="text-align: center;">0.6088 ± 0.0267</td>
<td style="text-align: center;">0.9720 ± 0.0097</td>
<td colspan="2" style="text-align: center;"><p>0.8705 ±</p>
<p>0.0365</p></td>
</tr>
</tbody>
</table>

*Trial-level (N = 788 trials)*

| **Variant** | **Accuracy (%)** | **F1** | **Sensitivity** | **Specificity** |
|:--:|:--:|:--:|:--:|:--:|
| ONNX FP32 | 99.18 ± 0.23 | 0.9892 ± 0.0029 | 0.9955 ± 0.0050 | 0.9894 ± 0.0030 |
| ONNX INT8 (PTQ) | 99.03 ± 0.36 | 0.9872 ± 0.0047 | 0.9899 ± 0.0070 | 0.9905 ± 0.0030 |
| ONNX INT8-DR | 99.11 ± 0.24 | 0.9883 ± 0.0032 | 0.9922 ± 0.0072 | 0.9905 ± 0.0036 |

3.  Edge Hardware Latency

The results obtained on Raspberry Pi 4, aggregated across 6 independent runs, are presented in Table IV. The ordering of empirical latencies on the hardware is counter-intuitive: FP32 turned out to be the fastest one with a mean latency of 0.399 ± 0.023 ms, followed by INT8 with a latency of 0.496 ± 0.012 ms and INT8-DR with a latency of 0.912 ± 0.005 ms. Accordingly, the energy consumed per inference shows the same trend, meaning that FP32 is the most energy efficient.

**Table IV. Raspberry Pi 4 Deployment Benchmark (Cortex-A72, ONNX Runtime 1.27.0, six runs).**

| **Variant** | **Size (KB)** | **Mean Lat. (ms)** | **Std (ms)** | **P95 (ms)** | **P99 (ms)** | **RAM warm (MB)** | **RAM run (MB)** | **Power (W)** | **Energy (mJ)** | **F1** | **Sens** |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| ONNX FP32 | 86.4 | 0.399 | ±0.023 | 0.571 | 1.394† | 52.83 | 53.28 | 4.94 | 1.973 | 0.7144 | 0.622 |
| ONNX INT8 | 67.8 | 0.496 | ±0.012 | 0.610 | 0.899 | 52.88 | 53.23 | 4.95 | 2.455 | 0.6963 | 0.598 |
| ONNX INT8-DR | 72.8 | 0.912 | ±0.005 | 1.107 | 1.416 | 53.44 | 53.77 | 4.94 | 4.510 | 0.7123 | 0.619 |

4.  MCU Projections

Expected performance of Cortex-M microcontrollers in optimal conditions of CMSIS-NN is shown in Table V. Expected times of 10.01 ms and 3.71 ms are reasonable for real-time applications. However, it must be mentioned that these values do not take into account lack of full MCU kernel support for BiGRU.

**Table V. Projected On-Device Latency (CMSIS-NN estimate)**

| **Platform** |  **CPU**  | **Clock** | **Projected Latency (ms)** |
|:------------:|:---------:|:---------:|:--------------------------:|
|   STM32F4    | Cortex-M4 |  80 MHz   |           10.01            |
|   STM32F7    | Cortex-M7 |  216 MHz  |            3.71            |

5.  Discussion of finding

The finding demonstrates that pre-training transfer learning leads to a combination of positive/negative influence, which depends on the data alignment. The regression effect that is shown at the window level and, in contrast to that, slight improvement at the trial level may mean that pre-training of UniMiB SHAR can change the decision boundary in such a way that some isolated transition frames are reassigned in a classification, and the predictions stabilize after being aggregated over multiple adjacent windows. Though the underlying mechanism should be investigated separately, it is clear from the statistical results that the efficiency of transfer learning in this case is characterized by more complex measure than just one value.

As counter-intuitive as it is, the real-time latency of the quantized models also demonstrates unexpected results. Using ONNX Runtime CPUExecutionProvider on a Raspberry Pi 4 platform, quantization did not decrease the latency while reducing file sizes; on the contrary, INT8-DR turned out to be the slowest version. This finding is consistent with the broader characterization of quantization on edge devices by Ahn et al. [\[14\]](#_Ref234585509), who similarly observed that the latency benefit of INT8 quantization on ARM processors using ONNX Runtime is highly dependent on framework-level kernel optimization and model size. The reasons behind this effect may be several. First of all, FallNet is very tiny (~400K MACs), and per-call overheads like session dispatch, graph traversal, and adding quantization/dequantization nodes are too high to compensate the computation cost saved per MAC. Another possible reason is related to the particular provider of the CPU environment used in this experiment; maybe, there are no highly optimized paths for integer GEMM there.

These results must be situated within the framework of current state-of-the-art literature. The work of Duan et al. [\[1\]](#_Ref234344692) has shown zero-shot cross-dataset generalization from KFall to SisFall along with real hardware implementation on an ESP32-S3 and hardware measured energy consumption. This paper does not aim at bettering the results shown in their work. Duan et al. [\[1\]](#_Ref234344692) solved a much harder problem, that of no fine-tuning of the model in the target domain and full MCU validation of the results. Our contribution complements theirs, since we look into completely different aspects, such as in-domain training, transfer-learning ablation, and quantization performance on a Linux-based single board computer (SBC).

The following are some of the limitations of the study. The Raspberry Pi 4 was set up to run at 1800 MHz (higher than the default 1500 MHz), which could be causing the results on latency to show a higher latency compared to stock Raspberry Pis. The energy requirements of the model were calculated using interpolation of CPU load, but no hardware profiling was used. INT4 was not included in the study since there is no built-in ARM 4-bit support. The MCU performance is an unvalidated estimation which will probably underestimate the real values because of the limited support of BiGRU layers in CMSIS-NN.

3.  **Conclusion and future directions**

UniMiB SHAR pre-training failed to produce a repeatable transfer advantage for FallNet on SisFall across six different seeds. However, whether there is a (small) effect and which way it operates varies according to the aggregation level of the metrics involved (Δwin = -0.0087 ± 0.0147; Δtrial = +0.0080 ± 0.0117). This indicates that the transfer learning results should be properly reported according to their aggregation levels.

SisFall’s accuracy was not compromised by more than one percent due to INT8 and INT8-DR post-training quantization, but neither of the two methods managed to improve the latency as compared to FP32; FP32 remained faster while INT8-DR remained slower. This suggests that no latency improvements due to quantization can be assumed without actual measurements in such cases

This paper does not conflict but complements previous state-of-the-art cross-dataset studies on fall detection (e.g., Duan et al. [\[1\]](#_Ref234344692)), which investigate directly transferred learning and the quantization/latency performance that have not been investigated before. The study does not attempt zero-shot generalization or MCUs testing, which represent the unique contributions of those studies

Future Direction: ** **Subsequent work should investigate Quantization-Aware Training (QAT) rather than post-training quantization to preserve F1-score more closely to the FP32 baseline, especially for small recurrent architectures like BiGRU. Furthermore, real-world deployments must evaluate these TinyML approaches directly on microcontrollers with complete hardware profiling rather than estimated power metrics, prioritizing CMSIS-NN kernel development for RNNs to unlock true real-time performance on edge devices.

**References**

1.  <span id="_Ref234344692" class="anchor"></span>Duan, L.-C., Minh, N.-N., Dung, T.-C., & Linh, T.-T. (2026). Energy-efficient TinyML approach for wearable fall detection on edge devices using spatial-temporal deep learning. *International Journal of Technology*, 17 (3), 919–935.doi: [10.14716/ijtech.v17i3.8445.](https://doi.org/10.14716/ijtech.v17i3.8445)

2.  <span id="_Ref234345043" class="anchor"></span>Sucerquia A, López JD, Vargas-Bonilla JF. SisFall: a fall and movement dataset. Sensors (Basel). 2017; 17(1): 198. doi: [10.3390/s17010198](https://doi.org/10.3390/s17010198).

3.  <span id="_Ref234345083" class="anchor"></span>Yu X, Jang J, Xiong S. A large-scale open motion dataset (KFall) and benchmark algorithms for detecting pre-impact fall of the elderly using wearable inertial sensors. Front Aging Neurosci. 2021; 13: 692865. doi: [10.3389/fnagi.2021.692865.](https://doi.org/10.3389/fnagi.2021.692865)

4.  <span id="_Ref234345190" class="anchor"></span>Yosinski J, Clune J, Bengio Y, Lipson H. How transferable are features in deep neural networks? Adv Neural Inf Process Syst. 2014; 27: 3320-8. doi: [10.48550/arXiv.1411.1792](https://doi.org/10.48550/arXiv.1411.1792)

5.  <span id="_Ref234345207" class="anchor"></span>Micucci D, Mobilio M, Napoletano P. UniMiB SHAR: a dataset for human activity recognition using acceleration data from smartphones. Appl Sci. 2017; 7(10): 1101. doi: [10.3390/app7101101.](https://doi.org/10.3390/app7101101)

6.  <span id="_Ref234345227" class="anchor"></span>Nagel M, Fournarakis M, Amjad RA, Bondarenko Y, van Baalen M, Blankevoort T. A white paper on neural network quantization. arXiv \[Preprint\]. 2021. doi: [10.48550/arXiv.2106.08295](https://doi.org/10.48550/arXiv.2106.08295)

7.  <span id="_Ref234345247" class="anchor"></span>Krishnamoorthi R. Quantizing deep convolutional networks for efficient inference: a whitepaper. arXiv \[Preprint\]. 2018. doi: [10.48550/arXiv.1806.08342](https://doi.org/10.48550/arXiv.1806.08342).

8.  <span id="_Ref234669429" class="anchor"></span>Abdou A, Mascret Q, Gurve D, Gosselin B, Krishnan S. Embedded TinyML approach for fall detection in geriatric care. TechRxiv. 2025. doi: [10.36227/techrxiv.174918043.39615584/v1](https://www.doi.org/10.36227/techrxiv.174918043.39615584/v1).

9.  <span id="_Ref234669431" class="anchor"></span>Hu J, Cheng F, Liu M, Xu X, Li X. MicroFallNet: a lightweight model for real-time fall detection on smart wristbands. Pervasive Mob Comput. 2025; 109: 102046. doi: [10.1016/j.pmcj.2025.102046](https://doi.org/10.1016/j.pmcj.2025.102046).

10. <span id="_Ref234669441" class="anchor"></span>Koo B, Yu X, Lee S, Yang S, Kim D, Xiong S, et al. TinyFallNet: a lightweight pre-impact fall detection model. Sensors (Basel). 2023; 23(20): 8459. doi: [10.3390/s23208459](https://doi.org/10.3390/s23208459).

11. <span id="_Ref234669444" class="anchor"></span>Yu X, Park S, Kim D, Kim E, Kim J, Kim W, et al. A practical wearable fall detection system based on tiny convolutional neural networks. Biomed Signal Process Control. 2023; 86: 105325. doi: [10.1016/j.bspc.2023.105325](https://doi.org/10.1016/j.bspc.2023.105325).

12. <span id="_Ref234346141" class="anchor"></span>Villa M, Casilari E. The impact of the accelerometer sampling rate on the performance of machine and deep learning models in wearable fall-detection systems. Sensors (Basel). 2026; 26(1): 162. doi: [10.3390/s26010162](https://doi.org/10.3390/s26010162).

13. <span id="_Ref234585452" class="anchor"></span>Somvanshi S, Islam MM, Chhetri G, Chakraborty R, Mimi MS, Shuvo SA, et al. From tiny machine learning to tiny deep learning: a survey. arXiv \[Preprint\]. 2025. doi: [10.48550/arXiv.2506.18927](https://doi.org/10.48550/arXiv.2506.18927).

14. <span id="_Ref234585509" class="anchor"></span>Ahn H, Chen T, Alnaasan N, Shafi A, Abduljabbar M, Subramoni H, et al. Performance characterization of using quantization for DNN inference on edge devices. In: 2023 IEEE 7th International Conference on Fog and Edge Computing (ICFEC); 2023. doi: [10.1109/ICFEC57925.2023.00009](https://doi.org/10.1109/ICFEC57925.2023.00009).

15. <span id="_Ref234585562" class="anchor"></span>Wang S, Wu J. Patch-Transformer network: a wearable-sensor-based fall detection method. Sensors (Basel). 2023; 23(14): 6360. doi: [10.3390/s23146360](https://doi.org/10.3390/s23146360).

16. <span id="_Ref234585584" class="anchor"></span>Sanchez-Iborra R, Bernal-Escobedo L, Santa J, Skarmeta A. TinyML-based fall detection for connected personal mobility vehicles. Comput Mater Continua. 2022; 71(2): 3869–3885. doi: [10.32604/cmc.2022.022610](https://doi.org/10.32604/cmc.2022.022610).

17. <span id="_Ref234585588" class="anchor"></span>Luong-Cong D, Nguyen-Ngoc M. A compact dual-IMU fall detection model for TinyML deployment at low sampling rates. In: 2025 10th International Conference on Applying New Technology in Green Buildings (ATiGB); 2025. doi: [10.1109/ATiGB66719.2025.11142208](https://doi.org/10.1109/ATiGB66719.2025.11142208).

18. <span id="_Ref234585806" class="anchor"></span>Kasioulis M, Symeonides M, Pallis G, Dikaiakos MD. Power estimation models for edge computing devices. In: Euro-Par 2023: Parallel Processing Workshops. Lecture Notes in Computer Science, vol 14351. Springer; 2024. p. 257–269. doi: [10.1007/978-3-031-50684-0_20](https://doi.org/10.1007/978-3-031-50684-0_20).

19. <span id="_Ref234525243" class="anchor"></span>World Health Organization. Falls \[Fact sheet\]. Geneva: WHO; 2021. Available from: <https://www.who.int/news-room/fact-sheets/detail/falls>

20. <span id="_Ref234525275" class="anchor"></span>Igual R, Medrano C, Plaza I. Challenges, issues and trends in fall detection systems. Biomed Eng Online. 2013; 12: 66. doi: [10.1186/1475-925X-12-66](https://doi.org/10.1186/1475-925X-12-66).

21. <span id="_Ref234525278" class="anchor"></span>Lara OD, Labrador MA. A survey on human activity recognition using wearable sensors. IEEE Commun Surv Tutor. 2013; 15(3): 1192–1209. doi: [10.1109/SURV.2012.110112.00192](https://doi.org/10.1109/SURV.2012.110112.00192).

22. <span id="_Ref234585385" class="anchor"></span>Pan SJ, Yang Q. A survey on transfer learning. IEEE Trans Knowl Data Eng. 2010; 22(10): 1345–1359. doi: [10.1109/TKDE.2009.191](https://doi.org/10.1109/TKDE.2009.191).

23. <span id="_Ref234585391" class="anchor"></span>Casilari E, Santoyo-Ramón JA, Cano-García JM. Analysis of public datasets for wearable fall detection systems. Sensors (Basel). 2017; 17(7): 1513. doi: [10.3390/s17071513.](https://doi.org/10.3390/s17071513)

24. <span id="_Ref234585462" class="anchor"></span>Gholami A, Kim S, Dong Z, Yao Z, Mahoney MW, Keutzer K. A survey of quantization methods for efficient neural network inference. In: Low-Power Computer Vision. CRC Press; 2022. p. 291–326. doi: [10.1201/9781003162810-13](https://doi.org/10.1201/9781003162810-13).

25. <span id="_Ref234585645" class="anchor"></span>Shoaib M, Bosch S, Incel OD, Scholten H, Havinga PJM. A survey of online activity recognition using mobile phones. Sensors (Basel). 2015; 15(1): 2059–2085. doi: [10.3390/s150102059](https://doi.org/10.3390/s150102059).

26. <span id="_Ref234585648" class="anchor"></span>Howard AG, Zhu M, Chen B, Kalenichenko D, Wang W, Weyand T, et al. MobileNets: efficient convolutional neural networks for mobile vision applications. arXiv \[Preprint\]. 2017. doi: [10.48550/arXiv.1704.04861](https://doi.org/10.48550/arXiv.1704.04861).

27. <span id="_Ref234585725" class="anchor"></span>Hu J, Shen L, Sun G. Squeeze-and-excitation networks. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR); 2018. doi: [10.1109/CVPR.2018.00745](https://doi.org/10.1109/CVPR.2018.00745).

28. <span id="_Ref234585728" class="anchor"></span>Cho K, van Merriënboer B, Gulcehre C, Bahdanau D, Bougares F, Schwenk H, et al. Learning phrase representations using RNN encoder-decoder for statistical machine translation. In: Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP); 2014. doi: [10.3115/v1/D14-1179](https://doi.org/10.3115/v1/D14-1179).

29. <span id="_Ref234585731" class="anchor"></span>Schuster M, Paliwal KK. Bidirectional recurrent neural networks. IEEE Trans Signal Process. 1997; 45(11): 2673–2681. doi: [10.1109/78.650093](https://doi.org/10.1109/78.650093).

30. Lai L, Suda N, Chandra V. CMSIS-NN: efficient neural network kernels for Arm Cortex-M CPUs. arXiv \[Preprint\]. 2018. doi: 10.48550/arXiv.1801.06601.

31. <span id="_Ref234585838" class="anchor"></span>Wilcoxon F. Individual comparisons by ranking methods. Biom Bull. 1945; 1(6): 80–83. doi: [10.2307/3001968](https://doi.org/10.2307/3001968).

32. <span id="_Ref234585842" class="anchor"></span>Demšar J. Statistical comparisons of classifiers over multiple data sets. J Mach Learn Res. 2006; 7: 1–30. Available from:.

<https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.html>

33. <span id="_Ref234585720" class="anchor"></span>Janidarmian M, Roshan Fekr A, Radecka K, Zilic Z. A comprehensive analysis on wearable acceleration sensors in human activity recognition. Sensors (Basel). 2017; 17(3): 529. doi: [10.3390/s17030529](https://doi.org/10.3390/s17030529).

34. <span id="_Ref234585537" class="anchor"></span>Cheng Y, Wang D, Zhou P, Zhang T. Model compression and acceleration for deep neural networks. IEEE Signal Process Mag. 2018; 35(1): 126–158. doi:[10.1109/MSP.2017.2765695](https://doi.org/10.1109/MSP.2017.2765695).
