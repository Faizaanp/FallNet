Literature Notes: Corrected & Updated
TinyML Fall Detection Paper — Paper 1 Reference Material
All corrections from audit applied. Red = error fixed. Amber = clarification added. Green = draft sentence.
# Paper 1 — SisFall Dataset (MDPI Sensors 2017)
Role: Understand your primary dataset. Every fact here will be cited in Section 3.1.
## Dataset Facts
- 38 total volunteers: 23 young adults (19–30 yrs), 14 healthy elderly (60–75 yrs), and 1 additional 60-year-old Judo expert who performed both falls and ADLs.

- 19 types of Activities of Daily Living (ADLs) and 15 types of falls.
- Total samples: 4,505 trials — specifically 2,706 ADL and 1,798 fall recordings.
- Native sampling frequency: 200 Hz.
- Sensor placement: fixed to the waist using a belt buckle — this location provides maximum distinction between activities.
- Device: custom IMU with two accelerometers (ADXL345 and MMA8451Q) and one gyroscope (ITG3200).
- Sensor to use: ADXL345 accelerometer only, configured at ±16g — the high g-range is critical for capturing peak accelerations during falls without clipping.

## Subject Demographics
- Young adults: 19–30 years old. Elderly: 60–75 years old.
- Elderly subjects only performed ADLs (not falls), following a sports physician’s safety recommendation. Falls were performed exclusively by young adults plus the Judo expert (who contributed 75 simulated falls).
- LIMITATION TO STATE IN YOUR PAPER: Your model’s ‘fall’ class is learned entirely from young adult biomechanics. Young adults simulate falls with much higher acceleration amplitudes than real elderly falls. This biases detection thresholds upward, making the model prone to missing real falls in the elderly. State this explicitly in Section 5 (Limitations).

## Baseline Accuracy

- Correct baseline: up to 96.1% accuracy using threshold-based classification with a 5 Hz low-pass filter, based on standard deviation magnitude on the horizontal plane (feature C8). This is your historical baseline the CNN must beat.

## Key Limitation to Cite
- The authors explicitly note that sensitivity drops when algorithms trained on young adults are tested on elderly subjects. Young adults’ higher acceleration amplitudes bias thresholds too high, causing missed falls in the elderly population.



# Paper 2 — UniMiB SHAR (arXiv 1611.07688)
Role: Pre-training dataset. Every fact here justifies your transfer learning design choice in Section 3.3.
## Dataset Facts
- 30 healthy volunteers (24 women, 6 men).
- 11,771 total samples: 7,579 ADL samples + 4,192 fall samples.
- 17 classes: 9 ADL types and 8 fall types.
- Native sampling frequency: 50 Hz.
- Sensor: Bosch BMA220 3-axis accelerometer only (on a Samsung Galaxy Nexus I9250 smartphone). No gyroscope.
- Device placement: front trouser pocket (split equally between left and right pockets).
- Original window size: 3-second windows (151 samples at 50 Hz) centred on peak acceleration events.



## Why UniMiB SHAR Beats UCI HAR for This Task
- UCI HAR uses 6 channels (accelerometer + gyroscope). UniMiB SHAR uses only 3 channels (accelerometer). This eliminates the input layer mismatch that would require patching if UCI HAR were used.
- UniMiB SHAR includes 8 distinct fall typologies, making the pre-training task semantically closer to the fine-tuning target (falls → falls transfer). This is a stronger domain match than general activity recognition.

## Baseline Accuracy on UniMiB SHAR

- 17-class subject-dependent (5-fold CV): 82.86% using k-NN on raw data.
- 17-class subject-independent (LOSO): 56.58% using Random Forest on signal magnitude.
- Binary fall/no-fall: 98.71% using SVM on raw data.
- BENCHMARK FOR YOUR TRAINING: If your PyTorch pre-training achieves >80% validation accuracy on 17-class UniMiB SHAR (subject-dependent split), your architecture is highly competitive. If using subject-independent split, >65% is competitive. Specify which protocol you used.



# Paper 3 — ACM TECS 2022 (Two Papers — Now Separated)
Role: Baseline quantized architecture comparison and MCU deployment benchmark. CRITICAL: Your notes merged two separate papers — now separated below.

## Paper 3A — Ravaglia et al. (PULP/RISC-V, QAT/PACT)
Architecture
- 3 Conv1D blocks for complex datasets (UniMiB-SHAR, UCI HAPT, WISDM). Each block: Conv1D (filters 21–27, kernels K∈{7,15}) + Batch Normalisation + MaxPool (stride S=2). Terminated by a single FC layer.
- Parameter count: 0.05 kB to 23.17 kB after optimisation.
- Difference from your architecture: they use Flatten + single FC, and standard MaxPool. You use GlobalAvgPool, which is more quantization-friendly.
Quantization
- Method: Quantization-Aware Training (QAT) with PACT activation clipping + EdMIPS neural architecture search for mixed precision.
- Accuracy: No drop from quantization — sub-byte models showed +0.1% to +4% improvement due to regularisation effect.
- Best result on UniMiB-SHAR: 90.66% F1-score (86.24% Balanced Accuracy).
- Memory reduction: 72–91% smaller vs FP32.
Hardware

- Use their accuracy results (90.66% F1 on UniMiB-SHAR) for comparison only.
What They Did NOT Do
- Transfer learning: No — trained from scratch only. This is your gap.


## Paper 3B — DS-CNN/STM32 Paper (ARM Cortex-M, PTQ+QAT)
ACTION: Find this paper’s exact title and DOI and add it to Zotero as a separate entry [3B]. It is the most directly comparable to your MCU projection targets.
Architecture
- FCNs and Depthwise Separable CNNs (DS-CNNs). Your standard 1D CNN with GlobalAvgPool is simpler and arguably more quantization-friendly for INT4.
Quantization & Results
- Used both PTQ and QAT. Achieved INT8 with <1% accuracy drop on standard HAR datasets.
- Compressed to 10–30 KB depending on architecture.
- Did NOT test INT4 quantization.
MCU Hardware — THIS IS YOUR PROJECTION ANCHOR
- Deployed on STM32L476RG (Cortex-M4) and STM32F746ZG (Cortex-M7). These are exactly your projection targets.
- Use their latency data as a sanity check for your Table 4 projections.
What They Did NOT Do
- No fall-specific dataset — tested on UCI HAR only.
- No INT4 quantization.
- No transfer learning.



# Paper 4 — Energy-Efficient TinyML for Wearable Fall Detection (CNN-LSTM, 2024)
Role: Current SOTA to beat. Your results on SisFall are directly comparable to theirs.
## Their Best Numbers — Your Comparison Targets
- SisFall (zero-shot cross-dataset transfer): 98.3% Accuracy, 97.9% F1-score, 97.6% Sensitivity, 98.2% Precision.
- KFall (LOSO): 99.3% Accuracy, 98.97% F1-score, 99.36% Sensitivity, 98.60% Precision.
- Model: 21,434 parameters, 96.9 KB, full float32 (no quantization).
- You compare against their SisFall numbers since you train and test on SisFall directly.

## Hardware Deployment — Critical Correction

- They deployed on Seeed Studio XIAO ESP32-S3 (Xtensa architecture, NOT ARM Cortex-M).
- They had 8 MB PSRAM available and deployed the model in full float32 — no quantization at all.
- Measured latency: 113.6 ms per 4.0-second window.
- Measured power: 5.78 mA average.

## Latency Normalisation Warning

## The Actual Gap — Use This, Not the Old Sentence
- Their model requires 8 MB PSRAM (available on the ESP32-S3 but not on any standard Cortex-M device, which has 192–512 KB SRAM). They cannot deploy on a Cortex-M without quantization.
- They did not quantize at all. No INT8. No INT4. No size reduction.
- A 96.9 KB float32 model requires ~387 KB of memory just for weights in float32 — this exceeds standard Cortex-M4 SRAM. Their deployment is therefore not reproducible on the most common wearable MCU architecture.




# Paper 5 — Impact of Accelerometer Sampling Rate on Fall Detection (Sensors 2026)
Role: Justifies your 20 Hz preprocessing choice. Also provides a free secondary contribution (energy argument).
## The Core Finding — Your 20 Hz Justification
- Deep learning architectures peak at 20 Hz on SisFall. Rates above 50–100 Hz yield negligible improvement or degrade accuracy.
Accuracy on SisFall — CNN-LSTM model
- 10 Hz: 98.33%
- 20 Hz: 98.89% ← peak
- 50 Hz: 98.61%
- 100 Hz: 97.22%
Accuracy on SisFall — Pure CNN model (use this for your citation)

- 10 Hz: 97.78%
- 20 Hz: 97.22% ← use this figure
- 50 Hz: 97.22%
- 100 Hz: 95.83%

## Free Secondary Contribution — Energy Argument
- Dropping from 100 Hz to 20 Hz reduces sensor current by ~44%: from 2.616 mA to 1.459 mA (measured with a multimeter).
- Transmission payload reduced by 80% (15 KB → 3 KB per window).
- Trained model size dropped by ~62% at 20 Hz vs higher frequencies.
- ADD THIS TO SECTION 3.2: “Operating at 20 Hz additionally reduces continuous ADC current draw by approximately 44% compared to 100 Hz sampling [5], directly extending wearable battery life.”

## Additional Validation to Cite
- The 20 Hz finding was validated in a 7-day continuous monitoring wearable prototype test under real-life conditions. This makes it not just academically justified but practically confirmed.
- ADD: “This finding was further confirmed through a 7-day continuous monitoring prototype test under real-life conditions [5], supporting 20 Hz as the target sampling rate in our deployment pipeline.”

## Datasets and Models They Tested
- Primary dataset: SisFall. Cross-dataset validation: FARSEEING and Free From Falls (FFF).
- Models: CNN-LSTM, pure CNN (3 Conv layers + BN + Dropout + GAP + Dense), LSTM, k-NN, SVM.
- NOTE: Their CNN architecture differs from yours (they used GAP + Dense, you use GlobalAvgPool with a different block structure). Your quantized INT8 result at 20 Hz is still a completely new and valid data point.



# Paper 6 — TFLite Micro on Cortex-M (Warden et al., 2019)
Role: Establishes your MCU projection methodology. Confirms your model fits in Cortex-M4 SRAM.
## Projection Formula
- latency_ms = (your_model_MACs × cycles_per_MAC) / Clock_Frequency_Hz × 1000
- cycles_per_MAC: derive from their benchmark data. They report the VWW model takes 4,857,700 cycles on Cortex-M4 @ 96 MHz. Obtain the VWW MAC count from the literature and divide 4,857,700 by it to get cycles_per_MAC.
- Interpreter overhead: negligible (<0.1% for long-running models). Cycles are almost entirely dominated by math kernels.
## RAM Fit Confirmed
- VWW model total memory: 26.50 KB persistent + 55.30 KB nonpersistent = 81.79 KB, running on a Sparkfun Edge with 384 KB SRAM.
- Your INT8 model at ~83 KB is nearly identical in footprint. It comfortably fits within standard Cortex-M4 SRAM (192–512 KB).
- Footnote to include: ‘Low cycle counts depend on ARM CMSIS-NN libraries; reference kernels run approximately 4× slower. All projections assume CMSIS-NN kernel optimisation and full tensor fit within SRAM without external memory access.’

## Benchmark Platform Mismatch — Action Required




# Summary — All Corrections at a Glance

Notes are now clean. Start writing Section 3.1 of your paper using the draft sentences above.