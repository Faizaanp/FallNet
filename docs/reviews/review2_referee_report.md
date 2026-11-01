Quick update: I've read the full manuscript and its figures, and I'm now writing up the two-pass review. The journal's submissions page is a portal rather than a published review form, so I used the standard criteria: originality, technical soundness, reproducibility, significance and clarity. I haven't independently verified the references.

# Referee report: "Transfer Learning and Quantization of TinyML Fall Detection on ARM Hardware"

## Summary of the submission
The paper pre-trains a ~19.6K-parameter CNN-SE-BiGRU ("FallNet") on UniMiB SHAR and fine-tunes it on SisFall. It compares this with training from scratch over six seeds. It then compares FP32, static INT8 and dynamic INT8 ONNX Runtime models on a Raspberry Pi 4. The headline findings are that pre-training gives no significant benefit and that INT8 is slower than FP32. The authors are commendably candid about several limitations, and negative results are worth publishing when they are rigorous. As written, the evidence does not support the conclusions.

## Pass 1: Holistic assessment

**Significance and fit.** The contribution is two null or negative results from a single configuration, a single source dataset and one runtime. The "TinyML" framing is not supported, because no experiment runs on a microcontroller. The only hardware is an overclocked Linux single-board computer running Python and ONNX Runtime. The title and keywords promise more than is delivered.

**Novelty.** The claim that the UniMiB-to-SisFall transfer "has never been properly studied" is an overclaim. The related work cites no fall-detection-specific transfer-learning studies. Refs. 4, 22 and 23 are generic. The architecture is a standard assembly of known blocks with no ablation or baselines.

**Soundness.** There are three structural problems:
1. The quantization conclusion is probably an artifact of how the models were quantized (see 2.3).
2. The statistics cannot support "no transfer advantage" (see 2.2).
3. The tables contradict each other (see 2.1).

**Clarity.** The writing is understandable but has grammatical errors, broken section numbering and formatting artifacts.

## Pass 2: Detailed technical review

### 2.1 Internal inconsistencies
- **Table II vs. Table III.** The "with pre-train" window-level model has sensitivity 0.764, specificity 0.921 and precision 0.752. The FP32 model in Table III has 0.611, 0.971 and 0.867. At trial level the same pair gives F1 0.9757 against 0.9892. The text never says which model Table III evaluates, so the two cannot be reconciled. Fig. 3 suggests a different checkpoint or operating point, because validation sensitivity there sits around 0.58–0.61.
- **Table IV vs. Table III.** F1 for INT8 is 0.6963 in Table IV and 0.7111 in Table III. Table IV shows an INT8 F1 drop of about 0.018 relative to FP32, with sensitivity down from 0.622 to 0.598. That contradicts "almost identical to FP32".
- **Parameter count.** The text says 19,631 parameters for the 17-class head and 19,935 for the binary head. A binary head has fewer parameters than a 17-class one, so this is inverted. Fig. 1 also says ~19.6K for the binary head.
- **Table I.** It bolds FallNet's trial-level accuracy (99.03%), which is the INT8 figure. It sets that against other papers' window-level or pre-impact figures obtained on different protocols and hardware, and contrasts a 0.50 ms Pi latency with MCU latencies. The text says the work "does not claim to outperform" prior work, but the table is built to suggest it does.
- **Overclocking.** The limitations paragraph says 1800 MHz "could be causing... a higher latency". Overclocking lowers latency, so the logic is reversed.
- **Future work.** QAT is proposed "to preserve F1", but F1 was already preserved. The latency problem is a kernel and runtime issue, which QAT does not address.
- **Hardware.** "STM32F4 at 80 MHz" is odd, since that clock belongs to the L4 family. The F4 parts typically run at 168–180 MHz.

### 2.2 Statistical design
- Six seeds give a Wilcoxon test with a minimum attainable two-sided exact p of 0.031. The test has almost no power, and a non-significant p-value does not show "no advantage". Equivalence tests (TOST) or confidence intervals on the paired differences are needed.
- I computed the exact p-values attainable at n = 6 without ties. Values of 0.25 and 0.50 are not among them. Please state how ties and zeros were handled and which implementation was used.
- It is unclear whether the seed changes only initialization or also the subject split. If the split is fixed, the variance excludes subject variability, which is the dominant source in SisFall.
- Fig. 3 shows the from-scratch model ahead of the pre-trained one on validation F1 for most of the fine-tuning run, and validation F1 is still rising at epoch 50. Training length is fixed and convergence is not demonstrated.
- The "reversal" across aggregation levels is smaller than one standard deviation of the paired differences. The proposed mechanism (isolated transition frames being reassigned) is untested speculation.
- The "depends on data alignment" claim has no alignment analysis behind it.
- I recommend leave-subject-out or k-fold subject-wise cross-validation, ≥10–30 seeds, and bootstrap CIs over subjects.

### 2.3 Quantization experiment (the key validity threat)
- FP32 weights are 75.6 KB and "INT8" weights are 49.3 KB, a 1.5× reduction rather than ~4×. This strongly suggests the BiGRU, which holds most of the parameters, remained in FP32. ONNX Runtime's quantizer has limited recurrent-operator support. The "INT8" models are then mostly FP32 with quantize/dequantize nodes inserted at the boundaries. That would explain the slowdown without any need for the paper's conclusion that "integer quantization may introduce overhead for extremely small models". Please list which operators were actually quantized.
- The description of INT8-DR ("only weights are quantized, activations remain floating-point") does not match ORT dynamic quantization. ORT quantizes activations dynamically at runtime, and the per-call min/max computation is a likely cause of the 0.912 ms latency.
- The Cortex-A72 is ARMv8.0 and lacks the SDOT/dot-product instructions of ARMv8.2 and later. This is a well-known reason for weak INT8 speedups on the Pi 4. Testing a Pi 5 (A76), TFLite with XNNPACK, or ORT with different settings would separate hardware from framework effects.
- Missing details:
  - batch size
  - intra-op threads (single-thread would likely change tiny-model latency a lot)
  - graph-optimization level
  - warm-up
  - calibration method and size
  - per-channel vs. per-tensor
  - QDQ vs. QOperator format
  - activation and weight types
  - whether the timer covers Python and NumPy overhead
- Table IV has an undefined † on the 1.394 ms P99, and the std column is ambiguous between within-run and across-run. The reported means and tails (mean 0.399 ms, P95 0.571 ms) suggest a heavy tail.

### 2.4 Power, memory and MCU claims
- Power is a linear interpolation between published idle and peak figures. It comes out at 4.94–4.95 W for every variant, so "energy per inference" is just latency times a constant and adds no independent information. Cite hardware measurement (a USB power meter or INA219), or drop the energy claims. Please also check that ref. 18 actually validates this specific method.
- RSS of ~53 MB measures the Python and ORT runtime, not the model. It says nothing about MCU-relevant RAM (peak activation memory). RQ2 promises "memory requirements", and this does not deliver them.
- The 2 cycles/MAC assumption in Table V is unjustified and ignores the GRU's activation functions. The authors themselves say the real latency is probably "significantly higher". A projection that is acknowledged to be a lower bound should not be listed as a contribution or called "reasonable for real-time applications". Either measure on a real MCU or remove it. Ref. 30 (CMSIS-NN) is not cited in the text.

### 2.5 Data and methods
- **Preprocessing.** The paper gives no stride and no overlap. "Positive windowing only" is unclear. The labeling rule ("close to the peak acceleration magnitude") is not specified. There is no treatment of the differences between the datasets:
  - UniMiB: smartphone in trouser pocket, 50 Hz, different units
  - SisFall: waist-worn ADXL345, 200 Hz
  - how channels, axes, units and gravity were aligned
- **UniMiB SHAR already contains fall classes.** It is therefore not "general HAR" as presented, and this should be discussed.
- **Subject split.** The paper does not say which subjects are in the train, validation and test sets, or how many. It does not report young versus elderly performance or the class counts behind the 788 trials. Fig. 4 shows about 5,950 test windows with ~23% fall prevalence.
- **Window-level operating point.** Sensitivity of roughly 0.61 at window level is weak for a fall detector. The ≥2-consecutive-windows rule hides this and may flatter trial-level numbers. Only a fixed 0.5 threshold is reported. Add ROC/PR curves, AUC, and false alarms per hour of ADL data.
- **Fine-tuning.** It uses one protocol with identical hyperparameters and no frozen layers, and no tuning of LR or freezing strategy. The conclusion that pre-training does not help cannot be generalized from this.
- **Baselines.** There are no baselines (plain CNN, LSTM, or the Duan et al. model on the same split), so 88% window accuracy cannot be judged. There is also no ablation of SE, BiGRU and depthwise blocks.
- **Reproducibility.** There is no code or data availability statement, and the optimizer, LR, epochs, batch size, loss and imbalance handling are not given.

### 2.6 Presentation
- Section numbering is broken: Methods and Results are both "2", and Related Research is unnumbered.
- Tables III and IV have empty trailing columns, and there is a stray "Future Direction: ** **".
- References are not cited in order of appearance ([19]–[21] come first).
- "Discussion of finding" should be "Findings", and several sentences are garbled (notably the last sentence of the third conclusion paragraph).
- The privacy argument for on-device detection is weak for wearable accelerometers.

## Required revisions (priority order)
1. Reconcile Tables II, III and IV and state exactly which checkpoint and seed each reports.
2. Verify which operators were quantized and re-run the quantization study with the recurrent layer genuinely quantized, or with a different runtime. Re-test with single-thread settings and a dot-product-capable CPU.
3. Replace "no effect" claims with equivalence testing or CIs, add subject-wise cross-validation, and increase seeds.
4. Run on an actual MCU, or remove the MCU projection from the contributions. Replace the estimated energy with measured power.
5. Add baselines and a full description of the data and preprocessing, plus the training and quantization settings and a code link.
6. Fix Table I (a fair comparison or none), the title and abstract framing, the parameter-count and overclocking errors, and the formatting.

## Recommendation: **Major revision**

The topic is relevant, and the honesty about limitations and the negative-results framing are valuable. However, the headline quantization finding is probably an artifact of partial quantization, the transfer conclusion is under-powered, and the reported numbers are mutually inconsistent. Reject is not warranted, since the problems are fixable with additional experiments. If the revision does not substantively address items 1–4, I would recommend rejection.