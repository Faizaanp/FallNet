# Third pass: a re-audit of figures, arithmetic and claims

This pass checked the figures against the text, recomputed the architecture arithmetic, and compared every headline claim with its evidence. It surfaced several problems the first two passes missed, and it strengthens the main quantization concern.

## New findings

**1. The quantization result is almost certainly explained by the BiGRU staying in FP32.** I computed the parameters from Fig. 1:

- The BiGRU (input 72, hidden 18, two directions) has 2 × 3 × (72·18 + 18·18 + 36) ≈ **9.9K parameters**, about half the model.
- It also accounts for roughly **194K of the ~400K MACs**, again about half.
- If the GRU stays FP32 (≈39.7 KB) and the rest becomes INT8 (≈9 KB), the "INT8" weights should total **≈49 KB**. The paper reports **49.3 KB**.
- A fully quantized model would be ≈19 KB, which is exactly what Fig. 1 claims ("~19 KB INT8").

So Fig. 1 describes a model that was never actually produced. The "INT8" model is half FP32 with quantize/dequantize nodes spliced in, and the paper's main conclusion about integer quantization on tiny models does not follow from it.

**2. Possible BiGRU implementation flaw.** Fig. 1 says "Take Last Step x_{T/4}" on the BiGRU output. In a bidirectional GRU, the backward direction's output at the last time step has seen only one input sample. The correct summary is the final forward hidden state concatenated with the final backward hidden state (`h_n`), or pooling over time. If the code really slices `out[:, -1, :]`, the "bidirectional" benefit is largely lost, and this may explain the weak window-level sensitivity of ~0.61.

**3. The source model is under-trained.** In Fig. 2, validation accuracy is still rising at the "best" epoch 48 of 50 and has reached only ~83% on 17 classes. A weak source model is a plausible reason for "no transfer", independent of dataset mismatch.

**4. Fig. 3 shows the scratch model ahead on validation F1 for most of fine-tuning.** Validation F1 is still rising at epoch 50, and validation loss bottoms around epoch 20 and then rises. The caption says "vertical lines mark best epochs", but there are none in the figure.

**5. Fixed-threshold comparison is confounded.** In Table II, scratch has higher sensitivity (0.81 vs 0.76) and pretrained has higher specificity and precision. That pattern is consistent with the two models simply sitting at different points on the same ROC curve. Comparing them at a fixed 0.5 threshold cannot distinguish "better model" from "different calibration".

**6. The parameter counts are swapped.** The text assigns 19,631 to the 17-class head and 19,935 to the binary head. From Fig. 1 the 17-class head is larger, so the assignment should be reversed. The fix is a typo correction, but it has to be made.

**7. Figure hygiene.** Fig. 2 has Jupyter UI remnants ("+ Code", "+ Markdown") and a clipped y-axis label. Fig. 4 doesn't say which seed it shows. It reports F1 of 0.7516 and 0.7577, which differ from the Table II means.

**8. The earlier inconsistencies hold.** I rechecked every Δ in Table II against its component means and they are arithmetically consistent. The discrepancies are between tables (II vs III vs IV), not within them.

## Revised verdict

**Major revision.** The recommendation is unchanged, but the reasoning is sharper. The two flagship claims (no transfer benefit, quantization doesn't help) each rest on an experimental flaw that can be fixed. A corrected version could become a useful negative-results paper.

# What needs to be fixed, in detail

## Priority A: results that currently invalidate conclusions

### A1. Rebuild the quantization experiment
This is the single most important fix.

1. **Audit the quantized graph.** Open each `.onnx` in Netron, or count `node.op_type` and the dtypes of initializers with a short script. Report which operators are INT8 and which remain FP32.
2. **Get the GRU actually quantized.** Options, in order of effort:
   - Re-implement the GRU as explicit `MatMul`/`Gemm` operations (a manual GRU cell, unrolled over 20 steps) before export, so the ONNX quantizer sees ordinary quantizable ops.
   - Use the QDQ format (`quantize_static` with `QuantFormat.QDQ`, per-channel weights) and check the resulting graph.
   - Cross-check with a second toolchain that handles recurrent layers (TFLite/LiteRT full-integer, or ST Edge AI, which handles GRUs).
3. **Correct the INT8-DR description.** ORT dynamic quantization quantizes activations at runtime, not only weights. State this accurately and attribute its slowness to the runtime min/max computation if the profiler confirms it.
4. **Profile instead of speculating.** Use `SessionOptions.enable_profiling = True` and report per-operator time. A table of "time in Conv / GRU / QuantizeLinear / DequantizeLinear" would turn your hypothesized overhead into evidence.
5. **Test the hardware explanation.** The Cortex-A72 lacks the ARMv8.2 dot-product instructions that make INT8 fast. Repeat on a Pi 5 (Cortex-A76) if you can, or at least discuss this explicitly.
6. **Report the full benchmark configuration:**
   - batch size 1
   - `intra_op_num_threads` (run both 1 and 4)
   - graph optimization level
   - warm-up runs (≥100)
   - what exactly is inside the `perf_counter` window (ideally `sess.run` only, with `io_binding` to exclude copies)
   - calibration method (MinMax vs Entropy), calibration set size, per-channel or per-tensor, and activation and weight dtypes

Be prepared for either outcome. If properly quantized INT8 is faster, the paper's story changes, and that is fine. If it is still slower, you will have a defensible result with a mechanism.

### A2. Reconcile all numbers
Make one script generate every table from saved per-seed predictions (logits and labels).

- State the **checkpoint rule** (best validation F1, best validation loss, or last epoch) and use it everywhere. Table III's sensitivity (~0.61) matches late-epoch validation behavior in Fig. 3, while Table II's differs.
- State **which model** (pretrained or scratch, which seeds) feeds Tables III and IV.
- Verify that Pi outputs match host outputs for the same inputs. Table IV's F1 values differ from Table III's for the same variants.
- Rewrite the "within 1%" claim. Accuracy is a poor headline metric at ~23% fall prevalence. Quote F1 and sensitivity, and note that INT8's F1 in Table IV drops ~0.018.

### A3. Check and fix the BiGRU readout
Inspect the forward pass. Replace last-timestep slicing with `h_n` concatenation (both directions), mean pooling or attention pooling. Re-run everything, because this could change all downstream numbers.

## Priority B: the transfer-learning conclusion

### B1. Replace "no significant difference" with proper inference
With n = 6, the exact two-sided Wilcoxon cannot go below p ≈ 0.031, so the test cannot support a claim of no effect.

- Use **subject-wise k-fold cross-validation** (SisFall has 38 subjects; group by subject, stratify young vs. elderly), repeated over several seeds. This also captures the dominant variance source.
- Report **paired differences with 95% bootstrap CIs** (resampling subjects).
- To claim "no meaningful effect", pre-specify an **equivalence margin** (e.g., ±0.02 F1) and run a TOST test.
- Choose **one primary endpoint** (e.g., trial-level F1) and treat the rest as secondary, which also resolves the multiple-testing issue.
- Explain the p-values of 0.25 and 0.50, which are not attainable by the exact test at n = 6 without ties. State the implementation and how ties and zeros were handled.
- State whether seeds change the data split or only initialization.

### B2. Compare threshold-free
Add AUROC and AUPRC, and compare models at a matched operating point (for example, the threshold at which validation sensitivity is 95%). This removes the calibration confound.

### B3. Make the transfer experiment a fair test
- **Train the source model to convergence.** Fig. 2 shows it is still improving at epoch 48.
- **Try more than one fine-tuning recipe:** full fine-tuning, frozen CNN, linear probe, and a lower learning rate for pretrained layers. One recipe with identical hyperparameters is not enough to conclude "pre-training doesn't help".
- **Add low-data regimes** (10%, 25%, 50% of the SisFall training subjects), where transfer typically shows up.
- **Document data alignment between UniMiB and SisFall:** resampling (50 Hz → 20 Hz), units (g vs. m/s²), gravity handling, axis mapping, window length (UniMiB samples are 3 s; yours are 4 s), and sensor placement (trouser pocket vs. waist).
- **Fix the "general HAR" claim.** UniMiB SHAR contains fall classes, so the pre-training task is not purely general activity recognition.
- **Add a control source** closer to SisFall (e.g., KFall, also waist-worn). This makes the "domain mismatch" explanation testable rather than asserted.
- Remove or test the mechanistic explanation ("isolated transition frames reassigned"). One way to test it is to analyze which windows flip between the two models.

## Priority C: methodological completeness

### C1. Data, labels and evaluation protocol
Specify:
- the windowing stride and overlap
- the exact "Fall" labeling rule around the acceleration peak (and what "positive windowing only" means)
- subject IDs per split
- the number of positive and negative trials in the 788
- performance by age group

Also report:
- false alarms per hour of ADL data
- per-ADL-type error analysis (sitting down, jogging and stairs are classic false-positive sources)
- ROC/PR curves

State whether the ≥2-consecutive-windows rule was tuned on validation data. Discuss window-level sensitivity ~0.61. It is clinically weak, and trial-level aggregation hides it.

### C2. Baselines and ablations
Without these, nobody can tell whether FallNet is any good. On the same split, train:
- a plain 1D-CNN
- a CNN-LSTM resembling Duan et al.
- a classical baseline (threshold or SVM/RF on engineered features)

Add component ablations (without SE, without BiGRU, standard vs depthwise convolution) with parameter and MAC counts.

### C3. Reproducibility
Add a full hyperparameter table (optimizer, LR schedule, batch size, epochs, early stopping, loss, class-imbalance handling, augmentation, dropout), software versions, a code and split-file link, and a data availability statement.

## Priority D: hardware and energy claims

### D1. Power
The 4.94–4.95 W figure is nearly constant across variants because it is interpolated from TDP, so energy is just latency × constant. Either:
- measure with a USB power meter or INA219/Monsoon, subtract idle, and report incremental energy per inference, or
- drop energy as a finding and discuss it only qualitatively.

Also verify that ref. 18 actually validates this specific method.

### D2. Memory
RSS of ~53 MB measures Python + ORT, not the model. Replace it with MCU-relevant numbers: weight bytes plus peak activation bytes (computed analytically or from the runtime's memory profile).

### D3. Overclocking and thermals
- Fix the reversed sentence: overclocking lowers latency, so it cannot explain higher latency.
- Report whether the Pi throttled (`vcgencmd get_throttled`) and the cooling used.
- Add a stock-clock (1500 MHz) run, which makes the overclock caveat unnecessary.

### D4. MCU projection
Pick one:
- **Measure it.** Deploy via ST Edge AI or TFLite Micro on an actual Cortex-M4/M7 board and read the DWT cycle counter.
- **Remove it** from the contributions, or present it as a purely analytical MAC budget.

If you keep it, note that the GRU is about half the MACs, so the missing CMSIS-NN GRU kernel matters a great deal. The 2 cycles/MAC assumption needs justification, and the STM32F4 at 80 MHz should be corrected to the actual part and clock. Cite ref. 30 in the text.

## Priority E: framing, related work and presentation

- **Title and framing.** "TinyML" and "ARM Hardware" over-promise for a Raspberry Pi 4 study. Something like *"Does Cross-Domain Pre-training or Post-Training Quantization Help a Tiny CNN-BiGRU Fall Detector? An Empirical Study on Raspberry Pi 4"* is more honest.
- **Contributions.** Remove or reword #4 (an unvalidated projection is not a contribution), and tone down #3 ("against popular belief") until A1 is done.
- **Table I.** Remove the bolding, or split it into "reported by original authors; not directly comparable" and drop the implied ranking. It mixes zero-shot with in-domain training, window-level with trial-level metrics, pre-impact with post-impact detection, and MCU with SBC latency. It also contradicts the "does not claim to outperform" statements.
- **Related work.** Add fall-detection-specific transfer and cross-dataset studies, and literature on quantizing recurrent networks. Replace "has never been properly studied" with a measured statement. Check that refs. 25 and 33 really support the sentences they are attached to.
- **Fig. 1 vs. Table III.** Resolve "~19 KB INT8" against 67.8 KB (file) and 49.3 KB (weights).
- **Parameter counts.** Swap the 19,631 and 19,935 assignments.
- **Figures.** Add the missing vertical lines in Fig. 3 or fix the caption, clean the Fig. 2 artifacts, and name the seed in Fig. 4.
- **Tables.** Define the † in Table IV, delete the empty trailing columns in Tables III and IV, and fix the duplicate "*" notes in Table I.
- **Numbering.** Number the sections consistently, since Methods and Results are both "2" and Related Research has no number. Order references by first appearance.
- **Language.** Fix the garbled sentences, especially in the Conclusion and the Introduction. Remove stray markup ("** **").
- **Conclusion.** Align it with the corrected evidence. In particular, QAT is not a remedy for a runtime-kernel latency problem, and F1 was already preserved, so rethink that rationale.

## Suggested order of work

1. A3 (BiGRU readout check), since it may change everything.
2. A1, then A2 (quantization rebuild, then regenerate all tables).
3. B1–B3 (statistics and transfer redesign).
4. C and D (completeness, power, memory, MCU decision).
5. E (framing and presentation), plus a point-by-point response letter, with one response per numbered issue in the report above.

If you'd like, I can draft the code for the manual GRU export and ORT quantization audit, the subject-wise CV and TOST analysis script, or the response-to-reviewers template.