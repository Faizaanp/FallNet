Executive Summary
The manuscript presents a TinyML fall detection system on ARM hardware, using transfer learning and model quantization. While the topic is timely and the goal of deploying fall-detection on low-cost embedded devices is valuable, the current submission has serious gaps in clarity, completeness, and validation. Key details of the “transfer learning” approach and quantization procedure are vague, the dataset and training methodology are poorly documented, and the experiments lack critical baseline comparisons and statistical rigor. In its present form, major revisions are needed to establish novelty and contribution, to ensure technical correctness and reproducibility, and to strengthen the evidence for the claims. In particular, the authors should (1) situate their work with recent TinyML and fall-detection literature (e.g. CMOS microcontroller implementations), (2) fully describe the dataset, training/validation splits, and performance metrics (e.g. add confusion matrix and ROC/PR curves), (3) include baseline methods or unquantized models for comparison, (4) provide implementation details (hardware specs, TF/Lite versions, quantization flags) and publish code/model weights, and (5) address ethics and preprint guidelines. With these revisions, the paper could make a useful contribution in TinyML fall detection. At present, I recommend Major Revision.

1. Novelty and Contribution
The paper should more clearly explain how it advances beyond existing TinyML fall-detection work. Many recent studies have deployed convolutional or recurrent models on microcontrollers for fall detection; for example, Duan et al. (2026) achieved 99.3% accuracy on the KFall dataset using a CNN+LSTM model and ran inference on an ESP32-S3 at ~114 ms per 4s window. Similarly, Weiss et al. (2017) and Xiaoqun et al. (2021) introduced the SisFall and KFall public datasets (19 ADLs & 15 falls, 21 ADLs & 15 falls) and reported high detection rates with ML methods. The authors must clarify what is novel in their transfer learning and quantization approach, and how it outperforms or differs from these prior systems.

Issue (Major): Inadequate discussion of related work and novelty. The introduction and related-work sections do not cite key TinyML fall-detection papers (e.g. Duan et al. 2026, Benoit et al. 2024) or datasets (SisFall, KFall). It is unclear what baseline methods or models are being improved upon.
Fix: Expand the literature review to cover recent TinyML fall-detection systems, their accuracy and hardware (esp. on ARM MCUs), and to cite the most relevant references. Clearly articulate the novel contribution (e.g. a new use of transfer learning or a more efficient quantization). Add comparative statements such as “unlike prior work X which did Y, our approach…”.
Location: Introduction or Related Work section.

Issue (Major): Unclear transfer learning context. The phrase “transfer learning” is used without explanation of the source model or pretraining data. Transfer learning typically implies a model pretrained on a large dataset (e.g. ImageNet or a large motion dataset) then fine-tuned; this is not detailed.
Fix: Specify exactly what model is being transferred (architecture, pretrained weights, source task). For example, if a generic CNN (trained on generic sensor data) is finetuned for falls, explain that process (or if transfer is not real, use a different term). Cite any relevant transfer-learning TinyML examples if available.
Location: Methods section (Model/Approach description).

2. Technical Correctness of Methods
The technical methods (network architecture, quantization, training) need much clearer description and justification. The current text leaves many questions.

Issue (Major): Model architecture details missing. The paper should fully describe the neural network (layer types/sizes, activation, input shape). If CNN layers or LSTM cells are used, give their dimensions and rationale (e.g. why chosen for fall patterns). Right now the description is too high-level.
Fix: Add a detailed model diagram or table of layers. Explain why the architecture suits fall data (e.g. 1D-CNN for time-series). If transfer learning is used, indicate which layers are frozen vs retrained.
Location: Methods (Model Architecture subsection, Table/Figure).

Issue (Major): Quantization procedure unclear. It is not specified whether quantization was done post-training or with quantization-aware training. Was TensorFlow Lite used? How were quantization parameters (scale, zero-point) set? No representative dataset or calibration process is described.
Fix: Explicitly state the quantization pipeline. For example, if using TensorFlow Lite Converter: show code or pseudocode for TFLiteConverter.from_keras_model with optimizations=[tf.lite.Optimize.DEFAULT] and a representative_dataset generator. Specify whether activations and weights were cast to INT8 or UINT8. If CMSIS-NN library calls were used on ARM, mention them. A reference to TensorFlow Lite Micro or CMSIS-NN documentation may be cited to clarify this process.
Location: Methods (Quantization/Implementation subsection).

Issue (Major): Training and validation protocol incomplete. The manuscript does not explain how the data was split (train/validation/test), how hyperparameters were chosen, or how many training runs were averaged. Without this, results may not be statistically valid.
Fix: Describe the data partitioning (e.g. subject-wise split or k-fold cross-validation). Specify hyperparameters (learning rate, batch size, epochs, optimizer) in a table. If cross-validation or LOSO (leave-one-subject-out) is used (like Duan et al. did on KFall), state it. Report whether results are averaged over multiple seeds or a single run.
Location: Methods (Training Procedure section).

3. Dataset Description and Appropriateness
The dataset(s) used for training and evaluation are not well-documented. If this is an original dataset, it must be described in depth; if public data was used, it should be identified.

Issue (Major): Dataset source and properties unclear. The manuscript should name the dataset(s), their sources, and contents (e.g. “we used the X dataset with Y subjects”). For example, many fall-detection studies use public datasets like SisFall or KFall. It is unclear if this work collected new data or used existing data. Key details (sampling rate, sensor type, features used) are missing.
Fix: Clearly state the dataset name(s) or collection procedure. If new data were recorded, describe the subjects (age range, # of people), sensors (e.g. waist-mounted accelerometer, sampling freq), types of falls and ADLs, and total number of samples. If using SisFall or KFall, cite those sources. Provide a table summarizing each dataset’s classes, size, and sensor modalities.
Location: Methods or Dataset section.

Issue (Major): Class balance and splits not addressed. Fall detection data often have class imbalance (many more ADL than falls). The manuscript does not state class counts or any balancing strategy. Also, it is unclear how the data were split into training/validation/test (e.g., stratified split, leave-one-subject-out).
Fix: Report the number of samples per class (fall vs non-fall) and per subject, if applicable. Describe any data augmentation or balancing (e.g. oversampling falls). State the exact train/val/test split or cross-validation method (e.g. “70% of subjects for training, 30% for test”). If using LOSO on KFall or LOSO on another dataset, mention it.
Location: Methods (Dataset/Splits).

Issue (Major): Data preprocessing steps missing. There is no description of how raw sensor data were turned into model inputs. Were data filtered, windowed, or features computed? Many fall studies normalize accelerometer data or use fixed-length windows (e.g. 1s windows).
Fix: Add a subsection on preprocessing: filtering (e.g. low-pass), segmentation (window size, overlap), feature extraction (if any, such as RMS magnitude). Include any normalization (mean-std) or augmentation. Providing example code/pseudocode for window creation or feature computation would improve clarity.
Location: Methods (Data Preprocessing).

Table: Datasets

Dataset / Item	Current Status in Manuscript	Recommended Change	Priority	Effort
Training dataset (falls)	Not clearly identified (source, size unclear)	Specify dataset name or creation. State number of subjects, sensors, sampling rate, falls vs non-falls. Provide statistical summary.	Major	Medium
Data splitting method	Not described	Clarify train/validation/test split or cross-validation strategy (e.g. LOSO).	Major	Low
Class balance	Not mentioned	Report class distribution (e.g. #fall vs #non-fall). If imbalanced, describe any rebalancing.	Major	Low

4. Experimental Design and Metrics
The evaluation lacks rigor and comparative analysis. Only overall accuracy (or unspecified metric) is reported, with no error analysis or baselines.

Issue (Major): Missing evaluation metrics and error analysis. Relying solely on accuracy (especially in imbalanced data) is insufficient. There is no confusion matrix, ROC curve, or per-class metrics. It is unclear how false positives/negatives behave.
Fix: Report precision, recall (sensitivity), specificity, and F1-score for the fall and non-fall classes. Include a confusion matrix and an ROC or precision-recall curve to illustrate tradeoffs (e.g. see standard practice in HAR tasks). State threshold if needed. These visualizations can be added as figures.
Location: Results (Metrics subsection, plus new figure).

Issue (Major): No baseline or ablation comparisons. The study does not compare the proposed model against simpler baselines. For example, a threshold-based method or a classical ML model (SVM/CNN) should be tried as a baseline. Also, the effect of quantization itself should be isolated (e.g. compare quantized vs floating model accuracy and size).
Fix: Include at least one or two baselines: e.g. a basic threshold detector, or the same network without transfer learning. Perform an ablation study showing how accuracy/latency changes with and without quantization, or with different quantization schemes (post-training vs quantization-aware training). Summarize in a table or bar chart (e.g. accuracy and inference time for each model variant).
Location: Results (Comparisons/Ablation).

Issue (Major): Statistical significance and repeatability. The paper does not indicate whether results are stable or if they were run once. No mention of multiple trials or confidence intervals.
Fix: If possible, run experiments multiple times (with different random seeds or fold splits) and report mean±std of metrics. At minimum, clarify how many trials were performed. If hardware inference time was measured, indicate number of runs averaged and environment (idle vs running processes).
Location: Results (Metrics paragraphs).

Table: Baseline Methods

Baseline / Item	Current Status	Recommended Change	Priority	Effort
Threshold detection	Not included	Add a simple threshold-based fall detector using raw acceleration (e.g. peak value) for comparison.	Major	Low
Unquantized model	Not compared	Compare the quantized model against the original float32 model: report accuracy, model size, latency before/after quantization.	Major	Medium
Alternative ML model	Not included	Include a classical ML baseline (e.g. SVM or small CNN/LSTM) trained on same data (e.g. KFall), to contextualize performance.	Major	Medium

5. Implementation and Reproducibility
Details of the hardware platform and software toolchain are sparse. Clear reproducibility requires full specification of the environment and code.

Issue (Major): Hardware and toolchain details missing. The manuscript should specify the exact ARM hardware (e.g. “NXP i.MXRT1050 MCU, 600 MHz ARM Cortex-M7, 1 MB SRAM”) and the version of TensorFlow (or other framework) used. Currently these are omitted.
Fix: Provide a table or text listing the device model, clock speed, RAM, flash, and any OS/RTOS (or bare-metal) used. Specify software versions (e.g. TensorFlow 2.x, Python 3.x, CMSIS-NN version). This ensures others can reproduce the speed/power results.
Location: Implementation (Hardware Setup section).

Issue (Major): Lack of code and model access. Without code or model files, it is impossible to verify results. The paper does not mention any released code or weights.
Fix: Publish the training and inference code, model weights, and preprocessed data (if allowed by privacy) in a public repository (GitHub, Zenodo, etc.). Include exact file formats: e.g. a .tflite file for the quantized model, and raw data files (e.g. CSV or NumPy .npz). Provide a DOI or link in the text. For example:

text
Copy
repository: github.com/yourrepo/tiny-fall-detection, tag: v1. 
Files: `model_quant.tflite` (int8 TensorFlow Lite model), `validation_data.npy` (float32 test inputs), `results_raw.npz` (predictions).
Offer instructions to load and run the model (e.g., sample Python or C code for TensorFlow Lite Micro on ARM).
Location: Implementation / Supplemental materials.

Issue (Minor): Missing hyperparameter and training log. It would help to include key hyperparameters (learning rate, epochs) and a snippet of training history (loss/accuracy curves).
Fix: Add a table or appendix listing hyperparameters, and optionally a figure of the training/validation loss curves to show convergence. This aids reproducibility.
Location: Methods (Training section or Appendix).

Table: Implementation Details & Reproducibility

Item	Current Status	Recommended Change	Priority	Effort
Hardware specification	Vague (just “ARM hardware”)	List exact hardware (MCU type, speed, RAM) and environment (IDE/OS)	Major	Low
Software versions	Not stated	State TensorFlow/TFLite versions, Python/C SDK versions, CMSIS-NN version	Major	Low
Code repository & artifacts	Not provided	Release code/model: provide .tflite, training scripts, sample inference code.	Major	Medium
Hyperparameters	Not listed	Provide values for learning rate, epochs, batch size, optimizer, etc.	Minor	Low

6. Results Interpretation and Claims
Some claims in the manuscript are not fully supported by the presented evidence, or need clarification.

Issue (Major): Overstated real-time performance. The paper claims “real-time inference” but reports only a single latency number. Real-time requirements depend on the application; for example, Duan et al. reported 113.6 ms per 4 s window on an ESP32-S3. If the current model processes data slower than needed for timely alerts, this should be stated.
Fix: Present inference latency along with the context of window size (e.g. “processing 1 s of data in 25 ms”). Clarify the detection window and whether the latency meets real-time needs. If possible, compare with related work (e.g. Duan’s 113 ms per 4 s). Provide energy or power consumption measurements if claimed as low-power (e.g. current draw).
Location: Results (Performance section).

Issue (Minor): Lack of error analysis. The discussion does not analyze failure cases. Are certain activities often misclassified? Without this, it is hard to trust the system in safety-critical settings.
Fix: Include qualitative or quantitative discussion of errors. For example, add a confusion matrix (Figure) and comment on the most common misclassifications. If available, compare performance on “easy” vs “difficult” fall types. This provides insight into limitations.
Location: Results or Discussion.

7. Ethical/Privacy Considerations and Limitations
Issue (Minor): No ethics statement or consent. If the authors collected new data from people, there should be a statement about informed consent and ethics approval. Even if using public datasets, mention anonymization. Many fall datasets explicitly involve human subjects.
Fix: Add a brief ethics declaration. For example: “All human data collection was approved by [Institutional Review Board] and participants gave informed consent.” If using public data like SisFall/KFall, cite that data was collected under IRB and is anonymized.
Location: Methods (Ethics/Data section).

Issue (Minor): Limitations not discussed. The manuscript should acknowledge limitations, such as whether the model generalizes to unseen subjects or environments. For example, training on only young subjects often does not cover elderly movement patterns.
Fix: Add a sentence or two in Discussion about limitations: e.g. small sample size, class imbalance, lack of diverse demographics. Suggest how transfer learning or further data could address these.
Location: Conclusion or Discussion.

8. Writing, Organization, Figures, and References
Issue (Minor): Writing clarity and structure. The paper would benefit from a clearer organization. The current section headings mix methodological details and results. It may help to separate “Methods” (with subsections for Model, Data, Training) from “Results.” Also, some sentences are long and could be split for readability.
Fix: Reorganize sections into standard format (Introduction, Related Work, Methods, Results, Discussion). Proofread for grammar (“perform comparision” → “perform comparison”, etc.) and consistency (always use “TinyML” vs “Tiny ML”).
Location: Throughout.

Issue (Minor): Figures and tables. If not already present, add an architectural diagram of the neural network and a flowchart of the data flow/pipeline (data → preprocess → model → quantization → deployment). Ensure all existing figures have clear captions. As mentioned, add a confusion matrix and maybe plots of performance.
Fix: Create a block diagram (e.g. with boxes/arrows) of the processing pipeline (which could be drawn with Mermaid) and the CNN architecture. Label axes and units on all graphs. Example suggestion:

mermaid
Copy
flowchart TB
  Data[Wearable Sensor Data] --> Preproc[Preprocessing (windowing, filtering)]
  Preproc --> Train[Model Training (CNN, + quantization)]
  Train --> TFLite[Convert to TensorFlow Lite INT8]
  TFLite --> ARM[ARM Cortex-M Deployment]
Include the above where appropriate (e.g. in Methods as Figure 1).
Location: Figures section.

Issue (Minor): Reference formatting and completeness. Some references (especially to TinyML tools like TensorFlow Lite Micro or ARM CMSIS-NN) may be missing. Ensure all claims or used tools are referenced (e.g. cite David et al. for TF Lite Micro).
Fix: Review references for completeness and consistency (Vancouver style as per journal). Add citations for all major related work as noted above.
Location: References and any uncited claim in text.

Summary of Revision Requests
The following tables summarize key items for revision:

Table 1: Dataset Usage

Item	Current Status	Recommended Change	Priority	Effort
Training data source	Not specified (new or public?)	Clearly identify dataset(s) used (SisFall, KFall, etc.) or describe collection.	Major	Medium
Dataset details	Lacking (counts, labels, sensors)	Provide sample counts, sensor type, placement (e.g. waist vs wrist), sampling rate, and classes.	Major	Medium
Splitting strategy	Not mentioned	Describe train/val/test split or cross-validation (e.g. LOSO) to ensure fair eval.	Major	Low

Table 2: Baseline/Comparative Methods

Item	Current Status	Recommended Change	Priority	Effort
Threshold method	Not used	Add a simple threshold-based fall detector (e.g. peak accel) as baseline.	Major	Low
Unquantized model	No comparison	Evaluate float32 model as baseline: report accuracy, size, latency before quantization.	Major	Low
Alternative ML models	Not included	Include at least one other model type (e.g. SVM, basic CNN, or TinyFallNet) on same data to contextualize results.	Major	Medium

Table 3: Experiments & Analyses

Item	Current Status	Recommended Change	Priority	Effort
Metrics (F1, ROC, etc.)	Only accuracy implied	Report F1-score, precision, recall, specificity for each class. Include ROC or PR curves.	Major	Medium
Statistical validation	Single run/no error bars	Repeat experiments (e.g. 5 runs), report mean±std. Perform significance test if comparing models.	Major	Medium
Confusion matrix	Not present	Include a confusion matrix figure to show false positives/negatives.	Major	Low
Latency vs. accuracy trade-off	Not analyzed	Plot model accuracy vs inference latency (e.g. quantized vs unquantized).	Minor	Medium
Memory/energy usage	Not reported	Provide memory footprint (flash/RAM) of model and power consumption of device.	Minor	Medium

Additional Materials Request
To ensure reproducibility, please provide the following supplementary materials:

Manuscript source: Share the original LaTeX (or editable) source files and high-resolution figures.
Code and model: A code repository (e.g. GitHub) with training scripts, conversion scripts, and inference examples. Provide the quantized model file (e.g. model_quant.tflite) and any Keras/TF weights.
Dataset/inputs: If a public dataset was used (e.g. SisFall/KFall), cite it; if a new dataset was collected, provide anonymized sample data in a common format (CSV or NumPy .npz). Specify the labeling scheme (e.g. binary labels for fall vs normal).
Logs and results: Include training logs (loss/accuracy over epochs) and raw test predictions. For inference, document the exact benchmarking command (e.g. on ARM: benchmark_model --graph=model_quant.tflite --input_layer=...).
Formats & commands: Use standard formats (.tflite for models, .csv/.json for data, .md or .txt for instructions). Provide example commands, for instance:
bash
Copy
# Convert Keras model to TensorFlow Lite with int8 quantization
python - <<EOF
import tensorflow as tf
model = tf.keras.models.load_model('model.h5')
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = lambda: ([next(iter(validation_data))] for _ in range(100))
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.uint8
tflite_model = converter.convert()
open('model_quant.tflite','wb').write(tflite_model)
EOF
And for running on ARM with TensorFlow Lite Micro:
c
Copy
// Pseudocode for loading and running TFLite model on Cortex-M
tflite::MicroInterpreter interpreter(model_data, tensor_arena, input_array, output_array);
interpreter.AllocateTensors();
// Fill input_array with accelerometer window
interpreter.Invoke();
auto* output = interpreter.output(0)->data.uint8;
Preprint Submission Checklist
If preparing a preprint (e.g. on arXiv/Zenodo), consider the following checklist to ensure completeness:

Title and authors: Include full title, author names, affiliations, and contact email. Clearly note “Preprint” and date (e.g. “Version 1 – [date]”).
Abstract & keywords: Concisely summarize contributions. Include relevant keywords.
License: Choose an open license (e.g. CC BY 4.0) and display it in the repository/Zenodo record.
DOI: If using Zenodo, reserve a DOI before submission. If arXiv, the arXiv ID serves as identifier.
Statement of review status: Add a footnote or note such as “This manuscript is under peer review at the Journal of Edge Computing.”
Anonymization: Only anonymize if a blind review is still ongoing. Otherwise use real author names.
Metadata: Ensure correct metadata (abstract, keywords, authors) when uploading.
Supplementary: If including code or data, link to repository or archive with DOI.
References: Verify all references are in correct format (JEC style) and annotated with identifiers/DOIs.
Versioning: Clearly label the preprint version (v1) and update when a new draft is released.
Acknowledgments/Funding: If required, include any funding or acknowledgments (or state “no external funding”).
These suggestions aim to make the paper’s contributions, methods, and evidence as clear and verifiable as possible, helping both reviewers and readers. We look forward to a revised submission that addresses these points.

References: Cite TinyML and fall-detection sources as needed (e.g., SisFall, KFall, Duan et al., TensorFlow Lite Micro, etc.) to support background and claims.