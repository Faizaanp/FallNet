# What Changed (v1 $\to$ v2), Manuscript Reconciliation & Preprint Checklist

## 1. Reconciliation of the Three v1 Manuscript Files

During Phase 0 of the overhaul, we audited all three existing versions of the manuscript in the workspace and on the user's Desktop:
1. `docs/submitted/Transfer Learning and Quantization of TinyML Fall Detection on ARM Hardware.docx` (extracted to `docs/submitted/submitted_text_extracted.md` and tagged `v1-submitted-jec`) — **Baseline of Record** submitted to *Journal of Edge Computing* (JEC).
2. `docs/JEC_Manuscript.md` — Markdown source corresponding to the JEC submission.
3. `docs/Applied_Computing_and_Informatics_Manuscript.md` — Earlier draft formatted for *Applied Computing and Informatics* (ACI).

| Aspect | `Applied_Computing_and_Informatics_Manuscript.md` (ACI Draft) | `JEC_Manuscript.md` & `submitted_text_extracted.md` (JEC v1 Submitted) | `docs/manuscript_v2/JEC_Manuscript_v2.md` (Overhauled v2) |
|---|---|---|---|
| **Title** | *Transfer Learning and Quantization of TinyML Fall Detection on ARM Hardware* (11 words) | Same (11 words; "TinyML" overclaim flagged by Reviewer 2) | *Pre-training and Quantization of a Sub-20K-Parameter Fall Detector on Raspberry Pi 4* (12 words, JEC-compliant) |
| **Abstract format** | Structured multi-heading abstract (Purpose, Design, Findings, Originality) | Single-paragraph abstract (~210 words, exceeded 150-word guideline) | Single-paragraph structured abstract (150 words, JEC-compliant) |
| **Section numbering** | Numbered `1–6` | Mixed / inconsistent sub-heading levels | Strict sequential numbering `1–6` with `x.y` subsections |
| **Parameter counts** | Reported 19,935 binary / 19,631 17-class (swapped) | Same swapped numbers | Fixed: **19,935** (17-class pre-train) and **19,631** (binary fall detector) |
| **BiGRU readout** | `out[:, -1, :]` (backward GRU only sees last step $t=T-1$) | Same | Fixed: `torch.cat([h_f, h_r], dim=1)` (`readout='hn'`) + ablation vs. `last` and `mean` |
| **ONNX INT8 export** | Native `nn.GRU` $\to$ ONNX `GRU` op left in FP32 (51.6% of weights unquantized) | Same | Fixed via `ManualBiGRU` (86.5%–88.3% INT8 weight share; 0 FP32 weights in Conv/GRU/FC) + QAT + per-block sensitivity |
| **Statistical design** | Single seed (seed=42) on 1 split | Same | 12 seeds on held-out split + 5-fold subject-grouped CV + paired subject bootstrap + TOST ($\pm 2.0\text{ pp}$) |
| **Threshold selection** | Unspecified / implicit $\tau=0.5$ | Same | Strictly validation-tuned ($\tau=0.50$, $\tau^*_{\text{F1}}$, $\tau^*_{\text{Sens}\ge 95\%}$) + trial-level $n \in \{1,2,3\}$ + FAR/hr |
| **Pi 4 clock & energy** | Claimed 1.5 GHz while running at 1.8 GHz; interpolated watt claims (1.91 mJ) | Same | Explicit 1,800 MHz vs. 1,500 MHz telemetry; dropped interpolated-watt claims; added analytical memory-traffic proxy |
| **MCU projections** | STM32F407 listed at 84 MHz; 2 cyc/MAC uniform | Same | Corrected STM32F407 to 168 MHz (+ STM32L476 80 MHz, STM32F746 216 MHz); optimistic vs. realistic (6 cyc/MAC recurrent) bounds |
| **Second target dataset** | None (SisFall only) | None (SisFall only) | Added **KFall** (32 subjects) fine-tuning + zero-shot SisFall $\leftrightarrow$ KFall |

---

## 2. Summary of Codebase & Experimental Overhaul (`fallnet/`)

1. **Clean Modular Package (`fallnet/`)**:
   - [`fallnet/config.py`](file:///e:/project/paper1/fallnet/config.py): Centralizes constants, `PARAM_BUDGET = 19_935`, `SEEDS_12`, `SEEDS_6`, `CKPT_METRIC = "val_auprc"`, and `TOST_MARGIN_F1 = 0.02`.
   - [`fallnet/models.py`](file:///e:/project/paper1/fallnet/models.py): Implements `FallNet`, `ManualBiGRU`, `BaselineCNN`, `CNNLSTM`, `fallnet_S`, `fallnet_XS`, `fallnet_no_se`, `fallnet_no_gru`, `fallnet_std_conv`, `fallnet_std_conv_unscaled`, STE QAT (`prepare_qat_model`, `strip_qat_model`), and `hardware_profile()`.
   - [`fallnet/data.py`](file:///e:/project/paper1/fallnet/data.py): Unified `Windows` loader for UniMiB-SHAR, SisFall, and KFall with automated unit verification and 5-fold subject-grouped CV.
   - [`fallnet/train.py`](file:///e:/project/paper1/fallnet/train.py): Deterministic seeding, GPU-resident training, `FocalLoss`, and 5 fine-tuning recipes (`full`, `freeze10`, `frozen_cnn`, `linear_probe`, `lowlr_backbone`).
   - [`fallnet/quant.py`](file:///e:/project/paper1/fallnet/quant.py): `export_onnx`, `export_native_gru_onnx`, `audit_onnx`, `quantize_variant`, `check_equivalence`, `profile_ops`, and `layer_sensitivity_sweep`.
   - [`fallnet/evaluate.py`](file:///e:/project/paper1/fallnet/evaluate.py): Window/trial metrics, validation threshold rules, `expected_calibration_error`, `false_alarms_per_hour`, cohort/activity breakdowns, `paired_subject_bootstrap`, `tost_paired`, `wilcoxon_report`, classical baselines, and 3D rotation / Gaussian noise perturbations.
   - [`fallnet/runner.py`](file:///e:/project/paper1/fallnet/runner.py): Resumable `Store` orchestrating all runs cleanly on Kaggle (`code/kaggle_run_all.py`).

2. **Reproducibility & Verification**:
   - 27 unit tests in [`tests/test_models.py`](file:///e:/project/paper1/tests/test_models.py) and [`tests/test_evaluate.py`](file:///e:/project/paper1/tests/test_evaluate.py) (`pytest tests` — 100% pass).
   - Post-hoc audit & evaluation on existing repository artifacts in [`experiments/run_local_posthoc.py`](file:///e:/project/paper1/experiments/run_local_posthoc.py) $\to$ [`docs/manuscript_v2/local_audit_and_hardware_profile.md`](file:///e:/project/paper1/docs/manuscript_v2/local_audit_and_hardware_profile.md).

---

## 3. Draft Cover Note to the JEC Editor (For Replacing v1 with Extended v2)

> **Subject**: Request to Substitute Revised & Extended Manuscript — *[Manuscript ID] — "Pre-training and Quantization of a Sub-20K-Parameter Fall Detector on Raspberry Pi 4"*
>
> Dear Editor,
>
> We are writing regarding our submitted manuscript *"Transfer Learning and Quantization of TinyML Fall Detection on ARM Hardware"*, currently under review at the *Journal of Edge Computing*.
>
> Following an internal technical audit of our deployment pipeline, we identified two important implementation details in our initial submission: (1) ONNX Runtime's default exporter left the bidirectional GRU operator in FP32 during INT8 quantization while quantizing only the convolutional front-end, and (2) the bidirectional GRU readout indexed the final timestep rather than concatenating both terminal directional states.
>
> To ensure the published record is fully rigorous, we have completed a comprehensive revision and extension of the work:
> 1. We replaced the native ONNX GRU export with an unrolled cell-level `ManualBiGRU` graph and added Quantization-Aware Training (QAT) and per-block INT8 sensitivity analysis, achieving true full-model INT8 quantization (86.5%–88.3% of all parameter bytes in INT8, zero FP32 weights in Conv/BiGRU/Linear layers).
> 2. We expanded the empirical evaluation from a single seed to 12 random seeds plus 5-fold subject-grouped cross-validation, added a second target dataset (KFall, 32 subjects), added 8 architectural ablations and classical/deep baselines under a strict $<20\text{K}$-parameter budget, and updated the title to *"Pre-training and Quantization of a Sub-20K-Parameter Fall Detector on Raspberry Pi 4"* in accordance with JEC's 12-word title limit and 150-word abstract specification.
>
> We respectfully ask whether we may upload this revised manuscript (and accompanying point-by-point audit report) to replace the initial submission in the review process.
>
> Sincerely,  
> [Authors]

---

## 4. Preprint (arXiv / Zenodo) Checklist

- [ ] **Step 1**: Run `code/kaggle_run_all.py --stage all` on Kaggle GPU and `code/pi_benchmark.py` on the Raspberry Pi 4 (see [`docs/walkthrough.md`](file:///e:/project/paper1/docs/walkthrough.md)).
- [ ] **Step 2**: Run `python experiments/make_tables.py --results_dir results --write_md --plots` to populate all final multi-seed tables and ROC/PR figures into `results/tables_and_figures/`.
- [ ] **Step 3**: Paste the generated Markdown tables from `results/tables_and_figures/all_tables.md` into [`docs/manuscript_v2/JEC_Manuscript_v2.md`](file:///e:/project/paper1/docs/manuscript_v2/JEC_Manuscript_v2.md) (replacing the single-seed post-hoc reference markers where multi-seed numbers go).
- [ ] **Step 4**: Export `docs/manuscript_v2/JEC_Manuscript_v2.md` to `.docx` / `.pdf` via Pandoc:
  ```powershell
  pandoc docs/manuscript_v2/JEC_Manuscript_v2.md -o docs/manuscript_v2/JEC_Manuscript_v2.docx
  ```
- [ ] **Step 5**: Archive the `results/` directory, trained ONNX models, and `experiments/splits/sisfall_split.json` on Zenodo/arXiv alongside the manuscript.

