# Implementation Plan — FallNet Paper Extensions

## Goal

Add four experimental extensions to strengthen the FallNet paper against reviewer criticism, organized into 5 phases (Phase 0 = repo cleanup/push, Phases 1–4 = experiments). All code runs on **Kaggle** (GPU training) and the existing **Raspberry Pi 4** (hardware benchmarks). The new code will be added as modular cells to the existing notebook structure.

---

## User Review Required

> [!IMPORTANT]
> **Dataset choice for Phase 3**: I recommend **KFall** (available on Kaggle, accelerometer CSV, already cited in your paper as reference (3)). It has `AccX/AccY/AccZ` columns at 100 Hz — straightforward to adapt your existing pipeline. MobiAct is an alternative but requires external download + registration. **Please confirm KFall is acceptable.**

> [!IMPORTANT]
> **Baseline model for Phase 1**: I propose a **plain 3-block 1D CNN** (no SE attention, no BiGRU) — approximately the same parameter count (~20K) as FallNet. This is the simplest fair comparison — same preprocessing, same loss, same training loop. If the reviewer asks "what does SE+BiGRU buy you?", this directly answers it. **Please confirm this architecture is acceptable, or suggest an alternative.**

> [!WARNING]
> **QAT (Phase 2) has a complication**: PyTorch's `torch.ao.quantization` does not natively support `nn.GRU` for fake-quantization. The workaround is to apply QAT only to the CNN backbone (Conv+BN+SE blocks) and leave the GRU in FP32 during QAT training, then do full INT8 export via ONNX. This is a legitimate and commonly reported approach — but it should be flagged in the paper. **Please confirm this is acceptable.**

---

## Open Questions

1. **Git credentials**: Is `https://github.com/Faizaanp/FallNet.git` already configured with your credentials (SSH key or HTTPS token)? If not, I'll need your GitHub username and a personal access token to push.
2. **KFall on Kaggle**: The dataset is available as `kaggle datasets download -d ...` — do you want me to add it as a Kaggle input dataset reference in the notebook, or download it separately?
3. **Pi 4 benchmarks for new models**: Phases 1 and 2 produce new ONNX models that should ideally also be benchmarked on the Pi 4. Should I update `pi_benchmark.py` to handle the additional models, and you'll re-run it on the Pi yourself?

---

## Phase 0 — Repository Cleanup & Initial Push

### Proposed Clean Folder Structure

```
FallNet/
├── .gitignore
├── README.md
├── code/
│   ├── fallnet_notebook.py          # Main training notebook (Kaggle)
│   ├── cell21_tflite_conversion.py  # ONNX export & quantization cell
│   ├── pi_benchmark.py              # Raspberry Pi 4 benchmark script
│   ├── plot_figure_5.py             # Figure 5 plotting script
│   └── update_manuscript.py         # Manuscript update script
├── docs/
│   ├── Applied_Computing_and_Informatics_Manuscript.md
│   ├── JEC_Manuscript.md
│   ├── Literature_Notes_Corrected.md
│   ├── briefing_mindmap.md
│   ├── implementation_plan_phase4.md
│   └── prototype_plan_KJS-AGR-01.md
├── images/
│   ├── figure_3b_finetune_curves.png
│   ├── figure_4_sisfall_confusion_matrices.png
│   ├── figure_5_quantization.png
│   └── figure_pretrain_confusion_matrix.png
├── models/                          # .gitignore'd (too large for Git)
├── data/                            # .gitignore'd (too large for Git)
└── logs/                            # .gitignore'd (notebook outputs)
```

### What gets removed/ignored

| Item | Action | Reason |
|---|---|---|
| `.venv/` | `.gitignore` | Virtual environment |
| `data/SisFall.zip` (204 MB) | `.gitignore` | Too large for Git |
| `models/*.pth` | `.gitignore` | Binary model weights |
| `to put on py/` (ONNX/TFLite/npy) | `.gitignore` | Deployment artifacts, reproducible |
| `logs/*.ipynb` (6 × 1.3 MB) | `.gitignore` | Kaggle notebook outputs |
| `logs/*.txt` | Keep | Lightweight text logs (important for reproducibility) |
| `notebookbe1562ff0f.ipynb` (root) | `.gitignore` | Duplicate notebook |
| `acnsart/` | `.gitignore` | Emerald LaTeX template (downloadable, 10+ MB) |
| `papers/` | `.gitignore` | Reference PDFs (copyrighted) |
| `docs/*.docx` | `.gitignore` | Binary Word docs |
| `docs/*.pdf` | `.gitignore` | Binary PDFs |
| `docs/*.html` | `.gitignore` | Generated HTML plans |
| `code/image*.png` | `.gitignore` | Notebook output screenshots |
| `code/*.md` | `.gitignore` | Notebook output dumps |
| `convert_docx_to_md.py` | Delete | One-off utility, no longer needed |

#### [NEW] [.gitignore](file:///e:/project/paper1/.gitignore)

Standard Python + project-specific ignores for large/binary/derived files.

#### [NEW] [README.md](file:///e:/project/paper1/README.md)

Brief project README with title, abstract summary, repo structure, and how-to-reproduce instructions.

### Git Commands
```bash
git init
git remote add origin https://github.com/Faizaanp/FallNet.git
git add .gitignore README.md code/ docs/*.md images/*.png
git commit -m "Initial commit: FallNet codebase, manuscript, and figures"
git branch -M main
git push -u origin main
```

---

## Phase 1 — Lightweight CNN Baseline

**Purpose**: Demonstrate that FallNet's SE-attention + BiGRU components add value vs. a plain CNN of similar size.

### Architecture: `BaselineCNN`

```
Input (80, 4) →
  Conv1D(4→32, k=5, pad=2) + BN + ReLU + MaxPool(2) →
  Conv1D(32→48, k=3, pad=1) + BN + ReLU + MaxPool(2) →  
  Conv1D(48→64, k=3, pad=1) + BN + ReLU →
  GlobalAvgPool1D →
  Linear(64→32) + ReLU + Dropout(0.3) →
  Linear(32→1)
```

~19–21K parameters (tuned to match FallNet's ~19.6K).

### Changes

#### [MODIFY] [fallnet_notebook.py](file:///e:/project/paper1/code/fallnet_notebook.py)

Add after cell 2 (model architecture):

- **New Cell 2B**: `BaselineCNN` class definition + parameter count verification
- **New Cell 10B**: Train `BaselineCNN` from scratch on SisFall (same hyperparameters: FocalLoss, AdamW, lr=5e-4, patience=15, 50 epochs) — appended after Phase 2B
- **New Cell 12B**: Evaluate `BaselineCNN` at window-level and trial-level, print comparison table (FallNet-pretrained vs FallNet-scratch vs BaselineCNN)
- **New Cell 13B**: ONNX export + INT8/INT8-DR quantization of `BaselineCNN` for completeness

### Verification
- Parameter count must be within ±2K of FallNet's 19,935
- Runs through identical preprocessing, splits, metrics pipeline
- Produces Table VI (new) for the paper

---

## Phase 2 — Quantization-Aware Training (QAT)

**Purpose**: Show whether training with fake-quantization nodes improves upon PTQ, especially given the counter-intuitive PTQ latency result.

### Approach

1. **Prepare QAT model**: Use `torch.ao.quantization.prepare_qat()` on the CNN backbone only (Conv1D + BN + SE blocks). The GRU layer stays FP32 during training (PyTorch's QAT doesn't support RNNs natively).
2. **Train QAT**: Load the best pre-trained weights → insert fake-quant observers → fine-tune for 30 epochs on SisFall with a lower learning rate (1e-4).
3. **Convert**: `torch.ao.quantization.convert()` → export to ONNX with QDQ nodes → benchmark alongside existing FP32/INT8/INT8-DR.

### Changes

#### [MODIFY] [fallnet_notebook.py](file:///e:/project/paper1/code/fallnet_notebook.py)

- **New Cell 14B**: QAT preparation — load best model, fuse Conv+BN, insert fake-quant modules, train for 30 epochs
- **New Cell 14C**: QAT → ONNX export (using the FallNetExportWrapper pattern)
- **New Cell 14D**: Evaluate QAT-INT8 model at window and trial level, add row to Table III

#### [MODIFY] [pi_benchmark.py](file:///e:/project/paper1/code/pi_benchmark.py)

- Add `'ONNX QAT-INT8': 'fallnet_qat_int8.onnx'` to the `MODELS` dict

### Verification
- QAT model accuracy should be ≥ PTQ accuracy (since it's trained to be quantization-resilient)
- ONNX export must pass the PyTorch ↔ ONNX equivalence check
- Pi 4 benchmark produces latency/RAM/energy row for Table IV

---

## Phase 3 — KFall Dataset Evaluation

**Purpose**: Demonstrate generalizability beyond SisFall by evaluating on a second fall detection dataset.

### Approach

1. **Load KFall**: CSV files with columns `AccX, AccY, AccZ` at 100 Hz. Downsample to 20 Hz (decimate by 5). Add RMS as 4th channel. Same windowing (80 samples, stride 40).
2. **Subject-independent split**: Split KFall subjects into train/val/test (approximately 60/20/20).
3. **Train FallNet on KFall** from scratch (same hyperparameters).
4. **Evaluate**: Window-level and trial-level metrics. Compare with SisFall results.
5. **Optional cross-dataset**: Train on SisFall → test on KFall (zero-shot transfer, as done by Duan et al.).

### Changes

#### [MODIFY] [fallnet_notebook.py](file:///e:/project/paper1/code/fallnet_notebook.py)

- **New Cell 3B**: `load_kfall()` function — loads KFall CSV files, downsamples, windows, subject-independent split
- **New Cell 17**: KFall experiment — train FallNet from scratch on KFall, evaluate at window + trial level
- **New Cell 18**: Cross-dataset evaluation — load SisFall-trained model, evaluate on KFall test set (no fine-tuning)

### Verification
- KFall data loading produces tensors of shape `(N, 80, 4)` matching SisFall format
- Subject-independent split has no subject leakage
- Results produce Table VII (new) for the paper

---

## Phase 4 — Window Aggregation Sensitivity

**Purpose**: Show that the high trial-level performance isn't an artifact of the ≥2 consecutive windows rule.

### Approach

This is purely a **post-hoc analysis** — no retraining needed. Re-run `evaluate_trial_level()` on existing predictions with `consecutive_thresh ∈ {1, 2, 3}`.

### Changes

#### [MODIFY] [fallnet_notebook.py](file:///e:/project/paper1/code/fallnet_notebook.py)

- **New Cell 19**: Window aggregation sensitivity analysis
  ```python
  for n_consec in [1, 2, 3]:
      evaluate_trial_level(y_test, preds, ids_test, n_consec, f"FallNet (≥{n_consec} windows)")
  ```
  Run for both pretrained and scratch models, and for all ONNX quantization variants.
  Output: Table VIII (new) — 3 rows × 5 metrics for each model condition.

### Verification
- n=1 should show higher sensitivity but lower specificity (more liberal)
- n=3 should show lower sensitivity but higher specificity (more conservative)
- n=2 (current) should be the balanced middle ground
- Total trials must remain constant (N=788) across all thresholds

---

## Execution Order

| Step | Phase | Description | Where | Blocked by |
|---|---|---|---|---|
| 1 | Phase 0 | Create `.gitignore` + `README.md`, cleanup, initial push | Local | — |
| 2 | Phase 4 | Window aggregation sensitivity (no training needed) | Kaggle | — |
| 3 | Phase 1 | BaselineCNN architecture + training | Kaggle | — |
| 4 | Phase 2 | QAT training + ONNX export | Kaggle | Phase 1 (same notebook) |
| 5 | Phase 3 | KFall data loading + training | Kaggle | Phase 1 (same notebook) |
| 6 | All | ONNX models → Pi 4 → re-run pi_benchmark.py | Pi 4 | Phases 1–3 |
| 7 | All | Update manuscript with new tables/figures, push | Local | Phase 6 |

> [!TIP]
> **Phase 4 is the quickest win** — it requires zero retraining and can be done immediately with existing predictions. I recommend starting there.

---

## Verification Plan

### Automated Tests
- Each new cell prints its own metrics table for visual verification
- ONNX ↔ PyTorch equivalence assertions (max diff < 1e-5)
- Parameter count assertions for BaselineCNN

### Manual Verification
- You run `pi_benchmark.py` on the physical Pi 4 with the new ONNX models
- You verify KFall dataset loads correctly on Kaggle
- Final manuscript review before submission
