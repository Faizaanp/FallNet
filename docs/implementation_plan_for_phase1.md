# Phase 1: Pre-train FallCNN on UniMiB SHAR (17-class)

## Goal

Write complete, clean, well-commented **architecture + training code** for Phase 1 pre-training. The code will be appended to the existing [nodebookcode.py](file:///e:/project/paper1/nodebookcode.py) as new cells, designed to run on Kaggle with a T4 GPU.

The data pipeline is already verified — we're building on top of confirmed shapes:
- `X_unimib_train`: `(9417, 40, 3)`, `y_unimib_train`: `(9417,)` — labels 0–16
- `X_unimib_val`: `(1177, 40, 3)`, `X_unimib_test`: `(1177, 40, 3)`

---

## Proposed Changes

### [MODIFY] [nodebookcode.py](file:///e:/project/paper1/nodebookcode.py)

Append 4 new cells (cells 12–15) after the existing code:

---

#### Cell 12 — FallCNN Architecture + UniMiB Dataset Class

**FallCNN** (defined fresh — the existing class at the bottom of the notebook is just a sketch):

```
Input: (batch, 40, 3) → permute → (batch, 3, 40)
  conv1: Conv1d(3→32, k=5, pad=2) + BN(32) + ReLU + MaxPool1d(2)  → (32, 20)
  conv2: Conv1d(32→64, k=3, pad=1) + BN(64) + ReLU + MaxPool1d(2) → (64, 10)
  conv3: Conv1d(64→128, k=3, pad=1) + BN(128) + ReLU              → (128, 10)
  pool:  AdaptiveAvgPool1d(1)                                       → (128,)
  fc:    Linear(128→64) + Dropout(0.3) + Linear(64→num_classes)
```

> [!NOTE]
> **Why `num_classes` as a parameter?** The briefing specifies the same backbone for both phases. Phase 1 uses `num_classes=17` (UniMiB), Phase 2 will swap to `num_classes=1` (SisFall binary). Making it a constructor argument keeps the architecture reusable without code duplication.

**`UniMiBDataset(torch.utils.data.Dataset)`** — wraps the NumPy arrays already in memory into a PyTorch Dataset that returns `(tensor, label)` pairs. This is a thin wrapper — no heavy transforms, just `torch.from_numpy()`.

---

#### Cell 13 — Phase 1 Training Loop

| Hyperparameter | Value | Rationale |
|---|---|---|
| **Optimiser** | Adam, lr=1e-3 | Standard for small CNNs; briefing-specified |
| **Scheduler** | CosineAnnealingLR, T_max=50 | Smooth decay to near-zero LR by epoch 50; avoids sharp LR drops |
| **Loss** | CrossEntropyLoss | Multi-class (17 classes); briefing-specified |
| **Batch size** | 64 | Briefing-specified; 9417/64 ≈ 148 batches/epoch — fast enough on T4 |
| **Epochs** | 50 max | With early stopping patience=10 |
| **Early stopping** | Patience=10 on val accuracy | Prevents overfitting on this small dataset (9,417 train) |
| **Checkpoint** | Save best `model.state_dict()` → `pretrain_best.pth` | By best val accuracy |

**Per-epoch logging** (stored in lists for later plotting):
- Train loss (averaged over batches)
- Val loss
- Val accuracy
- Val per-class F1 (via `sklearn.metrics.f1_score(..., average=None)`)

> [!IMPORTANT]
> **No normalisation of UniMiB data.** The existing pipeline does NOT apply z-score normalisation to UniMiB (unlike SisFall). This is intentional — UniMiB values are already in reasonable accelerometer ranges. We will NOT add normalisation here to avoid breaking the verified pipeline. Phase 2 will use SisFall's own train-set statistics.

---

#### Cell 14 — Training Curves (Figure 3a)

Two-panel matplotlib figure:
- **Left panel**: Train loss & val loss vs epoch
- **Right panel**: Val accuracy vs epoch (with a horizontal dashed line at 80% target)

This becomes **Figure 3a** in the paper.

---

#### Cell 15 — Test Evaluation + Confusion Matrix

- Run final evaluation on `X_unimib_test` / `y_unimib_test`
- Print: test accuracy, macro F1, per-class F1
- Plot 17×17 confusion matrix with class labels using `sklearn.metrics.ConfusionMatrixDisplay`
- Print classification report

---

## Open Questions

> [!IMPORTANT]
> **The existing notebook has no `FallCNN` import/class that is usable.** The current code at [line 357–404](file:///e:/project/paper1/nodebookcode.py#L357-L404) is EDA cells (overlap checks, peak magnitude plot), not a model definition. The briefing says "FallCNN defined. Unit test passes" but I don't see a `class FallCNN` in the code. I'll define FallCNN from scratch per the spec in Section 4.1. Is that correct, or is there a separate file with the model?

> [!NOTE]
> **UniMiB class names.** The confusion matrix needs axis labels. The 17 UniMiB SHAR classes (0-indexed) are: `StandingUpFL, StandingUpFS, Walking, Running, GoingUpS, Jogging, GoingDownS, SittingDown, FallingForw, FallingRight, FallingBack, FallingWithPS, FallingBackSC, HittingObstacle, FallingLeft, Syncope, FallingFromStool`. I'll hardcode these labels in the plot. If you have the exact names from the dataset, let me know and I'll use those instead.

---

## Verification Plan

### Expected Outcomes
- **Val accuracy > 80%** on 17-class UniMiB SHAR (original paper baseline was 73.18% with k-NN, so CNN should surpass it)
- **If val accuracy < 73%** → indicates a bug in data loading or label indexing → debug by checking `y_unimib_train` label distribution and confirming 0-indexing

### Automated Checks (built into the code)
- Assert `y_unimib_train.min() == 0` and `y_unimib_train.max() == 16` before training
- Assert model output shape matches `(batch_size, 17)` before training
- Print parameter count (target: ~83K)

### Manual Verification
- You upload the new cells to Kaggle, run the notebook, and share outputs
- I verify convergence from the training curves and confusion matrix
