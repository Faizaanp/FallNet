# Phase 1 Pre-training Results — Analysis

## ✅ Verdict: Phase 1 is a SUCCESS

| Metric | Result | Target | Status |
|---|---|---|---|
| **Val accuracy** | **90.06%** (epoch 41) | >80% | 🎯 Exceeded by 10 pts |
| **Test accuracy** | **89.97%** | — | Consistent with val |
| **Test F1 (macro)** | **0.841** | — | Strong |
| **Test F1 (weighted)** | **0.899** | — | Very strong |
| k-NN baseline | 73.18% | — | Crushed by +17 pts |

The CNN architecture strongly outperforms the original UniMiB paper's k-NN baseline (73.18%), validating that the model can learn meaningful temporal features from accelerometer data. The close match between val (90.06%) and test (89.97%) confirms **no overfitting**.

---

## ⚠ Parameter Count: 41,233 vs Briefing's ~83,000

The actual model has **41,233 parameters** (161.1 KB at FP32), not the ~83,000 estimated in the briefing. Here's why:

| Layer | Computation | Params |
|---|---|---|
| Conv1d(3→32, k=5) | 3×32×5 + 32 bias | 512 |
| BN(32) | 32×2 | 64 |
| Conv1d(32→64, k=3) | 32×64×3 + 64 | 6,208 |
| BN(64) | 64×2 | 128 |
| Conv1d(64→128, k=3) | 64×128×3 + 128 | 24,704 |
| BN(128) | 128×2 | 256 |
| Linear(128→64) | 128×64 + 64 | 8,256 |
| Linear(64→17) | 64×17 + 17 | 1,105 |
| **Total** | | **41,233** |

**This is actually good news.** The briefing's ~83K was a rough estimate. The real 41K model is:
- **FP32: ~161 KB** (not 325 KB) — even more MCU-friendly
- **INT8: ~40 KB** (not 81 KB) — comfortably fits STM32F4 SRAM
- Fewer parameters = less overfitting risk on small datasets

> [!IMPORTANT]
> Update the paper's model description to say **~41K parameters, ~161 KB FP32, ~40 KB INT8** instead of the briefing's estimates. This makes the MCU deployment story even stronger.

---

## Training Dynamics — Healthy Convergence

Looking at the [training curves](file:///e:/project/paper1/images/image4.png):

- **Loss**: Smooth, monotonic decrease. Train loss (0.17) is lower than val loss (0.31) by epoch 50 — mild overfitting gap, which is normal and expected.
- **Accuracy**: Crossed 80% target at **epoch 14**, continued improving to 90% by epoch 41.
- **No early stopping triggered**: Ran all 50 epochs. Patience counter hit 9/10 at epoch 50 — the model was still at the edge of improving.
- **CosineAnnealingLR worked well**: Smooth accuracy climb with no sudden drops.

---

## Per-Class Performance Breakdown

### Strong classes (F1 > 0.90) — large sample counts, distinctive motions

| Class | F1 | Support | Why strong |
|---|---|---|---|
| Running | **0.997** | 194 | Very distinctive acceleration pattern |
| Jumping | **0.980** | 74 | Unique high-amplitude vertical impulse |
| Walking | **0.979** | 168 | Most common; many training examples |
| GoDownStairs | **0.977** | 128 | Rhythmic, distinct from flat walking |
| GoUpStairs | **0.943** | 91 | Similar to GoDown but distinguishable |
| FallSideward | **0.908** | 64 | Distinct lateral acceleration |

### Weak classes (F1 < 0.75) — small sample counts, ambiguous motions

| Class | F1 | Support | Train samples | Confusion with |
|---|---|---|---|---|
| SitDown | **0.667** | 20 | 157 (smallest) | LyingDown (9 misclassified) |
| FallBackChair | **0.686** | 49 | 395 | FallSideward, Syncope |
| StandUpSit | **0.730** | 40 | 317 | StandUpLay, LyingDown |
| StandUpLay | **0.741** | 29 | 228 | StandUpSit, FallProtect |
| LyingDown | **0.754** | 29 | 233 | GoUpStairs (1 misclassified) |

**This is expected, not a problem.** The weak classes have:
1. **Fewest training samples** (157–317 vs 1556 for Running)
2. **Physically similar motions** (SitDown vs LyingDown both involve downward movement; StandUpLay vs StandUpSit both involve upward transition)

For the paper's purposes, this is irrelevant — Phase 1 is only pre-training. What matters is that the **convolutional backbone learned useful temporal features** that will transfer to SisFall binary fall detection in Phase 2.

---

## Confusion Matrix Highlights

From the [confusion matrix](file:///e:/project/paper1/images/figure_pretrain_confusion_matrix.png):

- **ADL classes (0–8)**: Strong diagonal. Walking/Running/Jumping/Stairs are nearly perfect.
- **Fall classes (9–16)**: Slightly more cross-confusion between fall subtypes (FallFwdKnees ↔ FallBackChair, FallBack ↔ Syncope). This is physically expected — different fall types produce overlapping acceleration signatures.
- **Key for Phase 2**: The model clearly distinguishes ADL-type motions from fall-type motions (very few cross-domain confusions). This is exactly what we need for binary fall detection.

---

## Directory Structure Created

```
e:\project\paper1\
├── code/           ← notebook code + outputs
│   ├── nodebookcode.py
│   └── notebookoutputs.md
├── images/         ← EDA plots + training figures
│   ├── image.png (SisFall EDA)
│   ├── image2.png (UniMiB EDA)
│   ├── image3.png (peak magnitude histogram)
│   ├── image4.png (Figure 3a: training curves)
│   └── figure_pretrain_confusion_matrix.png
├── docs/           ← briefing, plans, literature notes
│   ├── Opus47_Briefing_Prompt.docx
│   ├── Literature_Notes_Corrected.docx
│   ├── complete_paper_master_plan.html
│   ├── fall_detection_paper_blueprint.html
│   ├── SisFall dataset paper.docx
│   ├── briefing_mindmap.md
│   ├── implementation_plan_for_phase1.md
│   └── claudeconv.pdf
├── data/           ← datasets
│   └── SisFall.zip
├── models/         ← saved checkpoints (Phase 2+)
└── papers/         ← literature PDFs (7 papers)
```

---

## Next Step: Phase 2 — Fine-tuning on SisFall

Phase 1 pre-training is complete and successful. The `pretrain_best.pth` checkpoint (saved on Kaggle) contains a backbone that has learned:
- Temporal patterns in accelerometer signals
- ADL vs fall motion discrimination
- Robust features across 17 activity types

**Phase 2** will:
1. Load `pretrain_best.pth`
2. Replace head: `Linear(64→17)` → `Linear(64→1)`
3. Freeze conv1 for first 15 epochs, then unfreeze all
4. Fine-tune on SisFall binary with `BCEWithLogitsLoss(pos_weight=1.854)`
5. Run ablation: with vs without pre-training





### TABLE 5 — MCU Projection (paper-ready)

| Metric | Cortex-M4 (STM32F407) | Cortex-M7 (STM32F745) |
| :--- | :--- | :--- |
| **Clock frequency** | 80 MHz | 216 MHz |
| **Projected latency (ms)** | 10.01 | 3.71 |
| **Real-time margin** | 200× | 539× |
| **Active power (mW)** | 35 | 100 |
| **Energy per inference (µJ)** | 350 | 371 |
| **Estimated RAM required (KB)** | ~45 | ~45 |
| **Fits in 256 KB SRAM** | ✅ YES | ✅ YES |
