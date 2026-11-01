# 🧠 Opus47 Briefing — Complete Mind Map

> **Source**: [Opus47_Briefing_Prompt.docx](file:///e:/project/paper1/Opus47_Briefing_Prompt.docx)
> **11 sections read and internalized.**

---

## 1. Researcher Profile

| Attribute | Detail |
|---|---|
| **Who** | Solo 3rd-year student researcher, Somaiya University, Mumbai |
| **Strengths** | Python, PyTorch, Kaggle, academic writing |
| **Gaps** | No C++, no embedded/MCU programming |
| **Hardware** | Raspberry Pi 4 (Cortex-A76, 4 GB), mid-range laptop, Kaggle T4 GPU, Lightning AI free tier |
| **No MCU** | No ESP32 / Arduino — MCU addressed via projection table only |
| **Funding** | None — zero budget, no supervisor, no lab |

---

## 2. The Paper

### 2.1 Title
> *Edge-Based Fall Detection Using Quantized 1D CNNs: Gateway Deployment and Projected MCU Performance for Elderly Care*

### 2.2 Four Contributions (C1–C4)

```mermaid
graph LR
    C1["C1: Transfer Learning Pipeline<br/>UniMiB→SisFall, FP32 + quantized,<br/>ablation isolates pretrain benefit"]
    C2["C2: 3-Way Quantization Benchmark<br/>FP32 vs INT8 vs INT4<br/>accuracy, sensitivity, F1, size"]
    C3["C3: Real ARM Deployment<br/>Pi 5 Cortex-A76: latency, RAM, power<br/>INT4 = INT8 latency finding"]
    C4["C4: MCU Projection Table<br/>Cortex-M4/M7 estimates<br/>via TFLite Micro + X-CUBE-AI"]
```

### 2.3 Four Research Questions (Q1–Q4)

| RQ | Question |
|---|---|
| **Q1** | Does transfer learning from UniMiB improve SisFall accuracy at FP32 and INT8? |
| **Q2** | What is the accuracy–size–latency–energy tradeoff across FP32/INT8/INT4 on Cortex-A76? |
| **Q3** | Does INT4 give latency benefits over INT8 on ARM without native 4-bit SIMD? (**Answer: No**) |
| **Q4** | Projected latency/energy on Cortex-M4/M7 — is real-time fall detection feasible? |

### 2.4 System Framing

> [!CAUTION]
> **Raspberry Pi 4 = EDGE GATEWAY (bedside hub), NOT a wearable MCU.** MCU deployment is addressed ONLY via projection table. Never call it a wearable.

### 2.5 Target Journals

| Priority | Journal | Tier | Notes |
|---|---|---|---|
| **Primary** | ACI by Emerald | Q2, IF 4.9 | Diamond open access, ZERO APC always |
| **Secondary** | MDPI Sensors | Q1, IF 3.5 | APC waiver to be requested; if denied in 2 weeks → ACI |

---

## 3. Datasets

### 3.1 SisFall (Primary — Binary Fall Detection)

```mermaid
graph TD
    A["SisFall: 4700 .txt files"] --> B["ADXL345 sensor (cols 0-2)<br/>±16g, 13-bit"]
    B --> C["200 Hz → 20 Hz<br/>FIR decimation, q=10"]
    C --> D["Window: 40 samples, stride 20<br/>= 2 sec, 50% overlap"]
    D --> E["Subject-independent split"]
    E --> F["Train: SA01-16 + SE01-09<br/>(25 subjects)"]
    E --> G["Val: SA17-19 + SE10-12<br/>(6 subjects)"]
    E --> H["Test: SA20-23 + SE13-15<br/>(7 subjects)"]
```

**Verified shapes:**
- Train: `(50939, 40, 3)` — ADL=33092, Fall=17847
- Val: `(10766, 40, 3)`
- Test: `(13080, 40, 3)`
- **Fall class weight: 1.854** ← use in `BCEWithLogitsLoss(pos_weight=...)`

### 3.2 UniMiB SHAR (Pre-training — 17-class Activity Recognition)

**Verified shapes:**
- Train: `(9417, 40, 3)` — 17 classes (0-indexed: 0–16)
- Val: `(1177, 40, 3)`
- Test: `(1177, 40, 3)`
- Val∩Test overlap = 0 ✅
- Resampled 50→20 Hz, centre-cropped 151→40 samples

> [!IMPORTANT]
> Paper Section 3.1 MUST state: *"Although the original UniMiB SHAR dataset was segmented into 3-second, 151-sample windows at 50 Hz, we resample all signals to 20 Hz and apply a uniform 2-second, 40-sample sliding window to ensure input compatibility with the SisFall preprocessing pipeline."*

---

## 4. Model Architecture (FallCNN)

```
Input: (batch, 40, 3) → permute → (batch, 3, 40)
  ↓
Conv1d(3→32, k=5, pad=2) + BN + ReLU + MaxPool(2) → (batch, 32, 20)
  ↓
Conv1d(32→64, k=3, pad=1) + BN + ReLU + MaxPool(2) → (batch, 64, 10)
  ↓
Conv1d(64→128, k=3, pad=1) + BN + ReLU             → (batch, 128, 10)
  ↓
AdaptiveAvgPool1d(1)                                 → (batch, 128)
  ↓
Linear(128→64) + Dropout(0.3) + Linear(64→num_classes)

~83,000 params | FP32 ~325 KB | INT8 ~81 KB
```

### Training Pipeline (2 Phases)

```mermaid
graph LR
    subgraph "Phase 1: Pre-training"
        P1A["UniMiB SHAR<br/>17-class"] --> P1B["Head: Linear(64→17)<br/>CrossEntropyLoss"]
        P1B --> P1C["Adam lr=1e-3<br/>CosineAnnealingLR<br/>50 epochs"]
        P1C --> P1D["Save pretrain_best.pth<br/>Target: >80% val acc"]
    end
    subgraph "Phase 2: Fine-tuning"
        P2A["Load pretrain_best.pth"] --> P2B["Head: Linear(64→1)<br/>BCEWithLogitsLoss<br/>pos_weight=1.854"]
        P2B --> P2C["Freeze conv1 for 15 epochs<br/>Then unfreeze all"]
        P2C --> P2D["Adam lr=1e-4<br/>30 epochs<br/>Save best by val F1"]
    end
    P1D --> P2A
    P2D --> Q["Quantization Pipeline"]
```

### Quantization Pipeline

```
PyTorch (.pth) → ONNX (opset 11) → TFLite (via onnx-tf)
  ├── model_fp32.tflite  (baseline)
  ├── model_int8.tflite  (full integer PTQ, 100 val samples)
  └── model_int4.tflite  (dynamic range weight-only)
```

> [!IMPORTANT]
> **Key INT4 finding:** Cortex-A76 has NO native 4-bit SIMD → TFLite unpacks INT4 to INT8 at runtime → INT4 is ~50% smaller but latency is **identical or slightly slower** than INT8. This is a **novel counterintuitive result** to feature in Discussion.

---

## 5. Metrics Table

| Metric | Collection Method | Paper Location |
|---|---|---|
| Accuracy, F1, Sensitivity, Specificity | `sklearn.metrics`, per variant & training condition | Table 2 (PRIMARY) |
| Fall-class Sensitivity | TP/(TP+FN) for label=1 only — **most critical** | Table 2 + Discussion |
| Confusion matrices (×3) | FP32, INT8, INT4 | Figure 4 (3-panel) |
| Model size (KB) | `os.path.getsize()` on `.tflite` files | Table 3 |
| Inference latency (ms) | `time.perf_counter()`, 10 warm-up + 500 timed | Table 3 + Figure 5 |
| Peak RAM (MB) | `psutil` before/during inference | Table 3 |
| Power (W) + Energy (mJ) | `vcgencmd` on Pi 5, E=P×t | Table 3 (differentiator) |
| Ablation table (5 configs) | no-pretrain FP32, pretrain FP32/INT8/INT4, window sensitivity | Table 4 (differentiator) |
| MCU projection | ST X-CUBE-AI for STM32F4/F7 | Table 5 (differentiator) |

---

## 6. Literature — Key Numbers

| Paper | Key Numbers | Caveats |
|---|---|---|
| **P1** SisFall | 96.1% acc, threshold-based (NOT SVM), feature C8, 5 Hz LPF | 23 young + 14 elderly + 1 Judo expert (NOT 15 elderly) |
| **P2** UniMiB | 11,771 samples, 17 classes, 30 subjects, 50 Hz, 3-axis accel | Original window: 151 samples → we re-window to 40 |
| **P3A** Ravaglia | 90.66% F1 on UniMiB, RISC-V PULP | **Latency (9µs–16.2ms) NOT comparable to ARM** |
| **P3B** DS-CNN/STM32 | Cortex-M4/M7 INT8, <1% accuracy drop | MCU projection anchor devices |
| **P4** CNN-LSTM SOTA | 98.3% acc SisFall, 97.9% F1, ESP32, float32, 8 MB PSRAM, 5.78 mA | Gap: float32 + 8 MB PSRAM ≠ Cortex-M compatible |
| **P5** Sampling Rate | Pure CNN at 20 Hz = **97.22%** (NOT 98.89% which is CNN-LSTM) | 44% current reduction 100→20 Hz |
| **P6** TFLite Micro | VWW model = 81.79 KB RAM on Cortex-M4 | Use X-CUBE-AI for STM32, not Warden's Apollo3 benchmarks |

---

## 7. Current Status

| Item | Status |
|---|---|
| Data pipeline | ✅ COMPLETE |
| SisFall EDA | ✅ COMPLETE |
| UniMiB EDA | ✅ COMPLETE |
| Model architecture | ✅ SPECIFIED (not trained) |
| Lit notes audit | ✅ COMPLETE |
| **Phase 1 pre-training** | **⏳ NEXT STEP** |
| Phase 2 fine-tuning | ⏳ PENDING |
| Quantization | ⏳ PENDING |
| Pi 5 deployment | ⏳ PENDING |
| MCU projections | ⏳ PENDING |
| Paper writing | ⏳ PENDING |

---

## 8. File Inventory

| File | Purpose | Path |
|---|---|---|
| Notebook code | Complete data pipeline + FallCNN definition | [nodebookcode.py](file:///e:/project/paper1/nodebookcode.py) |
| Notebook outputs | All verified cell outputs from Kaggle | [notebookoutputs.md](file:///e:/project/paper1/notebookoutputs.md) |
| Master plan | 6-month roadmap, paper structure, metrics, lit notes | [complete_paper_master_plan.html](file:///e:/project/paper1/complete_paper_master_plan.html) |
| Literature PDFs | Reference papers | `E:\project\paper1\papers\` |
| Corrected lit notes | Verified literature annotations | [Literature_Notes_Corrected.docx](file:///e:/project/paper1/Literature_Notes_Corrected.docx) |

---

## 9. Hard Rules — ⛔ NEVER VIOLATE

| # | Rule |
|---|---|
| **R1** | NEVER use peak extraction for SisFall. Sliding window (50,939 windows) is correct. |
| **R2** | NEVER call Pi 5 a "wearable MCU". It is an **edge gateway**. |
| **R3** | NEVER write "SVM" as SisFall baseline. It is **threshold-based** (feature C8, 96.1%). |
| **R4** | NEVER use Ravaglia (P3A) latency numbers in Table 3. RISC-V ≠ ARM. |
| **R5** | NEVER write "15 elderly subjects". Correct: 23 young + 14 elderly + 1 Judo expert. |
| **R6** | NEVER cite 98.89% as CNN accuracy at 20 Hz. That's CNN-LSTM. Pure CNN = **97.22%**. |
| **R7** | NEVER use the wrong P4 gap sentence. P4 DID deploy on hardware. Gap = float32 + 8 MB PSRAM incompatibility with Cortex-M. |

---

## 10. Immediate Task — Phase 1 Pre-training

> [!IMPORTANT]
> Write complete architecture + training code to pre-train FallCNN on UniMiB SHAR (17-class).

**Specifications:**
- Replace head: `Linear(64→17)`, keep Dropout(0.3), use `CrossEntropyLoss`
- Optimizer: Adam, lr=1e-3, `CosineAnnealingLR(T_max=50)`, 50 epochs
- DataLoader: batch_size=64, shuffle=True (train)
- Early stopping: patience=10 on val accuracy
- Logging: train loss, val loss, val accuracy, val per-class F1 per epoch
- Save: `pretrain_best.pth` (best val accuracy)
- Output: training curves (Figure 3a), confusion matrix on UniMiB test set
- **Target: >80% val accuracy** (below 73% = bug in data/labels)

---

## 11. Communication Style

- Explain reasoning, not just code
- Be direct when something is wrong
- Diagnose from first principles
- Distinguish "this is a problem" from "unexpected but correct"
- Reference specific section numbers & word counts from master plan
- Don't add complexity beyond the plan without explaining tradeoffs
- Journal advice: MDPI Sensors first (waiver), ACI Emerald second (always free)
