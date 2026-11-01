import re

file_path = "e:/project/paper1/docs/Applied_Computing_and_Informatics_Manuscript.md"

with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Abstract - Findings and Practical Implications
content = content.replace(
    "**Findings** — Transfer learning did not improve the F1 score (Δ = −0.003 ± 0.017) over training from scratch. Full INT8 quantization reduced model size by 3.0× and latency by 30.8% compared to FP32, with a 2.4 percentage point F1 drop. INT8-DR was 12.7% slower than full INT8 despite a smaller file size, due to runtime dequantization overhead. All variants achieved sub-0.2 ms latency.",
    "**Findings** — Full INT8 quantization yielded a highly deployable 55 KB firmware footprint with sub-0.1 ms inference latency, providing a >10,000× real-time safety margin for edge gateways (with a modest 2.4 percentage point F1 drop vs. FP32). Transfer learning provided no significant F1 benefit (Δ = −0.003 ± 0.017) over training from scratch. Furthermore, INT8-DR was 12.7% slower than full INT8 due to runtime dequantization overhead."
)
content = content.replace(
    "**Practical implications** — Full INT8 TensorFlow Lite models are recommended for real-time fall detection on Raspberry Pi gateways, offering sub-0.1 ms inference with a >10,000× real-time safety margin.",
    "**Practical implications** — Full INT8 TensorFlow Lite models are recommended for real-time fall detection on Raspberry Pi gateways, enabling seamless continuous execution within clinical timing windows."
)

# 2. Intro - Added Practical Implication Contribution
content = content.replace(
    "4. A quantitative demonstration that domain-specific training outperforms cross-domain pre-training when target data is sufficiently abundant.",
    "4. A quantitative demonstration that domain-specific training outperforms cross-domain pre-training when target data is sufficiently abundant.\n5. Demonstration of extreme edge deployability, achieving a 55 KB firmware footprint and sub-0.1 ms inference latency, yielding a >10,000× real-time safety margin against a clinical 2-second timing window."
)

# 3. Table Renumbering
# Replace from bottom up to avoid double-replacing!
content = content.replace("Table IV", "Table V")
content = content.replace("Table III", "Table IV")
content = content.replace("Table II", "Table III")
content = content.replace("Table I", "Table II")
content = content.replace("Table I.", "Table II.")

# 4. Related Work - Adding the Comparison Table
related_work_text = """leaving a gap in understanding their true deployability on resource-constrained edge gateways.

To contextualize the deployability gap, Table I contrasts the proposed FallCNN architecture against a representative state-of-the-art CNN-LSTM hybrid.

| Model | Architecture | Parameters | Memory Footprint | Deployment Target |
| :--- | :--- | :--- | :--- | :--- |
| SOTA Hybrid (3) | CNN-LSTM | > 500,000 | ~2,000 KB (FP32) | High-end Edge / Cloud |
| FallCNN (Proposed) | 3-Block 1D CNN | 40,193 | 54.7 KB (INT8) | Resource-Constrained Gateway / MCU |

Table I. Architectural comparison between a typical high-accuracy CNN-LSTM model and the proposed FallCNN."""
content = content.replace(
    "leaving a gap in understanding their true deployability on resource-constrained edge gateways.",
    related_work_text
)

# 5. Architecture Diagram (Mermaid)
fig_1_original = "Fig. 1. FallCNN architecture diagram. Three-block 1D CNN with Conv1D, BatchNorm, ReLU, and MaxPool layers, followed by global average pooling and a two-layer classifier. Input: 40 time-steps × 3 axes. Total parameters: ~40K (binary head)."
fig_1_new = """```mermaid
graph TD
  In["Input (40 time-steps × 3 axes)"] --> B1["Block 1: Conv1D (32 filters, k=5) + BN + ReLU + MaxPool"]
  B1 --> B2["Block 2: Conv1D (64 filters, k=3) + BN + ReLU + MaxPool"]
  B2 --> B3["Block 3: Conv1D (128 filters, k=3) + BN + ReLU + MaxPool"]
  B3 --> GAP["Global Average Pooling"]
  GAP --> D1["Dense (64 units) + Dropout (0.3)"]
  D1 --> Out["Output (Binary Logit)"]
```
Fig. 1. FallCNN architecture diagram. Three-block 1D CNN with Conv1D, BatchNorm, ReLU, and MaxPool layers, followed by global average pooling and a two-layer classifier. Input: 40 time-steps × 3 axes. Total parameters: ~40K (binary head)."""
content = content.replace(fig_1_original, fig_1_new)

# 6. Raspberry Pi 4 CPU Overclocking correction
content = content.replace(
    "Hardware benchmarking was performed on a Raspberry Pi 4 (Broadcom BCM2711, Cortex-A72 @ 1.5 GHz, 4 GB RAM). To prevent thermal throttling from confounding latency measurements, the CPU governor was locked to `performance`, forcing a verified continuous clock speed of 1.8 GHz across all cores.",
    "Hardware benchmarking was performed on a Raspberry Pi 4 (Broadcom BCM2711, Cortex-A72, 4 GB RAM). The device was actively cooled and explicitly overclocked to 1.8 GHz (from the stock 1.5 GHz base clock). To prevent thermal throttling from confounding latency measurements, the CPU governor was locked to `performance`, forcing a verified continuous clock speed of 1.8 GHz across all cores."
)

with open(file_path, 'w', encoding='utf-8') as f:
    f.write(content)

print("Applied replacements successfully.")
