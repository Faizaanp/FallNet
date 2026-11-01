# FallNet — Transfer Learning and Quantization for TinyML Fall Detection

> **Paper**: *Transfer Learning and Quantization Behavior of a TinyML Fall Detection Architecture on Commodity ARM Hardware*  
> **Target Journal**: Applied Computing and Informatics (Emerald)

## Overview

FallNet is a ~19.6K-parameter neural network for accelerometer-based fall detection, combining:
- **Depthwise-separable 1D convolutions** (MobileNet-style)
- **Squeeze-and-Excitation (SE) channel attention**
- **Bidirectional GRU** for temporal modeling

This repository contains the full training pipeline, quantization workflow, edge hardware benchmarking code, and manuscript drafts.

## Research Questions

| RQ | Question | Finding |
|---|---|---|
| **RQ1** | Does pre-training on UniMiB SHAR improve fall detection on SisFall? | No statistically significant advantage (6-seed ablation) |
| **RQ2** | How do FP32 / INT8 / INT8-DR trade off on Raspberry Pi 4? | Quantization does NOT reduce latency for this tiny model |

## Repository Structure

```
FallNet/
├── code/
│   ├── fallnet_notebook.py          # Main training pipeline (Kaggle)
│   ├── cell21_tflite_conversion.py  # ONNX export & quantization
│   ├── pi_benchmark.py              # Raspberry Pi 4 benchmark script
│   ├── plot_figure_5.py             # Quantization comparison chart
│   └── update_manuscript.py         # Manuscript update utility
├── docs/
│   ├── Applied_Computing_and_Informatics_Manuscript.md  # Main paper
│   └── ...                          # Supporting documentation
├── images/                          # Generated figures for the paper
└── logs/                            # Training run logs (text)
```

## Datasets (not included — too large)

| Dataset | Role | Source |
|---|---|---|
| **SisFall** | Target dataset | [Kaggle](https://www.kaggle.com/datasets) |
| **UniMiB SHAR** | Pre-training dataset | [Kaggle](https://www.kaggle.com/datasets) |

## Hardware

- **Training**: Kaggle T4 GPU
- **Benchmarking**: Raspberry Pi 4 Model B (Cortex-A72, 4 GB RAM, overclocked to 1800 MHz)

## How to Reproduce

1. **Training** (Kaggle): Upload `code/fallnet_notebook.py` cells to a Kaggle notebook with SisFall and UniMiB SHAR datasets attached.
2. **Quantization**: Run cells 13–14 to export ONNX FP32/INT8/INT8-DR models.
3. **Pi 4 Benchmark**: Copy ONNX models + test data to Pi 4, run `python3 pi_benchmark.py`.

## Key Results

| Variant | Latency (ms) | Size (KB) | F1 (window) |
|---|---|---|---|
| ONNX FP32 | **0.399** | 86.4 | 0.7157 |
| ONNX INT8 (PTQ) | 0.496 | 67.8 | 0.7111 |
| ONNX INT8-DR | 0.912 | 72.8 | 0.7157 |

## License

This repository is provided for academic research purposes.
