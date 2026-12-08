# Indoor People Counting System (0–5 People) Using IR-UWB Radar & Deep Learning

**Interdisciplinary Integrated Project — Faculty of Electrical and Electronic Engineering, Phenikaa University**  
- **Author**: Bui Trong Tri Hai (`22014458`, Class `K16AIR`)  
- **Supervisor**: Dr. Le Minh Huy  

---

## Overview

This project implements an end-to-end, device-free indoor people counting system (0 to 5 people) using a **Novelda X4-XM03 IR-UWB radar** (`20 fps`, `903 range bins`, `0.2 m – 6.0 m`) combined with a compact deep learning model (**MediumRadarResNet + Asymmetric Radar-CBAM**, `914,894` parameters).

No post-prediction threshold calibration is used; prediction is plain argmax.

### Key Characteristics
- **Privacy & Device-Free Sensing**: No camera images or identity are collected; requires no wearable tags and works in darkness or through non-metallic obstacles.
- **1:1 Offline–Realtime Signal Pipeline**: Exponential Running Average static clutter removal (`StreamingMTIFilter`, `α = 0.08`) applied **before** sliding-window segmentation (`40 frames = 2.0 s` at `20 fps`, stride `20 frames`, `50%` overlap) and per-window Z-Score normalization (`[Batch, 1, 40, 903]`).
- **Compact Architecture (`914,894` parameters)**: Asymmetric `3×7` stem + 4 `ResBlock` stages (`32 → 64 → 128 → 128`) with **Asymmetric Radar-CBAM** (`3×7` Spatial Attention) embedded in all 4 blocks; designed for real-time (`20 fps` radar sampling).
- **Leakage-Free File-Grouped Evaluation**: 5-fold `StratifiedGroupKFold` (`seed = 42`) grouped strictly by 25 independent recording files (`1,951` sliding windows: `0: 182`, `1: 193`, `2: 288`, `3: 304`, `4: 428`, `5: 556`).

---

## Verified Out-Of-Fold Results (1,951 Windows, Plain Argmax)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Top-1 Exact Accuracy** | **58.69%** (1,145 / 1,951) | Primary classification metric |
| **Mean Absolute Error (MAE)** | **0.466 people** | Primary ordinal counting error |
| **±1 Tolerance Accuracy** | **95.44%** (1,862 / 1,951) | Secondary metric only (see note below) |
| **Severe Error (≥ 2 people)** | **4.56%** (89 / 1,951) | Off-by-two or greater errors |
| **Macro F1 / Weighted F1** | **0.6181 / 0.5876** | Per-class F1: 0 (`0.8351`), 1 (`0.7572`), 2 (`0.6103`), 3 (`0.4361`), 4 (`0.4283`), 5 (`0.6415`) |
| **Best Validation Loss** | **0.7007** | Reached at Epoch 10 (`AdamW lr=7e-4`, `batch=32`, `patience=35`) |

> **Important metric framing**: ±1 tolerance is a secondary, task-specific metric for ordinal counting. It is NOT a standard classification metric and must never be reported without Top-1 and MAE. A ±1 error is acceptable for HVAC/energy use, not for safety or evacuation.

---

## Limitations

- **Weak mid-range occupancy classes (3–4 people)**: Per-class Argmax F1 drops to `0.4361` (class 3) and `0.4283` (class 4) because the single-channel radar captures range only (no Angle of Arrival / AoA), making it vulnerable to body shadowing and multipath interference when multiple people cluster together.
- **No independent held-out test set**: All `1,951` windows belong to the 5-fold OOF evaluation from a single indoor room. No claim is made about generalisation to unseen rooms or unseen subjects.
- **Unrecorded person overlap across files**: Participant identity overlap across the 25 recording files was not logged during collection, so person-level generalisation cannot be proven from the current dataset.
- **Unmeasured inference latency**: Inference latency has not yet been benchmarked on target hardware; the pipeline is designed for real-time (`20 fps` radar sampling), not yet proven with wall-clock CPU/edge latency measurements.

---

## Project Structure

```text
.
├── main/               # Central CLI menu (run.py) & global configuration (config.py)
├── moitruong/          # Novelda X4-XM03 UART driver & data collection GUI
├── preprocessing/      # ERA static clutter removal, sliding window, Z-Score & visualization
├── model/              # MediumRadarResNet + Asymmetric Radar-CBAM (cnn_model.py)
├── train/              # 5-Fold GroupKFold training, Argmax table & figure exporters
├── realtime/           # Real-time 5-Fold Ensemble counting GUI (COM / CSV replay, plain argmax)
├── results/            # Trained weights (best_model.pth, ensemble/fold_1..5.pth), OOF probs & Argmax tables
├── figure/             # 300 DPI evaluation figures
├── build_deck_v3.py    # Reproducible defense slide deck & speaking script generator
└── slide_bao_ve/       # Generated defense slides (20 slides), speaking script & change logs
```

*(Note: The raw `data/` directory containing 25 CSV recordings and `processed_dataset.npz` (~1.17 GB) is excluded via `.gitignore`. Place recordings under `data/class_0` .. `data/class_5` and run `preprocessing/signal_filters.py` to rebuild the cache.)*

---

## Quick Start

```bash
python main/run.py
```

Menu options:
1. Collect radar data (`moitruong/collect_data_gui.py`)
2. Preprocess & cache dataset (`preprocessing/signal_filters.py`)
3. Train 5-Fold `MediumRadarResNet` (`train/train.py`)
4. Launch real-time counting GUI (`realtime/live_counting_gui.py`)
