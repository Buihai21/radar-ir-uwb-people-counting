# Indoor People Counting System (0–5 People) Using IR-UWB Radar & Deep Learning

**Interdisciplinary Integrated Project — Faculty of Electrical and Electronic Engineering, Phenikaa University**  
- **Author**: Bui Trong Tri Hai (`22014458`, Class `K16AIR`)  
- **Supervisor**: Dr. Le Minh Huy  

---

## Overview

This project implements an end-to-end, privacy-preserving indoor people counting system (0 to 5 people) using a **Novelda X4-XM03 IR-UWB radar** (`20 fps`, `903 range bins`, `0.2 m – 6.0 m`) combined with a compact deep learning model (**MediumRadarResNet + Asymmetric Radar-CBAM**, `914,894` parameters) and **Ordinal Threshold Calibration**.

### Key Highlights
- **100% Privacy-Preserving & Device-Free**: No cameras, no wearable tags; works in complete darkness and through non-metallic obstacles.
- **1:1 Offline–Realtime Signal Pipeline**: Exponential Running Average static clutter removal (`StreamingMTIFilter`, `α = 0.08`) applied **before** sliding-window segmentation (`40 frames / 2s`, stride `20`, `50%` overlap) and per-window Z-Score normalization (`[B, 1, 40, 903]`).
- **Compact Architecture (`914,894` params)**: Asymmetric `3×7` stem + 4 `ResBlock` stages (`32 → 64 → 128 → 128`) with **Asymmetric Radar-CBAM** (`3×7` Spatial Attention) embedded in all 4 blocks.
- **Zero Data Leakage**: Evaluated via **5-Fold `StratifiedGroupKFold`** grouped strictly by 25 independent recording files (`1,951` window samples).
- **Strong Practical Performance**:
  - Full 1,951 OOF (Calibrated Ordinal Cutoffs): **60.79% Top-1** (`+2.10%` vs. Argmax) | **95.64% ±1-Person Tolerance**.
  - Full 1,951 OOF (Cumulative Cutoffs): **60.33% Top-1** | **96.21% ±1-Person Tolerance**.

---

## Project Structure

```text
.
├── main/               # Central CLI menu (run.py) & global configuration (config.py)
├── moitruong/          # Novelda X4-XM03 UART driver & data collection GUI
├── preprocessing/      # ERA static clutter removal, sliding window, Z-Score & visualization
├── model/              # MediumRadarResNet + Asymmetric Radar-CBAM (cnn_model.py)
├── train/              # 5-Fold GroupKFold training, threshold calibration & report plotting
├── realtime/           # Real-time 5-Fold Ensemble counting GUI (COM / CSV replay)
├── results/            # Trained weights (best_model.pth, ensemble/fold_1..5.pth), thresholds & metrics
├── figure/             # Publication-grade 300 DPI evaluation figures
├── slide_bao_ve/       # Defense PowerPoint slides (20 slides) & speaking script
└── buitrongtrihai-22014458_EN.docx  # English thesis report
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
5. Calibrate ordinal thresholds (`train/calibrate_thresholds.py`)
