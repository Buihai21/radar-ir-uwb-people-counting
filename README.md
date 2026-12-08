# Indoor People Counting System (0–5 People) Using IR-UWB Radar & Deep Learning
*(Hệ thống Đếm người Trong nhà 0–5 người bằng Radar xung siêu băng rộng IR-UWB và Học sâu)*

**Interdisciplinary Integrated Project — Faculty of Electrical and Electronic Engineering, Phenikaa University**  
- **Author (Sinh viên thực hiện)**: Bui Trong Tri Hai (`22014458`, Class `K16AIR`)  
- **Supervisor (Giảng viên hướng dẫn)**: Dr. Le Minh Huy  

---

## Overview (Tổng quan)

This project implements an end-to-end, device-free indoor people counting system (0 to 5 people) using a **Novelda X4-XM03 IR-UWB (Radar xung siêu băng rộng)** sensor (`20 FPS — số khung hình mỗi giây`, `903 range bins — ô cự ly`, `0.2 m – 6.0 m`) combined with a compact deep learning model (**MediumRadarResNet — Mạng thặng dư** + **Asymmetric Radar-CBAM — Cơ chế chú ý CBAM**, `914,894` parameters).

No post-prediction threshold calibration is used; prediction is plain argmax.

### Key Characteristics (Đặc điểm chính)
- **Privacy & Device-Free Sensing (Quyền riêng tư & không cần mang thiết bị)**: No camera images or identity are collected; works in darkness and through non-metallic obstacles.
- **1:1 Offline–Realtime Signal Pipeline (Chuỗi xử lý tín hiệu đồng bộ 1:1)**: **ERA / MTI (Lọc nền tĩnh trung bình chạy theo hàm mũ)** via `StreamingMTIFilter` (`α = 0.08`) applied **before** **Sliding Window (Cửa sổ trượt)** segmentation (`40 frames = 2.0 s` at `20 FPS`, **Stride — bước trượt** `20 frames`, `50%` overlap) and per-window **Z-Score Normalization (Chuẩn hóa Z-Score)** producing `[Batch, 1, 40, 903]`.
- **Compact Architecture (`914,894` parameters)**: Asymmetric `3×7` stem + 4 **ResBlock (Khối thặng dư)** stages (`32 → 64 → 128 → 128`) with **Asymmetric Radar-CBAM (Cơ chế chú ý CBAM)** (`3×7` Spatial Attention) embedded in all 4 blocks; designed for real-time (`20 fps` radar sampling).
- **Leakage-Free File-Grouped Evaluation (Đánh giá chống rò rỉ dữ liệu theo tệp đo)**: 5-fold **StratifiedGroupKFold (Chia fold phân tầng theo nhóm file đo, `seed = 42`)** grouped strictly by 25 independent recording files (`1,951` sliding windows: `0: 182`, `1: 193`, `2: 288`, `3: 304`, `4: 428`, `5: 556`). Training uses **OrdinalCrossEntropyLoss** (`center_prob = 0.94`), **AdamW (Bộ tối ưu AdamW, `lr = 7e-4`)**, **CosineAnnealingLR (Lịch học Cosine Annealing)**, **Batch Size (Kích thước lô) `32`**, max `100` **Epochs (Lượt duyệt dữ liệu)**, and **Early Stopping (Dừng sớm, `patience = 35`)**.

---

## Verified OOF (Out-Of-Fold — Đánh giá ngoài fold) Results (1,951 Windows, Plain Argmax — Quy tắc argmax)

Run directory: `results/runs/20261209_004000_retrain` (trained on **GPU — Bộ xử lý đồ họa** `NVIDIA GeForce RTX 3050 Laptop GPU`, `47.39 min`).

| Metric (Chỉ số đánh giá) | Value (Giá trị) | Notes (Ghi chú) |
| :--- | :---: | :--- |
| **Top-1 Accuracy (Độ chính xác tuyệt đối)** | **58.07%** (1,133 / 1,951) | Primary classification metric (chỉ số phân loại chính) |
| **MAE (Mean Absolute Error — Sai số tuyệt đối trung bình)** | **0.477 people (người)** | Primary ordinal counting error (sai số đếm thứ tự chính) |
| **±1 Tolerance Accuracy (Độ chính xác dung sai ±1)** | **95.18%** (1,857 / 1,951) | Secondary metric only (chỉ số phụ — xem lưu ý bên dưới) |
| **Severe Error ≥ 2 people (Lỗi nghiêm trọng ≥ 2 người)** | **4.82%** (94 / 1,951) | Off-by-two or greater errors (lệch từ 2 người trở lên) |
| **±2 Tolerance Accuracy (Dung sai ±2 người)** | **99.13%** (1,934 / 1,951) | Off-by-two tolerance |
| **Macro F1 / Weighted F1 (Điểm F1 TB vĩ mô / TB trọng số)** | **0.6092 / 0.5729** | Per-class F1: 0 (`0.9227`), 1 (`0.7886`), 2 (`0.5357`), 3 (`0.3736`), 4 (`0.3571`), 5 (`0.6777`) |
| **Best Val Loss (Hàm mất mát kiểm định thấp nhất)** | **0.7826** (Fold 1, Ep 15) / **1.0685** (5-fold mean, Ep 9) | Saved via **Checkpoint (Điểm lưu trọng số tốt nhất)** |

> **Important metric framing (Lưu ý diễn giải chỉ số)**: ±1 tolerance is a secondary, task-specific metric for ordinal counting. It is NOT a standard classification metric and must never be reported without Top-1 and MAE. A ±1 error is acceptable for **HVAC (Hệ thống sưởi – thông gió – điều hòa không khí)**/energy use, not for safety or evacuation.

---

## Limitations (Hạn chế)

- **Weak mid-range occupancy classes (3–4 people — Lớp 3–4 người yếu)**: Per-class Argmax **F1-Score (Điểm F1)** drops to `0.3736` (class 3) and `0.3571` (class 4) because the single-channel radar captures range only — no **AoA (Angle of Arrival — Góc tới)** — making it vulnerable to **Body Shadowing (Che khuất thân thể)** and **Multipath Propagation (Tán xạ đa đường)** when multiple people cluster together.
- **No independent held-out test set (Chưa có tập kiểm thử độc lập)**: All `1,951` windows belong to the 5-fold **OOF (Đánh giá ngoài fold)** evaluation from a single indoor room. No claim is made about generalisation to unseen rooms or unseen subjects.
- **Unrecorded person overlap across files (Chưa ghi nhận trùng lặp người giữa 25 tệp đo)**: Participant identity overlap across the 25 recording files was not logged during collection, so person-level generalisation cannot be proven from the current dataset.
- **Unmeasured inference latency (Chưa đo độ trễ suy luận thực tế)**: Inference latency has not yet been benchmarked on target hardware (**CPU — bộ xử lý trung tâm / GPU — bộ xử lý đồ họa**); the pipeline is designed for real-time (`20 fps` radar sampling), not yet proven with wall-clock latency measurements.

---

## Project Structure (Cấu trúc dự án)

```text
.
├── main/               # Central CLI menu (run.py) & global configuration (config.py)
├── moitruong/          # Novelda X4-XM03 UART driver & data collection GUI
├── preprocessing/      # ERA clutter removal, sliding window, Z-Score & visualization
├── model/              # MediumRadarResNet + Asymmetric Radar-CBAM (cnn_model.py)
├── train/              # 5-Fold GroupKFold training, Argmax table & figure exporters
├── realtime/           # Real-time 5-Fold Ensemble counting GUI (COM / CSV replay, plain argmax)
├── results/            # Trained weights (best_model.pth, ensemble/fold_1..5.pth), history.csv, oof_probs.npy & tables/
├── figure/             # 300 DPI evaluation figures (ma_tran_nham_lan_tuyet_doi.png, bang_chi_so_danh_gia.png, duong_cong_huan_luyen.png)
├── build_deck_v3.py    # Reproducible defense slide deck & speaking script generator
└── slide_bao_ve/       # Generated defense slides (20 slides), speaking script, glossary & change logs
```

*(Note: The raw `data/` directory containing 25 CSV recordings and `processed_dataset.npz` (~1.17 GB) is excluded via `.gitignore`. Place recordings under `data/class_0` .. `data/class_5` and run `preprocessing/signal_filters.py` to rebuild the cache. Full bilingual glossary: `slide_bao_ve/Bang_Thuat_Ngu.md`.)*

---

## Quick Start (Khởi chạy nhanh)

```bash
python main/run.py
```

Menu options:
1. Collect radar data (`moitruong/collect_data_gui.py`)
2. Preprocess & cache dataset (`preprocessing/signal_filters.py`)
3. Train 5-Fold `MediumRadarResNet` (`train/train.py`)
4. Launch real-time **Ensemble (Trung bình xác suất 5 mô hình fold)** counting GUI (`realtime/live_counting_gui.py`)
