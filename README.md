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
- **Leakage-Free File-Grouped Evaluation (Đánh giá chống rò rỉ dữ liệu theo tệp đo)**: 5-fold **StratifiedGroupKFold (Chia fold phân tầng theo nhóm file đo, `seed = 42`)** grouped strictly by 25 independent recording files (`1,951` sliding windows: `0: 182`, `1: 193`, `2: 288`, `3: 304`, `4: 428`, `5: 556`). Training uses **OrdinalCrossEntropyLoss** (`center_prob = 0.94`; lớp biên `0` và `5` nhận `0,97` do không có lân cận một phía `0,94 + 0,03`), **AdamW (Bộ tối ưu AdamW, `lr = 7e-4`, `weight_decay = 1e-4`)**, **CosineAnnealingLR (Lịch học Cosine Annealing, `T_max = 100`, `η_min = 1e-6`)**, **Batch Size (Kích thước lô) `32`**, max `100` **Epochs (Lượt duyệt dữ liệu)**, and **Early Stopping (Dừng sớm, `patience = 35`)**.
  - Tăng cường dữ liệu (**Data Augmentation**) trên từng batch: nhiễu Gaussian `σ = 0,012`, co giãn biên độ `0,92–1,08`, trượt thời gian `±2` frame; **gradient clipping (cắt ngưỡng gradient)** ở `2,0`; `AdamW weight_decay = 10⁻⁴`.
  - Do dừng sớm ở epoch `40–71`, **LR (Learning Rate — tốc độ học)** thực tế khi dừng còn `~3–5×10⁻⁴`, chưa anneal tới `η_min = 10⁻⁶`.
  - Chạy lại với cùng `seed = 42` cho kết quả dao động khoảng `±0,6` điểm `%` Top-1 do tính không xác định của GPU (lần train trước `58,69%`, lần này `58,07%`).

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
| **Val Loss thấp nhất trong 5 fold (Hàm mất mát kiểm định)** | **0.7826** (Fold 1, Ep 15) / **1.0685** (5-fold mean, Ep 9) | Val loss thấp nhất trong 5 fold: 0.7826 (Fold 1, Ep 15) — các fold có tập val khác nhau nên con số này chỉ mang tính tham khảo, không dùng để xếp hạng model |

> **Important metric framing (Lưu ý diễn giải chỉ số)**: ±1 tolerance is a secondary, task-specific metric for ordinal counting. It is NOT a standard classification metric and must never be reported without Top-1 and MAE. A ±1 error is acceptable for **HVAC (Hệ thống sưởi – thông gió – điều hòa không khí)**/energy use, not for safety or evacuation.

---

## Limitations (Hạn chế)

- **Weak mid-range occupancy classes (3–4 people — Lớp 3–4 người yếu)**: Per-class Argmax **F1-Score (Điểm F1)** drops to `0.3736` (class 3) and `0.3571` (class 4) because the single-channel radar captures range only — no **AoA (Angle of Arrival — Góc tới)** — making it vulnerable to **Body Shadowing (Che khuất thân thể)** and **Multipath Propagation (Tán xạ đa đường)** when multiple people cluster together.
- **No independent held-out test set (Chưa có tập kiểm thử độc lập)**: All `1,951` windows belong to the 5-fold **OOF (Đánh giá ngoài fold)** evaluation from a single indoor room. No claim is made about generalisation to unseen rooms or unseen subjects.
- **Unrecorded person overlap across files (Chưa ghi nhận trùng lặp người giữa 25 tệp đo)**: Participant identity overlap across the 25 recording files was not logged during collection, so person-level generalisation cannot be proven from the current dataset.
- **Measured inference latency (Độ trễ suy luận thực tế trên GPU — chưa đo trên CPU nhúng)**: Độ trễ suy luận trung bình `38,48 ms` (`p95 = 30,78 ms`, đo trên `61` cửa sổ CSV mẫu) trên **GPU (Bộ xử lý đồ họa)** `NVIDIA GeForce RTX 3050 Laptop GPU` (ensemble 5 fold, plain argmax, bước suy luận `20 frame = 1,0 s @ 20 FPS`, lưu tại `results/realtime_latency.txt`); độ trễ trên thiết bị nhúng chỉ dùng **CPU (Bộ xử lý trung tâm)** chưa được đo.
- **Temporal roll wrap-around artifact (Mối nối quấn vòng khi tăng cường dữ liệu)**: Augmentation trượt thời gian dùng `torch.roll` (`±2` frame) có tạo mối nối quấn vòng phi vật lý giữa đầu và cuối cửa sổ.
- **ERA warm-up transient (Nhiễu quá độ khởi tạo bộ lọc ERA)**: Cửa sổ đầu mỗi file đo chứa transient khởi tạo **ERA (Lọc nền tĩnh trung bình chạy theo hàm mũ)** (`~1,3%` mẫu, khoảng `25/1.951` cửa sổ).
- **Ensemble accuracy not independently measured (Độ chính xác của ensemble chưa được đo độc lập)**: The real-time system (`realtime/live_counting_gui.py`) averages the **Softmax (Hàm Softmax — chuẩn hóa thành xác suất)** probabilities of all 5 checkpoints (`results/ensemble/fold_1.pth` .. `fold_5.pth`) before applying **plain argmax (quy tắc argmax trực tiếp)** to reduce prediction **variance (phương sai)** on unseen live data, not to inflate metrics on the current dataset. Across the existing `25` recording files (`1,951` windows), a leakage-free accuracy of the 5-fold **Ensemble (Trung bình xác suất của 5 mô hình fold)** cannot be measured because every window lies in the training set of `4` out of `5` models — only `1` model has never seen it, which is precisely the per-fold **OOF (Đánh giá ngoài fold)** prediction already reported above. Therefore, the sole honest benchmark on these `1,951` windows remains 5-fold **OOF** (**Top-1 `58.07%`**, **MAE `0.477` people (người)**, **±1 `95.18%`** secondary metric / chỉ số phụ); measuring the ensemble on an independent held-out test set outside these `25` files is left for future work alongside collecting additional data.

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
├── results/            # Trained ensemble weights (ensemble/fold_1..5.pth), history.csv, oof_probs.npy, realtime_latency.txt & tables/
├── figure/             # 300 DPI evaluation figures (ma_tran_nham_lan_argmax.png, bang_chi_so_danh_gia.png, duong_cong_huan_luyen.png)
├── build_deck_v3.py    # Reproducible defense slide deck & speaking script generator
└── slide_bao_ve/       # Generated defense slides (20 slides), speaking script, glossary & change logs
```

*(Note: The raw `data/` directory containing 25 CSV recordings and `processed_dataset.npz` (~1.17 GB) is excluded via `.gitignore`. Place recordings under `data/class_0` .. `data/class_5` and run `preprocessing/signal_filters.py` to rebuild the cache. Full bilingual glossary: `slide_bao_ve/Bang_Thuat_Ngu.md`.)*

---

## Quick Start (Khởi chạy nhanh)

Cài đặt môi trường từ `requirements.txt` (`pip install -r requirements.txt`), sau đó khởi chạy menu điều phối:

```bash
python main/run.py
```

Trình tự 4 bước chuẩn (và tùy chọn 5 xuất lại bảng/hình):
1. **Thu thập dữ liệu radar** (`moitruong/collect_data_gui.py`) — ghi CSV kèm sidecar `.meta.json`.
2. **Tiền xử lý & đóng gói cache** (`preprocessing/signal_filters.py`) — lọc ERA (`α = 0,08`) trước, cắt cửa sổ `40/20` và Z-Score sau, lưu `data/cache/processed_dataset.npz` và `data/metadata.json`.
3. **Huấn luyện 5-Fold + Xuất bảng/hình & Promote** — chạy `train/train.py --run-dir results/runs/<YYYYMMDD_HHMMSS>_train`, tự động promote `oof_probs.npy`, `history.csv`, `ensemble/fold_1..5.pth` vào `results/` rồi chạy `train/export_report_tables.py` và `train/export_standard_report_figures.py`.
4. **Suy luận thời gian thực** (`realtime/live_counting_gui.py`) — nạp bắt buộc đủ 5 checkpoint **Ensemble (Trung bình xác suất 5 mô hình fold)**, bước trượt `INFERENCE_STEP = 20` (khớp 1:1 với offline), làm mượt majority vote cửa sổ 3, ghi thống kê độ trễ `results/realtime_latency.txt`.
5. **Xuất bảng & hình từ kết quả mới nhất** — chạy trực tiếp `train/export_report_tables.py` (đọc `split.json`) và `train/export_standard_report_figures.py` mà không cần train lại.
