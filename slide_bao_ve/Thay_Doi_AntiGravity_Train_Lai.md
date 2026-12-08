# NHẬT KÝ THAY ĐỔI — HUẤN LUYỆN LẠI & ĐỒNG BỘ TOÀN BỘ SỐ LIỆU (PLAIN ARGMAX)

## Thông tin lần huấn luyện mới nhất
- **Run directory**: `results/runs/20261209_004000_retrain`
- **Thiết bị**: `NVIDIA GeForce RTX 3050 Laptop GPU` (`PyTorch 2.9.0+cu129`)
- **Thời gian huấn luyện (5 fold)**: `2,843.6 giây` (`47.39 phút`), dừng sớm theo `Early Stopping (patience = 35)` tại các epoch `{1: 50, 2: 71, 3: 43, 4: 40, 5: 40}`
- **Kết quả chính thức mới (1.951 mẫu OOF — Plain Argmax, không dùng hiệu chuẩn ngưỡng)**:
  - **Top-1 Accuracy (Độ chính xác tuyệt đối)**: **`58.07%`** (`1.133 / 1.951`)
  - **MAE (Sai số tuyệt đối trung bình)**: **`0.477` người**
  - **Dung sai ±1 (chỉ số phụ)**: **`95.18%`** (`1.857 / 1.951`)
  - **Lỗi nghiêm trọng ($\ge 2$ người)**: **`4.82%`** (`94 / 1.951`)
  - **Dung sai ±2 người**: **`99.13%`** (`1.934 / 1.951`)
  - **Macro F1 / Weighted F1**: **`0.6092` / `0.5729`**
  - **Best Val Loss**: **`0.7826`** (Fold 1, Epoch 15) | **Best Mean Val Loss (5 fold)**: **`1.0685`** (Epoch 9)

---

## 1. Các tệp đã XÓA
- `figure/training_curves.png` — Xóa bản đồ thị đường cong trùng lặp, chỉ giữ 1 tệp duy nhất `figure/duong_cong_huan_luyen.png`.
- `figure/confusion_matrix_best_single.png` — Xóa ma trận Best Single cũ vì tổng 1.951 mẫu từ 1 fold đơn lẻ bao gồm dữ liệu đã huấn luyện (không tái lập trung thực được); thay bằng bảng `per_fold_summary.csv` ở Backup Slide 2.

## 2. Các tệp đã CHỈNH SỬA / TẠO MỚI
- `train/train.py` — Ghi đầy đủ `history.csv` (7 cột gồm `fold`) cho cả 5 fold, vẽ đường cong trung bình 5 fold ± độ lệch chuẩn có đường `Val Top-1` và mốc `Best epoch`, thêm cảnh báo rõ nếu `StratifiedGroupKFold` rơi về `GroupKFold`.
- `train/export_standard_report_figures.py` — Xóa 100% mảng số ghi cứng; tính trực tiếp ma trận nhầm lẫn và P/R/F1 từ `results/oof_probs.npy`, vẽ đường cong từ `results/history.csv`, tách rõ vùng Macro/Weighted Avg, nhãn song ngữ Anh–Việt.
- `train/export_report_tables.py` — Xóa `Best Val Loss` ghi cứng (đọc động từ `results/history.csv`), bổ sung xuất `results/tables/per_fold_summary.csv` (kết quả kiểm định độc lập từng fold).
- `results/oof_probs.npy`, `results/history.csv`, `results/metrics_summary.txt`, `results/best_model.pth`, `results/ensemble/fold_1..5.pth` — Cập nhật trọng số và kết quả mới nhất từ `results/runs/20261209_004000_retrain`.
- `results/tables/confusion_matrix_argmax.csv`, `results/tables/classification_report_argmax.csv`, `results/tables/tolerance_analysis.csv`, `results/tables/per_fold_summary.csv` *(mới)* — Tái xuất hoàn toàn từ `oof_probs.npy` mới.
- `figure/duong_cong_huan_luyen.png`, `figure/ma_tran_nham_lan_tuyet_doi.png`, `figure/bang_chi_so_danh_gia.png` — Tái xuất 300 DPI từ dữ liệu thật và kiểm tra trực quan từng ảnh.
- `README.md` — Cập nhật toàn bộ kết quả mới (`58.07%`, `MAE 0.477`, `±1 95.18%` phụ), giữ nguyên mục Limitations (cập nhật F1 lớp 3–4 mới) và bổ sung chú thích tiếng Việt theo Bảng thuật ngữ.
- `build_deck_v3.py`, `slide_bao_ve/Slide_Bao_Ve_Do_An_Radar_IR_UWB_v3.pptx`, `slide_bao_ve/Kich_Ban_Thuyet_Trinh_Chi_Tiet.docx` — Đồng bộ 100% số liệu mới, cập nhật Slide 13 theo đường cong trung bình 5 fold, thay Backup Slide 2 bằng Bảng kết quả từng fold, tổng 2.080 từ notes cho 18 slide chính (~15 phút).
- `slide_bao_ve/Bang_Thuat_Ngu.md` *(mới)* — Bảng thuật ngữ song ngữ Anh–Việt đầy đủ.
- `slide_bao_ve/Thay_Doi_Cho_Bao_Cao.md` — Cập nhật toàn bộ số liệu và tên hình mới để tác giả sửa thủ công trong báo cáo Word.
- `slide_bao_ve/Thay_Doi_AntiGravity_Train_Lai.md` *(mới)* — Tệp nhật ký thay đổi này.

---

## 3. Xác minh `results/best_model.pth` so với `results/ensemble/fold_1.pth` (P0-3)
- Kết quả đối chiếu toàn bộ `94` tensor bằng `torch.load(..., map_location="cpu", weights_only=True)`: **`best_model.pth` bằng đúng `fold_1.pth`** (trùng khớp tuyệt đối về tên khóa, kích thước `shape`, kiểu dữ liệu `dtype` và toàn bộ giá trị `torch.equal`). Chênh lệch `4.576` byte kích thước tệp (`3.701.301` vs `3.696.725` byte) chỉ là sai khác siêu dữ liệu đóng gói ZIP/pickle của PyTorch khi lưu hai thời điểm khác nhau. Sau khi xác minh, `results/best_model.pth` đã được xóa bỏ khỏi repo theo P0-3 để thống nhất triển khai bằng ensemble 5 fold.
