# NHẬT KÝ THAY ĐỔI (ANTIGRAVITY) — LOẠI BỎ HIỆU CHUẨN NGƯỠNG & CHUẨN HÓA ĐÁNH GIÁ PLAIN ARGMAX

## 1. Các tệp đã XÓA hoàn toàn
- `train/calibrate_thresholds.py` — Xóa hoàn toàn mã nguồn hiệu chuẩn ngưỡng theo yêu cầu; hệ thống chỉ dùng `plain argmax`.
- `results/optimal_thresholds.json` — Xóa cấu hình ngưỡng đã sinh ra từ bước hiệu chuẩn.
- `results/calibrated_metrics_summary.txt` — Xóa báo cáo số liệu sau hiệu chuẩn.
- `figure/ma_tran_nham_lan_dung_sai_pm1.png` — Xóa hình ma trận nhầm lẫn sau hiệu chuẩn để tránh sử dụng nhầm.
- `results/tables/confusion_matrix_best.csv`, `results/tables/classification_report_best.csv`, `results/tables/overall_comparison.csv` — Xóa các bảng CSV cũ vốn chứa kết quả hậu xử lý ngưỡng; thay bằng các bảng Argmax đặt tên trung thực.

## 2. Các tệp đã CHỈNH SỬA / TẠO MỚI
- `train/train.py` — Gỡ bỏ hoàn toàn khối gọi hiệu chuẩn ngưỡng sau huấn luyện (giữ nguyên lưu `oof_probs.npy`), bổ sung tính toán MAE và lỗi nghiêm trọng (`>= 2` người) cho toàn cục & từng lớp vào `metrics_summary.txt`, sửa docstring từ Squeeze-and-Excitation sang `Asymmetric Radar-CBAM`.
- `realtime/live_counting_gui.py` — Gỡ bỏ `load_calibration_thresholds()`, `self.calib_config` và 3 nhánh áp ngưỡng trong `process_incoming_frame()`; suy luận trực tiếp bằng `argmax` trên trung bình xác suất 5-fold Ensemble.
- `main/run.py` — Xóa mục menu `[5]` (hiệu chuẩn ngưỡng) và cập nhật lựa chọn menu sang `[0-4]`.
- `train/export_report_tables.py` — Viết lại hoàn toàn dùng `plain argmax` trên `oof_probs.npy`, xuất `confusion_matrix_argmax.csv`, `classification_report_argmax.csv` (tính trực tiếp Macro F1 `0.6181`, Weighted F1 `0.5876`), `tolerance_analysis.csv` và làm mới `results/metrics_summary.txt` (chỉ còn Argmax).
- `train/export_standard_report_figures.py` — Xóa ma trận hiệu chuẩn cũ, giữ `ma_tran_nham_lan_tuyet_doi.png` (Argmax OOF), dán nhãn rõ `confusion_matrix_best_single.png` là *Best Single Fold Model — KHÔNG PHẢI KẾT QUẢ CHÍNH* (`64.33%` / `92.47%`), cập nhật `bang_chi_so_danh_gia.png` theo đúng chỉ số Precision/Recall/F1 của Plain Argmax.
- `results/metrics_summary.txt` & `results/tables/*.csv` — Tái xuất đồng bộ 100% theo `plain argmax` (`Top-1 58.69%`, `MAE 0.466`, `±1 95.44%`, `Severe >= 2: 4.56%`).
- `README.md` — Viết lại trung thực lấy `Plain Argmax` làm kết quả chính (`58.69%`, `MAE 0.466`, `±1 95.44%` là chỉ số phụ), thêm đúng 1 dòng ghi chú không dùng hiệu chuẩn ngưỡng, bổ sung mục *Limitations* đầy đủ và sửa cách diễn đạt quyền riêng tư / thời gian thực.
- `build_deck_v3.py` *(mới)* — Mã nguồn tạo bộ slide 20 trang và kịch bản thuyết trình `.docx` đồng bộ hoàn toàn theo khung `plain argmax`, loại bỏ mọi nội dung/số liệu hiệu chuẩn ngưỡng, bổ sung Backup Slide *Hạn chế & Hướng khắc phục* và dán nhãn rõ Backup Slide *Best Single Fold Model*.
- `slide_bao_ve/Slide_Bao_Ve_Do_An_Radar_IR_UWB_v3.pptx` & `slide_bao_ve/Kich_Ban_Thuyet_Trinh_Chi_Tiet.docx` — Tái xuất từ `build_deck_v3.py` (lưu ý: tệp `Slide_Bao_Ve_Do_An_Radar_IR_UWB.pptx` đang bị PowerPoint khóa mở nên bản mới được xuất sang `*_v3.pptx` để không gián đoạn ứng dụng đang mở).
- `slide_bao_ve/Thay_Doi_Cho_Bao_Cao.md` *(mới)* — Hướng dẫn chỉnh sửa thủ công từng mục trong báo cáo Word (`§1.2`, `§2.1.2`, `§2.2`, `§3.1`, `§3.2`, `§3.3`).
- `slide_bao_ve/Thay_Doi_AntiGravity.md` *(mới)* — Tệp nhật ký thay đổi này.
