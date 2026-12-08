# HƯỚNG DẪN CHỈNH SỬA THỦ CÔNG CHO BÁO CÁO WORD (`buitrongtrihai-22014458_0_wstq.docx`)

Tài liệu này liệt kê **chính xác từng mục cần sửa bằng tay trong Microsoft Word** để báo cáo đồng bộ 100% với mã nguồn (chỉ dùng **plain argmax**, loại bỏ hoàn toàn hiệu chuẩn ngưỡng, mọi con số truy xuất trực tiếp từ `results/metrics_summary.txt` và `results/tables/`).

---

## 1. Mục 1.2 (Mục tiêu) — Sửa cách diễn đạt về quyền riêng tư
- **Tìm cụm từ**: *"bảo vệ quyền riêng tư tuyệt đối 100%"*
- **Thay bằng**: *"không thu thập hình ảnh quang học hay thông tin danh tính cá nhân"* (tránh khẳng định "tuyệt đối 100%").

---

## 2. Mục 2.1.2 (Kịch bản thu dữ liệu) — Bổ sung Bảng phân bố dữ liệu (đang thiếu)
- Bổ sung bảng phân bố tệp đo và số mẫu cửa sổ (tổng 25 tệp CSV, 1.951 cửa sổ trượt 40 frames / 2.0 s, stride 20, chồng lấp 50%):

| Lớp nhãn | Số tệp đo (CSV) | Số mẫu cửa sổ | Tỷ lệ (%) |
| :--- | :---: | :---: | :---: |
| Lớp 0 (0 người) | 3 | 182 | 9.3% |
| Lớp 1 (1 người) | 3 | 193 | 9.9% |
| Lớp 2 (2 người) | 4 | 288 | 14.8% |
| Lớp 3 (3 người) | 4 | 304 | 15.6% |
| Lớp 4 (4 người) | 5 | 428 | 21.9% |
| Lớp 5 (5 người) | 6 | 556 | 28.5% |
| **Tổng cộng** | **25** | **1.951** | **100.0%** |

---

## 3. Mục 2.2 (Mô tả hệ thống) — XÓA toàn bộ Khối Threshold Adjustment
- **Xóa sạch**: Toàn bộ mục `• Khối Threshold adjustment:`, công thức tính xác suất tích lũy, danh sách ngưỡng alpha, và mọi nội dung về hiệu chuẩn ngưỡng hậu xử lý.
- **Thay bằng 2–3 câu ngắn gọn**:
  > **• Khối quyết định đầu ra (Argmax):** Từ phân phối xác suất Softmax của 6 lớp ở đầu ra mạng học sâu, số lượng người dự đoán được xác định trực tiếp bằng quy tắc `argmax` (chọn lớp có xác suất cao nhất). Hệ thống không sử dụng bất kỳ bộ ngưỡng hậu xử lý hay hệ số điều chỉnh lớp nào nhằm đảm bảo tính đơn giản, dễ tái lập và tránh quá khớp trên tập kiểm định.

---

## 4. Mục 3.1 (Kết quả huấn luyện) — Bổ sung Bảng siêu tham số & Sửa câu nhận xét `Val ±1`
1. **Bổ sung Bảng cấu hình & siêu tham số huấn luyện** (đặt ngay đầu Mục 3.1):

| Thành phần | Cấu hình thực tế trong mã nguồn (`train/train.py`, `main/config.py`) |
| :--- | :--- |
| Chiến lược chia dữ liệu | 5-Fold `StratifiedGroupKFold` (`seed = 42`), nhóm theo 25 tệp đo độc lập |
| Kiến trúc & Số tham số | `MediumRadarResNet` + `Asymmetric Radar-CBAM` (`914.894` tham số) |
| Tiền xử lý | ERA `α = 0.08`, cửa sổ `40` frames (`2.0 s` ở `20 fps`), stride `20`, Z-Score `[B, 1, 40, 903]` |
| Hàm mất mát | `OrdinalCrossEntropyLoss` (`center_prob = 0.94`, lân cận `0.03`) |
| Cân bằng lớp | Trọng số lớp = căn bậc hai của nghịch đảo tần suất lớp |
| Bộ tối ưu & Lịch học | `AdamW` (`lr = 7×10⁻⁴`, `weight_decay = 10⁻⁴`), `CosineAnnealingLR` (`η_min = 10⁻⁶`) |
| Batch size & Dừng sớm | `Batch size = 32`, tối đa `100` epochs, `Early Stopping` (`patience = 35`), Best Val Loss = `0.7007` (Epoch 10) |
| Quy tắc dự đoán | `Plain Argmax` (không dùng hiệu chuẩn ngưỡng) |

2. **Sửa câu nhận xét đường `Val ±1`**:
   - **Tìm câu cũ**: *"đường đánh giá dung sai sai số ±1 người trên tập kiểm định (Val ±1) nhanh chóng vượt ngưỡng 90% ngay từ Epoch 7 và duy trì ổn định trong khoảng từ 94.0% đến 99.0%"*
   - **Thay bằng**: *"đường đánh giá dung sai ±1 người trên tập kiểm định (Val ±1) vượt 90% từ Epoch 7 nhưng dao động trong khoảng 85–99% sau đó, thấp nhất khoảng 85% tại Epoch 16."*

---

## 5. Mục 3.2 (Ma trận nhầm lẫn) — Thay bằng Ma trận Plain Argmax & Cập nhật toàn bộ số %
- **Thay hình ảnh**: Thay Hình ma trận nhầm lẫn hiện tại bằng tệp `figure/ma_tran_nham_lan_tuyet_doi.png` (đường chéo chính: `157 / 145 / 184 / 116 / 203 / 340` trên 1.951 mẫu OOF). Xóa mọi đề cập đến ma trận sau hiệu chuẩn ngưỡng.
- **Cập nhật toàn bộ các tỷ lệ % trong đoạn phân tích theo đúng Ma trận Argmax OOF**:
  - **Độ nhạy (Recall) trên đường chéo chính**:
    - Lớp 0 (0 người): **`86.3%`** (`157/182`) — *(thay cho số cũ 92.3%)*
    - Lớp 1 (1 người): **`75.1%`** (`145/193`) — *(thay cho số cũ 85.5%)*
    - Lớp 2 (2 người): **`63.9%`** (`184/288`)
    - Lớp 3 (3 người): **`38.2%`** (`116/304`)
    - Lớp 4 (4 người): **`47.4%`** (`203/428`)
    - Lớp 5 (5 người): **`61.2%`** (`340/556`) — *(thay cho số cũ 73.0%)*
  - **Phân bố sai lệch sang các lớp liền kề ($\pm 1$)**:
    - Thực tế 2 người: nhầm sang 1 người **`9.4%`** (`27/288`) hoặc 3 người **`19.1%`** (`55/288`).
    - Thực tế 3 người: nhầm sang 2 người **`23.4%`** (`71/304`) hoặc 4 người **`34.2%`** (`104/304`).
    - Thực tế 4 người: nhầm sang 3 người **`11.2%`** (`48/428`) hoặc 5 người **`34.6%`** (`148/428`).
    - Thực tế 5 người: nhầm sang 4 người **`36.0%`** (`200/556`).
  - **Sửa câu về lỗi vùng biên (tránh dùng "tuyệt đối không bao giờ")**:
    - **Thay bằng**: *"Tổng tỷ lệ sai lệch nghiêm trọng ($\ge 2$ người) là **4.56%** (`89/1.951` mẫu). Cụ thể, khi phòng trống (0 người) không có mẫu nào bị dự đoán thành 3–5 người (`0/182`), và khi có 5 người không có mẫu nào bị dự đoán thành 0 người (`0/556`) nhưng vẫn còn 1 mẫu (`0.2%`) bị nhầm sang 1 người."*

---

## 6. Mục 3.3 (Đánh giá tổng thể) — Viết lại ngắn gọn, trung thực với bảng kết quả Plain Argmax duy nhất
- Xóa toàn bộ dòng/số liệu liên quan đến hiệu chuẩn ngưỡng cũ.
- Thay bằng **1 đoạn tổng kết ngắn + 1 bảng kết quả Plain Argmax + 3 gạch đầu dòng hạn chế**:

> Đề tài đã xây dựng hoàn chỉnh hệ thống đếm người (0–5 người) bằng radar IR-UWB Novelda X4-XM03 và mạng `MediumRadarResNet` (`914.894` tham số) sử dụng quy tắc dự đoán `plain argmax` (không dùng ngưỡng hậu xử lý). Trên đánh giá 5-fold Out-Of-Fold theo 25 tệp đo (`1.951` cửa sổ), mô hình đạt độ chính xác tuyệt đối Top-1 **58.69%** (`1.145/1.951`) và sai số tuyệt đối trung bình **MAE = 0.466 người**. Chỉ số phụ dung sai $\pm 1$ người đạt **95.44%** (`1.862/1.951`, lỗi $\ge 2$ người chiếm **4.56%**); dung sai $\pm 1$ chỉ mang tính đặc thù cho bài toán đếm thứ tự (chấp nhận được cho bài toán HVAC/năng lượng, không dùng cho an toàn hay sơ tán) và luôn được báo cáo kèm Top-1 và MAE.

| Phương pháp dự đoán | Top-1 Exact | MAE (người) | Dung sai $\pm 1$ (chỉ số phụ) | Lỗi nghiêm trọng ($\ge 2$) | Macro F1 / Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Plain Argmax OOF (1.951 mẫu)** | **58.69%** (1.145/1.951) | **0.466** | **95.44%** (1.862/1.951) | **4.56%** (89/1.951) | **0.6181 / 0.5876** |

- **Các hạn chế chính cần nêu rõ**:
  - Lớp 3 và 4 người yếu (`F1 = 0.4361 / 0.4283`) do radar đơn kênh chỉ đo cự ly (không có góc tới AoA), chịu ảnh hưởng bởi che khuất thân thể (*body shadowing*) và tán xạ đa đường.
  - Chưa có tập kiểm thử (*held-out test set*) độc lập ngoài 5-fold OOF trên cùng một phòng kín, và chưa ghi nhận trùng lặp danh tính người giữa 25 tệp đo nên chưa chứng minh được khả năng tổng quát hóa sang phòng mới hay người mới.
  - Hệ thống được thiết kế cho thời gian thực (tốc độ lấy mẫu radar `20 fps`) nhưng chưa có số liệu đo đạc thực nghiệm độ trễ suy luận trên phần cứng mục tiêu.
