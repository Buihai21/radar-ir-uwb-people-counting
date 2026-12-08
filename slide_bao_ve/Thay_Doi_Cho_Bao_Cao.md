# HƯỚNG DẪN CHỈNH SỬA THỦ CÔNG CHO BÁO CÁO WORD (`buitrongtrihai-22014458_0_wstq.docx`)

Tài liệu này liệt kê **chính xác từng mục cần sửa bằng tay trong Microsoft Word** để báo cáo đồng bộ 100% với **lần huấn luyện mới nhất (`results/runs/20261209_004000_retrain`)**, chỉ dùng **quy tắc argmax (chọn lớp có xác suất cao nhất)**, không dùng hiệu chuẩn ngưỡng, và bổ sung chú thích tiếng Việt cho các thuật ngữ tiếng Anh theo `slide_bao_ve/Bang_Thuat_Ngu.md`.

---

## 1. Mục 1.2 (Mục tiêu) — Sửa diễn đạt về quyền riêng tư & chú thích thuật ngữ
- **Thay cụm** *"bảo vệ quyền riêng tư tuyệt đối 100%"* $\rightarrow$ *"không thu thập hình ảnh quang học hay thông tin danh tính cá nhân"*.
- Đảm bảo lần xuất hiện đầu tiên của mỗi thuật ngữ tiếng Anh đều kèm chú thích tiếng Việt (ví dụ: *IR-UWB — Radar xung siêu băng rộng*, *HVAC — Hệ thống sưởi – thông gió – điều hòa không khí*).

---

## 2. Mục 2.1.2 (Kịch bản thu dữ liệu) — Bổ sung Bảng phân bố dữ liệu (đang thiếu)

| Lớp nhãn (Ground Truth — Nhãn thực tế) | Số tệp đo (CSV) | Số mẫu cửa sổ trượt (Sliding Window) | Tỷ lệ (%) |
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
- **Xóa sạch**: Toàn bộ mục hiệu chuẩn ngưỡng hậu xử lý, công thức xác suất tích lũy, danh sách ngưỡng alpha/cutoff.
- **Thay bằng**:
  > **• Khối quyết định đầu ra (Argmax — chọn lớp có xác suất cao nhất):** Từ phân phối xác suất đầu ra của hàm Softmax (chuẩn hóa thành xác suất) cho 6 lớp, số lượng người dự đoán được xác định trực tiếp bằng quy tắc `argmax`. Hệ thống không sử dụng bất kỳ bộ ngưỡng hậu xử lý hay hệ số nhân lớp nào nhằm đảm bảo tính minh bạch, dễ tái lập và tránh quá khớp (overfitting) trên tập kiểm định.

---

## 4. Mục 3.1 (Kết quả huấn luyện) — Bảng siêu tham số, Hình đường cong mới & Nhận xét mới
1. **Bổ sung Bảng cấu hình huấn luyện**:

| Thành phần | Cấu hình thực tế (`train/train.py`, `main/config.py`) |
| :--- | :--- |
| Chia dữ liệu | 5-Fold `StratifiedGroupKFold` (chia fold phân tầng theo nhóm file đo, `seed = 42`, 25 tệp đo) |
| Kiến trúc mạng | `MediumRadarResNet` (mạng thặng dư) + `Asymmetric Radar-CBAM` (cơ chế chú ý CBAM), `914.894` tham số |
| Tiền xử lý | `ERA` (lọc nền tĩnh trung bình chạy theo hàm mũ, `α = 0.08`), cửa sổ `40` frame (`2.0 s` ở `20 FPS`), stride `20`, chuẩn hóa Z-Score `[B, 1, 40, 903]` |
| Hàm mất mát (Loss) | `OrdinalCrossEntropyLoss` (`center_prob = 0.94`, lân cận `0.03`) + trọng số lớp căn bậc hai nghịch đảo tần suất |
| Bộ tối ưu & Lịch học | `AdamW` (`lr = 7×10⁻⁴`, `weight_decay = 10⁻⁴`), `CosineAnnealingLR` (giảm tốc độ học theo cosin, `η_min = 10⁻⁶`) |
| Lô & Dừng sớm | `Batch Size = 32`, tối đa `100` Epoch, `Early Stopping` (dừng sớm, `patience = 35`) |
| Quy tắc dự đoán | `Plain Argmax` (chọn lớp xác suất cao nhất, không dùng ngưỡng) |

2. **Thay hình đường cong huấn luyện** bằng tệp mới `figure/duong_cong_huan_luyen.png` *(Trung bình 5 fold ± độ lệch chuẩn, căn đến Epoch chung 40, có đầy đủ đường Val Top-1 và mốc Best epoch)*.
3. **Cập nhật đoạn nhận xét đường cong**:
   > Đường cong hàm mất mát (Loss) và độ chính xác (Accuracy) được tính trung bình ± độ lệch chuẩn qua cả 5 fold (căn theo số epoch ngắn nhất chung là 40 epoch). Hàm mất mát huấn luyện trung bình giảm đều từ **1.33** xuống **0.32** (độ chính xác huấn luyện tăng từ **40.5%** lên **95.0%**). Hàm mất mát kiểm định trung bình đạt cực tiểu **1.0685 tại Epoch 9** (mức thấp nhất trên một fold đơn lẻ đạt **0.7826 tại Fold 1, Epoch 15**), sau đó tăng và dao động do hiện tượng quá khớp (overfitting); cơ chế lưu trọng số tốt nhất (Checkpoint) giúp bảo toàn mô hình tại điểm val loss tối ưu của mỗi fold. Trên tập kiểm định, độ chính xác tuyệt đối trung bình **Val Top-1** dao động khoảng **39.3% – 56.7%** (từ Epoch 5 đến 40), trong khi chỉ số phụ **Val dung sai ±1** dao động khoảng **77.5% – 96.9%**.

---

## 5. Mục 3.2 (Ma trận nhầm lẫn) — Thay bằng Hình Argmax mới & Cập nhật toàn bộ số %
- **Thay hình ảnh** bằng tệp mới `figure/ma_tran_nham_lan_tuyet_doi.png` (đường chéo chính: `173 / 166 / 154 / 102 / 150 / 388` trên 1.951 mẫu OOF — đánh giá ngoài fold).
- **Cập nhật toàn bộ tỷ lệ Recall (độ nhạy) theo hàng thực tế**:
  - Lớp 0 (0 người): **`95.1%`** (`173/182`)
  - Lớp 1 (1 người): **`86.0%`** (`166/193`)
  - Lớp 2 (2 người): **`53.5%`** (`154/288`)
  - Lớp 3 (3 người): **`33.6%`** (`102/304`)
  - Lớp 4 (4 người): **`35.1%`** (`150/428`)
  - Lớp 5 (5 người): **`69.8%`** (`388/556`)
- **Phân bố sai lệch sang các lớp liền kề ($\pm 1$)**:
  - Thực tế 2 người: nhầm sang 1 người **`18.1%`** (`52/288`) hoặc 3 người **`20.8%`** (`60/288`).
  - Thực tế 3 người: nhầm sang 2 người **`26.6%`** (`81/304`) hoặc 4 người **`31.9%`** (`97/304`).
  - Thực tế 4 người: nhầm sang 3 người **`16.8%`** (`72/428`) hoặc 5 người **`41.1%`** (`176/428`).
  - Thực tế 5 người: nhầm sang 4 người **`27.7%`** (`154/556`).
- **Lỗi nghiêm trọng ($\ge 2$ người)**: Tổng cộng **`4.82%`** (`94/1.951` mẫu). Cụ thể, lớp 0 không có mẫu nào bị nhầm sang 3–5 người (`0/182`), và lớp 5 không có mẫu nào bị nhầm sang 0 người (`0/556`, còn 1 mẫu `0.2%` nhầm sang 1 người).

---

## 6. Mục 3.3 (Đánh giá tổng thể) — Thay bằng Bảng Kết quả Plain Argmax mới + Bảng từng Fold + Hạn chế

### Bảng kết quả tổng thể OOF (Đánh giá ngoài fold, 1.951 mẫu — Plain Argmax)

| Chỉ số đánh giá | Giá trị | Ghi chú |
| :--- | :---: | :--- |
| **Top-1 Accuracy (Độ chính xác tuyệt đối)** | **58.07%** (`1.133 / 1.951`) | Chỉ số phân loại chính |
| **MAE (Sai số tuyệt đối trung bình)** | **0.477 người** | Chỉ số sai số đếm thứ tự chính |
| **Dung sai ±1 người** | **95.18%** (`1.857 / 1.951`) | Chỉ số phụ — luôn báo cáo kèm Top-1 & MAE |
| **Lỗi nghiêm trọng ($\ge 2$ người)** | **4.82%** (`94 / 1.951`) | Sai lệch từ 2 người trở lên |
| **Dung sai ±2 người** | **99.13%** (`1.934 / 1.951`) | Sai lệch tối đa 2 người |
| **Macro F1 / Weighted F1** | **0.6092 / 0.5729** | F1 từng lớp: 0 (`0.9227`), 1 (`0.7886`), 2 (`0.5357`), 3 (`0.3736`), 4 (`0.3571`), 5 (`0.6777`) |

*(Có thể chèn thêm biểu đồ `figure/bang_chi_so_danh_gia.png` và bảng kết quả chi tiết 5 fold từ `results/tables/per_fold_summary.csv`.)*

### Bảng kết quả từng Fold (Kiểm định độc lập theo tệp đo)

| Fold | Số tệp kiểm định | Số mẫu kiểm định | Top-1 (%) | MAE (người) | Dung sai ±1 — phụ (%) | Lỗi $\ge 2$ (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 1 | 6 | 428 | 61.45% | 0.414 | 97.43% | 2.57% |
| Fold 2 | 5 | 373 | 69.71% | 0.314 | 98.93% | 1.07% |
| Fold 3 | 5 | 377 | 51.19% | 0.546 | 94.96% | 5.04% |
| Fold 4 | 5 | 415 | 55.18% | 0.487 | 96.14% | 3.86% |
| Fold 5 | 4 | 358 | 52.51% | 0.637 | 87.71% | 12.29% |

### 4 hạn chế cần nêu thẳng thắn
- Lớp 3 và 4 người yếu (`F1 = 0.3736 / 0.3571`) do radar đơn kênh không có góc tới (AoA — Angle of Arrival), chịu ảnh hưởng bởi che khuất thân thể (body shadowing) và tán xạ đa đường (multipath).
- Chưa có tập kiểm thử độc lập (*held-out test set*) ngoài đánh giá 5-fold OOF trên cùng một phòng kín.
- Chưa ghi nhận sự trùng lặp danh tính người giữa 25 tệp đo nên chưa chứng minh được tổng quát hóa theo người mới.
- Hệ thống được thiết kế cho thời gian thực (tốc độ lấy mẫu radar `20 FPS`), nhưng chưa có số liệu đo đạc thực nghiệm độ trễ suy luận trên CPU/GPU mục tiêu.
