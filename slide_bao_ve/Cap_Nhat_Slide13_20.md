# Ghi Chú Cập Nhật Nội Dung Slide 8, 9, 11, 12, 13, 15, 20

*(Toàn bộ số liệu được trích trực tiếp từ `results/tables/per_fold_summary.csv`, `results/history.csv`, `results/oof_probs.npy` và `results/runs/20261209_004000_retrain/split.json`. Không sử dụng hiệu chuẩn ngưỡng, không có số LOFO.)*

---

## Slide 8 — Tiền xử lý & Chuẩn hóa Z-Score (P2-3)
- **Công thức Z-score cần cập nhật trên slide:**
  > `X_norm = (X − μ) / σ` (chỉ chia khi `σ > 10⁻⁶`, ngược lại chỉ trừ `μ`).

---

## Slide 9 — Kiến trúc MediumRadarResNet + Asymmetric Radar-CBAM (P2-2)
- **Câu chữ cần cập nhật trên slide:**
  - Đổi `"Stage 3–4"` thành **`"Block 3–4"`**.
  - Đổi câu mô tả 2 khối cuối thành: **`"hai khối cuối không pool thêm, giữ nguyên 5×112"`**.

---

## Slide 11 — Thiết lập Huấn luyện & Hàm mất mát (P1-2, P1-3, P2-4)
- **Thêm 1 dòng trên slide (P1-2):**
  > Do dừng sớm ở epoch 40–71, LR thực tế khi dừng còn ~3–5×10⁻⁴, chưa anneal tới η_min = 10⁻⁶.
- **Thêm vào Notes Slide 11 (P1-3 & P2-4):**
  > - Tăng cường dữ liệu (augmentation) trên từng batch: nhiễu Gaussian σ = 0,012, co giãn biên độ 0,92–1,08, trượt thời gian ±2 frame; gradient clip ở 2,0; AdamW weight_decay = 10⁻⁴.
  > - Với OrdinalCrossEntropyLoss (center_prob = 0,94), lớp biên 0 và 5 nhận 0,97 do không có lân cận một phía (0,94 + 0,03).

---

## Slide 12 — Giao thức Đánh giá 5-Fold StratifiedGroupKFold (P1-9)
- **Thêm 1 câu vào slide / notes (P1-9):**
  > Chạy lại với cùng seed 42 cho kết quả dao động khoảng ±0,6 điểm % Top-1 do tính không xác định của GPU (lần train trước 58,69%, lần này 58,07%).

---

## Slide 13 — Đường cong Huấn luyện (P0-3, P0-4, P2-14)
- **Hình mới:** `figure/duong_cong_huan_luyen.png` (3 panel: Loss TB 5 fold đến ep 40 có nhãn `Best epoch (trung bình 5 fold): 9`, Accuracy TB 5 fold đến ep 40, và Val Loss từng fold riêng đến đúng epoch dừng 50/71/43/40/40).
- **Câu chữ trên slide & notes (P0-4 mục 5):**
  > Train Top-1 trung bình tăng 40,5% → 95,0% trong 40 epoch chung (Fold 1 đạt 98,36% ở epoch 50).
- **Câu thay thế cho "Best Val Loss 0.7826 (Fold 1, Ep 15)" (P0-3):**
  > Val loss thấp nhất trong 5 fold: 0,7826 (Fold 1, Ep 15) — các fold có tập val khác nhau nên con số này chỉ mang tính tham khảo, không dùng để xếp hạng model.
- **Thêm 1 dòng vào Notes Slide 13 (P2-14):**
  > Train Top-1 đo trên batch đã augment nên thấp hơn một chút so với train sạch.

---

## Slide 15 — Ma trận Nhầm lẫn (P2-10)
- **Đổi tên tệp hình tham chiếu:** `figure/ma_tran_nham_lan_tuyet_doi.png` → **`figure/ma_tran_nham_lan_argmax.png`**.

---

## Slide 20 (Backup) — Bảng Kết Quả Từng Fold (P0-4 & P1-10)

Copy trực tiếp từ `results/tables/per_fold_summary.csv`:

| Fold | Số tệp kiểm định (Val files) | Số mẫu kiểm định (Val windows) | Lớp trong tập val | Top-1 Accuracy (%) | MAE (người) | Dung sai ±1 — chỉ số phụ (%) | Lỗi nghiêm trọng ≥2 (%) | Epoch tốt nhất | Dừng ở epoch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 1 | 6 | 428 | 0, 1, 2, 3, 4, 5 | 61,45 | 0,414 | 97,43 | 2,57 | 15 | 50 |
| Fold 2 | 5 | 373 | 0, 1, 2, 4, 5 | 69,71 | 0,314 | 98,93 | 1,07 | 36 | 71 |
| Fold 3 | 5 | 377 | 0, 3, 4, 5 | 51,19 | 0,546 | 94,96 | 5,04 | 8 | 43 |
| Fold 4 | 5 | 415 | 1, 2, 3, 4, 5 | 55,18 | 0,487 | 96,14 | 3,86 | 5 | 40 |
| Fold 5 | 4 | 358 | 2, 3, 4, 5 | 52,51 | 0,637 | 87,71 | 12,29 | 5 | 40 |

- **Thêm 1 câu vào Notes Slide 20 (P1-10):**
  > Fold 5 thấp một phần vì tập val của nó không có lớp 0–1 dễ nhất; Fold 2 cao một phần vì thiếu lớp 3 khó nhất.
