# Cập Nhật Slide 20 — Ghi Chú Minh Bạch Về Ensemble 5-Fold

*(Áp dụng Phương án A: không tạo số liệu LOFO bị rò rỉ dữ liệu; không tự sửa file `.pptx`.)*

---

## 1. Câu chữ để dán vào Slide 20 (Backup)

> Hệ thống demo dùng ensemble 5 fold: trung bình xác suất Softmax của 5 checkpoint rồi argmax, nhằm giảm phương sai khi chạy trên dữ liệu mới.
>
> Độ chính xác của ensemble chưa được đo độc lập trên tập này, vì mỗi cửa sổ nằm trong tập train của 4/5 mô hình. Mốc đánh giá trung thực là OOF từng fold: Top-1 58,07%, MAE 0,477 người, ±1 95,18% (phụ).

---

## 2. Câu trả lời chuẩn bị sẵn cho hội đồng

1. **Hỏi:** "Độ chính xác của chính cái ensemble mà em demo là bao nhiêu?"
   **Đáp:** "Chưa đo độc lập được trên 25 file hiện có, vì mỗi cửa sổ đã nằm trong tập train của 4/5 mô hình. Con số trung thực em báo cáo là OOF từng fold 58,07%. Muốn đo ensemble thì cần tập test độc lập ngoài 25 file này, em xếp vào hướng phát triển."

2. **Hỏi:** "Vậy sao em còn dùng ensemble?"
   **Đáp:** "Để giảm phương sai khi chạy trên dữ liệu mới chưa từng thấy, đây là cách dùng ensemble chuẩn trong thực tế. Em không dùng nó để thổi phồng số đo."

3. **Hỏi:** "Sao không đo LOFO bằng cách trung bình 4 mô hình còn lại?"
   **Đáp:** "Vì 4 mô hình đó đều đã train trên cửa sổ đang chấm, trung bình chúng là rò rỉ, số sẽ bị thổi phồng nên em không làm."
