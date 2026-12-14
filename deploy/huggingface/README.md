---
title: Cảnh báo rời mạng
emoji: 📶
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
short_description: Chấm điểm rủi ro rời mạng và lập danh sách gọi giữ chân
---

# Cảnh báo rời mạng

Bản chạy thử của đồ án IT3190, Nhóm 3: mô hình Random Forest hiệu chỉnh xác suất
(Platt) dự báo khách hàng viễn thông sắp rời mạng, huấn luyện trên dữ liệu mẫu
IBM Telco Customer Churn.

- **Chiến dịch giữ chân**: tải lên file CSV khách hàng (hoặc dùng 1.057 khách
  mẫu), chọn ngân sách liên hệ, xem lợi ích ròng dự kiến và xuất danh sách gọi.
- **Phân tích khách hàng**: xác suất rời mạng, mức rủi ro, các yếu tố đóng góp
  (SHAP) và kịch bản giữ chân của từng khách.
- **Mô hình**: chỉ số trên tập test, so sánh với các mô hình khác, giới hạn.
- **API**: `POST /predict`, `POST /batch` (text/csv), `GET /model-info`,
  `GET /health`; tài liệu tại `/docs`.

File tải lên chỉ được xử lý trong bộ nhớ, không lưu lại. Mã nguồn:
<https://github.com/NamKhanh2128/telco-churn-prediction>.

Space này được đẩy lên bằng `python deploy/huggingface/push_space.py` từ kho mã
nguồn; đừng sửa file trực tiếp ở đây.
