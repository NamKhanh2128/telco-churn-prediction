# Tóm tắt

Đề tài xây dựng mô hình dự đoán khả năng khách hàng viễn thông rời mạng (churn) để nhà mạng dồn ngân sách
giữ chân vào đúng khách có rủi ro cao. Rừng ngẫu nhiên (Random Forest, RF) là phương pháp chính, được so sánh
với cây quyết định, KNN, hai biến thể SVM và hồi quy logistic trên ba bộ dữ liệu công khai: IBM Telco (bộ
chính), Orange Telecom và Iranian Churn. Tiền xử lý nằm trong pipeline chỉ học trên tập train, và bộ Iranian
được chia theo nhóm các dòng trùng để tránh rò rỉ dữ liệu. Các mô hình được so sánh theo AP (Average Precision)
qua 10 lần chia, bằng kiểm định t có hiệu chỉnh kèm hiệu chỉnh Holm.

Lợi thế của RF phụ thuộc vào dữ liệu: RF ngang hồi quy logistic và SVM tuyến tính trên IBM (AP 0,666), hơn có ý
nghĩa cả năm mô hình còn lại trên Orange (0,835) và ngang KNN, SVM nhân RBF trên Iranian (0,912). Platt scaling
giảm sai số hiệu chỉnh kỳ vọng của RF trên tập test IBM từ 0,121 xuống 0,029 mà giữ nguyên AP 0,665. Liên hệ
20% khách rủi ro cao nhất đạt độ chuẩn xác 0,650 và độ phủ 0,518. Mô hình được đóng gói thành ứng dụng web
lập danh sách gọi, dùng FastAPI và Docker.

**Từ khóa:** khách hàng rời mạng, rừng ngẫu nhiên, hiệu chỉnh xác suất, rò rỉ dữ liệu, chính sách top-k.
