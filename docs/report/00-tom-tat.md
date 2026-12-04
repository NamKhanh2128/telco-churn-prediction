# Tóm tắt

> Phụ trách: Lê Hải Anh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Đề tài dự đoán khả năng khách hàng viễn thông rời mạng (churn) để giữ chân đúng khách. Dữ liệu chính là IBM
Telco (7.043 khách), đối chiếu thêm trên Orange (3.333 khách) và Iranian (3.150 khách). Tiền xử lý nằm trong
pipeline chống rò rỉ dữ liệu; riêng Iranian được chia theo nhóm các dòng trùng. Rừng ngẫu nhiên (Random
Forest, RF) là phương pháp chính, được so với cây quyết định, KNN, hai biến thể SVM và hồi quy logistic
qua 10 lần chia 70/15/15 bằng kiểm định t có hiệu chỉnh và hiệu chỉnh Holm. Siêu tham số được chọn theo AP
(Average Precision); xác suất của RF được hiệu chỉnh bằng Platt scaling.

Trên tập test IBM, RF đã hiệu chỉnh đạt ROC-AUC 0,851 và AP 0,665; sai số hiệu chỉnh kỳ vọng (ECE) giảm từ
0,121 xuống 0,029. Lợi thế của RF tùy bộ dữ liệu: trên IBM, RF (AP trung bình 0,666) ngang hồi quy logistic
và SVM tuyến tính; trên Orange, RF (0,835) hơn có ý nghĩa cả năm mô hình; trên Iranian, RF (0,912) ngang KNN
và SVM nhân RBF. Liên hệ 20% khách có rủi ro cao nhất đạt độ chuẩn xác 0,650 và độ phủ 0,518 trên tập test
IBM. Bản demo gồm API FastAPI và giao diện web, đóng gói bằng Docker.

**Từ khóa:** khách hàng rời mạng, rừng ngẫu nhiên, hiệu chỉnh xác suất, rò rỉ dữ liệu, chính sách top-k, viễn thông.
