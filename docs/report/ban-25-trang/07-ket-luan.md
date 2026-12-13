# Chương 7. Kết luận

## 7.1. Kết luận

Năm mục tiêu của đề tài đã hoàn thành ở bản chạy cục bộ và trong Docker, và toàn bộ kết quả tái lập được bằng
một lệnh. Bốn kết luận chính:

1. **Lợi thế của RF phụ thuộc vào dữ liệu.** RF hơn có ý nghĩa cả năm đối thủ về AP trên Orange, nhưng chỉ ngang
   các mô hình mạnh nhất trên IBM và Iranian. Không đối thủ nào thắng RF có ý nghĩa trên bộ nào (mục 5.4).
2. **Accuracy đơn lẻ dễ gây hiểu sai.** Trên IBM, Dummy đạt Accuracy 0,735 với Recall bằng 0; trên Orange, KNN
   đạt Accuracy 0,862 (cao hơn Dummy 0,856) nhưng Recall chỉ 0,042. Cần ưu tiên AP, ROC-AUC cùng Precision và
   Recall của lớp rời mạng.
3. **Hiệu chỉnh xác suất làm đầu ra của RF dùng được cho quyết định.** Trọng số lớp là nguyên nhân chính làm
   xác suất bị đẩy lên; Platt scaling với một rừng hạ ECE trên test IBM từ 0,121 xuống 0,029 mà giữ nguyên AP.
4. **Chính sách top-k ổn định hơn ngưỡng tối ưu chi phí khi vận hành.** Ngưỡng tối ưu đòi liên hệ từ 41,3% đến
   95,0% khách tùy giả định, còn top-k 20% giữ chắc ngân sách (Precision 0,650, Recall 0,518), đổi lại khoản tiết
   kiệm mô phỏng thấp hơn (mục 5.3).

## 7.2. Hạn chế

- **Dữ liệu.** IBM là dữ liệu hư cấu và Orange trùng một bộ dữ liệu nhân tạo. Cả ba bộ thiếu mốc thời gian, nên
  chưa kiểm tra được sự thay đổi của dữ liệu theo thời gian và chưa xác minh được `Complains`, `Status` của
  Iranian có trước thời điểm dự đoán; nếu không, AP 0,912 trên Iranian có thể lạc quan. Ý tưởng của 6 đặc trưng
  tạo thêm cho IBM đến từ EDA trên toàn bộ dữ liệu, gồm cả tập test; đây là rò rỉ ở mức thiết kế mà nhóm chưa đo
  ảnh hưởng.
- **Thiết kế đánh giá.** Siêu tham số chỉ được tinh chỉnh một lần trên seed 42 rồi giữ cố định cho 10 lần chia,
  nên kết quả 10 lần chia có thể hơi lạc quan cho mọi mô hình. Trọng số lớp của RF được cố định dù ablation cho
  thấy bỏ nó làm tăng AP trên Iranian; SMOTE nội suy cả biến phân loại; tập test của Iranian và Orange nhỏ (452
  và 500 khách). Một p-value lớn không chứng minh hai mô hình bằng nhau.
- **Chi phí và nhân quả.** Chi phí ưu đãi, tỉ lệ giữ chân và CLV đều là giả định; chưa có dữ liệu can thiệp để
  đo hiệu quả thật của ưu đãi. SHAP và độ quan trọng đặc trưng chỉ phản ánh tương quan, không phải nguyên nhân.
- **Công bằng và hệ thống.** Mới kiểm tra hai thuộc tính trên một lần chia, và mô hình vẫn dùng `gender`,
  `SeniorCitizen` làm đầu vào. Demo hiển thị cùng 5 yếu tố MDI chung cho mọi khách (SHAP từng khách chưa được nối
  vào API), chưa chặn giá trị phân loại lạ khi gọi API trực tiếp, và chưa có chấm điểm hàng loạt, xác thực người
  dùng, giám sát mô hình hay địa chỉ công khai.

## 7.3. Hướng phát triển

- **Dữ liệu và đo lường:** dùng dữ liệu có mốc thời gian để kiểm định theo thời gian và giám sát AP, ECE; thay
  chi phí giả định bằng dữ liệu vận hành và thử nghiệm A/B; mở rộng sang mô hình uplift để đo tác động của ưu đãi.
- **Mô hình:** đưa `class_weight` vào lưới tinh chỉnh, dùng nested CV, thử SMOTE-NC cho biến phân loại; so sánh
  thêm với XGBoost, LightGBM, CatBoost và Random Survival Forests; kiểm tra công bằng trên `Age Group` của Iranian.
- **Hệ thống:** triển khai lên Hugging Face Spaces; nối giải thích SHAP từng khách vào `/predict`; siết miền giá
  trị phân loại trong `api/schemas.py`; bổ sung chấm điểm hàng loạt, ghi log dự đoán và xác thực người dùng.
