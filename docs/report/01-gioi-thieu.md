# Chương 1. Giới thiệu

> Bản nháp — Hải Anh. Các chỗ `[cần trích dẫn]` cần nguồn trước khi nộp. Số liệu theo tag `v1.0-results`
> (§ = mục trong `reports/results_snapshot.md`).

## 1.1. Bối cảnh

Thị trường viễn thông đã bão hòa: hầu hết người dùng đã có thuê bao, nên nhà mạng tăng trưởng chủ yếu bằng
cách giành khách của nhau. Chuyển mạng ngày càng dễ, vì vậy tỉ lệ khách rời bỏ dịch vụ (churn) là một chỉ
số được theo dõi sát. Giữ một khách đang có thường tốn ít chi phí hơn nhiều so với tìm một khách mới
[cần trích dẫn]. Nếu biết sớm khách nào có nguy cơ rời đi, nhà mạng có thể tập trung ngân sách chăm sóc
(ưu đãi, gói cước phù hợp, hỗ trợ kỹ thuật) vào đúng nhóm đó thay vì gửi ưu đãi đại trà.

Dữ liệu nhà mạng đang có (thời gian gắn bó, loại hợp đồng, gói cước, tần suất sử dụng, số lần khiếu nại,
số cuộc gọi tổng đài) chứa nhiều tín hiệu về ý định rời mạng. Tuy nhiên các tín hiệu này tương tác với nhau
phức tạp, khó viết thành luật cố định. Học máy cho phép học các quan hệ đó từ dữ liệu lịch sử và trả về
mức rủi ro cho từng khách.

## 1.2. Phát biểu bài toán

Cho thông tin của một khách hàng tại thời điểm dự đoán, gồm đặc điểm nhân khẩu học, dịch vụ đang dùng,
hợp đồng, cước phí và hành vi sử dụng, dự đoán khách đó có rời bỏ dịch vụ hay không.

Đây là bài toán **phân loại nhị phân** với nhãn churn = 1 (rời mạng) và churn = 0 (ở lại). Đầu ra mong
muốn không chỉ là nhãn mà là **xác suất rời mạng**, để:
- xếp hạng khách theo mức rủi ro khi ngân sách chăm sóc có hạn;
- chọn ngưỡng quyết định theo chi phí của hai loại lỗi: bỏ sót một khách sắp rời mạng (false negative)
  thường đắt hơn nhiều so với gửi nhầm ưu đãi cho khách sẽ ở lại (false positive).

Bài toán có hai khó khăn chính:
1. **Mất cân bằng nhãn:** khách rời mạng chỉ chiếm 14–27% tùy bộ dữ liệu, nên Accuracy không phản ánh
   đúng chất lượng mô hình. Một mô hình luôn đoán "ở lại" đã đạt Accuracy 0,735 trên IBM (§1).
2. **Rò rỉ dữ liệu:** dữ liệu công khai có dòng trùng lặp và các đặc trưng có thể được ghi nhận sau thời
   điểm dự đoán. Nếu không xử lý, kết quả đánh giá sẽ cao hơn thực tế.

## 1.3. Mục tiêu

1. Xây dựng mô hình dự đoán churn với **Random Forest** làm phương pháp chính, so sánh với Decision Tree,
   KNN, SVM và Logistic Regression.
2. Đánh giá bằng Accuracy, Precision, Recall, F1-score, cùng ROC-AUC và Average Precision vì dữ liệu mất
   cân bằng. Kiểm tra độ ổn định qua 10 lần chia dữ liệu và kiểm định thống kê sự khác biệt giữa các mô hình.
3. Giải thích mô hình: đặc trưng nào ảnh hưởng nhiều nhất tới nguy cơ rời mạng, ở mức toàn bộ dữ liệu và
   ở mức từng khách.
4. Xây dựng chính sách quyết định thay cho ngưỡng mặc định 0,5: phân tích ngưỡng theo chi phí, và chọn
   chính sách liên hệ theo ngân sách (top-k) cho demo.
5. Đóng gói mô hình thành một ứng dụng web demo: nhập thông tin một khách, nhận xác suất rời mạng, các yếu tố
   chính và khuyến nghị chăm sóc.

## 1.4. Phạm vi

- **Dữ liệu:** 3 bộ dữ liệu công khai: IBM Telco Customer Churn (7.043 khách), Iranian Churn (UCI 563,
  3.150 khách) và Orange Telecom (3.333 khách). **IBM Telco là bộ dữ liệu chính**: mô hình demo,
  phân tích chi tiết và chính sách quyết định đều làm trên IBM. Iranian và Orange dùng để kiểm tra kết
  luận có đúng trên dữ liệu khác hay không.
- **Mô hình:** các mô hình học máy cổ điển trên dữ liệu dạng bảng. Không dùng học sâu, không mô hình hóa
  theo chuỗi thời gian vì dữ liệu không có thời điểm cho từng bản ghi.
- **Chi phí:** chi phí false positive và false negative là giả định có căn cứ, chưa phải số liệu thật của
  một nhà mạng.
- **Hệ thống:** bản demo phục vụ dự đoán từng khách. Không gồm giám sát, train lại tự động hay xác thực
  người dùng.

## 1.5. Đóng góp

1. Một quy trình thực nghiệm chống rò rỉ dữ liệu: tiền xử lý nằm trong pipeline và chỉ fit trên tập train,
   chia theo nhóm cho bộ dữ liệu có dòng trùng, chọn ngưỡng trên validation và chỉ báo cáo trên test.
2. So sánh 6 mô hình trên 3 bộ dữ liệu qua 10 lần chia, có kiểm định thống kê. Kết quả cho thấy RF vượt
   trội trên dữ liệu hành vi (Orange, Iranian) nhưng chỉ ngang Logistic Regression trên IBM (§7).
3. Phân tích Random Forest: calibration xác suất, ablation, so sánh các cách đo tầm quan trọng đặc trưng và
   giải thích SHAP cho từng khách.
4. Ứng dụng web demo có thể tái lập bằng Docker, triển khai công khai.

## 1.6. Bố cục báo cáo

Chương 2 tổng quan các nghiên cứu liên quan. Chương 3 mô tả 3 bộ dữ liệu và kết quả phân tích khám phá,
gồm các vấn đề chất lượng dữ liệu. Chương 4 trình bày phương pháp: tiền xử lý, Random Forest, các mô hình so
sánh, độ đo và cách chọn ngưỡng. Chương 5 trình bày kết quả thực nghiệm. Chương 6 mô tả hệ thống demo.
Chương 7 kết luận, nêu hạn chế và hướng phát triển.
