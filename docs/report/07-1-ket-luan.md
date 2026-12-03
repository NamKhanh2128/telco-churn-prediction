# 7.1. Kết luận và hướng phát triển

> Bản nháp — Hải Anh. Số liệu theo tag `v1.0-results` (§ = mục trong `reports/results_snapshot.md`).
> Hạn chế của nghiên cứu nằm ở mục 7.2 (Nhật Linh).

## Kết luận

Nhóm đã xây dựng mô hình dự đoán khách hàng rời mạng với Random Forest làm phương pháp chính, đánh giá
trên ba bộ dữ liệu công khai (IBM Telco là bộ chính, Iranian và Orange là bộ kiểm tra), và đóng gói thành
một ứng dụng web demo. Bốn kết luận chính:

1. **Random Forest vượt trội trên dữ liệu hành vi, nhưng không trên IBM.** Qua 10 lần chia dữ liệu, RF đạt
   AP 0,835 so với 0,465 của Logistic Regression trên Orange, và 0,912 so với 0,769 trên Iranian. Khác
   biệt có ý nghĩa thống kê sau hiệu chỉnh Holm (§7). Trên IBM, hai mô hình ngang nhau (AP 0,666 so với
   0,668, p = 0,60). Dữ liệu có quan hệ phi tuyến như số cuộc gọi tổng đài hay số lần khiếu nại là nơi RF
   có lợi thế. Trên IBM, phần lớn đặc trưng là biến phân loại nên mô hình tuyến tính đã đủ tốt.
2. **Accuracy không đủ để đánh giá.** Mô hình luôn đoán "ở lại" đã đạt Accuracy 0,735 trên IBM (§1). Vì
   vậy nhóm dùng thêm Precision, Recall, F1 cho lớp churn, cùng ROC-AUC và AP để so sánh các mô hình.
3. **Xác suất phải được hiệu chỉnh trước khi ra quyết định.** RF dùng `class_weight` nên xác suất dự đoán
   bị đẩy lên. Platt scaling giảm ECE từ 0,121 xuống 0,029 mà không đổi thứ hạng (§8). Nhờ vậy, các mốc cắt
   theo chi phí hay theo ngân sách mới có nghĩa.
4. **Chính sách theo ngân sách thực tế hơn ngưỡng tối ưu chi phí.** Ngưỡng tối ưu chi phí thay đổi mạnh theo
   giả định (từ 0,034 đến 0,242 ở ba kịch bản chi phí) và liên hệ từ 41% đến 95% số khách (§10). Chính sách top-k với
   ngân sách 20% liên hệ 21% khách trên tập test, bắt được 52% khách sắp rời với Precision 0,65, gấp 2,5
   lần so với chọn ngẫu nhiên (§10). Demo dùng chính sách này.

Về quy trình, toàn bộ tiền xử lý nằm trong pipeline và chỉ học trên tập train. Iranian được chia theo nhóm
dòng trùng để tập test chỉ gồm khách chưa thấy. Ngưỡng và mốc cắt chọn trên validation, tập test chỉ dùng
để báo cáo. Mọi số liệu tái lập được bằng một lệnh (`python -m src.reproduce`) và được ghi lại cùng mã băm
dữ liệu và phiên bản thư viện.

## Hướng phát triển

- **Dữ liệu:** thử trên dữ liệu thật của một nhà mạng, có thời điểm ghi nhận cho từng bản ghi, để kiểm tra
  rủi ro rò rỉ theo thời gian của các cột như `Complains` (mục 3) và dự đoán theo từng kỳ.
- **Mô hình:** thử gradient boosting (XGBoost, LightGBM) và mô hình thời gian sống sót (survival analysis)
  để dự đoán *khi nào* khách rời đi, không chỉ *có* rời hay không.
- **Chi phí và hiệu quả thật:** thay chi phí giả định bằng số liệu thật, và đo hiệu quả của chiến dịch giữ
  chân bằng thử nghiệm A/B (uplift modeling) thay vì giả định tỉ lệ giữ chân.
- **Hệ thống:** nối giải thích SHAP cho từng khách vào API; chặn giá trị phân loại không hợp lệ; thêm xác
  thực, ghi log, giám sát dữ liệu trôi và quy trình train lại định kỳ; hỗ trợ dự đoán theo lô cho toàn bộ
  tập khách.
