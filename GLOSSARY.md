# Dự đoán khách hàng rời mạng

Từ vựng chung của nhóm khi nói về đánh giá mô hình và quyết định kinh doanh. Báo cáo, slide và
câu trả lời bảo vệ dùng đúng các từ dưới đây.

## Quyết định giữ chân

**Liên hệ (contact)**:
Việc gửi ưu đãi giữ chân cho một khách mà chính sách chọn ra, bất kể khách đó có thật sự sắp rời hay không.
_Avoid_: gắn nhãn churn, flag

**Chi phí ưu đãi (offer cost)**:
Số tiền bỏ ra cho mỗi khách được liên hệ.
_Avoid_: chi phí FP, chi phí dương tính giả

**Tỉ lệ giữ chân (retention rate, r)**:
Phần khách sắp rời ở lại nhờ được liên hệ.
_Avoid_: tỉ lệ thành công chiến dịch

**Giá trị còn lại của khách (remaining customer value, CLV)**:
Doanh thu kỳ vọng từ một khách nếu khách ở lại, bằng cước tháng nhân số tháng kỳ vọng còn lại.
_Avoid_: lifetime value, giá trị vòng đời

**Thiệt hại bỏ sót (miss cost)**:
Thiệt hại quy đổi khi không liên hệ một khách sắp rời, bằng tỉ lệ giữ chân nhân giá trị còn lại của khách.
_Avoid_: chi phí FN, chi phí âm tính giả

**Chi phí chính sách (policy cost)**:
Tổng chi phí ưu đãi của mọi khách được liên hệ cộng thiệt hại bỏ sót của mọi khách sắp rời không được liên hệ.
_Avoid_: classification cost, tổng chi phí sai

**Khoản tiết kiệm (savings)**:
Chi phí chính sách của việc không liên hệ ai trừ chi phí chính sách đang xét. Đây là con số mô phỏng theo giả định chi phí, không phải lợi nhuận thật.
_Avoid_: tiết kiệm so với ngưỡng 0.5, lợi nhuận

## Chính sách liên hệ

**Ngân sách liên hệ (k)**:
Phần trăm khách mà nhà mạng đủ tiền để liên hệ trong một đợt.
_Avoid_: top-k%, hạn mức

**Chính sách top-k (top-k policy)**:
Chính sách liên hệ đúng k% khách có xác suất rời mạng cao nhất.
_Avoid_: chính sách ngân sách, ngưỡng ngân sách

**Mức rủi ro (risk level)**:
Một trong ba bậc Cao, Trung bình, Thấp: Cao là k% khách rủi ro nhất và là nhóm được liên hệ, Trung bình là k% kế tiếp, Thấp là phần còn lại.
_Avoid_: risk tier, nhãn churn
