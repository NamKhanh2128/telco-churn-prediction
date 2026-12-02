# Tóm tắt xin ý kiến giảng viên — Dự đoán khách hàng rời mạng (churn)

Nhóm cần thầy/cô chốt 4 quyết định (D1, D2, D3, D6) để triển khai giai đoạn tiếp theo.

## 1. Dữ liệu (cả 3 bộ đều mất cân bằng nhãn)

| Bộ dữ liệu | Kích thước | Tỉ lệ churn | Chất lượng |
|---|---|---:|---|
| IBM Telco | 7.043 × 21 | 26,54% | 0 dòng trùng; 11 ô `TotalCharges` trống (đều ở tenure = 0) → impute trong pipeline |
| Iranian Churn (UCI 563) | 3.150 × 14 | 15,71% | 0 thiếu; **300 dòng trùng hoàn toàn, 162 nhóm trùng đặc trưng, 14 nhóm trùng đặc trưng nhưng khác nhãn** |
| Orange Telecom | 3.333 × 21 | 14,49% | 0 thiếu, 0 trùng |

Cả 3 file thô đều đã được kiểm tra SHA-256. Mỗi bộ đều có biến dư thừa:
- IBM: `TotalCharges` ≈ tenure × MonthlyCharges (R² = 0,999).
- Orange: charge ≈ minutes (R² ≥ 0,99998).
- Iranian: Customer Value ~ Frequency of SMS (r = 0,92), Age ~ Age Group (r = 0,96).

## 2. Kết quả hiện tại (tập test, Random Forest so với Logistic Regression)

| Bộ dữ liệu | RF ROC-AUC | RF AP | LogReg ROC-AUC | LogReg AP |
|---|---:|---:|---:|---:|
| IBM | 0,851 | 0,660 | 0,853 | 0,674 |
| Iranian | 0,986 | 0,912 | 0,922 | 0,758 |
| Orange | 0,906 | 0,768 | 0,784 | 0,392 |

Trên IBM, RF không hơn mô hình tuyến tính. Trên Iranian và Orange, RF vượt trội rõ rệt.

## 3. Vì sao đề xuất Iranian làm dataset chính

Các đặc trưng của Iranian khớp với mô tả đề tài: khiếu nại, tần suất sử dụng (cuộc gọi, SMS), gói cước và giá trị khách hàng.

**Rủi ro cần thầy/cô lưu ý:**
- **Dòng trùng gây rò rỉ:** nếu chia ngẫu nhiên theo dòng (seed 42), 71 dòng test trùng đặc trưng với train và 22 dòng trùng với validation. Vì vậy nhóm bắt buộc dùng group-aware split.
- **Rò rỉ theo thời gian:** đặc trưng được tổng hợp từ tháng 1–9, nhãn đo ở tháng 12, nhưng file không có timestamp. Các cột `Complains`, `Status`, `Customer Value` có thể chưa có tại thời điểm dự đoán.

## 4. Chi phí FP/FN (đề xuất của Nhật Linh)

> _TODO: chờ Nhật Linh gửi. Hiện đang dùng giá trị giữ chỗ FP = $50, FN = $500, chưa được kiểm chứng về mặt kinh doanh._

## 5. Xin thầy/cô chốt

| # | Câu hỏi | Đề xuất của nhóm |
|---|---|---|
| D1 | Dataset chính | Iranian làm chính; IBM và Orange làm benchmark phụ |
| D2 | Giao thức đánh giá | Chia 70/15/15 stratified; Iranian chia group-aware; tuning bằng 5-fold CV theo AP |
| D3 | Cách tính chi phí | Theo mục 4 |
| D6 | Định dạng báo cáo | Word hay LaTeX (Overleaf)? |
