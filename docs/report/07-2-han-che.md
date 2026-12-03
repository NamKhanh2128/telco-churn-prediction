# 7.2. Hạn chế

> Bản nháp — Nhật Linh. Phần hạn chế về dữ liệu do Quỳnh Anh gửi, ghép vào mục 7.2.1. Số liệu theo
> `reports/results_snapshot.md` theo tag `v1.0-results` (lượt chạy tại commit `90dd7dc`; § = mục trong snapshot).

## 7.2.1. Hạn chế về dữ liệu

_(Chờ Quỳnh Anh: dữ liệu công khai, cũ, không có mốc thời gian; khác biệt giữa ba bộ dữ liệu.)_

## 7.2.2. Không có dữ liệu can thiệp

Cả ba bộ dữ liệu chỉ ghi khách có rời mạng hay không, không ghi khách có nhận ưu đãi nào không. Mô hình vì
vậy dự đoán ai sắp rời, không dự đoán ai sẽ **ở lại nhờ được liên hệ**. Hai nhóm này khác nhau: có khách
sắp rời mà ưu đãi nào cũng không giữ được, và có khách đằng nào cũng ở lại. Tỉ lệ giữ chân $r$ trong mô
hình chi phí là giả định, không đo được từ dữ liệu này. Muốn biết $r$ thật cần thí nghiệm có nhóm đối
chứng (A/B test): chia ngẫu nhiên khách rủi ro cao thành nhóm được liên hệ và nhóm không, rồi so tỉ lệ
rời giữa hai nhóm.

## 7.2.3. Tương quan không phải nhân quả

Độ quan trọng đặc trưng và giá trị SHAP mô tả mô hình dựa vào đặc trưng nào để dự đoán, không mô tả đặc
trưng nào gây ra việc rời mạng. Ví dụ, loại hợp đồng (`Contract`) và thời gian gắn bó (`tenure`) nằm
trong năm đặc trưng quan trọng nhất theo cả ba cách đo (§9), nhưng đổi hợp đồng của một khách sang hai năm không chắc làm khách đó ở lại:
khách chọn hợp đồng theo tháng có thể vốn đã ít gắn bó. Các đề xuất kinh doanh rút từ SHAP là giả thuyết
cần kiểm chứng, không phải kết luận.

## 7.2.4. Dữ liệu thay đổi theo thời gian

Mô hình học từ một ảnh chụp dữ liệu tại một thời điểm. Giá cước, đối thủ và hành vi khách thay đổi theo
thời gian (concept drift), nên quan hệ giữa đặc trưng và việc rời mạng cũng đổi. Dữ liệu không có mốc
thời gian nên nhóm không kiểm tra được mô hình có giữ chất lượng trên dữ liệu mới hơn không. Khi triển
khai thật cần theo dõi AP và ECE theo từng tháng và huấn luyện lại khi chúng giảm.

## 7.2.5. Chênh lệch giữa các nhóm khách hàng

Một ngưỡng chung có thể cho precision và recall khác nhau giữa các nhóm như người cao tuổi hay giới tính.
Nhóm chỉ đo và báo cáo chênh lệch này trên IBM (theo `SeniorCitizen`, `gender`; mục 5.3), không điều
chỉnh mô hình. Nhóm nào có ít khách rời trong tập test thì chênh lệch đo được có thể chỉ là nhiễu, nên
bảng kết quả đánh dấu các nhóm có dưới 50 khách rời.

## 7.2.6. Chi phí là giả định

Chi phí ưu đãi, tỉ lệ giữ chân và số tháng còn lại là giả định của nhóm, không phải số liệu của một nhà
mạng. Khoản tiết kiệm trong mục 5.3 vì vậy là mô phỏng, không phải lợi nhuận thật. Nhóm giảm rủi ro này
bằng cách báo cáo ba kịch bản và quét tỉ lệ thiệt hại bỏ sót trên chi phí ưu đãi từ 2 đến 20. Kết luận
chỉ nên dựa vào xu hướng đúng trên cả dải đó, không dựa vào một con số tiền cụ thể.
