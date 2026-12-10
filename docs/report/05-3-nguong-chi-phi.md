# 5.3. Ngưỡng quyết định và phân tích kinh doanh

> Phụ trách: Nguyễn Nhật Linh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Mục này biến xác suất rời mạng thành quyết định **liên hệ** (contact): chọn khách nhận ưu đãi giữ chân.
Theo quyết định D1, phân tích làm trên IBM Telco, bộ dữ liệu chính, với rừng ngẫu nhiên (Random Forest, RF)
mà demo dùng (chương 6). Iranian, bộ có đặc trưng khớp mô tả đề tài nhất (`Complains`, `Frequency of use`,
`Subscription Length`, `Charge Amount`, `Tariff Plan`), chưa được phân tích chi phí (mục 7.2). Chọn ngưỡng
theo chi phí cần xác suất đúng nghĩa (mục 4.4.3), nên RF được hiệu chỉnh xác suất (calibration) bằng Platt
scaling [@platt1999]. Trên tập test, RF chưa hiệu chỉnh dự đoán xác suất trung bình 0,386 trong khi tỉ lệ rời
thật là 0,265; sau hiệu chỉnh, xác suất trung bình còn 0,272, ECE giảm từ 0,121 xuống 0,029 và AP giữ nguyên
0,665 (Hình 4.3) (§8). Ngưỡng quyết định (decision threshold) và mốc cắt (cutoff) được chọn trên tập
validation. Trừ mục 5.3.4, mọi chỉ số đo trên tập test của seed 42: 1.057 khách, trong đó 280 khách rời
mạng (26,5%) (§8).

Mọi chi phí ở đây là giả định, nên mọi khoản tiết kiệm (savings) là **mô phỏng**, không phải lợi nhuận
thật. Khoản tiết kiệm tính so với việc không liên hệ ai (khác cột `Val savings vs 0.5` ở §2). Mục này so
sánh chính sách liên hệ, không so sánh mô hình: trên IBM, AP và ROC-AUC của RF không khác biệt có ý nghĩa
thống kê so với LogReg, `SVM_Linear` và `SVM_RBF` (mục 5.1) (§7).

## 5.3.1. Vì sao bỏ ngưỡng 0,054 và đổi cách tính chi phí

Ngưỡng 0,054 (§2) dùng hai chi phí giữ chỗ (placeholder) trong `src/config.py`, `COST_FP` = 50 USD và
`COST_FN` = 500 USD, theo cách tính `classification` (mục 4.4.4). Tỉ lệ 1:10 này đặt ngưỡng lý thuyết ở
50/550 ≈ 0,091 [@elkan2001foundations]; ngưỡng chọn trên validation còn thấp hơn. Trên tập test, ngưỡng
0,054 cho độ phủ (Recall) 0,986 nhưng độ chuẩn xác (Precision) chỉ 0,352 (§1). Suy ra từ hai số này, chính
sách liên hệ 785 trong 1.057 khách (74,3%), với lift (độ chuẩn xác chia cho tỉ lệ rời chung; mục 4.4.5) chỉ
1,327. Cả khách có xác suất rời 5,4% cũng được liên hệ. Chính sách như vậy không dùng được. Ngưỡng thấp do
giả định chi phí chứ không do RF: với cùng chi phí, LogReg, `SVM_Linear` và `SVM_RBF` cũng chọn ngưỡng
0,040–0,055 (§2).

Cách tính `classification` còn coi việc liên hệ một khách sắp rời là miễn phí và giữ được 100% khách đó.
Vì vậy nhóm dùng cách tính `action` (mục 4.4.4; ADR 0001 trong
`docs/adr/0001-chi-phi-hanh-dong-gop-ti-le-giu-chan.md`). **Chi phí chính sách** (policy cost) gồm
**chi phí ưu đãi** (offer cost) $c$ cho mỗi khách được liên hệ và **thiệt hại bỏ sót** (miss cost)
$m = r \times \text{CLV}$ cho mỗi khách rời không được liên hệ. Ở đây $r$ là **tỉ lệ giữ chân** (retention
rate), CLV là **giá trị còn lại của khách** (remaining customer value), bằng cước tháng `MonthlyCharges`
trung bình của khách rời trên tập train nhân số tháng còn lại. Chi phí chính sách thấp hơn chi phí kỳ vọng
đầy đủ một hằng số không phụ thuộc chính sách (mục 4.4.4), nên chỉ chênh lệch chi phí giữa các chính sách
có nghĩa; khoản tiết kiệm là một chênh lệch như vậy. Theo quyết định D3, nhóm dùng ba kịch bản giả định
(Bảng 4.10): Thận trọng ($c$ = 50 USD, $m$ = 179,21 USD), Trung bình, là kịch bản mặc định ($c$ = 30 USD,
$r$ = 0,3, 12 tháng còn lại, nên $m$ = 268,82 USD), và Lạc quan ($c$ = 20 USD, $m$ = 896,06 USD) (§10).
Nhóm còn giữ $c$ = 30 USD và quét $m/c$ = 2, 3, 5, 10, 20 để kiểm tra độ nhạy. Với xác suất đã hiệu chỉnh,
liên hệ một khách có lợi khi $p \cdot m > c$, nên ngưỡng lý thuyết là $c/m$ và chỉ phụ thuộc tỉ lệ $m/c$
[@elkan2001foundations].

## 5.3.2. Ngưỡng tối ưu do giả định chi phí quyết định

Hình 5.6 vẽ chi phí chính sách theo ngưỡng trên tập validation. Bảng 5.9 cho ngưỡng tối ưu của từng giả
định và kết quả của ngưỡng đó trên tập test.

![Hình 5.6. Chi phí chính sách trên mỗi khách theo ngưỡng (IBM, tập validation, seed 42); conservative, moderate, optimistic là các kịch bản Thận trọng, Trung bình, Lạc quan; chấm tròn là ngưỡng tối ưu.](../../figures/policy/cost_by_threshold_ibm.png)

*Hình 5.6. Chi phí chính sách trên mỗi khách theo ngưỡng (IBM, tập validation, seed 42); conservative, moderate, optimistic là các kịch bản Thận trọng, Trung bình, Lạc quan; chấm tròn là ngưỡng tối ưu.*

**Bảng 5.9.** Ngưỡng tối ưu theo chi phí `action` (IBM, seed 42; ngưỡng chọn trên tập validation, các chỉ
số khác đo trên tập test). Dòng in đậm là ba kịch bản; các dòng "Tỉ lệ" giữ $c$ = 30 USD. Cột $c/m$ là
ngưỡng lý thuyết. (§10)

| Giả định chi phí | $m/c$ | $c/m$ | Ngưỡng tối ưu | Tỉ lệ liên hệ | Độ chuẩn xác | Độ phủ | Lift | Khoản tiết kiệm mô phỏng (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tỉ lệ 2 | 2,00 | 0,500 | 0,548 | 20,3% | 0,665 | 0,511 | 2,511 | 2.130 |
| Tỉ lệ 3 | 3,00 | 0,333 | 0,402 | 29,4% | 0,588 | 0,654 | 2,221 | 7.140 |
| **Thận trọng** | 3,58 | 0,279 | 0,242 | 41,3% | 0,526 | 0,821 | 1,987 | 19.369 |
| Tỉ lệ 5 | 5,00 | 0,200 | 0,174 | 48,8% | 0,481 | 0,886 | 1,814 | 21.720 |
| **Trung bình** | 8,96 | 0,112 | 0,103 | 57,6% | 0,425 | 0,925 | 1,605 | 51.354 |
| Tỉ lệ 10 | 10,00 | 0,100 | 0,103 | 57,6% | 0,425 | 0,925 | 1,605 | 59.430 |
| Tỉ lệ 20 | 20,00 | 0,050 | 0,051 | 76,2% | 0,344 | 0,989 | 1,299 | 142.050 |
| **Lạc quan** | 44,80 | 0,022 | 0,034 | 95,0% | 0,279 | 1,000 | 1,053 | 230.817 |

Khi $m/c$ tăng từ 2 lên 44,8, ngưỡng tối ưu giảm từ 0,548 xuống 0,034, tỉ lệ liên hệ tăng từ 20,3% lên
95,0% và lift giảm từ 2,511 xuống 1,053 (Hình 5.7). Ngưỡng vì vậy do giả định chi phí quyết định, không
phải một đặc tính của mô hình. Ngưỡng chọn trên validation bám theo $c/m$ (lệch nhiều nhất 0,069, ở tỉ lệ
3), đúng như lập luận ở mục 4.4.4 dự đoán cho xác suất đã hiệu chỉnh, nhưng có thể nhảy xa khi giả định chỉ
đổi ít: $m/c$ tăng từ 3 lên 3,58 làm ngưỡng giảm từ 0,402 xuống 0,242. Lý do là đường chi phí của kịch bản
Thận trọng gần như nằm ngang trong khoảng ngưỡng 0,2–0,45 (Hình 5.6), nên điểm cực tiểu dễ dịch chuyển.

![Hình 5.7. Ngưỡng tối ưu theo chi phí (a) và tỉ lệ liên hệ của ngưỡng đó trên tập test (b) khi tỉ lệ thiệt hại bỏ sót trên chi phí ưu đãi (m/c) thay đổi (IBM, ngưỡng chọn trên tập validation, seed 42); đường đứt nét ở (a) là ngưỡng lý thuyết c/m, đường chấm ở (b) là tỉ lệ liên hệ 21,1% của top-k 20%.](../../figures/policy/threshold_vs_ratio_ibm.png)

*Hình 5.7. Ngưỡng tối ưu theo chi phí (a) và tỉ lệ liên hệ của ngưỡng đó trên tập test (b) khi tỉ lệ thiệt hại bỏ sót trên chi phí ưu đãi (m/c) thay đổi (IBM, ngưỡng chọn trên tập validation, seed 42); đường đứt nét ở (a) là ngưỡng lý thuyết c/m, đường chấm ở (b) là tỉ lệ liên hệ 21,1% của top-k 20%.*

Khoản tiết kiệm mô phỏng phản ánh giả định nhiều hơn phản ánh mô hình: giữa ba kịch bản, khoản tiết kiệm
của ngưỡng tối ưu đi từ 19.369 USD lên 230.817 USD, gấp gần 12 lần. Ở kịch bản Lạc quan, chính sách tối
ưu tốn 20.080 USD (§10). Liên hệ cả 1.057 khách tốn 21.140 USD, chỉ hơn 1.060 USD, nên đạt 99,5% khoản
tiết kiệm 230.817 USD của chính sách tối ưu. Con số này đến từ giả định mỗi khách bị bỏ sót thiệt 896,06 USD,
không đến từ việc xếp hạng khách. Verbeke và cộng sự đề xuất chọn tỉ lệ khách cần nhắm tới theo lợi nhuận cực
đại của chiến dịch giữ chân [@verbeke2012profit]; trên IBM, tỉ lệ đó đi từ 20,3% đến 95,0% chỉ vì đổi giả
định chi phí. Khoản tiết kiệm giữa các dòng của Bảng 5.9 cũng không so sánh trực tiếp được, vì mỗi dòng dùng
$c$ và $m$ khác nhau.

**Ngưỡng 0,5 so với ngưỡng tối ưu (thí nghiệm A4).** Ở kịch bản Trung bình, ngưỡng 0,5 và ngưỡng tối ưu
0,103 có F1 gần bằng nhau: 0,595 và 0,583 (§10). Nhưng ngưỡng 0,5 chỉ liên hệ 248 khách (23,5%) và bắt được
157 khách rời, còn ngưỡng 0,103 liên hệ 609 khách (57,6%) và bắt được 259 khách rời, dù độ chuẩn xác giảm từ
0,633 xuống 0,425. Chi phí chính sách mô phỏng của ngưỡng 0,103 là 23.915 USD, thấp hơn ngưỡng 0,5
(40.505 USD) 16.589 USD, tức thấp hơn 41,0%. F1 coi một lần liên hệ thừa (FP) và một lần bỏ sót (FN) nặng
như nhau, trong khi ở kịch bản Trung bình, bỏ sót một khách rời thiệt gấp 8,96 lần một ưu đãi. F1 vì vậy
không phải tiêu chí chọn ngưỡng. Với xác suất đã hiệu chỉnh, ngưỡng 0,5 chỉ tối ưu khi $m/c$ = 2 (dòng đầu
của Bảng 5.9).

## 5.3.3. Chính sách top-k theo ngân sách liên hệ

**Chính sách top-k** (top-k policy) liên hệ k% khách có xác suất rời cao nhất, với k là
**ngân sách liên hệ** (mục 4.4.5). Mốc cắt là phân vị $1-k$ của xác suất trên tập validation, không phụ thuộc
chi phí. Vì vậy độ chuẩn xác, độ phủ và lift giống nhau ở cả ba kịch bản; chỉ khoản tiết kiệm thay đổi
(Bảng 5.10).

**Bảng 5.10.** Chính sách top-k theo ngân sách liên hệ k (IBM, seed 42; mốc cắt chọn trên tập validation,
các chỉ số khác đo trên tập test). Ba cột cuối là khoản tiết kiệm mô phỏng (USD) theo từng kịch bản. (§10)

| k | Mốc cắt | Tỉ lệ liên hệ | Độ chuẩn xác | Độ phủ | Lift | Thận trọng | Trung bình | Lạc quan |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% | 0,759 | 4,4% | 0,830 | 0,139 | 3,132 | 4.639 | 9.074 | 34.006 |
| 10% | 0,688 | 9,6% | 0,784 | 0,286 | 2,961 | 9.237 | 18.445 | 69.645 |
| 20% | 0,535 | 21,1% | 0,650 | 0,518 | 2,455 | 14.836 | 32.289 | 125.469 |
| 30% | 0,373 | 31,9% | 0,567 | 0,682 | 2,140 | 17.380 | 41.234 | 164.408 |

Tỉ lệ liên hệ trên tập test lệch k không quá 1,9 điểm phần trăm. Hình 5.8 cho thấy đánh đổi giữa độ chuẩn
xác và độ phủ khi k thay đổi: nhóm 5% rủi ro nhất có độ chuẩn xác 0,830, gấp 3,1 lần tỉ lệ rời chung, nhưng
chỉ chứa 13,9% số khách rời; với k = 20%, độ chuẩn xác còn 0,650 (lift 2,455) và độ phủ tăng lên 0,518.

![Hình 5.8. Chính sách top-k theo ngân sách liên hệ k (IBM, mốc cắt chọn trên tập validation, các chỉ số đo trên tập test, seed 42): (a) độ chuẩn xác và độ phủ, dưới mỗi nhóm cột ghi tỉ lệ liên hệ thực tế, đường chấm là tỉ lệ rời 0,265 của tập test; (b) lift, đường chấm là liên hệ ngẫu nhiên (lift = 1).](../../figures/policy/topk_ibm.png)

*Hình 5.8. Chính sách top-k theo ngân sách liên hệ k (IBM, mốc cắt chọn trên tập validation, các chỉ số đo trên tập test, seed 42): (a) độ chuẩn xác và độ phủ, dưới mỗi nhóm cột ghi tỉ lệ liên hệ thực tế, đường chấm là tỉ lệ rời 0,265 của tập test; (b) lift, đường chấm là liên hệ ngẫu nhiên (lift = 1).*

Mỗi phần ngân sách thêm vào kém hiệu quả dần: khi k tăng từ 10% lên 20%, 121 khách được liên hệ thêm có
65 khách rời (53,7%); khi k tăng từ 20% lên 30%, 114 khách thêm chỉ có 46 khách rời (40,4%). Tỉ lệ 0,404 này
vẫn cao hơn $c/m$ của cả ba kịch bản (cao nhất 0,279), nên khoản tiết kiệm vẫn tăng theo k. Tỉ lệ liên hệ tối
ưu của ba kịch bản (41,3–95,0%) cũng đều vượt 30%. Chọn k theo chi phí vì vậy luôn ra mức lớn nhất được phép:
ngân sách mới là ràng buộc thật. Ngược lại, với xác suất đã hiệu chỉnh, mốc cắt 0,535 của top-k 20% chỉ tối
ưu khi $m/c$ ≈ 1,9, gần dòng tỉ lệ 2 của Bảng 5.9 (ngưỡng 0,548, tỉ lệ liên hệ 20,3%).

## 5.3.4. Độ nhạy theo seed

Nhóm lặp lại phân tích trên 10 lần chia 70/15/15, với 10 seed của mục 4.1.2. Siêu tham số giữ như khi tinh
chỉnh trên seed 42. Ở mỗi lần chia, RF và phần hiệu chỉnh xác suất được huấn luyện lại trên tập train, và $m$
của từng kịch bản cũng được tính lại từ tập train đó (`src/policy_analysis.py`).

**Bảng 5.11.** Ngưỡng tối ưu theo chi phí và khoản tiết kiệm mô phỏng qua 10 seed (IBM; ngưỡng và mốc cắt
chọn trên tập validation, các chỉ số khác đo trên tập test; trung bình ± độ lệch chuẩn). (§10)

| Kịch bản | Ngưỡng tối ưu | Tỉ lệ liên hệ theo ngưỡng (%) | Khoản tiết kiệm mô phỏng, ngưỡng tối ưu (USD) | Khoản tiết kiệm mô phỏng, top-k 20% (USD) |
|---|---:|---:|---:|---:|
| Thận trọng | 0,239 ± 0,049 | 40,8 ± 4,4 | 18.140 ± 846 | 15.077 ± 1.131 |
| Trung bình | 0,097 ± 0,022 | 60,5 ± 4,6 | 50.467 ± 893 | 32.183 ± 2.465 |
| Lạc quan | 0,039 ± 0,005 | 87,0 ± 6,7 | 229.206 ± 2.008 | 124.284 ± 9.677 |

Giả định chi phí dời ngưỡng mạnh hơn nhiều so với cách chia dữ liệu: giữa ba kịch bản, ngưỡng trung bình đi
từ 0,239 xuống 0,039, còn độ lệch chuẩn qua 10 seed chỉ 0,005–0,049. Ngưỡng của seed 42 (Bảng 5.9) đều nằm
trong một độ lệch chuẩn quanh trung bình. Dù vậy, ở kịch bản Thận trọng và Trung bình, độ lệch chuẩn của
ngưỡng bằng 21–23% giá trị trung bình. Tỉ lệ liên hệ theo ngưỡng có độ lệch chuẩn 4,4–6,7 điểm phần trăm ở
cả ba kịch bản. Ở kịch bản Lạc quan, ngưỡng 0,034 của seed 42 chỉ thấp hơn trung bình 0,039 một chút, nhưng
tỉ lệ liên hệ 95,0% của seed 42 cao hơn trung bình 87,0% quá một độ lệch chuẩn. Khoản tiết kiệm của ngưỡng
tối ưu thì gần như giữ nguyên (độ lệch chuẩn dưới 5% giá trị trung bình), phù hợp với đường chi phí phẳng ở
Hình 5.6.

Khoản tiết kiệm mô phỏng trung bình của top-k 20% bằng 83,1%, 63,8% và 54,2% khoản tiết kiệm trung bình của
ngưỡng tối ưu ở ba kịch bản: tỉ lệ $m/c$ càng lớn, giới hạn ngân sách càng "đắt". Khoản tiết kiệm của top-k
cũng dao động nhiều hơn (độ lệch chuẩn 7,5–7,8% giá trị trung bình). Số lần liên hệ gần như cố định, nên
khoản tiết kiệm phụ thuộc trực tiếp vào số khách rời lọt vào nhóm 20% đầu, và con số này đổi theo lần chia.

## 5.3.5. Kiểm tra công bằng của chính sách được chọn

Nhóm kiểm tra chính sách được chọn (top-k 20%) theo `SeniorCitizen` và `gender` trên tập test. Các chỉ số
này không phụ thuộc kịch bản chi phí. Đây là kiểm tra để báo cáo, không kèm biện pháp điều chỉnh.

**Bảng 5.12.** Chính sách top-k 20% theo nhóm khách hàng (IBM, tập test, seed 42; mốc cắt 0,535 chọn trên
tập validation). Nhóm ít khách rời nhất có 75 khách rời, nên không nhóm nào bị đánh dấu ít mẫu (dưới 50
khách rời). (§10)

| Thuộc tính | Nhóm | Số khách | Tỉ lệ rời | Tỉ lệ được liên hệ | Độ chuẩn xác | Độ phủ |
|---|---|---:|---:|---:|---:|---:|
| `SeniorCitizen` | 1 (cao tuổi) | 169 | 44,4% | 37,3% | 0,667 | 0,560 |
| `SeniorCitizen` | 0 (không cao tuổi) | 888 | 23,1% | 18,0% | 0,644 | 0,502 |
| `gender` | `Female` | 529 | 27,0% | 21,2% | 0,661 | 0,517 |
| `gender` | `Male` | 528 | 25,9% | 21,0% | 0,640 | 0,518 |

![Hình 5.9. Chính sách top-k 20% theo nhóm khách hàng (IBM, tập test, seed 42; mốc cắt 0,535 chọn trên tập validation): tỉ lệ rời, tỉ lệ được liên hệ, độ chuẩn xác và độ phủ theo (a) `SeniorCitizen` và (b) `gender`.](../../figures/policy/fairness_ibm.png)

*Hình 5.9. Chính sách top-k 20% theo nhóm khách hàng (IBM, tập test, seed 42; mốc cắt 0,535 chọn trên tập validation): tỉ lệ rời, tỉ lệ được liên hệ, độ chuẩn xác và độ phủ theo (a) `SeniorCitizen` và (b) `gender`.*

Người cao tuổi được liên hệ nhiều gấp đôi (37,3% so với 18,0%; Hình 5.9) vì tỉ lệ rời của nhóm này cũng
cao gần gấp đôi (44,4% so với 23,1%). Phần liên hệ thêm vẫn trúng khách rời như ở nhóm còn lại: độ chuẩn
xác (0,667 và 0,644) và độ phủ (0,560 và 0,502) của hai nhóm gần nhau. Chính sách vì vậy không đạt cân bằng
nhân khẩu học (demographic parity), tức tỉ lệ được liên hệ như nhau giữa các nhóm. Hardt và cộng sự chỉ ra
rằng khi nhãn thật tương quan với thuộc tính nhạy cảm, tiêu chí này loại cả bộ dự đoán hoàn hảo. Họ đề xuất
tiêu chí cơ hội ngang nhau (equal opportunity), đòi hỏi độ phủ bằng nhau giữa các nhóm [@hardt2016equality].
Ở đây độ phủ chênh 0,058, tương đương khoảng 4 trong 75 khách rời của nhóm cao tuổi, nên chưa đủ để kết luận
chính sách thiên lệch theo tuổi. Theo giới tính, hai nhóm gần như trùng nhau: tỉ lệ được liên hệ 21,2% và
21,0%, độ phủ 0,517 và 0,518.

Kiểm tra này còn hẹp: một seed, hai thuộc tính, không có khoảng tin cậy hay kiểm định thống kê. Mô hình có
dùng `gender` và `SeniorCitizen` làm đặc trưng đầu vào (`models/metadata.json`). Nhóm chưa thử bỏ hai đặc
trưng này; bỏ chúng cũng chưa chắc đủ, vì các đặc trưng khác có thể mã hóa lại thuộc tính nhạy cảm
[@hardt2016equality].

## 5.3.6. Chính sách dùng cho demo (D4)

Theo quyết định D4 của nhóm, demo (chương 6) dùng chính sách top-k với k = 20%. Hai mốc cắt là phân vị 80%
và 60% của xác suất do RF đã hiệu chỉnh dự đoán trên tập validation: 0,5352 và 0,2458, làm tròn thành 0,535
và 0,246 trong mục này. `src/policy_analysis.py` ghi hai mốc vào `results/policy/api_policy.json`, rồi file
này được chép sang `models/policy.json` cho API. Với p là xác suất rời của khách, hai mốc chia khách thành
ba **mức rủi ro** (risk level):

- **Cao** (p ≥ 0,535; 20% khách rủi ro nhất): "Nên liên hệ".
- **Trung bình** (0,246 ≤ p < 0,535; 20% kế tiếp): "Theo dõi".
- **Thấp** (p < 0,246): "Không cần liên hệ".

Chỉ khách ở mức Cao được liên hệ, nên khuyến nghị và mức rủi ro luôn khớp nhau. Trên tập test, mức Cao
chính là dòng k = 20% của Bảng 5.10: 223 khách được liên hệ (21,1%), 145 người trong số đó thật sự rời mạng
(độ chuẩn xác 0,650, lift 2,455), và 135 khách rời bị bỏ sót (độ phủ 0,518). Ở kịch bản Trung bình, chi phí
ưu đãi là 6.690 USD (223 × 30 USD). Nếu tỉ lệ giữ chân đúng bằng 0,3, chiến dịch giữ lại khoảng 44 khách
(0,3 × 145 = 43,5). Đây là mô phỏng theo giả định, không phải kết quả đo được.

Nhóm chọn top-k thay cho ngưỡng tối ưu theo chi phí vì ba lý do:

1. **Ngân sách là ràng buộc thật.** Ở cả ba kịch bản, ngưỡng tối ưu liên hệ 41,3–95,0% khách (trung bình
   40,8–87,0% qua 10 seed), vượt mọi mức ngân sách đã xét. Với cùng số lần liên hệ, số khách rời bị bỏ sót
   kỳ vọng bằng tổng xác suất rời của những khách không được liên hệ. Tổng này nhỏ nhất khi liên hệ đúng
   những khách có xác suất cao nhất, nên trong giới hạn ngân sách, top-k cho chi phí chính sách kỳ vọng nhỏ
   nhất với mọi $c$ và $m$, miễn là xác suất đã hiệu chỉnh và $m$ như nhau cho mọi khách.
2. **Không phụ thuộc chi phí không chắc chắn.** Mốc cắt chỉ lấy từ phân phối xác suất trên tập validation,
   nên giữ nguyên khi $c$, $r$ hay CLV đổi. Ngưỡng tối ưu thì đi từ 0,242 xuống 0,034 giữa ba kịch bản.
3. **Khối lượng liên hệ ổn định.** Ở mỗi lần chia, mốc cắt được đặt để k% khách của tập validation vượt
   mốc, nên số khách cần liên hệ do ngân sách quyết định (21,1% trên tập test của seed 42). Tỉ lệ liên hệ
   của ngưỡng tối ưu thì có độ lệch chuẩn 4,4–6,7 điểm phần trăm qua 10 seed. Sự ổn định này là về khối
   lượng công việc, không về khoản tiết kiệm (mục 5.3.4).

Cái giá của lựa chọn này là khoản tiết kiệm mô phỏng thấp hơn: ở kịch bản Trung bình, top-k 20% đạt
32.289 USD so với 51.354 USD của ngưỡng tối ưu (§10). Xét chi phí chính sách mô phỏng của kịch bản này,
không liên hệ ai tốn 75.269 USD, top-k 20% tốn 42.980 USD, liên hệ toàn bộ 1.057 khách tốn 31.710 USD
(1.057 × 30 USD) và ngưỡng tối ưu tốn 23.915 USD (§10). Liên hệ toàn bộ khách còn rẻ hơn top-k 20% ở kịch
bản này và ở kịch bản Lạc quan (21.140 so với 125.428 USD); chỉ ở kịch bản Thận trọng, top-k 20% mới rẻ hơn
(35.344 so với 52.850 USD). Do đó k = 20% là giả định của nhóm về ngân sách một đợt chiến dịch, không phải
kết quả tối ưu chi phí. Khi có ngân sách thật, chỉ cần đổi k và tính lại hai mốc cắt. Ngưỡng tối ưu theo
chi phí chỉ được báo cáo ở mục này để so sánh, không dùng cho demo. Mốc 0,246 nằm sát ngưỡng tối ưu của kịch
bản Thận trọng (0,242), nên mức Trung bình ("Theo dõi") là nhóm nên liên hệ tiếp theo nếu ngân sách tăng lên
khoảng 40%.

Cuối cùng, cả hai chính sách đều xếp khách theo rủi ro rời mạng, không theo phản ứng với ưu đãi. Qua hai
thí nghiệm thực địa, Ascarza cho thấy nhắm vào khách rủi ro cao nhất chưa chắc hiệu quả, và nhắm theo mức
nhạy của khách với ưu đãi cho kết quả tốt hơn [@ascarza2018retention]. Dữ liệu của nhóm không ghi khách nào
đã nhận ưu đãi, nên $r$ vẫn là giả định; muốn đo $r$ cần thí nghiệm có nhóm đối chứng (mục 7.2).

## Nguồn trích dẫn của mục

- [@platt1999] J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, A. J. Smola, P. L. Bartlett, B. Schölkopf, and D. Schuurmans, Eds. Cambridge, MA, USA: MIT Press, 2000, pp. 61–74. — https://doi.org/10.7551/mitpress/1113.003.0008 (MIT Press đăng chương này với tên "Probabilities for SV Machines")
- [@elkan2001foundations] C. Elkan, "The foundations of cost-sensitive learning," in *Proc. 17th Int. Joint Conf. Artificial Intelligence (IJCAI-01)*, Seattle, WA, USA, 2001, pp. 973–978. — https://ijcai.org/proceedings/2001/133
- [@verbeke2012profit] W. Verbeke, K. Dejaeger, D. Martens, J. Hur, and B. Baesens, "New insights into churn prediction in the telecommunication sector: A profit driven data mining approach," *European Journal of Operational Research*, vol. 218, no. 1, pp. 211–229, Apr. 2012, doi: 10.1016/j.ejor.2011.09.031. — https://doi.org/10.1016/j.ejor.2011.09.031
- [@hardt2016equality] M. Hardt, E. Price, and N. Srebro, "Equality of opportunity in supervised learning," in *Advances in Neural Information Processing Systems 29 (NIPS 2016)*, 2016, pp. 3315–3323. — https://proceedings.neurips.cc/paper_files/paper/2016/hash/6a9659feb1216f14f7384ba499518b38-Abstract.html
- [@ascarza2018retention] E. Ascarza, "Retention futility: Targeting high-risk customers might be ineffective," *Journal of Marketing Research*, vol. 55, no. 1, pp. 80–98, Feb. 2018, doi: 10.1509/jmr.16.0163. — https://doi.org/10.1509/jmr.16.0163
