# 5.3. Ngưỡng quyết định và phân tích kinh doanh

> Bản nháp — Nhật Linh. Số liệu lấy từ `reports/results_snapshot.md` của tag `v1.0-results` (lượt chạy
> tại commit `90dd7dc`; § = mục trong snapshot). Phương pháp ở mục 4.4. Thuật ngữ theo `GLOSSARY.md`.
> Outline chỉ cấp mã B5.4 cho mục này, nên các bảng đánh số tạm 5.4a–5.4e và hình đánh số tạm 5.3;
> Hải Anh đánh số lại khi ráp.

## 5.3.1. Thiết lập

Mục này trả lời câu hỏi: với xác suất rời mạng của mô hình, nhà mạng nên **liên hệ** (contact) những
khách nào. Mọi kết quả dùng RF đã **hiệu chỉnh xác suất** (calibration) bằng Platt scaling, là mô hình
được deploy, trên bộ IBM (D1). Calibration là điều kiện để chọn ngưỡng theo chi phí: RF chưa calibrate có
ECE 0,121 và xác suất trung bình 0,386, trong khi tỉ lệ rời thật của tập test là 0,265; sau calibration ECE
còn 0,029 và xác suất trung bình 0,272 (§8, Hình 4.3).

Chi phí tính theo cách `action` (ADR 0001, mục 4.4.4). Mỗi khách được liên hệ tốn **chi phí ưu đãi**
(offer cost) $c$. Mỗi khách sắp rời không được liên hệ tốn **thiệt hại bỏ sót** (miss cost)
$m = r \times \text{CLV}$, với $r$ là **tỉ lệ giữ chân** (retention rate). Kịch bản mặc định là Trung bình
(D3): $c$ = $30, $r$ = 0,3, 12 tháng còn lại. Thiệt hại bỏ sót tính trên tập train là $268,82, nên tỉ lệ
$m/c$ = 8,96 (§10).

Quy trình có ba quy tắc:

- **Ngưỡng quyết định** (decision threshold) và mốc cắt top-k được chọn trên tập **validation**. Mọi con
  số trong mục này đo trên tập **test** (1 057 khách, seed 42), trừ mục 5.3.5 lặp lại 10 seed.
- **Khoản tiết kiệm** (savings) = **chi phí chính sách** (policy cost) của việc không liên hệ ai trừ chi phí
  chính sách đang xét. Mốc so sánh là "không liên hệ ai", không phải ngưỡng 0,5.
- Khoản tiết kiệm là **con số mô phỏng** theo giả định chi phí, không phải lợi nhuận thật. $c$ và $r$
  không phải số liệu của một nhà mạng. Theo ADR 0001, chi phí tuyệt đối thấp hơn chi phí kỳ vọng thật một
  hằng số, nên chỉ đọc **chênh lệch** giữa các chính sách.

**Lưu ý về §2 của snapshot.** Bảng §2 là lượt chạy với chi phí **giữ chỗ** FP = $50, FN = $500 theo cách
`classification`, chưa phải D3. Ở đó ngưỡng là 0,054, precision trên test 0,352 và recall 0,986; cột "Val
savings vs 0.5" so với ngưỡng 0,5 và đo trên validation (§2). Các số ở §2 không so sánh được với mục này.
Phân tích D3 nằm ở §10 và là nguồn số duy nhất của mục 5.3.

## 5.3.2. Ngưỡng tối ưu chi phí và độ nhạy theo giả định

Bảng 5.4a gồm ba kịch bản D3 và năm tỉ lệ $m/c$ với $c$ = $30 cố định. Hình 5.3 vẽ chi phí chính sách
theo ngưỡng trên validation cho ba kịch bản D3.

**Bảng 5.4a.** Ngưỡng tối ưu chi phí theo kịch bản (RF đã calibrate, IBM; ngưỡng chọn trên validation, số
đo trên test; chi phí theo USD là giả định; nguồn §10).

| Kịch bản | $c$ | $m$ | $m/c$ | Ngưỡng | Tỉ lệ liên hệ | Precision | Recall | Lift | Chi phí chính sách | Khoản tiết kiệm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Thận trọng | 50 | 179,21 | 3,58 | 0,242 | 41,3% | 0,526 | 0,821 | 1,987 | 30 811 | 19 369 |
| **Trung bình** | **30** | **268,82** | **8,96** | **0,103** | **57,6%** | **0,425** | **0,925** | **1,605** | **23 915** | **51 354** |
| Lạc quan | 20 | 896,06 | 44,80 | 0,034 | 95,0% | 0,279 | 1,000 | 1,053 | 20 080 | 230 817 |
| Tỉ lệ 2 | 30 | 60 | 2 | 0,548 | 20,3% | 0,665 | 0,511 | 2,511 | 14 670 | 2 130 |
| Tỉ lệ 3 | 30 | 90 | 3 | 0,402 | 29,4% | 0,588 | 0,654 | 2,221 | 18 060 | 7 140 |
| Tỉ lệ 5 | 30 | 150 | 5 | 0,174 | 48,8% | 0,481 | 0,886 | 1,814 | 20 280 | 21 720 |
| Tỉ lệ 10 | 30 | 300 | 10 | 0,103 | 57,6% | 0,425 | 0,925 | 1,605 | 24 570 | 59 430 |
| Tỉ lệ 20 | 30 | 600 | 20 | 0,051 | 76,2% | 0,344 | 0,989 | 1,299 | 25 950 | 142 050 |

![Chi phí chính sách theo ngưỡng](../../figures/policy/cost_by_threshold_ibm.png)

**Hình 5.3.** Chi phí chính sách trên mỗi khách theo ngưỡng, tập validation IBM, ba kịch bản D3; chấm tròn
là ngưỡng tối ưu chi phí.

Ba nhận xét:

- **Ngưỡng bám sát $c/m$.** Mục 4.4.4 cho ngưỡng lý thuyết $c/m$ khi xác suất đã calibrate. Ngưỡng chọn
  trên validation là 0,051 với $m/c$ = 20 (lý thuyết 0,050), 0,103 với $m/c$ = 10 (lý thuyết 0,100) và
  0,548 với $m/c$ = 2 (lý thuyết 0,500). Calibration làm cho quy tắc đơn giản này dùng được.
- **Ngưỡng thay đổi mạnh theo giả định.** Khi $m/c$ tăng từ 2 lên 20, ngưỡng giảm từ 0,548 xuống 0,051 và
  tỉ lệ liên hệ tăng từ 20,3% lên 76,2%. Ba kịch bản D3 cho tỉ lệ liên hệ 41,3%, 57,6% và 95,0%. Ở kịch bản
  Lạc quan, chính sách tối ưu gần như liên hệ mọi khách (recall 1,000, lift 1,053), tức mô hình hầu như
  không còn vai trò.
- **Khoản tiết kiệm phụ thuộc giả định nhiều hơn ngưỡng.** Từ kịch bản Thận trọng sang Lạc quan, khoản
  tiết kiệm mô phỏng tăng từ $19 369 lên $230 817, gấp hơn 11 lần. Vì vậy báo cáo không dùng một con số
  tiết kiệm duy nhất làm kết luận.

Ở kịch bản Trung bình, chi phí của việc không liên hệ ai là $75 269 (chi phí chính sách $23 915 cộng khoản
tiết kiệm $51 354). Đường Trung bình trong Hình 5.3 khá phẳng quanh điểm tối ưu, nên sai lệch nhỏ của
ngưỡng ít ảnh hưởng chi phí trên validation.

## 5.3.3. Chính sách top-k theo ngân sách

**Chính sách top-k** (top-k policy) liên hệ đúng k% khách có xác suất rời cao nhất, với **ngân sách liên
hệ** $k \in \{5, 10, 20, 30\}\%$. Mốc cắt là phân vị $1-k$ của xác suất trên validation, nên tỉ lệ liên hệ
trên test chỉ xấp xỉ k%.

**Bảng 5.4b (B5.4).** Chính sách top-k (RF đã calibrate, IBM; mốc cắt chọn trên validation, số đo trên
test; chi phí chính sách theo kịch bản Trung bình; nguồn §10).

| k | Mốc cắt | Tỉ lệ liên hệ | Precision | Recall | Lift | Chi phí chính sách (Trung bình) | Tiết kiệm — Thận trọng | Tiết kiệm — Trung bình | Tiết kiệm — Lạc quan |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5% | 0,759 | 4,4% | 0,830 | 0,139 | 3,132 | 66 195 | 4 639 | 9 074 | 34 006 |
| 10% | 0,688 | 9,6% | 0,784 | 0,286 | 2,961 | 56 824 | 9 237 | 18 445 | 69 645 |
| **20%** | **0,535** | **21,1%** | **0,650** | **0,518** | **2,455** | **42 980** | **14 836** | **32 289** | **125 469** |
| 30% | 0,373 | 31,9% | 0,567 | 0,682 | 2,140 | 34 035 | 17 380 | 41 234 | 164 408 |

Với k = 20%, nhà mạng liên hệ 21,1% khách và lift là 2,455: tỉ lệ khách sắp rời trong nhóm được liên hệ
gấp khoảng 2,5 lần liên hệ ngẫu nhiên. Nhóm này chứa 51,8% số khách sắp rời của tập test. Khi k giảm
xuống 5%, precision tăng lên 0,830 nhưng recall chỉ còn 0,139.

**Vì sao k = 20% là ngân sách, không chọn theo chi phí.** Ở cả ba kịch bản D3, khoản tiết kiệm mô phỏng
tăng đều theo k và lớn nhất ở k = 30% (Bảng 5.4b). Lý do: ngưỡng tối ưu chi phí liên hệ 41,3% đến 95,0% số
khách (Bảng 5.4a), nhiều hơn mọi mức ngân sách. Chọn k theo chi phí nhỏ nhất vì vậy luôn ra mức lớn nhất
được thử. Giới hạn thực tế là ngân sách của nhà mạng, nên k = 20% là số đặt theo kinh doanh (D4). Chỉ khi
$m/c$ gần 2, ngưỡng tối ưu chi phí mới liên hệ khoảng 20% khách (20,3%; Bảng 5.4a).

**Giá của ngân sách.** Ở kịch bản Trung bình, top-k 20% cho khoản tiết kiệm $32 289, còn ngưỡng tối ưu chi
phí cho $51 354 nhưng phải liên hệ 57,6% khách (§10). Khoảng cách này là phần mô phỏng mà nhà mạng bỏ lại
khi giới hạn số khách được liên hệ.

## 5.3.4. Thí nghiệm A4: ngưỡng 0,5 so với ngưỡng tối ưu chi phí

**Bảng 5.4c.** RF đã calibrate tại ngưỡng 0,5 và tại ngưỡng tối ưu chi phí (IBM, tập test; ngưỡng tối ưu
chọn trên validation; chi phí theo kịch bản Trung bình; nguồn §10).

| Ngưỡng | F1 | Tỉ lệ liên hệ | Precision | Recall | Lift | Chi phí chính sách | Khoản tiết kiệm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,500 | 0,595 | 23,5% | 0,633 | 0,561 | 2,390 | 40 505 | 34 764 |
| 0,103 (tối ưu chi phí) | 0,583 | 57,6% | 0,425 | 0,925 | 1,605 | 23 915 | 51 354 |

Hạ ngưỡng từ 0,5 xuống 0,103 nâng recall từ 0,561 lên 0,925 và tăng khoản tiết kiệm mô phỏng thêm $16 589.
F1 lại giảm nhẹ, từ 0,595 xuống 0,583. F1 coi FP và FN nặng như nhau, còn ở kịch bản Trung bình bỏ sót một
khách đắt gấp 8,96 lần một ưu đãi. Vì vậy F1 không phải tiêu chí để chọn ngưỡng kinh doanh. Ngưỡng 0,5
cũng không có ý nghĩa kinh doanh riêng: nó liên hệ 23,5% khách, gần với chính sách top-k 20% (21,1%; Bảng
5.4b).

## 5.3.5. Độ nhạy theo seed

Nhóm lặp lại phân tích trên 10 lần chia dữ liệu với 10 seed khác nhau.

**Bảng 5.4d.** Trung bình ± độ lệch chuẩn qua 10 seed (RF đã calibrate, IBM; ngưỡng và mốc cắt chọn trên
validation của từng seed, số đo trên test; top-k với k = 20%; nguồn §10).

| Kịch bản | Ngưỡng tối ưu | Tỉ lệ liên hệ tại ngưỡng | Tiết kiệm — ngưỡng tối ưu | Tiết kiệm — top-k 20% |
|---|---:|---:|---:|---:|
| Thận trọng | 0,239 ± 0,049 | 40,8% ± 4,4% | 18 140 ± 846 | 15 077 ± 1 131 |
| Trung bình | 0,097 ± 0,022 | 60,5% ± 4,6% | 50 467 ± 893 | 32 183 ± 2 465 |
| Lạc quan | 0,039 ± 0,005 | 87,0% ± 6,7% | 229 206 ± 2 008 | 124 284 ± 9 677 |

Ở kịch bản Trung bình, seed 42 gần trung bình: ngưỡng 0,103 so với 0,097, khoản tiết kiệm $51 354 so với
$50 467. Ở kịch bản Lạc quan, tỉ lệ liên hệ của seed 42 (95,0%) cao hơn trung bình 87,0% hơn một độ lệch
chuẩn. Thứ tự giữa hai chính sách không đổi: ở cả ba kịch bản, khoản
tiết kiệm trung bình của ngưỡng tối ưu cao hơn top-k 20%. Ngưỡng của kịch bản Lạc quan dao động ít về giá
trị (± 0,005) nhưng tỉ lệ liên hệ dao động ± 6,7%.

## 5.3.6. Công bằng giữa các nhóm khách

Nhóm chỉ báo cáo, chưa can thiệp. Chính sách được xét là top-k 20% (mốc cắt 0,535). Nhóm có ít hơn 50
khách rời được đánh dấu là nhóm nhỏ, vì precision và recall của nhóm đó quá nhiễu để so sánh.

**Bảng 5.4e.** Chính sách top-k 20% theo nhóm khách (RF đã calibrate, IBM, tập test, mốc cắt 0,535; nguồn
§10).

| Thuộc tính | Nhóm | Số khách | Tỉ lệ rời | Tỉ lệ liên hệ | Precision | Recall | Nhóm nhỏ |
|---|---|---:|---:|---:|---:|---:|---|
| SeniorCitizen | 1 (cao tuổi) | 169 | 44,4% | 37,3% | 0,667 | 0,560 | không |
| SeniorCitizen | 0 | 888 | 23,1% | 18,0% | 0,644 | 0,502 | không |
| gender | Female | 529 | 27,0% | 21,2% | 0,661 | 0,518 | không |
| gender | Male | 528 | 25,9% | 21,0% | 0,640 | 0,518 | không |

- **Giới tính:** hai nhóm gần như như nhau. Tỉ lệ liên hệ 21,2% và 21,0%, recall đều 0,518.
- **Khách cao tuổi** được liên hệ gấp khoảng hai lần (37,3% so với 18,0%). Chênh lệch này đi theo tỉ lệ rời
  thật (44,4% so với 23,1%). Precision và recall của hai nhóm gần nhau (0,667 so với 0,644; 0,560 so với
  0,502). Vậy chính sách không liên hệ khách cao tuổi một cách thừa so với rủi ro thật của nhóm.
- **Cỡ mẫu:** không nhóm nào bị đánh dấu nhỏ, nhưng nhóm cao tuổi chỉ có 169 khách, tức khoảng 75 khách rời
  (169 × 44,4%). Chênh recall 0,058 ứng với khoảng 4 khách, nên chưa đủ để kết luận có thiên lệch.

## 5.3.7. Tóm tắt cho chính sách của demo

1. Demo dùng **chính sách top-k** với k = 20% và ba **mức rủi ro** (risk level), theo D4. Mốc cắt là phân vị
   trên validation: Cao khi $p \ge 0{,}535$ ("Nên liên hệ"), Trung bình khi $0{,}246 \le p < 0{,}535$ ("Theo
   dõi"), Thấp khi $p < 0{,}246$ ("Không cần liên hệ"). Mốc 0,535 trùng mốc cắt k = 20% ở Bảng 5.4b. Mốc
   0,246 lấy từ `results/policy/api_policy.json`, không có trong snapshot.
2. Trên test, chính sách này liên hệ 21,1% khách, precision 0,650, recall 0,518, lift 2,455 (§10).
3. Ngưỡng tối ưu chi phí được báo cáo để so sánh nhưng không dùng cho demo. Nó đổi từ 0,034 đến 0,242 giữa
   ba kịch bản D3 và liên hệ 41,3% đến 95,0% khách (Bảng 5.4a).
4. Mọi khoản tiết kiệm trong mục này là mô phỏng theo giả định $c$, $r$ và số tháng còn lại, không phải lợi
   nhuận thật. Muốn kiểm chứng cần thí nghiệm có nhóm đối chứng (mục 7.2).
