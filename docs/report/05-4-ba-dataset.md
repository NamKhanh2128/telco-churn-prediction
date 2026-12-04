# 5.4. So sánh trên ba bộ dữ liệu

> Phụ trách: Mai Thùy Linh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Theo quyết định của nhóm, IBM Telco [@ibmtelco] là bộ dữ liệu chính (mục 1.4), với 7.043 khách, trong đó
26,5% là khách hàng rời mạng (churn). Mục này kiểm tra các kết luận rút ra trên IBM có còn đúng trên hai bộ
dữ liệu độc lập: Orange Telecom [@orangetelecom] có 3.333 khách và 14,5% rời mạng; Iranian Churn
[@uci563iranian] có 3.150 khách và 15,7% (§3). Iranian là bộ có đặc trưng khớp nhất với mô tả đề tài:
`Complains`, `Frequency of use`, `Subscription Length`, `Charge Amount` và `Tariff Plan`.

Giao thức giống mục 5.1. Sáu mô hình là rừng ngẫu nhiên (Random Forest, RF), cây quyết định (Decision
Tree, DT), k láng giềng gần nhất (k-Nearest Neighbors, KNN), máy vectơ hỗ trợ (Support Vector Machine, SVM)
tuyến tính và nhân RBF (SVM_Linear, SVM_RBF), và hồi quy logistic (LogReg) (mục 4.3). Mô hình cơ sở Dummy
luôn đoán "ở lại" chỉ được chạy trên lần chia seed 42 để làm mốc (§5). Sáu mô hình được tinh chỉnh một lần
trên tập train của seed 42 bằng 5-fold cross-validation, chọn theo AP (Average Precision, PR-AUC), rồi giữ
nguyên siêu tham số cho 10 lần chia 70/15/15; mọi chỉ số đo trên tập test. Iranian dùng chia theo nhóm
(group-aware split): các dòng có vector đặc trưng giống hệt nhau luôn nằm cùng một tập, kể cả trong các fold
khi tinh chỉnh và khi hiệu chỉnh xác suất (calibration) (mục 4.1). RF được so với từng mô hình bằng kiểm định t có
hiệu chỉnh cho các lần chia lặp lại [@nadeau2003inference], hai phía. p-value được hiệu chỉnh Holm
[@holm1979simple] trên năm đối thủ trong cùng bộ dữ liệu và cùng độ đo, gọi tắt là p Holm; mức ý nghĩa là
0,05.

## 5.4.1. Kết quả trên Orange và Iranian

**Bảng 5.13.** AP và ROC-AUC (không phụ thuộc ngưỡng) trên Orange và Iranian: trung bình ± độ lệch chuẩn qua 10 lần chia, tập test; p Holm của kiểm định RF so với mô hình ở dòng đó. Mô hình xếp theo AP giảm dần; in đậm là giá trị cao nhất của cột trong từng bộ (§7).

| Bộ dữ liệu | Mô hình | AP | p Holm (AP) | ROC-AUC | p Holm (ROC-AUC) |
|---|---|---:|---:|---:|---:|
| Orange | RF | **0,835 ± 0,047** | — | **0,909 ± 0,030** | — |
| Orange | DT | 0,760 ± 0,043 | 0,015 | 0,884 ± 0,022 | 0,572 |
| Orange | SVM_RBF | 0,750 ± 0,039 | 0,011 | 0,900 ± 0,024 | 0,572 |
| Orange | KNN | 0,696 ± 0,041 | < 0,001 | 0,863 ± 0,022 | 0,028 |
| Orange | SVM_Linear | 0,465 ± 0,060 | < 0,001 | 0,820 ± 0,028 | < 0,001 |
| Orange | LogReg | 0,465 ± 0,059 | < 0,001 | 0,820 ± 0,028 | < 0,001 |
| Iranian | KNN | **0,927 ± 0,017** | 0,244 | 0,980 ± 0,006 | 0,101 |
| Iranian | SVM_RBF | 0,913 ± 0,036 | 0,975 | 0,982 ± 0,008 | 0,282 |
| Iranian | RF | 0,912 ± 0,021 | — | **0,985 ± 0,003** | — |
| Iranian | DT | 0,855 ± 0,033 | 0,003 | 0,960 ± 0,010 | 0,002 |
| Iranian | LogReg | 0,769 ± 0,028 | < 0,001 | 0,938 ± 0,014 | < 0,001 |
| Iranian | SVM_Linear | 0,759 ± 0,025 | < 0,001 | 0,937 ± 0,013 | < 0,001 |

Trên Orange, RF có AP và ROC-AUC trung bình cao nhất. RF hơn có ý nghĩa cả năm mô hình còn lại về AP
(p Holm ≤ 0,015), nhưng về ROC-AUC chỉ hơn có ý nghĩa KNN, LogReg và SVM_Linear. Hai mô hình tuyến tính
chỉ đạt AP 0,465. Trên Iranian, KNN có AP trung bình cao nhất còn RF có ROC-AUC cao nhất. RF không khác
có ý nghĩa KNN và SVM_RBF ở cả AP và ROC-AUC (p Holm ≥ 0,101); ba mô hình này có AP từ 0,912 đến 0,927, so
với 0,855 của DT và 0,759–0,769 của hai mô hình tuyến tính. RF cũng có F1 cao nhất ở ngưỡng 0,5 (0,755 trên
Orange, 0,863 trên Iranian), nhưng F1 so sánh điểm vận hành chứ không so sánh mô hình (mục 5.4.4) (§7). Độ
lệch chuẩn của AP trên Orange (0,039–0,060) lớn hơn trên IBM (0,015–0,023; Bảng 5.2). Một lý do là tập test
nhỏ: mỗi tập test Orange chỉ có 500 khách, khoảng 72 khách rời mạng, so với 1.057 khách và khoảng 280 khách
rời mạng của IBM.

Hình 5.10 tóm tắt RF sau hiệu chỉnh Platt [@platt1999] trên lần chia seed 42 của từng bộ. Sai số hiệu chỉnh
kỳ vọng (Expected Calibration Error, ECE) là 0,029 trên IBM, 0,025 trên Orange và 0,044 trên Iranian (§3).
AP của Orange ở lần chia này là 0,768, thấp hơn trung bình 10 lần chia (0,835), nên không nên kết luận từ
một lần chia.

![Hình 5.10. RF đã hiệu chỉnh xác suất trên ba bộ dữ liệu, tập test của lần chia seed 42 (cột thứ hai là biến thể A1 của IBM, giữ `TotalCharges`). Policy F1 dùng ngưỡng theo chi phí giữ chỗ FP = 50 USD, FN = 500 USD, chỉ để minh họa; Lift @ top 10% là tỉ lệ rời mạng trong 10% khách có điểm cao nhất chia cho tỉ lệ chung.](../../figures/dataset_runs/dataset_comparison_metrics.png)

*Hình 5.10. RF đã hiệu chỉnh xác suất trên ba bộ dữ liệu, tập test của lần chia seed 42 (cột thứ hai là biến thể A1 của IBM, giữ `TotalCharges`). Policy F1 dùng ngưỡng theo chi phí giữ chỗ FP = 50 USD, FN = 500 USD, chỉ để minh họa; Lift @ top 10% là tỉ lệ rời mạng trong 10% khách có điểm cao nhất chia cho tỉ lệ chung.*

Hình 5.11 cho F1 ở ngưỡng 0,5 và ROC-AUC của mọi mô hình trên lần chia seed 42, kèm mô hình cơ sở Dummy (§5).
Dummy cho mọi khách cùng một điểm nên có ROC-AUC 0,500, và không đoán khách nào rời mạng nên có F1
bằng 0; AP của Dummy bằng tỉ lệ rời mạng của tập test (0,265 trên IBM, 0,144 trên Orange, 0,157 trên
Iranian). Sáu mô hình còn lại đều có ROC-AUC từ 0,800 trở lên trên cả ba bộ. Thứ hạng trên một lần chia
cũng có thể khác trung bình 10 lần chia: ở seed 42, ROC-AUC trên Iranian của KNN và SVM_RBF (0,989) cao hơn
của RF (0,987), còn theo trung bình 10 lần chia thì RF cao nhất (0,985 so với 0,980 và 0,982; Bảng 5.13).
Vì vậy mục này so sánh mô hình bằng trung bình 10 lần chia và kiểm định, không bằng một lần chia.

![Hình 5.11. F1 của lớp churn ở ngưỡng 0,5 (trái) và ROC-AUC (phải) của sáu mô hình và mô hình cơ sở Dummy trên ba bộ dữ liệu, tập test của lần chia seed 42. Ở ngưỡng cố định, F1 so sánh điểm vận hành của từng mô hình, không so sánh khả năng xếp hạng (mục 5.4.4).](../../figures/models/heatmap_f1_roc_auc.png)

*Hình 5.11. F1 của lớp churn ở ngưỡng 0,5 (trái) và ROC-AUC (phải) của sáu mô hình và mô hình cơ sở Dummy trên ba bộ dữ liệu, tập test của lần chia seed 42. Ở ngưỡng cố định, F1 so sánh điểm vận hành của từng mô hình, không so sánh khả năng xếp hạng (mục 5.4.4).*

## 5.4.2. RF so với từng mô hình trên cả ba bộ

**Bảng 5.14.** Hạng theo AP trung bình (1 là cao nhất) và kết luận kiểm định RF so với từng mô hình, 10 lần chia, tập test, AP và ROC-AUC không phụ thuộc ngưỡng. "Kém RF": thấp hơn RF có ý nghĩa (p Holm < 0,05) ở các độ đo trong ngoặc; "ngang RF": không khác có ý nghĩa ở cả AP và ROC-AUC, không có nghĩa là bằng nhau. Số liệu IBM ở Bảng 5.3 (§7).

| Mô hình | IBM | Orange | Iranian |
|---|---|---|---|
| RF | 3 | 1 | 3 |
| LogReg | 1; ngang RF | 6; kém RF (AP, ROC-AUC) | 5; kém RF (AP, ROC-AUC) |
| SVM_Linear | 2; ngang RF | 5; kém RF (AP, ROC-AUC) | 6; kém RF (AP, ROC-AUC) |
| SVM_RBF | 4; ngang RF | 3; kém RF (AP) | 2; ngang RF |
| KNN | 5; kém RF (AP, ROC-AUC) | 4; kém RF (AP, ROC-AUC) | 1; ngang RF |
| DT | 6; kém RF (AP, ROC-AUC) | 2; kém RF (AP) | 4; kém RF (AP, ROC-AUC) |

- **RF không kém có ý nghĩa mô hình nào, ở cả AP và ROC-AUC, trên cả ba bộ.** Sáu cặp có trung bình của RF
  thấp hơn (LogReg và SVM_Linear trên IBM ở cả hai độ đo, với AP của RF thấp hơn chưa đến 0,003; KNN và
  SVM_RBF về AP trên Iranian) đều có p Holm từ 0,244 trở lên (§7).
- **Mỗi mô hình khác đều kém RF có ý nghĩa về AP trên ít nhất một bộ.**
- **DT là mô hình duy nhất kém RF có ý nghĩa về AP trên cả ba bộ**: AP 0,613 so với 0,666 của RF trên IBM,
  0,760 so với 0,835 trên Orange và 0,855 so với 0,912 trên Iranian (p Holm ≤ 0,015) (§7). DT và RF cùng học
  bằng các phép chia theo ngưỡng, nên khoảng cách này phù hợp với việc lấy trung bình nhiều cây làm giảm
  phương sai [@breiman2001rf], dù hai mô hình còn khác nhau ở siêu tham số đã tinh chỉnh.
- **RF không dẫn đầu mọi nơi** (hạng 3, 1 và 3), nhưng là mô hình duy nhất luôn ở ba hạng đầu theo AP;
  bốn mô hình có lúc xếp hạng 5 hoặc 6.

"Ngang RF" chỉ có nghĩa là chưa đủ bằng chứng: trên Iranian, AP trung bình của KNN là 0,927 so với 0,912 của
RF mà p Holm vẫn bằng 0,244. Kiểm định Wilcoxon dấu hạng, lạc quan hơn vì bỏ qua việc các tập train chồng lên
nhau, cho thấy RF hơn KNN về ROC-AUC trên Iranian (p Holm 0,010) nhưng không khác có ý nghĩa về AP (p Holm
0,055) (§7).

## 5.4.3. Vì sao kết quả khác nhau giữa ba bộ dữ liệu

Các tỉ lệ rời mạng dưới đây tính trên dữ liệu gốc, chỉ để mô tả; đó là tương quan, không phải nhân quả.

**IBM: phần lớn là biến phân loại.** Trong 18 đặc trưng đầu vào, 15 là biến phân loại, `SeniorCitizen` là
biến nhị phân, chỉ `tenure` và `MonthlyCharges` là biến liên tục. Tỉ lệ rời mạng đổi theo từng mức của biến
phân loại: 42,7% với hợp đồng theo tháng, 11,3% với hợp đồng một năm và 2,8% với hợp đồng hai năm. Sau mã hóa
one-hot, mô hình tuyến tính có một hệ số cho mỗi mức nên có thể đã nắm phần lớn tín hiệu. Giả thuyết này
khớp với việc RF ngang LogReg, SVM_Linear và SVM_RBF trên IBM, nhưng chưa được kiểm chứng trực tiếp.

**Orange: biến sử dụng có ngưỡng và tương tác.** 15 trong 19 đặc trưng là biến định lượng, chủ yếu là số
phút, số cuộc gọi và cước. Tỉ lệ rời mạng là 10,3–13,2% khi khách gọi tổng đài chăm sóc khách hàng 0–3 lần,
rồi lên 45,8% ở khách gọi 4 lần: một ngưỡng. Khách có gói quốc tế rời mạng 42,4% (không có gói: 11,5%), và
trong 323 khách có gói này, cả 60 khách gọi quốc tế dưới 3 cuộc đều rời mạng: một tương tác. Cây quyết định
biểu diễn một ngưỡng bằng một phép chia và một tương tác bằng các phép chia nối tiếp [@breiman1984cart]; RF
lấy trung bình nhiều cây nên giảm phương sai của từng cây [@breiman2001rf]. Mô hình tuyến tính chỉ có một độ
dốc cho mỗi biến số nên dừng ở AP 0,465. DT và SVM_RBF học được quan hệ phi tuyến nhưng vẫn kém RF về AP
(0,760 và 0,750 so với 0,835), dù ROC-AUC không khác có ý nghĩa; trên dữ liệu mất cân bằng, đường độ chuẩn
xác–độ phủ (Precision–Recall) cho nhiều thông tin hơn đường ROC [@saito2015precision]. Tệp Orange có thể là dữ liệu
nhân tạo (mục 7.2), nên các ngưỡng sắc nét này có thể không rõ như vậy ở dữ liệu thật.

**Iranian: vài đặc trưng hành vi gần như tách được hai lớp.** Theo UCI, đặc trưng là số liệu tổng hợp của 9
tháng đầu, còn nhãn là trạng thái của khách vào cuối tháng 12 [@uci563iranian]. Khách có khiếu nại
(`Complains` = 1) rời mạng 83,0% (không khiếu nại: 10,1%); khách không hoạt động (`Status` = 2) rời mạng
47,3% (đang hoạt động: 5,3%). Với tín hiệu mạnh như vậy, RF, SVM_RBF và KNN cùng đạt ROC-AUC 0,980–0,985,
nên lợi thế của RF chỉ còn so với DT và hai mô hình tuyến tính. Mức gần tối đa này cần đọc thận trọng: tệp
không có mốc thời gian để kiểm chứng `Status` và `Complains` có trước thời điểm dự đoán (mục 7.2).

## 5.4.4. KNN trên Orange: độ chuẩn xác 1,000 nhưng độ phủ 0,053

Ở ngưỡng quyết định (decision threshold) 0,5, KNN trên Orange có độ chuẩn xác 1,000 ± 0,000 nhưng độ phủ
chỉ 0,053 ± 0,019 và F1 0,100 (§7). Trên tập test seed 42, KNN chỉ đoán 3 khách sẽ rời mạng, cả 3 đều đúng,
trong khi tập test có 72 khách rời mạng (F1 0,080; Hình 5.11). Độ chính xác (Accuracy) 0,862 vì thế chỉ hơn
mô hình Dummy 0,006 (§5). Đây là hiệu ứng của điểm vận hành, không phải KNN không biết xếp hạng: trung bình
10 lần chia, ROC-AUC 0,863 và AP 0,696 của KNN vẫn cao hơn của hai mô hình tuyến tính (ROC-AUC 0,820, AP
0,465) (§7).

Điểm của KNN là tỉ lệ khách rời mạng, có trọng số theo khoảng cách, trong 51 láng giềng gần nhất
(`n_neighbors=51`, `weights="distance"`, `metric="manhattan"`) [@cover1967knn]. Với 14,5% khách rời mạng,
điểm hiếm khi vượt 0,5, nhưng trong cả 10 lần chia, mọi khách vượt ngưỡng đều thật sự rời mạng. Phần lớn
khách rời mạng có điểm dưới 0,5 nhưng vẫn cao hơn đa số khách ở lại, nên ROC-AUC vẫn cao. KNN không có trọng
số lớp và không được hiệu chỉnh, còn DT và RF dùng trọng số lớp, không hiệu chỉnh, nên điểm bị đẩy lên (độ
phủ 0,792 và 0,660). Cùng ngưỡng 0,5 vì thế ứng với những điểm vận hành rất khác nhau: độ chính xác, độ
chuẩn xác, độ phủ và F1 ở ngưỡng này so sánh điểm vận hành, không so sánh mô hình. Chính sách thật chọn
ngưỡng trên tập validation (mục 5.3).

Hình 5.12 đặt kết quả này cạnh F1 của các mô hình khác: ở ngưỡng 0,5, KNN trên Orange có F1 thấp nhất trong
mọi cặp mô hình và bộ dữ liệu (0,100), dù AP của KNN đứng thứ tư trong sáu mô hình trên Orange (§7).

![Hình 5.12. F1 của lớp churn ở ngưỡng 0,5 của sáu mô hình trên ba bộ dữ liệu: trung bình ± độ lệch chuẩn qua 10 lần chia, tập test. Ở ngưỡng cố định, F1 so sánh điểm vận hành của từng mô hình, không so sánh khả năng xếp hạng.](../../figures/models/stability_f1_3datasets.png)

*Hình 5.12. F1 của lớp churn ở ngưỡng 0,5 của sáu mô hình trên ba bộ dữ liệu: trung bình ± độ lệch chuẩn qua 10 lần chia, tập test. Ở ngưỡng cố định, F1 so sánh điểm vận hành của từng mô hình, không so sánh khả năng xếp hạng.*

## 5.4.5. Bản trùng trong Iranian: chia theo dòng và chia theo nhóm

Iranian có 300 dòng trùng hoàn toàn; 14 nhóm vector đặc trưng giống hệt nhau, gồm 64 dòng, mang nhãn khác
nhau (`results/dataset_runs/iranian/audit_report.json`). Nếu chia ngẫu nhiên theo dòng với seed 42, 71 dòng
test có vector đặc trưng trùng với tập train. Hình 5.13 so sánh hai cách chia qua 10 seed, với cùng RF đã
tinh chỉnh và chưa hiệu chỉnh xác suất (§4).

![Hình 5.13. RF trên Iranian chia theo dòng (Row-wise) và theo nhóm (Group-aware): trung bình ± độ lệch chuẩn qua 10 seed. Ngưỡng, chi phí (FP = 50, FN = 500 USD, chỉ để minh họa) và tiết kiệm so với 0,5 trên validation; các ô khác trên test, ô Policy tại ngưỡng đó.](../../figures/dataset_runs/iranian_stability_metrics.png)

*Hình 5.13. RF trên Iranian chia theo dòng (Row-wise) và theo nhóm (Group-aware): trung bình ± độ lệch chuẩn qua 10 seed. Ngưỡng, chi phí (FP = 50, FN = 500 USD, chỉ để minh họa) và tiết kiệm so với 0,5 trên validation; các ô khác trên test, ô Policy tại ngưỡng đó.*

Chia theo dòng không làm điểm cao hơn: AP 0,890 ± 0,034 và ROC-AUC 0,981 ± 0,006, so với 0,910 ± 0,022 và
0,985 ± 0,004 khi chia theo nhóm (§4); chênh lệch không vượt quá khoảng một độ lệch chuẩn giữa các seed. AP
out-of-bag (OOB) của RF, nơi một bản trùng có thể nằm trong mẫu bootstrap còn bản kia nằm ngoài, là 0,889,
cũng không cao hơn AP test 0,912 (§9). Trên bộ này, nhóm không đo được mức thổi phồng nào do bản trùng; một
giả thuyết chưa kiểm chứng là các bản trùng khác nhãn nằm ở train khiến rừng đoán sai ở test. Nhóm vẫn chia
theo nhóm vì chỉ cách này bảo đảm tập test gồm vector đặc trưng mô hình chưa thấy, không phải vì đã đo được
rò rỉ dữ liệu (data leakage). Hình 5.13 đến từ kịch bản kiểm tra riêng `src/iranian_audit.py`, với seed của
rừng đổi theo từng lần chia, nên AP khi chia theo nhóm (0,910) hơi khác Bảng 5.13 (0,912).

## 5.4.6. Đặc trưng quan trọng và các yếu tố của đề tài

**Bảng 5.15.** Yếu tố trong mô tả đề tài, cột tương ứng ở từng bộ và cách đo độ quan trọng của RF xếp cột đó vào top-5: MDI, độ quan trọng hoán vị (permutation importance; tập test seed 42, theo AP) và SHAP. "Cả ba": top-5 theo cả ba cách đo; "không": không vào top-5 nào; hoán vị chỉ xáo cột gốc nên không đo đặc trưng tạo thêm của IBM (§9).

| Yếu tố trong đề tài | IBM | Orange | Iranian |
|---|---|---|---|
| Thời gian đăng ký | `tenure`: cả ba | `Account length`: không | `Subscription Length`: hoán vị, SHAP |
| Tần suất, mức sử dụng | không có cột tương ứng | `Total day minutes`: cả ba | `Frequency of use`, `Seconds of Use`: MDI, SHAP |
| Mức phí | `charges_per_tenure`: MDI, SHAP (hạng 1 ở cả hai); `MonthlyCharges`: MDI, hoán vị | `Total day charge`: cả ba; `Total eve charge`: hoán vị | `Charge Amount`: không |
| Khiếu nại | không có cột tương ứng | `Customer service calls` (gián tiếp): cả ba, hạng 1 theo hoán vị và SHAP | `Complains`: cả ba, hạng 1 theo hoán vị |
| Gói cước, dịch vụ | `Contract`, `InternetService`: cả ba; `TechSupport`: hoán vị; `is_high_risk_contract`: SHAP | `International plan`: cả ba | `Tariff Plan`: không |
| Ngoài mô tả đề tài | không có | `State`: MDI, SHAP | `Status`: cả ba, hạng 1 theo MDI và SHAP; `Customer Value`: MDI; `Age`, `Call Failure`: hoán vị |

Cả năm yếu tố của đề tài đều vào top-5 ở ít nhất một bộ, nhưng không bộ nào có đủ năm; ngay cả Iranian, bộ
có đủ năm cột, chỉ có ba cột vào top-5. Khiếu nại, hoặc tín hiệu gần nhất là số cuộc gọi tới tổng đài, đứng
hạng 1 theo hoán vị ở cả Iranian và Orange. Thời gian gắn bó và hợp đồng chi phối IBM, còn mức sử dụng
quan trọng ở Orange và Iranian. Mức phí khó tách khỏi mức sử dụng: `Total day charge` của Orange tỉ lệ thuận
với `Total day minutes` (tương quan Pearson 1,000 trên dữ liệu gốc). Các thứ hạng này cho biết mô hình dựa
vào đâu, không cho biết nguyên nhân rời mạng; SHAP cũng chỉ phân rã dự đoán của mô hình [@lundberg2017shap].
Hoán vị lệch với hai cách đo còn lại nhiều nhất trên Iranian: tương quan hạng Spearman với MDI là 0,308 và
với SHAP là 0,500, so với 0,843 và 0,847 trên IBM, trong khi MDI và SHAP vẫn gần nhau (0,956) (§9). Một lý do
có thể là các biến sử dụng tương quan mạnh với nhau (tương quan Pearson giữa `Seconds of Use` và
`Frequency of use` là 0,946): xáo một biến thì rừng vẫn dùng được biến kia, nên hoán vị đánh giá thấp cả hai;
mục 5.2 phân tích chi tiết.

## 5.4.7. Kết luận

1. Không mô hình nào dẫn đầu cả ba bộ: theo AP trung bình qua 10 lần chia, LogReg dẫn đầu IBM, RF dẫn đầu
   Orange và KNN dẫn đầu Iranian (§7).
2. RF là mô hình nhất quán nhất: không kém có ý nghĩa thống kê mô hình nào về AP và ROC-AUC trên cả ba bộ,
   luôn ở ba hạng đầu theo AP và hơn mọi mô hình khác về AP trên Orange. Mỗi mô hình còn lại đều kém RF có ý
   nghĩa về AP trên ít nhất một bộ.
3. Lợi thế của RF phụ thuộc kiểu dữ liệu. Trên IBM (phần lớn biến phân loại), RF chỉ hơn có ý nghĩa DT và
   KNN, còn ngang hai mô hình tuyến tính và SVM_RBF. Trên Orange (ngưỡng và tương tác trong biến sử dụng), RF
   hơn có ý nghĩa cả năm mô hình về AP. Trên Iranian, RF chỉ hơn có ý nghĩa DT và hai mô hình tuyến tính.
4. RF phù hợp làm phương pháp chính vì kết quả nhất quán trên cả ba kiểu dữ liệu, không phải vì dẫn đầu
   trên từng bộ. Nếu chỉ xét IBM, LogReg xếp hạng ngang RF mà đơn giản và nhẹ hơn nhiều (mục 5.1): tệp mô
   hình dưới 0,1 MB so với 16,9 MB của RF triển khai (§8). Với 10 lần chia và siêu tham số tinh chỉnh một
   lần, kiểm định chỉ nhận ra chênh lệch khá lớn (mục 7.2).

## Nguồn trích dẫn của mục

- [@ibmtelco] IBM, "Telco Customer Churn," IBM sample data set (file `WA_Fn-UseC_-Telco-Customer-Churn.csv`), Kaggle mirror (blastchar). [Online]. Available: https://www.kaggle.com/datasets/blastchar/telco-customer-churn. Accessed: Dec. 3, 2026. — https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- [@orangetelecom] "telecom_churn.csv" (Orange Telecom churn data set), *mlcourse.ai*, GitHub repository Yorko/mlcourse.ai. [Online]. Available: https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/telecom_churn.csv. Accessed: Dec. 3, 2026. — https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/telecom_churn.csv
- [@uci563iranian] "Iranian Churn," UCI Machine Learning Repository, dataset 563, 2020, doi: 10.24432/C5JW3Z. — https://doi.org/10.24432/C5JW3Z
- [@nadeau2003inference] C. Nadeau and Y. Bengio, "Inference for the generalization error," *Machine Learning*, vol. 52, no. 3, pp. 239–281, Sep. 2003, doi: 10.1023/A:1024068626366. — https://doi.org/10.1023/A:1024068626366
- [@holm1979simple] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979. — https://www.jstor.org/stable/4615733
- [@platt1999] J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, A. J. Smola, P. L. Bartlett, B. Schölkopf, and D. Schuurmans, Eds. Cambridge, MA, USA: MIT Press, 2000, pp. 61–74. — https://doi.org/10.7551/mitpress/1113.003.0008 (MIT Press đăng chương này với tên "Probabilities for SV Machines")
- [@breiman1984cart] L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*. Belmont, CA, USA: Wadsworth International Group, 1984; reprint, New York, NY, USA: Routledge, 2017, doi: 10.1201/9781315139470. — https://doi.org/10.1201/9781315139470
- [@breiman2001rf] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001, doi: 10.1023/A:1010933404324. — https://doi.org/10.1023/A:1010933404324
- [@saito2015precision] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, Mar. 2015, doi: 10.1371/journal.pone.0118432. — https://doi.org/10.1371/journal.pone.0118432
- [@cover1967knn] T. M. Cover and P. E. Hart, "Nearest neighbor pattern classification," *IEEE Transactions on Information Theory*, vol. 13, no. 1, pp. 21–27, Jan. 1967, doi: 10.1109/TIT.1967.1053964. — https://doi.org/10.1109/TIT.1967.1053964
- [@lundberg2017shap] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 2017. — https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html
