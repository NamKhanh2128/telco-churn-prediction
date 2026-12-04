# 5.1. Thiết lập thực nghiệm và so sánh các mô hình

> Phụ trách: Mai Thùy Linh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Mục này so sánh rừng ngẫu nhiên (Random Forest, RF), phương pháp chính của đề tài, với cây quyết định
(Decision Tree, DT), k láng giềng gần nhất (k-Nearest Neighbors, KNN), máy vectơ hỗ trợ (Support Vector
Machine, SVM) và hai mô hình cơ sở là Dummy và hồi quy logistic (Logistic Regression, LogReg). Dữ liệu là
IBM Telco, bộ dữ liệu chính theo quyết định D1 của nhóm; kết quả trên Iranian và Orange nằm ở mục 5.4.

## 5.1.1. Thiết lập thực nghiệm

**Dữ liệu và môi trường.** Mọi số liệu đến từ lần chạy `python -m src.reproduce` ở chế độ `final` trên commit
`90dd7dc`, hoàn tất ngày 02/12/2026 và được đóng băng ở tag `v1.0-results`, với Python 3.13.11, scikit-learn
1.8.0 [@pedregosa2011scikit], NumPy 2.4.3, pandas 2.3.3 và SciPy 1.17.1. IBM Telco có 7.043 khách, 18 cột đầu
vào và 26,5% khách hàng rời mạng (churn) (§3). Theo giao thức D2 của nhóm, dữ liệu được chia phân tầng
70/15/15 với seed 42 thành tập train 4.929 khách, tập validation 1.057 khách và tập test 1.057 khách, trong đó
có 280 khách rời mạng. Tiền xử lý nằm trong `Pipeline` và chỉ học trên tập train; `StandardScaler` chỉ có
trong pipeline của LogReg, KNN và hai SVM, còn DT và RF giữ biến định lượng ở thang đo gốc (mục 4.1). Tập
validation dùng để chọn ngưỡng quyết định (decision threshold), mốc cắt chính sách và cách hiệu chỉnh xác suất
(mục 4.4, 5.3); mọi số liệu trong mục này tính trên tập test.

**Mô hình và độ đo.** Bảy mô hình được so sánh: Dummy (luôn đoán "ở lại"), LogReg, DT, RF, KNN, `SVM_Linear`
và `SVM_RBF` (mục 4.2, 4.3). RF dùng `class_weight="balanced_subsample"`; LogReg, DT và hai SVM dùng
`class_weight="balanced"`; KNN không đánh trọng số lớp. LogReg và hai SVM được hiệu chỉnh xác suất
(calibration) bằng Platt scaling [@platt1999]. Hàng "RF" trong các bảng là rừng chưa hiệu chỉnh xác suất; mô
hình triển khai là rừng đó cộng Platt scaling (`RF_Calibrated`). Độ đo theo mục 4.4: độ chính xác (Accuracy)
cùng độ chuẩn xác (Precision), độ phủ (Recall) và F1 của lớp churn, đều tính ở ngưỡng 0,5; AP (Average
Precision, PR-AUC), độ đo chính, và ROC-AUC đo khả năng xếp hạng; điểm Brier và sai số hiệu chỉnh kỳ vọng
(Expected Calibration Error, ECE) đo chất lượng xác suất.

**Tinh chỉnh siêu tham số.** Mỗi mô hình trừ Dummy được tinh chỉnh trên tập train của seed 42 bằng
`RandomizedSearchCV` [@bergstra2012random] với 5-fold `StratifiedKFold`, chọn theo AP
(`PRIMARY_SCORING = 'average_precision'`), thử `min(30, số tổ hợp của lưới)` tổ hợp (`SEARCH_ITERATIONS = 30`):
30 tổ hợp cho DT, RF, KNN và `SVM_RBF`, toàn bộ lưới của LogReg và `SVM_Linear`. Lưới, tham số được chọn
(`models/tuned_params.json`) và nguồn của Bảng 5.1 (`src/train.py`, cho cùng tham số) được trình bày ở
mục 4.2 và 4.3. Bốn giá trị được chọn nằm ở đầu mút lưới: `n_neighbors=51` của KNN, `gamma=0.001` của
`SVM_RBF`, `n_estimators=500` và `min_samples_leaf=5` của RF. Lưới không được mở rộng trước khi đóng băng số
liệu, nên đây là so sánh giữa các mô hình được tinh chỉnh với cùng một ngân sách tìm kiếm, chưa chắc ở cấu
hình tối ưu của từng mô hình.

**Độ ổn định và kiểm định thống kê.** `src.model_stability` chia lại dữ liệu 70/15/15 với 10 seed: 13, 42,
73, 101, 2025, 303, 404, 505, 606 và 707. Ở mỗi seed, sáu mô hình (trừ Dummy) được huấn luyện lại trên tập
train với siêu tham số cố định và `random_state=42`, rồi chấm trên tập test ở ngưỡng 0,5; RF ở đây chưa hiệu
chỉnh xác suất. RF được so với từng mô hình còn lại bằng kiểm định t lấy mẫu lại có hiệu chỉnh (corrected
resampled t-test) [@nadeau2003inference], vì 10 tập train chồng lấn nhau nên các lần chia không độc lập. Các
p-value của năm đối thủ được hiệu chỉnh Holm (p Holm) [@holm1979simple], mức ý nghĩa 0,05. Holm chỉ hiệu chỉnh
giữa các đối thủ trên cùng một bộ dữ liệu, riêng cho từng kiểm định và từng độ đo; các độ đo và các bộ dữ liệu
không được hiệu chỉnh chung với nhau (§7). Mục này báo cáo thêm ba kiểm định cho cặp RF và đối thủ có AP
trung bình cao nhất, trên IBM là LogReg: kiểm định t có hiệu chỉnh trên F1, kiểm định Wilcoxon dấu hạng
[@wilcoxon1945individual] trên cùng 10 cặp và kiểm định McNemar chính xác [@mcnemar1947note] trên tập test seed
42; công thức và lý do chọn nằm ở mục 4.4.6. Kiểm định trên F1 và McNemar dùng ngưỡng 0,5 nên chỉ so sánh điểm
vận hành (operating point), không so sánh mô hình.

## 5.1.2. Kết quả trên tập test IBM

**Bảng 5.1.** So sánh các mô hình trên IBM (tập test 1.057 khách của lần chia seed 42, ngưỡng 0,5;
Precision, Recall và F1 tính cho lớp churn) (§1)

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy | 0,735 | 0,000 | 0,000 | 0,000 | 0,500 | 0,265 | 0,265 | 0,265 |
| LogReg | 0,807 | 0,671 | 0,532 | 0,594 | 0,853 | 0,672 | 0,133 | 0,016 |
| DT | 0,754 | 0,523 | 0,825 | 0,640 | 0,849 | 0,638 | 0,164 | 0,153 |
| RF (chưa hiệu chỉnh) | 0,767 | 0,544 | 0,757 | 0,633 | 0,851 | 0,665 | 0,152 | 0,121 |
| KNN | 0,788 | 0,613 | 0,543 | 0,576 | 0,838 | 0,642 | 0,139 | 0,026 |
| `SVM_Linear` | 0,813 | 0,681 | 0,550 | 0,609 | 0,852 | 0,672 | 0,133 | 0,028 |
| `SVM_RBF` | 0,809 | 0,663 | 0,568 | 0,612 | 0,848 | 0,660 | 0,136 | 0,048 |
| RF đã hiệu chỉnh | 0,798 | 0,633 | 0,561 | 0,595 | 0,851 | 0,665 | 0,135 | 0,029 |

**Trên tập test IBM, hai mô hình tuyến tính xếp hạng tốt nhất.** LogReg và `SVM_Linear` có AP cao nhất (cùng
0,672) và ROC-AUC cao nhất (0,853 và 0,852); RF theo sát với 0,665 và 0,851. Trong sáu mô hình học máy, KNN
và DT xếp hạng kém nhất: KNN có ROC-AUC thấp nhất (0,838), DT có AP thấp nhất (0,638). ROC-AUC của sáu mô hình
chỉ trải từ 0,838 đến 0,853 (§1).

**Ở ngưỡng 0,5, DT và RF có Recall và F1 cao nhất nhờ trọng số lớp.** DT và RF đạt Recall 0,825 và 0,757, F1
0,640 và 0,633, nhưng Precision chỉ 0,523 và 0,544; LogReg, KNN và hai SVM có Precision 0,613–0,681 và Recall
0,532–0,568 (§1). Hai mô hình cây dùng trọng số lớp mà không hiệu chỉnh xác suất, nên xác suất trung bình trên
tập test là 0,415 và 0,386, cao hơn nhiều tỉ lệ churn 0,265 (§8). Vì vậy nhiều khách vượt ngưỡng 0,5 hơn; hai
mô hình này cũng có Brier kém nhất (0,164 và 0,152) và ECE cao nhất (0,153 và 0,121) nếu không tính Dummy (§1).
LogReg và hai SVM cũng có trọng số lớp nhưng đã qua Platt scaling, nên xác suất trung bình chỉ 0,270 (§8).
KNN không có trọng số lớp, nên xác suất trung bình của nó (0,280) cũng gần tỉ lệ churn (§8). KNN có F1 thấp
nhất trong sáu mô hình, 0,576 trên tập test này và 0,564 ± 0,029 qua 10 lần chia (Bảng 5.2). Recall của KNN
(0,543) ngang LogReg và hai SVM, nhưng Precision (0,613) thấp hơn cả ba, khớp với AP thấp hơn (0,642 so với
0,660–0,672).

**Hiệu chỉnh đổi điểm vận hành, không đổi thứ hạng.** Hàng "RF đã hiệu chỉnh" (`RF_Calibrated@0.5` trong
kết quả đóng băng) là cùng một rừng cộng một hàm sigmoid đồng biến, nên AP và ROC-AUC giữ nguyên. Brier giảm từ 0,152 xuống 0,135, ECE từ 0,121 xuống 0,029,
còn F1 ở ngưỡng 0,5 giảm còn 0,595, ngang LogReg với 0,594 (§1). Hàng `RF_Calibrated@0.0540` của kết quả
đóng băng không được đưa vào Bảng 5.1 vì ngưỡng của nó được chọn theo hai chi phí giữ chỗ (placeholder)
`COST_FP` = 50 USD và `COST_FN` = 500 USD (mục 4.4.4); ngưỡng theo chi phí được phân tích ở mục 5.3.

## 5.1.3. Độ ổn định qua 10 lần chia

**Bảng 5.2.** Trung bình ± độ lệch chuẩn qua 10 lần chia 70/15/15 trên IBM (tập test của từng lần chia,
ngưỡng 0,5, siêu tham số cố định; RF chưa hiệu chỉnh) (§7)

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| LogReg | 0,806 ± 0,005 | 0,681 ± 0,016 | 0,504 ± 0,025 | 0,578 ± 0,017 | 0,846 ± 0,009 | 0,668 ± 0,015 |
| DT | 0,741 ± 0,013 | 0,508 ± 0,015 | 0,762 ± 0,036 | 0,609 ± 0,014 | 0,826 ± 0,014 | 0,613 ± 0,022 |
| RF | 0,770 ± 0,010 | 0,550 ± 0,016 | 0,732 ± 0,023 | 0,628 ± 0,014 | 0,845 ± 0,009 | 0,666 ± 0,020 |
| KNN | 0,792 ± 0,012 | 0,636 ± 0,028 | 0,508 ± 0,035 | 0,564 ± 0,029 | 0,835 ± 0,011 | 0,636 ± 0,023 |
| `SVM_Linear` | 0,808 ± 0,007 | 0,679 ± 0,018 | 0,522 ± 0,026 | 0,590 ± 0,020 | 0,845 ± 0,010 | 0,667 ± 0,016 |
| `SVM_RBF` | 0,805 ± 0,007 | 0,667 ± 0,016 | 0,529 ± 0,030 | 0,589 ± 0,021 | 0,842 ± 0,011 | 0,660 ± 0,019 |

Thứ tự AP trung bình qua 10 lần chia khớp với Bảng 5.1: LogReg và `SVM_Linear`, rồi RF, `SVM_RBF`, KNN, DT.
Bốn mô hình đầu cách nhau tối đa 0,008 AP, nhỏ hơn độ lệch chuẩn của từng mô hình (0,015–0,020). Một lần chia
đơn lẻ có thể gây hiểu nhầm: ROC-AUC của DT là 0,849 ở seed 42 nhưng chỉ 0,826 ± 0,014 qua 10 lần
chia (§1, §7). Hình 5.1 cho thấy, ở ngưỡng 0,5, RF có F1 trung bình cao nhất (0,628) và DT có Recall cao nhất
(0,762).

![Hình 5.1. Accuracy, Precision, Recall và F1 (lớp churn) của sáu mô hình trên IBM: trung bình ± độ lệch chuẩn qua 10 lần chia, tập test, ngưỡng 0,5.](../../figures/models/stability_4metrics_ibm.png)

*Hình 5.1. Accuracy, Precision, Recall và F1 (lớp churn) của sáu mô hình trên IBM: trung bình ± độ lệch chuẩn qua 10 lần chia, tập test, ngưỡng 0,5.*

**Bảng 5.3.** RF so với từng mô hình trên IBM: AP và ROC-AUC trung bình qua 10 lần chia (tập test, hai độ đo
không phụ thuộc ngưỡng), kiểm định t có hiệu chỉnh hai phía, p Holm hiệu chỉnh cho năm đối thủ; p làm tròn 3
chữ số có nghĩa, p Holm chặn trên ở 1 (§7)

| Mô hình | AP | p (AP) | p Holm (AP) | ROC-AUC | p Holm (ROC-AUC) |
|---|---:|---:|---:|---:|---:|
| RF (mốc so sánh) | 0,666 | — | — | 0,845 | — |
| LogReg | 0,668 | 0,601 | 1 | 0,846 | 1 |
| `SVM_Linear` | 0,667 | 0,849 | 1 | 0,845 | 1 |
| `SVM_RBF` | 0,660 | 0,243 | 0,730 | 0,842 | 1 |
| KNN | 0,636 | 0,000474 | 0,00190 | 0,835 | 0,0138 |
| DT | 0,613 | 0,000114 | 0,000569 | 0,826 | 0,00526 |

Với LogReg, `SVM_Linear` và `SVM_RBF`, chênh lệch không có ý nghĩa thống kê ở cả AP lẫn ROC-AUC (p Holm từ
0,730 đến 1); kiểm định Wilcoxon cũng không thấy khác biệt với LogReg, đối thủ có AP trung bình cao nhất:
p Holm bằng 0,984 với AP (§7). RF hơn KNN và DT có ý nghĩa ở cả hai độ đo, với chênh lệch AP trung bình khoảng
0,03 và 0,05. p lớn không chứng minh các mô hình bằng nhau; nó chỉ cho thấy chênh lệch dưới 0,01 AP chưa tách
được khỏi dao động do cách chia. Vậy trên IBM, về khả năng xếp hạng, RF không khác biệt có ý nghĩa với LogReg
và hai SVM, và tốt hơn KNN và DT.

Ở ngưỡng 0,5, hai kiểm định còn lại cho kết quả ngược chiều. RF có F1 trung bình cao hơn LogReg (0,628 so với
0,578; p Holm 0,00233), nhưng trên tập test seed 42 có Accuracy thấp hơn (0,767 so với 0,807): McNemar đếm 64
khách chỉ RF đoán đúng và 106 khách chỉ LogReg đoán đúng, p Holm 0,00476 (§7). Hai kết quả này so sánh hai
điểm vận hành, không so sánh hai mô hình.

## 5.1.4. Thảo luận

**Accuracy, F1 hay AP.** Ba độ đo cho ba thứ tự khác nhau trong Bảng 5.1: `SVM_Linear` dẫn đầu theo Accuracy
(0,813), DT theo F1 (0,640), LogReg và `SVM_Linear` theo AP (0,672). Accuracy bị lớp đa số chi phối: Dummy
không tìm ra khách nào trong 280 khách rời mạng mà vẫn đạt 0,735. F1 phụ thuộc ngưỡng: hai hàng RF có cùng AP
0,665 nhưng F1 là 0,633 và 0,595, vì ngưỡng 0,5 rơi vào hai điểm khác nhau trên cùng một đường
Precision–Recall. AP không có hai nhược điểm này và khớp với cách dùng mô hình là xếp khách theo rủi ro (mục
4.4.2), nên nhóm kết luận về chất lượng mô hình chủ yếu bằng AP; Accuracy, Precision, Recall và F1 được báo cáo
theo yêu cầu của đề tài để mô tả điểm vận hành. Hệ thống demo cũng không dùng ngưỡng 0,5 mà dùng chính sách
top-k với ngân sách liên hệ k = 20%, mốc cắt chọn trên tập validation (mục 4.4.5, 5.3).

**RF trên IBM.** RF không vượt LogReg hay `SVM_Linear` về khả năng xếp hạng: AP trung bình thấp hơn chưa đến
0,003 và chênh lệch không có ý nghĩa thống kê (Bảng 5.3). Một giả thuyết là 15 trong 18 cột đầu vào của IBM là
biến phân loại, nên sau mã hóa one-hot, một ranh giới tuyến tính đã nắm phần lớn tín hiệu và khả năng học tương
tác phi tuyến của RF [@breiman2001rf] không đem lại thêm. Các siêu tham số được chọn trên IBM cũng nghiêng về
ranh giới mượt, ví dụ `gamma=0.001` của `SVM_RBF` và `max_depth=5` của DT (mục 4.3.5). Nhóm chưa kiểm chứng
trực tiếp giả thuyết này; mục 5.4 đối chiếu với hai bộ dữ liệu mà phần lớn cột là biến định lượng.

**Vì sao vẫn triển khai RF.** Nhóm triển khai RF đã hiệu chỉnh không phải vì RF xếp hạng tốt hơn trên IBM, mà
vì ba lý do. Thứ nhất, trên IBM, RF không kém có ý nghĩa thống kê so với LogReg và hai SVM về khả năng xếp hạng
(Bảng 5.3). Thứ hai, sau hiệu chỉnh, xác suất của RF đủ tốt để hiển thị và để chọn ngưỡng theo chi phí: Brier
0,135 so với 0,133 của LogReg; ECE 0,029, cao hơn LogReg (0,016) nhưng thấp hơn nhiều mức 0,121 trước hiệu
chỉnh (§1). Thứ ba, RF là mô hình duy nhất luôn ở ba hạng đầu theo AP trung bình qua 10 lần chia trên cả ba bộ
dữ liệu (mục 5.4). Trên Orange, AP của RF cao hơn mọi đối thủ một cách có ý nghĩa sau hiệu chỉnh Holm. Trên
Iranian, RF hơn DT, LogReg và `SVM_Linear` nhưng không khác biệt có ý nghĩa với KNN và `SVM_RBF`, và KNN còn
có AP trung bình cao hơn (0,927 so với 0,912). AP trung bình của LogReg chỉ là 0,465 trên Orange và 0,769 trên
Iranian, so với 0,835 và 0,912 của RF (§7). Cái giá là kích thước: tệp RF triển khai nặng 16,9 MB (6,6 MB khi
nén), tệp LogReg dưới 0,1 MB (§8). Nếu chỉ xét IBM, LogReg là lựa chọn đơn giản hơn mà AP trung bình không
thấp hơn RF (0,668 so với 0,666; Bảng 5.3).

**Kích thước và thời gian huấn luyện.** Các mô hình còn lại nhẹ hơn RF: `SVM_RBF` nặng 3,3 MB, KNN 1,4 MB vì
phải lưu toàn bộ tập train, DT và `SVM_Linear` dưới 0,1 MB (§8). Trong lần chạy đóng băng, bước tinh chỉnh cộng
huấn luyện lại trên tập train mất khoảng 62 giây với RF và khoảng 555 giây với `SVM_RBF`, cùng 30 tổ hợp × 5
fold; bốn mô hình còn lại mất dưới 30 giây (`results/comparison_table.csv`).

**Đối chiếu với Chen và cộng sự.** Accuracy và F1 mà Chen và cộng sự báo cáo trên cùng 7.043 khách IBM (Bảng
2.1), ví dụ RF 0,727 và 0,601, mạng nơ-ron ba lớp ẩn 0,823 và 0,821, không so trực tiếp được với Bảng 5.1
[@chen2025churn]. Bài báo dùng một lần chia 80:20 và không nêu chia phân tầng, seed, tập validation hay việc
chuẩn hóa được học trên tập nào. Bài báo chỉ nêu công thức Precision, Recall và F1 theo TP, FP và FN, không
nói các độ đo được tính cho lớp nào hay lấy trung bình theo lớp. Recall của mô hình đề xuất (82,26%) còn
trùng với Accuracy của nó (0,8226), điều luôn xảy ra khi Recall được lấy trung bình có trọng số theo số khách
của mỗi lớp, trong khi F1 của bốn mô hình so sánh thấp hơn Accuracy của chúng 0,112–0,145. Các độ đo của mô
hình đề xuất vì vậy nhiều khả năng là trung bình có trọng số theo lớp, có thể khác cách tính của các mô hình so
sánh và của Bảng 5.1. Nhóm không dùng các số này để kết luận mô hình nào tốt hơn.

## Nguồn trích dẫn của mục

- [@pedregosa2011scikit] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011. — https://jmlr.org/papers/v12/pedregosa11a.html
- [@platt1999] J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, A. J. Smola, P. Bartlett, B. Schölkopf, and D. Schuurmans, Eds. Cambridge, MA, USA: MIT Press, 2000, pp. 61–74. — https://doi.org/10.7551/mitpress/1113.003.0008 (MIT Press đăng chương này với tên "Probabilities for SV Machines"; bản thảo năm 1999)
- [@bergstra2012random] J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," *Journal of Machine Learning Research*, vol. 13, pp. 281–305, 2012. — https://jmlr.org/papers/v13/bergstra12a.html
- [@nadeau2003inference] C. Nadeau and Y. Bengio, "Inference for the generalization error," *Machine Learning*, vol. 52, no. 3, pp. 239–281, Sep. 2003, doi: 10.1023/A:1024068626366. — https://doi.org/10.1023/A:1024068626366
- [@holm1979simple] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979. — https://www.jstor.org/stable/4615733
- [@wilcoxon1945individual] F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bulletin*, vol. 1, no. 6, pp. 80–83, Dec. 1945, doi: 10.2307/3001968. — https://doi.org/10.2307/3001968
- [@mcnemar1947note] Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, Jun. 1947, doi: 10.1007/BF02295996. — https://doi.org/10.1007/BF02295996
- [@breiman2001rf] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001, doi: 10.1023/A:1010933404324. — https://doi.org/10.1023/A:1010933404324
- [@chen2025churn] X. Chen, B. Lv, M. Wang, X. Xiang, S. Wu, S. Luo, and W. Zhang, "A comprehensive analysis of churn prediction in telecommunications using machine learning," arXiv:2509.22654 [stat.AP], 2025 (accepted at CAIT 2025). — https://arxiv.org/abs/2509.22654
