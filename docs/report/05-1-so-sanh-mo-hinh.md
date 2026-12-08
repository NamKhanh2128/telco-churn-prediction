# 5.1. Thiết lập thực nghiệm và so sánh các mô hình

> Phụ trách: Mai Thùy Linh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

## 5.1.1. Thiết lập thực nghiệm

Số liệu trích từ `python -m src.reproduce` chạy tại commit `90dd7dc`, đóng băng tại tag `v1.0-results` [@pedregosa2011scikit]. Bộ chính IBM Telco (D1: 7.043 khách, 26,5% churn) chia phân tầng 70/15/15 ở seed 42 (test $n=1.057$, 280 mẫu churn; D2, mục 4.1). Sáu mô hình (tham số mục 4.3.4 [@bergstra2012random]) chạy qua 10 seed; RF so với 5 đối thủ bằng kiểm định t hiệu chỉnh [@nadeau2003inference] kèm Holm (`p Holm`, $\alpha=0,05$, chỉ hiệu chỉnh giữa 5 đối thủ trong từng bộ và độ đo) [@holm1979simple], cùng Wilcoxon [@wilcoxon1945individual] (10 seed) và McNemar [@mcnemar1947note] (seed 42) với đối thủ cao nhất (mục 4.4.6) (§7).

## 5.1.2. Kết quả trên tập test IBM

**Bảng 5.1.** Hiệu năng tập test IBM ($n=1.057$, seed 42, ngưỡng 0,5 cho lớp churn; `RF` chưa hiệu chỉnh, `RF (Platt)` là bản triển khai) (§1).

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Dummy` | 0,735 | 0,000 | 0,000 | 0,000 | 0,500 | 0,265 | 0,265 | 0,265 |
| `LogReg` | 0,807 | 0,671 | 0,532 | 0,594 | **0,853** | **0,672** | **0,133** | **0,016** |
| `DT` | 0,754 | 0,523 | **0,825** | **0,640** | 0,849 | 0,638 | 0,164 | 0,153 |
| `RF` | 0,767 | 0,544 | 0,757 | 0,633 | 0,851 | 0,665 | 0,152 | 0,121 |
| `KNN` | 0,788 | 0,613 | 0,543 | 0,576 | 0,838 | 0,642 | 0,139 | 0,026 |
| `SVM_Linear` | **0,813** | **0,681** | 0,550 | 0,609 | 0,852 | **0,672** | **0,133** | 0,028 |
| `SVM_RBF` | 0,809 | 0,663 | 0,568 | 0,612 | 0,848 | 0,660 | 0,136 | 0,048 |
| `RF (Platt)` | 0,798 | 0,633 | 0,561 | 0,595 | 0,851 | 0,665 | 0,135 | 0,029 |

`LogReg` và `SVM_Linear` dẫn đầu AP (0,672), sát sau là RF (0,665). Ở ngưỡng 0,5, DT và RF đạt độ phủ (Recall) và F1 cao nhất do `class_weight` đẩy xác suất lên 0,415 và 0,386, làm độ chuẩn xác (Precision) thấp và sai số hiệu chỉnh kỳ vọng (Expected Calibration Error, ECE) cao; Platt scaling [@platt1999] giữ nguyên AP/ROC-AUC của RF, hạ ECE còn 0,029 và đưa F1 ngưỡng 0,5 về 0,595 (§1, §8).

## 5.1.3. Độ ổn định qua 10 lần chia

**Bảng 5.2.** Kết quả `mean ± std` qua 10 lần chia trên test IBM (F1 ngưỡng 0,5; RF chưa hiệu chỉnh) và `p Holm` so với RF (§7).

| Mô hình | F1 (ngưỡng 0,5) | ROC-AUC (10 seed) | AP (10 seed) | `p Holm` (AP / AUC) |
|---|---:|---:|---:|---:|
| `LogReg` | 0,578±0,017 | **0,846±0,009** | **0,668±0,015** | 1,000 / 1,000 |
| `DT` | 0,609±0,014 | 0,826±0,014 | 0,613±0,022 | **<0,001** / **0,005** |
| `RF` (mốc) | **0,628±0,014** | 0,845±0,009 | 0,666±0,020 | — / — |
| `KNN` | 0,564±0,029 | 0,835±0,011 | 0,636±0,023 | **0,002** / **0,014** |
| `SVM_Linear` | 0,590±0,020 | 0,845±0,010 | 0,667±0,016 | 1,000 / 1,000 |
| `SVM_RBF` | 0,589±0,021 | 0,842±0,011 | 0,660±0,019 | 0,730 / 1,000 |

![Hình 5.1. Accuracy, Precision, Recall và F1 (lớp churn) của sáu mô hình trên IBM: trung bình ± độ lệch chuẩn qua 10 lần chia, tập test, ngưỡng 0,5.](../../figures/models/stability_4metrics_ibm.png)

*Hình 5.1. Accuracy, Precision, Recall và F1 (lớp churn) của sáu mô hình trên IBM: trung bình ± độ lệch chuẩn qua 10 lần chia, tập test, ngưỡng 0,5.*

RF có AP và ROC-AUC cao hơn có ý nghĩa thống kê so với DT (`p Holm < 0,001`; `0,005`) và KNN (`0,002`; `0,014`; KNN có AP hơn DT nhưng F1 thấp nhất do thiếu `class_weight`, Recall 0,508, Hình 5.1), còn với `LogReg` (AP nhỉnh hơn 0,002; Wilcoxon `p Holm = 0,984`) và hai SVM (`p Holm ≥ 0,730`) thì không khác biệt có ý nghĩa (§7). Ở ngưỡng 0,5, F1 của RF hơn `LogReg` (`p Holm = 0,002`) nhưng McNemar seed 42 nghiêng về `LogReg` theo độ chính xác (Accuracy, `p Holm = 0,005`), phản ánh khác biệt điểm vận hành.

## 5.1.4. Thảo luận

`Dummy` đạt Accuracy 0,735 dù Recall = 0 và F1 ngưỡng 0,5 đổi theo hiệu chỉnh, nên nhóm chọn mô hình theo AP và dùng top-k 20% cho demo (mục 5.3). Trên IBM (15/18 biến phân loại), ranh giới tuyến tính đã đủ nắm tín hiệu [@breiman2001rf]; nhóm triển khai `RF (Platt)` (16,9 MB, nén 6,6 MB, ~62 giây; `LogReg`/DT/`SVM_Linear` < 0,1 MB, < 30 giây; KNN 1,4 MB; `SVM_RBF` 3,3 MB, ~555 giây) (§8) nhờ ngang nhóm đầu trên IBM, ECE thấp (0,029) và nhất quán qua 3 bộ (mục 5.4). Số liệu IBM của Chen và cộng sự [@chen2025churn] (RF Acc 0,727 / F1 0,601; MLP 0,823 / 0,821) chỉ tham khảo, không so trực tiếp Bảng 5.1 do chia 80:20 đơn lẻ, không nêu tách validation/chuẩn hóa và lớp tính F1 (Recall 82,26% của MLP trùng Accuracy, dấu hiệu trung bình có trọng số).

## Nguồn trích dẫn của mục

- [@pedregosa2011scikit] F. Pedregosa *et al.*, *JMLR*, vol. 12, pp. 2825–2830, 2011.
- [@platt1999] J. C. Platt, in *Advances in Large Margin Classifiers*, MIT Press, 2000, pp. 61–74.
- [@bergstra2012random] J. Bergstra and Y. Bengio, *JMLR*, vol. 13, pp. 281–305, 2012.
- [@nadeau2003inference] C. Nadeau and Y. Bengio, *Machine Learning*, vol. 52, no. 3, pp. 239–281, 2003.
- [@holm1979simple] S. Holm, *Scand. J. Stat.*, vol. 6, no. 2, pp. 65–70, 1979.
- [@wilcoxon1945individual] F. Wilcoxon, *Biometrics Bulletin*, vol. 1, no. 6, pp. 80–83, 1945.
- [@mcnemar1947note] Q. McNemar, *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947.
- [@breiman2001rf] L. Breiman, *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.
- [@chen2025churn] X. Chen *et al.*, arXiv:2509.22654, 2025.
