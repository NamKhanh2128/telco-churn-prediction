# 5.4. So sánh trên ba bộ dữ liệu

> Phụ trách: Mai Thùy Linh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Theo D1, IBM Telco [@ibmtelco] (7.043 khách, 26,5% churn) là bộ chính; Orange Telecom [@orangetelecom] (3.333 khách, 14,5%) và Iranian Churn [@uci563iranian] (3.150 khách, 15,7% — khớp các cột `Complains`, `Frequency of use`, `Subscription Length`, `Charge Amount`, `Tariff Plan`) là benchmark phụ độc lập (§3). Sáu mô hình và `Dummy` (seed 42: F1 = 0, ROC-AUC = 0,500) chạy theo giao thức mục 5.1 qua 10 seed; Iranian dùng chia theo nhóm (group-aware split) cho 314 bản lặp của 162 nhóm trùng đặc trưng (mục 3.5.2, 4.1) (§5, §7).

## 5.4.1. Kết quả trên Orange và Iranian

**Bảng 5.13.** Hiệu năng 6 mô hình trên test Orange và Iranian qua 10 lần chia (`mean ± std`; F1 ngưỡng 0,5; AP, ROC-AUC không phụ thuộc ngưỡng; `p Holm` [@nadeau2003inference; @holm1979simple] so với RF) (§7).

| Bộ | Mô hình | F1 (ngưỡng 0,5) | AP (10 seed) | ROC-AUC (10 seed) | `p Holm` (AP / AUC) |
|---|---|---:|---:|---:|---:|
| Orange | `RF` | **0,755±0,037** | **0,835±0,047** | **0,909±0,030** | — / — |
| Orange | `DT` | 0,630±0,028 | 0,760±0,043 | 0,884±0,022 | **0,015** / 0,572 |
| Orange | `SVM_RBF` | 0,643±0,054 | 0,750±0,039 | 0,900±0,024 | **0,011** / 0,572 |
| Orange | `KNN` | 0,100±0,035 | 0,696±0,041 | 0,863±0,022 | **<0,001** / **0,028** |
| Orange | `SVM_Linear` | 0,272±0,072 | 0,466±0,060 | 0,820±0,028 | **<0,001** / **<0,001** |
| Orange | `LogReg` | 0,266±0,071 | 0,465±0,059 | 0,820±0,028 | **<0,001** / **<0,001** |
| Iranian | `KNN` | 0,842±0,030 | **0,927±0,017** | 0,980±0,006 | 0,244 / 0,101 |
| Iranian | `SVM_RBF` | 0,850±0,030 | 0,913±0,036 | 0,982±0,008 | 0,975 / 0,282 |
| Iranian | `RF` | **0,863±0,030** | 0,912±0,021 | **0,985±0,003** | — / — |
| Iranian | `DT` | 0,775±0,028 | 0,855±0,034 | 0,960±0,010 | **0,003** / **0,002** |
| Iranian | `LogReg` | 0,577±0,038 | 0,769±0,028 | 0,938±0,014 | **<0,001** / **<0,001** |
| Iranian | `SVM_Linear` | 0,580±0,042 | 0,759±0,025 | 0,937±0,013 | **<0,001** / **<0,001** |

![Hình 5.10. F1 lớp churn ở ngưỡng 0,5 (trái) và ROC-AUC (phải) của sáu mô hình và Dummy trên ba bộ dữ liệu, tập test seed 42.](../../figures/models/heatmap_f1_roc_auc.png)

*Hình 5.10. F1 lớp churn ở ngưỡng 0,5 (trái) và ROC-AUC (phải) của sáu mô hình và Dummy trên ba bộ dữ liệu, tập test seed 42.*

Trên **Orange**, RF có AP cao hơn có ý nghĩa cả 5 đối thủ (`p Holm ≤ 0,015`), còn ROC-AUC chưa khác có ý nghĩa với DT, `SVM_RBF` (`p Holm = 0,572`; ở 14,5% churn, AP nhạy hơn [@saito2015precision]). Trên **Iranian**, **KNN dẫn đầu AP** (0,927), RF dẫn đầu ROC-AUC (0,985); `KNN`, `SVM_RBF`, `RF` không khác biệt có ý nghĩa (`p Holm ≥ 0,101`), đều vượt DT (`p Holm ≤ 0,003`) và mô hình tuyến tính (`AP 0,759–0,769`, `p Holm < 0,001`) (§7).

## 5.4.2. Phân tích đặc thù dữ liệu và tổng kết chọn mô hình

- **Đặc thù dữ liệu.** Trên **IBM** (nhiều biến phân loại), mô hình tuyến tính ngang RF. Trên **Orange** (15/19 biến số có ngưỡng cắt/tương tác như ≥ 4 cuộc gọi tổng đài), mô hình tuyến tính kém rõ rệt (AP ~0,465) còn RF [@breiman1984cart; @breiman2001rf] dẫn đầu; F1 = 0,100 của KNN là hiệu ứng điểm vận hành (69 cột one-hot, `k=51` [@cover1967knn], không `class_weight` ở 14,5% churn nên Precision 1,000, Recall 0,053 dù AP 0,696) (§7). Trên **Iranian**, `Status` (hạng 1 MDI, SHAP [@lundberg2017shap]) và `Complains` (hạng 1 hoán vị; `Charge Amount`, `Tariff Plan` ngoài top-5) (§9) tách lớp mạnh nên `KNN`, `SVM_RBF`, `RF` đều vượt 0,91 AP (rủi ro thời gian ở mục 7.2).
- **Cơ sở chọn RF.** Theo hạng AP (IBM/Orange/Iranian), **RF là mô hình duy nhất luôn top-3 (3/1/3) và không thua có ý nghĩa đối thủ nào về AP lẫn ROC-AUC trên cả 3 bộ**, trong khi mọi đối thủ đều kém RF có ý nghĩa về AP trên ít nhất một bộ (`LogReg` 1/6/5, `SVM_Linear` 2/5/6 kém ở Orange, Iranian; `SVM_RBF` 4/3/2 kém ở Orange; `KNN` 5/4/1 kém ở IBM, Orange; `DT` 6/2/4 kém 0,052–0,075 AP ở cả 3 bộ, `p Holm ≤ 0,015`). Cùng ECE thấp (0,025–0,044) (§3) và SHAP, RF là lựa chọn tổng quát nhất — dù riêng IBM, `LogReg` xếp hạng tương đương mà nhẹ hơn (< 0,1 MB so với 16,9 MB) (§8).

## Nguồn trích dẫn của mục

- [@ibmtelco] IBM, "Telco Customer Churn," Kaggle mirror (blastchar), accessed Dec. 3, 2026.
- [@orangetelecom] "telecom_churn.csv" (Orange Telecom churn data set), *mlcourse.ai*, accessed Dec. 3, 2026.
- [@uci563iranian] "Iranian Churn," UCI Machine Learning Repository, dataset 563, 2020.
- [@nadeau2003inference] C. Nadeau and Y. Bengio, *Machine Learning*, vol. 52, no. 3, pp. 239–281, 2003.
- [@holm1979simple] S. Holm, *Scand. J. Stat.*, vol. 6, no. 2, pp. 65–70, 1979.
- [@saito2015precision] T. Saito and M. Rehmsmeier, *PLOS ONE*, vol. 10, no. 3, e0118432, 2015.
- [@breiman1984cart] L. Breiman *et al.*, *Classification and Regression Trees*. Wadsworth, 1984.
- [@breiman2001rf] L. Breiman, *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.
- [@cover1967knn] T. M. Cover and P. E. Hart, *IEEE Trans. Inf. Theory*, vol. 13, no. 1, pp. 21–27, 1967.
- [@lundberg2017shap] S. M. Lundberg and S.-I. Lee, in *NeurIPS*, 2017.
