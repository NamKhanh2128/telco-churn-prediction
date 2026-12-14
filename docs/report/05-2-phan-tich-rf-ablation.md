# 5.2. Phân tích Random Forest và ablation

> Phụ trách: Nguyễn Đức Nam Khánh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Mục này phân tích sâu rừng ngẫu nhiên (Random Forest, RF), phương pháp chính của đề tài: cấu hình sau tinh
chỉnh, vị trí so với các mô hình khác, độ tin cậy của đánh giá, các đặc trưng mà mô hình dựa vào, ablation
và hiệu chỉnh xác suất (calibration) của mô hình triển khai. IBM Telco là bộ dữ liệu chính; Orange và Iranian
dùng để kiểm tra kết luận có lặp lại hay không (quyết định D1 của nhóm). Khả năng xếp hạng khách được đo bằng
diện tích dưới đường PR (Average Precision, AP) và ROC-AUC, hai độ đo không phụ thuộc ngưỡng (mục 4.4.2).
Số liệu lấy từ `reports/results_snapshot.md` của tag `v1.0-results`. Các số không có trong file này, gồm
đường cong kiểm định, độ quan trọng của từng đặc trưng và điểm của từng khách ở mục 5.2.5, lấy từ
`results/rf_analysis/` của cùng lượt chạy (`src/rf_analysis.py`); thống kê mô tả tính trên toàn bộ dữ liệu
gốc (`data/raw/`, chương 3).

## 5.2.1. Cấu hình sau khi tinh chỉnh

**Bảng 5.4.** Siêu tham số của RF chọn trên tập train của lần chia seed 42 bằng `RandomizedSearchCV`: 30
trong 216 tổ hợp của lưới, kiểm định chéo 5 fold (5-fold cross-validation, CV), tiêu chí AP (không dùng
ngưỡng); `class_weight="balanced_subsample"` cố định (`models/tuned_params.json`)

| | IBM | Iranian | Orange |
|---|---|---|---|
| `n_estimators` | 500 | 200 | 500 |
| `max_depth` | 10 | `None` | `None` |
| `min_samples_split` | 5 | 2 | 5 |
| `min_samples_leaf` | 5 | 1 | 2 |
| `max_features` | `log2` | `log2` | `sqrt` |
| Số khách train | 4.929 | 2.244 | 2.333 |
| Cách chia fold | `StratifiedKFold` | `StratifiedGroupKFold` | `StratifiedKFold` |

Lưới tìm kiếm được mô tả ở Bảng 4.3 (mục 4.2.5). Iranian dùng fold chia theo nhóm (group-aware split) để các
dòng trùng không nằm ở cả hai phía của một fold (mục 4.1.2). IBM chọn cây giới hạn độ sâu và lá lớn; Iranian
và Orange chọn cây không giới hạn độ sâu (`None`).

Đường cong kiểm định (validation curve; Hình 4.2 với IBM; hai bộ còn lại ở `validation_curve_iranian.png` và
`validation_curve_orange.png` trong `figures/rf/`) đổi một tham số, giữ các tham số khác như
Bảng 5.4, và đo AP bằng CV 5 fold trên train. Thêm cây không làm AP giảm ở bộ nào: trên IBM, AP
tăng từ 0,656 (50 cây) lên 0,662 (200 cây) và 0,663 (500 cây), đúng với lý thuyết rằng thêm cây không làm
rừng quá khớp [@breiman2001rf]. Việc `n_estimators=500` chạm biên lưới (mục 5.1) vì vậy không đáng lo. Theo
độ sâu, AP của IBM chỉ dao động trong khoảng 0,660–0,664 từ độ sâu 8 trở lên, nhỏ hơn nhiều độ lệch chuẩn
giữa các fold (0,024), nên độ sâu 10 không phải điểm tối ưu rõ rệt. Iranian và Orange thì cần cây sâu: từ độ
sâu 8 đến không giới hạn, AP tăng từ 0,860 lên 0,891 (Iranian) và từ 0,808 lên 0,840 (Orange).
`min_samples_leaf=5` của IBM cũng chạm biên lưới; lá lớn hơn chưa được thử.

## 5.2.2. RF so với từng mô hình qua 10 lần chia

Sáu mô hình được huấn luyện lại trên 10 lần chia 70/15/15 với siêu tham số cố định. RF được so với từng đối
thủ bằng kiểm định t có hiệu chỉnh (corrected resampled t-test) [@nadeau2003inference], với p-value hiệu
chỉnh Holm [@holm1979simple] trong từng bộ dữ liệu và từng độ đo (mục 5.1.1). Bảng 5.5 tóm tắt kết luận; số
liệu chi tiết nằm ở Bảng 5.3 (IBM) và Bảng 5.13 (Orange, Iranian), thứ hạng của sáu mô hình ở Bảng 5.14.

**Bảng 5.5.** Kết quả kiểm định RF với từng đối thủ qua 10 lần chia (tập test; AP và ROC-AUC, không phụ
thuộc ngưỡng; mức ý nghĩa 0,05 sau hiệu chỉnh Holm); cột thứ hai là AP trung bình ± độ lệch chuẩn của RF
(§7)

| Bộ dữ liệu | AP của RF | RF hơn có ý nghĩa về AP | RF hơn có ý nghĩa về ROC-AUC | Không khác biệt có ý nghĩa |
|---|---:|---|---|---|
| IBM | 0,666 ± 0,020 | DT, KNN | DT, KNN | LogReg, `SVM_Linear`, `SVM_RBF` (cả hai độ đo) |
| Orange | 0,835 ± 0,047 | Cả năm đối thủ | KNN, LogReg, `SVM_Linear` | DT, `SVM_RBF` (chỉ ROC-AUC) |
| Iranian | 0,912 ± 0,021 | DT, LogReg, `SVM_Linear` | DT, LogReg, `SVM_Linear` | KNN, `SVM_RBF` (cả hai độ đo) |

Không đối thủ nào hơn RF có ý nghĩa thống kê ở bộ nào, nhưng lợi thế của RF phụ thuộc vào dữ liệu. Trên
IBM, LogReg và `SVM_Linear` còn có AP trung bình nhỉnh hơn RF (0,668 và 0,667 so với 0,666; p Holm = 1).
Trên Orange, RF hơn cả năm đối thủ về AP (p Holm ≤ 0,015) nhưng về ROC-AUC chưa tách được khỏi DT và
`SVM_RBF` (p Holm = 0,572). Trên Iranian, KNN và `SVM_RBF` có AP trung bình cao hơn RF (0,927 và 0,913 so
với 0,912; p Holm = 0,244 và 0,975). p lớn không chứng minh các mô hình bằng nhau (mục 7.2). F1, độ phủ
(Recall) và kiểm định McNemar ở ngưỡng 0,5 chỉ so sánh điểm vận hành: RF dùng trọng số lớp và chưa hiệu
chỉnh, nên xác suất trung bình của nó trên tập test IBM là 0,386 so với tỉ lệ rời mạng thật 0,265 (§8), còn
LogReg và hai SVM đã được hiệu chỉnh Platt (mục 5.1).

## 5.2.3. OOB, cross-validation và tập test

**Bảng 5.6.** AP của RF theo ba cách ước lượng trên lần chia seed 42 (OOB và CV trên train, test độc lập),
AP trên tập test qua 10 lần chia, dạng trung bình ± độ lệch chuẩn (§7), và tương quan hạng Spearman ρ giữa ba
cách đo độ quan trọng đặc trưng (mục 5.2.4). AP không phụ thuộc ngưỡng (§9)

| Bộ dữ liệu | OOB | CV 5 fold | Test (seed 42) | Test (10 lần chia) | ρ(MDI, hoán vị) | ρ(MDI, SHAP) | ρ(hoán vị, SHAP) |
|---|---:|---:|---:|---:|---:|---:|---:|
| IBM | 0,662 | 0,663 ± 0,024 | 0,665 | 0,666 ± 0,020 | 0,843 | 0,959 | 0,847 |
| Iranian | 0,889 | 0,891 ± 0,038 | 0,912 | 0,912 ± 0,021 | 0,308 | 0,956 | 0,500 |
| Orange | 0,847 | 0,840 ± 0,053 | 0,768 | 0,835 ± 0,047 | 0,756 | 0,768 | 0,804 |

Ước lượng ngoài túi (out-of-bag, OOB) dự đoán mỗi dòng train bằng các cây không dùng dòng đó
[@breiman2001rf]. CV dùng lại chính các fold đã chọn siêu tham số nên lạc quan; OOB tính trên cùng tập train
nên chịu một phần sự lạc quan đó; chỉ tập test độc lập với việc tinh chỉnh (§9). Trên IBM, ba ước lượng gần
như trùng nhau (0,662; 0,663; 0,665) và khớp trung bình 10 lần chia (0,666), nên không thấy dấu hiệu lạc
quan. Trên Iranian, AP test (0,912) còn cao hơn OOB và CV. Trên Orange, AP test của seed 42 (0,768) thấp
hơn CV 0,072, nhưng trung bình 10 lần chia (0,835) khớp CV (0,840) và OOB (0,847): chênh lệch đến từ một
lần chia khó, với tập test chỉ có 500 khách, trong đó 72 khách rời mạng (§5, §7). Vì vậy nhóm kết luận về
mô hình dựa trên 10 lần chia, không dựa trên một tập test.

## 5.2.4. Ba cách đo độ quan trọng đặc trưng

Mức giảm độ hỗn tạp trung bình (mean decrease in impurity, MDI) cộng mức giảm Gini nhờ mỗi đặc trưng, tính
trên train. Độ quan trọng hoán vị (permutation importance) là mức giảm AP trên tập test khi xáo ngẫu nhiên
một cột gốc, lặp 10 lần [@breiman2001rf]. Trung bình trị tuyệt đối của giá trị SHAP (SHapley Additive
exPlanations), ký hiệu |SHAP|, được tính trên 300 khách của tập test [@lundberg2017shap]. MDI và SHAP của các
cột one-hot được cộng về biến gốc; hoán vị chỉ xáo cột gốc, nên ρ có hoán vị chỉ tính trên các cột gốc
(mục 4.2.4).

![Hình 5.2. Mười đặc trưng quan trọng nhất của RF trên IBM theo ba cách đo, lần chia seed 42: MDI (trên train), mức giảm AP trên tập test khi hoán vị cột gốc, và trung bình |SHAP| trên 300 khách của tập test.](../../figures/rf/importance_methods_ibm.png)

*Hình 5.2. Mười đặc trưng quan trọng nhất của RF trên IBM theo ba cách đo, lần chia seed 42: MDI (trên train), mức giảm AP trên tập test khi hoán vị cột gốc, và trung bình |SHAP| trên 300 khách của tập test.*

**IBM: ba cách đo đồng thuận** (ρ từ 0,843 đến 0,959). `tenure`, `Contract` và `InternetService` nằm trong
top 5 của cả ba cách đo (§9). `charges_per_tenure` = `MonthlyCharges`/(`tenure` + 1) đứng đầu theo MDI và
SHAP; xáo `tenure` phá luôn đặc trưng này, nên `tenure` đứng đầu theo hoán vị với mức giảm AP 0,167, gấp hơn
3 lần `Contract` (0,049; Hình 5.2). Thứ tự này khớp với thống kê mô tả trên 7.043 khách (mục 3.3.2): tỉ lệ
rời mạng là 47,4% ở khách dùng tối đa 12 tháng so với 9,5% ở khách dùng trên 48 tháng, 42,7% với hợp đồng
theo tháng so với 2,8% với hợp đồng hai năm, và 41,9% với cáp quang so với 19,0% với DSL.

![Hình 5.3. Mười đặc trưng quan trọng nhất của RF trên Iranian theo ba cách đo, lần chia seed 42 (cách đo như Hình 5.2).](../../figures/rf/importance_methods_iranian.png)

*Hình 5.3. Mười đặc trưng quan trọng nhất của RF trên Iranian theo ba cách đo, lần chia seed 42 (cách đo như Hình 5.2).*

**Iranian: ba cách đo lệch nhau** (ρ(MDI, hoán vị) = 0,308). `Complains` đứng đầu theo hoán vị, `Status`
đứng đầu theo MDI và SHAP, còn theo MDI thì `Complains` chỉ đứng thứ năm (Hình 5.3). Hai cơ chế giải thích độ
lệch này [@scikitlearn2026permutation]: MDI thiên về biến liên tục nhiều giá trị hơn biến nhị phân như
`Complains`; và khi hai biến tương quan mạnh, xáo một biến thì rừng vẫn dùng được biến kia, nên hoán vị đánh
giá thấp cả hai. Các biến sử dụng của Iranian tương quan rất mạnh (hệ số Pearson r = 0,946 giữa
`Seconds of Use` và `Frequency of use`, 0,925 giữa `Customer Value` và `Frequency of SMS`; mục 3.5.1);
`Customer Value` đứng thứ tư theo MDI nhưng cuối cùng theo hoán vị (−0,014). `Charge Amount` (mức phí) và
`Tariff Plan` (gói cước) đứng thứ 12 và 13 trên 13 đặc trưng theo cả MDI lẫn SHAP, dù tỉ lệ rời mạng là
23,8% ở mức phí thấp nhất so với 0% từ mức 5 trở lên. Một giải thích khả dĩ: cả 782 khách không hoạt động
(`Status` = 2 [@uci563iranian]) đều có `Charge Amount` = 0, nên tín hiệu của mức phí phần lớn đã nằm trong
`Status`.

**Orange: `State` được MDI và SHAP xếp cao.** `Customer service calls`, `International plan`,
`Total day charge` và `Total day minutes` nằm trong top 5 của cả ba cách đo (§9). `State` (51 giá trị,
thành 50 cột one-hot, mục 4.1.3) đứng thứ năm theo MDI và SHAP, nhưng xáo cột này chỉ làm AP test giảm 0,001
(hạng 15 trên 19). MDI tính trên train, nơi cây của Orange khớp hoàn toàn (AP 1,000 ở độ sâu không giới hạn),
nên có thể cao cho đặc trưng không giúp dự đoán trên dữ liệu mới [@scikitlearn2026permutation; @strobl2007bias];
cộng MDI hay |SHAP| của 50 cột còn dồn nhiều đóng góp nhỏ thành một số lớn. Nhóm vì vậy không kết luận rằng
bang cư trú ảnh hưởng tới việc rời mạng.

Không cách đo nào đủ một mình; đặc trưng được cả ba cách đo xếp cao mới là kết luận vững. Cả ba chỉ cho biết
mô hình dựa vào đâu, không cho biết nguyên nhân rời mạng (mục 7.2).

## 5.2.5. Giải thích từng khách hàng bằng SHAP

SHAP phân rã điểm của một khách thành đóng góp của từng đặc trưng [@lundberg2017shap]; với mô hình cây,
TreeSHAP tính chính xác các giá trị này [@lundberg2020trees]. `src/rf_analysis.py` tự chọn ba khách trên tập
test ở ngưỡng 0,5: khách rời mạng có điểm cao nhất (TP), khách rời mạng có điểm thấp nhất (FN) và khách ở
lại có điểm cao nhất (FP). Điểm là của rừng chưa hiệu chỉnh; hàm sigmoid của bước hiệu chỉnh đơn điệu nên
không đổi thứ tự khách.

![Hình 5.4. Giải thích SHAP cho ba khách của tập test IBM (seed 42), chọn ở ngưỡng 0,5: khách rời mạng có điểm cao nhất (TP), khách rời mạng có điểm thấp nhất (FN) và khách ở lại có điểm cao nhất (FP). Thanh đỏ đẩy điểm về phía rời mạng, thanh xanh đẩy ngược lại; điểm là của rừng chưa hiệu chỉnh.](../../figures/rf/local_shap_ibm.png)

*Hình 5.4. Giải thích SHAP cho ba khách của tập test IBM (seed 42), chọn ở ngưỡng 0,5: khách rời mạng có điểm cao nhất (TP), khách rời mạng có điểm thấp nhất (FN) và khách ở lại có điểm cao nhất (FP). Thanh đỏ đẩy điểm về phía rời mạng, thanh xanh đẩy ngược lại; điểm là của rừng chưa hiệu chỉnh.*

Trên IBM, khách TP (điểm 0,942) mới dùng 1 tháng nên `charges_per_tenure` cao (47,7), dùng cáp quang, hợp
đồng theo tháng, trả bằng Electronic check; cả sáu yếu tố hàng đầu trên Hình 5.4, gồm cả cờ
`is_high_risk_contract` của tổ hợp hai yếu tố cuối (Bảng 4.2), đều đẩy điểm lên. Khách FP (0,935) có hồ sơ
gần như giống hệt (2 tháng, cáp quang, hợp đồng theo tháng, Electronic check) nhưng ở lại; mô hình gần như
không phân biệt được hai khách này. Khách FN (0,092) có hồ sơ của khách trung thành: 48 tháng, DSL, hợp đồng
một năm, dùng cả bảo mật trực tuyến lẫn hỗ trợ kỹ thuật; lý do rời mạng của khách này có thể nằm ngoài dữ
liệu.

![Hình 5.5. Giải thích SHAP cho ba khách của tập test Iranian (seed 42), chọn và tô màu như Hình 5.4.](../../figures/rf/local_shap_iranian.png)

*Hình 5.5. Giải thích SHAP cho ba khách của tập test Iranian (seed 42), chọn và tô màu như Hình 5.4.*

Trên Iranian, khách TP (1,000) có khiếu nại, không hoạt động và không có cuộc gọi nào. Khách FP (0,873) cũng
không hoạt động và không gọi, nhưng không khiếu nại và vẫn ở lại. Khách FN (0,120) đang hoạt động, không
khiếu nại và đã dùng 17 tháng. Các dự đoán mạnh nhất vì vậy dựa nhiều vào khiếu nại, trạng thái không hoạt
động và việc không có cuộc gọi. Nếu các thông tin này được ghi nhận sau khi khách đã quyết định rời, mô hình
đang dùng thông tin của tương lai; dữ liệu không có mốc thời gian để kiểm tra điều này (mục 7.2).

## 5.2.6. Ablation

**A1: bỏ `TotalCharges` (§3).** Khi giữ cột này, AP của RF trên tập test seed 42 là 0,668 so với 0,665 và
ROC-AUC là 0,852 so với 0,851; AP của LogReg là 0,676 so với 0,672. Sau hiệu chỉnh, điểm Brier (Brier score)
của RF là 0,134 so với 0,135, sai số hiệu chỉnh kỳ vọng (Expected Calibration Error, ECE) là 0,031 so với
0,029. Mức tăng 0,003 AP đo trên một lần chia, nhỏ hơn nhiều độ lệch chuẩn 0,020 của AP qua 10 lần chia (§7).
`TotalCharges` gần như bằng `tenure` × `MonthlyCharges` (R² = 0,999 trên 7.032 khách có giá trị;
mục 3.3.3), nên bỏ cột này không mất thông tin đáng kể và tránh phải điền 11 ô trống, đều ở khách có
`tenure` = 0.

**A2 (xử lý mất cân bằng) và A3 (chuẩn hóa)** thay đúng một yếu tố của RF đã tinh chỉnh, trên 5 lần chia
70/15/15 (seed 42–46; chia theo nhóm với Iranian).

**Bảng 5.7.** Ablation A2 và A3 của RF: trung bình qua 5 lần chia (seed 42–46). F1 (± độ lệch chuẩn), độ
phủ và độ chuẩn xác (Precision) tính cho lớp rời mạng trên tập test ở ngưỡng 0,5; ECE và AP (± độ lệch
chuẩn) trên tập test, AP trên validation, đều không phụ thuộc ngưỡng. Dòng `class_weight` cũng là mặc định
"không chuẩn hóa" của A3 (§6)

| Bộ dữ liệu | Biến thể | F1 | Độ phủ | Độ chuẩn xác | ECE | AP test | AP validation |
|---|---|---:|---:|---:|---:|---:|---:|
| IBM | `class_weight` (mặc định) | 0,642 ± 0,017 | 0,751 | 0,561 | 0,118 | 0,678 ± 0,012 | 0,652 |
| IBM | Không xử lý | 0,582 ± 0,017 | 0,509 | 0,680 | 0,027 | 0,678 ± 0,013 | 0,653 |
| IBM | SMOTE | 0,624 ± 0,016 | 0,639 | 0,610 | 0,064 | 0,663 ± 0,013 | 0,643 |
| IBM | `StandardScaler` (A3) | 0,642 ± 0,016 | 0,751 | 0,561 | 0,118 | 0,678 ± 0,012 | 0,652 |
| Orange | `class_weight` (mặc định) | 0,728 ± 0,029 | 0,628 | 0,867 | 0,092 | 0,816 ± 0,042 | 0,829 |
| Orange | Không xử lý | 0,687 ± 0,054 | 0,545 | 0,933 | 0,069 | 0,829 ± 0,044 | 0,850 |
| Orange | SMOTE | 0,749 ± 0,064 | 0,694 | 0,815 | 0,095 | 0,792 ± 0,060 | 0,796 |
| Orange | `StandardScaler` (A3) | 0,729 ± 0,031 | 0,631 | 0,864 | 0,093 | 0,816 ± 0,042 | 0,829 |
| Iranian | `class_weight` (mặc định) | 0,827 ± 0,026 | 0,808 | 0,849 | 0,041 | 0,882 ± 0,023 | 0,928 |
| Iranian | Không xử lý | 0,835 ± 0,022 | 0,819 | 0,853 | 0,033 | 0,925 ± 0,023 | 0,947 |
| Iranian | SMOTE | 0,856 ± 0,026 | 0,886 | 0,829 | 0,043 | 0,898 ± 0,027 | 0,932 |
| Iranian | `StandardScaler` (A3) | 0,829 ± 0,026 | 0,822 | 0,838 | 0,041 | 0,881 ± 0,023 | 0,928 |

**A2.** Theo AP trung bình trên validation, tiêu chí dùng để ra quyết định thiết kế, không xử lý mất cân bằng
không kém hai phương án còn lại ở bộ nào: gần như ngang `class_weight` trên IBM (0,653 so với 0,652), cao hơn
trên Orange (0,850 so với 0,829) và trên Iranian (0,947 so với 0,928). Tập test cho cùng chiều: như nhau trên
IBM (0,678), 0,829 so với 0,816 trên Orange, 0,925 so với 0,882 trên Iranian. Thí nghiệm chỉ có 5 seed và
không có kiểm định thống kê, nên chỉ chênh lệch trên Iranian là rõ: không xử lý có AP cao hơn `class_weight`
ở cả 5 seed, trên cả validation lẫn test. Trên IBM và Orange, chiều chênh lệch đổi theo seed (trên tập test,
không xử lý cao hơn ở 3 trong 5 seed) và mức chênh nhỏ hơn độ lệch chuẩn giữa các seed. Như vậy
`class_weight` không giúp RF xếp hạng tốt hơn; trên IBM, nó chỉ dời điểm vận hành ở ngưỡng 0,5 (độ phủ 0,751
so với 0,509) và làm xác suất lệch hơn (ECE 0,118 so với 0,027).

SMOTE (Synthetic Minority Over-sampling Technique) [@chawla2002smote], chỉ sinh mẫu trên train trong
pipeline (mục 4.1.3), có AP trung bình thấp hơn không xử lý ở cả ba bộ, trên cả validation lẫn test; trên tập
test, SMOTE thấp hơn ở cả 5 seed với IBM và Orange, ở 4 trong 5 seed với Iranian. F1 cao của SMOTE trên
Orange và Iranian (0,749 và 0,856) chỉ phản ánh điểm vận hành. SMOTE ở đây chạy sau bước mã hóa one-hot, nên
nó nội suy cả các cột 0/1 thành giá trị lẻ, tức những khách không thể có thật; đây có thể là một phần lý do AP
giảm. Biến thể SMOTE-NC xử lý riêng biến phân loại [@chawla2002smote] nhưng chưa được thử.

Giao thức chính vẫn dùng `class_weight="balanced_subsample"`, và mọi số liệu ở mục 5.1, 5.3 và 5.4 dựa trên
lựa chọn này. Trên IBM, hệ quả không đáng kể: AP như nhau, còn độ lệch xác suất được bước hiệu chỉnh sửa
(mục 5.2.7). Trên Iranian, và có thể cả Orange, AP của RF trong các so sánh bị đánh giá thấp. Đây là một hạn
chế của đề tài: trọng số lớp được cố định chứ không tinh chỉnh, và nhóm chưa kiểm tra RF không dùng trọng số
lớp có vượt KNN và `SVM_RBF` trên Iranian hay không; phiên bản sau nên đưa `class_weight` vào lưới tinh chỉnh.
Ablation dùng 5 seed (42–46), còn Bảng 5.5 dùng 10 seed khác, chỉ chung seed 42 (mục 5.1.1), nên AP mặc định
của Iranian ở đây (0,882) thấp hơn ở Bảng 5.5 (0,912); chỉ nên so các biến thể trong cùng một thí nghiệm.

**A3.** `StandardScaler` gần như không đổi kết quả của RF: F1 thay đổi tối đa 0,0012 và AP tối đa 0,0004,
nhỏ hơn độ lệch chuẩn giữa các seed hơn 10 lần (§6). Thay đổi lớn nhất là độ phủ trên Iranian (0,822 so với
0,808), tương đương khoảng 1 khách trong 71–73 khách rời mạng của mỗi tập test. Cây chỉ so sánh giá trị
với ngưỡng, nên về lý thuyết phép biến đổi tuyến tính đồng biến như chuẩn hóa không đổi cách các phép chia
tách dữ liệu; phần lệch nhỏ còn lại có thể do sai số làm tròn số thực, nhưng nhóm chưa kiểm chứng.

**A4** (ngưỡng 0,5 so với ngưỡng theo chi phí) được phân tích ở mục 5.3.2.

## 5.2.7. Hiệu chỉnh xác suất của mô hình triển khai

**Bảng 5.8.** Hiệu chỉnh xác suất của RF trên IBM, lần chia seed 42 (không dùng ngưỡng): AP, Brier, ECE và
xác suất dự đoán trung bình trên tập test (tỉ lệ rời mạng thật 0,265); AP và Brier trên validation, dùng để
chọn phương án; kích thước tệp mô hình, không nén (nén) (§8)

| Mô hình | AP | Brier | ECE | Xác suất trung bình | AP (val.) | Brier (val.) | Kích thước, MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF chưa hiệu chỉnh | 0,665 | 0,152 | 0,121 | 0,386 | 0,628 | 0,155 | 17,0 (6,7) |
| RF + sigmoid, `ensemble=True` | 0,663 | 0,135 | 0,028 | 0,269 | 0,628 | 0,138 | 73,9 (28,6) |
| RF + sigmoid, `ensemble=False` (triển khai) | 0,665 | 0,135 | 0,029 | 0,272 | 0,628 | 0,138 | 16,9 (6,6) |
| RF + isotonic, `ensemble=True` | 0,661 | 0,134 | 0,026 | 0,268 | 0,628 | 0,139 | 73,9 (28,6) |
| LogReg (tham chiếu) | 0,672 | 0,133 | 0,016 | 0,270 | 0,639 | 0,139 | < 0,1 (< 0,1) |

Rừng chưa hiệu chỉnh dự đoán xác suất rời mạng trung bình 0,386 trên tập test IBM, trong khi tỉ lệ thật là
0,265; ECE, tính trên 10 khoảng xác suất, là 0,121. Trên biểu đồ độ tin cậy (reliability diagram, Hình 4.3),
mọi điểm của rừng này đều nằm dưới đường chéo, tức xác suất dự đoán cao hơn tỉ lệ rời mạng thực tế. Phần lớn
độ lệch đến từ trọng số lớp: trong ablation, ECE trung bình là 0,118 khi dùng `class_weight` và chỉ còn 0,027
khi bỏ nó (Bảng 5.7). Phần còn lại phù hợp với nhận xét rằng bagging và RF khó đưa dự đoán về sát 0 và 1
[@niculescu2005predicting]. Platt scaling (mục 4.2.6) đưa ECE về 0,029, Brier từ 0,152 về 0,135 và xác suất
trung bình về 0,272, trong khi AP (0,665) và ROC-AUC (0,851) giữ nguyên (§8).

Mô hình triển khai dùng `CalibratedClassifierCV` với `ensemble=False`: dự đoán ngoài fold của CV 5 fold trên
cả 4.929 dòng train được dùng để khớp một hàm sigmoid, rồi rừng được huấn luyện lại trên toàn bộ train.
Phương án `ensemble=True` giữ năm cặp rừng và hàm hiệu chỉnh. Trên validation, hai phương án chênh nhau dưới
0,001 cả về AP lẫn Brier, nhưng tệp của `ensemble=False` nhỏ hơn khoảng 4,4 lần (16,9 MB so với 73,9 MB; khi
nén: 6,6 MB so với 28,6 MB). Isotonic có ECE và Brier trên test thấp nhất trong ba phương án hiệu chỉnh (0,026
và 0,134), nhưng Brier trên validation cao nhất (0,139) và cũng cần năm rừng. Mỗi hàm isotonic chỉ được khớp
trên khoảng 986 dòng, cỡ dữ liệu mà isotonic dễ quá khớp hơn Platt scaling [@niculescu2005predicting]. Sau
hiệu chỉnh, xác suất của RF vẫn kém LogReg một chút trên tập test (Brier 0,135 so với 0,133; ECE 0,029 so
với 0,016), và AP trên validation cũng thấp hơn (0,628 so với 0,639).

Chính sách triển khai là top-k với k = 20% (quyết định D4, mục 5.3.6). Mốc cắt của top-k là phân vị của xác
suất trên validation, nên danh sách khách được liên hệ và ba mức rủi ro chỉ phụ thuộc thứ tự, mà hàm sigmoid
đồng biến không đổi thứ tự này. Hiệu chỉnh cần cho con số xác suất mà demo hiển thị (chương 6) và cho ngưỡng
theo chi phí, phương án được so sánh ở mục 5.3.

## 5.2.8. Tóm tắt

1. Trên IBM, bộ dữ liệu chính, RF không hơn LogReg: AP qua 10 lần chia ngang nhau (0,666 so với 0,668), và
   sau hiệu chỉnh, xác suất của RF vẫn kém LogReg một chút (ECE 0,029 so với 0,016). Lợi thế xếp hạng của RF
   phụ thuộc vào dữ liệu: hơn cả năm đối thủ về AP trên Orange, ngang KNN và `SVM_RBF` trên Iranian, và không
   kém có ý nghĩa mô hình nào ở cả ba bộ. RF vẫn là mô hình triển khai vì là phương pháp chính đề tài đặt ra
   và giải thích được từng khách bằng SHAP (mục 4.2.7, 5.2.5), dù API của demo chưa dùng giải thích này
   (chương 6).
2. Trên IBM, OOB, CV và test khớp nhau, và ba cách đo độ quan trọng đồng thuận (`tenure`, `Contract`,
   `InternetService`); trên Iranian và Orange, các cách đo lệch nhau.
3. `class_weight` và SMOTE không làm RF xếp hạng tốt hơn; trên Iranian, bỏ `class_weight` còn tăng AP ở cả 5
   seed. Chuẩn hóa và `TotalCharges` không ảnh hưởng đáng kể.
4. Platt scaling với một rừng (`ensemble=False`) đưa ECE từ 0,121 về 0,029, giữ nguyên AP, với tệp mô hình
   16,9 MB.

## Nguồn trích dẫn của mục

- [@breiman2001rf] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001. — https://doi.org/10.1023/A:1010933404324
- [@nadeau2003inference] C. Nadeau and Y. Bengio, "Inference for the generalization error," *Machine Learning*, vol. 52, no. 3, pp. 239–281, Sep. 2003. — https://doi.org/10.1023/A:1024068626366
- [@holm1979simple] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979. — https://www.jstor.org/stable/4615733
- [@lundberg2017shap] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 2017. — https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html
- [@scikitlearn2026permutation] scikit-learn developers, "5.2. Permutation feature importance," in *scikit-learn 1.8.0 documentation*, 2026. Accessed: Dec. 3, 2026. [Online]. Available: https://scikit-learn.org/1.8/modules/permutation_importance.html — https://scikit-learn.org/1.8/modules/permutation_importance.html
- [@uci563iranian] "Iranian Churn," UCI Machine Learning Repository, dataset ID 563, 2020, license CC BY 4.0. — https://doi.org/10.24432/C5JW3Z
- [@strobl2007bias] C. Strobl, A.-L. Boulesteix, A. Zeileis, and T. Hothorn, "Bias in random forest variable importance measures: Illustrations, sources and a solution," *BMC Bioinformatics*, vol. 8, Art. no. 25, Jan. 2007. — https://doi.org/10.1186/1471-2105-8-25
- [@lundberg2020trees] S. M. Lundberg, G. Erion, H. Chen, A. DeGrave, J. M. Prutkin, B. Nair, R. Katz, J. Himmelfarb, N. Bansal, and S.-I. Lee, "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, vol. 2, no. 1, pp. 56–67, Jan. 2020. — https://doi.org/10.1038/s42256-019-0138-9
- [@chawla2002smote] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, 2002. — https://doi.org/10.1613/jair.953
- [@niculescu2005predicting] A. Niculescu-Mizil and R. Caruana, "Predicting good probabilities with supervised learning," in *Proc. 22nd Int. Conf. Machine Learning (ICML)*, Bonn, Germany, 2005, pp. 625–632. — https://doi.org/10.1145/1102351.1102430
