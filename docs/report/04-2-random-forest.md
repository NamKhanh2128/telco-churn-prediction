# 4.2. Rừng ngẫu nhiên (Random Forest): phương pháp chính

> Phụ trách: Nguyễn Đức Nam Khánh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Rừng ngẫu nhiên (Random Forest, RF) là phương pháp chính của đề tài. Mục này trình bày cơ sở lý thuyết của RF
(4.2.1 đến 4.2.4), không gian tìm kiếm và giá trị siêu tham số đã chọn (4.2.5), cách hiệu chỉnh xác suất
(calibration) cho mô hình triển khai (4.2.6), rồi lý do chọn RF cùng giới hạn của lựa chọn đó (4.2.7). Mọi mô
hình dùng scikit-learn 1.8.0 [@pedregosa2011scikit]. Kết quả phân tích chi tiết ở mục 5.2.

## 4.2.1. Từ cây quyết định đến rừng ngẫu nhiên

Cây quyết định (Decision Tree, DT) theo CART [@breiman1984cart] chia dữ liệu bằng các câu hỏi nhị phân dạng
$x_j \le s$. Tại mỗi nút $t$, cây chọn đặc trưng $j$ và ngưỡng $s$ làm độ hỗn tạp (impurity) $I$ giảm nhiều
nhất:

$$\Delta I(t) = I(t) - \frac{n_L}{n_t}\, I(t_L) - \frac{n_R}{n_t}\, I(t_R),$$

với $t_L$, $t_R$ là hai nút con và $n_t$, $n_L$, $n_R$ là số mẫu (có trọng số) ở mỗi nút. Hai thước đo độ hỗn
tạp phổ biến là chỉ số Gini [@breiman1984cart] và entropy [@quinlan1986induction]:

$$G(t) = 1 - \sum_k p_k(t)^2, \qquad H(t) = -\sum_k p_k(t)\,\log_2 p_k(t),$$

với $p_k(t)$ là tỉ lệ lớp $k$ tại nút $t$. RF của nhóm dùng Gini, mặc định của scikit-learn
[@scikitlearn2025rf], và không tinh chỉnh tiêu chí này; DT tinh chỉnh cả hai (mục 4.3). Một cây sâu khớp rất sát tập train
nhưng có phương sai cao: đổi một phần nhỏ dữ liệu là cấu trúc cây có thể thay đổi mạnh.

RF [@breiman2001rf] giảm phương sai đó bằng cách lấy trung bình nhiều cây khác nhau. Các cây khác nhau nhờ hai
nguồn ngẫu nhiên:

1. **Bagging** [@breiman1996bagging]: mỗi cây học trên một mẫu bootstrap, tức $n$ dòng rút có hoàn lại từ $n$
   dòng train (`bootstrap=True`, `max_samples=None`).
2. **Chọn ngẫu nhiên đặc trưng tại từng nút:** mỗi lần chia, cây chỉ xét một tập con ngẫu nhiên gồm
   `max_features` cột. Phương pháp không gian con ngẫu nhiên (random subspace) của Ho chọn tập con đặc trưng
   một lần cho cả cây [@ho1998random]; Breiman chọn lại ở từng nút [@breiman2001rf], và scikit-learn làm theo
   cách này [@scikitlearn2025ensembles]. Với `max_features="sqrt"` hoặc `"log2"`, số cột được xét là phần
   nguyên của $\sqrt{d}$ hoặc $\log_2 d$, với $d$ là số cột sau mã hóa (Bảng 4.1). IBM ($d$ = 35) xét 5 cột với
   cả hai lựa chọn; Iranian ($d$ = 13) xét 3 cột; Orange ($d$ = 69) xét 8 cột với `sqrt` hoặc 6 cột với `log2`.

Mỗi cây ước lượng xác suất churn của một khách bằng tỉ lệ (có trọng số) của lớp churn trong lá chứa khách đó
[@scikitlearn2025rf]. Scikit-learn lấy trung bình xác suất của các cây, thay vì cho mỗi cây bỏ một phiếu như
bài báo gốc [@scikitlearn2025ensembles]. Kết quả là một điểm rủi ro trong đoạn [0, 1]. Trong các bảng so sánh
mô hình, nhãn dự đoán (churn hay không) lấy theo ngưỡng quyết định (decision threshold) 0,5; mô hình triển khai
so xác suất đã hiệu chỉnh với hai mốc cắt của chính sách top-k, chọn trên validation (mục 4.1.4).

## 4.2.2. Vì sao lấy trung bình lại giảm phương sai

Giả sử $B$ cây có cùng phân phối, mỗi cây có phương sai $\sigma^2$ và hai cây bất kỳ có hệ số tương quan
$\rho > 0$. Phương sai của trung bình là [@hastie2009elements]

$$\mathrm{Var}\left(\frac{1}{B}\sum_{b=1}^{B} T_b(x)\right) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2 .$$

Tăng số cây $B$ làm số hạng thứ hai tiến về 0, còn số hạng thứ nhất giữ nguyên. Muốn giảm thêm thì phải giảm
tương quan $\rho$ giữa các cây, và đó là vai trò của bước chọn ngẫu nhiên đặc trưng: `max_features` càng nhỏ
thì các cây càng khác nhau, đổi lại từng cây có thể yếu hơn. Breiman chứng minh rằng khi số cây tăng, sai số
tổng quát hóa của rừng hội tụ về một giới hạn, nên thêm cây không làm rừng quá khớp (overfitting)
[@breiman2001rf]; thêm cây chỉ tốn thời gian và bộ nhớ. Bản thân giới hạn đó vẫn có thể quá khớp nếu từng cây
quá sâu [@hastie2009elements], nên độ sâu và kích thước lá được tinh chỉnh (mục 4.2.5).

## 4.2.3. Ước lượng ngoài túi (out-of-bag, OOB)

Một dòng không được chọn vào một mẫu bootstrap với xác suất $(1 - 1/n)^n$, tiến về $e^{-1}$ ≈ 0,368 khi $n$
lớn. Như vậy mỗi dòng nằm ngoài mẫu của khoảng một phần ba số cây [@breiman2001rf]; với 500 cây là khoảng 184
cây. Dự đoán một dòng chỉ bằng các cây chưa thấy nó cho ước lượng OOB, gần như một lần cross-validation mà
không phải huấn luyện thêm. Nhóm tính OOB (`oob_score=True`, `src/rf_analysis.py`) để đối chiếu với AP (Average
Precision, PR-AUC; mục 4.4) của cross-validation và của tập test. Trên IBM, ba con số là 0,662 (OOB),
0,663 ± 0,024 (cross-validation 5 fold) và 0,665 (test) (§9). OOB và cross-validation đều tính trên các dòng
train đã dùng để chọn siêu tham số nên có thể hơi lạc quan; chỉ tập test độc lập với bước tinh chỉnh. Trên Iranian,
bản sao của một dòng có thể nằm trong mẫu bootstrap của chính cây dùng để tính OOB cho dòng đó, nên OOB không
loại được ảnh hưởng của dòng trùng như chia theo nhóm (mục 4.1.2). So sánh trên cả ba bộ dữ liệu ở mục 5.2.

## 4.2.4. Đo độ quan trọng của đặc trưng

Nhóm dùng ba cách đo; kết quả ở mục 5.2.

- **Giảm độ hỗn tạp trung bình (Mean Decrease in Impurity, MDI):** tổng mức giảm Gini nhờ một đặc trưng, lấy
  trung bình trên các cây. Cách này có sẵn sau khi huấn luyện nhưng tính trên dữ liệu train, và thiên vị đặc
  trưng có nhiều điểm chia như biến liên tục hoặc biến phân loại nhiều mức [@strobl2007bias].
- **Độ quan trọng hoán vị (permutation importance):** xáo trộn một cột rồi đo AP giảm bao nhiêu. Breiman đề
  xuất ý tưởng này trên dữ liệu OOB [@breiman2001rf]; nhóm tính trên tập test, lặp 10 lần, xáo trộn từng cột
  gốc trước khi vào pipeline. Với IBM, xáo trộn một cột gốc cũng làm đổi các đặc trưng tạo thêm tính từ cột
  đó, nên 6 đặc trưng tạo thêm (Bảng 4.2) không có điểm hoán vị riêng. Khi hai đặc trưng tương quan mạnh, cột
  còn lại bù thông tin cho cột bị xáo trộn, nên cả hai có thể bị đánh giá thấp.
- **SHAP** [@lundberg2017shap]: chia điểm dự đoán của từng khách cho các đặc trưng theo giá trị Shapley.
  TreeSHAP tính chính xác các giá trị này cho mô hình cây trong thời gian đa thức [@lundberg2020trees]. SHAP
  cho cả giải thích toàn cục lẫn giải thích từng khách; nhóm tính trên 300 dòng chọn ngẫu nhiên (seed 42) từ
  tập test.

Với MDI và SHAP, đóng góp của các cột one-hot được cộng về biến trước khi mã hóa (`src/explain.py`) để so được với
cách hoán vị trên các cột gốc. SHAP giải thích xác suất của rừng trước bước sigmoid (mục 4.2.6); sigmoid đồng biến
nên không đổi thứ tự khách. Cả ba cách chỉ cho biết mô hình dựa vào đặc trưng nào, không cho biết đặc trưng đó gây
ra việc rời mạng.

## 4.2.5. Siêu tham số

**Bảng 4.3.** Không gian tìm kiếm của RF (`RF_PARAM_GRID` trong `src/config.py`) và các tham số cố định.

| Tham số | Ý nghĩa | Giá trị |
|---|---|---|
| `n_estimators` | Số cây | 100, 200, 500 |
| `max_depth` | Độ sâu tối đa của cây | 5, 10, 15, `None` (không giới hạn) |
| `min_samples_split` | Số mẫu tối thiểu để chia một nút | 2, 5, 10 |
| `min_samples_leaf` | Số mẫu tối thiểu ở mỗi lá | 1, 2, 5 |
| `max_features` | Số cột xét ở mỗi nút | `sqrt`, `log2` |
| `class_weight` | Trọng số lớp | `balanced_subsample` (cố định) |
| `criterion`, `bootstrap` | Tiêu chí chia, lấy mẫu bootstrap | `gini`, `True` (cố định, mặc định của scikit-learn) |
| `random_state` | Seed của rừng | 42 (cố định) |

Lưới có 3 × 4 × 3 × 3 × 2 = 216 tổ hợp. `RandomizedSearchCV` thử 30 tổ hợp ngẫu nhiên, tức 13,9% lưới. Với
cùng số lần thử, tìm kiếm ngẫu nhiên thường hiệu quả hơn tìm kiếm lưới, vì thường chỉ vài siêu tham số thật sự
quan trọng [@bergstra2012random]. Mỗi tổ hợp được chấm bằng AP trung bình trên 5 fold của train (mục 4.1.4).
Bảng 4.4 cho giá trị được chọn.

**Bảng 4.4.** Siêu tham số RF được chọn cho từng bộ dữ liệu (`models/tuned_params.json` tại tag
`v1.0-results`) và AP cross-validation 5 fold trên tập train (không dùng ngưỡng) của tổ hợp được chọn, tính
trên các fold đã dùng để tinh chỉnh (§9).

| | IBM | Iranian | Orange |
|---|---|---|---|
| `n_estimators` | 500 | 200 | 500 |
| `max_depth` | 10 | `None` | `None` |
| `min_samples_split` | 5 | 2 | 5 |
| `min_samples_leaf` | 5 | 1 | 2 |
| `max_features` (số cột) | `log2` (5) | `log2` (3) | `sqrt` (8) |
| AP cross-validation | 0,663 ± 0,024 | 0,891 ± 0,038 | 0,840 ± 0,053 |

Ablation A1 (IBM giữ `TotalCharges`) tinh chỉnh lại và chọn đúng bộ tham số của IBM. Iranian và Orange chọn cây không
giới hạn độ sâu, còn IBM chọn độ sâu 10 và lá có ít nhất 5 mẫu.

Hình 4.2 cho thấy AP thay đổi theo hai tham số chính trên IBM. Mỗi đường đổi một tham số, giữ các tham số khác
ở giá trị đã chọn, và tính AP trên phần train và phần kiểm định của cùng 5 fold dùng khi tinh chỉnh
(`src/rf_analysis.py`; số liệu trong `results/rf_analysis/ibm_validation_curve.csv` của cùng lượt chạy).

![Hình 4.2. Đường cong kiểm định (validation curve) của RF trên IBM theo số cây (trái) và độ sâu tối đa (phải). Đường đỏ: AP trên phần train của các fold; đường xanh: AP cross-validation 5 fold; dải màu: ±1 độ lệch chuẩn giữa các fold; vạch đứt: giá trị đã chọn.](../../figures/rf/validation_curve_ibm.png)

*Hình 4.2. Đường cong kiểm định (validation curve) của RF trên IBM theo số cây (trái) và độ sâu tối đa (phải). Đường đỏ: AP trên phần train của các fold; đường xanh: AP cross-validation 5 fold; dải màu: ±1 độ lệch chuẩn giữa các fold; vạch đứt: giá trị đã chọn.*

- **Số cây.** AP cross-validation tăng từ 0,656 (50 cây) lên 0,662 (200 cây) rồi gần như đi ngang (0,663 với
  500 cây). Mức tăng từ 200 lên 500 cây là 0,0015, nhỏ hơn nhiều so với độ lệch chuẩn giữa các fold (khoảng
  0,024). Điều này khớp với mục 4.2.2: thêm cây không làm hại, chỉ tốn thời gian.
- **Độ sâu.** AP trên phần train tăng đều từ 0,654 (độ sâu 3) lên 0,835 (không giới hạn), còn AP
  cross-validation cao nhất khoảng 0,664 ở độ sâu 8 rồi giảm nhẹ về 0,660. Khoảng cách giữa train và
  cross-validation tăng từ 0,010 lên khoảng 0,17: cây càng sâu càng học thuộc train. Từ độ sâu 8 trở đi, AP
  cross-validation chênh nhau dưới 0,004, nhỏ hơn nhiều so với độ lệch chuẩn giữa các fold; độ sâu 10 nằm
  trong vùng phẳng này.

Trên Iranian và Orange (`figures/rf/validation_curve_iranian.png`, `figures/rf/validation_curve_orange.png`),
độ sâu quan trọng hơn nhiều: AP cross-validation tăng từ 0,735 lên 0,891 (Iranian) và từ 0,690 lên 0,840
(Orange) khi đi từ độ sâu 3 đến không giới hạn, phù hợp với việc hai bộ này chọn `max_depth=None`. Số cây đi
ngang sau khoảng 200 cây trên Iranian và 300 cây trên Orange. Không kể các giá trị đã là giới hạn của chính
tham số (`max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1`), hai giá trị được chọn nằm ở biên
lưới: `n_estimators=500` (IBM, Orange) và `min_samples_leaf=5` (IBM). Với số cây, đường cong đã phẳng nên mở
rộng lưới khó đổi kết quả; với `min_samples_leaf`, nhóm chưa thử giá trị lớn hơn 5.

**Trọng số lớp.** Với `class_weight="balanced"`, mỗi mẫu của lớp $k$ có trọng số $n/(K\,n_k)$, với $n$ là số
mẫu, $K = 2$ là số lớp và $n_k$ là số mẫu của lớp $k$; `balanced_subsample` tính lại trọng số này trên mẫu
bootstrap của từng cây [@scikitlearn2025rf]. Trên train IBM (4.929 khách, 1.308 khách rời mạng), một khách rời
mạng có trọng số khoảng 1,88 và một khách ở lại khoảng 0,68, tức nặng gấp khoảng 2,8 lần. Trọng số đi vào cả
việc chọn điểm chia lẫn xác suất ở lá. Ví dụ, một lá có 30% khách rời mạng cho xác suất có trọng số khoảng
0,54, vì 0,3 × 1,88 / (0,3 × 1,88 + 0,7 × 0,68) ≈ 0,54. Vì vậy xác suất của RF bị đẩy lên: trung bình 0,386
trên tập test IBM, trong khi tỉ lệ churn thật là 0,265 (§8).

Trọng số lớp được cố định, không tinh chỉnh. Ablation A2 (5 seed, tập test) cho thấy lựa chọn này không làm RF xếp hạng
tốt hơn (§6). Khi bỏ trọng số, AP trên IBM bằng nhau tới chữ số thứ tư (0,6775), còn trên Orange (0,829 so với
0,816) và Iranian (0,925 so với 0,882) AP cao hơn. Tác dụng chính của trọng số lớp là dời điểm vận hành ở ngưỡng
0,5: trên IBM, độ phủ (Recall) là 0,751 so với 0,509 khi bỏ trọng số, đổi lại sai số hiệu chỉnh kỳ vọng (Expected
Calibration Error, ECE; định nghĩa ở mục 4.4.3) là 0,118 so với 0,027. Mức AP mất đi trên Iranian là cái giá thật
của lựa chọn này; đưa `class_weight` vào lưới tinh chỉnh là hướng cải thiện (mục 5.2).

## 4.2.6. Hiệu chỉnh xác suất (calibration)

Một mô hình được hiệu chỉnh tốt nếu, trong các khách được dự đoán xác suất rời mạng khoảng 0,3, thật sự có
khoảng 30% rời mạng. Chọn ngưỡng theo chi phí (mục 4.4.4) và con số xác suất mà demo hiển thị cho người dùng
(chương 6) cần tính chất này, không chỉ cần thứ tự đúng. Mức rủi ro của chính sách top-k thì chỉ phụ thuộc thứ
tự, vì mốc cắt là phân vị của xác suất trên validation (mục 4.4.5).

Xác suất của RF lệch vì hai lý do. Thứ nhất, trọng số lớp đẩy xác suất lên (mục 4.2.5). Thứ hai, rừng lấy trung
bình nhiều cây nên khó cho xác suất sát 0 hoặc 1: phương sai của các cây kéo những dự đoán lẽ ra gần 0 hoặc 1 vào
phía trong [@niculescu2005predicting; @scikitlearn2025calibration].

Hai cách hiệu chỉnh phổ biến đều học một hàm đồng biến từ điểm $f$ của mô hình sang xác suất:

- **Platt scaling (sigmoid)** [@platt1999]: $\hat{p} = 1/\big(1 + \exp(A f + B)\big)$, với $A$ và $B$ khớp bằng
  hợp lý cực đại. Với RF, $f$ là xác suất của rừng. Hàm sigmoid khớp được là hàm đồng biến chặt, nên giữ nguyên
  thứ tự khách và do đó giữ ROC-AUC và AP. Hàm chỉ có 2 tham số nên ổn định khi dữ liệu không lớn.
- **Hồi quy đơn điệu (isotonic regression)** [@zadrozny2002transforming]: hàm bậc thang đồng biến bất kỳ, linh
  hoạt hơn nhưng dễ quá khớp trên dữ liệu nhỏ. Hàm bậc thang gộp nhiều khách vào cùng một mức xác suất, nên có
  thể làm ROC-AUC và AP thay đổi nhẹ [@scikitlearn2025calibration].

**Cách triển khai.** Hàm `make_deployed_model` (`src/compare_datasets.py`) bọc một bản sao (`clone`) của pipeline
RF đã tinh chỉnh trong `CalibratedClassifierCV(method="sigmoid", cv=5, ensemble=False)`. Với `ensemble=False`,
scikit-learn dùng `cross_val_predict` để lấy dự đoán ngoài fold (out-of-fold) của 5 fold trên train, khớp một hàm
sigmoid trên các dự đoán này, rồi huấn luyện lại rừng trên toàn bộ train [@scikitlearn2025calibration]. Mô hình
triển khai vì thế chỉ gồm một rừng và một hàm sigmoid. Với `ensemble=True`, cũng là lựa chọn mà giá trị mặc định
`"auto"` của scikit-learn dùng trong trường hợp này, mỗi fold cho một cặp rừng và sigmoid, xác suất cuối là trung
bình của 5 cặp, nên mô hình chứa 5 rừng. Trên Iranian, các fold hiệu chỉnh chia theo mã nhóm, để bản sao của một
dòng không nằm ở cả phần học rừng lẫn phần học sigmoid. Pipeline được `clone` trước khi bọc để mô hình lưu ra không
giữ thêm một rừng đã huấn luyện mà không dùng tới (test `test_deployed_model_does_not_keep_a_fitted_copy`).

**Chọn phương án trên validation.** `src/calibration_analysis.py` so bốn phương án cho RF trên IBM (Bảng 4.5),
bằng AP và điểm Brier (Brier score; mục 4.4.3) trên validation. Theo quy tắc trong script, phương án một rừng được
coi là ngang phương án năm rừng nếu AP trên validation chênh không quá 0,01 và Brier trên validation tăng không
quá 0,005.

**Bảng 4.5.** Các phương án hiệu chỉnh xác suất cho RF trên IBM, lần chia seed 42 (không dùng ngưỡng). AP và
Brier trên validation là hai cột dùng để chọn; Brier, ECE và xác suất trung bình đo trên tập test, nơi tỉ lệ
churn thật là 0,265. AP và Brier ghi 4 chữ số vì chênh lệch giữa các phương án nằm ở chữ số thứ tư. Dung lượng
là file mô hình khi lưu, trong ngoặc là khi nén (§8).

| Phương án | AP (validation) | Brier (validation) | Brier (test) | ECE (test) | Xác suất trung bình (test) | Dung lượng (MB) |
|---|---:|---:|---:|---:|---:|---:|
| RF chưa hiệu chỉnh | 0,6275 | 0,1549 | 0,1521 | 0,121 | 0,386 | 17,0 (6,7) |
| Sigmoid, 5 rừng (`ensemble=True`) | 0,6281 | 0,1381 | 0,1345 | 0,028 | 0,269 | 73,9 (28,6) |
| **Sigmoid, 1 rừng (`ensemble=False`), triển khai** | **0,6275** | **0,1383** | **0,1345** | **0,029** | **0,272** | **16,9 (6,6)** |
| Isotonic, 5 rừng (`ensemble=True`) | 0,6279 | 0,1390 | 0,1336 | 0,026 | 0,268 | 73,9 (28,6) |

Trên validation, phương án một rừng kém phương án năm rừng 0,0006 AP và 0,0002 Brier, nằm trong ngưỡng của quy
tắc, nhưng file nhỏ hơn khoảng 4,4 lần (16,9 MB so với 73,9 MB). Isotonic không tốt hơn trên validation (Brier
0,1390) và cũng cần năm rừng. Isotonic có Brier và ECE trên test tốt hơn một chút (0,1336 và 0,026), nhưng nhóm
không dùng các con số này để chọn, vì như vậy là chọn trên tập test. Rừng bên trong mô hình triển khai được huấn
luyện lại với cùng tham số và seed trên toàn bộ train, nên xếp hạng khách như rừng chưa hiệu chỉnh: ROC-AUC
0,851 và AP 0,665 trên test không đổi (§8). Hai phương án năm rừng lấy trung bình năm cặp rừng và hàm hiệu
chỉnh, nên thứ hạng đổi nhẹ: AP trên test là 0,663 với sigmoid và 0,661 với isotonic (§8). Ở mô hình triển
khai, hiệu chỉnh đưa Brier trên test từ 0,1521 xuống 0,1345 và ECE từ 0,121 xuống 0,029; xác suất trung bình
0,272 sát tỉ lệ churn thật 0,265.

Hình 4.3 là biểu đồ độ tin cậy (reliability diagram) trên tập test IBM. Khách được chia vào 10 khoảng xác suất
đều nhau; mỗi điểm cho xác suất dự đoán trung bình (trục hoành) và tỉ lệ rời mạng thật (trục tung) của một
khoảng. Mô hình hiệu chỉnh tốt nằm sát đường chéo.

![Hình 4.3. Biểu đồ độ tin cậy trên tập test IBM của RF chưa hiệu chỉnh, ba phương án hiệu chỉnh RF và các mô hình so sánh; 10 khoảng xác suất, đường chấm là hiệu chỉnh hoàn hảo.](../../figures/rf/reliability_ibm.png)

*Hình 4.3. Biểu đồ độ tin cậy trên tập test IBM của RF chưa hiệu chỉnh, ba phương án hiệu chỉnh RF và các mô hình so sánh; 10 khoảng xác suất, đường chấm là hiệu chỉnh hoàn hảo.*

Đường của RF chưa hiệu chỉnh nằm dưới đường chéo ở cả 10 khoảng: rừng dự đoán xác suất cao hơn tỉ lệ rời mạng
thật, khớp với xác suất trung bình 0,386 so với 0,265. Ba phương án hiệu chỉnh RF nằm sát đường chéo, gần
LogReg, KNN và hai SVM. DT, có trọng số lớp và không qua hiệu chỉnh, cũng nằm dưới đường chéo ở 9 trong 10
khoảng (mục 4.3).

## 4.2.7. Vì sao chọn Random Forest và kết quả thực tế

Trước khi có kết quả, nhóm chọn RF vì bốn lý do:

- Học được quan hệ phi tuyến và tương tác giữa các đặc trưng, ví dụ hợp đồng theo tháng *và* mới dùng vài
  tháng, mà không phải tự tạo từng tương tác.
- Ít yêu cầu tiền xử lý: không cần chuẩn hóa (mục 4.1.3) và dùng được với hỗn hợp biến số và biến phân loại đã
  mã hóa.
- Ổn định hơn một cây đơn nhờ lấy trung bình (mục 4.2.2), có sẵn ước lượng OOB (mục 4.2.3).
- Giải thích được ở mức toàn cục và từng khách (mục 4.2.4), điều người dùng nghiệp vụ cần.

So sánh qua 10 lần chia, bằng kiểm định t có hiệu chỉnh cho các lần chia lặp lại và p-value hiệu chỉnh Holm
(mục 4.4.6, 5.1), cho thấy lợi thế của RF phụ thuộc vào dữ liệu (§7):

- **IBM:** AP của RF (0,666) ngang LogReg (0,668) và `SVM_Linear` (0,667), với p Holm = 1; RF cũng không khác
  biệt có ý nghĩa với `SVM_RBF` (0,660; p Holm = 0,73). ROC-AUC cho cùng kết luận. RF chỉ hơn có ý nghĩa KNN
  (p Holm = 0,0019) và DT (p Holm < 0,001).
- **Orange:** RF (0,835) hơn có ý nghĩa cả năm mô hình còn lại về AP; đối thủ gần nhất là DT (0,760;
  p Holm = 0,015).
- **Iranian:** RF (0,912) hơn có ý nghĩa DT, LogReg và `SVM_Linear`, nhưng không khác biệt có ý nghĩa với
  `SVM_RBF` (0,913; p Holm = 0,975) và KNN (0,927; p Holm = 0,244). AP trung bình của KNN còn cao hơn RF.

Như vậy, trên ba bộ dữ liệu, RF không có AP thấp hơn có ý nghĩa so với mô hình nào và hơn rõ trên Orange. Trên
IBM, mô hình tuyến tính đơn giản xếp hạng khách tốt ngang RF. RF cũng có ba nhược điểm: xác suất cần hiệu chỉnh
(mục 4.2.6); file mô hình 16,9 MB so với dưới 0,1 MB của LogReg (§8); và khó đọc thành một bộ quy tắc như một
cây đơn. F1 và độ phủ ở ngưỡng 0,5 không dùng để so sánh mô hình, vì RF chưa hiệu chỉnh và các mô hình đã hiệu
chỉnh đứng ở những điểm vận hành khác nhau tại cùng ngưỡng (mục 5.1).

## Nguồn trích dẫn của mục

- [@pedregosa2011scikit] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, no. 85, pp. 2825–2830, 2011. — https://jmlr.org/papers/v12/pedregosa11a.html
- [@breiman1984cart] L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*. Belmont, CA, USA: Wadsworth, 1984; reprint, New York, NY, USA: Routledge, 2017, doi: 10.1201/9781315139470. — https://doi.org/10.1201/9781315139470
- [@quinlan1986induction] J. R. Quinlan, "Induction of decision trees," *Machine Learning*, vol. 1, no. 1, pp. 81–106, Mar. 1986, doi: 10.1007/BF00116251. — https://doi.org/10.1007/BF00116251
- [@scikitlearn2025rf] scikit-learn developers, "RandomForestClassifier," *scikit-learn 1.8.0 documentation*, 2025. [Online]. Available: https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.RandomForestClassifier.html (accessed Dec. 3, 2026). — https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.RandomForestClassifier.html
- [@breiman2001rf] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001, doi: 10.1023/A:1010933404324. — https://doi.org/10.1023/A:1010933404324
- [@breiman1996bagging] L. Breiman, "Bagging predictors," *Machine Learning*, vol. 24, no. 2, pp. 123–140, Aug. 1996, doi: 10.1007/BF00058655. — https://doi.org/10.1007/BF00058655
- [@ho1998random] T. K. Ho, "The random subspace method for constructing decision forests," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 20, no. 8, pp. 832–844, 1998, doi: 10.1109/34.709601. — https://doi.org/10.1109/34.709601
- [@scikitlearn2025ensembles] scikit-learn developers, "1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking," *scikit-learn 1.8.0 documentation*, 2025. [Online]. Available: https://scikit-learn.org/1.8/modules/ensemble.html (accessed Dec. 3, 2026). — https://scikit-learn.org/1.8/modules/ensemble.html
- [@hastie2009elements] T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed. New York, NY, USA: Springer, 2009, doi: 10.1007/978-0-387-84858-7. — https://doi.org/10.1007/978-0-387-84858-7
- [@strobl2007bias] C. Strobl, A.-L. Boulesteix, A. Zeileis, and T. Hothorn, "Bias in random forest variable importance measures: Illustrations, sources and a solution," *BMC Bioinformatics*, vol. 8, Art. no. 25, Jan. 2007, doi: 10.1186/1471-2105-8-25. — https://doi.org/10.1186/1471-2105-8-25
- [@lundberg2017shap] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 2017. — https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html
- [@lundberg2020trees] S. M. Lundberg, G. Erion, H. Chen, A. DeGrave, J. M. Prutkin, B. Nair, R. Katz, J. Himmelfarb, N. Bansal, and S.-I. Lee, "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, vol. 2, no. 1, pp. 56–67, Jan. 2020, doi: 10.1038/s42256-019-0138-9. — https://doi.org/10.1038/s42256-019-0138-9
- [@bergstra2012random] J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," *Journal of Machine Learning Research*, vol. 13, no. 10, pp. 281–305, 2012. — https://jmlr.org/papers/v13/bergstra12a.html
- [@niculescu2005predicting] A. Niculescu-Mizil and R. Caruana, "Predicting good probabilities with supervised learning," in *Proc. 22nd Int. Conf. Machine Learning (ICML '05)*, Bonn, Germany, 2005, pp. 625–632, doi: 10.1145/1102351.1102430. — https://doi.org/10.1145/1102351.1102430
- [@scikitlearn2025calibration] scikit-learn developers, "1.16. Probability calibration," *scikit-learn 1.8.0 documentation*, 2025. [Online]. Available: https://scikit-learn.org/1.8/modules/calibration.html (accessed Dec. 3, 2026). — https://scikit-learn.org/1.8/modules/calibration.html
- [@platt1999] J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, A. J. Smola, P. Bartlett, B. Schölkopf, and D. Schuurmans, Eds. Cambridge, MA, USA: MIT Press, 2000, pp. 61–74. — https://doi.org/10.7551/mitpress/1113.003.0008 (MIT Press đăng chương này với tên "Probabilities for SV Machines")
- [@zadrozny2002transforming] B. Zadrozny and C. Elkan, "Transforming classifier scores into accurate multiclass probability estimates," in *Proc. 8th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD '02)*, Edmonton, AB, Canada, 2002, pp. 694–699, doi: 10.1145/775047.775151. — https://doi.org/10.1145/775047.775151
