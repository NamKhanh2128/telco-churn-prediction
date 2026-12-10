# 4.3. Các mô hình so sánh: Decision Tree, KNN và SVM

> Phụ trách: Mai Thùy Linh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Rừng ngẫu nhiên (Random Forest, RF) được so với ba họ mô hình mà đề tài yêu cầu: cây quyết định (Decision
Tree, DT), k láng giềng gần nhất (k-Nearest Neighbors, KNN) và máy vectơ hỗ trợ (Support Vector Machine,
SVM) với hai biến thể `SVM_Linear`, `SVM_RBF`; mô hình cơ sở là `Dummy` và hồi quy logistic (Logistic
Regression, `LogReg`). Mọi mô hình dùng scikit-learn 1.8.0 [@pedregosa2011scikit] với cùng tiền xử lý và giao
thức tinh chỉnh siêu tham số của mục 4.1; tiền xử lý chỉ khác ở việc có chuẩn hóa cột số hay không
(Bảng 4.6).

## 4.3.1. Cây quyết định (Decision Tree, DT)

DT theo thuật toán CART [@breiman1984cart] dựng cây từ gốc xuống theo kiểu tham lam (greedy): ở mỗi nút, cây
chọn phép chia nhị phân $x_j \le s$ làm độ hỗn tạp (impurity) giảm nhiều nhất, đo bằng chỉ số Gini hoặc
entropy (công thức ở mục 4.2.1). Khác RF, DT tinh chỉnh cả tiêu chí này (`criterion`). Cây không bị giới hạn dễ quá
khớp (overfitting), nên nhóm tinh chỉnh thêm các tham số tỉa trước (`max_depth`, `min_samples_split`,
`min_samples_leaf`) và tham số tỉa sau `ccp_alpha` ($\alpha$): cây con $T$ được chọn để cực tiểu
$R(T) + \alpha|\tilde{T}|$, với $R(T)$ là tổng độ hỗn tạp có trọng số của các lá và $|\tilde{T}|$ là số lá
[@breiman1984cart]. Cây đơn lẻ còn không ổn định: thay đổi nhỏ trong tập train có thể làm cây thay đổi lớn
[@breiman1996bagging]; RF giảm phương sai này bằng cách lấy trung bình nhiều cây (mục 4.2.2).

`class_weight="balanced"` gán cho mẫu lớp $k$ trọng số $n/(2n_k)$, với $n_k$ là số mẫu lớp $k$ trong $n$
mẫu train: trên IBM, nơi 26,5% khách hàng rời mạng (churn), một khách churn nặng gấp khoảng 2,8 lần một
khách ở lại. Xác suất churn của DT là tỉ lệ lớp có trọng số ở lá, không qua hiệu chỉnh xác suất
(calibration), nên bị đẩy lên: trung bình 0,415 trên tập test IBM, so với tỉ lệ churn 0,265 (§8). DT không
cần chuẩn hóa (`scale_numeric=False`), vì phép chia chỉ phụ thuộc thứ tự giá trị trong từng cột (mục 4.1.3).

## 4.3.2. Thuật toán k láng giềng gần nhất (k-Nearest Neighbors, KNN)

KNN [@cover1967knn] là phương pháp học lười (lazy learning), phi tham số: mô hình chỉ lưu tập train, và
xác suất churn của khách $x$ là tỉ lệ phiếu churn trong $k$ láng giềng gần nhất, mỗi phiếu có trọng số 1
(`weights="uniform"`) hoặc $1/d(x, x_i)$ (`weights="distance"`). $k$ (`n_neighbors`) nhỏ cho ranh giới gồ
ghề, nhạy nhiễu; $k$ lớn làm mượt ranh giới nhưng có thể xóa mờ các vùng nhỏ của lớp churn. `metric` là
khoảng cách Euclid $\sqrt{\sum_j (x_j - x'_j)^2}$ hoặc Manhattan $\sum_j |x_j - x'_j|$.

Khoảng cách cộng chênh lệch của mọi cột như nhau, nên KNN bắt buộc chuẩn hóa (`scale_numeric=True`:
`StandardScaler` học trung bình và độ lệch chuẩn chỉ trên train, mục 4.1.3); nếu không, `MonthlyCharges` của
IBM (18,25–118,75 USD) hay `Seconds of Use` của Iranian (0–17.090 giây) sẽ lấn át các cột chỉ nhận 0 hoặc 1.
Khi số chiều lớn (sau tiền xử lý, IBM có 35 cột, Orange 69 cột), khoảng cách tới láng giềng gần nhất và xa
nhất còn có xu hướng xích lại gần nhau [@beyer1999nearest]. KNN không có `class_weight` và không được hiệu
chỉnh xác suất, nên khi churn hiếm, tỉ lệ phiếu churn ít khi vượt 0,5:
trên Orange (14,5% churn), KNN ở ngưỡng quyết định (decision threshold) 0,5 có độ phủ (Recall) chỉ 0,042,
dù AP (Average Precision, PR-AUC) đạt 0,644 (§5).

## 4.3.3. Máy vectơ hỗ trợ (Support Vector Machine, SVM)

SVM [@cortes1995svm] tìm siêu phẳng phân tách hai lớp sao cho lề (margin), tức khoảng cách từ siêu phẳng tới
các điểm gần nhất, lớn nhất; bài toán lề mềm (soft margin) cho phép điểm vi phạm lề qua biến bù (slack
variable) $\xi_i$:

$$\min_{w,\,b,\,\xi}\ \frac{1}{2}\|w\|^2 + \sum_{i=1}^{n} C_{y_i}\,\xi_i \quad \text{sao cho} \quad y_i\big(w^\top \phi(x_i) + b\big) \ge 1 - \xi_i,\ \ \xi_i \ge 0.$$

`C` nhỏ ưu tiên lề rộng, tức điều chuẩn (regularization) mạnh, dễ thiếu khớp (underfitting); `C` lớn phạt
nặng điểm sai, dễ quá khớp; `class_weight="balanced"` đặt $C_y = C \cdot n/(2n_y)$ như ở DT. Siêu phẳng tìm
được chỉ phụ thuộc các điểm nằm trên lề hoặc vi phạm lề, gọi là vectơ hỗ trợ (support vector). `SVM_Linear`
là `LinearSVC` ($\phi(x) = x$) với hàm mất mát mặc định `squared_hinge`, tức phạt $\xi_i^2$ thay cho $\xi_i$.
Bài toán đối ngẫu (dual) của SVM chỉ dùng tích vô hướng $\phi(x)^\top \phi(x')$, nên có thể thay tích này
bằng một hàm nhân (kernel) $K(x, x')$ mà không cần tính $\phi$ tường minh (thủ thuật hàm nhân, kernel trick)
[@cortes1995svm]: siêu phẳng trong không gian của $\phi$ ứng với một ranh giới phi tuyến trong không gian gốc.
`SVM_RBF` là `SVC(kernel="rbf")` với hàm nhân $K(x, x') = \exp(-\gamma \|x - x'\|^2)$: `gamma` ($\gamma$)
lớn thu hẹp vùng ảnh hưởng của mỗi điểm train nên ranh giới bám sát từng điểm, $\gamma$ nhỏ làm ranh giới
mượt; mặc định `gamma="scale"` là $1/(p\,\sigma_X^2)$, với $p$ là số cột sau tiền xử lý và $\sigma_X^2$ là
phương sai của ma trận đặc trưng.
Khi $\gamma \to 0$ và $C = \tilde{C}/(2\gamma)$ với $\tilde{C}$ cố định, SVM RBF hội tụ về SVM tuyến tính
có tham số phạt $\tilde{C}$ [@keerthi2003asymptotic]. Hàm nhân và $\|w\|^2$ đều phụ thuộc thang đo, nên hai
SVM cũng được chuẩn hóa.

SVM chỉ cho điểm quyết định $f(x)$ (`decision_function`), không cho xác suất, trong khi điểm Brier, ECE và
việc chọn ngưỡng theo chi phí (mục 4.4.3 và 4.4.4) đều cần xác suất. Vì vậy hai SVM được bọc trong
`CalibratedClassifierCV` với `method="sigmoid"`, tức Platt scaling [@platt1999] như ở mục 4.2.6, với điểm $f$ là
điểm quyết định của SVM: $\hat{P}(\text{churn} \mid x) = 1/\big(1 + \exp(A f(x) + B)\big)$, với $A$, $B$
khớp bằng hợp lý cực đại trên dữ liệu mô hình chưa thấy. `LogReg` cũng được bọc như vậy
(`CALIBRATE_PROBABILITIES = True`). Tập train được chia 5 fold phân tầng (Iranian dùng `DuplicateGroupKFold`
để các dòng giống hệt nhau nằm cùng fold); với `ensemble` mặc định (`"auto"`, tức `True`), mỗi fold cho một
cặp mô hình học trên 4 phần và sigmoid học trên phần còn lại, xác suất cuối là trung bình của 5 cặp (mô hình
RF triển khai thì dùng `ensemble=False`, mục 4.2.6). Sigmoid học trên dữ liệu không đánh trọng số nên kéo xác
suất về tần suất thật: xác suất trung bình của hai SVM trên tập test IBM là 0,270, so với tỉ lệ churn
0,265 (§8).

## 4.3.4. Tóm tắt cấu hình và không gian tìm kiếm

**Bảng 4.6.** Cấu hình các mô hình (`src/compare_datasets.py` và `src/train.py`).

| Mô hình | Lớp scikit-learn | `class_weight` | Chuẩn hóa cột số | Xác suất churn |
|---|---|---|---|---|
| `DecisionTree` | `DecisionTreeClassifier` | `"balanced"` | Không | Tỉ lệ lớp có trọng số ở lá |
| `KNN` | `KNeighborsClassifier` | Không có | Có | Tỉ lệ phiếu của $k$ láng giềng |
| `SVM_Linear` | `LinearSVC` | `"balanced"` | Có | Platt, trung bình 5 cặp |
| `SVM_RBF` | `SVC(kernel="rbf")` | `"balanced"` | Có | Platt, trung bình 5 cặp |
| `LogReg` | `LogisticRegression` | `"balanced"` | Có | Platt, trung bình 5 cặp |
| `Dummy` | `DummyClassifier` | Không có | Không | Luôn bằng 0 (chiến lược `most_frequent`: mọi khách được đoán ở lại) |

Ngoài ra, `SVM_Linear` đặt `max_iter=5000`, `LogReg` đặt `max_iter=1000`; DT, hai SVM và `LogReg` đặt
`random_state=42`; `Dummy` không có lưới tìm kiếm nên không được tinh chỉnh. Ở ngưỡng 0,5, các mô hình đứng ở
những điểm vận hành (operating point) khác nhau: DT có trọng số lớp mà không hiệu chỉnh xác suất nên dự đoán
lớp churn cho nhiều khách hơn. Trên tập test IBM, độ phủ của DT là 0,825 so với 0,532–0,568 của `LogReg` và
hai SVM, đổi lại độ chuẩn xác (Precision) chỉ 0,523 so với 0,663–0,681 (§1). Vì vậy độ chuẩn xác, độ phủ và
F1 ở ngưỡng 0,5 so sánh điểm vận hành chứ không so sánh mô hình; khả năng xếp hạng được so bằng AP và ROC-AUC
ở mục 5.1.

**Bảng 4.7.** Không gian tìm kiếm siêu tham số (`RandomizedSearchCV`, tối đa 30 tổ hợp, 5-fold CV trên tập
train của lần chia seed 42, chọn theo AP).

| Mô hình | Siêu tham số | Giá trị thử | Số tổ hợp | Được thử |
|---|---|---|---:|---:|
| `DecisionTree` | `max_depth` | `[3, 5, 7, 10, 15, None]` | 960 | 30 |
| | `min_samples_split` | `[2, 5, 10, 20]` | | |
| | `min_samples_leaf` | `[1, 2, 5, 10, 20]` | | |
| | `criterion` | `["gini", "entropy"]` | | |
| | `ccp_alpha` | `[0.0, 0.001, 0.005, 0.01]` | | |
| `KNN` | `n_neighbors` | `[3, 5, 7, 11, 15, 21, 31, 51]` | 32 | 30 |
| | `weights` | `["uniform", "distance"]` | | |
| | `metric` | `["euclidean", "manhattan"]` | | |
| `SVM_Linear` | `C` | `[0.001, 0.01, 0.1, 1, 10, 50]` | 6 | 6 |
| `SVM_RBF` | `C` | `[0.1, 0.5, 1, 5, 10, 50]` | 36 | 30 |
| | `gamma` | `["scale", 0.001, 0.005, 0.01, 0.05, 0.1]` | | |
| `LogReg` | `C` | `[0.01, 0.1, 1.0, 5.0, 10.0]` | 5 | 5 |

Các lưới nằm trong `src/config.py`, riêng lưới của `LogReg` nằm trong `MODEL_PARAM_GRIDS`
(`src/compare_datasets.py`). Theo giao thức ở mục 4.1.4, `RandomizedSearchCV` thử min(`SEARCH_ITERATIONS` =
30, số tổ hợp) tổ hợp, lấy mẫu không lặp lại; fold CV là `StratifiedKFold`, riêng Iranian dùng
`StratifiedGroupKFold`. Ba lưu ý:

1. `loss` không được tìm: khi hiệu chỉnh xác suất (`CALIBRATE_PROBABILITIES = True`), `MODEL_PARAM_GRIDS` chỉ
   lấy phần `C` của `SVM_PARAM_GRID`, nên `loss` giữ mặc định `squared_hinge`.
2. Bảng 5.1 lấy từ `src/train.py`, vốn tinh chỉnh lại với cùng các lưới, trừ `C` của `SVM_Linear` chỉ thử
   `[0.01, 0.1, 1, 10]`; hai lần tinh chỉnh chọn cùng siêu tham số cho mọi mô hình trên IBM
   (`results/test_metrics.json`), nên số liệu IBM của hai nguồn trùng nhau (§1, §5).
3. DT chỉ thử 30 trên 960 tổ hợp (3,1%): cấu hình được chọn là tốt nhất trong mẫu, không chắc tối ưu trên cả
   lưới, dù với cùng ngân sách, tìm kiếm ngẫu nhiên thường hiệu quả hơn tìm kiếm lưới [@bergstra2012random].

## 4.3.5. Siêu tham số sau khi tinh chỉnh

Siêu tham số trong Bảng 4.8 được tinh chỉnh một lần trên tập train của lần chia seed 42 rồi giữ cố định cho mọi
phân tích sau, kể cả 10 lần chia ở mục 5.1 và 5.4 (§7).

**Bảng 4.8.** Siêu tham số sau khi tinh chỉnh trên tập train của lần chia seed 42 (`models/tuned_params.json` tại tag
`v1.0-results`); † là giá trị ở đầu mút lưới mà tối ưu thật có thể nằm ngoài lưới.

| Mô hình | Siêu tham số | IBM | Iranian | Orange |
|---|---|---|---|---|
| `DecisionTree` | `max_depth` | `5` | `15` | `15` |
| | `min_samples_split` | `10` | `20` | `20` |
| | `min_samples_leaf` | `5` | `10` | `10` |
| | `criterion` | `gini` | `entropy` | `entropy` |
| | `ccp_alpha` | `0.0` | `0.0` | `0.0` |
| `KNN` | `n_neighbors` | `51` † | `11` | `51` † |
| | `weights` | `uniform` | `distance` | `distance` |
| | `metric` | `manhattan` | `manhattan` | `manhattan` |
| `SVM_Linear` | `C` | `0.1` | `50` † | `0.01` |
| `SVM_RBF` | `C` | `5` | `50` † | `1` |
| | `gamma` | `0.001` † | `scale` | `scale` |
| `LogReg` | `C` | `5.0` | `10.0` † | `0.1` |

- **IBM: cấu hình mượt.** DT nông (`max_depth` = `5`), KNN lấy phiếu đều của 51 láng giềng, `SVM_RBF` chọn
  `gamma` = `0.001`, nhỏ hơn nhiều mức `"scale"` (khoảng 0,06 trên IBM), tức ranh giới gần tuyến tính (mục
  4.3.3). AP của `SVM_RBF` và `SVM_Linear` cũng gần nhau: 0,660 và 0,672 trên tập test seed 42 (§5), 0,660 và
  0,667 khi lấy trung bình 10 lần chia (§7).
- **Iranian và Orange: DT và `SVM_RBF` linh hoạt hơn.** DT sâu hơn (`max_depth` = `15`), `SVM_RBF` dùng
  `gamma="scale"` thay cho `0.001`; trên Iranian, KNN dùng 11 láng giềng có trọng số theo khoảng cách, hai SVM
  chọn `C` = `50` và `LogReg` chọn `C` = `10.0`, đều là mức điều chuẩn yếu nhất của lưới. AP của `SVM_RBF` vượt
  xa `SVM_Linear`: 0,938 so với 0,763 trên Iranian, 0,711 so với 0,391 trên Orange (§5); trung bình 10 lần chia
  là 0,913 so với 0,759 và 0,750 so với 0,465 (§7).
- **DT không tỉa sau** (`ccp_alpha` = `0.0` ở cả ba bộ, cũng là giá trị nhỏ nhất mà tham số này nhận được);
  `min_samples_split` luôn bằng 2 × `min_samples_leaf`, đúng mức scikit-learn tự áp dụng, nên không thêm ràng
  buộc và giá trị `20` ở đầu mút lưới không đòi mở rộng.
- **Đầu mút lưới:** với các giá trị †, mở rộng lưới có thể cho cấu hình tốt hơn; `gamma="scale"` thì không ở
  đầu mút, vì giá trị của nó (0,06–0,08 trên tập train của ba bộ) nằm giữa `0.05` và `0.1`. Lưới chưa được mở
  rộng trước khi đóng băng số liệu, một hạn chế của phép so sánh.

## Nguồn trích dẫn của mục

- [@pedregosa2011scikit] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, no. 85, pp. 2825–2830, 2011. — https://jmlr.org/papers/v12/pedregosa11a.html
- [@breiman1984cart] L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*. Belmont, CA, USA: Wadsworth International Group, 1984. — https://doi.org/10.1201/9781315139470 (bản in lại của Routledge, 2017)
- [@breiman1996bagging] L. Breiman, "Bagging predictors," *Machine Learning*, vol. 24, no. 2, pp. 123–140, Aug. 1996. — https://doi.org/10.1007/BF00058655
- [@cover1967knn] T. Cover and P. Hart, "Nearest neighbor pattern classification," *IEEE Transactions on Information Theory*, vol. 13, no. 1, pp. 21–27, Jan. 1967. — https://doi.org/10.1109/TIT.1967.1053964
- [@beyer1999nearest] K. Beyer, J. Goldstein, R. Ramakrishnan, and U. Shaft, "When is 'nearest neighbor' meaningful?" in *Database Theory — ICDT'99*, C. Beeri and P. Buneman, Eds., Lecture Notes in Computer Science, vol. 1540. Berlin, Germany: Springer, 1999, pp. 217–235. — https://doi.org/10.1007/3-540-49257-7_15
- [@cortes1995svm] C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, Sep. 1995. — https://doi.org/10.1007/BF00994018
- [@keerthi2003asymptotic] S. S. Keerthi and C.-J. Lin, "Asymptotic behaviors of support vector machines with Gaussian kernel," *Neural Computation*, vol. 15, no. 7, pp. 1667–1689, Jul. 2003. — https://doi.org/10.1162/089976603321891855
- [@platt1999] J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, A. J. Smola, P. L. Bartlett, B. Schölkopf, and D. Schuurmans, Eds. Cambridge, MA, USA: MIT Press, 2000, pp. 61–74. — https://doi.org/10.7551/mitpress/1113.003.0008 (MIT Press đăng chương này với tên "Probabilities for SV Machines")
- [@bergstra2012random] J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," *Journal of Machine Learning Research*, vol. 13, no. 10, pp. 281–305, 2012. — https://jmlr.org/papers/v13/bergstra12a.html
