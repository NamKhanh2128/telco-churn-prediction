# 4.3. Các mô hình so sánh: Decision Tree, KNN và SVM

> Phụ trách: Mai Thùy Linh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Rừng ngẫu nhiên (Random Forest, RF) được đối chiếu với cây quyết định (Decision Tree, DT), k láng giềng gần nhất (k-Nearest Neighbors, KNN), máy vectơ hỗ trợ (Support Vector Machine, SVM: `SVM_Linear`, `SVM_RBF`), cùng `Dummy` và hồi quy logistic (`LogReg`) trên scikit-learn 1.8.0 [@pedregosa2011scikit] theo chung pipeline chống rò rỉ dữ liệu (data leakage) ở mục 4.1.

## 4.3.1. Cây quyết định (Decision Tree, DT)

DT (CART [@breiman1984cart]) chia nhị phân tham lam $x_j \le s$ giảm mạnh nhất độ hỗn tạp (impurity) theo Gini hoặc entropy (mục 4.2.1; DT tinh chỉnh cả `criterion`). Do cây đơn phương sai cao [@breiman1996bagging], dễ quá khớp (overfitting), nhóm tinh chỉnh tỉa trước (`max_depth`, `min_samples_split`, `min_samples_leaf`) và tỉa sau `ccp_alpha` ($\alpha$) cực tiểu $R(T)+\alpha|\tilde{T}|$. DT dùng `class_weight="balanced"` ($n/(2n_k)$) không hiệu chỉnh xác suất (calibration), đẩy xác suất test IBM lên 0,415 so với tỉ lệ rời mạng (churn) 0,265 (§8), và không cần chuẩn hóa (`scale_numeric=False`, mục 4.1.3).

## 4.3.2. Thuật toán k láng giềng gần nhất (k-Nearest Neighbors, KNN)

KNN [@cover1967knn] ước lượng xác suất churn bằng tỉ lệ phiếu của $k$ điểm train gần nhất theo khoảng cách Euclid/Manhattan, trọng số `uniform` hoặc `distance` ($1/d$). Mô hình bắt buộc chuẩn hóa `StandardScaler` trên train (`scale_numeric=True`, mục 4.1.3) để biến biên độ lớn (`MonthlyCharges`, `Seconds of Use`) không lấn át cột 0/1; ở chiều cao sau one-hot (IBM 35, Orange 69 cột), khoảng cách kém phân biệt dần [@beyer1999nearest]. Không có `class_weight` và hiệu chỉnh, điểm KNN trên tập ít churn (Orange 14,5%) hiếm vượt ngưỡng quyết định (decision threshold) 0,5.

## 4.3.3. Máy vectơ hỗ trợ (Support Vector Machine, SVM)

SVM [@cortes1995svm] cực đại hóa lề (margin) với biến bù lề mềm $\xi_i \ge 0$ và `class_weight="balanced"` ($C_y = C\cdot n/(2n_y)$):

$$\min_{w,\,b,\,\xi}\ \frac{1}{2}\|w\|^2 + \sum_{i=1}^{n} C_{y_i}\,\xi_i \quad \text{sao cho} \quad y_i\big(w^\top \phi(x_i) + b\big) \ge 1 - \xi_i,\ \ \xi_i \ge 0.$$

`SVM_Linear` (`LinearSVC`, `loss="squared_hinge"`) và `SVM_RBF` (`SVC`, nhân $K(x,x')=\exp(-\gamma\|x-x'\|^2)$ [@keerthi2003asymptotic]) bắt buộc qua `StandardScaler`, đồng thời bọc `CalibratedClassifierCV(method="sigmoid", cv=5)` (như `LogReg`) để hiệu chỉnh Platt [@platt1999] trên train (Iranian dùng `DuplicateGroupKFold`, mục 4.2.6), kéo xác suất trung bình test IBM về 0,270 (§8).

## 4.3.4. Cấu hình và siêu tham số tối ưu

Các mô hình (trừ `Dummy`) tinh chỉnh trên train seed 42 bằng `RandomizedSearchCV` [@bergstra2012random] (tối đa 30 tổ hợp, 5-fold `StratifiedKFold`, Iranian dùng `StratifiedGroupKFold`) theo diện tích dưới đường PR (Average Precision, AP); `SVM_Linear` chỉ tìm `C` (Bảng 4.6). IBM chọn ranh giới mượt (`d=5`, `k=51`, `gamma=0,001`), còn Orange và Iranian chọn DT sâu (`d=15`) và `gamma=scale`; mút lưới (†) và mẫu 30/960 của DT là giới hạn ngân sách tìm kiếm cố định.

**Bảng 4.6.** Cấu hình (scale/cân bằng/xác suất), lưới tìm kiếm (thử/tổng) và tham số chọn trên train seed 42 (`models/tuned_params.json`, tag `v1.0-results`; `Dummy` đoán lớp đa số; `DT` chọn `ccp_alpha=0`; † là biên lưới).

| Mô hình | Cấu hình | Lưới tìm kiếm (thử/tổng) | IBM | Orange | Iranian |
|---|---|---|---|---|---|
| `DT` | Không/`bal`/lá | `d` 3–15,None; `s` 2–20; `l` 1–20; gini/ent; `ccp` 0–0,01 (30/960) | gini, d=5, s=10, l=5 | ent, d=15, s=20, l=10 | ent, d=15, s=20, l=10 |
| `KNN` | Có/không/phiếu | `k` 3–51; unif/dist; eucl/manh (30/32) | k=51†, unif, manh | k=51†, dist, manh | k=11, dist, manh |
| `SVM_Lin` | Có/`bal`/Platt | `C` $\in$ {0,001..50} (6/6) | C=0,1 | C=0,01 | C=50† |
| `SVM_RBF` | Có/`bal`/Platt | `C` 0,1–50; $\gamma$ scale, 0,001–0,1 (30/36) | C=5, $\gamma$=0,001† | C=1, $\gamma$=scale | C=50†, $\gamma$=scale |
| `LogReg` | Có/`bal`/Platt | `C` $\in$ {0,01; 0,1; 1; 5; 10} (5/5) | C=5,0 | C=0,1 | C=10,0† |

## Nguồn trích dẫn của mục

- [@pedregosa2011scikit] F. Pedregosa *et al.*, *JMLR*, vol. 12, pp. 2825–2830, 2011.
- [@breiman1984cart] L. Breiman *et al.*, *Classification and Regression Trees*. Wadsworth, 1984.
- [@breiman1996bagging] L. Breiman, *Machine Learning*, vol. 24, no. 2, pp. 123–140, 1996.
- [@cover1967knn] T. Cover and P. Hart, *IEEE Trans. Inf. Theory*, vol. 13, no. 1, pp. 21–27, 1967.
- [@beyer1999nearest] K. Beyer *et al.*, in *ICDT'99*, Springer, 1999, pp. 217–235.
- [@cortes1995svm] C. Cortes and V. Vapnik, *Machine Learning*, vol. 20, no. 3, pp. 273–297, 1995.
- [@keerthi2003asymptotic] S. S. Keerthi and C.-J. Lin, *Neural Computation*, vol. 15, no. 7, pp. 1667–1689, 2003.
- [@platt1999] J. C. Platt, in *Advances in Large Margin Classifiers*, MIT Press, 2000, pp. 61–74.
- [@bergstra2012random] J. Bergstra and Y. Bengio, *JMLR*, vol. 13, pp. 281–305, 2012.
