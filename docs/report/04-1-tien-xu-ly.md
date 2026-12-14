# 4.1. Tiền xử lý dữ liệu và pipeline chống rò rỉ

> Phụ trách: Nguyễn Đức Nam Khánh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Mục này mô tả đường đi của dữ liệu từ file CSV gốc đến mô hình: chia dữ liệu, các bước tiền xử lý, tinh chỉnh
siêu tham số (hyperparameter tuning), hiệu chỉnh xác suất (calibration) và chọn ngưỡng quyết định (decision
threshold). Theo quyết định D1 của nhóm, IBM Telco là bộ dữ liệu chính; Iranian và Orange là hai bộ kiểm tra độc
lập. Iranian là bộ có đặc trưng khớp nhất với mô tả đề tài (`Complains`, `Frequency of use`,
`Subscription Length`, `Charge Amount`, `Tariff Plan`; Bảng 3.2). Ba bộ dùng chung một giao thức nhưng được
xử lý tách biệt, với hai khác biệt: IBM có thêm bước tạo đặc trưng, còn Iranian được chia theo nhóm
(group-aware split). Mô hình chính là rừng ngẫu nhiên (Random Forest, RF; mục 4.2). Các mô hình so sánh
(mục 4.3) là cây quyết định (Decision Tree, DT), k láng giềng gần nhất (k-Nearest Neighbors, KNN), máy vectơ
hỗ trợ (Support Vector Machine, SVM) với nhân tuyến tính (`SVM_Linear`) và nhân RBF (`SVM_RBF`), hồi quy
logistic (Logistic Regression, LogReg) và mô hình cơ sở `Dummy` luôn đoán lớp đa số.

## 4.1.1. Nguyên tắc: chia trước, học sau

Rò rỉ dữ liệu (data leakage) xảy ra khi mô hình dùng thông tin mà lúc dự đoán thật sẽ không có, làm kết quả
đánh giá cao hơn hiệu năng khi triển khai [@kaufman2011leakage]. Với bài toán dự đoán khách hàng rời mạng
(churn), các lỗi hay gặp là:

- chuẩn hóa hoặc điền giá trị thiếu bằng thống kê của toàn bộ dữ liệu rồi mới chia train/test;
- sinh mẫu bằng SMOTE (Synthetic Minority Over-sampling Technique) [@chawla2002smote] trước khi chia, khiến
  mẫu tổng hợp trong train được nội suy từ khách của tập test;
- chọn siêu tham số, ngưỡng hay cách hiệu chỉnh xác suất dựa trên điểm của tập test;
- để các bản sao của cùng một dòng nằm ở cả train và test.

Nhóm áp dụng ba quy tắc:

1. **Chia dữ liệu trước mọi bước học từ dữ liệu.** Trước khi chia chỉ có các bước làm sạch không dùng thống
   kê nào của dữ liệu: chuẩn hóa tên cột, ép kiểu, đổi nhãn sang 0/1, bỏ cột định danh `customerID` và cột
   `TotalCharges` (mục 4.1.3).
2. **Mọi bước học từ dữ liệu nằm trong pipeline hoặc trong một lớp bọc quanh pipeline.** Pipeline (`Pipeline`
   của scikit-learn [@pedregosa2011scikit]) gồm điền giá trị thiếu, mã hóa, chuẩn hóa, SMOTE (chỉ trong ablation
   A2) và mô hình; với LogReg và SVM, bước hiệu chỉnh xác suất cũng nằm trong pipeline. Hai lớp bọc quanh
   pipeline là `RandomizedSearchCV` khi tinh chỉnh siêu tham số và `CalibratedClassifierCV` của RF triển khai
   (mục 4.1.4). Pipeline chỉ được `fit` trên train; trong kiểm định chéo (cross-validation), cả pipeline được
   fit lại trên phần train của từng fold.
3. **Mọi lựa chọn dựa trên train hoặc validation.** Siêu tham số được chọn bằng cross-validation trên train.
   Ngưỡng, mốc cắt, phương án hiệu chỉnh xác suất và việc so sánh các biến thể của ablation A2, A3 dựa trên
   validation. Tập test chỉ dùng để báo cáo, không dùng cho lựa chọn nào.

Pipeline không chặn được rò rỉ theo thời gian. Theo UCI, đặc trưng của Iranian là số liệu gộp của 9 tháng
đầu, còn nhãn là trạng thái của khách vào cuối tháng 12 [@uci563iranian], nhưng UCI không nói `Complains`,
`Status` và `Customer Value` được ghi nhận vào lúc nào (mục 3.5.3). Chia theo nhóm (mục 4.1.2) không xử lý
được rủi ro này; nhóm nêu nó trong phần hạn chế (mục 7.2).

## 4.1.2. Chia dữ liệu

Theo giao thức D2 của nhóm, mỗi bộ dữ liệu được chia phân tầng (stratified) theo nhãn thành train, validation
và test theo tỉ lệ 70/15/15 với seed 42 (`src/compare_datasets.py::_split_data`). Lần gọi `train_test_split`
thứ nhất tách 15% làm test, lần thứ hai tách 15/85 phần còn lại làm validation. Bảng 4.1 cho kích thước các
tập.

**Bảng 4.1.** Kích thước ba tập sau khi chia với seed 42, số cột đầu vào và tỉ lệ churn trong từng tập. Số
cột sau mã hóa là số cột mô hình nhận; với IBM có tính 6 đặc trưng tạo thêm (mục 4.1.3). Kích thước các tập
lấy từ `results/dataset_runs/*/metadata.json` của lượt chạy chính thức (§3); tỉ lệ churn từng tập được tính
lại bằng chính hàm `_split_data`.

| Bộ dữ liệu | Số dòng | Số cột (gốc → sau mã hóa) | Train | Validation | Test | Tỉ lệ churn (train / validation / test) |
|---|---:|---:|---:|---:|---:|---|
| IBM Telco | 7.043 | 18 → 35 | 4.929 (70,0%) | 1.057 (15,0%) | 1.057 (15,0%) | 26,5% / 26,6% / 26,5% |
| Orange Telecom | 3.333 | 19 → 69 | 2.333 (70,0%) | 500 (15,0%) | 500 (15,0%) | 14,5% / 14,6% / 14,4% |
| Iranian Churn (chia theo nhóm) | 3.150 | 13 → 13 | 2.244 (71,2%) | 454 (14,4%) | 452 (14,3%) | 15,7% / 15,9% / 15,7% |

Ba tập có vai trò tách bạch:

- **Train:** học mô hình và tinh chỉnh siêu tham số bằng cross-validation 5 fold (mục 4.1.4).
- **Validation:** các lựa chọn sau khi đã có mô hình: ngưỡng quyết định, mốc cắt của chính sách top-k, phương
  án hiệu chỉnh xác suất (mục 4.1.4, 4.2.6) và so sánh các biến thể ablation (mục 5.2).
- **Test:** chỉ dùng để báo cáo.

Để đo dao động do cách chia, `src.model_stability` lặp lại phép chia với 10 seed (13, 42, 73, 101, 2025, 303,
404, 505, 606, 707). Chỉ seed của phép chia thay đổi: siêu tham số đã tinh chỉnh trên seed 42 và seed 42 của
mô hình được giữ nguyên (mục 5.1).

IBM và Orange không có dòng trùng hoàn toàn. Sau khi bỏ `customerID` và `TotalCharges`, IBM có 89 dòng thuộc
41 nhóm cùng vector 18 đặc trưng (48 dòng là bản lặp, 0,7% dữ liệu), nhưng mỗi dòng có `customerID` riêng,
tức là các khách khác nhau có hồ sơ giống nhau (mục 3.3.3). Vì vậy IBM và Orange được chia theo dòng.

**Chia theo nhóm cho Iranian.** Kiểm tra dữ liệu (`src/iranian_audit.py`; mục 3.5.2, Bảng 3.3) cho thấy 300
dòng của Iranian trùng hoàn toàn với một dòng đứng trước, cả 13 đặc trưng lẫn nhãn. Xét riêng vector đặc trưng,
476 dòng thuộc 162 nhóm giống hệt nhau, tức 314 dòng là bản lặp; nhóm lớn nhất có 11 dòng, và 14 nhóm (64 dòng)
cùng vector đặc trưng nhưng khác nhãn. File không có cột định danh, nên không phân biệt được bản sao của cùng
một khách với hai khách có hồ sơ giống nhau. Nếu chia theo dòng với seed 42, 71 trong 473 dòng test (15,0%) có
vector đặc trưng trùng với ít nhất một dòng train: với các dòng này, mô hình được chấm điểm trên hồ sơ nó đã
thấy khi học.

Vì vậy mỗi vector đặc trưng được băm thành một mã nhóm (`feature_groups`, dùng
`pandas.util.hash_pandas_object`), và cả nhóm luôn nằm trọn trong một tập. Hàm `_group_split_indices` dùng
`StratifiedGroupKFold` hai lần. Lần đầu chia 7 fold và lấy làm test fold có điểm lệch nhỏ nhất; điểm lệch
bằng độ lệch kích thước so với 15% cộng 0,25 lần độ lệch tỉ lệ churn so với tỉ lệ chung. Lần hai chia phần
còn lại thành 6 fold và chọn validation theo cùng tiêu chí, với kích thước mục tiêu là 15/85 phần còn lại.
Vì số fold phải là số nguyên (7 rồi 6), test và validation mỗi tập chỉ chiếm khoảng 1/7 dữ liệu (14,3%)
thay vì 15%, nên tỉ lệ thực tế là 71,2/14,4/14,3 (Bảng 4.1); kích thước khác nhau của các nhóm chỉ làm mỗi
fold lệch vài dòng. Vì cả nhóm nằm trong một
tập, không vector đặc trưng nào xuất hiện ở hai tập; test `test_iranian_group_aware_split_has_zero_leakage`
kiểm tra lại điều này giữa train và test.

Trên Iranian, cross-validation khi tinh chỉnh mọi mô hình và khi hiệu chỉnh xác suất của RF cũng chia theo
mã nhóm của tập train (mục 4.1.4, 4.2.6). Bước Platt bên trong LogReg và SVM chỉ nhận các dòng đã tiền xử lý,
không nhận mã nhóm, nên dùng `DuplicateGroupKFold`: lớp này tính lại nhóm từ chính các dòng giống hệt nhau mà
nó nhận được.

Chia theo nhóm không làm điểm thấp đi trên bộ này. Trong kiểm tra độ nhạy của `src/iranian_audit.py` qua 10
seed, diện tích dưới đường PR (Average Precision, PR-AUC; viết tắt AP, mục 4.4) của RF là 0,910 ± 0,022 khi
chia theo nhóm và 0,890 ± 0,034 khi chia theo dòng (§4). Kiểm tra này đổi cả seed của rừng theo từng lần
chia, nên trung bình khác nhẹ với AP 0,912 của phép lặp 10 seed chính (§7). Nhóm chọn chia theo nhóm vì đó là
cách duy nhất bảo đảm tập test chỉ gồm vector đặc trưng mô hình chưa thấy, không phải vì đã đo được mức thổi
phồng của cách chia theo dòng.

## 4.1.3. Các bước trong pipeline

Các bước làm sạch trước khi chia (`src/compare_datasets.py::load_dataset`) không học gì từ dữ liệu: chuẩn hóa
tên cột, ép `TotalCharges` của IBM sang số, đổi nhãn sang 0/1 và bỏ `customerID`. Sau khi bỏ `TotalCharges`,
cả ba bộ không còn giá trị thiếu. Các bước còn lại nằm trong pipeline (Hình 4.1).

![Hình 4.1. Pipeline tiền xử lý và huấn luyện: dữ liệu được chia trước; mọi bước học từ dữ liệu chỉ được fit trên tập train rồi áp nguyên cho validation và test.](../../figures/diagrams/h4_1_pipeline.png)

*Hình 4.1. Pipeline tiền xử lý và huấn luyện: dữ liệu được chia trước; mọi bước học từ dữ liệu chỉ được fit trên tập train rồi áp nguyên cho validation và test.*

Các bước trong pipeline, theo thứ tự:

1. **Tạo đặc trưng (chỉ IBM).** `TelcoFeatureEngineer` thêm 6 cột (Bảng 4.2). Mỗi cột tính từ chính dòng đó;
   bước `fit` không học tham số nào.
2. **Nhánh số.** `SimpleImputer(strategy="median")` điền giá trị thiếu bằng trung vị của train. Với LogReg,
   KNN, `SVM_Linear` và `SVM_RBF`, `StandardScaler` chuẩn hóa thêm bằng trung bình và độ lệch chuẩn của train.
3. **Nhánh phân loại.** `SimpleImputer(strategy="most_frequent")` rồi
   `OneHotEncoder(drop="first", handle_unknown="ignore")`: một biến có $m$ mức thành $m - 1$ cột 0/1. Mức chưa
   gặp ở train được mã thành toàn số 0, tức được xử lý như mức đầu tiên đã bỏ. Cột không khai báo bị loại
   (`remainder="drop"`).
4. **SMOTE (chỉ trong ablation A2).** SMOTE nằm trong `Pipeline` của imbalanced-learn
   [@lemaitre2017imbalanced], sau bước mã hóa. Bước này chỉ chạy khi `fit`, nên chỉ sinh mẫu từ train hoặc
   phần train của fold, không chạm tới validation và test.
5. **Mô hình.** LogReg, `SVM_Linear` và `SVM_RBF` được bọc trong `CalibratedClassifierCV` ngay trong pipeline
   (mục 4.3). Mô hình RF triển khai bọc cả pipeline RF trong bộ hiệu chỉnh (mục 4.2.6).

Sau mã hóa, IBM có 35 cột: 9 cột số (3 cột gốc và 6 cột tạo thêm) và 26 cột one-hot từ 15 biến phân loại.
Orange có 69 cột: 15 cột số và 54 cột one-hot từ 4 biến phân loại, riêng `State` chiếm 50 cột. Iranian giữ
nguyên 13 cột số.

**Bảng 4.2.** Sáu đặc trưng tạo thêm cho IBM (`src/preprocessing.py::TelcoFeatureEngineer`).

| Đặc trưng | Cách tính | Ý tưởng |
|---|---|---|
| `charges_per_tenure` | `MonthlyCharges / (tenure + 1)` | Cước cao so với thời gian gắn bó; cộng 1 để không chia cho 0 |
| `total_additional_services` | Số cột có giá trị `Yes` trong `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` (0–6) | Mức gắn với hệ sinh thái dịch vụ |
| `streaming_services` | Số cột `Yes` trong `StreamingTV`, `StreamingMovies` (0–2) | Nhu cầu giải trí |
| `security_support_services` | Số cột `Yes` trong `OnlineSecurity`, `TechSupport` (0–2) | Được bảo vệ và hỗ trợ kỹ thuật |
| `is_high_risk_contract` | 1 nếu `Contract = Month-to-month` và `PaymentMethod = Electronic check`, ngược lại 0 | Tổ hợp rủi ro cao thấy trong EDA |
| `has_bundle` | 1 nếu `InternetService ≠ No` và `PhoneService = Yes`, ngược lại 0 | Dùng gói kết hợp Internet và điện thoại |

Ví dụ, 1.850 khách có hợp đồng theo tháng và trả bằng Electronic check rời mạng với tỉ lệ 53,7%, so với 16,8%
ở 5.193 khách còn lại. Các tỉ lệ này và ý tưởng của cả 6 đặc trưng đến từ EDA trên toàn bộ 7.043 dòng, gồm cả
tập test. Đây là rò rỉ ở mức thiết kế: không tham số nào học từ test, nhưng việc chọn đặc trưng đã nhìn thấy
toàn bộ dữ liệu. Nhóm chưa có thí nghiệm bật/tắt bước tạo đặc trưng để đo ảnh hưởng của nó.

**Bỏ `TotalCharges`.** Trên IBM, `TotalCharges` gần như bằng `tenure × MonthlyCharges` (R² = 0,999, notebook
`01a_eda_ibm.ipynb`) và có 11 ô trống, đều ở khách có `tenure = 0`. Thông tin của cột đã có trong `tenure` và
`MonthlyCharges`, nên giao thức chính bỏ nó (`DROP_TOTAL_CHARGES = True`). Ablation A1 giữ lại cột này, điền 11
ô trống bằng trung vị trong pipeline và tinh chỉnh lại; RF và LogReg chọn lại đúng bộ siêu tham số cũ
(`models/tuned_params.json`). Trên tập test, AP của RF tăng từ 0,665 lên 0,668 và ROC-AUC từ 0,851 lên 0,852;
AP của LogReg tăng từ 0,672 lên 0,676 (§3). A1 chỉ chạy trên một lần chia, và các chênh lệch này nhỏ hơn nhiều
so với độ lệch chuẩn AP qua 10 lần chia: 0,020 với RF và 0,015 với LogReg (§7).

**Chuẩn hóa theo loại mô hình.** `StandardScaler` chỉ có trong pipeline của LogReg, KNN, `SVM_Linear` và
`SVM_RBF` (`scale_numeric=True`), vì các mô hình này dựa trên khoảng cách hoặc độ lớn hệ số (mục 4.3). DT và RF
chỉ so sánh giá trị của từng cột với một ngưỡng, nên về lý thuyết không đổi khi mỗi cột qua một phép biến đổi
đồng biến. Ablation A3 thêm `StandardScaler` vào pipeline RF: trên ba bộ dữ liệu, AP thay đổi tối đa 0,0004
và F1 tối đa 0,0012, nhỏ hơn nhiều so với độ lệch chuẩn giữa các seed (§6).

**Mất cân bằng lớp.** Tỉ lệ churn là 26,5% ở IBM, 15,7% ở Iranian và 14,5% ở Orange (§3). Giao thức chính dùng
trọng số lớp thay vì sinh mẫu: RF dùng `class_weight="balanced_subsample"` (mục 4.2.5); DT, LogReg và hai SVM
dùng `class_weight="balanced"`; KNN không có trọng số lớp. Ablation A2 so ba cách cho RF đã tinh chỉnh: trọng
số lớp, không xử lý và SMOTE. Theo AP trên validation, không cách nào cao hơn việc không xử lý: trên IBM, trọng
số lớp gần ngang không xử lý (0,652 so với 0,653); trên Orange và Iranian, cả trọng số lớp lẫn SMOTE đều thấp
hơn. AP trên tập test cho cùng chiều (§6). Hai cách này chủ yếu dời điểm vận hành ở ngưỡng 0,5, còn ngưỡng
dùng thật được chọn trên validation (mục 4.1.4). Phân tích chi tiết, gồm hệ quả của việc giữ trọng số lớp, ở
mục 5.2.

## 4.1.4. Tinh chỉnh siêu tham số, hiệu chỉnh xác suất và chọn ngưỡng

**Tinh chỉnh siêu tham số.** Mỗi mô hình trừ `Dummy` được tinh chỉnh trên train bằng tìm kiếm ngẫu nhiên
(random search, `RandomizedSearchCV`) [@bergstra2012random]. Hàm `_fit_model` (`src/compare_datasets.py`) thử
`min(30, số tổ hợp của lưới)` tổ hợp ngẫu nhiên với `random_state=42`, chấm mỗi tổ hợp bằng cross-validation
5 fold (`StratifiedKFold`; Iranian: `StratifiedGroupKFold` trên mã nhóm) và chọn tổ hợp có AP trung bình cao
nhất (`PRIMARY_SCORING = "average_precision"`). AP được dùng thay cho độ chính xác (Accuracy) vì dữ liệu lệch
lớp: mô hình luôn đoán "ở lại" đã đạt Accuracy 0,735 trên tập test IBM (§1). Ở mỗi fold, cả pipeline, gồm bộ
điền khuyết, bộ mã hóa và bước hiệu chỉnh bên trong LogReg và SVM, được fit lại chỉ trên phần train của fold.
Lưới tham số khai báo trong `src/config.py`: lưới của RF ở mục 4.2.5, lưới của DT, KNN và SVM ở mục 4.3. Tổ hợp
được chọn được ghi vào `models/tuned_params.json`, có trong git kèm SHA-256 dữ liệu, số dòng train và cách
cross-validation. Các bước phân tích sau đó (ablation, độ ổn định 10 seed, so sánh cách hiệu chỉnh, phân tích
RF, chính sách liên hệ) đọc lại đúng file này. Riêng `src.train`, bước sinh mô hình triển khai
`models/rf_best.joblib`, chạy trước và tự tìm lại với cùng lưới, cùng cách chia fold và cùng seed. Bước này
chọn đúng bộ tham số RF trong file (`models/metadata.json`), nên các chỉ số của RF trên tập test IBM ở hai bước
trùng nhau (§1, §5). Vì tinh chỉnh một lần trên train của seed 42 rồi giữ cố định cho 10 seed, kết quả 10 seed
có thể hơi lạc quan cho mọi mô hình đã tinh chỉnh (mục 5.1).

**Hiệu chỉnh xác suất.** LogReg, `SVM_Linear` và `SVM_RBF` được hiệu chỉnh bằng Platt scaling (sigmoid)
[@platt1999] với 5 fold trên train, ngay trong pipeline (mục 4.3); trên Iranian, 5 fold này do
`DuplicateGroupKFold` chia (mục 4.1.2). Mô hình RF triển khai bọc cả pipeline RF trong
`CalibratedClassifierCV(method="sigmoid", cv=5, ensemble=False)`; hàm sigmoid chỉ học trên dự đoán ngoài fold
(out-of-fold) của train (mục 4.2.6). Với RF của Iranian, 5 fold này chia theo mã nhóm.

**Chọn ngưỡng và mốc cắt trên validation.** Xác suất của RF đã hiệu chỉnh được biến thành quyết định theo hai
cách. Cả hai đều chọn trên validation rồi giữ nguyên khi đo trên test:

- **Ngưỡng tối ưu theo chi phí** (`find_cost_optimal_threshold`): ngưỡng làm nhỏ nhất chi phí giả định trên
  validation (mục 4.4, 5.3).
- **Chính sách top-k** (quyết định D4): với ngân sách liên hệ k = 20%, hai mốc cắt là phân vị 80% và 60% của
  xác suất trên validation (`src/policy_analysis.py`). Mốc cao là 0,5352 (§10). Mốc thấp là 0,2458, lấy từ
  `results/policy/api_policy.json` của cùng lượt chạy và được chép sang `models/policy.json` cho API (chương
  6). Khách thuộc mức rủi ro (risk level) Cao khi p ≥ 0,5352 ("Nên liên hệ"), mức Trung bình khi
  0,2458 ≤ p < 0,5352 ("Theo dõi") và mức Thấp khi p < 0,2458 ("Không cần liên hệ").

Theo D4, API (chương 6) dùng chính sách top-k và chỉ liên hệ khách mức Cao; ngưỡng theo chi phí là phương án so
sánh, phân tích ở mục 5.3. Phương án hiệu chỉnh của RF cũng được chọn bằng AP và điểm Brier (Brier score) trên
validation (mục 4.2.6). Số trên test chỉ dùng để báo cáo.

## 4.1.5. Tái lập kết quả

- **Một lệnh.** `python -m src.reproduce` chạy lần lượt: kiểm thử tự động (`pytest`), huấn luyện IBM
  (`src.train`), benchmark ba bộ dữ liệu có tinh chỉnh siêu tham số (`src.compare_datasets`), ablation A1
  (`src.compare_datasets --keep-total-charges`), kiểm tra Iranian (`src.iranian_audit`), ablation A2 và A3
  (`src.ablation`), độ ổn định 10 seed (`src.model_stability`), so sánh cách hiệu chỉnh
  (`src.calibration_analysis`), phân tích RF (`src.rf_analysis`) và chính sách liên hệ (`src.policy_analysis`),
  rồi xuất `reports/results_snapshot.md` (`src.export_results`).
- **Lượt chạy chính thức.** Chế độ `final` trên commit `90dd7dc` với cây làm việc sạch (`git_dirty: false`),
  từ 05:26 đến 06:41 UTC ngày 02/12/2026, khoảng 74 phút. Cả 10 bước trả mã thoát 0
  (`results/reproduce_log.json`). Số liệu được đóng băng ở tag `v1.0-results` (commit `9c8aa0d`); báo cáo chỉ
  dùng số trong `reports/results_snapshot.md` của tag này.
- **Seed.** Seed 42 cho phép chia, tìm kiếm ngẫu nhiên và mô hình. Ablation dùng 5 seed (42 đến 46) cho cả phép
  chia, rừng và SMOTE. Phép lặp độ ổn định dùng 10 seed (mục 4.1.2).
- **Dữ liệu.** SHA-256 của từng file được ghi trong `results/reproduce_log.json`, `reports/results_snapshot.md`
  và `models/tuned_params.json`; 12 ký tự đầu là `16320c9c1ec7` (IBM), `5d0aecc74b6f` (Orange) và
  `90d5fb6bd163` (Iranian).
- **Môi trường.** Python 3.13.11, numpy 2.4.3, pandas 2.3.3, scikit-learn 1.8.0, imbalanced-learn 0.14.2,
  shap 0.52.0, scipy 1.17.1, matplotlib 3.10.8.
- **Kiểm thử chống rò rỉ.** Các test trong `tests/` khóa những tính chất của mục này: ba tập lệch không quá 2
  điểm phần trăm so với tỉ lệ 70/15/15 (`test_split_is_70_15_15`); không vector đặc trưng nào của Iranian nằm
  ở cả train lẫn test (`test_iranian_group_aware_split_has_zero_leakage`); SMOTE chỉ sinh mẫu khi `fit`
  (`test_smote_variant_resamples_only_during_fit`); bản sao luôn nằm cùng một fold khi hiệu chỉnh
  (`test_duplicate_group_kfold_keeps_copies_in_one_fold`, `test_calibration_cv_keeps_duplicate_groups_together`);
  pipeline của mô hình cây bỏ được bước chuẩn hóa (`test_tree_preprocessor_can_skip_numeric_scaling`).

Mọi nguồn ngẫu nhiên đều có seed, nên chạy lại cùng commit trên cùng môi trường được kỳ vọng cho cùng số liệu.
Khác hệ điều hành hoặc phiên bản thư viện có thể làm lệch chữ số cuối. Nhóm chưa chạy lại lượt `final` trên một
máy thứ hai.

## Nguồn trích dẫn của mục

- [@kaufman2011leakage] S. Kaufman, S. Rosset, and C. Perlich, "Leakage in data mining: Formulation, detection, and avoidance," in *Proc. 17th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD '11)*, San Diego, CA, USA, Aug. 2011, pp. 556–563, doi: 10.1145/2020408.2020496. — https://doi.org/10.1145/2020408.2020496
- [@chawla2002smote] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, Jun. 2002, doi: 10.1613/jair.953. — https://doi.org/10.1613/jair.953
- [@pedregosa2011scikit] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, no. 85, pp. 2825–2830, 2011. — https://jmlr.org/papers/v12/pedregosa11a.html
- [@uci563iranian] "Iranian Churn," UCI Machine Learning Repository, dataset 563, 2020, doi: 10.24432/C5JW3Z. — https://doi.org/10.24432/C5JW3Z
- [@lemaitre2017imbalanced] G. Lemaître, F. Nogueira, and C. K. Aridas, "Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning," *Journal of Machine Learning Research*, vol. 18, no. 17, pp. 1–5, 2017. — https://jmlr.org/papers/v18/16-365.html
- [@bergstra2012random] J. Bergstra and Y. Bengio, "Random search for hyper-parameter optimization," *Journal of Machine Learning Research*, vol. 13, no. 10, pp. 281–305, 2012. — https://jmlr.org/papers/v13/bergstra12a.html
- [@platt1999] J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, A. J. Smola, P. L. Bartlett, B. Schölkopf, and D. Schuurmans, Eds. Cambridge, MA, USA: MIT Press, 2000, pp. 61–74. — https://doi.org/10.7551/mitpress/1113.003.0008 (MIT Press đăng chương này với tên "Probabilities for SV Machines")
