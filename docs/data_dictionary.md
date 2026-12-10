# Từ điển dữ liệu (data dictionary): ba bộ dữ liệu khách hàng rời mạng

> Phụ trách: Quách Nguyễn Quỳnh Anh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Tài liệu tra cứu cho từng cột của ba bộ dữ liệu mà nhóm dùng để dự đoán khách hàng rời mạng (churn):
kiểu, miền giá trị, ý nghĩa, vai trò trong mô hình và các điểm cần lưu ý. Chương 3 (dữ liệu), mục 4.1
(tiền xử lý) và chương 6 (hệ thống demo) của báo cáo (`docs/report/`), cùng phần bảo vệ, dùng chung tài
liệu này. Cập nhật ngày 05/12/2026.

**Cách lập.**

- Kiểu, miền giá trị và số đếm được tính lại bằng pandas từ file CSV gốc trong `data/raw/`, chỉ đọc.
  Đây là số liệu của dữ liệu thô, trước mọi bước tiền xử lý.
- Vai trò của từng cột lấy từ code tại commit `90dd7dc`, commit mà lần chạy final của tag
  `v1.0-results` đã dùng (tag trỏ tới commit `9c8aa0d`; thư mục `src/` của hai commit giống nhau):
  `src/config.py`, `src/data_loader.py`, `src/preprocessing.py`, `src/compare_datasets.py`.
- Danh sách đặc trưng (feature) của mô hình triển khai được đối chiếu với `models/metadata.json` và với
  chính file mô hình `models/rf_best.joblib` của lần chạy đó (mục A.3.4 bên dưới).
- Số dòng, số đặc trưng, tỉ lệ churn và SHA-256 khớp phần đầu và mục 3 của `reports/results_snapshot.md`
  (tag `v1.0-results`). Tài liệu không đưa ra kết quả thực nghiệm mới; thứ hạng độ quan trọng đặc trưng
  nhắc tới ở mục A.3.3, A.4.4 và A.5.2 của tài liệu này lấy từ mục 9 của cùng file, được trình bày ở mục 5.2.4
  và 5.4.6 của báo cáo.
- Số viết theo quy ước của báo cáo: dấu phẩy thập phân, dấu chấm phân cách hàng nghìn (7.043; 18,25).
  Tên cột, giá trị phân loại và tên file giữ nguyên dạng gốc, in bằng phông chữ đơn cách (monospace).

## A.1. Tổng quan

Theo quyết định D1 của nhóm (03/12/2026), IBM Telco là bộ dữ liệu chính: phân tích sâu, hiệu chỉnh xác
suất (calibration), phân tích chi phí và chính sách liên hệ, kiểm tra công bằng và demo. Iranian Churn
(UCI id 563) và Orange Telecom là hai bộ benchmark độc lập, dùng để kiểm tra các kết luận có khái quát
sang dữ liệu khác hay không. Iranian là bộ có đặc trưng khớp mô tả đề tài nhất: `Complains`,
`Frequency of use`, `Subscription Length`, `Charge Amount`, `Tariff Plan` (mục A.4.3 bên dưới). Ba bộ
luôn được huấn luyện và đánh giá riêng, không bao giờ gộp với nhau.

**Bảng A.1.** Tổng quan ba bộ dữ liệu (toàn bộ file gốc; số dòng, số đặc trưng, tỉ lệ churn và kích thước
ba tập khớp Bảng 3.1 của báo cáo).

| | IBM Telco | Iranian Churn | Orange Telecom |
|---|---|---|---|
| Vai trò (D1) | Bộ dữ liệu chính | Benchmark độc lập; khớp mô tả đề tài nhất | Benchmark độc lập |
| Nguồn | Dữ liệu mẫu của IBM (bản Kaggle) | UCI Machine Learning Repository, CC BY 4.0 | Bản sao của mlcourse.ai; nguồn gốc chưa xác minh được (mục A.5.1 bên dưới) |
| File trong `data/raw/` | `WA_Fn-UseC_-Telco-Customer-Churn.csv` | `iranian-uci/Customer Churn.csv` | `orange-telecom/telecom_churn.csv` |
| SHA-256 (12 ký tự đầu) | `16320c9c1ec7` | `90d5fb6bd163` | `5d0aecc74b6f` |
| Dòng × cột | 7.043 × 21 | 3.150 × 14 | 3.333 × 20 |
| Cột định danh (ID) | `customerID`, bị bỏ | Không có | Không có |
| Cột bị bỏ theo giao thức | `TotalCharges` (chỉ giữ lại ở thí nghiệm ablation A1) | Không | Không |
| Đặc trưng đưa vào mô hình | 18 cột gốc + 6 đặc trưng tạo thêm | 13 | 19 |
| Số cột sau mã hóa | 35 (A1: 36) | 13 | 69 |
| Nhãn (label) `Churn` | `Yes`/`No` → 1/0 | `1`/`0` | `True`/`False` → 1/0 |
| Tỉ lệ churn | 26,5% (1.869 khách) | 15,7% (495 dòng) | 14,5% (483 khách) |
| Giá trị thiếu | 11 ô trống ở `TotalCharges` | 0 | 0 |
| Dòng trùng hoàn toàn | 0 | 300 | 0 |
| Chia train / validation / test (seed 42) | Phân tầng theo nhãn: 4.929 / 1.057 / 1.057 | Chia theo nhóm (group-aware split): 2.244 / 454 / 452 | Phân tầng theo nhãn: 2.333 / 500 / 500 |

Kích thước ba tập của Iranian và Orange lấy từ `results/dataset_runs/<run>/metadata.json` của cùng lần
chạy final; của IBM lấy từ phần đầu snapshot.

## A.2. Quy ước đọc bảng và các bước tiền xử lý chung

Các bảng cột ở mục A.3–A.5 bên dưới dùng sáu cột (Bảng A.3 ghi kiểu trong ngoặc ngay sau tên cột):

- **Kiểu:** kiểu pandas khi đọc file gốc (`object` là chuỗi, `int64`, `float64`, `bool`), kèm loại
  biến (nhị phân, phân loại, thứ bậc, số, số đếm).
- **Giá trị / miền:** biến phân loại liệt kê mọi giá trị, số dòng ghi trong ngoặc; biến số ghi min–max.
- **Ý nghĩa:** theo tài liệu của nguồn dữ liệu (link ở đầu mỗi mục).
- **Vai trò trong mô hình:** *nhãn* (label); *bỏ*; *đặc trưng số* (feature, đi vào nhánh số);
  *đặc trưng phân loại* (mã hóa one-hot).

**Bảng A.2.** Từ file gốc đến đầu vào của mô hình (code tại commit `90dd7dc`).

| Bước | IBM Telco | Iranian Churn | Orange Telecom |
|---|---|---|---|
| Đọc và làm sạch | Ép `TotalCharges` sang số bằng `pd.to_numeric(errors="coerce")`; bỏ `customerID`; bỏ `TotalCharges` (trừ A1) | Gộp khoảng trắng thừa trong tên cột; ép mọi cột sang số | Gộp khoảng trắng thừa trong tên cột; giữ 4 cột phân loại ở dạng chuỗi (kể cả `Area code`); ép các cột còn lại sang số |
| Đặc trưng tạo thêm | 6 cột (`TelcoFeatureEngineer`, mục A.3.3 bên dưới) | Không | Không |
| Nhánh số | 9 cột | 13 cột | 15 cột |
| Nhánh phân loại | 15 cột | Không có | 4 cột |
| Số cột sau mã hóa | 9 + 26 = 35 | 13 | 15 + 54 = 69 |

- Hàm đọc dữ liệu: `src/data_loader.py::load_raw_data` (mô hình triển khai, `src.train`) và
  `src/compare_datasets.py::load_dataset` (benchmark ba bộ). Hai hàm cho cùng danh sách cột IBM.
- Nhánh số: `SimpleImputer(strategy="median")`; thêm `StandardScaler` cho hồi quy logistic
  (Logistic Regression, LogReg), KNN, `SVM_Linear` và `SVM_RBF`; không chuẩn hóa cho cây quyết định
  (Decision Tree, DT), rừng ngẫu nhiên (Random Forest, RF) và `Dummy`.
- Nhánh phân loại: `SimpleImputer(strategy="most_frequent")` rồi
  `OneHotEncoder(drop="first", handle_unknown="ignore")`. Với mỗi cột, mức đứng đầu theo thứ tự sắp xếp
  bị bỏ và trở thành mức tham chiếu.
- Mọi bước nằm trong một `Pipeline` của scikit-learn và chỉ `fit` trên tập train
  (`src/preprocessing.py`), nên không gây rò rỉ dữ liệu (data leakage) từ validation hay test.
- Trong giao thức chính, sau bước đọc không bộ nào còn giá trị thiếu. Bộ điền khuyết chỉ thực sự điền ở
  A1 (11 ô `TotalCharges`) và khi dữ liệu mới bị thiếu giá trị.
- Số cột sau mã hóa đếm từ bộ tiền xử lý đã `fit` trong các file mô hình của lần chạy final:
  `models/rf_best.joblib` và `models/dataset_runs/<run>/rf_calibrated.joblib`.

## A.3. IBM Telco Customer Churn (bộ dữ liệu chính)

**Nguồn:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` · SHA-256 `16320c9c1ec7` · 7.043 dòng × 21 cột.

### A.3.1. Nguồn gốc

- Bộ dữ liệu mẫu của IBM về một công ty viễn thông hư cấu (fictional); mỗi dòng là một khách hàng. Cột
  churn cho biết khách có rời đi trong tháng gần nhất hay không
  ([tài liệu IBM](https://www.ibm.com/docs/SSEP7J_11.1.0/com.ibm.swg.ba.cognos.ig_smples.doc/c_telco_dm_sam.html)).
- Bản nhóm dùng: Kaggle
  [blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
  Trang này cần đăng nhập để tải; license ghi trên Kaggle là "Data files © Original Authors".
- Bản sao trong kho GitHub của IBM:
  [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d), file
  [`data/Telco-Customer-Churn.csv`](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv)
  trên nhánh `master`. File này trùng từng byte với file của nhóm (cùng SHA-256, kiểm tra ngày
  03/12/2026) và tải được không cần đăng nhập. Kho ghi license Apache-2.0 cho phần mã; nhóm không tìm
  thấy license riêng cho dữ liệu. Kho đã ở trạng thái lưu trữ (archived).
- Định nghĩa từng cột theo tài liệu gói R `liver`, bộ
  [`churnTel`](https://search.r-project.org/CRAN/refmans/liver/html/churnTel.html), ghi nguồn là trang
  Kaggle ở trên.

### A.3.2. Các cột

**Bảng A.3.** Từ điển cột IBM Telco (toàn bộ 7.043 dòng của file gốc).

| Cột (kiểu) | Giá trị / miền | Ý nghĩa | Vai trò trong mô hình | Ghi chú |
|---|---|---|---|---|
| `customerID` (`object`; mã định danh) | 7.043 giá trị khác nhau, dạng `7590-VHVEG` | Mã khách hàng | **Bỏ** (ID) | Không mang thông tin dự báo; bỏ ngay khi đọc dữ liệu |
| `gender` (`object`; nhị phân) | `Male` (3.555), `Female` (3.488) | Giới tính | Đặc trưng phân loại | Dùng để kiểm tra công bằng của chính sách liên hệ (mục 5.3.5 của báo cáo) |
| `SeniorCitizen` (`int64`; nhị phân) | `0` (5.901), `1` (1.142) | Khách cao tuổi: `1` = có, `0` = không | Đặc trưng số | Đã mã sẵn 0/1 nên đi vào nhánh số (`NUMERIC_FEATURES`), không one-hot; dùng để kiểm tra công bằng (mục 5.3.5 của báo cáo) |
| `Partner` (`object`; nhị phân) | `No` (3.641), `Yes` (3.402) | Có vợ/chồng hoặc bạn đời | Đặc trưng phân loại | |
| `Dependents` (`object`; nhị phân) | `No` (4.933), `Yes` (2.110) | Có người phụ thuộc | Đặc trưng phân loại | |
| `tenure` (`int64`; số) | 0–72 (tháng) | Số tháng khách đã ở lại với công ty | Đặc trưng số | 11 khách mới có `tenure = 0`; đầu vào của `charges_per_tenure` |
| `PhoneService` (`object`; nhị phân) | `Yes` (6.361), `No` (682) | Có dịch vụ điện thoại | Đặc trưng phân loại | Đầu vào của `has_bundle` |
| `MultipleLines` (`object`; 3 mức) | `No` (3.390), `Yes` (2.971), `No phone service` (682) | Có nhiều đường dây điện thoại | Đặc trưng phân loại | `No phone service` xuất hiện khi và chỉ khi `PhoneService = No` |
| `InternetService` (`object`; 3 mức) | `Fiber optic` (3.096), `DSL` (2.421), `No` (1.526) | Loại dịch vụ Internet: DSL, cáp quang hoặc không dùng | Đặc trưng phân loại | Đầu vào của `has_bundle` |
| `OnlineSecurity` (`object`; 3 mức) | `No` (3.498), `Yes` (2.019), `No internet service` (1.526) | Có dịch vụ bảo mật trực tuyến | Đặc trưng phân loại | Dịch vụ cộng thêm (*) |
| `OnlineBackup` (`object`; 3 mức) | `No` (3.088), `Yes` (2.429), `No internet service` (1.526) | Có dịch vụ sao lưu trực tuyến | Đặc trưng phân loại | Dịch vụ cộng thêm (*) |
| `DeviceProtection` (`object`; 3 mức) | `No` (3.095), `Yes` (2.422), `No internet service` (1.526) | Có dịch vụ bảo vệ thiết bị | Đặc trưng phân loại | Dịch vụ cộng thêm (*) |
| `TechSupport` (`object`; 3 mức) | `No` (3.473), `Yes` (2.044), `No internet service` (1.526) | Có dịch vụ hỗ trợ kỹ thuật | Đặc trưng phân loại | Dịch vụ cộng thêm (*) |
| `StreamingTV` (`object`; 3 mức) | `No` (2.810), `Yes` (2.707), `No internet service` (1.526) | Có dịch vụ truyền hình trực tuyến | Đặc trưng phân loại | Dịch vụ cộng thêm (*) |
| `StreamingMovies` (`object`; 3 mức) | `No` (2.785), `Yes` (2.732), `No internet service` (1.526) | Có dịch vụ phim trực tuyến | Đặc trưng phân loại | Dịch vụ cộng thêm (*) |
| `Contract` (`object`; 3 mức) | `Month-to-month` (3.875), `Two year` (1.695), `One year` (1.473) | Kỳ hạn hợp đồng | Đặc trưng phân loại | Đầu vào của `is_high_risk_contract` |
| `PaperlessBilling` (`object`; nhị phân) | `Yes` (4.171), `No` (2.872) | Nhận hóa đơn điện tử | Đặc trưng phân loại | |
| `PaymentMethod` (`object`; 4 mức) | `Electronic check` (2.365), `Mailed check` (1.612), `Bank transfer (automatic)` (1.544), `Credit card (automatic)` (1.522) | Phương thức thanh toán | Đặc trưng phân loại | Đầu vào của `is_high_risk_contract` |
| `MonthlyCharges` (`float64`; số) | 18,25–118,75 | Số tiền tính cho khách mỗi tháng | Đặc trưng số | Nguồn không ghi đơn vị tiền tệ; báo cáo quy ước là USD (mục 3.3.2 của báo cáo); đầu vào của `charges_per_tenure` |
| `TotalCharges` (`object` trong file gốc; ép sang số) | 18,8–8.684,8; 11 ô chỉ chứa dấu cách | Tổng số tiền đã tính cho khách | **Bỏ** trong giao thức chính; chỉ giữ ở ablation A1 | Dư thừa: R² = 0,999 giữa `TotalCharges` và `tenure × MonthlyCharges` (notebook `01a_eda_ibm.ipynb`). 11 ô trống đều thuộc khách `tenure = 0`; ở A1 chúng thành `NaN` và được điền trung vị trong pipeline |
| `Churn` (`object`; nhị phân) | `No` (5.174), `Yes` (1.869) | Khách đã rời đi trong tháng gần nhất | **Nhãn**: `Yes` → 1, `No` → 0 | Tỉ lệ churn 26,5% |

(*) Sáu dịch vụ cộng thêm (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`,
`StreamingTV`, `StreamingMovies`) nhận giá trị `No internet service` khi và chỉ khi
`InternetService = No`, đúng với cả 1.526 dòng. Cả sáu là đầu vào của `total_additional_services`;
`StreamingTV` và `StreamingMovies` còn là đầu vào của `streaming_services`; `OnlineSecurity` và
`TechSupport` còn là đầu vào của `security_support_services`.

Cấu hình liên quan trong `src/config.py`: `TARGET_COL = "Churn"`, `ID_COL = "customerID"`,
`DROP_TOTAL_CHARGES = True` (ablation A1 bật lại cột này bằng cờ `--keep-total-charges`; kết quả ở mục
5.2.6 của báo cáo, dòng `ibm_with_total_charges` trong mục 3 của `reports/results_snapshot.md`) và
`USE_FEATURE_ENGINEERING = True`.

### A.3.3. Đặc trưng tạo thêm

Sáu đặc trưng do `TelcoFeatureEngineer` trong `src/preprocessing.py` tạo ra. Cột gốc của từng đặc
trưng được khai báo trong `ENGINEERED_FEATURE_SOURCES` của cùng file.

**Bảng A.4.** Đặc trưng tạo thêm của IBM Telco (miền tính trên cả 7.043 dòng).

| Đặc trưng | Công thức | Cột gốc | Miền |
|---|---|---|---|
| `charges_per_tenure` | `MonthlyCharges / (tenure + 1)` | `MonthlyCharges`, `tenure` | 0,26–80,85 |
| `total_additional_services` | Số cột có giá trị `Yes` trong sáu dịch vụ cộng thêm | Sáu dịch vụ cộng thêm (*) | 0–6 |
| `streaming_services` | Số cột có giá trị `Yes` trong hai cột | `StreamingTV`, `StreamingMovies` | 0–2 |
| `security_support_services` | Số cột có giá trị `Yes` trong hai cột | `OnlineSecurity`, `TechSupport` | 0–2 |
| `is_high_risk_contract` | `1` nếu `Contract = Month-to-month` **và** `PaymentMethod = Electronic check`, ngược lại `0` | `Contract`, `PaymentMethod` | `0` (5.193), `1` (1.850) |
| `has_bundle` | `1` nếu `InternetService ≠ No` **và** `PhoneService = Yes`, ngược lại `0` | `InternetService`, `PhoneService` | `0` (2.208), `1` (4.835) |

- `charges_per_tenure`: cộng 1 để không chia cho 0; khi `tenure = 0` giá trị bằng `MonthlyCharges`.
- `is_high_risk_contract`: tên đặt theo phát hiện EDA; bản chất chỉ là tổ hợp của hai cột `Contract` và
  `PaymentMethod`.
- Sáu đặc trưng được tính riêng trên từng dòng ở bước `feature_engineer` của pipeline. Bước `fit` không
  học tham số nào, nên không gây rò rỉ dữ liệu giữa train và test.
- Cả sáu đi vào nhánh số, không mã hóa one-hot.
- Đầu vào của mô hình là 18 cột gốc; pipeline tự tính sáu cột này, nên API và giao diện không cần hỏi
  chúng.
- Theo mục 5.2.4 của báo cáo, `charges_per_tenure` đứng hạng 1 theo mức giảm độ hỗn tạp trung bình (Mean
  Decrease in Impurity, MDI) và theo SHAP (SHapley Additive exPlanations); `is_high_risk_contract` nằm
  trong top 5 theo SHAP. Các thứ hạng này cho biết mô hình dựa vào đặc trưng nào, không phải quan hệ nhân
  quả.

### A.3.4. Đặc trưng của mô hình triển khai (đối chiếu `models/metadata.json`)

Mô hình triển khai là RF đã hiệu chỉnh xác suất (`model_version` = `rf-calibrated-v1`, file
`models/rf_best.joblib`). Trường `dataset_sha256` trong `models/metadata.json` khớp SHA-256 của file gốc.

**Bảng A.5.** Danh sách đặc trưng của mô hình triển khai.

| Tầng | Số cột | Danh sách | Đối chiếu với từ điển |
|---|---:|---|---|
| Cột gốc đầu vào (`feature_columns`) | 18 | `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges` | Khớp: 21 cột của Bảng A.3 trừ `customerID`, `TotalCharges` và `Churn` |
| Nhánh số (`numeric_features`) | 9 | `tenure`, `MonthlyCharges`, `SeniorCitizen` và 6 đặc trưng của Bảng A.4 | Khớp |
| Nhánh phân loại (`categorical_features`) | 15 | 15 cột `object` của Bảng A.3, trừ `customerID`, `TotalCharges` và `Churn` | Khớp |
| Sau mã hóa one-hot | 35 | 9 cột số và 26 cột one-hot | Đếm từ `models/rf_best.joblib` |

- Các trường khác: `total_charges_policy` = `drop`, `feature_engineering` = `true`.
- Mức tham chiếu (bị bỏ khi `drop="first"`): `Female` của `gender`; `DSL` của `InternetService`;
  `Month-to-month` của `Contract`; `Bank transfer (automatic)` của `PaymentMethod`; `No` của mọi cột
  còn lại.
- Ở ablation A1 (`results/dataset_runs/ibm_with_total_charges/metadata.json`), `TotalCharges` được thêm
  vào nhánh số: 19 cột gốc, 10 cột số, 36 cột sau mã hóa.

### A.3.5. Lưu ý khi nhập dữ liệu mới (demo, API)

- Tên cột và giá trị phân loại phải khớp đúng Bảng A.3, kể cả chữ hoa, chữ thường và dấu cách
  (`Fiber optic`, `Bank transfer (automatic)`).
- Giá trị phân loại lạ không gây lỗi. `OneHotEncoder(handle_unknown="ignore")` mã hóa nó thành toàn số 0,
  trùng với mã của mức tham chiếu; scikit-learn chỉ phát cảnh báo. Ví dụ, khi thử trên mô hình triển
  khai, `Contract = "Three year"` cho phần one-hot giống hệt `Month-to-month`. `is_high_risk_contract`
  chỉ khác khi `PaymentMethod = Electronic check`. Với ba phương thức thanh toán còn lại, cả 35 cột sau
  mã hóa và xác suất dự đoán đều giống hệt hồ sơ `Month-to-month`. Vì vậy API cần kiểm tra miền giá trị
  trước khi dự đoán; bản demo hiện chưa chặn giá trị phân loại lạ (mục 6.6 của báo cáo).
- Dữ liệu huấn luyện luôn thỏa các ràng buộc ở mục A.3.2 bên trên (`No phone service`,
  `No internet service`). Hồ sơ vi phạm, ví dụ `InternetService = No` nhưng `StreamingTV = Yes`, chưa
  từng xuất hiện khi huấn luyện.
- Giá trị số ngoài miền quan sát (`tenure` > 72, `MonthlyCharges` ngoài 18,25–118,75) vẫn chạy được,
  nhưng rừng cây không ngoại suy: mọi giá trị vượt ngưỡng chia lớn nhất được xử lý như nhau.
- `TotalCharges` không nằm trong `feature_columns`. Nếu API nhận trường này thì mô hình triển khai cũng
  không dùng.

### A.3.6. Chất lượng dữ liệu

- **Giá trị thiếu:** chỉ có 11 ô `TotalCharges` chứa dấu cách. Cả 11 thuộc khách `tenure = 0` và cả 11
  có `Churn = No` (notebook `01a_eda_ibm.ipynb`).
- **Trùng lặp:** file gốc không có dòng trùng và `customerID` là duy nhất. Sau khi bỏ `customerID` và
  `TotalCharges`, 89 dòng thuộc 41 nhóm có cùng vector 18 đặc trưng (48 dòng là bản lặp về đặc trưng);
  21 nhóm trong số đó khác nhãn. 73 trong 89 dòng là khách có `tenure = 1`. Mỗi dòng có `customerID`
  riêng, nên đây là các khách khác nhau có hồ sơ giống nhau. Giao thức D2 chia IBM theo dòng.
- **Biến dư thừa:** `TotalCharges` (R² = 0,999 với `tenure × MonthlyCharges`). Ablation A1 đo tác động
  của việc giữ cột này (mục 5.2.6 của báo cáo).

## A.4. Iranian Churn (UCI id 563)

**Nguồn:** `data/raw/iranian-uci/Customer Churn.csv` · SHA-256 `90d5fb6bd163` · 3.150 dòng × 14 cột.

### A.4.1. Nguồn gốc

- Trang UCI: [Iranian Churn](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset) · DOI
  [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z) · license CC BY 4.0. Trích dẫn UCI đề nghị:
  "Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5JW3Z."
- File zip chính thức:
  [iranian+churn+dataset.zip](https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip).
  File `Customer Churn.csv` trong zip có cùng SHA-256 với file của nhóm (kiểm tra ngày 03/12/2026).
- Theo UCI, dữ liệu được lấy ngẫu nhiên từ cơ sở dữ liệu của một nhà mạng Iran trong 12 tháng. Mọi
  thuộc tính trừ `Churn` là dữ liệu tổng hợp của 9 tháng đầu. `Churn` là trạng thái của khách ở cuối
  tháng 12. Ba tháng ở giữa là khoảng đệm để lập kế hoạch giữ chân (planning gap).
- UCI có nhắc tới mã khách hàng ẩn danh (Anonymous Customer ID), nhưng file CSV không có cột ID.
- Ba tên cột trong file gốc chứa hai dấu cách liền nhau: `Call  Failure`, `Subscription  Length`,
  `Charge  Amount`. Code gộp khoảng trắng thừa (`_normalise_columns` trong `src/compare_datasets.py`,
  `load_iranian` trong `src/iranian_audit.py`), nên các bảng dưới dùng tên đã chuẩn hóa. Code khác đọc
  file gốc cũng phải xử lý như vậy.

### A.4.2. Các cột

Mọi đặc trưng là tổng hợp của 9 tháng đầu (theo UCI).

**Bảng A.6.** Từ điển cột Iranian Churn (toàn bộ 3.150 dòng của file gốc).

| Cột | Kiểu | Giá trị / miền | Ý nghĩa (theo UCI) | Vai trò trong mô hình | Ghi chú |
|---|---|---|---|---|---|
| `Call Failure` (gốc `Call  Failure`) | `int64`; số đếm | 0–36 | Số cuộc gọi bị lỗi | Đặc trưng số | |
| `Complains` | `int64`; nhị phân | `0` (2.909), `1` (241) | Có khiếu nại: `0` = không, `1` = có | Đặc trưng số (mã 0/1) | **Rủi ro rò rỉ theo thời gian** (mục A.4.4 bên dưới). Khớp "khiếu nại" của đề tài |
| `Subscription Length` (gốc `Subscription  Length`) | `int64`; số | 3–47 (tháng) | Tổng số tháng thuê bao | Đặc trưng số | Khớp "thời gian đăng ký" |
| `Charge Amount` (gốc `Charge  Amount`) | `int64`; thứ bậc | `0` (1.768), `1` (617), `2` (395), `3` (199), `4` (76), `5` (30), `6` (11), `7` (14), `8` (19), `9` (14), `10` (7) | Mức cước theo thang thứ bậc, `0` = thấp nhất | Đặc trưng số (giữ thứ tự) | Là bậc cước, không phải số tiền. UCI ghi thang 0–9 nhưng file có 7 dòng bằng `10`. Khớp "mức phí" |
| `Seconds of Use` | `int64`; số | 0–17.090 (giây) | Tổng số giây gọi | Đặc trưng số | 154 dòng bằng 0, trùng đúng các dòng `Frequency of use = 0`; r = 0,946 với `Frequency of use` |
| `Frequency of use` | `int64`; số đếm | 0–255 (cuộc gọi) | Tổng số cuộc gọi | Đặc trưng số | Khớp "tần suất sử dụng" |
| `Frequency of SMS` | `int64`; số đếm | 0–522 (tin nhắn) | Tổng số tin nhắn SMS | Đặc trưng số | r = 0,925 với `Customer Value` |
| `Distinct Called Numbers` | `int64`; số đếm | 0–97 | Số lượng số điện thoại khác nhau đã gọi (UCI: "total number of distinct phone calls") | Đặc trưng số | |
| `Age Group` | `int64`; thứ bậc | `1` (123), `2` (1.037), `3` (1.425), `4` (395), `5` (170) | Nhóm tuổi: `1` = trẻ nhất, `5` = lớn tuổi nhất | Đặc trưng số | Ánh xạ 1–1 với `Age` |
| `Tariff Plan` | `int64`; nhị phân | `1` (2.905), `2` (245) | Gói cước: `1` = trả theo mức dùng (pay as you go), `2` = theo hợp đồng (contractual) | Đặc trưng số (mã 1/2) | Khớp "gói cước" |
| `Status` | `int64`; nhị phân | `1` (2.368), `2` (782) | Trạng thái thuê bao: `1` = hoạt động, `2` = không hoạt động | Đặc trưng số (mã 1/2) | **Rủi ro rò rỉ theo thời gian** (mục A.4.4 bên dưới) |
| `Age` | `int64`; số | `15` (123), `25` (1.037), `30` (1.425), `45` (395), `55` (170) | Tuổi; UCI không mô tả thêm | Đặc trưng số | Chỉ có 5 giá trị, ánh xạ 1–1 với `Age Group` (1→15, 2→25, 3→30, 4→45, 5→55): cùng một thông tin. Cả hai cột đều được giữ |
| `Customer Value` | `float64`; số | 0–2.165,28 | Giá trị khách hàng đã được tính sẵn (UCI: "The calculated value of customer"); không công bố công thức | Đặc trưng số | **Rủi ro rò rỉ theo thời gian** (mục A.4.4 bên dưới); 132 dòng bằng 0 |
| `Churn` | `int64`; nhị phân | `0` (2.655), `1` (495) | `1` = rời mạng, `0` = không | **Nhãn** | Tỉ lệ churn 15,7% |

Xử lý trong code: mọi cột được ép sang số; 13 đặc trưng đi vào nhánh số; không có nhánh phân loại, không
có đặc trưng tạo thêm và không cột nào bị bỏ. Các mã nhị phân và thứ bậc (`Complains`, `Tariff Plan`,
`Status`, `Age Group`, `Charge Amount`) được dùng trực tiếp như số. Với biến nhị phân, cách này cho cùng
thông tin như mã hóa one-hot; với biến thứ bậc, nó giữ thứ tự các mức.

### A.4.3. Các cột khớp mô tả đề tài

Đề tài nêu năm nhóm thông tin: thời gian đăng ký, tần suất sử dụng, mức phí, khiếu nại và gói cước.
Iranian là bộ duy nhất có đủ năm nhóm (so sánh ba bộ ở Bảng A.9):

- **Thời gian đăng ký:** `Subscription Length` (tháng).
- **Tần suất sử dụng:** `Frequency of use` (số cuộc gọi); thêm `Seconds of Use`, `Frequency of SMS` và
  `Distinct Called Numbers`.
- **Mức phí:** `Charge Amount`, là bậc cước 0–10 chứ không phải số tiền.
- **Khiếu nại:** `Complains`, chỉ cho biết có hay không, không có số lần; có rủi ro rò rỉ theo thời gian
  (mục A.4.4 bên dưới).
- **Gói cước:** `Tariff Plan`, gồm hai loại.

### A.4.4. Cột có rủi ro rò rỉ dữ liệu theo thời gian

Theo mô tả của UCI, mọi đặc trưng là tổng hợp của 9 tháng đầu, còn nhãn đo ở cuối tháng 12, tức đặc
trưng có trước nhãn ba tháng. Tuy nhiên file CSV không có mốc thời gian (timestamp) cho từng dòng, nên
nhóm không tự kiểm chứng được điều này cho từng khách. Ba cột dưới đây cần thận trọng nhất vì ý nghĩa
của chúng có thể gắn với chính quá trình rời mạng. `src/iranian_audit.py` gắn cờ `semantic_review` cho
cả ba trong `results/dataset_runs/iranian/audit_report.json`.

**Bảng A.7.** Ba cột Iranian có rủi ro rò rỉ theo thời gian (bằng chứng tính trên toàn bộ 3.150 dòng;
thứ hạng độ quan trọng của RF theo mục 5.2.4 của báo cáo, lần chia seed 42).

| Cột | Vì sao cần thận trọng | Bằng chứng trong dữ liệu | Mức mô hình RF dựa vào cột |
|---|---|---|---|
| `Complains` | UCI không nói khiếu nại xảy ra vào tháng nào. Nếu khiếu nại được ghi nhận khi khách đã chuẩn bị rời mạng (sau tháng 9), cột này phản ánh kết quả chứ không phải dấu hiệu sớm | Hệ số tương quan Pearson với `Churn` là 0,532, cao nhất trong 13 cột. Tỉ lệ churn 83,0% khi `Complains = 1` (241 dòng), 10,1% khi `Complains = 0` | Hạng 1 theo độ quan trọng hoán vị (permutation importance), hạng 2 theo SHAP, hạng 5 theo MDI |
| `Status` | UCI không nói trạng thái được đo vào lúc nào. Trạng thái "không hoạt động" đo gần tháng 12 có thể là hệ quả của việc rời mạng | Tương quan 0,499. Tỉ lệ churn 47,3% khi `Status = 2` (782 dòng), 5,3% khi `Status = 1`. 121 trong 154 dòng không có cuộc gọi nào có `Status = 2` | Hạng 1 theo MDI và SHAP, hạng 2 theo hoán vị |
| `Customer Value` | UCI không công bố công thức. Về thời gian, UCI chỉ nói chung rằng mọi đặc trưng là tổng hợp của 9 tháng đầu, không mô tả riêng cột này; file cũng không có mốc thời gian để kiểm chứng. Nếu công thức thực tế dùng dữ liệu sau tháng 9, cột này mang thông tin tương lai | Tương quan −0,289 với `Churn`; r = 0,925 với `Frequency of SMS`; 132 dòng bằng 0 | Hạng 4 theo MDI; ngoài top 5 theo hoán vị và SHAP |

- Kiểm tra tự động không thấy cột nào là bản sao hay phần bù của nhãn (`direct_target_equal_features` và
  `direct_target_complement_features` đều rỗng trong `audit_report.json`). Kiểm tra này không phát hiện
  được rò rỉ theo thời gian.
- Chia theo nhóm (mục A.4.5 bên dưới) chỉ chặn rò rỉ do dòng trùng, không chặn rò rỉ theo thời gian.
- Cả ba cột được giữ trong mọi lần chạy. Snapshot `v1.0-results` không có thí nghiệm bỏ ba cột này.
- Nhóm chưa xác nhận được với chủ dữ liệu thời điểm ghi nhận của ba cột; mục 7.2 của báo cáo nêu đây là
  một hạn chế.
- Vì vậy, khi trích kết quả trên Iranian, cần nêu điều kiện: số liệu dựa trên mô tả của UCI rằng mọi
  đặc trưng đã có vào cuối tháng 9. Nếu điều này không đúng, hiệu năng khi dùng thực tế có thể thấp hơn.
- Tương quan và thứ hạng độ quan trọng ở Bảng A.7 chỉ là liên hệ thống kê, không chứng minh quan hệ nhân
  quả.

### A.4.5. Trùng lặp và chia theo nhóm

- 300 dòng là bản lặp hoàn toàn (cả 13 đặc trưng và nhãn) của một dòng đứng trước trong file.
- 162 nhóm có vector đặc trưng giống hệt nhau, gồm 476 dòng (314 dòng là bản lặp về đặc trưng). 14 nhóm
  trong số đó khác nhãn (64 dòng). Nhóm lớn nhất có 11 dòng (`audit_report.json`).
- Nếu chia theo dòng với seed 42, 71 dòng test có vector đặc trưng trùng với ít nhất một dòng train
  (`rowwise_seed_42_feature_overlap` trong `audit_report.json`).
- Vì vậy giao thức D2 chia Iranian theo nhóm: mỗi vector đặc trưng được băm thành một mã nhóm
  (`feature_groups` trong `src/compare_datasets.py`), và cả nhóm nằm trọn trong một tập.
  Cross-validation khi tinh chỉnh siêu tham số và khi hiệu chỉnh xác suất cũng chia theo nhóm.
- File không có cột ID, nên không phân biệt được bản sao của cùng một khách với hai khách có hồ sơ giống
  nhau. Nhóm không xóa dòng nào.

## A.5. Orange Telecom

**Nguồn:** `data/raw/orange-telecom/telecom_churn.csv` · SHA-256 `5d0aecc74b6f` · 3.333 dòng × 20 cột.

### A.5.1. Nguồn gốc và giới hạn

- Nhóm tải file từ bản sao (mirror) của khóa học mlcourse.ai:
  [telecom_churn.csv](https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/telecom_churn.csv),
  trong kho [Yorko/mlcourse.ai](https://github.com/Yorko/mlcourse.ai) (license của kho: CC BY-NC-SA 4.0).
  File trên mirror vẫn có cùng SHA-256 (kiểm tra ngày 03/12/2026).
- Ý nghĩa từng cột theo bảng đặc trưng của mlcourse.ai
  ([topic 2](https://mlcourse.ai/book/topic02/topic02_visual_data_analysis.html)).
- Tên "Orange Telecom" đến từ các bản sao trên Kaggle, ví dụ
  [mnassrib/telecom-churn-datasets](https://www.kaggle.com/datasets/mnassrib/telecom-churn-datasets);
  trang này không dẫn nguồn gốc của dữ liệu.
- Khi đối chiếu ngày 03/12/2026, cả 3.333 dòng của file trùng khớp, đúng thứ tự, với 3.333 dòng đầu của
  bộ `mlc_churn` (5.000 dòng) trong gói R `modeldata`
  ([modeldata::mlc_churn](https://modeldata.tidymodels.org/reference/mlc_churn.html); mục 3.1 của báo
  cáo). Tài liệu của gói ghi bộ này lấy từ phần mềm học máy MLC++ và trích ghi chú trong file nguồn rằng
  dữ liệu là "artificial based on claims similar to real world". Tài liệu gói R `C50`
  ([C50::churn](https://rdrr.io/rforge/C50/man/churn.html)) mô tả một bộ churn có cùng 19 biến dự báo,
  cùng nguồn MLC++ và tập train 3.333 mẫu.
- Trong file của nhóm, mỗi mã vùng `Area code` xuất hiện ở đủ 51 bang, nên `Area code` và `State` không
  nhất quán về địa lý.
- Kết luận: nguồn gốc, thời gian thu thập và license gốc của bộ này chưa xác minh được, và tài liệu duy
  nhất tìm được mô tả đây là dữ liệu nhân tạo. Bộ chỉ dùng làm benchmark cho thuật toán.

### A.5.2. Các cột

**Bảng A.8.** Từ điển cột Orange Telecom (toàn bộ 3.333 dòng của file gốc).

| Cột | Kiểu | Giá trị / miền | Ý nghĩa (theo mlcourse.ai) | Vai trò trong mô hình | Ghi chú |
|---|---|---|---|---|---|
| `State` | `object`; phân loại 51 mức | 51 mã bang hai chữ cái (50 bang và `DC`), mỗi mã có 34–106 dòng | Bang, viết tắt (ví dụ `KS` = Kansas) | Đặc trưng phân loại (one-hot, 50 cột) | Danh sách mã ở dưới bảng |
| `Account length` | `int64`; số | 1–243 | Thời gian khách đã ở với công ty | Đặc trưng số | Nguồn không nêu đơn vị (ngày hay tháng) |
| `Area code` | `int64` trong file; code đổi sang chuỗi | `415` (1.655), `510` (840), `408` (838) | Mã vùng của số điện thoại | Đặc trưng phân loại (one-hot) | Mỗi mã vùng có mặt ở cả 51 bang |
| `International plan` | `object`; nhị phân | `No` (3.010), `Yes` (323) | Có gói gọi quốc tế | Đặc trưng phân loại | |
| `Voice mail plan` | `object`; nhị phân | `No` (2.411), `Yes` (922) | Có gói hộp thư thoại | Đặc trưng phân loại | `Number vmail messages` > 0 khi và chỉ khi `Voice mail plan = Yes` |
| `Number vmail messages` | `int64`; số đếm | 0–51 | Số tin nhắn thoại | Đặc trưng số | |
| `Total day minutes` | `float64`; số | 0–350,8 | Tổng thời lượng gọi ban ngày (phút) | Đặc trưng số | |
| `Total day calls` | `int64`; số đếm | 0–165 | Tổng số cuộc gọi ban ngày | Đặc trưng số | |
| `Total day charge` | `float64`; số | 0–59,64 | Tổng cước gọi ban ngày | Đặc trưng số | ≈ 0,17 × `Total day minutes`, dư thừa (**) |
| `Total eve minutes` | `float64`; số | 0–363,7 | Tổng thời lượng gọi buổi tối (phút) | Đặc trưng số | |
| `Total eve calls` | `int64`; số đếm | 0–170 | Tổng số cuộc gọi buổi tối | Đặc trưng số | |
| `Total eve charge` | `float64`; số | 0–30,91 | Tổng cước gọi buổi tối | Đặc trưng số | ≈ 0,085 × `Total eve minutes`, dư thừa (**) |
| `Total night minutes` | `float64`; số | 23,2–395,0 | Tổng thời lượng gọi ban đêm (phút) | Đặc trưng số | |
| `Total night calls` | `int64`; số đếm | 33–175 | Tổng số cuộc gọi ban đêm | Đặc trưng số | |
| `Total night charge` | `float64`; số | 1,04–17,77 | Tổng cước gọi ban đêm | Đặc trưng số | ≈ 0,045 × `Total night minutes`, dư thừa (**) |
| `Total intl minutes` | `float64`; số | 0–20,0 | Tổng thời lượng gọi quốc tế (phút) | Đặc trưng số | |
| `Total intl calls` | `int64`; số đếm | 0–20 | Tổng số cuộc gọi quốc tế | Đặc trưng số | |
| `Total intl charge` | `float64`; số | 0–5,4 | Tổng cước gọi quốc tế | Đặc trưng số | ≈ 0,27 × `Total intl minutes`, dư thừa (**) |
| `Customer service calls` | `int64`; số đếm | `0` (697), `1` (1.181), `2` (759), `3` (429), `4` (166), `5` (66), `6` (22), `7` (9), `8` (2), `9` (2) | Số cuộc gọi tới tổng đài chăm sóc khách hàng | Đặc trưng số | Không đồng nghĩa với khiếu nại |
| `Churn` | `bool`; nhị phân | `False` (2.850), `True` (483) | `True` = công ty mất khách, `False` = giữ được khách | **Nhãn**: `True` → 1, `False` → 0 | Tỉ lệ churn 14,5% |

51 mã của `State`: `AK`, `AL`, `AR`, `AZ`, `CA`, `CO`, `CT`, `DC`, `DE`, `FL`, `GA`, `HI`, `IA`, `ID`,
`IL`, `IN`, `KS`, `KY`, `LA`, `MA`, `MD`, `ME`, `MI`, `MN`, `MO`, `MS`, `MT`, `NC`, `ND`, `NE`, `NH`,
`NJ`, `NM`, `NV`, `NY`, `OH`, `OK`, `OR`, `PA`, `RI`, `SC`, `SD`, `TN`, `TX`, `UT`, `VA`, `VT`, `WA`,
`WI`, `WV`, `WY`.

(**) Mỗi cột `Total * charge` gần như tỉ lệ thuận với cột `Total * minutes` cùng khung giờ (`*` là
`day`, `eve`, `night` hoặc `intl`). Hệ số trong bảng là trung vị của tỉ số charge/minutes; nguồn không
nêu đơn vị tiền. Tương quan r ≈ 1,000 và R² ≥ 0,99998 cho cả bốn cặp (notebook `01c_eda_orange.ipynb`).
Cả tám cột đều được giữ trong giao thức. Theo mục 5.2.4 của báo cáo, `Total day charge` và
`Total day minutes` cùng nằm trong top 5 theo cả ba cách đo (MDI, hoán vị và SHAP), nên khi đọc độ quan
trọng cần coi hai cột này là một nguồn thông tin.

Xử lý trong code: không cột nào bị bỏ, không có đặc trưng tạo thêm. 15 cột vào nhánh số; 4 cột
(`State`, `Area code`, `International plan`, `Voice mail plan`) được mã hóa one-hot thành 50 + 2 + 1 + 1
= 54 cột, tổng cộng 69 cột.

## A.6. Ánh xạ thông tin của đề tài sang ba bộ dữ liệu

**Bảng A.9.** Cột tương ứng với năm nhóm thông tin của đề tài.

| Thông tin trong đề tài | IBM Telco | Iranian Churn | Orange Telecom |
|---|---|---|---|
| Thời gian đăng ký | `tenure` (tháng) | `Subscription Length` (tháng) | `Account length` (không rõ đơn vị) |
| Tần suất sử dụng | Không có | `Frequency of use`, `Seconds of Use`, `Frequency of SMS`, `Distinct Called Numbers` | Các cột `Total * calls` và `Total * minutes` |
| Mức phí | `MonthlyCharges` (`TotalCharges` bị bỏ) | `Charge Amount` (bậc 0–10) | Các cột `Total * charge` |
| Khiếu nại | Không có | `Complains` (có/không) | Không có; `Customer service calls` chỉ là số cuộc gọi tổng đài |
| Gói cước | `Contract`, `InternetService`, `PhoneService`, `MultipleLines` và sáu dịch vụ cộng thêm | `Tariff Plan` | `International plan`, `Voice mail plan` |
| Thông tin khác | `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PaperlessBilling`, `PaymentMethod` | `Call Failure`, `Age`, `Age Group`, `Status`, `Customer Value` | `State`, `Area code`, `Number vmail messages` |

## A.7. Kiểm tra lại

- SHA-256 đầy đủ, khớp `src/download_data.py`, `data/raw/**/README.md` và `results/reproduce_log.json`:
- IBM Telco: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- Iranian Churn: `90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1`
- Orange Telecom: `5d0aecc74b6feda887e9d2735363d51ff671b373153863562b7bbfb36464e0a4`
- Kiểm tra hash cả ba file: `python -m src.download_data --check-only`.
- Tính lại miền giá trị của một bộ (ví dụ Iranian; với IBM cần ép `TotalCharges` bằng
  `pd.to_numeric(..., errors="coerce")` trước khi lấy min–max):

```python
import pandas as pd

df = pd.read_csv("data/raw/iranian-uci/Customer Churn.csv")
df.columns = df.columns.str.strip().str.replace(r"\s+", " ", regex=True)
for col in df.columns:
    s = df[col]
    if s.nunique() <= 12:
        print(col, s.dtype, s.value_counts().sort_index().to_dict())
    elif s.dtype == object:
        print(col, s.dtype, s.nunique(), "giá trị khác nhau")
    else:
        print(col, s.dtype, s.min(), s.max())
```
