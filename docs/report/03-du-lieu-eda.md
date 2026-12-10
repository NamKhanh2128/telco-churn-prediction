# Chương 3. Dữ liệu và phân tích khám phá

> Phụ trách: Quách Nguyễn Quỳnh Anh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Chương này mô tả ba bộ dữ liệu khách hàng rời mạng (churn) của đề tài, nguồn gốc và giới hạn của từng bộ, cùng
kết quả phân tích khám phá dữ liệu (Exploratory Data Analysis, EDA). Các vấn đề EDA phát hiện, gồm mất cân bằng
nhãn (class imbalance), biến dư thừa (redundant feature), dòng trùng (duplicate row) và rủi ro rò rỉ dữ liệu
(data leakage) theo thời gian, dẫn tới các quyết định xử lý dữ liệu tóm tắt ở mục 3.6.

**Nguồn số liệu.** Thống kê mô tả lấy từ ba notebook `notebooks/01a_eda_ibm.ipynb`, `01b_eda_iranian.ipynb`,
`01c_eda_orange.ipynb` (gọi tắt `01a`, `01b`, `01c`), nơi vẽ Hình 3.1–3.7; số nào notebook không in sẵn được tính
lại bằng pandas trên `data/raw/` ngày 03/12/2026. Kết quả kiểm tra (audit) bộ Iranian lấy từ
`results/dataset_runs/iranian/audit_report.json` và `stability_runs.csv`, do `src/iranian_audit.py` ghi trong lần
chạy tái lập ngày 02/12/2026 trên commit `90dd7dc`. Số liệu mô hình lấy từ bản tổng hợp kết quả
`reports/results_snapshot.md` (gọi tắt là snapshot) của tag `v1.0-results`. Thống kê mô tả tính trên toàn bộ dữ
liệu, gồm cả các dòng về sau thuộc tập test; chúng không đi vào huấn luyện, nhưng có ít nhất một đặc trưng
(feature) được thiết kế dựa trên chúng (`is_high_risk_contract`, mục 3.3.2).

## 3.1. Nguồn gốc ba bộ dữ liệu

Theo quyết định D1 của nhóm (03/12/2026), IBM Telco là bộ dữ liệu chính; Iranian Churn và Orange Telecom là hai
bộ benchmark độc lập, dùng để kiểm tra các kết luận trên IBM có tổng quát hóa hay không. Iranian là bộ có đặc
trưng khớp nhất với năm yếu tố mà đề tài nêu (Bảng 3.2). Ba bộ luôn được huấn luyện và đánh giá riêng.

**IBM Telco.** Đây là bộ dữ liệu mẫu của IBM (IBM Sample Data Sets) về một công ty viễn thông hư cấu
(fictional); mỗi dòng là một khách, cột nhãn (label) `Churn` cho biết khách đã rời đi trong tháng gần nhất hay
chưa [@ibmtelco]. Nhóm dùng file `WA_Fn-UseC_-Telco-Customer-Churn.csv` của bản trên Kaggle. Trang này ghi giấy
phép "Data files © Original Authors" và yêu cầu đăng nhập, nên `src/download_data.py` để IBM ở chế độ tải thủ
công. File trùng từng byte với `data/Telco-Customer-Churn.csv` trong kho GitHub `IBM/telco-customer-churn-on-icp4d`
của IBM; kho ghi giấy phép Apache 2.0 cho phần mã ("code pattern") [@ibmtelco], và nhóm không tìm thấy giấy phép
riêng cho dữ liệu. Vì công ty là hư cấu, kết quả trên IBM không tự động đúng với một nhà mạng thật (mục 7.2).

**Iranian Churn (UCI, mã 563).** Bộ được đưa lên UCI Machine Learning Repository năm 2020 với giấy phép CC BY 4.0
[@uci563iranian]. Theo UCI, dữ liệu được lấy ngẫu nhiên từ cơ sở dữ liệu của một công ty viễn thông Iran trong 12
tháng: mọi thuộc tính trừ `Churn` là số liệu tổng hợp của 9 tháng đầu, `Churn` là trạng thái của khách ở cuối
tháng 12, ba tháng ở giữa là khoảng đệm để lập kế hoạch giữ chân (planning gap). UCI có nhắc tới mã khách hàng ẩn
danh nhưng file CSV không có cột này, và không ghi tác giả hay bài báo giới thiệu bộ dữ liệu. Keramati và cộng sự
[@keramati2014improved] mô tả dữ liệu 3.150 khách của một công ty di động Iran, lấy ngẫu nhiên từ cơ sở dữ liệu
tổng đài trong 12 tháng, có 495 khách rời mạng và phần lớn thuộc tính trùng tên với bộ UCI (không có `Age` và
`Customer Value`). Nhiều khả năng đây là cùng một nguồn, nhưng UCI không xác nhận. `src/download_data.py` tải
file zip chính thức của UCI.

**Orange Telecom.** Nhóm tải `telecom_churn.csv` từ kho học liệu mlcourse.ai [@orangetelecom]. Kho ghi giấy phép
CC BY-NC-SA 4.0 cho nội dung khóa học nhưng không ghi nguồn hay giấy phép riêng của tệp, và bài học dùng tệp này
không nêu tên nhà mạng. Tên "Orange Telecom" đến từ các bản phân phối lại, ví dụ một bộ trên Kaggle có phụ đề
"Cleaned Orange Telecom Customer Churn Dataset" [@mnassri2019telecom]; nhóm không tìm thấy tài liệu nào của nhà
mạng Orange xác nhận nguồn này. Khi đối chiếu ngày 03/12/2026, cả 3.333 dòng của tệp trùng khớp, đúng thứ tự, với
3.333 dòng đầu của bộ `mlc_churn` (5.000 dòng) trong gói R `modeldata`. Tài liệu của gói ghi bộ này lấy từ phần
mềm học máy MLC++ và trích ghi chú rằng dữ liệu là "artificial based on claims similar to real world"
[@kuhn2026modeldata]. Ba mã vùng `408`, `415` và `510` cũng xuất hiện ở cả 51 bang, nên `Area code` và `State`
không nhất quán về địa lý. Như vậy, nguồn gốc, thời gian thu thập và giấy phép gốc của bộ này không xác minh
được, và tài liệu duy nhất tìm được mô tả đây là dữ liệu nhân tạo. Orange chỉ dùng làm benchmark cho thuật toán,
không dùng để rút kết luận về hành vi khách hàng; tên "Orange Telecom" được giữ để khớp với code và các chương
khác.

**Kiểm tra SHA-256.** `DATASET_SPECS` trong `src/download_data.py` lưu giá trị băm (hash) SHA-256 của ba file;
hàm `verify_file_sha256` kiểm tra file sau khi tải, và lệnh `python -m src.download_data --check-only` kiểm tra
lại cả ba file. `src/reproduce.py` ghi giá trị băm vào `results/reproduce_log.json` ở mỗi lần chạy; snapshot ghi
12 ký tự đầu: IBM `16320c9c1ec7`, Orange `5d0aecc74b6f`, Iranian `90d5fb6bd163`. Ngày 03/12/2026, giá trị băm của
ba file trong `data/raw/` và của bản tải lại từ kho GitHub của IBM, file zip của UCI và mirror mlcourse.ai đều
khớp `DATASET_SPECS`.

**Bảng 3.1.** Tổng quan ba bộ dữ liệu (toàn bộ file gốc; kích thước train / validation / test theo lần chia
seed 42). Nguồn: notebook `01a`–`01c`, `audit_report.json`, `metadata.json`, snapshot (phần đầu và §3); số dòng
lặp vector đặc trưng của IBM và Orange tính lại trên `data/raw/`.

| Thuộc tính | IBM Telco | Iranian Churn | Orange Telecom |
|---|---|---|---|
| Vai trò (D1) | Bộ chính | Benchmark độc lập | Benchmark độc lập |
| Nguồn | Dữ liệu mẫu của IBM (công ty hư cấu), bản Kaggle | UCI, mã 563 (2020) | Mirror mlcourse.ai; trùng 3.333 dòng đầu của `mlc_churn` (MLC++) |
| Giấy phép | Không ghi cho dữ liệu (Kaggle: "Data files © Original Authors") | CC BY 4.0 | Chưa rõ (kho mlcourse.ai: CC BY-NC-SA 4.0) |
| Số dòng | 7.043 | 3.150 | 3.333 |
| Số cột trong file | 21 | 14 | 20 |
| Số đặc trưng đưa vào mô hình | 18 | 13 | 19 |
| Đặc trưng số / phân loại | 3 / 15 (pipeline thêm 6 đặc trưng số) | 13 / 0 | 15 / 4 |
| Khách rời mạng | 1.869 (26,5%) | 495 (15,7%) | 483 (14,5%) |
| Giá trị thiếu | 11 ô `TotalCharges` chỉ chứa một dấu cách | 0 | 0 |
| Dòng trùng hoàn toàn | 0 | 300 | 0 |
| Dòng lặp vector đặc trưng | 48 | 314 | 0 |
| Cách chia dữ liệu | Theo dòng, phân tầng theo nhãn (stratified) | Chia theo nhóm (group-aware split), phân tầng theo nhãn | Theo dòng, phân tầng theo nhãn |
| Train / validation / test | 4.929 / 1.057 / 1.057 | 2.244 / 454 / 452 | 2.333 / 500 / 500 |

Ghi chú: số đặc trưng số và phân loại đếm theo cách code xử lý (`metadata.json`): `SeniorCitizen` (0/1) vào nhánh
số; mọi cột của Iranian, kể cả mã nhị phân và thứ bậc, được dùng như số; `Area code` được đổi sang chuỗi và mã hóa
như biến phân loại. "Dòng lặp vector đặc trưng" là dòng có cùng giá trị ở mọi đặc trưng với một dòng đứng trước,
không xét nhãn; với IBM, không tính `customerID` và `TotalCharges`.

**Bảng 3.2.** Cột tương ứng với năm yếu tố mà đề tài nêu (theo mô tả cột của từng nguồn).

| Yếu tố trong đề tài | IBM Telco | Iranian Churn | Orange Telecom |
|---|---|---|---|
| Thời gian đăng ký | `tenure` (tháng) | `Subscription Length` (tháng) | `Account length` (nguồn không nêu đơn vị) |
| Tần suất sử dụng | Không có | `Frequency of use`, `Seconds of Use`, `Frequency of SMS`, `Distinct Called Numbers` | Số cuộc gọi và số phút theo bốn khung giờ |
| Mức phí | `MonthlyCharges` (`TotalCharges` bị bỏ, mục 3.3.3) | `Charge Amount` (bậc cước 0–10) | Cước theo bốn khung giờ (`Total * charge`) |
| Khiếu nại | Không có | `Complains` (có/không) | Không có; gần nhất là `Customer service calls` |
| Gói cước | `Contract`, `InternetService`, `PhoneService` và các dịch vụ cộng thêm | `Tariff Plan` | `International plan`, `Voice mail plan` |

## 3.2. Mất cân bằng nhãn

Khách rời mạng chiếm 26,5% ở IBM, 15,7% ở Iranian và 14,5% ở Orange (§3): cứ một khách rời mạng thì có 2,8; 5,4
và 5,9 khách ở lại (Bảng 3.1). Hình 3.1 minh họa cho IBM; hình của hai bộ còn lại là
`figures/eda/iranian_class_balance.png` và `figures/eda/orange_class_balance.png`.

![Hình 3.1. Phân bố nhãn của IBM Telco trên toàn bộ 7.043 khách: 5.174 khách ở lại (73,5%) và 1.869 khách rời mạng (26,5%).](../../figures/eda/ibm_class_balance.png)

*Hình 3.1. Phân bố nhãn của IBM Telco trên toàn bộ 7.043 khách: 5.174 khách ở lại (73,5%) và 1.869 khách rời mạng (26,5%).*

Vì vậy độ chính xác (Accuracy) dễ gây hiểu lầm. Mô hình cơ sở (baseline) Dummy luôn đoán "ở lại"
(`DummyClassifier(strategy='most_frequent')`) vẫn đạt Accuracy 0,735 trên tập test IBM, 0,843 trên Iranian và
0,856 trên Orange, với độ phủ (Recall) của lớp rời mạng bằng 0 (§5). Trên Orange, k láng giềng gần nhất
(k-Nearest Neighbors, KNN) ở ngưỡng quyết định (decision threshold) 0,5 đạt Accuracy 0,862 nhưng Recall chỉ
0,042, tức bắt được 3 trong 72 khách rời mạng của tập test (§5); đây là hiệu ứng của điểm vận hành, không phản
ánh khả năng xếp hạng của KNN (mục 5.4). Trên dữ liệu mất cân bằng, các độ đo tổng hợp như Accuracy phụ thuộc vào
phân bố lớp và có thể che giấu việc bỏ sót lớp thiểu số [@he2009learning].

Nhóm dùng diện tích dưới đường PR (Average Precision, PR-AUC), viết tắt AP, làm tiêu chí chính. Mức cơ sở của AP
bằng tỉ lệ lớp dương [@saito2015precision]: AP của Dummy là 0,265 trên IBM, 0,157 trên Iranian và 0,144 trên
Orange, còn ROC-AUC luôn là 0,500 (§5). Vì vậy không nên so trực tiếp AP giữa các bộ: AP 0,665 của rừng ngẫu
nhiên (Random Forest, RF) trên IBM gấp khoảng 2,5 lần mức cơ sở, còn AP 0,768 của RF trên Orange gấp khoảng 5,3
lần (§3, §5). Mất cân bằng nhãn dẫn tới bốn quyết định (mục 4.1, 4.4): (1) chia 70/15/15 với seed 42, phân tầng
theo nhãn (Iranian chia theo nhóm, mục 3.5.2), nên tỉ lệ rời mạng ở tập test gần như không đổi: 26,5%, 15,7% và
14,4% (AP của Dummy; §5); (2) tinh chỉnh siêu tham số (hyperparameter tuning) bằng `RandomizedSearchCV` với
kiểm định chéo 5 phần (5-fold cross-validation, CV) theo AP (`PRIMARY_SCORING = 'average_precision'`); (3) dùng
trọng số lớp (`class_weight`), còn SMOTE chỉ có trong ablation A2; (4) chọn ngưỡng trên tập validation theo chi
phí giả định thay vì dùng 0,5.

## 3.3. IBM Telco

### 3.3.1. Đặc trưng

Ngoài mã khách `customerID` và nhãn `Churn`, file có 19 cột chia ba nhóm theo mô tả của bộ dữ liệu [@ibmtelco]:
nhân khẩu học (4 cột, như `gender`, `SeniorCitizen`), dịch vụ đã đăng ký (9 cột, như `PhoneService`,
`InternetService`, `TechSupport`) và tài khoản (6 cột: `tenure` là số tháng gắn bó, `Contract`, `PaperlessBilling`,
`PaymentMethod`, `MonthlyCharges`, `TotalCharges`). Giao thức chính bỏ `customerID` và `TotalCharges`, còn 18 đặc
trưng gồm 3 cột số (`tenure`, `MonthlyCharges`, `SeniorCitizen`) và 15 cột phân loại; pipeline thêm 6 đặc trưng
tính theo từng dòng (mục 4.1). IBM không có cột về tần suất sử dụng hay khiếu nại (Bảng 3.2).

### 3.3.2. Các nhóm khách có tỉ lệ rời mạng khác nhau

Tỉ lệ dưới đây lấy từ Hình 3.2–3.3 (notebook `01a`) hoặc tính lại trên `data/raw/`; n là số khách của nhóm.

- **Hợp đồng (`Contract`):** 42,7% khách dùng hợp đồng theo tháng rời mạng (n = 3.875), so với 11,3% ở hợp đồng
  một năm (n = 1.473) và 2,8% ở hợp đồng hai năm (n = 1.695). Hợp đồng theo tháng chiếm 55,0% số khách nhưng 88,6%
  số khách rời mạng.
- **Thời gian gắn bó (`tenure`, 0–72 tháng):** trung vị (median) 10 tháng ở khách rời mạng, 38 tháng ở khách ở
  lại; tỉ lệ rời mạng 47,4% ở nhóm 0–12 tháng (n = 2.186) và 9,5% ở nhóm 49–72 tháng (n = 2.239).
- **Cước tháng (`MonthlyCharges`, 18,25–118,75):** trung vị 79,65 ở khách rời mạng, 64,43 ở khách ở lại; tỉ lệ
  rời mạng 11,6% khi cước dưới 40 (n = 1.837) và 35,5% khi cước từ 70 trở lên (n = 3.591). Nguồn không ghi
  đơn vị tiền tệ của cước; báo cáo quy ước là USD.
- **Internet (`InternetService`):** cáp quang 41,9% (n = 3.096), DSL 19,0% (n = 2.421), không dùng Internet 7,4%
  (n = 1.526); trung vị cước tháng của ba nhóm là 91,68; 56,15 và 20,15.
- **Thanh toán (`PaymentMethod`):** Electronic check 45,3% (n = 2.365), ba cách còn lại 15,2–19,1%. Khách vừa
  dùng hợp đồng theo tháng vừa trả bằng Electronic check (n = 1.850) rời mạng 53,7%; tổ hợp này là cơ sở của đặc
  trưng `is_high_risk_contract` (mục 4.1).
- **Các cột khác:** không dùng hỗ trợ kỹ thuật 41,6%, có dùng 15,2%; khách cao tuổi 41,7%, còn lại 23,6%; nữ
  26,9%, nam 26,2%. Mục 5.3 dùng `SeniorCitizen` và `gender` để kiểm tra công bằng của chính sách liên hệ (§10).

![Hình 3.2. Tỉ lệ rời mạng của IBM Telco theo `Contract`, `InternetService`, `PaymentMethod` và `TechSupport` (toàn bộ dữ liệu; n là số khách của nhóm).](../../figures/eda/ibm_categorical_churn.png)

*Hình 3.2. Tỉ lệ rời mạng của IBM Telco theo `Contract`, `InternetService`, `PaymentMethod` và `TechSupport` (toàn bộ dữ liệu; n là số khách của nhóm).*

![Hình 3.3. Phân bố `tenure` (hàng trên) và `MonthlyCharges` (hàng dưới) của IBM Telco theo nhãn: biểu đồ hộp (boxplot, trái) và mật độ (phải), toàn bộ dữ liệu.](../../figures/eda/ibm_numeric_distributions.png)

*Hình 3.3. Phân bố `tenure` (hàng trên) và `MonthlyCharges` (hàng dưới) của IBM Telco theo nhãn: biểu đồ hộp (boxplot, trái) và mật độ (phải), toàn bộ dữ liệu.*

Các yếu tố trên chồng lên nhau: 91,2% khách gắn bó 0–12 tháng dùng hợp đồng theo tháng (nhóm 49–72 tháng: 15,3%),
và 83,3% khách có cước từ 70 trở lên dùng cáp quang. Tỉ lệ ở từng dòng trên vì vậy không phải tác động riêng của
từng yếu tố. Đây là tương quan trên dữ liệu quan sát, không phải quan hệ nhân quả: dữ liệu không cho biết hợp đồng
theo tháng khiến khách rời đi hay khách sắp rời chọn hợp đồng theo tháng. RF cũng dựa nhiều vào các tín hiệu này:
`tenure`, `Contract` và `InternetService` nằm trong top 5 của cả ba cách đo độ quan trọng đặc trưng (feature
importance) là MDI, hoán vị (permutation) và SHAP (§9).

### 3.3.3. Giá trị thiếu, dòng trùng và biến dư thừa

**Giá trị thiếu.** 11 ô `TotalCharges` chỉ chứa một dấu cách; cả 11 ô thuộc đúng 11 khách có `tenure = 0` và đều
có `Churn = No` (notebook `01a`). Có thể đây là khách chưa tới kỳ thanh toán đầu tiên, nhưng nguồn không giải
thích. Code ép cột sang số (`pd.to_numeric(errors='coerce')`) nên các ô này thành giá trị thiếu; các cột khác
không thiếu giá trị.

**Dòng trùng.** File không có dòng trùng và `customerID` là duy nhất (notebook `01a`). Khi bỏ `customerID` và
`TotalCharges`, 89 dòng thuộc 41 nhóm có cùng vector 18 đặc trưng (48 dòng lặp, 0,7% dữ liệu), trong đó 21 nhóm
khác nhãn; 73 trong 89 dòng có `tenure = 1` (tính lại trên `data/raw/`). Mỗi dòng có `customerID` riêng, nên đây
là các khách khác nhau có hồ sơ đơn giản giống nhau; IBM vẫn được chia theo dòng (giao thức D2 của nhóm, mục 4.1.2).

**Biến dư thừa.** `TotalCharges` gần như bằng `tenure × MonthlyCharges`: tương quan Pearson giữa hai đại lượng là
0,9996, R² = 0,999 (notebook `01a`), trung vị độ lệch tương đối là 2,0% (tính lại trên `data/raw/`); cột này cũng
tương quan 0,826 với `tenure` (Hình 3.4). Giao thức chính vì vậy bỏ `TotalCharges` (`DROP_TOTAL_CHARGES = True`),
và loại luôn 11 ô thiếu. Ablation A1 giữ lại cột (`--keep-total-charges`): ROC-AUC và AP trên tập test của RF và
hồi quy logistic (Logistic Regression, LogReg) chỉ tăng không quá 0,004; AP của RF tăng từ 0,665 lên 0,668, của
LogReg từ 0,672 lên 0,676 (§3). Mức tăng này nhỏ hơn nhiều so với độ lệch chuẩn của AP qua 10 lần chia, 0,015 với
LogReg và 0,020 với RF (§7), nên bỏ cột không làm mất thông tin đáng kể (mục 5.2).

![Hình 3.4. IBM Telco: ma trận tương quan Pearson của các biến số và nhãn (trái); `TotalCharges` so với `tenure × MonthlyCharges`, đường đứt là y = x (phải). Tính trên 7.032 khách có `TotalCharges`, bỏ 11 ô trống.](../../figures/eda/ibm_totalcharges_redundancy.png)

*Hình 3.4. IBM Telco: ma trận tương quan Pearson của các biến số và nhãn (trái); `TotalCharges` so với `tenure × MonthlyCharges`, đường đứt là y = x (phải). Tính trên 7.032 khách có `TotalCharges`, bỏ 11 ô trống.*

## 3.4. Orange Telecom

Ngoài nhãn `Churn` (`True`/`False`), file có 19 đặc trưng: `State` (51 giá trị), `Account length` (1–243, nguồn
không nêu đơn vị), `Area code`, hai cờ gói cước (`International plan`, `Voice mail plan`), `Number vmail messages`,
12 cột số phút, số cuộc gọi và cước theo bốn khung giờ (ngày, tối, đêm, quốc tế) và `Customer service calls`, số
cuộc gọi tới tổng đài chăm sóc khách hàng. Bộ không có giá trị thiếu và không có dòng trùng (notebook `01c`).

![Hình 3.5. Tỉ lệ rời mạng của Orange theo `International plan`, `Voice mail plan` và `Customer service calls` (toàn bộ dữ liệu; các mức 7–9 cuộc gọi chỉ có 2–9 khách).](../../figures/eda/orange_categorical_churn.png)

*Hình 3.5. Tỉ lệ rời mạng của Orange theo `International plan`, `Voice mail plan` và `Customer service calls` (toàn bộ dữ liệu; các mức 7–9 cuộc gọi chỉ có 2–9 khách).*

Các tín hiệu chính (Hình 3.5, notebook `01c`; tỉ lệ theo ngưỡng tính lại trên `data/raw/`):

- **Gọi tổng đài:** tỉ lệ rời mạng 10,3–13,2% khi khách gọi 0–3 lần, rồi lên 45,8% ở lần thứ tư (n = 166). Khách
  gọi từ 4 lần trở lên (n = 267, 8,0% số khách) rời mạng 51,7%, so với 11,3% ở nhóm còn lại.
- **Gói quốc tế:** có gói 42,4% (n = 323), không có gói 11,5% (n = 3.010). Cả 60 khách có gói mà gọi quốc tế dưới
  3 cuộc đều rời mạng; 263 khách có gói còn lại rời mạng 29,3%.
- **Hộp thư thoại:** có gói 8,7% (n = 922), không có gói 16,7% (n = 2.411).
- **Gọi ban ngày:** trung vị `Total day minutes` là 217,6 phút ở khách rời mạng và 177,2 phút ở khách ở lại; trên
  250 phút, tỉ lệ rời mạng là 47,0% (154/328), từ 250 phút trở xuống là 10,9% (329/3.005).
- **Mã vùng:** 14,3–14,9% ở cả ba mã, gần như không phân biệt.

Tín hiệu nằm ở ngưỡng (lần gọi tổng đài thứ tư, trên 250 phút gọi ban ngày) và ở tương tác (gói quốc tế với số
cuộc gọi quốc tế), không theo đường thẳng: trong 15 cột số, tương quan Pearson với nhãn cao nhất chỉ là 0,209
(`Customer service calls`) và 0,205 (`Total day minutes`); cờ `International plan` mã hóa 0/1 đạt 0,260 (tính lại
trên `data/raw/`). Điều này khớp với kết quả mô hình ở mục 5.4: AP của RF
là 0,768 so với 0,391 của LogReg trên tập test seed 42 (§3), và 0,835 so với 0,465 khi lấy trung bình 10 lần
chia (§7). Đây vẫn chỉ là liên hệ thống kê: gọi tổng đài nhiều có thể đi kèm sự không hài lòng, nhưng dữ liệu
không ghi lý do của cuộc gọi.

**Biến dư thừa.** Mỗi cột `Total * charge` gần như tỉ lệ thuận với cột `Total * minutes` cùng khung giờ: tỉ số
cước/phút có trung vị 0,17; 0,085; 0,045 và 0,27 cho ngày, tối, đêm và quốc tế (tính lại trên `data/raw/`), và
tương quan Pearson của cả bốn cặp bằng 1,000 khi làm tròn 3 chữ số (notebook `01c`). Giao thức giữ cả tám cột, nên
độ quan trọng của cùng một nguồn thông tin bị chia cho hai cột: `Total day charge` và `Total day minutes` cùng
nằm trong top 5 của cả ba cách đo độ quan trọng của RF, cùng với `Customer service calls` và
`International plan` (§9). Khi đọc độ quan trọng, cần gộp hai cột của một cặp.

## 3.5. Iranian Churn

### 3.5.1. Đặc trưng và tín hiệu rời mạng

File có 14 cột số: nhãn `Churn` (1 = rời mạng) và 13 đặc trưng tổng hợp 9 tháng đầu [@uci563iranian]. Ngoài các
cột ứng với năm yếu tố của đề tài (Bảng 3.2), bộ có `Call Failure` (số cuộc gọi lỗi), `Age`, `Age Group` (nhóm
tuổi 1–5), `Status` (1 = hoạt động, 2 = không hoạt động) và `Customer Value` (giá trị khách hàng do nhà mạng tính,
không công bố công thức). `Tariff Plan` mã hóa 1 = trả theo mức dùng, 2 = theo hợp đồng; `Charge Amount` là bậc
cước, 0 là thấp nhất. Bộ không có giá trị thiếu (notebook `01b`).

![Hình 3.6. Tỉ lệ rời mạng của Iranian theo `Complains`, `Tariff Plan`, `Status` và `Age Group` (toàn bộ 3.150 dòng; n là số dòng của nhóm).](../../figures/eda/iranian_categorical_churn.png)

*Hình 3.6. Tỉ lệ rời mạng của Iranian theo `Complains`, `Tariff Plan`, `Status` và `Age Group` (toàn bộ 3.150 dòng; n là số dòng của nhóm).*

![Hình 3.7. Phân bố `Subscription Length`, `Frequency of use`, `Charge Amount` và `Seconds of Use` của Iranian theo nhãn (0 = ở lại, 1 = rời mạng): biểu đồ hộp, toàn bộ dữ liệu.](../../figures/eda/iranian_numeric_distributions.png)

*Hình 3.7. Phân bố `Subscription Length`, `Frequency of use`, `Charge Amount` và `Seconds of Use` của Iranian theo nhãn (0 = ở lại, 1 = rời mạng): biểu đồ hộp, toàn bộ dữ liệu.*

Các tín hiệu chính (Hình 3.6–3.7, notebook `01b`; tỉ lệ kết hợp và trung vị tính lại trên `data/raw/`):

- **Khiếu nại và trạng thái:** khách từng khiếu nại rời mạng 83,0% (n = 241), khách chưa khiếu nại 10,1%
  (n = 2.909); khách không hoạt động 47,3% (n = 782), khách đang hoạt động 5,3% (n = 2.368). Khách có cả hai cờ
  (n = 158) rời mạng 89,2%, và 429 trong 495 khách rời mạng (86,7%) có ít nhất một cờ.
- **Mức sử dụng:** trung vị `Frequency of use` là 25 cuộc gọi ở khách rời mạng so với 63 ở khách ở lại;
  `Seconds of Use` là 1.182 giây so với 3.530 giây.
- **Mức phí và gói cước:** 85,1% khách rời mạng ở bậc cước 0, so với 50,7% khách ở lại; không khách nào ở bậc
  5–10 rời mạng (n = 95). Gói trả theo mức dùng 16,8% (n = 2.905), gói theo hợp đồng 2,4% (n = 245).
- **Thời gian thuê bao và tuổi:** trung vị `Subscription Length` là 35 tháng ở cả hai nhóm (miền 3–47). Nhóm tuổi
  1 (n = 123) và 5 (n = 170) gần như không rời mạng (0,0% và 1,2%), các nhóm 2–4 ở mức 16,1–20,0%.

**Biến dư thừa và chất lượng dữ liệu.** `Age` ánh xạ một–một với `Age Group` (15, 25, 30, 45, 55 ứng với nhóm
1–5; r = 0,961); `Seconds of Use` và `Frequency of use` có r = 0,946; `Customer Value` và `Frequency of SMS` có
r = 0,925 (notebook `01b`). Theo mục 5.2, tương quan mạnh giữa các biến sử dụng là một trong hai lý do khiến MDI
và hoán vị xếp hạng đặc trưng lệch nhau trên Iranian (lý do còn lại là MDI thiên về biến liên tục nhiều giá trị):
tương quan hạng Spearman giữa hai cách xếp hạng chỉ là 0,308, so với 0,843 trên IBM (§9). UCI ghi `Charge Amount`
theo thang 0–9, nhưng 7 dòng có giá trị 10; nhóm giữ nguyên các dòng này.

### 3.5.2. Dòng trùng và chia theo nhóm

`src/iranian_audit.py` băm vector 13 đặc trưng của mỗi dòng thành một mã nhóm (`pd.util.hash_pandas_object`), đếm
dòng trùng và đo phần trùng giữa các tập khi chia theo dòng. Bảng 3.3 tóm tắt kết quả.

**Bảng 3.3.** Dòng trùng trong Iranian (3.150 dòng). Nguồn: `results/dataset_runs/iranian/audit_report.json` và
`stability_runs.csv` (lần chạy ngày 02/12/2026); số dòng thuộc nhóm trùng tính lại trên `data/raw/`.

| Chỉ số | Giá trị | Trường dữ liệu nguồn |
|---|---|---|
| Dòng trùng hoàn toàn (cả 13 đặc trưng và nhãn) | 300 (9,5%) | `exact_duplicate_rows` |
| Dòng lặp vector đặc trưng (không xét nhãn) | 314 | `feature_duplicate_rows` |
| Nhóm vector đặc trưng xuất hiện từ 2 lần | 162 nhóm, gồm 476 dòng (15,1%) | `duplicate_feature_groups` |
| Nhóm lớn nhất | 11 dòng | `largest_duplicate_feature_group` |
| Nhóm cùng vector đặc trưng nhưng khác nhãn | 14 nhóm, gồm 64 dòng (2,0%) | `conflicting_duplicate_feature_groups`, `rows_in_conflicting_duplicate_groups` |
| Chia theo dòng, seed 42: dòng test có bản trùng trong train | 71/473 (15,0%), thuộc 64 nhóm | `rowwise_seed_42_feature_overlap` |
| Chia theo dòng, seed 42: dòng test trùng validation; dòng validation trùng train | 22; 56 | `rowwise_seed_42_feature_overlap` |
| Chia theo dòng, 10 seed: dòng test có bản trùng trong train | 59–85 | `stability_runs.csv` |
| Chia theo nhóm, 10 seed: dòng test có bản trùng trong train | 0 | `stability_runs.csv` |

Một phép chia theo dòng dùng ở giai đoạn thử nghiệm trước (phân tầng 65/15/20, seed 42, tập test 630 dòng) cho
86/630 dòng test có bản trùng trong train. Báo cáo dùng số của `audit_report.json` (71/473), ứng với giao thức cuối
70/15/15.

Tính lại trên `data/raw/`: 3.150 dòng chỉ có 2.836 vector đặc trưng khác nhau, và phần lớn nhóm trùng có 2 dòng
(37 nhóm) hoặc 3 dòng (117 nhóm). 83,8% số dòng trong các nhóm trùng là khách có gọi điện và có `Customer Value`
dương, tức hồ sơ trùng tới từng giây gọi; điều này gợi ý bản ghi bị chép lặp hơn là hai khách giống nhau, nhưng
không có mã khách để kiểm chứng. 64 dòng của các nhóm khác nhãn đều có `Status = 2` và `Complains = 0`, 56 dòng
trong đó không có cuộc gọi nào: khách không hoạt động, hồ sơ giống hệt nhau nhưng người rời, người ở. Mô hình nào
cũng cho các dòng trong một nhóm cùng một xác suất, nên luôn đoán sai một phần các nhóm này (mục 7.2).

Nhóm không xóa dòng nào vì không biết dòng trùng là bản ghi lặp hay hai khách khác nhau. Thay vào đó, Iranian được
chia theo nhóm: các dòng cùng vector đặc trưng nằm trọn trong một tập, kể cả trong các fold của kiểm định chéo khi
tinh chỉnh siêu tham số và khi hiệu chỉnh xác suất (calibration), xem mục 4.1. Dòng trùng nằm ở cả tập train và
tập test là một dạng rò rỉ dữ liệu do không tách sạch hai tập [@kapoor2023leakage]: tập test khi đó không còn là
khách mô hình chưa thấy, nên điểm đánh giá có thể cao hơn hiệu năng khi triển khai [@kaufman2011leakage]. Trên bộ
này, chia theo dòng thực tế không làm điểm cao hơn: AP của RF qua 10 seed là 0,890 ± 0,034 khi chia theo dòng và
0,910 ± 0,022 khi chia theo nhóm (§4). Nhóm vẫn chia theo nhóm vì chỉ cách này bảo đảm tập test gồm khách chưa
thấy, không phải vì đã đo được mức thổi phồng (mục 5.4).

### 3.5.3. Rủi ro rò rỉ dữ liệu theo thời gian

Rò rỉ theo thời gian (temporal leakage) xảy ra khi mô hình dùng thông tin chưa có tại thời điểm dự đoán
[@kaufman2011leakage]. UCI ghi đặc trưng là tổng hợp tháng 1–9 và nhãn đo ở cuối tháng 12 [@uci563iranian], nhưng
file không có mốc thời gian (timestamp) cho từng dòng, nên điều này không kiểm chứng được cho từng khách (trường
`temporal_assumption` trong `audit_report.json`). `src/iranian_audit.py` gắn cờ `semantic_review` cho ba cột:

- **`Complains`:** tương quan với nhãn 0,532, cao nhất trong 13 cột. UCI không nói khiếu nại xảy ra vào tháng nào;
  nếu khiếu nại được ghi khi khách đã quyết định rời mạng, cột này phản ánh kết quả hơn là dấu hiệu sớm.
- **`Status`:** tương quan 0,499; 74,7% khách rời mạng có `Status = 2`, và 121 trong 154 khách không có cuộc gọi
  nào cũng vậy. Nếu trạng thái "không hoạt động" được đo gần tháng 12, cột này có thể là hệ quả của việc rời mạng.
- **`Customer Value`:** UCI không công bố công thức và khoảng thời gian tính; tương quan với nhãn là −0,289.

Tương quan với nhãn lấy từ `audit_report.json`; hai tỉ lệ của `Status` tính lại trên `data/raw/`. Audit không thấy
cột nào là bản sao hay phần bù của nhãn (`direct_target_equal_features` và `direct_target_complement_features` đều
rỗng), nhưng kiểm tra này không phát hiện được rò rỉ theo thời gian. `Status` và `Complains` nằm trong top 5 của
cả ba cách đo độ quan trọng của RF, còn `Customer Value` đứng hạng 4 theo MDI (§9); vì vậy AP 0,912 của RF trên
tập test Iranian (§3) có thể lạc quan nếu hai cờ này chưa có tại thời điểm dự đoán. Snapshot `v1.0-results` không
có thí nghiệm bỏ ba cột này, và nhóm chưa xác nhận được thời điểm ghi nhận của chúng với chủ dữ liệu (mục 7.2).
Kết quả trên Iranian vì vậy chỉ đúng nếu mô tả thời gian của UCI đúng.

## 3.6. Tóm tắt các quyết định xử lý dữ liệu

**Bảng 3.4.** Vấn đề phát hiện ở chương này, quyết định của nhóm và vị trí trong code (commit `90dd7dc`).

| Vấn đề | Quyết định | Nơi trong code |
|---|---|---|
| Ba bộ khác nguồn, khác lược đồ cột; Orange không rõ nguồn gốc | Đọc, huấn luyện và đánh giá riêng từng bộ; Orange chỉ là benchmark (D1) | `DATASET_PROFILES`, `load_dataset`, `run_dataset` (`src/compare_datasets.py`) |
| Cần chắc chắn dùng đúng phiên bản file | Kiểm tra SHA-256 khi tải; ghi giá trị băm vào log của mỗi lần chạy | `DATASET_SPECS`, `verify_file_sha256` (`src/download_data.py`); `src/reproduce.py` |
| Nhãn ở ba dạng (`Yes`/`No`, `True`/`False`, `1`/`0`); tên cột Iranian thừa dấu cách (`Call  Failure`); `customerID` chỉ là mã định danh | Ánh xạ nhãn về 1/0 và dừng nếu còn giá trị lạ; gộp khoảng trắng thừa; bỏ `customerID` | `load_raw_data` (`src/data_loader.py`); `load_dataset`, `_normalise_columns` (`src/compare_datasets.py`) |
| Mất cân bằng nhãn (14,5–26,5% khách rời mạng) | Chia 70/15/15 phân tầng theo nhãn, seed 42; tinh chỉnh siêu tham số theo AP; `class_weight`; chọn ngưỡng trên validation (mục 4.4) | `TEST_SIZE`, `VALIDATION_SIZE`, `PRIMARY_SCORING`, `DEFAULT_*_PARAMS` (`src/config.py`); `_split_data` (`src/compare_datasets.py`) |
| `TotalCharges` ≈ `tenure × MonthlyCharges`, kèm 11 ô trống | Bỏ cột khỏi giao thức chính; ablation A1 giữ cột và điền trung vị bên trong pipeline, chỉ học trên train | `DROP_TOTAL_CHARGES = True` (`src/config.py`); cờ `--keep-total-charges`; `pd.to_numeric(errors='coerce')`; `SimpleImputer` trong `build_preprocessor` (`src/preprocessing.py`) |
| Tín hiệu IBM nằm ở tổ hợp (hợp đồng theo tháng và Electronic check; cước so với thời gian gắn bó) | Thêm 6 đặc trưng tính theo từng dòng, không học tham số | `TelcoFeatureEngineer` (`src/preprocessing.py`) |
| Biến phân loại; `Area code` của Orange lưu dạng số nhưng là mã vùng | Mã hóa one-hot (`drop="first"`, `handle_unknown="ignore"`); đổi `Area code` sang chuỗi | `build_preprocessor` (`src/preprocessing.py`); `load_dataset` (`src/compare_datasets.py`) |
| Cặp biến dư thừa: cước và số phút (Orange); `Age` và `Age Group`, `Seconds of Use` và `Frequency of use` (Iranian) | Giữ nguyên; gộp từng cặp khi đọc độ quan trọng | Không xử lý riêng; độ quan trọng do `src/rf_analysis.py` tính (mục 5.2) |
| Iranian: 300 dòng trùng hoàn toàn, 14 nhóm cùng vector đặc trưng nhưng khác nhãn | Không xóa dòng; chia theo nhóm cho phép chia, CV khi tinh chỉnh siêu tham số và CV khi hiệu chỉnh xác suất | `feature_groups`, `_group_split_indices`, `cv_splitter`, `DuplicateGroupKFold` (`src/compare_datasets.py`); audit: `src/iranian_audit.py` |
| Iranian: `Complains`, `Status`, `Customer Value` có thể chưa có tại thời điểm dự đoán | Giữ cột, gắn cờ, nêu điều kiện khi báo cáo; chưa có ablation bỏ ba cột (mục 7.2) | Cờ `semantic_review` và mục `manual_review_required` trong `audit_report.json` (`src/iranian_audit.py`) |

## Nguồn trích dẫn của mục

- [@ibmtelco] IBM, "Telco customer churn," IBM sample data set, described in *IBM Cognos Analytics 11.1.x Documentation*, sample data modules. CSV file used: `WA_Fn-UseC_-Telco-Customer-Churn.csv`, Kaggle mirror "Telco Customer Churn" (blastchar), byte-identical to `data/Telco-Customer-Churn.csv` in the GitHub repository IBM/telco-customer-churn-on-icp4d. Accessed: Dec. 3, 2026. [Online]. Available: https://www.kaggle.com/datasets/blastchar/telco-customer-churn — https://www.kaggle.com/datasets/blastchar/telco-customer-churn (tài liệu IBM: https://www.ibm.com/docs/en/cognos-analytics/11.1.0?topic=samples-telco-customer-churn; kho của IBM: https://github.com/IBM/telco-customer-churn-on-icp4d)
- [@uci563iranian] "Iranian Churn," UCI Machine Learning Repository, dataset ID 563, 2020, license CC BY 4.0, doi: 10.24432/C5JW3Z. — https://doi.org/10.24432/C5JW3Z
- [@keramati2014improved] A. Keramati, R. Jafari-Marandi, M. Aliannejadi, I. Ahmadian, M. Mozaffari, and U. Abbasi, "Improved churn prediction in telecommunication industry using data mining techniques," *Applied Soft Computing*, vol. 24, pp. 994–1012, Nov. 2014, doi: 10.1016/j.asoc.2014.08.041. — https://doi.org/10.1016/j.asoc.2014.08.041
- [@orangetelecom] "Orange Telecom churn data set" (file `telecom_churn.csv`), mirror in the mlcourse.ai GitHub repository Yorko/mlcourse.ai (course content under CC BY-NC-SA 4.0; no separate source or licence for the data file). Accessed: Dec. 3, 2026. [Online]. Available: https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/telecom_churn.csv — https://github.com/Yorko/mlcourse.ai
- [@mnassri2019telecom] B. Mnassri, "Telecom churn dataset: Cleaned Orange Telecom customer churn dataset," Kaggle, Jul. 2019. Accessed: Dec. 3, 2026. [Online]. Available: https://www.kaggle.com/datasets/mnassrib/telecom-churn-datasets — https://www.kaggle.com/datasets/mnassrib/telecom-churn-datasets
- [@kuhn2026modeldata] M. Kuhn, "modeldata: Data sets useful for modeling examples," R package version 1.6.0, CRAN, Aug. 21, 2026, data set `mlc_churn`. [Online]. Available: https://CRAN.R-project.org/package=modeldata; documentation of `mlc_churn`: https://modeldata.tidymodels.org/reference/mlc_churn.html — https://CRAN.R-project.org/package=modeldata
- [@he2009learning] H. He and E. A. Garcia, "Learning from imbalanced data," *IEEE Transactions on Knowledge and Data Engineering*, vol. 21, no. 9, pp. 1263–1284, Sep. 2009, doi: 10.1109/TKDE.2008.239. — https://doi.org/10.1109/TKDE.2008.239
- [@saito2015precision] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, Mar. 2015, doi: 10.1371/journal.pone.0118432. — https://doi.org/10.1371/journal.pone.0118432
- [@kaufman2011leakage] S. Kaufman, S. Rosset, and C. Perlich, "Leakage in data mining: Formulation, detection, and avoidance," in *Proc. 17th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD '11)*, San Diego, CA, USA, Aug. 2011, pp. 556–563, doi: 10.1145/2020408.2020496. — https://doi.org/10.1145/2020408.2020496
- [@kapoor2023leakage] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, Art. no. 100804, Sep. 2023, doi: 10.1016/j.patter.2023.100804. — https://doi.org/10.1016/j.patter.2023.100804
