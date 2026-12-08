# Báo cáo tổng hợp chuyên môn — Quách Nguyễn Quỳnh Anh
**Đề tài:** Dự đoán khả năng khách hàng rời bỏ dịch vụ viễn thông (`Telco Customer Churn Prediction`) · **Nhánh:** `quynhanh/data-eda`  
**Phạm vi:** Tổng hợp kết quả thực hiện mảng Dữ liệu, EDA, Kiểm toán dữ liệu, Tổng quan tài liệu, Từ điển dữ liệu và Hạn chế.

## 1. Sản phẩm kỹ thuật & Kết quả kiểm thử
| Hạng mục | Tệp / Kết quả chính | Trạng thái |
|---|---|---|
| Tải & kiểm tra SHA-256 | `src/download_data.py`, `tests/test_download.py` (`11` test offline); `python -m src.download_data --check-only` đạt `[OK]` cả 3 bộ | Hoàn thành (`5f81e56`) |
| Toàn bộ unit test dự án | `python -m pytest -q` đạt **`31 passed in 3.53s`** (`11` test tải dữ liệu + `20` test pipeline/leakage) | Đạt |
| Nguồn gốc, License & Citation | `data/raw/README.md`, `iranian-uci/README.md` (DOI + Jafari-Marandi et al., 2020), `orange-telecom/README.md` (ghi rõ hạn chế license) | Hoàn thành (`1ede498`) |
| Audit dữ liệu & Notebook EDA | `01a_eda_ibm.ipynb` (`15` cells, `749 KB`), `01b_eda_iranian.ipynb` (`15` cells, `971 KB`), `01c_eda_orange.ipynb` (`11` cells, `531 KB`), `0` lỗi; `12` hình PNG `150 dpi` tại `figures/eda/` | Hoàn thành (`ded3a38`) |

## 2. Tổng quan nghiên cứu liên quan (Chương 2 — Rà soát 5+1 tài liệu)
Bốn lỗi phương pháp phổ biến từ các nghiên cứu trước định hướng thiết kế pipeline của nhóm: **(1)** áp dụng SMOTE/imputation/scaling trước khi chia tập gây rò rỉ dữ liệu (+13.1 điểm % F1 ảo); **(2)** giữ biến dư thừa tất định làm lệch SHAP/feature importance; **(3)** dùng Accuracy trên dữ liệu mất cân bằng và không hiệu chuẩn xác suất trước khi ra quyết định; **(4)** chọn ngưỡng cứng `0.5` thay vì ngưỡng gắn với chi phí giữ chân ($FP$) và mất khách hàng ($FN$).

| # | Tài liệu (Tác giả, Năm) | Nơi đăng & Loại | Phát hiện chính & Hạn chế / Cách nhóm sử dụng |
|---|---|---|---|
| 1 | *Hidden Costs of 99% Accuracy: Trustworthiness Audit* (2026) | `arXiv:2610.00118` (*Preprint*) | Vạch trần SMOTE leakage (+13.1 pp F1, 36% mẫu tổng hợp nội suy từ test), dư thừa `TotalCharges` ($R^2=0.999$), lỗi calibration; dùng làm khung kiểm toán cho nhóm |
| 2 | *Comprehensive Analysis of Churn Prediction* — Chen et al. (2025) | CAIT 2025 & `arXiv:2509.22654` (*Conference, Peer-reviewed*) | Baseline IBM Telco: LogReg (`Acc 0.7318`, `F1 0.6129`), RF (`0.7270`, `0.6011`), MLP (`0.8226`, `0.8209`); thiếu chi tiết validation/seed nên đối chiếu thận trọng |
| 3 | *Adaptive Ensemble Learning for Churn* — Shaikhsurab & Magadum (2024) | `arXiv:2408.16284` (*Preprint*) | Stacking XGBoost/LightGBM/LSTM/MLP/SVM đạt `>99%` Acc nhưng thiếu kiểm toán rò rỉ tiền xử lý → không dùng số `99%` để so sánh trực tiếp |
| 4 | *e-Profits: Business-Aligned Metric* — Manzoor et al. (2025/2026) | *Int. J. Data Sci. Anal.* 22(1) (*Journal, Peer-reviewed*) | Kết hợp CLV, Kaplan–Meier retention và chi phí chiến dịch; cho thấy thứ hạng mô hình đổi khác khi đánh giá theo ROI thực tế |
| 5 | *A Survey on Churn Analysis* — Ahn et al. (2020) | *IEEE Access* 8, pp. 220816–220839 (*Journal, Peer-reviewed*) | Tổng hợp taxonomy định nghĩa churn, nhóm đặc trưng (nhân khẩu học, CDR, cước, CSKH), mô hình ML và độ đo cho dữ liệu lệch lớp |
| 6 | *Random Forests* — Leo Breiman (2001) *(Nền tảng)* | *Machine Learning* 45(1), pp. 5–32 (*Journal, Peer-reviewed*) | Chứng minh hội tụ sai số tổng quát hóa bằng bagging + chọn ngẫu nhiên đặc trưng, OOB error và Variable Importance |

## 3. Thống kê tổng hợp 3 bộ dữ liệu, EDA & Audit (Chương 3)
| Bộ dữ liệu | Kích thước | Thiếu / Trùng | Tỷ lệ Churn | Nguồn, License & SHA-256 (8 ký tự đầu) | Vai trò trong nghiên cứu |
|---|---|---|---|---|---|
| **IBM Telco** (`WA_Fn-UseC_-...csv`) | `7,043` × `21` | `11` ô trống `TotalCharges` (`tenure=0`), `0` trùng | **`26.54%`** (`1,869`/`7,043`) | IBM Sample / Kaggle `blastchar` (mẫu nghiên cứu; repo kèm Apache 2.0) · `16320c9c` | **Dataset chính** (so sánh 7 mô hình, SHAP, ngưỡng chi phí) |
| **Orange Telecom** (`telecom_churn.csv`) | `3,333` × `20` | `0` thiếu, `0` trùng | **`14.49%`** (`483`/`3,333`) | Mirror `mlcourse.ai` (`CC BY-NC-SA 4.0`; thiếu license gốc Orange/BigML) · `5d0aecc7` | **Benchmark phụ định lượng** (kiểm chứng ngưỡng phi tuyến cho RF) |
| **Iranian Churn** (`Customer Churn.csv`) | `3,150` × `14` | `0` thiếu, **`300` dòng trùng hoàn toàn** | **`15.71%`** (`495`/`3,150`) | UCI #563 (`CC BY 4.0`, Jafari-Marandi et al. 2020) · `90d5fb6b` | **Đối chứng hành vi & Audit rò rỉ** (khớp mô tả đề tài, chia group-aware) |

**Các phát hiện EDA & Audit trọng tâm $\rightarrow$ Hệ quả mô hình:**
- **Mất cân bằng nhãn (`14.49%`–`26.54%`):** Không dùng Accuracy làm tiêu chí chính; đánh giá bằng `F1 (churn)`, `Recall`, `PR-AUC (AP)`, `ROC-AUC`, dùng `class_weight="balanced"` và chọn ngưỡng trên tập `validation` (không áp SMOTE trước chia tập).
- **Giá trị thiếu trên IBM (`11` ô `TotalCharges`):** Toàn bộ rơi vào khách hàng mới (`tenure == 0`) $\rightarrow$ đặt `SimpleImputer(strategy="median")` bên trong `ColumnTransformer` (fit thuần trên `train`), tránh rò rỉ thống kê từ `val/test`.
- **Biến dư thừa tất định:** Trên IBM, `TotalCharges ≈ tenure × MonthlyCharges` với $r = 0.999560$, **$R^2 = 0.999120$** $\rightarrow$ mặc định loại `TotalCharges` để tránh chia nhỏ tầm quan trọng SHAP (kiểm chứng bằng ablation A1). Trên Orange, `Total * charge` tuyến tính tuyệt đối với `Total * minutes` ($r = 0.999993$–$1.000000$). Trên Iranian, `Age`–`Age Group` ($r = 0.9608$), `Seconds of Use`–`Frequency of use` ($r = 0.9465$) và `Customer Value`–`Frequency of SMS` ($r = 0.9249$).
- **Tín hiệu phân tách churn mạnh nhất:**
  - *IBM (`../figures/eda/ibm_categorical_churn.png`, `ibm_numeric_distributions.png`):* Hợp đồng `Month-to-month` churn **`42.7%`** (gấp `15×` so với `Two year` `2.8%`), `Electronic check` **`45.3%`**, `Fiber optic` **`41.9%`**, không có `TechSupport` **`41.6%`**; churn tập trung ở `tenure` thấp (`0–15` tháng) và `MonthlyCharges` cao (`$70–$105`).
  - *Orange (`../figures/eda/orange_categorical_churn.png`):* Có `International plan` churn **`42.4%`** (so với `11.5%`); `Customer service calls` nhảy vọt từ `10%–13%` (`0–3` lần) lên **`46%–100%`** (từ mốc `≥ 4` lần) — giải thích ưu thế vượt trội của cây/RF trước quan hệ ngưỡng phi tuyến.
  - *Iranian (`audit_report.json`, `iranian_correlation_redundancy.png`):* `Complains` ($r = 0.53$) và `Status` ($r = 0.50$) tách lớp rất mạnh. Audit phát hiện **`314` dòng trùng vector đặc trưng (`162` nhóm)** và **`14` nhóm trùng đặc trưng nhưng khác nhãn**; khi chia ngẫu nhiên `seed=42`, **`71` dòng test trùng đặc trưng với train** (`22` dòng trùng val) $\rightarrow$ bắt buộc dùng **group-aware split** để loại bỏ 100% duplicate leakage.

## 4. Tóm tắt Từ điển dữ liệu & Biến rủi ro (Data Dictionary)
| Bộ dữ liệu | Nhóm đặc trưng & Miền giá trị chính | Biến cần loại bỏ / lưu ý đặc biệt |
|---|---|---|
| **IBM Telco** (`21` cột + `6` phái sinh) | Nhân khẩu (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), dịch vụ (`PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`), hợp đồng & cước (`tenure` `0–72` tháng, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges` `$18.25–$118.75`). **Pipeline `TelcoFeatureEngineer` tạo thêm `6` biến:** `charges_per_tenure`, `total_additional_services`, `streaming_services`, `security_support_services`, `is_high_risk_contract`, `has_bundle`. | `customerID` (drop), `TotalCharges` (`$18.8–$8,684.8`, drop mặc định do $R^2=0.9991$, chỉ giữ trong ablation A1), `Churn` (`Yes`/`No`). |
| **Iranian Churn** (`14` cột) | Hành vi sử dụng (`Call  Failure` `0–36`, `Subscription  Length` `3–47` tháng, `Charge  Amount` `0–10`, `Seconds of Use` `0–17,090`s, `Frequency of use` `0–255`, `Frequency of SMS` `0–522`, `Distinct Called Numbers` `0–97`), nhân khẩu & gói (`Age` `15–55`, `Age Group` `1–5`, `Tariff Plan` `1`/`2`), mục tiêu `Churn` (`0`/`1`). *(Các tên cột có 2 dấu cách được chuẩn hóa khi nạp).* | **⚠️ Rủi ro rò rỉ thời gian:** **`Complains`**, **`Status`**, **`Customer Value`** (UCI mô tả gom tháng 1–9, nhãn tháng 12 nhưng file không có timestamp từng dòng $\rightarrow$ cần xác minh có trước thời điểm scoring). |
| **Orange Telecom** (`20` cột) | Tài khoản & gói (`State` 51 bang, `Account length` `1–243`, `Area code`, `International plan`, `Voice mail plan`, `Number vmail messages` `0–51`), lưu lượng & cước 4 khung giờ `day/eve/night/intl` (`minutes`, `calls`, `charge`), chăm sóc khách hàng (`Customer service calls` `0–9`), mục tiêu `Churn` (`True`/`False`). | Các cặp `Total * charge` tỷ lệ tuyến tính gần tuyệt đối với `Total * minutes` ($r \ge 0.999993$). |

## 5. Hạn chế dữ liệu & Nội dung xác minh nguồn Iranian (P0)
- **Hạn chế dữ liệu (đóng góp mục `7.2`):** **(1)** Dữ liệu công khai cũ, thiếu bối cảnh thị trường/khuyến mãi và không có chi phí giữ chân/CLV thực tế (nên phải dùng giả định chi phí theo kịch bản); **(2)** IBM thiếu biến hành vi sử dụng & khiếu nại, Orange thiếu license gốc độc lập từ nhà mạng; **(3)** Iranian không có `customer_id`/timestamp, chứa `300` bản ghi trùng hoàn toàn và `14` nhóm trùng đặc trưng khác nhãn.
- **Nội dung email hỏi chủ dữ liệu UCI #563 (Jafari-Marandi et al., 2020 — hỗ trợ P0):** Xác minh 2 vấn đề: *(i)* `300` dòng trùng và `14` nhóm trùng đặc trưng khác nhãn là các thuê bao khác nhau trùng giá trị sau làm tròn/chia bậc hay bản ghi lặp của cùng thuê bao; *(ii)* `Complains`, `Status`, `Customer Value` có chắc chắn được chốt trước cuối tháng thứ 9 và không chứa cập nhật hậu nghiệm tháng 10–12 hay không.
