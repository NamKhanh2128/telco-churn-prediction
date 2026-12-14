# BÁO CÁO CÁ NHÂN BÀI TẬP LỚN — HỌC PHẦN IT3190

**Đề tài:** Dự đoán khả năng khách hàng rời bỏ dịch vụ viễn thông (Random Forest và so sánh với Decision Tree, KNN, SVM trên ba bộ dữ liệu)  
**Sinh viên thực hiện:** Nguyễn Nhật Linh · **MSSV:** 20236040 · **Nhóm:** 3 (Lớp 171145, Học kỳ 20261)  
**Vai trò phụ trách:** Đánh giá mô hình, chọn ngưỡng quyết định theo chi phí, chính sách hành động và phân tích hạn chế (`nhatlinh/evaluation-business`)  
**Cơ sở số liệu:** `reports/results_snapshot.md` tại tag `v1.0-results` (`90dd7dc` / `9c8aa0d`, § = mục trong snapshot)

---

## 1. Tổng hợp công việc và sản phẩm đã hoàn thành

Trong dự án của Nhóm 3, tôi phụ trách chuyển hóa xác suất dự đoán rời mạng (churn) của mô hình **Random Forest đã hiệu chỉnh xác suất** (Platt scaling) thành quyết định liên hệ giữ chân khách hàng có căn cứ kinh doanh, đồng thời hoàn thiện phần đánh giá, thử nghiệm ngưỡng/ngân sách, kiểm tra công bằng và hạn chế nghiên cứu. Toàn bộ sản phẩm đã hoàn thành và hợp nhất vào nhánh `main` (Bảng 1).

**Bảng 1.** Danh mục sản phẩm đã hoàn thành và bàn giao của Nguyễn Nhật Linh.

| Hạng mục | Tệp / Sản phẩm chính | Nội dung và trạng thái |
|---|---|---|
| Đề xuất D3 & D4 | `docs/de-xuat-d3-d4.md`, `GLOSSARY.md`, `docs/adr/0001-*.md` | Chốt hàm chi phí `action`, 3 kịch bản chi phí D3 và chính sách top-k 20% cho demo (D4) |
| Mã nguồn & Unit test | `src/policy_analysis.py`, `tests/test_policy.py` | Phân tích độ nhạy chi phí, A4, top-k, 10 seeds, công bằng; xuất `models/policy.json`; 11/11 unit test đạt |
| Thực nghiệm & Hình | `notebooks/04_threshold_business.ipynb`, `figures/policy/*.png` | Ma trận nhầm lẫn, diễn giải chi phí/lợi ích kinh doanh, 4 biểu đồ 300 DPI |
| Báo cáo (bản cuối) | `docs/report/04-4-*.md`, `05-3-*.md`, `07-2-*.md` | Hoàn thiện mục 4.4, 5.3 (Bảng 5.9–5.12, Hình 5.6–5.9), 7.2; đã ráp vào bản Word/PDF 145 trang |
| Review, Slide & Bảo vệ | `docs/review/nhatlinh-review-4.1-4.2-5.2.md`, `docs/slides/nhatlinh-danh-gia.md`, `docs/defense_qa/nhatlinh.md` | Review chéo 3 mục của nhóm trưởng; 4 slide (8, 12, 13, 16); 7 câu trả lời bảo vệ đã gộp vào `docs/defense_qa.md` |

---

## 2. Phương pháp đánh giá, hiệu chỉnh xác suất và mô hình chi phí

### 2.1. Hệ thống độ đo khi dữ liệu mất cân bằng
Trên tập kiểm thử IBM Telco ($n = 1.057$ khách, trong đó $P = 280$ khách rời mạng, tỉ lệ $26,5\%$), mô hình Dummy luôn đoán "ở lại" vẫn đạt **Accuracy = 0,735** nhưng không tìm được khách rời nào ($\text{Recall} = 0$, $F_1 = 0$, §1). Do hai sai số có hệ quả tài chính rất khác nhau, tôi không dùng Accuracy để chọn mô hình mà sử dụng:
- **Precision, Recall, $F_1$ (lớp churn)** và **Lift** tại điểm vận hành ($\text{Lift} = \text{Precision} / \text{tỉ lệ churn chung}$).
- **PR-AUC (Average Precision, AP)** làm độ đo xếp hạng chính (mốc ngẫu nhiên bằng tỉ lệ churn `0,265` trên IBM, nhạy với số ca liên hệ nhầm FP hơn ROC-AUC). Trên tập test IBM, RF đạt `ROC-AUC = 0,851` nhưng `AP = 0,665` (§1).
- **Brier score** và **ECE** (Expected Calibration Error, chia 10 khoảng đều trên $[0; 1]$) để kiểm tra độ tin cậy của xác suất dự đoán.

### 2.2. Hiệu chỉnh xác suất và hàm chi phí `action` (D3 / ADR 0001)
Do RF dùng `class_weight="balanced_subsample"`, xác suất thô bị đẩy cao hơn thực tế (trung bình `0,386` so với tỉ lệ rời thật `0,265`, $\text{ECE} = 0,121$, §8). Sau hiệu chỉnh **Platt scaling** (`ensemble=False`), xác suất trung bình về `0,272`, $\text{ECE}$ giảm còn **`0,029`**, Brier giảm từ `0,152` xuống `0,135` trong khi AP (`0,665`) và ROC-AUC (`0,851`) giữ nguyên (Hình 1a) (§1, §8).

Cấu hình giữ chỗ ban đầu trong `src/config.py` (`COST_FP = 50 USD`, `COST_FN = 500 USD`, chế độ `classification`: $FP\cdot c_{FP} + FN\cdot c_{FN}$) xem ưu đãi gửi cho khách sắp rời là miễn phí và hiệu quả $100\%$, dẫn đến ngưỡng tối ưu quá thấp (`0,054`, liên hệ `74,3%` khách, Precision chỉ `0,352`, §1–§2). Vì vậy, nhóm chuyển sang mô hình **chi phí chính sách** dạng `action` (ADR 0001):

$$C = (TP + FP)\cdot c + FN\cdot m, \qquad m = r \times \text{CLV},$$

trong đó $c$ là chi phí ưu đãi cho mỗi khách được liên hệ, $r$ là tỉ lệ giữ chân giả định, và $\text{CLV}$ là cước tháng `MonthlyCharges` trung bình của khách rời trên **tập train** IBM (`74,67 USD`, seed 42) nhân số tháng còn lại. Chi phí này chỉ khác chi phí kỳ vọng đầy đủ $(TP+FP)c + FN\cdot\text{CLV} + TP(1-r)\text{CLV}$ một hằng số $P(1-r)\text{CLV}$ (đã kiểm chứng bằng số trên lưới 1.000 ngưỡng với sai lệch tối đa $0$), nên cho **cùng ngưỡng tối ưu** $c/m$ và cùng **khoản tiết kiệm mô phỏng** (tính bằng chi phí không liên hệ ai $P\cdot m$ trừ $C$). Do không có số liệu nhà mạng thật, tôi thiết lập 3 kịch bản giả định (Bảng 2) và quét thêm tỉ lệ $m/c \in \{2, 3, 5, 10, 20\}$ tại $c = 30$ USD.

**Bảng 2.** Ba kịch bản chi phí giả định (D3) trên tập train IBM seed 42 (`MonthlyCharges` TB khách rời = `74,67 USD`).

| Kịch bản | Chi phí ưu đãi $c$ | Tỉ lệ giữ chân $r$ | Số tháng còn lại | Thiệt hại bỏ sót $m$ | Tỉ lệ $m/c$ | Ngưỡng lý thuyết $c/m$ |
|---|---:|---:|---:|---:|---:|---:|
| Thận trọng | 50 USD | 0,2 | 12 | 179,21 USD | 3,58 | 0,279 |
| **Trung bình (mặc định)** | **30 USD** | **0,3** | **12** | **268,82 USD** | **8,96** | **0,112** |
| Lạc quan | 20 USD | 0,5 | 24 | 896,06 USD | 44,80 | 0,022 |

---

## 3. Kết quả thực nghiệm ngưỡng, chính sách top-k và độ ổn định

Mọi ngưỡng quyết định và mốc cắt được chọn trên **tập validation** ($n = 1.057$) và đánh giá một lần trên **tập test** ($n = 1.057, P = 280$). Bảng 3 tổng hợp so sánh giữa ngưỡng mặc định `0,5`, các ngưỡng tối ưu chi phí và chính sách top-k theo ngân sách (kịch bản Trung bình, §10).

**Bảng 3.** Hiệu quả các chính sách liên hệ trên tập test IBM (seed 42; khoản tiết kiệm là **mô phỏng** so với không liên hệ ai, §10).

| Chính sách / Kịch bản | Ngưỡng / Mốc cắt | Tỉ lệ liên hệ | Precision | Recall | Lift | Chi phí CS (USD) | Tiết kiệm mô phỏng (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `RF_Calibrated@0.5` (kịch bản TB) | 0,500 | 23,5% | 0,633 | 0,561 | 2,390 | 40.505 | 34.764 |
| Ngưỡng tối ưu — Thận trọng ($m/c=3,58$) | 0,242 | 41,3% | 0,526 | 0,821 | 1,987 | 30.811 | 19.369 |
| **Ngưỡng tối ưu — Trung bình ($m/c=8,96$)** | **0,103** | **57,6%** | **0,425** | **0,925** | **1,605** | **23.915** | **51.354** |
| Ngưỡng tối ưu — Lạc quan ($m/c=44,8$) | 0,034 | 95,0% | 0,279 | 1,000 | 1,053 | 20.080 | 230.817 |
| Top-$k$, $k = 5\%$ (kịch bản TB) | 0,759 | 4,4% | 0,830 | 0,139 | 3,132 | 66.195 | 9.074 |
| Top-$k$, $k = 10\%$ (kịch bản TB) | 0,688 | 9,6% | 0,784 | 0,286 | 2,961 | 56.824 | 18.445 |
| **Top-$k$, $k = 20\%$ (Demo D4, TB)** | **0,535** | **21,1%** | **0,650** | **0,518** | **2,455** | **42.980** | **32.289** |
| Top-$k$, $k = 30\%$ (kịch bản TB) | 0,373 | 31,9% | 0,567 | 0,682 | 2,140 | 34.035 | 41.234 |

- **Thử nghiệm A4 (`@0.5` vs `@0.103`):** Hai ngưỡng có $F_1$ gần bằng nhau (`0,595` so với `0,583`), nhưng ngưỡng `0,103` tăng Recall từ `0,561` lên `0,925` (bắt thêm 102/280 khách rời, từ 157 lên 259 khách) và giảm chi phí chính sách từ `40.505 USD` xuống `23.915 USD` (**giảm 41,0%**), chứng minh $F_1$ không phù hợp để chọn ngưỡng khi chi phí bất đối xứng.
- **Độ nhạy theo $m/c$ và theo 10 seeds:** Khi quét $m/c \in \{2, 3, 5, 10, 20\}$, ngưỡng tối ưu giảm đơn điệu từ `0,548` xuống `0,051` và tỉ lệ liên hệ tăng từ `20,3%` lên `76,2%` (Hình 1b). Qua **10 lần chia dữ liệu độc lập** (§10), kịch bản Trung bình đạt ngưỡng `0,097 ± 0,022`, tỉ lệ liên hệ `60,5% ± 4,6%`, tiết kiệm mô phỏng `50.467 ± 893 USD` (ngưỡng tối ưu) và `32.183 ± 2.465 USD` (`top-k 20%`).

![Hình 1a. Chi phí chính sách theo ngưỡng trên tập validation IBM (seed 42).](../../figures/policy/cost_by_threshold_ibm.png)

![Hình 1b. Chính sách top-k theo ngân sách liên hệ trên tập test IBM (seed 42).](../../figures/policy/topk_ibm.png)

---

## 4. Chính sách bàn giao Demo (D4) và kiểm tra công bằng

Dù ngưỡng tối ưu ở kịch bản Trung bình tiết kiệm mô phỏng nhiều hơn (`51.354` so với `32.289 USD`), cả 3 kịch bản đều đòi hỏi liên hệ `41,3%–95,0%` tệp khách hàng, vượt quá khả năng vận hành thực tế. Vì vậy, theo quyết định **D4**, hệ thống API (`models/policy.json`) áp dụng **chính sách top-$k$ với ngân sách cố định $k = 20\%$** dựa trên hai mốc phân vị $80\%$ (`0,5352`) và $60\%$ (`0,2458`) trên validation:
- **Cao** ($p \ge 0,535$): `"Nên liên hệ"` (`contact = true`) — Trên test liên hệ **223 khách** (`21,1%`), trúng **145/280** khách rời ($\text{Precision} = 0,650$, $\text{Recall} = 0,518$, $\text{Lift} = 2,455\times$), chi phí ưu đãi `6.690 USD`; với $r = 0,3$ kỳ vọng giữ lại khoảng 44 khách.
- **Trung bình** ($0,246 \le p < 0,535$): `"Theo dõi"` — nhóm ưu tiên tiếp theo nếu ngân sách tăng lên ~40%.
- **Thấp** ($p < 0,246$): `"Không cần liên hệ"` — loại bỏ nghịch lý gán nhãn Churn cho khách hợp đồng 2 năm có $p \approx 0,098$.

**Kiểm tra công bằng (Bảng 4):** Trên tập test seed 42, chính sách `top-20%` gần như cân bằng hoàn toàn theo `gender` (liên hệ `21,2%` vs `21,0%`, Recall `0,517` vs `0,518`). Với `SeniorCitizen`, tỉ lệ liên hệ nhóm cao tuổi cao gấp đôi (`37,3%` vs `18,0%`) phản ánh tỉ lệ rời thật cao gấp đôi (`44,4%` vs `23,1%`), trong khi Precision (`0,667` vs `0,644`) và Recall (`0,560` vs `0,502`, chênh 4/75 ca) duy trì tương đồng.

**Bảng 4.** Phân tích công bằng của chính sách top-k 20% trên tập test IBM (seed 42, §10; mọi nhóm đều có $\ge 75$ khách rời).

| Thuộc tính | Nhóm | Số khách ($n$) | Tỉ lệ rời thật | Tỉ lệ liên hệ | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| `SeniorCitizen` | `1` (Cao tuổi) | 169 | 44,4% | 37,3% | 0,667 | 0,560 |
| `SeniorCitizen` | `0` (Còn lại) | 888 | 23,1% | 18,0% | 0,644 | 0,502 |
| `gender` | `Female` | 529 | 27,0% | 21,2% | 0,661 | 0,517 |
| `gender` | `Male` | 528 | 25,9% | 21,0% | 0,640 | 0,518 |

---

## 5. Hạn chế nghiên cứu và đóng góp hoàn thiện nhóm

- **Hạn chế cốt lõi (Mục 7.2):** *(1) Dữ liệu:* IBM là dữ liệu hư cấu, Orange trùng bộ nhân tạo `mlc_churn`, cả 3 bộ thiếu mốc thời gian nên chưa kiểm tra được concept drift; Iranian có 300 dòng trùng, 14 nhóm mâu thuẫn nhãn và rủi ro rò rỉ thời gian ở `Complains`/`Status`. *(2) Thiết kế đánh giá:* siêu tham số chỉ tinh chỉnh một lần trên seed 42, trọng số lớp cố định (ablation A2 cho thấy bỏ trọng số lớp giúp AP trên Iranian tăng `0,882 -> 0,925`), SMOTE nội suy cả biến phân loại, tập test nhỏ trên Iranian/Orange (`452` và `500`). *(3) Chi phí, can thiệp & nhân quả:* chi phí và $r$ là giả định, chưa có dữ liệu can thiệp để đo uplift thực (cần A/B test có đối chứng), và SHAP chỉ phản ánh tương quan chứ không phải nhân quả. *(4) Công bằng & triển khai:* mới kiểm tra 2 thuộc tính trên 1 seed, mô hình vẫn dùng `gender` và `SeniorCitizen` làm đầu vào; demo đã triển khai công khai trên Railway (`canh-bao-roi-mang-production.up.railway.app`, tích hợp 3 kịch bản chi phí D3 vào danh sách gọi), nhưng ưu đãi gợi ý chưa kiểm chứng bằng can thiệp thật, kết quả cuộc gọi chỉ lưu trên trình duyệt và chưa có xác thực hay giám sát AP/ECE định kỳ.
- **Đóng góp hoàn thiện chung:** Hoàn thành review chéo mục `4.1, 4.2, 5.2` (`docs/review/nhatlinh-review-4.1-4.2-5.2.md`), soạn 4 slide thuyết trình (`8, 12, 13, 16`) và 7 câu trả lời bảo vệ khớp `v1.0-results`.
