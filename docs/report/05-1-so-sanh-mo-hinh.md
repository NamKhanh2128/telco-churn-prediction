# 5.1. Thiết lập thực nghiệm và so sánh các mô hình

> **Tác giả:** Mai Thùy Linh (`thuylinh/model-comparison`).  
> **Nguồn số liệu:** `reports/results_snapshot.md` tại tag **`v1.0-results`** (commit `90dd7dc`, §1, §5, §7, §8).  
> Notebook minh họa: `notebooks/03_model_comparison.ipynb` · Hình ảnh: `figures/models/`.

---

## 5.1.1. Thiết lập thực nghiệm và giao thức đánh giá

Để đảm bảo so sánh công bằng giữa mô hình chính (**Random Forest**) và các mô hình đối chứng (**Decision Tree**, **KNN**, **SVM Linear**, **SVM RBF**, cùng **Logistic Regression** và **Dummy**), toàn bộ thí nghiệm tuân thủ chung một giao thức:

1. **Chia dữ liệu (70 / 15 / 15):** Mỗi bộ dữ liệu được chia thành 70% tập huấn luyện (*train*), 15% tập kiểm định (*validation*) và 15% tập kiểm tra (*test*) theo tỉ lệ phân tầng (*stratified*). Riêng bộ **Iranian Churn** áp dụng **chia theo nhóm (*group-aware split*)** dựa trên vector đặc trưng để ngăn 300 dòng trùng lặp lọt qua cả train và test.
2. **Tiền xử lý chống rò rỉ dữ liệu:** Toàn bộ phép điền khuyết (*imputation*), mã hóa one-hot (*OneHotEncoder*) và chuẩn hóa (`StandardScaler`) được đóng gói bên trong `Pipeline` của scikit-learn, chỉ `fit` trên tập train và `transform` trên tập validation/test. Chính sách chuẩn hóa theo đặc thù thuật toán:
   - **Không chuẩn hóa:** `DecisionTree`, `RandomForest`, `Dummy`.
   - **Bắt buộc chuẩn hóa (`StandardScaler`):** `KNN`, `SVM_Linear`, `SVM_RBF`, `LogReg`.
3. **Tìm siêu tham số (Tuning):** Sử dụng `RandomizedSearchCV` (tối đa 30 tổ hợp, **5-fold Cross-Validation** trên tập train; Iranian dùng `StratifiedGroupKFold`) tối ưu theo **Average Precision (`average_precision` / PR-AUC)** vì dữ liệu churn bị mất cân bằng.
4. **Đánh giá độ ổn định (10 seed):** Mỗi mô hình giữ nguyên siêu tham số tốt nhất (tìm trên seed 42, lưu ở `models/tuned_params.json`) và chạy lặp lại trên **10 lần chia ngẫu nhiên khác nhau** để tính trung bình ± độ lệch chuẩn (*mean ± std*).
5. **Kiểm định thống kê:** Sử dụng kiểm định t có hiệu chỉnh của **Nadeau & Bengio (2003)** (`corrected_t`, phù hợp khi 10 tập train chồng lấn lên nhau) kèm hiệu chỉnh **Holm–Bonferroni** (`p Holm`) cho so sánh nhiều đối thủ trên cùng một bộ dữ liệu, kết hợp Wilcoxon signed-rank và McNemar trên seed 42.

---

## 5.1.2. Kết quả so sánh trên bộ dữ liệu chính (IBM Telco, tập test, ngưỡng 0,5)

**Bảng 5.1.** So sánh hiệu năng 7 mô hình trên tập test của **IBM Telco** ($n = 1.057$, ngưỡng quyết định 0,5, §1).

| Mô hình | Accuracy | Precision (churn) | Recall (churn) | F1 (churn) | ROC-AUC | PR-AUC (AP) | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy (most frequent) | 0,735 | 0,000 | 0,000 | 0,000 | 0,500 | 0,265 | 0,265 |
| Logistic Regression | 0,807 | 0,671 | 0,532 | 0,594 | **0,853** | **0,672** | **0,016** |
| Decision Tree | 0,754 | 0,523 | **0,825** | **0,640** | 0,849 | 0,639 | 0,153 |
| Random Forest | 0,767 | 0,544 | 0,757 | 0,633 | 0,851 | 0,665 | 0,121 |
| KNN | 0,788 | 0,613 | 0,543 | 0,576 | 0,838 | 0,642 | 0,027 |
| SVM Linear | **0,813** | **0,681** | 0,550 | 0,609 | 0,852 | **0,672** | 0,028 |
| SVM RBF | 0,809 | 0,663 | 0,568 | 0,612 | 0,848 | 0,660 | 0,048 |

*(Ghi chú: `RF_Calibrated@0,5` sau khi hiệu chỉnh Platt đạt Accuracy 0,798, Precision 0,633, Recall 0,561, F1 0,595 và ECE giảm từ 0,121 xuống 0,029, §1.)*

**Bảng 5.2.** Độ ổn định qua **10 lần chia dữ liệu** trên IBM Telco (`mean ± std`, tập test, ngưỡng 0,5, §7).

| Mô hình | F1 (churn) | ROC-AUC | PR-AUC (AP) | `p Holm (AP)` vs RF |
|---|---:|---:|---:|---:|
| Logistic Regression | 0,578 ± 0,017 | **0,846 ± 0,009** | **0,668 ± 0,015** | 1,000 |
| Decision Tree | 0,609 ± 0,014 | 0,826 ± 0,014 | 0,614 ± 0,022 | **< 0,001** |
| **Random Forest** | **0,628 ± 0,014** | 0,845 ± 0,009 | 0,666 ± 0,020 | — |
| KNN | 0,564 ± 0,029 | 0,835 ± 0,011 | 0,636 ± 0,023 | **0,002** |
| SVM Linear | 0,590 ± 0,020 | 0,845 ± 0,010 | 0,667 ± 0,016 | 1,000 |
| SVM RBF | 0,589 ± 0,021 | 0,843 ± 0,011 | 0,660 ± 0,019 | 0,730 |

![Độ ổn định 4 độ đo chính qua 10 seed trên IBM Telco](../../figures/models/stability_4metrics_ibm.png)  
*Hình 5.1. So sánh Accuracy, Precision, Recall và F1-score (mean ± std qua 10 seed) của 6 mô hình trên tập dữ liệu IBM Telco ở ngưỡng 0,5.*

---

## 5.1.3. Thảo luận kết quả

1. **Accuracy dễ gây hiểu lầm khi dữ liệu mất cân bằng:**
   Trên IBM Telco, tỉ lệ rời mạng chỉ khoảng 26,5%. Mô hình cơ sở `Dummy` (luôn dự đoán tất cả khách hàng đều ở lại) vẫn đạt **Accuracy = 0,735**, nhưng **Recall = 0,000** và **F1 (churn) = 0,000** — hoàn toàn vô dụng cho bài toán giữ chân khách hàng. Do đó không thể dùng Accuracy làm tiêu chí chọn mô hình.

2. **Đánh đổi Precision – Recall ở ngưỡng 0,5:**
   - **Decision Tree** và **Random Forest** đạt **Recall cao** (lần lượt 0,825 và 0,757 trên seed 42), giúp kéo **F1 (churn)** lên cao nhất (0,640 và 0,633). Nguyên nhân là cả hai dùng `class_weight="balanced"` (hoặc `"balanced_subsample"`), làm xác suất thô nghiêng về lớp thiểu số (churn) nên dễ vượt ngưỡng 0,5 hơn. Đổi lại, Precision thấp hơn (~0,523–0,544) và ECE cao (0,153 và 0,121).
   - **SVM Linear**, **SVM RBF** và **Logistic Regression** được hiệu chỉnh xác suất bằng *Platt scaling* (`CalibratedClassifierCV`), nên ở ngưỡng 0,5 các mô hình này thận trọng hơn: **Precision cao hơn** (0,663–0,681), ECE thấp (0,016–0,048) và Accuracy nhỉnh hơn (0,807–0,813), nhưng Recall chỉ khoảng 0,532–0,568.
   - **KNN** có F1 thấp nhất trên IBM (0,564 ± 0,029; AP 0,636 ± 0,023) do sau khi one-hot encode các biến phân loại, không gian đặc trưng bị thưa và chịu ảnh hưởng của *lời nguyền số chiều*.

3. **Ý nghĩa thống kê (kiểm định qua 10 seed, hiệu chỉnh Holm):**
   - Về khả năng **xếp hạng tổng thể** không phụ thuộc ngưỡng (`PR-AUC` và `ROC-AUC`), trên IBM Telco, Random Forest (`AP = 0,666`) **vượt trội có ý nghĩa thống kê** so với `DecisionTree` (`p Holm < 0,001`) và `KNN` (`p Holm = 0,002`).
   - Ngược lại, RF **ngang nhau** với `LogReg` (`p Holm = 1,000`), `SVM_Linear` (`p Holm = 1,000`) và `SVM_RBF` (`p Holm = 0,730`) về khả năng xếp hạng trên IBM. Sự khác biệt F1 ở ngưỡng 0,5 (`p < 0,001`) phản ánh **điểm vận hành** khác nhau (do RF chưa calibrate khi chạy ở ngưỡng 0,5), không phải ưu thế tuyệt đối về chất lượng xếp hạng trên IBM.

4. **Thời gian huấn luyện và kích thước mô hình:**
   Decision Tree và Logistic Regression huấn luyện nhanh nhất và nhẹ nhất (~0,0 MB, §8). KNN fit tức thì nhưng phải lưu toàn bộ tập huấn luyện (~1,4 MB) và dự đoán chậm hơn khi dữ liệu lớn. SVM RBF có chi phí tính toán cao nhất trong nhóm so sánh do độ phức tạp $O(n^2)$–$O(n^3)$ kết hợp bọc `CalibratedClassifierCV` 5-fold bên trong tìm kiếm tham số.

---

## 5.1.4. Đối chiếu với nghiên cứu nền Chen et al. (2025)

Nhóm đối chiếu kết quả trên IBM Telco với nghiên cứu của **Chen và cộng sự (2025)** [9] (cùng bài toán và bộ dữ liệu IBM Telco):

| Mô hình | Chen et al. (2025) — Acc / F1 | Nhóm 3 (ngưỡng 0,5, §1) — Acc / F1 (churn) |
|---|---:|---:|
| Logistic Regression | 0,732 / 0,613 | **0,807** / 0,594 |
| Decision Tree | 0,744 / 0,599 | **0,754** / **0,640** |
| Random Forest | 0,727 / 0,601 | **0,767** / **0,633** |

- Với các mô hình học máy cổ điển (DT, RF), pipeline của nhóm đạt **Accuracy và F1 (churn) cao hơn** nhờ quy trình tiền xử lý chống rò rỉ dữ liệu, loại bỏ biến dư thừa `TotalCharges`, và tuning 5-fold CV theo AP.
- Nghiên cứu của Chen et al. báo cáo mô hình đề xuất (MLP) đạt 0,823 / 0,821, nhưng không công bố chi tiết cách tách tập validation và xử lý mất cân bằng nên không thể kiểm chứng tương đương về rò rỉ dữ liệu.
