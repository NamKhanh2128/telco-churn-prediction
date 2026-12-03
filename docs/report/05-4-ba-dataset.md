# 5.4. So sánh các mô hình trên 3 bộ dữ liệu

> **Tác giả:** Mai Thùy Linh (`thuylinh/model-comparison`).  
> **Nguồn số liệu:** `reports/results_snapshot.md` tại tag **`v1.0-results`** (commit `90dd7dc`, §3, §5, §7).  
> Phối hợp với mục **5.2** (Nam Khánh) để thống nhất lập luận chọn Random Forest.

---

## 5.4.1. Kết quả benchmark trên 3 bộ dữ liệu

Để kiểm chứng khả năng tổng quát hóa và tránh kết luận phiến diện từ một bộ dữ liệu duy nhất, cả 7 mô hình được đánh giá độc lập trên **IBM Telco** (7.043 dòng), **Orange Telecom** (3.333 dòng) và **Iranian Churn** (3.150 dòng, chia theo nhóm).

**Bảng 5.5.** Hiệu năng các mô hình trên 3 bộ dữ liệu (tập test, seed 42 ở ngưỡng 0,5 — §5; và trung bình F1, AP qua 10 seed — §7).

| Bộ dữ liệu | Mô hình | F1 (seed 42) | ROC-AUC (seed 42) | AP (seed 42) | F1 10 seed (mean ± std) | AP 10 seed (mean ± std) |
|---|---|---:|---:|---:|---:|---:|
| **IBM Telco** | LogReg | 0,594 | **0,853** | **0,672** | 0,578 ± 0,017 | **0,668 ± 0,015** |
| *(đa số biến phân loại)* | DecisionTree | **0,640** | 0,849 | 0,639 | 0,609 ± 0,014 | 0,614 ± 0,022 |
| | RandomForest | 0,633 | 0,851 | 0,665 | **0,628 ± 0,014** | 0,666 ± 0,020 |
| | KNN | 0,576 | 0,838 | 0,642 | 0,564 ± 0,029 | 0,636 ± 0,023 |
| | SVM_Linear | 0,609 | 0,852 | **0,672** | 0,590 ± 0,020 | 0,667 ± 0,016 |
| | SVM_RBF | 0,612 | 0,848 | 0,660 | 0,589 ± 0,021 | 0,660 ± 0,019 |
| **Orange Telecom** | LogReg | 0,277 | 0,800 | 0,391 | 0,266 ± 0,071 | 0,465 ± 0,059 |
| *(biến định lượng liên tục)* | DecisionTree | 0,594 | 0,847 | 0,678 | 0,630 ± 0,028 | 0,760 ± 0,043 |
| | **RandomForest** | **0,694** | **0,906** | **0,768** | **0,755 ± 0,037** | **0,835 ± 0,047** |
| | KNN | 0,080 | 0,857 | 0,644 | 0,100 ± 0,035 | 0,696 ± 0,041 |
| | SVM_Linear | 0,260 | 0,801 | 0,391 | 0,272 ± 0,072 | 0,466 ± 0,060 |
| | SVM_RBF | 0,517 | 0,902 | 0,711 | 0,643 ± 0,054 | 0,750 ± 0,039 |
| **Iranian Churn** | LogReg | 0,561 | 0,925 | 0,767 | 0,577 ± 0,038 | 0,769 ± 0,028 |
| *(hành vi sử dụng & khiếu nại)* | DecisionTree | 0,803 | 0,963 | 0,875 | 0,775 ± 0,028 | 0,855 ± 0,034 |
| | **RandomForest** | 0,870 | 0,987 | 0,912 | **0,863 ± 0,030** | 0,912 ± 0,021 |
| | KNN | 0,841 | **0,989** | **0,941** | 0,842 ± 0,030 | **0,927 ± 0,017** |
| | SVM_Linear | 0,595 | 0,924 | 0,763 | 0,580 ± 0,042 | 0,759 ± 0,025 |
| | SVM_RBF | **0,871** | **0,989** | 0,938 | 0,850 ± 0,030 | 0,913 ± 0,036 |

![Heatmap F1 và ROC-AUC trên 3 bộ dữ liệu](../../figures/models/heatmap_f1_roc_auc.png)  
*Hình 5.3. Heatmap so sánh F1 (churn) và ROC-AUC của 7 mô hình trên 3 bộ dữ liệu.*

![So sánh F1 10 seed trên 3 bộ dữ liệu](../../figures/models/stability_f1_3datasets.png)  
*Hình 5.4. Độ ổn định F1-score (mean ± std qua 10 seed) của 6 mô hình trên 3 bộ dữ liệu.*

---

## 5.4.2. Phân tích: mô hình nào thắng ở đâu và vì sao?

1. **Trên IBM Telco — Mô hình tuyến tính ngang ngửa mô hình cây:**
   - Đặc trưng của IBM chủ yếu là các **biến phân loại/hợp đồng** (`Contract`, `InternetService`, `PaymentMethod`...) sau khi one-hot encode trở thành không gian tuyến tính khá tách biệt.
   - Vì vậy `LogReg` và `SVM_Linear` đạt `AP ≈ 0,667–0,668` và `ROC-AUC ≈ 0,845–0,846` qua 10 seed, **ngang ngửa** `RandomForest` (`AP = 0,666`, `ROC-AUC = 0,845`, `p Holm = 1,000`). Trong khi đó `DecisionTree` đơn lẻ có `AP` thấp hơn hẳn (`0,614`, `p Holm < 0,001`).

2. **Trên Orange Telecom — Random Forest vượt trội toàn diện:**
   - Dữ liệu Orange chứa nhiều **biến định lượng liên tục** về lưu lượng gọi ngày/đêm/quốc tế và số lần gọi chăm sóc khách hàng (`Customer service calls`), có ranh giới phân tách phi tuyến và ngưỡng cắt rõ rệt.
   - Các mô hình tuyến tính (`LogReg`, `SVM_Linear`) tụt sâu (`F1 ≈ 0,266–0,272`, `AP ≈ 0,465` qua 10 seed). `KNN` cũng kém ở ngưỡng 0,5 (`F1 ≈ 0,100`) do nhiễu khoảng cách trong không gian 19 chiều.
   - **Random Forest** dẫn đầu ổn định nhất (`F1 = 0,755 ± 0,037`, `AP = 0,835 ± 0,047`) và **vượt trội có ý nghĩa thống kê về AP so với cả 5 đối thủ còn lại** (`p Holm = 0,015` trước DecisionTree; `0,011` trước SVM RBF; `< 0,001` trước KNN, SVM Linear và LogReg, §7).

3. **Trên Iranian Churn — Các mô hình phi tuyến đều đạt điểm rất cao:**
   - Iranian giàu đặc trưng hành vi (`Complains`, `Frequency of use`, `Subscription Length`, `Charge Amount`).
   - Ba mô hình phi tuyến là `RandomForest` (`F1 = 0,863 ± 0,030`, `ROC-AUC = 0,985`), `SVM_RBF` (`F1 = 0,850 ± 0,030`, `AP = 0,913`) và `KNN` (`F1 = 0,842 ± 0,030`, `AP = 0,927`) **đồng hạng dẫn đầu** (không khác biệt có ý nghĩa về AP/ROC-AUC, `p Holm ≥ 0,101`), bỏ xa `DecisionTree` (`p Holm = 0,003`) và hai mô hình tuyến tính (`F1 ≈ 0,58`, `p Holm < 0,001`).

---

## 5.4.3. Tổng kết lựa chọn phương pháp chính

So sánh xuyên suốt 3 bộ dữ liệu cho thấy:
- **Mô hình tuyến tính (`LogReg`, `SVM_Linear`):** chỉ mạnh khi đặc trưng phân loại chiếm ưu thế (IBM), thất bại trên quan hệ phi tuyến (Orange, Iranian).
- **`DecisionTree` đơn lẻ:** nắm bắt được ngưỡng cắt nhưng độ ổn định và AP luôn thấp hơn RF từ 0,05 đến 0,08 trên cả 3 bộ (`p Holm ≤ 0,015`).
- **`KNN`:** phụ thuộc mạnh vào mật độ không gian đặc trưng (tốt trên Iranian nhưng rất yếu trên IBM và Orange) và chậm khi dự đoán tập lớn.
- **`SVM_RBF`:** hiệu năng phi tuyến tốt trên Orange và Iranian, nhưng vẫn thua RF rõ rệt về AP trên Orange (`p Holm = 0,011`), huấn luyện chậm và khó giải thích trực tiếp từng đặc trưng.
- **`Random Forest`:** là mô hình **duy nhất giữ phong độ ổn định trong nhóm dẫn đầu trên cả 3 bộ dữ liệu**, không cần chuẩn hóa, xử lý tốt cả biến phân loại lẫn biến hành vi định lượng phi tuyến, và dễ dàng giải thích bằng SHAP — khẳng định hoàn toàn cơ sở chọn Random Forest làm phương pháp chính của đề tài.
