# Slide phần Các mô hình so sánh — Mai Thùy Linh

> Nội dung ráp vào khung slide `docs/slides/00-khung.md` (Slide 7 và Slide 9).  
> Số liệu chính thức từ `reports/results_snapshot.md` tại tag **`v1.0-results`** (§1, §7). Mỗi slide kèm ghi chú thuyết trình (~1 phút).

---

## Slide 7 — Các mô hình so sánh: DT, KNN, SVM

**Nội dung trên slide**
- **Decision Tree:** chia nhánh theo Gini/Entropy, không cần chuẩn hóa, giới hạn độ sâu & `ccp_alpha` tránh overfit
- **KNN:** phân loại theo $k$ láng giềng gần nhất (`euclidean`/`manhattan`), **bắt buộc chuẩn hóa** (`StandardScaler`)
- **SVM (Linear & RBF):** tối đa hóa lề phân tách (`C`, `gamma`), **bắt buộc chuẩn hóa** + **Platt scaling** để xuất xác suất
- **Tuning đồng nhất:** `RandomizedSearchCV` (5-fold CV trên tập train, tối ưu theo PR-AUC / AP)

**Bảng/Hình:** *(Có thể tóm tắt 3 dòng chính sách chuẩn hóa & hiệu chỉnh từ mục 4.3).*

**Ghi chú thuyết trình:** Để đánh giá khách quan Random Forest, nhóm cài đặt 3 họ mô hình so sánh theo đúng yêu cầu đề tài là Decision Tree, KNN và SVM (gồm bản tuyến tính và kernel RBF). Điểm kỹ thuật quan trọng là nhóm xử lý chuẩn hóa đúng bản chất thuật toán trong `Pipeline`: KNN và SVM bắt buộc phải qua `StandardScaler` để tránh biến có giá trị lớn như cước phí lấn át khoảng cách, còn cây quyết định thì không. Riêng SVM không có xác suất tự nhiên nên nhóm dùng Platt scaling (`CalibratedClassifierCV`) để đưa về cùng thang xác suất với RF và đánh giá công bằng theo chi phí.

---

## Slide 9 — Kết quả so sánh mô hình qua 10 lần chia dữ liệu

**Nội dung trên slide**

| Mô hình (IBM Telco, ngưỡng 0,5) | F1 (churn, 10 seed) | ROC-AUC (10 seed) | PR-AUC / AP (10 seed) |
|---|---:|---:|---:|
| **Random Forest** | **0,628 ± 0,014** | 0,845 ± 0,009 | 0,666 ± 0,020 |
| Decision Tree | 0,609 ± 0,014 | 0,826 ± 0,014 | 0,614 ± 0,022 |
| SVM Linear | 0,590 ± 0,020 | 0,845 ± 0,010 | 0,667 ± 0,016 |
| SVM RBF | 0,589 ± 0,021 | 0,843 ± 0,011 | 0,660 ± 0,019 |
| Logistic Regression | 0,578 ± 0,017 | **0,846 ± 0,009** | **0,668 ± 0,015** |
| KNN | 0,564 ± 0,029 | 0,835 ± 0,011 | 0,636 ± 0,023 |

- Trên IBM, RF vượt trội `DecisionTree` và `KNN` (`p Holm ≤ 0,002`), ngang ngửa `LogReg`/`SVM` về xếp hạng (`p Holm ≥ 0,73`)
- DT và RF có Recall cao ở ngưỡng 0,5 nhờ `class_weight`; Dummy đạt Acc 0,735 nhưng F1 = 0

**Hình:** `figures/models/stability_4metrics_ibm.png`

**Ghi chú thuyết trình:** Đây là kết quả trung bình và độ lệch chuẩn qua 10 lần chia dữ liệu khác nhau trên tập IBM Telco. Đầu tiên, Accuracy dễ gây hiểu lầm vì mô hình đoán ngây thơ Dummy đã đạt 0,735 nhưng F1 lớp churn bằng 0. Thứ hai, xét về F1 ở ngưỡng 0,5, Random Forest đạt cao nhất (0,628 ± 0,014) nhờ giữ được Recall cao từ `class_weight`, còn Decision Tree đơn lẻ có độ ổn định và AP thấp hơn hẳn (`p Holm < 0,001`). Cuối cùng, khi kiểm định thống kê trên các độ đo không phụ thuộc ngưỡng như AP và ROC-AUC, nhóm ghi nhận trung thực là trên IBM (vốn nhiều biến phân loại), RF ngang ngửa với mô hình tuyến tính — nhưng sang slide tiếp theo sẽ thấy trên dữ liệu hành vi định lượng, RF hơn rõ hai mô hình tuyến tính, dẫn đầu Orange và ngang KNN, SVM_RBF trên Iranian.
