# Câu hỏi bảo vệ — Mai Thùy Linh (DT, KNN, SVM & So sánh mô hình)

> Phần trả lời cho 7 câu hỏi trong `docs/defense_qa.md` (theo mẫu `namkhanh.md`).  
> Số liệu chính thức từ `reports/results_snapshot.md` tại tag **`v1.0-results`** (§ = mục trong snapshot).

---

**1. Vì sao KNN và SVM phải chuẩn hóa dữ liệu còn cây quyết định thì không?**
KNN dự đoán dựa trên khoảng cách (Euclidean, Manhattan), còn SVM tìm siêu phẳng tối ưu hóa lề dựa trên tích vô hướng hoặc khoảng cách $\|x - x'\|^2$ trong kernel RBF. Nếu không chuẩn hóa bằng `StandardScaler`, các biến có miền giá trị lớn như `MonthlyCharges` (IBM) hay `Seconds of Use` (Iranian) sẽ chi phối hoàn toàn khoảng cách so với biến nhị phân `[0, 1]`. Ngược lại, Decision Tree và Random Forest chỉ chia nhánh theo thứ tự ngưỡng của từng biến độc lập ($x_j \le t$), nên phép biến đổi đơn điệu như chuẩn hóa không làm thay đổi cấu trúc cây (thực nghiệm ablation A3 ở §6 cũng cho thấy AP của RF khi có và không có `StandardScaler` gần như giống hệt nhau: 0,678 trên IBM).

**2. Kernel RBF hoạt động thế nào? `C` và `gamma` ảnh hưởng ra sao tới overfitting?**
Kernel RBF ($K(x, x') = \exp(-\gamma \|x - x'\|^2)$) ánh xạ ngầm dữ liệu sang không gian nhiều chiều để tìm ranh giới phi tuyến mà không cần tính tọa độ mới tường minh. Tham số `C` kiểm soát mức phạt khi phân loại sai: `C` quá lớn ép mô hình phân loại đúng cả điểm nhiễu (lề hẹp, dễ overfit), còn `C` nhỏ ưu tiên lề rộng (dễ underfit). Tham số `gamma` quyết định bán kính ảnh hưởng của mỗi điểm dữ liệu: `gamma` quá lớn khiến vùng quyết định co cụm quanh từng điểm huấn luyện gây overfitting.

**3. SVM không cho xác suất; nhóm lấy xác suất bằng cách nào (Platt scaling)?**
SVM gốc (`LinearSVC`, `SVC`) chỉ trả về khoảng cách có dấu tới siêu phẳng (`decision_function`), không phải xác suất nằm trong $[0, 1]$. Nhóm bọc mô hình trong `CalibratedClassifierCV(method='sigmoid', cv=5)` (riêng Iranian dùng fold chia theo nhóm) để thực hiện **Platt scaling**: khớp một hàm logistic (sigmoid) lên giá trị `decision_function` bằng cross-validation bên trong tập train nhằm biến đổi đầu ra thành xác suất hợp lệ. Nhờ đó các mô hình SVM đạt ECE thấp (0,028 cho `SVM_Linear` và 0,048 cho `SVM_RBF`, §1) và áp dụng được chung khung chọn ngưỡng theo chi phí.

**4. Vì sao Accuracy không phù hợp làm độ đo chính khi dữ liệu mất cân bằng?**
Khi tỉ lệ khách hàng rời mạng chỉ chiếm thiểu số (26,5% trên IBM, 14,5% trên Orange và 15,7% trên Iranian, §3), một mô hình ngây thơ như `Dummy` luôn đoán "Không churn" vẫn đạt Accuracy tới 0,735 trên IBM (và 0,856 trên Orange), nhưng Recall và F1 lớp churn đều bằng 0,000 (§1, §5). Nói cách khác, Accuracy bị lớp đa số che lấp, không phản ánh được khả năng phát hiện đúng nhóm khách hàng sắp rời bỏ — vốn là mục tiêu kinh doanh chính của bài toán. Vì vậy nhóm dùng F1 (churn), Recall, ROC-AUC và đặc biệt là PR-AUC (AP) để đánh giá.

**5. Vì sao DT có recall cao nhưng precision thấp?**
Trong cấu hình của nhóm, `DecisionTree` đặt `class_weight="balanced"` nhằm phạt nặng hơn khi đoán sai lớp churn thiểu số. Điều này đẩy xác suất dự đoán của các nút lá nghiêng lên trên ngưỡng 0,5, giúp mô hình bắt được rất nhiều khách hàng churn (Recall = 0,825 trên IBM, §1), nhưng đồng thời kéo theo nhiều dự đoán dương tính giả (khách ở lại bị gắn nhầm là churn), làm Precision giảm xuống còn 0,523. Ngoài ra, cây đơn lẻ dễ tạo ra các nhánh lá hẹp với xác suất cực đoan (gần 0 hoặc 1), khiến độ hiệu chuẩn xác suất kém (ECE = 0,153).

**6. Vì sao tuning bằng `RandomizedSearchCV` với scoring là AP? Vì sao không được tune trên tập test?**
Nhóm chọn `RandomizedSearchCV` (tối đa 30 tổ hợp, 5-fold CV) vì không gian siêu tham số của RF, DT và SVM khá lớn, tìm kiếm ngẫu nhiên cho hiệu quả tương đương GridSearch nhưng tiết kiệm thời gian tính toán đáng kể. Tiêu chí chấm điểm là **Average Precision (AP / PR-AUC)** vì nó đánh giá toàn bộ khả năng xếp hạng lớp thiểu số không phụ thuộc vào một ngưỡng cố định. Tuyệt đối không được tune trên tập test vì sẽ làm tham số "học lỏm" đặc điểm riêng của tập test (*data leakage*), khiến kết quả đánh giá bị lạc quan giả tạo và không phản ánh đúng năng lực tổng quát hóa trên dữ liệu mới.

**7. Kết quả khác bài báo Chen et al. vì sao? Chênh lệch giữa các mô hình có ý nghĩa thống kê không?**
Trên IBM Telco, với cùng thuật toán cổ điển (Decision Tree và Random Forest), số của nhóm cao hơn số Chen et al. (2025) báo cáo (ví dụ RF đạt Acc 0,767 / F1 0,633 so với 0,727 / 0,601 của bài báo, §1), nhưng hai bộ số không so trực tiếp được: bài báo dùng một lần chia 80:20, không nêu chia phân tầng, seed hay tập validation, và không nói F1 tính cho lớp nào; còn mức 0,823 của MLP trong bài báo nhiều khả năng là trung bình có trọng số theo lớp (Recall của mô hình này trùng Accuracy). Vì vậy nhóm không dùng các số này để kết luận mô hình nào tốt hơn (mục 5.1). Về ý nghĩa thống kê qua 10 lần chia (kiểm định t hiệu chỉnh Nadeau–Bengio kèm hiệu chỉnh Holm, §7): trên **IBM**, RF vượt trội `DecisionTree` và `KNN` (`p Holm ≤ 0,002`) nhưng ngang ngửa `LogReg`/`SVM` (`p Holm ≥ 0,73`); trên **Orange**, RF vượt trội về AP so với cả 5 đối thủ (`p Holm ≤ 0,015`); trên **Iranian**, RF vượt trội `DecisionTree`, `LogReg` và `SVM_Linear` (`p Holm ≤ 0,0031`).
