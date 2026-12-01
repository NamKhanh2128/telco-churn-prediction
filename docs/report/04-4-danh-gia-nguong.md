# 4.4. Độ đo đánh giá và chọn ngưỡng quyết định

> Bản nháp — Nhật Linh. Phần phương pháp; kết quả ở mục 5.3. Số liệu lấy từ `reports/results_snapshot.md`
> của lượt chạy tại commit `89fa839` (§ = mục trong snapshot); cập nhật theo tag `v1.0-results`.
> Thuật ngữ theo `GLOSSARY.md`.

Mô hình trả về xác suất rời mạng $p_i$ cho từng khách. Đánh giá có hai câu hỏi tách rời: mô hình **xếp
hạng** khách tốt đến đâu, và từ xác suất đó nên **liên hệ** những ai. Câu hỏi thứ nhất không phụ thuộc
ngưỡng; câu hỏi thứ hai phụ thuộc ngưỡng và chi phí.

## 4.4.1. Độ đo tại một ngưỡng

Với ngưỡng $t$, khách được dự đoán rời mạng khi $p_i \ge t$. Gọi TP, FP, FN, TN là các ô của ma trận nhầm
lẫn, lớp dương là "rời mạng", $n$ là số khách:

$$\text{Accuracy} = \frac{TP + TN}{n}, \quad
\text{Precision} = \frac{TP}{TP + FP}, \quad
\text{Recall} = \frac{TP}{TP + FN}, \quad
F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}.$$

Precision là phần khách được liên hệ thật sự sắp rời; recall là phần khách sắp rời được liên hệ.
Accuracy không dùng làm độ đo chính: tập test IBM có 26.5% khách rời mạng, nên mô hình Dummy luôn đoán
"ở lại" đạt accuracy 0.735 mà không tìm được khách rời nào (F1 = 0; §1).

## 4.4.2. Độ đo xếp hạng: ROC-AUC và PR-AUC

**ROC-AUC** là xác suất một khách rời mạng chọn ngẫu nhiên có điểm cao hơn một khách ở lại chọn ngẫu
nhiên. **PR-AUC**, tính bằng average precision (AP), là precision trung bình có trọng số theo mức tăng
recall:

$$\text{AP} = \sum_{j} (R_j - R_{j-1}) \, P_j ,$$

với $P_j, R_j$ là precision và recall tại ngưỡng thứ $j$.

Khi dữ liệu mất cân bằng, PR-AUC phản ánh rõ hơn điều nhà mạng quan tâm. ROC-AUC dùng tỉ lệ dương tính
giả $FP/(FP+TN)$; khi khách ở lại chiếm đa số, nhiều FP vẫn chỉ làm tỉ lệ này tăng ít. PR-AUC dùng
precision, nên mỗi khách bị liên hệ nhầm đều kéo điểm xuống. Mốc so sánh cũng khác: mô hình ngẫu nhiên
có ROC-AUC 0.5 bất kể tỉ lệ lớp, còn AP của nó bằng tỉ lệ khách rời (0.265 trên IBM; §1). RF đạt ROC-AUC
0.851 và AP 0.665 (§1): AP cho thấy còn nhiều chỗ cải thiện mà ROC-AUC che đi.

## 4.4.3. Độ đo xác suất: Brier và ECE

Chọn ngưỡng theo chi phí cần $p_i$ đúng nghĩa xác suất, không chỉ đúng thứ tự. Hai độ đo kiểm tra điều đó:

$$\text{Brier} = \frac{1}{n}\sum_{i=1}^{n} (p_i - y_i)^2, \qquad
\text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{n} \, \big| \bar{y}_{B_b} - \bar{p}_{B_b} \big| ,$$

với $B_b$ là nhóm khách có $p_i$ rơi vào khoảng thứ $b$ trong 10 khoảng đều của $[0, 1]$. ECE là độ
lệch trung bình giữa xác suất dự đoán và tỉ lệ rời thật trong từng nhóm. RF chưa calibrate dự đoán trung
bình 0.386 trong khi tỉ lệ rời thật là 0.265, ECE 0.121; sau Platt scaling ECE còn 0.029 và AP giữ
nguyên 0.665 (§8). Calibration đổi giá trị xác suất nhưng giữ thứ hạng, nên mọi bước chọn ngưỡng ở dưới
dùng RF đã calibrate.

## 4.4.4. Chọn ngưỡng theo chi phí

Ngưỡng 0.5 không có ý nghĩa kinh doanh. Nhóm chọn ngưỡng làm nhỏ nhất **chi phí chính sách**. Có hai
cách tính, cả hai đều có trong `find_cost_optimal_threshold`:

- `classification`: $C = FP \cdot c_{FP} + FN \cdot c_{FN}$. Liên hệ một khách sắp rời không tốn gì.
- `action`: $C = (TP + FP)\cdot c + FN \cdot m$, với $c$ là **chi phí ưu đãi** cho mỗi khách được liên
  hệ và $m$ là **thiệt hại bỏ sót** mỗi khách sắp rời không được liên hệ.

Nhóm dùng cách `action` (ADR 0001). Cách `classification` ngầm coi ưu đãi gửi cho khách sắp rời là miễn
phí và giữ được 100% khách đó. Thực tế ưu đãi tốn tiền với mọi khách nhận, và chỉ một phần $r$ (**tỉ lệ
giữ chân**) khách sắp rời ở lại. Vì vậy thiệt hại bỏ sót đặt bằng

$$m = r \times \text{CLV}, \qquad \text{CLV} = \text{cước tháng TB của khách rời} \times \text{số tháng còn lại}.$$

Chi phí kỳ vọng đầy đủ $(TP+FP)\,c + FN \cdot \text{CLV} + TP\,(1-r)\,\text{CLV}$ chỉ khác $C$ một hằng
số $P(1-r)\,\text{CLV}$ ($P$ là số khách sắp rời), nên hai công thức cho cùng ngưỡng tối ưu. Với xác suất
đã calibrate, liên hệ khách $i$ có lợi khi $p_i \cdot m > c$, tức ngưỡng lý thuyết là $c/m$: ngưỡng chỉ
phụ thuộc **tỉ lệ** $m/c$, không phụ thuộc giá trị tuyệt đối.

Ngưỡng được chọn trên tập validation rồi mới đo trên tập test. Chọn trên test sẽ khớp ngưỡng vào chính dữ
liệu dùng để báo cáo, làm kết quả lạc quan hơn thực tế. Vì $c$, $r$ và số tháng còn lại là giả định,
nhóm báo cáo ba kịch bản (Thận trọng, Trung bình, Lạc quan) và quét tỉ lệ $m/c \in \{2, 3, 5, 10, 20\}$
thay vì một con số duy nhất (mục 5.3).

**Khoản tiết kiệm** của một chính sách là chi phí của việc không liên hệ ai ($P \cdot m$) trừ chi phí
chính sách đó. Đây là con số mô phỏng theo giả định chi phí, không phải lợi nhuận thật.

## 4.4.5. Chính sách top-k và lift@k

Nhà mạng thường có ngân sách cố định cho mỗi đợt, nên nhóm so sánh thêm **chính sách top-k**: liên hệ
đúng k% khách có xác suất rời cao nhất, với **ngân sách liên hệ** $k \in \{5, 10, 20, 30\}\%$. Ngưỡng cắt
là phân vị $1-k$ của xác suất trên tập validation, nên trên tập test tỉ lệ liên hệ chỉ xấp xỉ k%. Chính sách này cũng sinh ra ba **mức rủi ro** cho API:
Cao là k% khách rủi ro nhất (được liên hệ), Trung bình là k% kế tiếp, Thấp là phần còn lại. Độ đo đi kèm
là lift:

$$\text{lift@}k = \frac{\text{Precision trong } k\% \text{ khách rủi ro nhất}}{\text{tỉ lệ khách rời}} .$$

Lift 3 nghĩa là trong nhóm được liên hệ, tỉ lệ khách sắp rời gấp 3 lần so với liên hệ ngẫu nhiên.

Nhóm dùng k = 20% làm ngân sách mặc định cho demo, và k là số nhà mạng đặt chứ không chọn theo chi phí.
Lý do: với các kịch bản chi phí ở trên, ngưỡng tối ưu chi phí liên hệ nhiều hơn 30% khách, nên nếu chọn k
theo chi phí chính sách nhỏ nhất thì luôn ra mức ngân sách lớn nhất. Khi đó ngân sách mới là giới hạn thực
tế. Mục 5.3 báo chi phí chính sách của từng k bên cạnh tỉ lệ liên hệ tối ưu theo chi phí.
