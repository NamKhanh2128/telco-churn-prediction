# Slide phần đánh giá và quyết định — Nhật Linh (nội dung nháp)

> Nội dung để ráp vào `docs/slides/00-khung.md` của Hải Anh (slide 8, 12, 13, 16). Số liệu theo snapshot
> tag `v1.0-results` (lượt chạy tại commit `90dd7dc`; § = mục trong snapshot). Mỗi slide kèm ghi chú
> thuyết trình (~1 phút).

---

## Slide 8 — Accuracy đánh lừa khi chỉ 1/4 khách rời mạng

**Nội dung trên slide**
- Đoán "không ai rời" vẫn đạt accuracy 0,735, nhưng không tìm được khách rời nào
- Precision: trong số khách được liên hệ, bao nhiêu thật sự sắp rời
- Recall: trong số khách sắp rời, bao nhiêu được liên hệ
- Độ đo chính là PR-AUC (AP): mốc ngẫu nhiên bằng tỉ lệ rời (0,265), không phải 0,5

**Bảng** (§1, tập test IBM)

| Mô hình | Accuracy | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|
| Dummy | 0,735 | 0,000 | 0,000 | 0,500 | 0,265 |
| RF đã calibrate, ngưỡng 0,5 | 0,798 | 0,561 | 0,595 | 0,851 | 0,665 |

**Ghi chú thuyết trình:** Tập test IBM có 26,5% khách rời. Mô hình chỉ cần đoán "ở lại" cho tất cả là
đúng 73,5%, nên accuracy không phân biệt được mô hình tốt với mô hình vô dụng. Nhóm dùng precision và
recall vì chúng gắn trực tiếp với chiến dịch giữ chân: liên hệ nhầm tốn tiền, bỏ sót thì mất khách. Để so
sánh mô hình không phụ thuộc ngưỡng, nhóm dùng AP: ROC-AUC 0,85 nghe rất tốt, nhưng AP 0,665 so với mốc
0,265 cho thấy rõ hơn mô hình tốt hơn ngẫu nhiên bao nhiêu và còn bao nhiêu chỗ cải thiện.

---

## Slide 12 — Xác suất phải đáng tin trước khi chọn ngưỡng

**Nội dung trên slide**
- RF chưa calibrate dự đoán trung bình 0,386, tỉ lệ rời thật 0,265: xác suất bị đẩy lên
- ECE = độ lệch trung bình giữa xác suất dự đoán và tỉ lệ rời thật
- Platt scaling: ECE 0,121 → 0,029, AP giữ nguyên 0,665
- Ngưỡng theo chi phí chỉ đúng khi xác suất đúng nghĩa xác suất

**Hình:** `figures/rf/reliability_ibm.png`

**Ghi chú thuyết trình:** RF dùng `class_weight` để không bỏ qua lớp thiểu số, nên xác suất nó trả về cao
hơn thực tế. Trên biểu đồ, đường xanh dương (RF chưa calibrate) nằm dưới đường chéo: nhóm khách được dự
đoán khoảng 0,65 thực ra chỉ rời khoảng 42%. Platt scaling khớp một hàm sigmoid lên đầu ra của rừng, đưa
đường về sát đường chéo (đường xanh lá, bản đang triển khai), ECE giảm từ 0,121 xuống 0,029 (§8). Calibration chỉ đổi giá trị xác suất, không đổi thứ hạng khách,
nên AP không đổi. Bước này cần thiết vì slide sau chọn ngưỡng bằng cách so xác suất với tỉ lệ chi phí.

---

## Slide 13 — Chọn ngưỡng theo chi phí và ngân sách

**Nội dung trên slide**
- Liên hệ khách khi xác suất × thiệt hại bỏ sót > chi phí ưu đãi
- Ngưỡng chỉ phụ thuộc tỉ lệ thiệt hại bỏ sót / chi phí ưu đãi
- Có ngân sách cố định: liên hệ k = 20% khách rủi ro nhất; theo chi phí thì nên liên hệ nhiều hơn
- Khoản tiết kiệm là mô phỏng theo giả định, so với việc không liên hệ ai

**Bảng** (từ `results/policy/cost_sensitivity.csv` và `topk.csv`, tập test, seed 42; §10)

| Kịch bản | Tỉ lệ m/c | Ngưỡng / Mốc cắt | Tỉ lệ liên hệ | Precision | Recall | Khoản tiết kiệm |
|---|---:|---:|---:|---:|---:|---:|
| Thận trọng | ≈ 3,6 | 0,242 | 0,413 | 0,526 | 0,821 | $19.369 |
| Trung bình | ≈ 9,0 | 0,103 | 0,576 | 0,425 | 0,925 | $51.354 |
| Lạc quan | ≈ 45 | 0,034 | 0,950 | 0,279 | 1,000 | $230.817 |
| Top-k, k = 20% (Trung bình) | — | 0,535 (mốc cắt) | 0,211 | 0,650 | 0,518 | $32.289 |

**Hình / Bảng:** `figures/policy/cost_by_threshold_ibm.png`, `figures/policy/topk_ibm.png` (Bảng 5.9, 5.10)

**Ghi chú thuyết trình:** Với chi phí giữ chỗ trong snapshot hiện tại, ngưỡng tối ưu là 0,054: liên hệ
khoảng 74% khách, recall 0,986 nhưng precision chỉ 0,352 (§1, §2). Nhóm thay chi phí đó bằng mô hình chi phí
gắn với kinh doanh: mỗi khách được liên hệ tốn chi phí ưu đãi, mỗi khách sắp rời bị bỏ sót tốn tỉ lệ giữ
chân × giá trị còn lại của khách. Vì không có số liệu thật, nhóm báo cáo ba kịch bản. Kịch bản Trung bình
(c = $30; r = 0,3; 12 tháng) cho ngưỡng 0,103: liên hệ 57,6% khách, recall 0,925, precision 0,425, tiết
kiệm mô phỏng $51.354 so với không liên hệ ai (§10). Ở cả ba kịch bản, tỉ lệ liên hệ tối ưu theo chi phí
(41–95%) đều vượt ngân sách 20%; giữ k = 20% thì tiết kiệm mô phỏng $32.289. Qua 10 seed, ngưỡng kịch bản
Trung bình là 0,097 ± 0,022 và khoản tiết kiệm $50.467 ± $893 (§10).

---

## Slide 16 — Hạn chế

**Nội dung trên slide**
- Không có dữ liệu can thiệp: biết ai sắp rời, chưa biết ai ở lại nhờ ưu đãi
- Chi phí và tỉ lệ giữ chân là giả định → báo cáo 3 kịch bản, không một con số
- SHAP là tương quan, không phải nhân quả
- Dữ liệu công khai, cũ, không có mốc thời gian (IBM hư cấu, Orange trùng `mlc_churn`, Iranian có dòng trùng và rủi ro thời gian ở `Complains`/`Status`)

**Ghi chú thuyết trình:** Hạn chế lớn nhất là mô hình dự đoán ai sắp rời, nhưng câu hỏi kinh doanh là ai
sẽ ở lại nếu được liên hệ. Trả lời câu đó cần A/B test: chia ngẫu nhiên khách rủi ro cao thành nhóm được
liên hệ và nhóm đối chứng, rồi so tỉ lệ rời. Vì vậy khoản tiết kiệm nhóm báo cáo là mô phỏng. Tương tự,
SHAP cho biết mô hình dựa vào đặc trưng nào, không cho biết đổi đặc trưng đó thì khách có ở lại không.
Cuối cùng, cả ba bộ dữ liệu đều không có mốc thời gian nên chưa kiểm tra được trôi khái niệm (concept drift); IBM là dữ liệu hư cấu, Orange trùng bộ nhân tạo `mlc_churn`, còn Iranian có 300 dòng trùng và chưa xác nhận được `Complains`, `Status` có ghi nhận trước thời điểm dự đoán hay không (mục 7.2.1).
