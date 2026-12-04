# Câu hỏi bảo vệ — Nhật Linh (đánh giá, ngưỡng và quyết định kinh doanh)

> Câu trả lời ngắn (2–4 câu) để Hải Anh gộp vào `docs/defense_qa.md`. Số liệu lấy từ
> `reports/results_snapshot.md` theo tag `v1.0-results` (lượt chạy tại commit `90dd7dc`; § = mục trong
> snapshot). Thuật ngữ theo `GLOSSARY.md`.

**1. Vì sao không dùng Accuracy làm độ đo chính?**
Tập test IBM chỉ có 26.5% khách rời mạng, nên mô hình luôn đoán "ở lại" đạt accuracy 0.735 mà không tìm
được khách rời nào (§1). Accuracy coi một khách sắp rời bị bỏ sót nặng như một khách ở lại bị liên hệ
nhầm, trong khi với nhà mạng hai lỗi này có giá khác hẳn nhau. Nhóm dùng precision, recall và F1 tại
ngưỡng quyết định, và AP để so mô hình không phụ thuộc ngưỡng.

**2. Khi dữ liệu mất cân bằng, PR-AUC khác ROC-AUC thế nào?**
ROC-AUC dùng tỉ lệ dương tính giả FP/(FP+TN); khi khách ở lại chiếm đa số, mẫu số lớn nên nhiều khách bị
liên hệ nhầm vẫn chỉ làm tỉ lệ này tăng ít. PR-AUC dùng precision, nên mỗi khách liên hệ nhầm đều kéo điểm
xuống. Mốc ngẫu nhiên của ROC-AUC luôn là 0.5, còn của PR-AUC bằng tỉ lệ khách rời (0.265 trên IBM). RF
đạt ROC-AUC 0.851 nhưng AP 0.665 (§1): AP cho thấy rõ hơn còn bao nhiêu chỗ cải thiện.

**3. Vì sao chọn ngưỡng trên validation mà không chọn trên test?**
Ngưỡng là một tham số được học từ dữ liệu. Chọn nó trên test là khớp tham số vào chính dữ liệu dùng để
báo cáo, nên kết quả sẽ lạc quan hơn những gì mô hình đạt được với khách mới. Nhóm chia 70/15/15: train để
học mô hình, validation để chọn ngưỡng, hai mốc cắt mức rủi ro và biến thể calibration, test chỉ dùng một lần để báo
cáo.

**4. Ngưỡng ≈ 0.05 có hợp lý không? Nó phụ thuộc vào giả định nào?**
Ngưỡng 0.054 trong snapshot hiện tại (§2) đến từ chi phí giữ chỗ FP = $50, FN = $500 ghi ở đầu snapshot,
chưa được kiểm chứng với kinh doanh. Ở ngưỡng đó mô hình liên hệ khoảng 74% khách (recall 0.986, precision 0.352), gần
như liên hệ tất cả, nên không thực tế. Với xác suất đã calibrate, liên hệ có lợi khi xác suất × thiệt hại
bỏ sót > chi phí ưu đãi, nên ngưỡng chỉ phụ thuộc tỉ lệ giữa hai chi phí này. Vì vậy nhóm thay chi phí giữ
chỗ bằng ba kịch bản giả định, ghi rõ từng giả định (tỉ lệ ≈ 3.6, 9.0, 45), và chính sách top-k theo ngân sách.
Với kịch bản mặc định (Trung bình), ngưỡng tối ưu là 0.103, vẫn liên hệ 57.6% khách (§10), nên demo dùng
top-k với ngân sách k = 20%.

**5. Calibration là gì? ECE đo cái gì? Vì sao phải calibrate trước khi tối ưu ngưỡng?**
Mô hình được calibrate khi trong nhóm khách nó dự đoán 30%, đúng khoảng 30% rời mạng. ECE chia xác suất
thành 10 khoảng và lấy trung bình có trọng số của độ lệch giữa xác suất dự đoán và tỉ lệ rời thật. RF dùng
`class_weight` nên dự đoán trung bình 0.386 trong khi tỉ lệ rời thật là 0.265 (ECE 0.121); Platt scaling
đưa ECE về 0.029 mà AP không đổi (§8). Ngưỡng theo chi phí so sánh xác suất với tỉ lệ chi phí, nên xác suất
lệch thì ngưỡng cũng lệch.

**6. Chi phí `classification` khác chi phí `action` thế nào? Nhóm chọn cách nào và vì sao?**
`classification` tính FP × chi phí FP + FN × chi phí FN, tức là liên hệ một khách sắp rời không tốn gì và
giữ được khách đó chắc chắn. `action` tính mọi khách được liên hệ × chi phí ưu đãi + khách sắp rời bị bỏ
sót × thiệt hại bỏ sót. Nhóm chọn `action` với thiệt hại bỏ sót = tỉ lệ giữ chân × giá trị còn lại của
khách (ADR 0001), vì ưu đãi tốn tiền với mọi khách nhận và chỉ giữ được một phần khách sắp rời. Công thức
này chỉ khác chi phí kỳ vọng đầy đủ một hằng số, nên cho cùng ngưỡng tối ưu.

**7. Con số "tiết kiệm" có phải lợi nhuận thật không? Muốn kiểm chứng thì phải làm thí nghiệm gì?**
Không. Khoản tiết kiệm là chi phí của việc không liên hệ ai trừ chi phí chính sách, tính trên các giả định
về chi phí ưu đãi, tỉ lệ giữ chân và số tháng còn lại; nó là mô phỏng. Dữ liệu không ghi khách nào nhận ưu
đãi, nên không đo được tỉ lệ giữ chân thật. Muốn kiểm chứng cần A/B test: chia ngẫu nhiên khách rủi ro cao
thành nhóm được liên hệ và nhóm đối chứng, chạy chiến dịch, rồi so tỉ lệ rời và doanh thu giữa hai nhóm.
