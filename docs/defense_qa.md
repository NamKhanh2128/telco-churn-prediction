# Bộ câu hỏi bảo vệ — Nhóm 3

> Người tổng hợp: Hải Anh. Mỗi người viết câu trả lời vào `docs/defense_qa/<tên>.md` (theo mẫu
> `namkhanh.md`), mỗi câu trả lời 2–4 câu, có số liệu thì ghi mục snapshot (§). **Hạn 17/12.**
> Hải Anh gộp vào file này (bản gộp 05/12; gộp lại lần cuối sau hạn 17/12, file của từng người là bản gốc),
> rồi cả nhóm tập trả lời ở 2 buổi tổng duyệt.

## Trạng thái

| Người | Phần | File | Trạng thái |
|---|---|---|---|
| Hải Anh | Bài toán, hệ thống, triển khai | mục "Hải Anh" bên dưới | có nháp (6 câu) |
| Nam Khánh | Random Forest, thí nghiệm | `docs/defense_qa/namkhanh.md` | đã gộp (10 câu); số liệu theo tag `v1.0-results` |
| Quỳnh Anh | Dữ liệu, EDA | `docs/defense_qa/quynhanh.md` | chưa có |
| Thùy Linh | DT, KNN, SVM | `docs/defense_qa/thuylinh.md` | đã gộp (7 câu), đã merge vào `main`; số liệu theo tag `v1.0-results` |
| Nhật Linh | Đánh giá, ngưỡng, kinh doanh | `docs/defense_qa/nhatlinh.md` | đã gộp (7 câu); số liệu theo tag `v1.0-results` |

## Câu hỏi của từng người (lấy từ `plans/<tên>.md`)

**Quỳnh Anh:**
1. Vì sao dùng 3 dataset? Mỗi dataset khác nhau ở điểm nào và đóng vai trò gì?
2. Dữ liệu mất cân bằng ảnh hưởng gì tới Accuracy? Nhóm đã xử lý ra sao?
3. Rò rỉ do dòng trùng (duplicate leakage) là gì? Group-aware split giải quyết thế nào?
4. Vì sao `TotalCharges` là biến dư thừa? Bằng chứng định lượng là gì?
5. `Complains` có phải rò rỉ dữ liệu không? Làm sao biết đặc trưng đã có trước thời điểm dự đoán?
6. SHA-256 dùng để làm gì? License của từng dataset cho phép dùng thế nào? Trích dẫn ra sao?

**Thùy Linh:**
1. Vì sao KNN và SVM phải chuẩn hóa dữ liệu còn cây quyết định thì không?
2. Kernel RBF hoạt động thế nào? `C` và `gamma` ảnh hưởng ra sao tới overfitting?
3. SVM không cho xác suất; nhóm lấy xác suất bằng cách nào (Platt scaling)?
4. Vì sao Accuracy không phù hợp làm độ đo chính khi dữ liệu mất cân bằng?
5. Vì sao DT có recall cao nhưng precision thấp?
6. Vì sao tuning bằng `RandomizedSearchCV` với scoring là AP? Vì sao không được tune trên tập test?
7. Kết quả khác bài báo Chen et al. vì sao? Chênh lệch giữa các mô hình có ý nghĩa thống kê không?

**Nhật Linh:**
1. Vì sao không dùng Accuracy làm độ đo chính?
2. Khi dữ liệu mất cân bằng, PR-AUC khác ROC-AUC thế nào?
3. Vì sao chọn ngưỡng trên validation mà không chọn trên test?
4. Ngưỡng ≈ 0,05 có hợp lý không? Nó phụ thuộc vào giả định nào?
5. Calibration là gì? ECE đo cái gì? Vì sao phải calibrate trước khi tối ưu ngưỡng?
6. `classification` cost khác `action` cost thế nào? Nhóm chọn cách nào và vì sao?
7. Con số "tiết kiệm" có phải lợi nhuận thật không? Muốn kiểm chứng thì phải làm thí nghiệm gì?

**Nam Khánh:** 10 câu, xem mục "Nam Khánh" bên dưới.

---

## Hải Anh — bài toán, hệ thống, triển khai

**1. Bài toán churn có ý nghĩa kinh doanh gì? Vì sao dùng học máy thay vì luật cố định?**
Giữ một khách đang có thường rẻ hơn tìm một khách mới (chi phí tìm khách mới cao gấp 5 đến 25 lần tùy
ngành [@gallo2014value]; mục 1.1), nên nhà mạng muốn biết sớm khách nào sắp rời đi để ưu tiên chăm sóc.
Luật cố định (ví dụ "hợp đồng theo tháng và đã khiếu nại") chỉ bắt được vài tổ hợp người viết luật nghĩ ra,
và không cho biết mức rủi ro. Mô hình học tương tác giữa nhiều
đặc trưng từ dữ liệu, trả về xác suất để xếp hạng khách, và được đánh giá khách quan trên tập test:
trên IBM, RF đạt ROC-AUC 0,851 so với 0,5 của mô hình đoán ngẫu nhiên (§1).

**2. Kiến trúc hệ thống thế nào: từ model đã train tới API và giao diện?**
`src.train` huấn luyện pipeline (tiền xử lý + RF đã calibrate) và lưu `models/rf_best.joblib` (model) cùng
`metadata.json` (danh sách cột, tầm quan trọng đặc trưng, phiên bản thư viện). `src.policy_analysis` chọn
hai mốc cắt của chính sách top-k (k = 20%) trên validation (`results/policy/api_policy.json`); file này được
chép vào `models/policy.json`. FastAPI nạp các file này một lần khi khởi động. `POST /predict` nhận thông tin
khách, kiểm tra kiểu dữ liệu bằng Pydantic, trả về xác suất, mức rủi ro (Cao/Trung bình/Thấp theo hai mốc
cắt) kèm hành động ("Nên liên hệ", "Theo dõi", "Không cần liên hệ"), cờ `contact` (chỉ mức Cao là `true`),
câu giải thích mức rủi ro, các yếu tố chính (độ quan trọng chung của mô hình, kèm giá trị của khách) và
khuyến nghị.
Giao diện là trang HTML/JS tĩnh do chính FastAPI phục vụ, lấy hai khách mẫu từ `/samples`, gọi `/predict` và
hiển thị kết quả. Tất cả đóng gói trong một Docker image.

**3. Khi người dùng không nhập `TotalCharges` thì sao? Dữ liệu nhập sai kiểu được xử lý ra sao?**
`TotalCharges` là trường tùy chọn. Model deploy không dùng cột này (ablation A1: bỏ nó gần như không đổi
AP, 0,665 so với 0,668, §3), vì nó gần bằng tenure × MonthlyCharges (R² = 0,999). Nếu nhập sai kiểu
(ví dụ `tenure = "abc"`) hoặc thiếu trường bắt buộc, Pydantic trả lỗi 422 kèm tên trường sai trước khi
chạm tới model. `tests/test_api.py` kiểm tra cả hai trường hợp. Hạn chế đã biết: giá trị phân loại lạ (ví
dụ `Contract = "abc"`) chưa bị chặn. Bộ mã hóa one-hot bỏ qua giá trị lạ, nên API vẫn trả kết quả
mà không báo lỗi.

**4. Vì sao phải ghim phiên bản thư viện khi deploy model `.joblib`?**
File `.joblib` lưu trực tiếp các đối tượng Python của scikit-learn. Cấu trúc bên trong các lớp này có thể
đổi giữa các phiên bản, nên nạp bằng phiên bản khác có thể lỗi hoặc cho kết quả khác mà không báo
(scikit-learn chỉ cảnh báo `InconsistentVersionWarning`). Vì vậy `requirements.txt` ghim đúng phiên bản
lúc train (scikit-learn 1.8.0, numpy 2.4.3, pandas 2.3.3), Docker dùng cùng Python 3.13, và
`metadata.json` ghi lại phiên bản để đối chiếu.

**5. Model được nạp và cập nhật ra sao khi train lại? Bí mật/credential được quản lý thế nào?**
Model nạp một lần lúc API khởi động, không nạp lại theo từng request. Khi train lại: chạy
`python -m src.train --tune --with-shap` và `python -m src.policy_analysis` (chép mốc cắt mới từ `results/policy/api_policy.json` vào `models/policy.json`), kiểm tra số liệu trong snapshot, rồi build lại image và khởi động lại dịch vụ. Hệ thống demo không cần credential nào. Token dùng để deploy chỉ nằm
trong biến môi trường của nền tảng, không bao giờ commit vào git.

**6. Nếu đưa vào dùng thật, hệ thống demo còn thiếu gì?**
- Giám sát: ghi log request, theo dõi phân bố đầu vào và tỉ lệ dự đoán churn để phát hiện dữ liệu trôi
  (data drift).
- Đánh giá lại định kỳ trên khách đã thực sự rời mạng, train lại theo lịch, có quy trình duyệt trước khi
  thay model.
- Bảo mật: xác thực người gọi API, giới hạn tần suất gọi, chặn giá trị phân loại lạ.
- Dự đoán theo lô cho toàn bộ tập khách thay vì từng khách một.
- Chi phí thật thay cho chi phí giả định, và thử nghiệm A/B chiến dịch giữ chân để đo hiệu quả thật.

---

## Nam Khánh — Random Forest, thí nghiệm

> Nguồn: `docs/defense_qa/namkhanh.md` (main, số liệu theo tag `v1.0-results`).

**1. Tại sao chọn RF làm phương pháp chính khi trên IBM LogReg ngang hoặc tốt hơn về ROC-AUC?**
Trên IBM, phần lớn đặc trưng là biến phân loại; sau one-hot, quan hệ với churn gần tuyến tính nên
LogReg đã làm khá tốt, và nhóm báo cáo trung thực điều đó (AP 0,666 so với 0,668, p = 0,60; §7). Trên
Orange và Iranian — dữ liệu hành vi định lượng có ngưỡng phi tuyến (số cuộc gọi CSKH, khiếu nại, tần suất
dùng) — RF vượt rõ LogReg về AP và ROC-AUC ở cả 10 lần chia (§3, §7). RF còn ít giả định, không cần chuẩn
hóa, và giải thích được bằng SHAP, nên phù hợp làm phương pháp chính cho bài toán churn tổng quát.

**2. RF khác Decision Tree thế nào? Vì sao bagging giảm phương sai? OOB error là gì?**
RF là trung bình của nhiều cây, mỗi cây học trên một mẫu bootstrap và chỉ xét một tập con ngẫu nhiên
đặc trưng ở mỗi nút. Phương sai của trung bình là ρσ² + (1−ρ)σ²/B: nhiều cây và cây ít tương quan thì
phương sai giảm. Mỗi dòng không nằm trong khoảng 36,8% mẫu bootstrap; dự đoán nó bằng các cây "chưa
thấy" nó cho ước lượng OOB — gần như cross-validation miễn phí (so sánh OOB/CV/test ở §9).

**3. Vì sao phải calibrate RF trước khi chọn ngưỡng? Platt scaling khác isotonic thế nào?**
Ngưỡng theo chi phí giả định xác suất phản ánh đúng tần suất thật. RF của nhóm dùng `class_weight` nên xác
suất bị đẩy lên: trung bình dự đoán 0,386 trong khi tỉ lệ churn thật là 0,265, ECE 0,121 (§8). Platt scaling
khớp một hàm sigmoid 2 tham số nên ổn định; isotonic là hàm bậc thang đơn điệu, linh hoạt hơn nhưng dễ
overfit khi ít dữ liệu. Calibrate xong ECE còn 0,029 mà thứ hạng không đổi; nhóm deploy sigmoid với
`ensemble=False` (một rừng) vì trên validation chất lượng như 5 rừng mà file chỉ 16,9 MB thay vì 73,9 MB (§8).

**4. SHAP khác feature importance có sẵn của RF ở điểm nào? SHAP có cho biết quan hệ nhân quả không?**
MDI có sẵn chỉ cho độ quan trọng toàn cục, tính trên dữ liệu train và thiên vị biến nhiều giá trị.
SHAP cho đóng góp có dấu của từng đặc trưng vào **từng dự đoán**, nên giải thích được từng khách hàng.
SHAP mô tả điều **mô hình** dựa vào, không phải nguyên nhân: muốn biết ưu đãi có giữ chân được khách
hay không cần thí nghiệm can thiệp như A/B test.

**5. `class_weight` khác SMOTE thế nào? Vì sao SMOTE phải nằm trong pipeline, sau khi chia dữ liệu?**
`class_weight` tăng trọng số lớp thiểu số khi cây chọn phép chia, không tạo dữ liệu mới; SMOTE sinh mẫu
thiểu số nhân tạo bằng nội suy giữa các láng giềng. Nếu SMOTE chạy trước khi chia, mẫu nhân tạo sinh từ dòng
test lọt vào train → điểm test bị thổi phồng; vì vậy SMOTE nằm trong `imblearn` Pipeline, chỉ chạy khi `fit`
trên fold train. Ablation A2 (§6) cho thấy với rừng đã tune, cả hai cách đều không làm AP tốt hơn — chúng chủ
yếu dời điểm vận hành ở ngưỡng 0,5, mà điểm vận hành cuối cùng nhóm chọn trên validation, sau khi calibrate
(chính sách top-k, k = 20%; D4).

**6. Vì sao bỏ `TotalCharges` (A1)? Code đảm bảo không rò rỉ dữ liệu như thế nào?**
`TotalCharges` ≈ `tenure × MonthlyCharges` nên gần như trùng thông tin; A1 giữ lại cột này và AP chỉ đổi từ
0,665 lên 0,668 (§3). Chống rò rỉ: chia dữ liệu trước; mọi bước học từ dữ liệu (điền khuyết, mã hóa, chuẩn
hóa, SMOTE, calibration, tuning) nằm trong Pipeline và chỉ fit trên train; ngưỡng và phương án calibration
chọn trên validation; Iranian chia theo nhóm để các dòng trùng không nằm ở cả train và test.

**7. Các kiểm định thống kê cho biết điều gì? p-value nhỏ nghĩa là gì, và không có nghĩa là gì?**
Nhóm so RF với từng mô hình còn lại (LogReg, DT, KNN, SVM tuyến tính, SVM RBF) trên cùng 10 lần chia (§7).
Kiểm định chính là t có hiệu chỉnh của Nadeau và Bengio: 10 tập train chồng lên nhau nên các lần chia không
độc lập, hệ số của phương sai được cộng thêm n_test/n_train (thành 1/k + n_test/n_train, phương sai lớn gấp
khoảng 3 lần với 10 lần chia). Wilcoxon (xếp hạng hiệu số) và McNemar (số khách một mô hình đúng còn mô hình
kia sai, trên cùng tập test) dùng để đối chiếu. Vì mỗi dataset có 5 phép so sánh, p-value được hiệu chỉnh
Holm–Bonferroni (cột `p_holm`) để xác suất kết luận sai ít nhất một lần vẫn ≤ 5%. p-value nhỏ nghĩa là chênh
lệch khó xảy ra nếu hai mô hình thực sự ngang nhau; nó **không** cho biết chênh lệch lớn hay có ý nghĩa thực tế.

**8. Làm sao tái lập đúng kết quả?**
Seed cố định ở mọi bước ngẫu nhiên; SHA-256 của dữ liệu và phiên bản thư viện ghi trong log và đầu snapshot;
tham số đã tune lưu trong `models/tuned_params.json`; một lệnh `python -m src.reproduce` chạy toàn bộ và xuất
snapshot kèm mã commit; số liệu báo cáo gắn với tag `v1.0-results`. Chạy lại cùng commit trên cùng môi trường
cho số liệu giống hệt (đã thử với benchmark Iranian: hai lần chạy vào hai thư mục riêng cho mọi chỉ số trùng nhau).

**9. Trên IBM, F1 của RF ở ngưỡng 0,5 cao hơn LogReg nhiều (0,628 so với 0,578, p rất nhỏ), sao vẫn nói
hai mô hình ngang nhau?**
F1 phụ thuộc ngưỡng. RF trong so sánh dùng `class_weight` và chưa calibrate nên xác suất bị đẩy lên, ngưỡng
0,5 với nó tương đương một ngưỡng thấp hơn với LogReg (đã calibrate) → recall cao hơn. Trên tập test seed 42 (§1),
RF chưa calibrate có F1 0,633; calibrate xong, F1 ở ngưỡng 0,5 chỉ còn 0,595, ngang LogReg (0,594). Hai số
0,628 và 0,578 trong câu hỏi là trung bình 10 seed (§7). So sánh chất lượng mô hình phải dùng chỉ số không phụ thuộc
ngưỡng (AP, ROC-AUC), và ở đó hai mô hình ngang nhau.

**10. Tham số tune một lần rồi dùng cho cả 10 seed — có thiên vị không?**
Có một chút: tham số được chọn trên tập train của seed 42, mà tập test của các seed khác có thể chứa một
phần dữ liệu đó, nên kết quả 10 seed hơi lạc quan cho các mô hình đã tune. Mọi mô hình (trừ Dummy) đều được
tune theo cùng cách nên thiên vị này không nghiêng về RF; nhóm ghi rõ hạn chế này trong snapshot.

---

## Nhật Linh — đánh giá, ngưỡng, kinh doanh

> Nguồn: `docs/defense_qa/nhatlinh.md` (main, số liệu theo tag `v1.0-results`).

**1. Vì sao không dùng Accuracy làm độ đo chính?**
Tập test IBM chỉ có 26,5% khách rời mạng, nên mô hình luôn đoán "ở lại" đạt accuracy 0,735 mà không tìm
được khách rời nào (§1). Accuracy coi một khách sắp rời bị bỏ sót nặng như một khách ở lại bị liên hệ
nhầm, trong khi với nhà mạng hai lỗi này có giá khác hẳn nhau. Nhóm dùng precision, recall và F1 tại
ngưỡng quyết định, và AP để so mô hình không phụ thuộc ngưỡng.

**2. Khi dữ liệu mất cân bằng, PR-AUC khác ROC-AUC thế nào?**
ROC-AUC dùng tỉ lệ dương tính giả FP/(FP+TN); khi khách ở lại chiếm đa số, mẫu số lớn nên nhiều khách bị
liên hệ nhầm vẫn chỉ làm tỉ lệ này tăng ít. PR-AUC dùng precision, nên mỗi khách liên hệ nhầm đều kéo điểm
xuống. Mốc ngẫu nhiên của ROC-AUC luôn là 0,5, còn của PR-AUC bằng tỉ lệ khách rời (0,265 trên IBM). RF
đạt ROC-AUC 0,851 nhưng AP 0,665 (§1): AP cho thấy rõ hơn còn bao nhiêu chỗ cải thiện.

**3. Vì sao chọn ngưỡng trên validation mà không chọn trên test?**
Ngưỡng là một tham số được học từ dữ liệu. Chọn nó trên test là khớp tham số vào chính dữ liệu dùng để
báo cáo, nên kết quả sẽ lạc quan hơn những gì mô hình đạt được với khách mới. Nhóm chia 70/15/15: train để
học mô hình, validation để chọn ngưỡng, hai mốc cắt mức rủi ro và biến thể calibration, test chỉ dùng một lần để báo
cáo.

**4. Ngưỡng ≈ 0,05 có hợp lý không? Nó phụ thuộc vào giả định nào?**
Ngưỡng 0,054 trong snapshot hiện tại (§2) đến từ chi phí giữ chỗ FP = $50, FN = $500 ghi ở đầu snapshot,
chưa được kiểm chứng với kinh doanh. Ở ngưỡng đó mô hình liên hệ khoảng 74% khách (recall 0,986, precision 0,352), gần
như liên hệ tất cả, nên không thực tế. Với xác suất đã calibrate, liên hệ có lợi khi xác suất × thiệt hại
bỏ sót > chi phí ưu đãi, nên ngưỡng chỉ phụ thuộc tỉ lệ giữa hai chi phí này. Vì vậy nhóm thay chi phí giữ
chỗ bằng ba kịch bản giả định, ghi rõ từng giả định (tỉ lệ ≈ 3,6; 9,0; 45), và chính sách top-k theo ngân sách.
Với kịch bản mặc định (Trung bình), ngưỡng tối ưu là 0,103, vẫn liên hệ 57,6% khách (§10), nên demo dùng
top-k với ngân sách k = 20%.

**5. Calibration là gì? ECE đo cái gì? Vì sao phải calibrate trước khi tối ưu ngưỡng?**
Mô hình được calibrate khi trong nhóm khách nó dự đoán 30%, đúng khoảng 30% rời mạng. ECE chia xác suất
thành 10 khoảng và lấy trung bình có trọng số của độ lệch giữa xác suất dự đoán và tỉ lệ rời thật. RF dùng
`class_weight` nên dự đoán trung bình 0,386 trong khi tỉ lệ rời thật là 0,265 (ECE 0,121); Platt scaling
đưa ECE về 0,029 mà AP không đổi (§8). Ngưỡng theo chi phí so sánh xác suất với tỉ lệ chi phí, nên xác suất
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

---

## Thùy Linh — DT, KNN, SVM, so sánh mô hình

> Nguồn: `docs/defense_qa/thuylinh.md` (main, số liệu theo tag `v1.0-results`).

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
