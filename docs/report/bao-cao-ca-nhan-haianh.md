# BÁO CÁO CÁ NHÂN BÀI TẬP LỚN HỌC PHẦN IT3190

## 1. Bối cảnh, bài toán và phạm vi

### 1.1. Bối cảnh và bài toán

Chi phí tìm khách hàng viễn thông mới cao gấp 5 đến 25 lần chi phí giữ khách cũ [1], riêng tại SyriaTel là 6 lần [2]. Dự đoán rời mạng (churn) giúp dồn ngân sách chăm sóc vào nhóm rủi ro cao thay vì gửi ưu đãi đại trà [3]. Dữ liệu lịch sử thể hiện tín hiệu rõ: trên IBM Telco, 42,7% khách hợp đồng theo tháng rời mạng so với 2,8% ở hợp đồng hai năm; trên Iranian, tỉ lệ này là 83,0% ở nhóm có khiếu nại và 10,1% ở nhóm không khiếu nại. Các con số này là tương quan, chưa phải nhân quả. Học máy học đồng thời nhiều đặc trưng để trả về xác suất rời mạng của từng khách, linh hoạt hơn luật cố định [3].

Bài toán là phân loại nhị phân (1 là rời mạng, 0 là ở lại) với đầu ra xác suất đã hiệu chỉnh để xếp hạng khách và chọn ngưỡng quyết định. Sai số hai chiều có chi phí bất đối xứng: liên hệ nhầm khách vốn ở lại tốn chi phí ưu đãi, còn bỏ sót khách sắp rời gây thiệt hại bỏ sót gấp 3,6 đến 44,8 lần trong ba kịch bản giả định. Hai khó khăn chính cần kiểm soát gồm:

1. Mất cân bằng nhãn. Khách rời mạng chỉ chiếm 26,5% (IBM), 15,7% (Iranian) và 14,5% (Orange). Trên tập test IBM, mô hình Dummy luôn đoán ở lại vẫn đạt Accuracy 0,735 mà Recall bằng 0. Đánh giá vì vậy dùng thêm PR-AUC (Average Precision, AP), vốn nhạy hơn đường ROC trên dữ liệu lệch lớp [4], cùng Brier score và ECE.
2. Rò rỉ dữ liệu. Thông tin về nhãn lọt vào bước huấn luyện làm hiệu năng đánh giá cao giả tạo [5]. Bộ Iranian có 300 dòng trùng hoàn toàn; nếu chia ngẫu nhiên theo dòng ở seed 42, 71 dòng test trùng vector đặc trưng với tập train. Cả ba bộ dữ liệu đều không có mốc thời gian từng bản ghi nên chưa xác minh được thứ tự thời gian của các biến như `Complains` hay `Status`.

### 1.2. Mục tiêu và phạm vi

Đề tài thực hiện năm mục tiêu: so sánh Random Forest (RF) [6] với Decision Tree (DT), KNN, `SVM_Linear`, `SVM_RBF`, Dummy và Logistic Regression (LogReg); đánh giá đầy đủ Accuracy, Precision, Recall, F1, ROC-AUC, AP, Brier, ECE qua 10 lần chia kèm kiểm định t có hiệu chỉnh Nadeau và Bengio [7] và hiệu chỉnh Holm; giải thích mô hình toàn cục (MDI, hoán vị, SHAP) và từng khách; thay ngưỡng 0,5 bằng chính sách liên hệ gắn chi phí và ngân sách; đóng gói ứng dụng web demo.

Nghiên cứu đánh giá độc lập ba bộ dữ liệu công khai (không gộp chung): IBM Telco (7.043 khách, 26,5%), Iranian Churn mã UCI 563 (3.150 khách, 15,7%) và Orange Telecom (3.333 khách, 14,5%). Theo quyết định D1, IBM Telco là bộ dữ liệu chính cho phân tích sâu và bản demo vì lớn nhất, có cước tháng bằng tiền (`MonthlyCharges`) để ước lượng giá trị còn lại của khách và có `gender`, `SeniorCitizen` để kiểm tra công bằng. Orange và Iranian dùng để đối chiếu khả năng tổng quát hóa, trong đó Iranian có tập đặc trưng hành vi gần mô tả đề tài nhất. Phạm vi giới hạn ở học máy cổ điển dạng bảng, chi phí giả định mô phỏng theo kịch bản và demo chấm điểm từng khách.

## 2. Hệ thống demo: kiến trúc, chính sách D4 và giao diện

### 2.1. Kiến trúc hệ thống

Hệ thống tách làm ba phần: pipeline huấn luyện chạy ngoại tuyến một lần, thư mục `models/` và dịch vụ web FastAPI chạy trên uvicorn chỉ đọc các tệp đã xuất (Hình 1). Một tiến trình duy nhất trên một cổng vừa trả lời API vừa phục vụ giao diện tĩnh `frontend/`, không dùng cơ sở dữ liệu và không lưu thông tin khách.

![Hình 1. Kiến trúc hệ thống demo: giao diện gọi API FastAPI, API nạp mô hình và chính sách từ models/ một lần khi khởi động và đóng gói trong Docker.](../../figures/diagrams/h6_1_kien_truc.png)

Lệnh `python -m src.train --tune --with-shap` sinh ra `rf_best.joblib`, `metadata.json` và `config.json`; lệnh `python -m src.policy_analysis` tính hai mốc cắt cho `policy.json`. Bốn tệp trong `models/` gồm: `rf_best.joblib` (16,9 MB chưa nén, 6,6 MB khi nén, không lưu trên git) chứa trọn pipeline tiền xử lý (điền khuyết, one-hot, 6 đặc trưng tạo thêm) và RF đã hiệu chỉnh Platt nên API nhận thẳng dữ liệu thô; `metadata.json` lưu 18 cột đầu vào, độ quan trọng MDI chung, cấu hình hiệu chỉnh, SHA-256 dữ liệu và phiên bản thư viện; `policy.json` lưu cấu hình top-k 20%, hai mốc cắt, kịch bản `moderate`, commit `v1.0-results` và nhãn ba mức rủi ro; `config.json` lưu ngưỡng dự phòng 0,054. Mã dịch vụ gồm `api/main.py` (endpoint và nạp tệp lúc khởi động), `api/predict.py` (chạy `predict_proba` và quyết định), `api/schemas.py` (kiểm tra Pydantic), `api/samples.py` (hai khách mẫu dùng chung) và `frontend/` (`index.html`, `app.js`, `style.css`).

### 2.2. Chính sách quyết định D4

Demo dùng chính sách top-k với ngân sách liên hệ `k = 20%` (D4). Hai mốc cắt 0,5352 và 0,2458 là phân vị 80% và 60% của xác suất trên tập validation (Bảng 1). Hàm `decide` trong `api/predict.py` so trên xác suất chưa làm tròn, xếp giá trị bằng mốc cắt lên mức trên, đặt `contact = true` khi và chỉ khi khách ở mức Cao, và trả kèm câu giải thích `tier_reason`.

**Bảng 1.** Ba mức rủi ro của chính sách top-k 20% (IBM, mốc cắt chọn trên validation trong `models/policy.json`).

| Mức rủi ro (`tier`) | Điều kiện theo `p` | Nhóm trên validation | Hành động (`action`) | `contact` |
|---|---|---|---|---|
| Cao (`high`) | `p ≥ 0,5352` | 20% cao nhất | Nên liên hệ | `true` |
| Trung bình (`medium`) | `0,2458 ≤ p < 0,5352` | 20% kế tiếp | Theo dõi | `false` |
| Thấp (`low`) | `p < 0,2458` | 60% còn lại | Không cần liên hệ | `false` |

Trên tập test IBM, mức Cao gồm 21,1% khách, đạt Precision 0,650, Recall 0,518 và Lift 2,455. Demo không dùng ngưỡng tối ưu chi phí vì ngưỡng này biến động mạnh theo giả định: qua ba kịch bản, ngưỡng đổi từ 0,242 xuống 0,034, đẩy tỉ lệ liên hệ từ 41,3% lên 95,0% (kịch bản trung bình liên hệ 57,6% ở ngưỡng 0,103). Top-k giữ ổn định ngân sách liên hệ, đổi lại khoản tiết kiệm mô phỏng ở kịch bản trung bình thấp hơn (32.289 USD so với 51.354 USD).

Nếu thiếu `policy.json`, API chuyển sang ngưỡng dự phòng 0,054 trong `config.json` (từ chi phí giữ chỗ 50 và 500 USD) và báo `fallback = true` trên `/health` lẫn giao diện. Ngưỡng 0,054 liên hệ 74,3% tập test; khách hợp đồng hai năm dùng 60 tháng (cáp quang, séc điện tử, 75,5 USD/tháng) có xác suất 0,098 sẽ bị liên hệ theo ngưỡng này nhưng thuộc mức Thấp theo D4. Thiếu cả `config.json` thì dùng 0,5. Khi `policy.json` sai cấu trúc (thiếu mốc cắt, mốc Trung bình lớn hơn mốc Cao, `k` ngoài `(0; 0,5]`), API dừng ngay khi khởi động.

### 2.3. Đặc tả API và kiểm tra đầu vào

Dịch vụ có bốn endpoint tự viết và tài liệu Swagger UI tại `/docs` sinh từ `/openapi.json` (Bảng 2); tệp tĩnh giao diện nằm dưới `/static/`.

**Bảng 2.** Các endpoint của dịch vụ FastAPI (`api/main.py`).

| Endpoint | Phương thức | Chức năng |
|---|---|---|
| `/` | GET | Giao diện web; `/?sample=high` hoặc `/?sample=low` điền mẫu và dự đoán ngay |
| `/health` | GET | Trạng thái `ok` hoặc `model_not_loaded`, `model_loaded` và đối tượng `policy` |
| `/samples` | GET | Trả hai khách mẫu `high` và `low` từ `api/samples.py` |
| `/predict` | POST | Dự đoán cho một khách từ JSON 19 trường đầu vào |
| `/docs` | GET | Tài liệu API tương tác Swagger UI |

`/predict` nhận JSON 19 trường IBM Telco (15 chuỗi phân loại, `SeniorCitizen` 0 hoặc 1, `tenure` nguyên không âm, `MonthlyCharges` không âm và `TotalCharges` tùy chọn). API sắp lại đúng 18 cột theo `metadata.json` nên `TotalCharges` bị bỏ qua khớp giao thức chính. Pydantic chặn lỗi thiếu trường, sai kiểu (`"tenure": "abc"`) hay vượt miền (`"tenure": -1`, `"SeniorCitizen": 2`) bằng mã 422 kèm vị trí trường lỗi; thiếu mô hình trả mã 503; lỗi suy luận khác trả mã 500. Phản hồi mã 200 gồm 9 trường (`churn_probability` làm tròn 6 chữ số, `tier`, `tier_label`, `action`, `contact`, `tier_reason`, `top_factors`, `recommendation`, `policy`). `top_factors` lấy 5 cột MDI chung lớn nhất trong `metadata.json`: `tenure`, `Contract` (`high`) và `MonthlyCharges`, `InternetService`, `PaymentMethod` (`medium`).

Kết quả chạy thật bằng `TestClient` trên mô hình `v1.0-results`: khách `HIGH_RISK` (nữ, cao tuổi, 1 tháng, hợp đồng tháng, cáp quang, séc điện tử, 95 USD/tháng, không dùng bảo mật hay hỗ trợ kỹ thuật) nhận xác suất `0,809384` (80,94%), mức Cao, "Nên liên hệ", `contact = true`; khách `LOW_RISK` (nam, 72 tháng, hợp đồng hai năm, chỉ điện thoại, 20 USD/tháng) nhận `0,034102` (3,41%), mức Thấp, "Không cần liên hệ", `contact = false`.

### 2.4. Giao diện web

Trang web chia hai cột (Hình 2). Cột trái gồm biểu mẫu 18 trường (bỏ `TotalCharges`) xếp theo bốn nhóm (nhân khẩu học, hợp đồng và thanh toán, dịch vụ, cước), dùng danh sách chọn cho biến phân loại để tránh gửi giá trị lạ, kèm hai nút điền mẫu từ `/samples`. Cột phải hiện xác suất 2 chữ số thập phân, mức rủi ro, hành động, `tier_reason`, 5 yếu tố chính, gợi ý chăm sóc và thẻ "Chính sách liên hệ" lấy từ `/health`. Khi sửa biểu mẫu, kết quả cũ bị làm mờ kèm dòng nhắc bấm dự đoán lại. Với mức Cao, gợi ý lấy tối đa 3 ý theo luật đơn giản (đề xuất hợp đồng dài hạn, chăm sóc khách dưới 12 tháng, tặng hỗ trợ kỹ thuật, kiểm tra cáp quang). Giao diện ghi rõ `top_factors` là độ quan trọng chung không phải nguyên nhân rời mạng, còn gợi ý chưa đo hiệu quả thực.

![Hình 2. Giao diện demo với khách mẫu rủi ro cao: xác suất 80,94%, mức Cao, hành động "Nên liên hệ", 5 yếu tố chung, gợi ý chăm sóc và thẻ chính sách.](../../figures/demo/demo_form_ketqua_cao.png)

## 3. Đóng gói, kiểm thử CI và hạn chế hệ thống

### 3.1. Đóng gói, ghim phiên bản và trạng thái triển khai

`Dockerfile` dùng nền `python:3.13-slim` trùng nhánh Python 3.13.11 lúc huấn luyện, cài `requirements.txt`, chép `src/`, `api/`, `frontend/`, `models/` và chạy `uvicorn api.main:app` trên cổng `PORT` (mặc định 8000). Vì scikit-learn không hỗ trợ nạp mô hình lưu từ phiên bản khác [8], `requirements.txt` ghim chặt `scikit-learn 1.8.0`, `numpy 2.4.3`, `pandas 2.3.3`, `scipy 1.17.1` và `imbalanced-learn 0.14.2`. Hệ thống chạy cục bộ qua `uvicorn` hoặc `docker compose up --build` (gắn `models/` chỉ đọc) tại `http://localhost:8000`; chạy trong container với cùng mô hình cho xác suất 0,809 trùng khớp bản Windows. Kênh công khai đã chọn là Hugging Face Spaces (D5), hiện chưa triển khai nên chưa có URL công khai; bản cục bộ hoạt động đầy đủ khi mất mạng (chỉ đổi phông Inter sang phông hệ thống, riêng `/docs` cần mạng cho CDN) và làm phương án dự phòng khi trình bày.

### 3.2. Kiểm thử tự động và CI

`tests/test_api.py` gồm 36 kiểm thử chia ba nhóm: logic chính sách độc lập (đúng D4, quy tắc biên mốc cắt, từ chối xác suất ngoài `[0; 1]`, kiểm tra `contact` trên 8 mốc, dự phòng và từ chối `policy.json` lỗi); gọi HTTP (`/health`, `/samples`, nút trang chủ, mã 422); kiểm chứng trên mô hình thật (3 khách mẫu, `TotalCharges` tùy chọn) kèm bài kiểm tra dùng dữ liệu IBM tính lại phân vị 80% và 60% trên validation so với `models/policy.json` (sai số cho phép 10⁻⁹). GitHub Actions (`.github/workflows/ci.yml`) chạy kiểm thử trên Python 3.13 cho mọi PR và push lên `main`: trên CI chạy 31/36 kiểm thử (5 bài cần mô hình và CSV tự bỏ qua), cục bộ đạt 36/36 (trong tổng 123 kiểm thử của repo).

### 3.3. Hạn chế của hệ thống demo

- `top_factors` lấy độ quan trọng MDI chung từ `metadata.json` nên mọi khách nhận cùng 5 cột theo một thứ tự và không rõ chiều tác động. Ngoài ra 18 cột gốc chỉ chiếm 66,3% tổng độ quan trọng; 33,7% thuộc 6 đặc trưng tạo thêm (cao nhất là `charges_per_tenure` 0,203) chưa hiện ra, còn hàm SHAP cục bộ `explain_customer` (`src/explain.py`) chưa nối vào API.
- API chưa chặn chuỗi phân loại lạ khi gọi HTTP trực tiếp vì one-hot cấu hình `handle_unknown="ignore"`: đổi `Contract` của `HIGH_RISK` thành `"abc"` vẫn trả mã 200 với xác suất 0,748 mức Cao.
- Chỉ chấm điểm từng khách, chưa có batch scoring; việc xấp xỉ top-k bằng hai mốc cố định làm tỉ lệ mức Cao trên tập test đạt 21,1% thay vì đúng 20%.
- Mốc cắt trong `models/policy.json` gắn với một bản huấn luyện nên phải cập nhật lại sau mỗi lần train; kiểm thử đối chiếu phân vị không chạy được trên CI do thiếu dữ liệu.
- Gợi ý chăm sóc viết bằng luật tay chưa kiểm chứng hiệu quả; hệ thống thiếu xác thực, log dự đoán, giám sát drift, image còn cài gói phát triển (Jupyter, pytest) và chưa có URL công khai.

## 4. Kết luận chính và hướng phát triển

### 4.1. Bốn kết luận chính

Năm mục tiêu đã hoàn thành ở bản chạy cục bộ và Docker, tái lập trọn vẹn bằng lệnh `python -m src.reproduce` kèm SHA-256 dữ liệu và phiên bản thư viện. Kết quả tại tag `v1.0-results` rút ra bốn kết luận:

1. Lợi thế của RF phụ thuộc bộ dữ liệu. Qua 10 lần chia trên tập test, trên IBM (15/18 biến phân loại), AP của RF (0,666 ± 0,020) ngang LogReg (0,668), `SVM_Linear` (0,667) và `SVM_RBF` (0,660) với `p Holm` từ 0,730 đến 1, chỉ hơn có ý nghĩa KNN (0,636) và DT (0,614) với `p Holm ≤ 0,014`. Trên Orange (đa số biến định lượng), RF đạt AP 0,835, hơn có ý nghĩa cả năm đối thủ (`p Holm ≤ 0,015`; hai mô hình tuyến tính chỉ đạt 0,465). Trên Iranian, RF đạt 0,912, hơn DT, LogReg (0,769) và `SVM_Linear` (0,759), ngang `SVM_RBF` (0,913; `p Holm = 0,975`) và KNN (0,927; `p Holm = 0,244`). Không đối thủ nào thắng RF có ý nghĩa về AP trên bộ nào, xác nhận lựa chọn RF là hợp lý dù không dẫn đầu tuyệt đối trên IBM.
2. Accuracy đơn lẻ dễ gây sai lệch. Trên IBM test, Dummy đạt Accuracy 0,735 nhưng Recall bằng 0; trên Orange ở ngưỡng 0,5, KNN đạt Accuracy 0,862 (hơn Dummy 0,856) nhưng Recall chỉ 4,2%. Cần ưu tiên AP, ROC-AUC cùng Precision, Recall và F1 lớp rời mạng.
3. Hiệu chỉnh xác suất làm đầu ra RF dùng được cho quyết định. Do dùng `class_weight`, xác suất thô của RF bị đẩy cao (ablation 5 seed trên IBM: bỏ trọng số lớp giảm ECE từ 0,118 xuống 0,027). Platt scaling giảm ECE trên test IBM từ 0,121 xuống 0,029 và đưa xác suất trung bình từ 0,386 về 0,272 sát tỉ lệ thật 0,265, giữ nguyên ROC-AUC (0,851) và AP (0,665).
4. Chính sách top-k 20% ổn định hơn ngưỡng tối ưu chi phí cho demo. Ngưỡng tối ưu biến động mạnh theo giả định (liên hệ 41,3% đến 95,0%), còn top-k giữ chắc ngân sách với Precision 0,650, Recall 0,518 và Lift 2,455 trên test, đổi lại tiết kiệm mô phỏng kịch bản trung bình thấp hơn (32.289 so với 51.354 USD của ngưỡng 0,103 liên hệ 57,6%).

### 4.2. Hướng phát triển

- Đo lường và dữ liệu thực: thay chi phí và tỉ lệ giữ chân giả định bằng dữ liệu vận hành cùng A/B test; mở rộng sang uplift modelling; dùng dữ liệu có mốc thời gian để kiểm định out-of-time và giám sát trôi dữ liệu trên AP và ECE.
- Mô hình và quy trình: đưa `class_weight` vào lưới tinh chỉnh, dùng nested cross-validation và thử SMOTE-NC; mở rộng so sánh sang XGBoost, LightGBM, CatBoost và phân tích sống sót (Random Survival Forests); kiểm tra công bằng thêm trên `Age Group` (Iranian) và `State` (Orange).
- Hệ thống demo: triển khai lên Hugging Face Spaces; nối SHAP cục bộ `explain_customer` vào `/predict`; siết chặt miền giá trị phân loại trong `api/schemas.py`; tách gói phát triển khỏi Docker image; bổ sung batch scoring, log dự đoán và xác thực người dùng.

## Tài liệu tham khảo

1. A. Gallo, "The value of keeping the right customers," *Harvard Business Review*, Oct. 29, 2014.
2. A. K. Ahmad, A. Jafar, and K. Aljoumaa, "Customer churn prediction in telecom using machine learning in big data platform," *Journal of Big Data*, vol. 6, no. 1, Art. no. 28, Mar. 2019.
3. S. Höppner, E. Stripling, B. Baesens, S. vanden Broucke, and T. Verdonck, "Profit driven decision trees for churn prediction," *European Journal of Operational Research*, vol. 284, no. 3, pp. 920-933, Aug. 2020.
4. T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, Mar. 2015.
5. S. Kaufman, S. Rosset, and C. Perlich, "Leakage in data mining: Formulation, detection, and avoidance," in *Proc. 17th ACM SIGKDD (KDD '11)*, Aug. 2011, pp. 556-563.
6. L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5-32, Oct. 2001.
7. C. Nadeau and Y. Bengio, "Inference for the generalization error," *Machine Learning*, vol. 52, no. 3, pp. 239-281, Sep. 2003.
8. scikit-learn developers, "10. Model persistence," *scikit-learn 1.8.0 documentation*, 2025.
