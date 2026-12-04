# Chương 6. Hệ thống demo

> Phụ trách: Lê Hải Anh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Chương này mô tả cách mô hình RF đã hiệu chỉnh xác suất (mục 4.2.6) được đóng gói thành một ứng dụng web.
Người dùng nhập thông tin một khách hàng theo các cột của IBM Telco và nhận lại xác suất rời mạng, mức rủi
ro (risk level) theo chính sách top-k, hành động nên làm, các yếu tố mô hình dựa vào nhiều nhất và một gợi ý
chăm sóc. Các ví dụ trong chương lấy từ lần chạy thật của mã nguồn cuối (`api/`, `frontend/`, `models/`).

## 6.1. Kiến trúc

Hệ thống gồm ba phần tách biệt: pipeline huấn luyện chạy một lần (offline), các file trong thư mục `models/`,
và một dịch vụ web chỉ đọc các file đó (Hình 6.1). Dịch vụ web là một ứng dụng FastAPI chạy bằng uvicorn. Ứng
dụng này vừa trả lời API vừa phục vụ giao diện, nên chỉ cần một tiến trình và một cổng.

![Hình 6.1. Kiến trúc hệ thống demo: giao diện trong trình duyệt gọi API FastAPI; API nạp mô hình và chính sách liên hệ từ thư mục models/ một lần khi khởi động; cả dịch vụ được đóng gói trong một Docker container.](../../figures/diagrams/h6_1_kien_truc.png)

*Hình 6.1. Kiến trúc hệ thống demo: giao diện trong trình duyệt gọi API FastAPI; API nạp mô hình và chính sách liên hệ từ thư mục models/ một lần khi khởi động; cả dịch vụ được đóng gói trong một Docker container.*

Phía huấn luyện, lệnh `python -m src.train --tune --with-shap` tạo `rf_best.joblib`, `metadata.json` và
`config.json`; lệnh `python -m src.policy_analysis` tính hai mốc cắt của chính sách liên hệ. Dịch vụ web dùng
các file sau:

- **Mô hình** `models/rf_best.joblib`: toàn bộ pipeline gồm tiền xử lý (điền khuyết, mã hóa one-hot, 6 đặc
  trưng tạo thêm; mục 4.1.3) và RF đã tinh chỉnh, bọc trong `CalibratedClassifierCV` để hiệu chỉnh xác suất bằng
  Platt scaling (mục 4.2.6). Tệp nặng 16,9 MB khi không nén (§8). Vì tiền xử lý nằm trong pipeline, API nhận
  dữ liệu thô đúng như người dùng nhập. File này không có trong git (`models/README.md`).
- **Metadata** `models/metadata.json`: 18 cột đầu vào của mô hình, độ quan trọng chung của từng cột, cấu hình
  hiệu chỉnh, mã SHA-256 của dữ liệu và phiên bản Python, scikit-learn lúc huấn luyện.
- **Chính sách liên hệ** `models/policy.json`: ngân sách k = 20%, hai mốc cắt, kịch bản chi phí `moderate`,
  commit của lượt chạy, nhãn và hành động của ba mức rủi ro (mục 6.2). Ngân sách, mốc cắt, kịch bản và commit chép từ
  `results/policy/api_policy.json` của lượt chạy v1.0-results; tên chính sách, nguồn, nhãn và hành động của
  ba mức được thêm vào.
- **Ngưỡng dự phòng** `models/config.json`: ngưỡng 0,054 của `src.train`. API chỉ đọc file này khi thiếu
  `policy.json` (mục 6.2).

Phần mã của dịch vụ gồm bốn module Python và một trang web tĩnh:

- `api/main.py` khai báo các điểm truy cập (endpoint) và nạp chính sách rồi mô hình một lần khi khởi động.
- `api/predict.py` chạy `predict_proba` rồi đổi xác suất thành quyết định theo chính sách liên hệ.
- `api/schemas.py` kiểm tra dữ liệu vào và ra bằng Pydantic.
- `api/samples.py` chứa hai khách mẫu, dùng chung cho giao diện và kiểm thử.
- `frontend/` (`index.html`, `app.js`, `style.css`) là trang HTML/JavaScript tĩnh, do chính FastAPI phục vụ.

Mỗi lần gọi `/predict` chỉ chạy `predict_proba` cho một khách. Hệ thống không có cơ sở dữ liệu và không lưu
thông tin khách.

## 6.2. Chính sách quyết định trong demo

Demo dùng **chính sách top-k** (top-k policy) với **ngân sách liên hệ** k = 20% (quyết định D4, mục 5.3.6).
Hai mốc cắt là phân vị 80% và 60% của xác suất do mô hình triển khai dự đoán trên tập validation. Gọi p là xác
suất rời mạng của khách, hai mốc này chia khách thành ba mức rủi ro (Bảng 6.1).

**Bảng 6.1.** Ba mức rủi ro của demo (IBM; k = 20%; hai mốc cắt chọn trên tập validation, lấy từ
`models/policy.json`; giao diện hiển thị mốc cắt dạng phần trăm: 53,52% và 24,58%).

| Mức rủi ro (`tier`) | Điều kiện theo p | Nhóm khách trên tập validation | Hành động (`action`) | `contact` |
|---|---|---|---|---|
| Cao (`high`) | p ≥ 0,5352 | 20% có xác suất cao nhất | Nên liên hệ | `true` |
| Trung bình (`medium`) | 0,2458 ≤ p < 0,5352 | 20% kế tiếp | Theo dõi | `false` |
| Thấp (`low`) | p < 0,2458 | 60% còn lại | Không cần liên hệ | `false` |

Quy tắc nằm trong hàm `decide` của `api/predict.py`. Mức rủi ro được xét trên xác suất chưa làm tròn, và xác
suất bằng đúng một mốc cắt thuộc mức trên. Tên mức, hành động và cờ `contact` đều suy ra từ mức rủi ro. Vì
vậy `contact` là `true` khi và chỉ khi khách ở mức Cao, và khách mức Thấp không bao giờ được liên hệ. Mỗi kết
quả kèm một câu giải thích (`tier_reason`) nêu mốc cắt và ngân sách, ví dụ: "Xác suất từ 53,52% trở lên:
thuộc nhóm 20% khách có xác suất rời mạng cao nhất."

Trên tập test, mức Cao gồm 21,1% khách, với độ chuẩn xác 0,650 và độ phủ 0,518 (§10). Tỉ lệ này khác 20% vì
mốc cắt được chọn trên validation rồi giữ nguyên khi áp dụng cho khách khác.

**Vì sao demo không dùng ngưỡng tối ưu theo chi phí.** Ngưỡng tối ưu phụ thuộc mạnh vào giả định chi phí:
giữa ba kịch bản, ngưỡng đi từ 0,242 xuống 0,034, và tỉ lệ khách được liên hệ trên tập test tăng từ 41,3% lên
95,0% (§10). Ở kịch bản mặc định (Trung bình), ngưỡng 0,103 liên hệ 57,6% khách (§10). Top-k giữ số lần liên
hệ đúng theo ngân sách và không đổi khi giả định chi phí đổi. Cái giá là khoản tiết kiệm mô phỏng thấp hơn:
32.289 USD so với 51.354 USD của ngưỡng tối ưu ở kịch bản Trung bình (§10). Lập luận đầy đủ ở mục 5.3.6.

**Chính sách dự phòng.** Nếu thiếu `models/policy.json`, API vẫn chạy nhưng dùng một ngưỡng duy nhất trong
`models/config.json`. Đó là ngưỡng 0,054, tối ưu trên validation với hai chi phí giữ chỗ (placeholder)
`COST_FP` = 50 USD và `COST_FN` = 500 USD (§2). Khi đó không có mức Trung bình, và cả `/health` lẫn giao diện
báo `fallback` = `true` kèm lý do. Thiếu cả `config.json` thì ngưỡng là 0,5. Ngưỡng 0,054 chỉ để dự phòng:
nó liên hệ 74,3% khách của tập test (mục 5.3.1). Ví dụ, một khách hợp đồng hai năm đã dùng 60 tháng (cáp
quang, séc điện tử, cước 75,5 USD/tháng) có xác suất rời mạng 0,098. Ngưỡng 0,054 sẽ liên hệ khách này, còn
chính sách D4 xếp khách vào mức Thấp; `tests/test_api.py` giữ khách này làm một trường hợp kiểm thử. Ngược
lại, nếu `policy.json` có mặt nhưng sai (thiếu mốc cắt, mốc Trung bình lớn hơn mốc Cao, k ngoài khoảng
(0; 0,5], thiếu tên mức hay hành động), API dừng ngay khi khởi động thay vì âm thầm dùng ngưỡng khác.

## 6.3. Đặc tả API

API có bốn endpoint do nhóm viết và trang tài liệu do FastAPI tự sinh (Bảng 6.2). Các file của giao diện
được phục vụ dưới đường dẫn `/static/`.

**Bảng 6.2.** Các endpoint của API (`api/main.py`).

| Endpoint | Phương thức | Mô tả |
|---|---|---|
| `/` | GET | Giao diện web. `/?sample=high` hoặc `/?sample=low` điền khách mẫu và dự đoán ngay khi mở trang |
| `/health` | GET | Trạng thái dịch vụ: `status` (`ok` hoặc `model_not_loaded`), `model_loaded` và chính sách đang dùng (`policy`) |
| `/samples` | GET | Hai khách mẫu `high` và `low` (`api/samples.py`) |
| `/predict` | POST | Dự đoán cho một khách |
| `/docs` | GET | Tài liệu API tương tác (Swagger UI) do FastAPI sinh từ đặc tả OpenAPI tại `/openapi.json` |

**Đầu vào.** `/predict` nhận một đối tượng JSON (JavaScript Object Notation) gồm 19 trường của IBM Telco (mục 3.3.1): 15 trường phân loại
dạng chuỗi (như `gender`, `Contract`, `InternetService`, `PaymentMethod`), `SeniorCitizen` (0 hoặc 1),
`tenure` (số tháng, số nguyên không âm), `MonthlyCharges` (không âm) và `TotalCharges` (tùy chọn). Trước khi
dự đoán, API sắp lại các cột theo 18 cột đầu vào ghi trong `models/metadata.json`. `TotalCharges` vì vậy bị bỏ
qua, đúng như giao thức chính (mục 4.1.3), và giao diện không hỏi trường này.

**Kiểm tra đầu vào.** Pydantic kiểm tra kiểu và miền giá trị trước khi gọi mô hình. Thiếu trường bắt buộc,
sai kiểu (`"tenure": "abc"`) hoặc ra ngoài miền (`"tenure": -1`, `"SeniorCitizen": 2`) đều trả mã 422 kèm vị
trí của trường sai, ví dụ `["body", "tenure"]`. Khi thiếu file mô hình, API vẫn chạy, `/health` báo
`model_not_loaded` và `/predict` trả mã 503. Lỗi khác trong lúc dự đoán trả mã 500.

**Đầu ra.** Kết quả của `/predict` gồm các trường ở Bảng 6.3 (lớp `PredictionOutput` trong `api/schemas.py`).

**Bảng 6.3.** Các trường trong kết quả của `/predict`.

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `churn_probability` | số trong đoạn [0; 1] | Xác suất rời mạng đã hiệu chỉnh, làm tròn 6 chữ số thập phân |
| `tier` | `high`, `medium` hoặc `low` | Mức rủi ro theo Bảng 6.1 |
| `tier_label` | chuỗi | Tên mức rủi ro: Cao, Trung bình, Thấp |
| `action` | chuỗi | Hành động: Nên liên hệ, Theo dõi, Không cần liên hệ |
| `contact` | `true` hoặc `false` | Có liên hệ khách hay không; `true` khi và chỉ khi `tier` là `high` |
| `tier_reason` | chuỗi | Một câu giải thích mức rủi ro theo mốc cắt và ngân sách |
| `top_factors` | danh sách | 5 cột có độ quan trọng chung lớn nhất; mỗi phần tử gồm `feature`, `value` (giá trị của khách) và `impact` |
| `recommendation` | chuỗi | Gợi ý bước tiếp theo, theo mức rủi ro |
| `policy` | đối tượng | Chính sách đã áp dụng, giống trường `policy` của `/health`: `name`, `k`, `high_cutoff`, `medium_cutoff`, `scenario`, `commit`, `loaded_from`, `fallback`, `note`, `tiers` |

Trường `impact` so độ quan trọng của một cột với cột đứng đầu: tỉ số trên 0,6 là `high`, trên 0,3 là `medium`,
còn lại là `low`. Với mô hình triển khai, năm cột luôn là `tenure` và `Contract` (mức `high`), rồi
`MonthlyCharges`, `InternetService` và `PaymentMethod` (mức `medium`); hạn chế của cách làm này nêu ở mục 6.6.

**Ví dụ thật.** Yêu cầu (request) dưới đây là khách mẫu rủi ro cao (`HIGH_RISK` trong `api/samples.py`): nữ,
cao tuổi, mới dùng 1 tháng, hợp đồng theo tháng, cáp quang, có truyền hình và phim trực tuyến nhưng không có
bảo mật, sao lưu, bảo vệ thiết bị hay hỗ trợ kỹ thuật, trả bằng séc điện tử, cước 95 USD/tháng. Phản hồi
(response) lấy bằng `fastapi.testclient.TestClient` trên mã nguồn và mô hình cuối; phần dài được rút gọn bằng
dấu "…".

Yêu cầu `POST /predict`:

```json
{"gender": "Female", "SeniorCitizen": 1, "Partner": "No",
 "Dependents": "No", "tenure": 1, "PhoneService": "Yes",
 "MultipleLines": "No", "InternetService": "Fiber optic",
 "OnlineSecurity": "No", "OnlineBackup": "No",
 "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
 "StreamingMovies": "Yes", "Contract": "Month-to-month",
 "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
 "MonthlyCharges": 95.0, "TotalCharges": 95.0}
```

Phản hồi (mã 200):

```json
{
  "churn_probability": 0.809384,
  "tier": "high",
  "tier_label": "Cao",
  "action": "Nên liên hệ",
  "contact": true,
  "tier_reason": "Xác suất từ 53,52% trở lên: thuộc nhóm 20% khách …",
  "top_factors": [
    {"feature": "tenure", "value": "1", "impact": "high"},
    {"feature": "Contract", "value": "Month-to-month", "impact": "high"},
    {"feature": "MonthlyCharges", "value": "95.0", "impact": "medium"},
    …
  ],
  "recommendation": "Nên liên hệ trong đợt này. Nội dung gợi ý: …",
  "policy": {"name": "top_k", "k": 0.2, "high_cutoff": 0.5351758406619668,
             "medium_cutoff": 0.24577661618149804, "scenario": "moderate",
             "loaded_from": "models/policy.json", "fallback": false, …}
}
```

Xác suất 0,809 vượt mốc 0,5352, nên khách thuộc mức Cao và `contact` là `true`. Khách mẫu rủi ro thấp
(`LOW_RISK`: nam, đã dùng 72 tháng, hợp đồng hai năm, chỉ dùng điện thoại, cước 20 USD/tháng, trả bằng séc gửi
qua bưu điện) nhận xác suất 0,034 (`"churn_probability": 0.034102`), thuộc mức Thấp với hành động "Không cần
liên hệ" và `contact` là `false`.

## 6.4. Giao diện

Giao diện là một trang web chia hai cột (Hình 6.2). Cột trái là biểu mẫu "Thông tin khách hàng" gồm 18 trường,
xếp theo bốn nhóm: nhân khẩu học, hợp đồng và thanh toán, dịch vụ, cước. Mỗi ô ghi tên tiếng Việt kèm tên cột
gốc của dữ liệu, ví dụ "Số tháng sử dụng" và `tenure`. Các trường phân loại là danh sách chọn, nên từ giao
diện không gửi được giá trị lạ. Hai nút "Khách mẫu rủi ro cao" và "Khách mẫu rủi ro thấp" điền sẵn hai khách
lấy từ `/samples`.

Sau khi người dùng bấm "Dự đoán", cột phải hiện:

- xác suất rời mạng dạng phần trăm với 2 chữ số thập phân, tô màu theo mức rủi ro, kèm nhãn "Mức rủi ro: Cao",
  hành động "Nên liên hệ" và câu giải thích `tier_reason`;
- năm yếu tố mô hình dựa vào nhiều nhất, kèm giá trị của khách và mức quan trọng (cao, vừa, thấp). Ghi chú
  dưới tiêu đề nói rõ đây là độ quan trọng chung của mô hình, giống nhau cho mọi khách, và là mối liên hệ mô
  hình học được, không phải nguyên nhân rời mạng;
- gợi ý chăm sóc (`recommendation`). Với mức Cao, gợi ý là các luật đơn giản trên thông tin của khách: hợp
  đồng theo tháng thì đề xuất chuyển sang hợp đồng 1 hoặc 2 năm, khách dùng không quá 12 tháng thì chăm sóc
  khách mới, dùng Internet mà không có hỗ trợ kỹ thuật thì tặng hỗ trợ kỹ thuật, dùng cáp quang thì kiểm tra
  đường truyền; tối đa ba ý. Với mức Trung bình, gợi ý là xem lại ở lần chấm điểm sau hoặc khi ngân sách
  tăng; với mức Thấp là chăm sóc như bình thường. Giao diện ghi rõ gợi ý không phải tác động đã đo được của
  ưu đãi;
- thẻ "Chính sách liên hệ" lấy từ `/health`: ba mức rủi ro với mốc cắt (p ≥ 53,52%; 24,58% ≤ p < 53,52%;
  p < 24,58%) và hành động, kèm ghi chú rằng k là giả định về ngân sách, không chọn theo chi phí.

Nếu người dùng sửa biểu mẫu sau một lần dự đoán, kết quả cũ bị làm mờ và có dòng nhắc bấm "Dự đoán" lại. Lỗi
trả về từ API, như mã 422, hiện thành thông báo nêu tên trường sai. Nếu chưa nạp được mô hình, trang hiện
cảnh báo kèm lệnh tạo lại mô hình. Hình 6.2 là trang sau khi dự đoán cho khách mẫu rủi ro cao; Hình 6.3 là
kết quả của khách mẫu rủi ro thấp.

![Hình 6.2. Giao diện demo sau khi dự đoán cho khách mẫu rủi ro cao: biểu mẫu (trái); xác suất hiển thị 80,94%, mức rủi ro Cao, hành động "Nên liên hệ", năm yếu tố và gợi ý (phải, trên); chính sách liên hệ (phải, dưới).](../../figures/demo/demo_form_ketqua_cao.png)

*Hình 6.2. Giao diện demo sau khi dự đoán cho khách mẫu rủi ro cao: biểu mẫu (trái); xác suất hiển thị 80,94%, mức rủi ro Cao, hành động "Nên liên hệ", năm yếu tố và gợi ý (phải, trên); chính sách liên hệ (phải, dưới).*

![Hình 6.3. Kết quả cho khách mẫu rủi ro thấp: xác suất hiển thị 3,41%, mức rủi ro Thấp, hành động "Không cần liên hệ"; năm yếu tố giống Hình 6.2, chỉ khác giá trị của khách.](../../figures/demo/demo_ketqua_thap.png)

*Hình 6.3. Kết quả cho khách mẫu rủi ro thấp: xác suất hiển thị 3,41%, mức rủi ro Thấp, hành động "Không cần liên hệ"; năm yếu tố giống Hình 6.2, chỉ khác giá trị của khách.*

## 6.5. Triển khai

- **Đóng gói.** `Dockerfile` dựng image từ `python:3.13-slim`, cùng nhánh Python 3.13 với lúc huấn luyện
  (3.13.11, theo `models/metadata.json`). Image cài thư viện theo `requirements.txt` rồi chép `src/`, `api/`,
  `frontend/` và `models/` vào. Container chạy `uvicorn api.main:app` ở cổng lấy từ biến môi trường `PORT`,
  mặc định 8000.
- **Ghim phiên bản.** Theo tài liệu của scikit-learn, nạp một mô hình đã lưu bằng phiên bản khác là không được
  hỗ trợ, có thể cho kết quả khác hoặc làm dừng tiến trình Python; tài liệu khuyên dùng cùng thư viện, cùng
  phiên bản khi huấn luyện và khi chạy thật [@scikitlearn2025persistence]. `requirements.txt` vì vậy ghim đúng
  các phiên bản lúc huấn luyện: scikit-learn 1.8.0, numpy 2.4.3, pandas 2.3.3, scipy 1.17.1 và
  imbalanced-learn 0.14.2. FastAPI, uvicorn, Pydantic và joblib chỉ đặt phiên bản tối thiểu.
- **Chạy cục bộ.** Có hai cách: `uvicorn api.main:app --port 8000`, hoặc `docker compose up --build`. Cách
  thứ hai dựng image và gắn thư mục `models/` của máy vào container ở chế độ chỉ đọc. Sau đó mở
  `http://localhost:8000`. Vì `rf_best.joblib` không có trong git, file này phải có sẵn trong thư mục `models/`
  của máy; nếu thiếu, API vẫn chạy nhưng `/predict` trả mã 503.
- **Kênh công khai.** Kênh đã chọn là Hugging Face Spaces với Docker (quyết định D5). Đến khi hoàn thành báo
  cáo, nhóm chưa đưa demo lên Spaces nên chưa có URL công khai. Cho tới khi có URL, demo chạy cục bộ theo một
  trong hai cách trên; sau khi triển khai, cách chạy cục bộ vẫn là phương án dự phòng khi trình bày nếu mất
  mạng. Khi không có mạng, giao diện vẫn chạy đủ chức năng, chỉ thay phông chữ Inter (tải từ Google Fonts)
  bằng phông của hệ thống. Riêng trang `/docs` cần mạng, vì trang này tải mã Swagger UI từ mạng phân phối nội
  dung (content delivery network, CDN).
- **Kiểm thử tự động.** `tests/test_api.py` gồm 36 kiểm thử, chia ba nhóm. Nhóm thứ nhất kiểm tra chính sách
  liên hệ mà không cần mô hình: file chính sách đúng D4, xác suất bằng mốc cắt thuộc mức trên, xác suất ngoài
  [0; 1] bị từ chối, `contact` là `true` khi và chỉ khi mức rủi ro là Cao (8 giá trị xác suất trải trên ba
  mức), câu giải thích nêu ngân sách, cơ chế dự phòng, và file chính sách sai hoặc không đọc được bị từ chối.
  Nhóm thứ hai gọi API qua HTTP (HyperText Transfer Protocol): `/health`, `/samples`, trang chủ có hai nút khách mẫu, và lỗi 422 khi thiếu trường
  hoặc sai kiểu. Nhóm thứ ba cần mô hình: khách mẫu rủi ro cao được liên hệ, khách mẫu rủi ro thấp và khách
  hợp đồng hai năm dùng 60 tháng ở mức Thấp, `TotalCharges` là tùy chọn. Với ba khách này, kiểm thử còn xác
  nhận `contact` khớp với mức rủi ro, còn tên mức và hành động khớp Bảng 6.1. Một kiểm thử cần thêm dữ liệu
  IBM: nó tính lại phân vị 80% và 60% của xác suất trên tập validation và so với `models/policy.json`, sai
  lệch cho phép 10⁻⁹. Khi chạy cục bộ với mô hình và dữ liệu, cả 36 kiểm thử đều đạt.
- **Tích hợp liên tục (continuous integration, CI).** GitHub Actions (`.github/workflows/ci.yml`) cài
  `requirements.txt` trên Python 3.13 và chạy toàn bộ kiểm thử cho mọi pull request và mọi lần push lên
  `main`. Trên CI không có mô hình và dữ liệu (cả hai không có trong git), nên 5 kiểm thử cần mô hình của
  `tests/test_api.py` tự bỏ qua; 31 kiểm thử còn lại vẫn chạy.
- **Kiểm chứng khi đóng gói.** Khi chạy thử image với cùng file mô hình, khách mẫu rủi ro cao nhận cùng xác
  suất 0,809 như khi chạy trực tiếp trên Windows.

## 6.6. Hạn chế của hệ thống demo

- **Yếu tố chính là độ quan trọng chung, không riêng cho từng khách.** `top_factors` xếp các cột theo độ quan
  trọng MDI chung của mô hình trong `models/metadata.json`. Mọi khách nhận cùng năm cột theo cùng thứ tự, chỉ
  khác giá trị, và kết quả không cho biết yếu tố nào đẩy xác suất lên hay kéo xuống. Danh sách chỉ xét 18 cột
  gốc, chiếm 66,3% tổng độ quan trọng; 33,7% còn lại thuộc 6 đặc trưng tạo thêm, trong đó `charges_per_tenure`
  là đầu vào quan trọng nhất của mô hình (0,203) nhưng không xuất hiện. Giải thích riêng từng khách bằng SHAP
  đã có (hàm `explain_customer` trong `src/explain.py`, mục 5.2.5) nhưng chưa nối vào API.
- **Giá trị phân loại lạ không bị chặn.** Pydantic chỉ kiểm tra các trường phân loại là chuỗi. Bộ mã hóa
  one-hot (`handle_unknown="ignore"`) mã hóa giá trị lạ thành toàn số 0, nên API vẫn trả kết quả mà không báo
  lỗi. Ví dụ, đổi `Contract` của khách mẫu rủi ro cao thành `"abc"` vẫn nhận mã 200, xác suất 0,748 và mức
  Cao; cảnh báo chỉ in ra ở phía máy chủ. Giao diện tránh được lỗi này nhờ danh sách chọn, nhưng lời gọi API
  trực tiếp thì không.
- **Chỉ chấm điểm từng khách.** API không có endpoint chấm điểm theo lô (batch scoring). Chính sách top-k vốn
  xếp hạng cả danh sách khách rồi lấy k% đầu; demo xấp xỉ việc này bằng hai mốc cắt cố định lấy từ
  validation. Tỉ lệ khách thật sự rơi vào mức Cao vì vậy phụ thuộc vào nhóm khách được chấm: 21,1% thay vì 20%
  trên tập test (§10).
- **Mốc cắt gắn với một mô hình.** Khi huấn luyện lại, phải tính lại và chép lại `models/policy.json`. Kiểm
  thử so mốc cắt với mô hình phát hiện được việc quên này, nhưng chỉ chạy trên máy có mô hình và dữ liệu,
  không chạy trên CI.
- **Gợi ý chưa được kiểm chứng.** Gợi ý chăm sóc là luật viết tay, không phải tác động đo được của ưu đãi.
  Chính sách cũng xếp khách theo rủi ro rời mạng, không theo mức phản ứng với ưu đãi (mục 5.3.6).
- **Chưa sẵn sàng cho vận hành thật.** Hệ thống chưa có xác thực người dùng, ghi log dự đoán hay giám sát dữ
  liệu trôi, và chưa triển khai công khai (mục 6.5, mục 7.2). Image còn cài cả các gói chỉ dùng khi phát triển
  (Jupyter, pytest) vì dùng chung một `requirements.txt`.

## Nguồn trích dẫn của mục

- [@scikitlearn2025persistence] scikit-learn developers, "10. Model persistence," *scikit-learn 1.8.0 documentation*, 2025. [Online]. Available: https://scikit-learn.org/1.8/model_persistence.html (accessed Dec. 5, 2026). — https://scikit-learn.org/1.8/model_persistence.html
