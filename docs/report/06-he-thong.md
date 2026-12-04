# Chương 6. Hệ thống demo

> Bản nháp — Hải Anh. Các chỗ `[chờ deploy]` điền sau khi có URL công khai và ảnh chụp giao diện.
> Số liệu theo tag `v1.0-results` (§ = mục trong `reports/results_snapshot.md`).

Chương này mô tả cách mô hình đã huấn luyện được đóng gói thành một ứng dụng web: người dùng nhập thông tin
một khách hàng và nhận lại xác suất rời mạng, mức rủi ro, các yếu tố chính và khuyến nghị chăm sóc.

## 6.1. Kiến trúc

Hệ thống gồm ba phần tách biệt: pipeline huấn luyện chạy một lần, các file kết quả, và dịch vụ web chỉ
đọc các file đó (Hình 6.1).

```
Huấn luyện (offline)                    Sản phẩm (file)                 Dịch vụ web (Docker)
────────────────────                    ───────────────                 ────────────────────
python -m src.train --tune      ──►     models/rf_best.joblib   ──┐
  (tiền xử lý + RF + Platt)             models/metadata.json    ──┼──►  FastAPI  ──►  Giao diện HTML/JS
python -m src.policy_analysis   ──►     api/policy.json         ──┘     /predict      (trình duyệt)
  (mốc cắt top-k trên validation)                                       /health
```

*Hình 6.1. Kiến trúc hệ thống demo.*

- **Model** (`models/rf_best.joblib`, khoảng 17 MB): toàn bộ pipeline gồm tiền xử lý (impute, one-hot,
  đặc trưng tạo thêm) và Random Forest đã hiệu chỉnh xác suất bằng Platt scaling (mục 4.2). Vì tiền xử lý
  nằm trong pipeline, API nhận dữ liệu thô đúng như người dùng nhập, không phải tự biến đổi.
- **Metadata** (`models/metadata.json`): danh sách cột đầu vào, tầm quan trọng đặc trưng toàn cục và phiên
  bản thư viện lúc train.
- **Chính sách quyết định** (`api/policy.json`): hai mốc cắt xác suất của chính sách top-k (D4, mục 5.3).
- **API** (FastAPI): nạp ba file trên một lần khi khởi động. Mỗi request chỉ chạy một lần `predict_proba`.
- **Giao diện**: trang HTML/JS tĩnh do chính FastAPI phục vụ tại `/`, nên chỉ cần một dịch vụ duy nhất.

## 6.2. Chính sách quyết định trong demo

Demo dùng chính sách **top-k theo ngân sách liên hệ** với k = 20% (D4, `docs/de-xuat-d3-d4.md`). Hai mốc
cắt là quantile của xác suất dự đoán trên tập validation:

| Mức rủi ro | Điều kiện | Nhãn | Hành động |
|---|---|---|---|
| High | xác suất ≥ 0,535 (k% khách rủi ro nhất) | Churn | Liên hệ ngay |
| Medium | 0,246 ≤ xác suất < 0,535 (k% kế tiếp) | No Churn | Theo dõi |
| Low | xác suất < 0,246 | No Churn | Không cần liên hệ |

*Bảng 6.1. Chính sách top-k trong demo (k = 20%, mốc cắt chọn trên tập validation, lấy từ `api/policy.json`).
Mốc cắt cao 0,535 khớp §10.*

Nhãn và mức rủi ro dùng chung một quy tắc, nên không có khách "rủi ro thấp" mà vẫn bị gắn nhãn Churn.
Ngưỡng tối ưu chi phí (0,054, §2) không dùng cho demo vì nó thay đổi mạnh theo giả định chi phí và sẽ
liên hệ khoảng ba phần tư số khách (mục 5.3).

## 6.3. Đặc tả API

| Endpoint | Phương thức | Mô tả |
|---|---|---|
| `/` | GET | Giao diện web |
| `/health` | GET | Trạng thái dịch vụ: `status`, `model_loaded`, `threshold` (mốc cắt cao) |
| `/predict` | POST | Dự đoán cho một khách |
| `/docs` | GET | Tài liệu API tự sinh (Swagger UI) |

*Bảng 6.2. Các endpoint của API.*

**Đầu vào** của `/predict` là 19 trường của bộ IBM (Bảng 3.x): 16 trường phân loại (giới tính, hợp đồng,
dịch vụ, phương thức thanh toán…), `SeniorCitizen` (0/1), `tenure` (số tháng, ≥ 0), `MonthlyCharges`
(≥ 0) và `TotalCharges` (tùy chọn). `TotalCharges` không bắt buộc vì model không dùng cột này (ablation A1,
mục 5.2).

Ví dụ request và response cho một khách hợp đồng theo tháng, mới dùng 1 tháng, cáp quang, thanh toán bằng
séc điện tử:

```json
POST /predict
{"gender": "Female", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No", "tenure": 1,
 "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
 "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
 "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
 "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0}
```

```json
{"churn_probability": 0.8094, "prediction": "Churn", "risk_level": "High",
 "threshold": 0.5352, "top_factors": [{"feature": "tenure", "value": "1", "impact": "high"}, ...],
 "recommendation": "Contact now (top 20% churn risk): offer a longer-term contract with discount; ..."}
```

**Kiểm tra đầu vào.** FastAPI dùng Pydantic kiểm tra kiểu và miền giá trị trước khi gọi model. Thiếu trường
bắt buộc hoặc sai kiểu (ví dụ `tenure = "abc"`) trả lỗi 422 kèm tên trường sai. Khi chưa có file model,
API vẫn chạy và `/predict` trả lỗi 503.

## 6.4. Giao diện

Người dùng điền thông tin khách theo từng nhóm (thông tin cá nhân, dịch vụ, hợp đồng và cước) rồi bấm
dự đoán. Kết quả hiển thị xác suất rời mạng, nhãn mức rủi ro theo màu, các yếu tố chính và khuyến nghị.

`[chờ deploy]` Hình 6.2: form nhập thông tin. Hình 6.3: kết quả của một khách rủi ro cao.

## 6.5. Triển khai

- **Đóng gói:** một Docker image (`python:3.13-slim`) chứa code, giao diện và model. Phiên bản Python và
  các thư viện ảnh hưởng tới file model (scikit-learn 1.8.0, numpy 2.4.3, pandas 2.3.3…) được ghim đúng như
  lúc train, vì file `.joblib` nạp bằng phiên bản khác có thể lỗi hoặc cho kết quả sai mà không báo.
- **Kênh công khai:** Hugging Face Spaces, Docker SDK (D5). URL: `[chờ deploy]`.
- **Chạy cục bộ:** `uvicorn api.main:app --port 8000` hoặc `docker compose up --build`, rồi mở
  `http://localhost:8000`. Đây cũng là phương án dự phòng khi trình bày nếu mạng hỏng.
- **Kiểm thử tự động:** `tests/test_api.py` kiểm tra `/health`, lỗi 422, khách rủi ro cao và thấp, và
  quy tắc "chỉ mức High mới là Churn". GitHub Actions chạy toàn bộ test cho mọi pull request.
- **Kiểm chứng khi đóng gói:** model chạy trong container trả cùng xác suất như khi chạy trực tiếp trên
  Windows (0,8094 cho khách ở ví dụ trên).

## 6.6. Hạn chế của hệ thống demo

- Các yếu tố chính (`top_factors`) hiện lấy từ tầm quan trọng đặc trưng **toàn cục**, nên mọi khách có
  cùng danh sách yếu tố, chỉ khác giá trị. Giải thích riêng cho từng khách bằng SHAP đã có
  (`src/explain.py::explain_customer`, mục 5.2) nhưng chưa nối vào API.
- Giá trị phân loại lạ (ví dụ `Contract = "abc"`) chưa bị chặn. Bộ mã hóa one-hot bỏ qua giá trị lạ nên API
  vẫn trả kết quả.
- Không có xác thực người dùng, ghi log, giám sát dữ liệu trôi hay dự đoán theo lô. Đây là các phần cần thêm
  nếu đưa vào dùng thật (mục 7.1).
