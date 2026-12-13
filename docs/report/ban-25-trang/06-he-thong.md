# Chương 6. Hệ thống demo

## 6.1. Kiến trúc

Hệ thống tách làm ba phần (Hình 6.1): pipeline huấn luyện chạy ngoại tuyến một lần, thư mục `models/` chứa các
tệp đã xuất, và dịch vụ web FastAPI chạy trên uvicorn chỉ đọc các tệp đó. Một tiến trình trên một cổng vừa trả
lời giao diện lập trình ứng dụng (API) vừa phục vụ giao diện web tĩnh; hệ thống không dùng cơ sở dữ liệu và không lưu thông tin khách. Thư mục
`models/` gồm `rf_best.joblib` (16,9 MB, chứa cả pipeline tiền xử lý nên API nhận thẳng dữ liệu thô),
`metadata.json` (18 cột đầu vào, độ quan trọng MDI, mã băm dữ liệu, phiên bản thư viện), `policy.json` (hai mốc
cắt) và `config.json` (ngưỡng dự phòng).

![Hình 6.1. Kiến trúc hệ thống demo: giao diện gọi API FastAPI; API nạp mô hình và chính sách từ thư mục models/ một lần khi khởi động; toàn bộ được đóng gói trong Docker.](../../../figures/diagrams/h6_1_kien_truc.png){width=78%}

## 6.2. Chính sách quyết định và API

**Bảng 6.1.** Ba mức rủi ro của chính sách top-k 20% trong demo (IBM; mốc cắt chọn trên validation, lưu trong
`models/policy.json`).

| Mức rủi ro | Điều kiện theo xác suất $p$ | Nhóm trên validation | Hành động | Liên hệ |
|---|---|---|---|---|
| Cao | $p \ge 0,5352$ | 20% cao nhất | Nên liên hệ | Có |
| Trung bình | $0,2458 \le p < 0,5352$ | 20% kế tiếp | Theo dõi | Không |
| Thấp | $p < 0,2458$ | 60% còn lại | Không cần liên hệ | Không |

Hàm `decide` (`api/predict.py`) so xác suất chưa làm tròn với hai mốc cắt và chỉ đặt `contact = true` cho khách
ở mức Cao. Nếu thiếu `policy.json`, API chuyển sang ngưỡng dự phòng 0,054 và báo `fallback = true` trên `/health`
lẫn trên giao diện; nếu `policy.json` sai cấu trúc, API dừng ngay khi khởi động thay vì chạy với chính sách sai.

Dịch vụ có năm endpoint (`api/main.py`): `GET /` (giao diện web), `GET /health` (trạng thái mô hình và chính
sách), `GET /samples` (hai khách mẫu), `POST /predict` và `GET /docs` (Swagger UI). `/predict` nhận JSON 19 trường
của IBM Telco; Pydantic trả mã 422 kèm vị trí trường khi thiếu trường, sai kiểu hay vượt miền (`"tenure": -1`), và
API trả mã 503 khi chưa nạp được mô hình. Phản hồi gồm xác suất, mức rủi ro, hành động, lý do, 5 yếu tố chính và
gợi ý chăm sóc. Trên mô hình `v1.0-results`, khách mẫu rủi ro cao (1 tháng, hợp đồng theo tháng, cáp quang,
Electronic check) nhận xác suất 0,809, mức Cao; khách mẫu rủi ro thấp (72 tháng, hợp đồng hai năm) nhận 0,034,
mức Thấp.

## 6.3. Giao diện, đóng gói và kiểm thử

Trang web chia hai cột (Hình 6.2). Cột trái là biểu mẫu 18 trường xếp theo bốn nhóm, dùng danh sách chọn cho
biến phân loại và có nút điền khách mẫu. Cột phải hiển thị xác suất, mức rủi ro, hành động, 5 yếu tố chính, tối
đa 3 gợi ý chăm sóc và thẻ chính sách liên hệ. Khi người dùng sửa biểu mẫu, kết quả cũ bị làm mờ để tránh đọc
nhầm. Giao diện ghi rõ các yếu tố là độ quan trọng chung của mô hình, không phải nguyên nhân rời mạng của riêng
khách đó.

![Hình 6.2. Giao diện demo với khách mẫu rủi ro cao: xác suất 80,94%, mức Cao, hành động "Nên liên hệ", năm yếu tố chính, gợi ý chăm sóc và thẻ chính sách.](../../../figures/demo/demo_form_ketqua_cao.png){width=52%}

`Dockerfile` dùng nền `python:3.13-slim` trùng phiên bản Python lúc huấn luyện, và `requirements.txt` ghim chặt
scikit-learn 1.8.0, numpy 2.4.3 và pandas 2.3.3, vì scikit-learn không bảo đảm nạp được mô hình lưu từ phiên bản
khác. Hệ thống chạy bằng `docker compose up --build` tại `http://localhost:8000` và cho cùng xác suất 0,809 như
khi chạy trực tiếp. Kho mã có 123 kiểm thử tự động, trong đó 36 kiểm thử dành cho API (logic chính sách, mã lỗi
HTTP, đối chiếu mốc cắt với dữ liệu); GitHub Actions chạy kiểm thử cho mọi pull request và mọi lần push lên
`main`. Nền tảng công khai dự kiến là Hugging Face Spaces, hiện chưa triển khai.
