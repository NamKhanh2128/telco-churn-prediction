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

Dịch vụ có bảy endpoint (`api/main.py`): `GET /` (giao diện web), `GET /health` (trạng thái mô hình và chính
sách), `GET /samples` (hai khách mẫu), `GET /model-info` (thẻ mô hình), `POST /predict`, `POST /batch` và `GET /docs`
(Swagger UI). `/predict` nhận JSON 19 trường của IBM Telco; Pydantic trả mã 422 kèm vị trí trường khi thiếu
trường, sai kiểu, vượt miền (`"tenure": -1`) hay có giá trị phân loại lạ, và API trả mã 503 khi chưa nạp được mô
hình. Phản hồi gồm xác suất, mức rủi ro, hành động, lý do, 5 đóng góp SHAP lớn nhất của chính khách đó và các ưu
đãi giữ chân (`api/offers.py`): xác suất nếu khách nhận từng thay đổi như hợp đồng 1 hoặc 2 năm, hỗ trợ kỹ thuật,
thanh toán tự động (mối liên hệ mô hình học được, chưa phải tác động đo được). `/batch` nhận file CSV hoặc Excel (tối đa 5 MB, 20.000 khách), trả kết quả và ưu đãi tốt nhất của từng
khách, và báo dòng lỗi kèm lý do thay vì từ chối cả file.

## 6.3. Giao diện, đóng gói và kiểm thử

![Hình 6.2. Màn hình Danh sách gọi với 1.057 khách của tập test IBM: danh sách xếp theo nguy cơ, kết quả cuộc gọi đã ghi và khách đang chọn với ưu đãi đề xuất.](../../../figures/demo/demo_danh_sach_goi.png){width=80%}

Giao diện web viết cho nhân viên chăm sóc khách hàng, gồm ba màn hình. Màn hình *Danh sách gọi* (Hình 6.2) nhận file khách hàng, xếp khách theo xác suất giảm dần và cho nhập số khách
tổng đài gọi được (mặc định 20%); phần kế hoạch cho biết số khách sắp rời gặp được, tỉ lệ gọi trúng và lợi ích ròng
ước tính theo ba kịch bản chi phí của Bảng 4.3. Chọn một khách sẽ hiện ưu đãi nên đề xuất, gợi ý khi gọi và các
yếu tố SHAP làm tăng hay giảm nguy cơ; nhân viên ghi kết quả cuộc gọi và ghi chú (lưu trên trình duyệt), rồi xuất
danh sách ra Excel. Màn hình *Thử một khách* chấm lại ngay khi sửa từng trường; màn hình *Về mô hình* trình bày chỉ
số trên tập test bằng ngôn ngữ nghiệp vụ cùng các giới hạn của mô hình.

`Dockerfile` dùng nền `python:3.13-slim` trùng phiên bản Python lúc huấn luyện, và `requirements.txt` ghim chặt
scikit-learn 1.8.0, numpy 2.4.3 và pandas 2.3.3, vì scikit-learn không bảo đảm nạp được mô hình lưu từ phiên bản
khác. Hệ thống chạy bằng `docker compose up --build` tại `http://localhost:8000`, cho cùng kết quả như khi chạy trực
tiếp, và được triển khai công khai trên Railway tại <https://canh-bao-roi-mang-production.up.railway.app>. Kho
mã có 150 kiểm thử tự động, trong đó 63 kiểm thử dành cho API (logic chính sách, mã lỗi HTTP, chấm file, ưu đãi,
đối chiếu mốc cắt với dữ liệu); GitHub Actions chạy kiểm thử cho mọi pull request và mọi lần push lên `main`.
