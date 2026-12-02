# Bộ câu hỏi bảo vệ — Nhóm 3

> Người tổng hợp: Hải Anh. Mỗi người viết câu trả lời vào `docs/defense_qa/<tên>.md` (theo mẫu
> `namkhanh.md`), mỗi câu trả lời 2–4 câu, có số liệu thì ghi mục snapshot (§). **Hạn 17/12.**
> Hải Anh gộp vào file này sau khi có tag `v1.0-results`, rồi cả nhóm tập trả lời ở 2 buổi tổng duyệt.

## Trạng thái

| Người | Phần | File | Trạng thái |
|---|---|---|---|
| Hải Anh | Bài toán, hệ thống, triển khai | mục "Hải Anh" bên dưới | có nháp (6 câu) |
| Nam Khánh | Random Forest, thí nghiệm | `docs/defense_qa/namkhanh.md` | có nháp (10 câu), chờ cập nhật số theo tag |
| Quỳnh Anh | Dữ liệu, EDA | `docs/defense_qa/quynhanh.md` | chưa có |
| Thùy Linh | DT, KNN, SVM | `docs/defense_qa/thuylinh.md` | chưa có |
| Nhật Linh | Đánh giá, ngưỡng, kinh doanh | `docs/defense_qa/nhatlinh.md` | chưa có |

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
4. Ngưỡng ≈ 0.06 có hợp lý không? Nó phụ thuộc vào giả định nào?
5. Calibration là gì? ECE đo cái gì? Vì sao phải calibrate trước khi tối ưu ngưỡng?
6. `classification` cost khác `action` cost thế nào? Nhóm chọn cách nào và vì sao?
7. Con số "tiết kiệm" có phải lợi nhuận thật không? Muốn kiểm chứng thì phải làm thí nghiệm gì?

**Nam Khánh:** xem `docs/defense_qa/namkhanh.md`.

---

## Hải Anh — bài toán, hệ thống, triển khai

**1. Bài toán churn có ý nghĩa kinh doanh gì? Vì sao dùng học máy thay vì luật cố định?**
Giữ một khách đang có thường rẻ hơn tìm một khách mới [cần trích dẫn], nên nhà mạng muốn biết sớm khách
nào sắp rời đi để ưu tiên chăm sóc. Luật cố định (ví dụ "hợp đồng theo tháng và đã khiếu nại") chỉ bắt
được vài tổ hợp người viết luật nghĩ ra, và không cho biết mức rủi ro. Mô hình học tương tác giữa nhiều
đặc trưng từ dữ liệu, trả về xác suất để xếp hạng khách, và được đánh giá khách quan trên tập test:
trên IBM, RF đạt ROC-AUC 0,851 so với 0,5 của mô hình đoán ngẫu nhiên (§1).

**2. Kiến trúc hệ thống thế nào: từ model đã train tới API và giao diện?**
`src.train` huấn luyện pipeline (tiền xử lý + RF đã calibrate) và lưu 3 file: `models/rf_best.joblib`
(model), `config.json` (ngưỡng quyết định), `metadata.json` (danh sách cột, tầm quan trọng đặc trưng,
phiên bản thư viện). FastAPI nạp 3 file này một lần khi khởi động. `POST /predict` nhận thông tin khách,
kiểm tra kiểu dữ liệu bằng Pydantic, trả về xác suất, nhãn, mức rủi ro, các yếu tố chính và khuyến nghị.
Giao diện là trang HTML/JS tĩnh do chính FastAPI phục vụ, gọi `/predict` và hiển thị kết quả. Tất cả đóng
gói trong một Docker image.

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
`python -m src.train`, kiểm tra số liệu trong snapshot, rồi build lại image và khởi động lại dịch vụ. Hệ thống demo không cần credential nào. Token dùng để deploy chỉ nằm
trong biến môi trường của nền tảng, không bao giờ commit vào git.

**6. Nếu đưa vào dùng thật, hệ thống demo còn thiếu gì?**
- Giám sát: ghi log request, theo dõi phân bố đầu vào và tỉ lệ dự đoán churn để phát hiện dữ liệu trôi
  (data drift).
- Đánh giá lại định kỳ trên khách đã thực sự rời mạng, train lại theo lịch, có quy trình duyệt trước khi
  thay model.
- Bảo mật: xác thực người gọi API, giới hạn tần suất gọi, chặn giá trị phân loại lạ.
- Dự đoán theo lô cho toàn bộ tập khách thay vì từng khách một.
- Chi phí thật thay cho chi phí giả định, và thử nghiệm A/B chiến dịch giữ chân để đo hiệu quả thật.
