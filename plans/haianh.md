# Plan — Lê Hải Anh · Hệ thống & sản phẩm cuối

> Nhóm trưởng: Nguyễn Đức Nam Khánh. Việc chốt D1–D6 với giảng viên: Mai Thùy Linh.

- **Branch:** `haianh/system-deploy`
- **Vùng file phụ trách:**
  - Hệ thống: `api/`, `frontend/`, `Dockerfile`, `docker-compose.yml`, `requirements*.txt`,
    `tests/test_api.py` (mới), `.github/`
  - Tài liệu: `README.md`, `.gitignore`, `PLAN.md`, `mustdo.md`, `docs/slides/`, `docs/defense_qa.md`
  - Báo cáo: `docs/report/00-outline.md`, `01-gioi-thieu.md`, `06-he-thong.md`, `07-1-ket-luan.md`
    và bản ráp cuối cùng
- **Mục tiêu:**
  1. Hỗ trợ Thùy Linh chuẩn bị tài liệu chốt D1–D6 với giảng viên.
  2. Môi trường chạy giống nhau cho mọi người (phiên bản thư viện, CI) và demo công khai chạy đúng
     model của tag `v1.0-results`.
  3. Ráp các sản phẩm cuối: báo cáo, slide, bộ câu hỏi bảo vệ.

## Đọc trước

- `PLAN.md` (mục 3, 6–7), `mustdo.md` (mục P0), `reports/results_snapshot.md`
- `api/main.py`, `api/predict.py`, `api/schemas.py`, `frontend/index.html`, `frontend/app.js`
- `Dockerfile`, `docker-compose.yml`, `requirements.txt`
- `tests/test_pipeline.py` (để biết test nào cần dữ liệu thật)

## Việc cần làm

### Tuần 1 (24–29/11) — chốt giao thức, môi trường chung

- [x] **Chuẩn bị 1 trang tóm tắt cho giảng viên** (nháp: `docs/brief_giang_vien.md`, chuyển cho Thùy Linh), gồm:
  - 3 dataset; kết quả snapshot §1 và §3.
  - Lý do Iranian khớp mô tả đề tài (khiếu nại, tần suất sử dụng, gói cước…).
  - Rủi ro của dữ liệu Iranian: dòng trùng lặp; `Complains`/`Status`/`Customer Value` có thể chưa
    có tại thời điểm dự đoán.
  - Đề xuất chi phí của Nhật Linh.
  - ✅ Xong (04/12): mục 4 đã có đề xuất chi phí của Nhật Linh.

  Quỳnh Anh và Nhật Linh gửi phần của họ trước 27/11.
- [x] Nhận kết quả D1, D2, D3, D6 từ Thùy Linh (người gặp giảng viên) để cập nhật schema API/giao diện.
  - ✅ D1–D6 ghi vào `PLAN.md` (PR #7, 04/12).
- [x] Viết `docs/report/00-outline.md`: dàn ý chương/mục, số trang dự kiến, danh sách hình/bảng và
  người phụ trách, quy ước trình bày (đánh số hình, trích dẫn, thuật ngữ Việt–Anh).
- [x] **Ghim phiên bản:** `requirements.txt` hiện chỉ có `>=`, nhưng file model `.joblib` phụ thuộc
  đúng phiên bản `scikit-learn`. Máy train hiện tại: Python 3.13, scikit-learn 1.8.0, pandas 2.3.3.
  Còn `Dockerfile` đang dùng `python:3.11-slim`.
  → Tạo `requirements-lock.txt` (`pip freeze`) hoặc ghim các gói chính, và đồng bộ phiên bản Python
  trong Docker với môi trường train.
  - ✅ Xong (01/12): ghim đúng phiên bản trong snapshot; Docker `python:3.13-slim`. Nhánh `haianh/ci-pin`.
- [x] **CI (GitHub Actions):** `.github/workflows/ci.yml` chạy `python -m pytest -q` cho mọi PR.
  Các test đọc CSV thật sẽ fail trên CI vì dữ liệu không có trong git → thêm
  `pytest.mark.skipif(not path.exists(), ...)` cho các test đó (PR nhỏ, làm sớm; báo Nam Khánh vì
  `tests/test_pipeline.py` thuộc vùng của Khánh).
  - ✅ Xong (01/12): `.github/workflows/ci.yml` + test tự skip khi thiếu CSV. Nhánh `haianh/ci-pin`.

### Tuần 2 (30/11–06/12) — API, khung slide

- [x] **Kích thước model deploy:** nén bằng `joblib.dump(..., compress=3)`, kết hợp phương án
  calibration mà Nam Khánh chốt. Mục tiêu < 25 MB; so metric trước/sau qua snapshot.
  - ✅ Khánh đã chốt (24–25/11): 1 rừng + sigmoid, 17 MB, nén còn 6,6 MB (snapshot §8). Không cần làm thêm.
- [x] **Nếu D1 = Iranian:** đổi API và giao diện sang schema Iranian:
  - `api/schemas.py`: 13 trường, có ràng buộc miền giá trị theo `docs/data_dictionary.md` của Quỳnh Anh.
  - Form trong `frontend/index.html` và `frontend/app.js`.
  - Hàm top factors trong `api/predict.py`.
  - ⚪ Không cần: D1 = IBM.

  Hoặc thiết kế API chọn dataset theo `models/metadata.json`. Bắt đầu tuần 2, xong tuần 3.
- [x] **Áp dụng chính sách D4 vào API** theo cấu hình Nhật Linh gửi (ngưỡng / top-k / mức rủi ro).
  Hiện `risk_level` dùng cứng 0.7 và ngưỡng chi phí.
  (Tùy chọn) top factors theo SHAP từng khách, hàm do Nam Khánh cung cấp.
  - ✅ Xong (04/12): top-k k = 20%, mốc cắt 0,5352 / 0,2458 trong `api/policy.json`; chỉ High là Churn. SHAP từng khách (tùy chọn) chưa làm.
  - ✅ Cập nhật (05/12): API đọc chính sách từ `models/policy.json` (`api/policy.json` đã bỏ), ba mức
    Cao / Trung bình / Thấp với hành động "Nên liên hệ" / "Theo dõi" / "Không cần liên hệ"; chỉ mức Cao
    có `contact = true`. Khách mẫu dùng chung ở `api/samples.py` (nút "Khách mẫu", `/?sample=high|low`).
- [ ] **Review PR** về API, giao diện, CI và tài liệu.
- [ ] **Khung slide** (mẫu + bố cục 15–20 slide) gửi cả nhóm **trước 06/12**: bài toán → dữ liệu →
  phương pháp → kết quả so sánh → RF & giải thích → ngưỡng/kinh doanh → demo → hạn chế → kết luận.
  Ghi rõ ai làm slide nào (mỗi người 2–3 slide phần của mình).
  - ✅ `docs/slides/00-khung.md` đã vào `main`; Nhật Linh, Thùy Linh đã dùng. Còn báo cả nhóm hạn nội dung 13/12.

### Tuần 3 (07–13/12) — deploy và viết

- [ ] **Deploy (D5):** Render (Docker) hoặc Hugging Face Spaces (Docker SDK). Vì `*.joblib` bị ignore,
  chọn một cách đưa model của tag `v1.0-results` lên:
  - (a) upload model làm asset của GitHub Release gắn tag `v1.0-results`, Dockerfile tải về khi build;
  - (b) đẩy model lên Hugging Face Hub;
  - (c) nếu model sau khi nén < 50 MB, thêm ngoại lệ `!models/deploy/*.joblib` vào `.gitignore`.
  - ✅ Chốt (01/12): Hugging Face Spaces (Docker). Free 16 GB RAM; Render free ngủ sau 15 phút. Chưa deploy.

  **Không commit token/secret** — dùng biến môi trường của nền tảng. Kiểm tra `/health`, `/predict`,
  giao diện trên URL công khai; ghi URL vào `README.md`.
- [x] **`tests/test_api.py`** dùng `fastapi.testclient.TestClient`: `/health` 200; `/predict` 200 với
  1 khách rủi ro cao và 1 khách rủi ro thấp; 422 khi thiếu trường bắt buộc. Skip nếu chưa có model.
  - ✅ Xong (01/12), nhánh `haianh/ci-pin`.
- [x] **Chương 1 – Giới thiệu:** bối cảnh churn trong viễn thông, chi phí giữ chân so với tìm khách
  mới, phát biểu bài toán phân loại nhị phân, mục tiêu, phạm vi, đóng góp.
  - ⏳ Nháp (04/12): đã ghi IBM là dataset chính; còn `[cần trích dẫn]`.
  - ✅ Bản cuối (05/12): `docs/report/01-gioi-thieu.md`, đã đủ trích dẫn.
- [x] **Chương 6 – Hệ thống demo:**
  - Sơ đồ kiến trúc: pipeline huấn luyện → model artifact + `metadata.json` → FastAPI → giao diện.
  - Đặc tả API (request/response mẫu), ảnh chụp giao diện, hướng dẫn chạy local/Docker, URL công khai.
  - ⏳ Nháp: `docs/report/06-he-thong.md` (04/12); chờ URL và ảnh chụp sau deploy.
  - ✅ Bản cuối (05/12): `docs/report/06-he-thong.md` có sơ đồ kiến trúc (Hình 6.1), đặc tả API, ảnh
    chụp giao diện chạy local (`figures/demo/`), hướng dẫn chạy local/Docker. Chương ghi rõ chưa có URL
    công khai vì chưa deploy (D5); thêm URL khi deploy xong.
- [ ] Làm 2–3 slide phần hệ thống/demo.
  - ⏳ Nháp: `docs/slides/haianh-he-thong.md` (slide 1, 2, 14, 15, 17, 18); chờ URL demo.

### Tuần 4 (14–20/12) — ráp sản phẩm cuối và bảo vệ

- [x] **Mục 7.1 – Kết luận & hướng phát triển.**
  - ⏳ Nháp: `docs/report/07-1-ket-luan.md` (04/12).
  - ✅ Bản cuối (05/12): `docs/report/07-1-ket-luan.md`.
- [x] **Ráp báo cáo:** chuyển toàn bộ `docs/report/*.md` sang định dạng nộp (D6); thống nhất văn phong,
  đánh số hình/bảng, tài liệu tham khảo. Sau khi Nam Khánh đối chiếu số liệu (18/12): sửa các chỗ lệch
  còn lại; tick `mustdo.md` và checklist mục 8 trong `PLAN.md`.
  - ✅ Xong (05/12): `python docs/report/build_report.py --pdf` → `docs/bao-cao/Bao_cao_cuoi_ki_Nhom3_IT3190.docx`
    và `.pdf`, 145 trang (`--pdf` cần Microsoft Word), trích dẫn IEEE từ `references.bib` + `ieee.csl`. Đã sửa các chỗ
    lệch sau đối chiếu số liệu (05/12); sửa chương thì chạy lại script.
- [ ] **Ghép slide** của cả nhóm, cập nhật số theo snapshot tag `v1.0-results`, thống nhất định dạng.
- [ ] `README.md` cuối cùng (dataset chính, link snapshot, URL demo, cách tái lập) và **demo offline
  dự phòng**: chạy local bằng `uvicorn` hoặc `docker compose up` phòng khi mạng hỏng; quay video demo ngắn.
  - ⏳ `README.md` viết lại (05/12): dataset chính, bảng kết quả từ snapshot tag `v1.0-results`, cách tái
    lập, chạy demo local/Docker, ráp báo cáo. Còn URL demo (sau deploy) và video demo.
- [x] Review chéo mục 4.3, 5.1, 5.4 (Thùy Linh).
  - ✅ Đã review 4.3, 5.1, 5.4 trên nhánh Thùy Linh (04/12); nhận xét: `docs/review/haianh-review-4.3-5.1-5.4.md` (35 điểm, 7 mức Cao), đã merge vào `main` (04/12).
- [ ] **`docs/defense_qa.md`:** gom câu trả lời của cả 5 người cho các câu hỏi trong plan (hạn 17/12),
  thống nhất định dạng; tổ chức 2 buổi tổng duyệt.
  - ⏳ Đã gộp (04/12) Hải Anh, Khánh, Nhật Linh, Thùy Linh; thiếu Quỳnh Anh. Gộp lại lần cuối sau 17/12.

## Phụ thuộc

- **Cần từ:**
  - Thùy Linh: kết quả D1–D6 từ giảng viên (29/11).
  - Quỳnh Anh: tóm tắt dữ liệu (27/11); data dictionary (cho form nhập liệu nếu đổi sang Iranian).
  - Nhật Linh: đề xuất chi phí D3 (27/11); cấu hình chính sách D4 (04/12).
  - Nam Khánh: quyền truy cập và dữ liệu (25/11); model cuối và phương án calibration (06/12);
    danh sách chỗ lệch số liệu (18/12); (tùy chọn) hàm SHAP cho API.
  - Cả nhóm: slide phần mình, câu trả lời câu hỏi bảo vệ (17/12).
- **Cung cấp cho:**
  - Cả nhóm: CI, khung slide (06/12), URL demo (13/12), báo cáo và slide bản cuối.

## Câu hỏi bảo vệ cần chuẩn bị

1. Bài toán churn có ý nghĩa kinh doanh gì? Vì sao dùng học máy thay vì luật cố định?
2. Kiến trúc hệ thống thế nào: từ model đã train tới API và giao diện?
3. Khi người dùng không nhập `TotalCharges` thì sao? Dữ liệu nhập sai kiểu được xử lý ra sao (lỗi 422)?
4. Vì sao phải ghim phiên bản thư viện khi deploy model `.joblib`?
5. Model được nạp và cập nhật ra sao khi train lại? Bí mật/credential được quản lý thế nào?
6. Nếu đưa vào dùng thật, hệ thống demo còn thiếu gì (giám sát, cập nhật model khi dữ liệu trôi)?

## Lệnh hay dùng

```bash
uvicorn api.main:app --reload --port 8000  # API + giao diện: http://localhost:8000
docker compose up --build
python -m pytest -q
python -m src.reproduce --quick
git fetch origin && git merge origin/main
```
