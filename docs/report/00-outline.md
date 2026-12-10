# Dàn ý báo cáo cuối kì — Nhóm 3

> Người giữ file: Hải Anh. Mỗi người chỉ sửa file chương của mình. Muốn đổi dàn ý thì nhắn Hải Anh.
> Số trang là dự kiến cho bản nộp (khổ A4, cỡ chữ 13). Định dạng nộp theo D6 là Word: `python docs/report/build_report.py`
> ráp các chương thành `docs/bao-cao/Bao_cao_cuoi_ki_Nhom3_IT3190.docx` (thêm `--pdf` để xuất `.pdf`).

## 1. Dàn ý và số trang

| Chương | Nội dung chính | Người viết | File nháp | Trang |
|---|---|---|---|---:|
| Tóm tắt | 150–200 từ: bài toán, dữ liệu, phương pháp, kết quả chính, demo | Hải Anh | `00-tom-tat.md` | 0,5 |
| Viết tắt | Danh mục từ viết tắt | Hải Anh | `00-viet-tat.md` | 1 |
| 1 | Giới thiệu: bối cảnh churn, phát biểu bài toán, mục tiêu, phạm vi, đóng góp, bố cục | Hải Anh | `01-gioi-thieu.md` | 2–3 |
| 2 | Tổng quan nghiên cứu: các hướng dự đoán churn, các mô hình thường dùng, khoảng trống | Quỳnh Anh | `02-tong-quan.md` | 3–4 |
| 3 | Dữ liệu và EDA: 3 bộ dữ liệu, nguồn gốc, audit (trùng lặp, biến dư thừa, rủi ro thời gian) | Quỳnh Anh | `03-du-lieu-eda.md` | 4–5 |
| 4.1 | Tiền xử lý và pipeline chống rò rỉ dữ liệu | Nam Khánh | `04-1-tien-xu-ly.md` | 2–3 |
| 4.2 | Random Forest: lý thuyết, siêu tham số, calibration | Nam Khánh | `04-2-random-forest.md` | 3–4 |
| 4.3 | Decision Tree, KNN, SVM | Thùy Linh | `04-3-dt-knn-svm.md` | 2–3 |
| 4.4 | Độ đo đánh giá, calibration, ngưỡng theo chi phí | Nhật Linh | `04-4-danh-gia-nguong.md` | 2 |
| 5.1 | Thiết lập thực nghiệm và so sánh các mô hình | Thùy Linh | `05-1-so-sanh-mo-hinh.md` | 3 |
| 5.2 | Phân tích Random Forest và ablation | Nam Khánh | `05-2-phan-tich-rf-ablation.md` | 3–4 |
| 5.3 | Ngưỡng quyết định và phân tích kinh doanh | Nhật Linh | `05-3-nguong-chi-phi.md` | 2–3 |
| 5.4 | So sánh trên 3 bộ dữ liệu | Thùy Linh | `05-4-ba-dataset.md` | 2 |
| 6 | Hệ thống demo: kiến trúc, API, giao diện, triển khai | Hải Anh | `06-he-thong.md` | 3 |
| 7.1 | Kết luận và hướng phát triển | Hải Anh | `07-1-ket-luan.md` | 1 |
| 7.2 | Hạn chế của nghiên cứu | Nhật Linh | `07-2-han-che.md` | 1 |
| TLTK | Tài liệu tham khảo (IEEE, sinh từ `references.bib` + `ieee.csl` khi ráp) | Thùy Linh gộp | `references.bib` | 1–2 |
| Phụ lục A | Từ điển dữ liệu | Quỳnh Anh | `docs/data_dictionary.md` | 4–5 |
| | **Tổng** | | | **≈ 35–42** |

Bản ráp ngày 05/12/2026 (`build_report.py --pdf`) dài 145 trang: phần đầu (bìa, tóm tắt, viết tắt, mục lục,
danh mục hình và bảng) trang 1–16, chương 1–7 trang 17–119, tài liệu tham khảo trang 120–126, phụ lục A
trang 127–145. Số trang thực tế vượt xa dự kiến; cần kiểm tra giới hạn số trang của học phần trước khi nộp.

## 2. Danh sách hình và bảng dự kiến

Mọi số liệu lấy từ `reports/results_snapshot.md` của tag `v1.0-results`. Cột "Bản cuối" là số hình, bảng
tương ứng trong báo cáo đã ráp (27 hình, 36 bảng trong các chương và 9 bảng ở phụ lục A).

| Mã | Nội dung | Nguồn | Chương | Người lo | Bản cuối |
|---|---|---|---|---|---|
| H1.1 | Quy trình tổng thể: dữ liệu → pipeline → model → API → giao diện | `docs/report/draw_diagrams.py` | 1 | Hải Anh | Hình 1.1 |
| B3.1 | Tổng quan 3 bộ dữ liệu (số dòng, số cột, tỉ lệ churn, trùng lặp) | audit EDA | 3 | Quỳnh Anh | Bảng 3.1, 3.3 |
| H3.x | Phân bố nhãn, tương quan, biến dư thừa | `figures/eda/` | 3 | Quỳnh Anh | Hình 3.1–3.7 |
| H4.1 | Sơ đồ pipeline tiền xử lý (fit trên train, áp cho val/test) | `docs/report/draw_diagrams.py` | 4.1 | Nam Khánh | Hình 4.1 |
| H4.2 | Validation curve số cây và độ sâu | `figures/rf/validation_curve_*.png` | 4.2 | Nam Khánh | Hình 4.2 |
| H4.3 | Reliability diagram trước và sau calibration | `figures/rf/reliability_ibm.png`, §8 | 4.2 / 5.3 | Nam Khánh | Hình 4.3 |
| B5.1 | So sánh mô hình trên IBM, tập test | §1 | 5.1 | Thùy Linh | Bảng 5.1 |
| B5.2 | Độ ổn định qua 10 lần chia, mọi mô hình, kèm kiểm định | §7 | 5.1 | Thùy Linh | Bảng 5.2, 5.3, 5.5 |
| B5.3 | Ablation (TotalCharges, class_weight/SMOTE, chuẩn hóa) | §3, §6 | 5.2 | Nam Khánh | Bảng 5.7 (A1 trong mục 5.2.6) |
| H5.1 | Tầm quan trọng đặc trưng (MDI, permutation, SHAP) | `figures/rf/importance_methods_*.png` | 5.2 | Nam Khánh | Hình 5.2, 5.3 |
| H5.2 | Giải thích SHAP cho từng khách | `figures/rf/local_shap_*.png` | 5.2 | Nam Khánh | Hình 5.4, 5.5 |
| B5.4 | Ngưỡng theo chi phí và theo ngân sách | §10, `figures/policy/` | 5.3 | Nhật Linh | Bảng 5.9–5.12, Hình 5.6–5.9 |
| B5.5 | Benchmark 3 bộ dữ liệu | §7 | 5.4 | Thùy Linh | Bảng 5.13, 5.14 |
| H5.3 | So sánh 3 bộ dữ liệu | `figures/dataset_runs/`, `figures/models/` | 5.4 | Thùy Linh | Hình 5.10–5.13 |
| H6.1 | Kiến trúc hệ thống demo | `docs/report/draw_diagrams.py` | 6 | Hải Anh | Hình 6.1 |
| B6.1 | Đặc tả API (endpoint, request, response) | `api/schemas.py` | 6 | Hải Anh | Bảng 6.2, 6.3 |
| H6.2 | Ảnh chụp giao diện: nhập thông tin và kết quả | chụp từ bản chạy cục bộ (`figures/demo/`) | 6 | Hải Anh | Hình 6.2, 6.3 |

## 3. Quy ước trình bày

- **Đánh số:** hình "Hình 5.2", bảng "Bảng 5.1", đánh theo chương. Chú thích hình đặt dưới hình, chú thích bảng đặt trên bảng.
- **Số liệu:** dấu phẩy thập phân, 3 chữ số sau dấu phẩy cho các độ đo (0,851), phần trăm 1 chữ số (26,5%).
  Mỗi bảng ghi rõ tập dữ liệu (validation hay test) và ngưỡng.
- **Trích dẫn:** IEEE, số trong ngoặc vuông [1]. Trong chương viết `[@key]`; khóa nằm trong `references.bib`,
  `references.md` do `build_report.py` sinh lại.
- **Thuật ngữ:** lần đầu viết tiếng Việt kèm tiếng Anh trong ngoặc, sau đó dùng một cách thống nhất:

| Tiếng Việt | Tiếng Anh | Viết tắt |
|---|---|---|
| khách hàng rời mạng | churn | |
| rừng ngẫu nhiên | Random Forest | RF |
| cây quyết định | Decision Tree | DT |
| độ chính xác | Accuracy | |
| độ chuẩn xác | Precision | |
| độ phủ | Recall | |
| diện tích dưới đường PR | Average Precision / PR-AUC | AP |
| hiệu chỉnh xác suất | calibration | |
| sai số hiệu chỉnh kỳ vọng | Expected Calibration Error | ECE |
| ngưỡng quyết định | decision threshold | |
| rò rỉ dữ liệu | data leakage | |
| chia theo nhóm | group-aware split | |

- **Văn phong:** câu ngắn, chủ động. Mỗi nhận định có số liệu hoặc trích dẫn đi kèm. Không dùng "tiết kiệm"
  khi nói về chi phí giả định mà chưa ghi rõ là giả định.

## 4. Mốc thời gian

| Mốc | Việc | Trạng thái |
|---|---|---|
| 06/12 | Tag `v1.0-results`: số liệu đóng băng | Xong 03/12 |
| 13/12 | Mọi chương có bản nháp trong `docs/report/` | Xong 04/12 |
| 18/12 | Nam Khánh gửi danh sách số liệu lệch | Xong 05/12: đã đối chiếu báo cáo, phụ lục A, slide nháp và câu trả lời bảo vệ; chỗ lệch đã sửa trong file. Kiểm lại khi ghép slide cuối |
| 20/12 | Hải Anh ráp bản cuối theo định dạng D6 | Xong 05/12: `build_report.py --pdf` ra `docs/bao-cao/Bao_cao_cuoi_ki_Nhom3_IT3190.docx` và `.pdf`; sửa chương thì chạy lại |
