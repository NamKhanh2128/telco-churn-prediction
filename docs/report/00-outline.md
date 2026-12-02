# Dàn ý báo cáo cuối kì — Nhóm 3

> Người giữ file: Hải Anh. Mỗi người chỉ sửa file chương của mình. Muốn đổi dàn ý thì nhắn Hải Anh.
> Số trang là dự kiến cho bản nộp (khổ A4, cỡ chữ 13). Định dạng nộp (Word hay LaTeX) chờ quyết định D6.

## 1. Dàn ý và số trang

| Chương | Nội dung chính | Người viết | File nháp | Trang |
|---|---|---|---|---:|
| Tóm tắt | 150–200 từ: bài toán, dữ liệu, phương pháp, kết quả chính, demo | Hải Anh | ráp cuối | 0,5 |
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
| TLTK | Tài liệu tham khảo | Thùy Linh gộp | `references.md` | 1–2 |
| | **Tổng** | | | **≈ 35–42** |

## 2. Danh sách hình và bảng dự kiến

Mọi số liệu lấy từ `reports/results_snapshot.md` của tag `v1.0-results`. Cột "§" là mục trong snapshot.

| Mã | Nội dung | Nguồn | Chương | Người lo |
|---|---|---|---|---|
| H1.1 | Quy trình tổng thể: dữ liệu → pipeline → model → API → giao diện | vẽ mới | 1 | Hải Anh |
| B3.1 | Tổng quan 3 bộ dữ liệu (số dòng, số cột, tỉ lệ churn, trùng lặp) | audit EDA | 3 | Quỳnh Anh |
| H3.x | Phân bố nhãn, tương quan, biến dư thừa | `figures/eda/` | 3 | Quỳnh Anh |
| H4.1 | Sơ đồ pipeline tiền xử lý (fit trên train, áp cho val/test) | vẽ mới | 4.1 | Nam Khánh |
| H4.2 | Validation curve số cây và độ sâu | `figures/rf/validation_curve_*.png` | 4.2 | Nam Khánh |
| H4.3 | Reliability diagram trước và sau calibration | `figures/rf/reliability_ibm.png`, §8 | 4.2 / 5.3 | Nam Khánh |
| B5.1 | So sánh mô hình trên IBM, tập test | §1 | 5.1 | Thùy Linh |
| B5.2 | Độ ổn định qua 10 lần chia, mọi mô hình, kèm kiểm định | §7 | 5.1 | Thùy Linh |
| B5.3 | Ablation (TotalCharges, class_weight/SMOTE, chuẩn hóa) | §3, §6 | 5.2 | Nam Khánh |
| H5.1 | Tầm quan trọng đặc trưng (MDI, permutation, SHAP) | `figures/rf/importance_methods_*.png` | 5.2 | Nam Khánh |
| H5.2 | Giải thích SHAP cho từng khách | `figures/rf/local_shap_*.png` | 5.2 | Nam Khánh |
| B5.4 | Ngưỡng theo chi phí và theo ngân sách | §2, `figures/policy/` | 5.3 | Nhật Linh |
| B5.5 | Benchmark 3 bộ dữ liệu | §3, §5 | 5.4 | Thùy Linh |
| H5.3 | So sánh 3 bộ dữ liệu | `figures/dataset_runs/dataset_comparison_metrics.png` | 5.4 | Thùy Linh |
| H6.1 | Kiến trúc hệ thống demo | vẽ mới | 6 | Hải Anh |
| B6.1 | Đặc tả API (endpoint, request, response) | `api/schemas.py` | 6 | Hải Anh |
| H6.2 | Ảnh chụp giao diện: nhập thông tin và kết quả | chụp từ URL demo | 6 | Hải Anh |

## 3. Quy ước trình bày

- **Đánh số:** hình "Hình 5.2", bảng "Bảng 5.1", đánh theo chương. Chú thích hình đặt dưới hình, chú thích bảng đặt trên bảng.
- **Số liệu:** dấu phẩy thập phân, 3 chữ số sau dấu phẩy cho các độ đo (0,851), phần trăm 1 chữ số (26,5%).
  Mỗi bảng ghi rõ tập dữ liệu (validation hay test) và ngưỡng.
- **Trích dẫn:** IEEE, số trong ngoặc vuông [1]. Gửi tài liệu cho Thùy Linh để gộp vào `references.md`.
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

| Mốc | Việc |
|---|---|
| 06/12 | Tag `v1.0-results`: số liệu đóng băng |
| 13/12 | Mọi chương có bản nháp trong `docs/report/` |
| 18/12 | Nam Khánh gửi danh sách số liệu lệch |
| 20/12 | Hải Anh ráp bản cuối theo định dạng D6 |
