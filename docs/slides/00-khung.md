# Khung slide bảo vệ — Nhóm 3

> Người giữ file: Hải Anh. Mỗi người viết nội dung slide của mình vào `docs/slides/<tên>-<phần>.md`
> (theo mẫu `namkhanh-random-forest.md`). Hạn gửi nội dung: **13/12**. Hải Anh ghép bản cuối tuần 4.
> Số liệu lấy từ snapshot của tag `v1.0-results`.

## Thời lượng và quy ước

- Tổng 18 slide, khoảng 15 phút thuyết trình (mỗi slide nội dung khoảng 1 phút) và 5 phút demo.
- Mỗi slide: tiêu đề là một câu kết luận (ví dụ "RF hơn rõ LogReg trên dữ liệu hành vi"), tối đa 4 ý,
  ưu tiên 1 hình hoặc 1 bảng thay cho chữ.
- Mỗi slide trong file nội dung có 3 phần: **Nội dung trên slide**, **Hình/Bảng** (đường dẫn file),
  **Ghi chú thuyết trình**.
- Mỗi người thuyết trình đúng phần mình làm.

## Danh sách slide

| # | Tiêu đề (dự kiến) | Nội dung chính | Hình/Bảng | Người làm |
|---:|---|---|---|---|
| 1 | Dự đoán khách hàng rời mạng viễn thông | Tên đề tài, nhóm, giảng viên | | Hải Anh |
| 2 | Vì sao cần dự đoán churn | Bối cảnh, chi phí giữ chân so với tìm khách mới, bài toán phân loại nhị phân | H1.1 | Hải Anh |
| 3 | Ba bộ dữ liệu, một bài toán | IBM, Iranian, Orange: kích thước, tỉ lệ churn, vai trò của từng bộ | B3.1 | Quỳnh Anh |
| 4 | Dữ liệu có bẫy | Dòng trùng ở Iranian, biến dư thừa, rủi ro thời gian của `Complains` | H3.x | Quỳnh Anh |
| 5 | Pipeline chống rò rỉ dữ liệu | Chia 70/15/15, fit tiền xử lý trên train, chia theo nhóm cho Iranian | H4.1 | Nam Khánh |
| 6 | Random Forest: vì sao là phương pháp chính | Bagging, chọn đặc trưng ngẫu nhiên, tinh chỉnh | H4.2 | Nam Khánh |
| 7 | Các mô hình so sánh | DT, KNN, SVM: cách hoạt động, siêu tham số | | Thùy Linh |
| 8 | Đánh giá thế nào khi dữ liệu lệch | Vì sao không dùng Accuracy; Precision, Recall, F1, AP | | Nhật Linh |
| 9 | Kết quả so sánh mô hình | Bảng các mô hình qua 10 lần chia, kiểm định thống kê | B5.2 | Thùy Linh |
| 10 | RF so với mô hình khác trên 3 bộ dữ liệu | RF hơn rõ hai mô hình tuyến tính trên dữ liệu hành vi, dẫn đầu Orange và ngang KNN, SVM_RBF trên Iranian; ngang LogReg trên IBM | B5.5, `heatmap_f1_roc_auc.png` | Nam Khánh |
| 11 | Mô hình dựa vào đâu để dự đoán | Tầm quan trọng đặc trưng, SHAP từng khách | `importance_methods_ibm.png`, `local_shap_ibm.png` | Nam Khánh |
| 12 | Xác suất phải đáng tin trước khi chọn ngưỡng | Calibration, ECE trước và sau | H4.3 | Nhật Linh |
| 13 | Chọn ngưỡng theo chi phí và ngân sách | Ngưỡng tối ưu chi phí, top-k, kịch bản chi phí | B5.9, B5.10 | Nhật Linh |
| 14 | Kiến trúc hệ thống demo | Model → FastAPI → giao diện, deploy | H6.1 | Hải Anh |
| 15 | Demo trực tiếp | Nhập 1 khách rủi ro cao và 1 khách rủi ro thấp, xem giải thích | URL demo | Hải Anh |
| 16 | Hạn chế | Dữ liệu công khai, chi phí giả định, rủi ro thời gian của đặc trưng | | Nhật Linh |
| 17 | Kết luận và hướng phát triển | 3 kết luận chính, hướng tiếp theo | | Hải Anh |
| 18 | Cảm ơn và hỏi đáp | | | Hải Anh |

**Số slide mỗi người:** Hải Anh 6 (gồm mở đầu, demo, kết thúc), Nam Khánh 4, Nhật Linh 4,
Quỳnh Anh 2, Thùy Linh 2.

## File nội dung của từng người

| Người | File | Trạng thái |
|---|---|---|
| Hải Anh | `docs/slides/haianh-he-thong.md` | có nháp (6 slide), chờ URL demo |
| Quỳnh Anh | `docs/slides/quynhanh-du-lieu.md` | chưa có |
| Nam Khánh | `docs/slides/namkhanh-random-forest.md` | có nháp cho slide 5, 6, 10, 11 (và 1 slide dự phòng) |
| Thùy Linh | `docs/slides/thuylinh-mo-hinh.md` | có nháp (slide 7, 9), đã merge vào `main` |
| Nhật Linh | `docs/slides/nhatlinh-danh-gia.md` | có nháp (slide 8, 12, 13, 16) |

## Dự phòng cho phần demo

Nếu mạng hỏng: chạy local bằng `docker compose up` hoặc `uvicorn api.main:app --port 8000`.
Nếu máy hỏng: phát video demo quay sẵn (Hải Anh chuẩn bị trước 18/12).
