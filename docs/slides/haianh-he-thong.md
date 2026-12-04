# Slide phần mở đầu, hệ thống và kết luận — Hải Anh (nội dung nháp)

> Theo khung `docs/slides/00-khung.md` (slide 1, 2, 14, 15, 17, 18). Số liệu theo tag `v1.0-results`
> (§ = mục trong `reports/results_snapshot.md`). Mỗi slide khoảng 1 phút.

---

## Slide 1 — Dự đoán khách hàng rời mạng viễn thông

**Nội dung trên slide**
- Tên đề tài, mã môn IT3190, Nhóm 3
- 5 thành viên (nhóm trưởng: Nguyễn Đức Nam Khánh), giảng viên hướng dẫn

**Ghi chú thuyết trình:** Giới thiệu nhóm trong 1 câu, rồi vào bài toán ngay.

---

## Slide 2 — Vì sao cần dự đoán churn

**Nội dung trên slide**
- Giữ một khách cũ rẻ hơn tìm một khách mới `[cần trích dẫn]`
- Bài toán: từ hồ sơ khách → xác suất rời mạng (phân loại nhị phân)
- Hai khó khăn: nhãn mất cân bằng (14–27% churn), rò rỉ dữ liệu
- Đầu ra mong muốn: danh sách khách cần liên hệ trong ngân sách cho phép

**Hình:** quy trình tổng thể dữ liệu → mô hình → API → giao diện (H1.1)

**Ghi chú thuyết trình:** Nhấn mạnh mục tiêu cuối là quyết định liên hệ ai, nên nhóm cần xác suất đáng tin
chứ không chỉ nhãn đúng/sai. Đây là lý do có phần calibration và chính sách top-k ở sau.

---

## Slide 14 — Kiến trúc hệ thống demo

**Nội dung trên slide**
- Huấn luyện offline → `rf_best.joblib` (17 MB) + `metadata.json` + `policy.json`
- FastAPI nạp model một lần, `/predict` trả xác suất, mức rủi ro, yếu tố chính, khuyến nghị
- Giao diện HTML/JS do chính API phục vụ → chỉ 1 dịch vụ, 1 Docker image
- Phiên bản thư viện ghim đúng lúc train; CI chạy test cho mọi pull request

**Hình:** Hình 6.1 (kiến trúc), Bảng 6.1 (chính sách top-k)

**Ghi chú thuyết trình:** Tiền xử lý nằm trong pipeline nên API nhận đúng dữ liệu thô người dùng nhập. Mức
rủi ro theo chính sách top-k của Nhật Linh: 20% khách rủi ro nhất là High (liên hệ ngay), 20% kế tiếp là
Medium (theo dõi). Chỉ High mới gắn nhãn Churn, nên không có khách "rủi ro thấp" mà lại bị gắn Churn.

---

## Slide 15 — Demo trực tiếp

**Nội dung trên slide**
- URL: `[chờ deploy]` (Hugging Face Spaces)
- Khách 1: hợp đồng theo tháng, mới dùng 1 tháng, cáp quang → xác suất 0,81, High, "Contact now"
- Khách 2: hợp đồng 2 năm, 72 tháng, không dùng Internet → xác suất 0,03, Low

**Ghi chú thuyết trình:** Nhập sẵn 2 khách để không mất thời gian gõ. Sau đó đổi khách 1 sang hợp đồng 1 năm
và 24 tháng để hội đồng thấy xác suất giảm còn 0,39 và mức rủi ro đổi sang Medium. Dự phòng: chạy local bằng
`docker compose up`, hoặc phát video quay sẵn.

---

## Slide 17 — Kết luận và hướng phát triển

**Nội dung trên slide**
- RF vượt trội trên dữ liệu hành vi (AP: Orange 0,835 so với 0,465; Iranian 0,912 so với 0,769), ngang
  LogReg trên IBM (0,666 so với 0,668) (§7)
- Calibration: ECE 0,121 → 0,029, thứ hạng giữ nguyên (§8)
- Top-k 20%: bắt 52% khách sắp rời, Precision 0,65, gấp 2,5 lần chọn ngẫu nhiên (§10)
- Hướng tiếp: dữ liệu có thời điểm, gradient boosting, A/B test chiến dịch giữ chân, SHAP từng khách
  trong API

**Ghi chú thuyết trình:** Tóm lại một câu cho mỗi ý; các con số đã nói ở slide trước nên không đọc lại
chi tiết.

---

## Slide 18 — Cảm ơn và hỏi đáp

**Nội dung trên slide**
- Cảm ơn thầy/cô và các bạn
- Link repo GitHub và link demo
