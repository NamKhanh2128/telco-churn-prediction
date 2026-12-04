# Slide phần Random Forest — Nam Khánh (nội dung nháp)

> Nội dung để ráp vào khung slide của Hải Anh. Số liệu theo snapshot của tag `v1.0-results` (lượt chạy
> tại commit `90dd7dc`). Mỗi slide kèm ghi chú thuyết trình (~1 phút).

---

## Slide 5 — Pipeline chống rò rỉ dữ liệu

**Nội dung trên slide**
- Chia trước mọi bước học: train / validation / test = 70/15/15, phân tầng theo nhãn, seed 42
  (IBM: 4.929 / 1.057 / 1.057 khách)
- Tạo đặc trưng, điền giá trị thiếu, one-hot, chuẩn hóa nằm trong `Pipeline`: chỉ fit trên train,
  validation và test chỉ transform
- Tinh chỉnh bằng cross-validation 5 fold trên train (theo AP); mỗi fold fit lại cả pipeline
- Validation chọn ngưỡng, mốc cắt top-k, cách hiệu chỉnh; test chỉ dùng để báo cáo
- Iranian chia theo nhóm: chia theo dòng thì 71/473 khách test có bản trùng trong train, chia theo nhóm còn 0

**Hình:** `figures/diagrams/h4_1_pipeline.png` (Hình 4.1)

**Ghi chú thuyết trình:** Rò rỉ dữ liệu làm điểm đánh giá đẹp hơn lúc dùng thật. Nhóm chia dữ liệu trước,
rồi mọi bước học từ dữ liệu (trung vị để điền, danh sách giá trị để one-hot, trung bình và độ lệch chuẩn để
chuẩn hóa) chỉ học trên train. Iranian có 300 dòng trùng hoàn toàn: nếu chia ngẫu nhiên theo dòng, 71 trên
473 khách của tập test đã có bản sao trong train, tức mô hình được chấm trên dữ liệu đã thấy. Chia theo nhóm
đưa con số này về 0. Pipeline không chặn được rò rỉ theo thời gian, ví dụ `Complains` có thể được ghi sau
khi khách rời; nhóm nêu điều này ở phần hạn chế.

---

## Slide 6 — Random Forest: vì sao là phương pháp chính

**Nội dung trên slide**
- Rừng gồm nhiều cây; mỗi cây học trên một mẫu bootstrap và chỉ xét một phần đặc trưng ở mỗi nút
- Lấy trung bình → giảm phương sai, học được quan hệ phi tuyến và tương tác
- Không cần chuẩn hóa, ít giả định; giải thích được bằng SHAP
- Tinh chỉnh: IBM 500 cây, độ sâu 10; Iranian, Orange: cây không giới hạn độ sâu

**Hình:** `figures/rf/validation_curve_ibm.png`

**Ghi chú thuyết trình:** Thêm cây không làm overfit — đường cross-validation đi ngang từ khoảng 200 cây.
Về độ sâu, trên IBM từ độ sâu 8 trở lên điểm cross-validation gần như không đổi (chênh dưới 0,004) trong
khi điểm trên train tiếp tục tăng: cây sâu hơn chỉ học thuộc dữ liệu train. Độ sâu 10 nằm trong vùng phẳng
đó. Trên Iranian và Orange thì ngược lại, cây càng sâu càng tốt.

---

## Slide 10 — RF so với mô hình khác trên 3 bộ dữ liệu (10 lần chia)

**Nội dung trên slide**

| | AP — RF | AP — LogReg | Kết luận |
|---|---:|---:|---|
| IBM | 0,666 | 0,668 | Ngang nhau (p = 0,60) |
| Orange | **0,835** | 0,465 | RF vượt trội (p < 0,001) |
| Iranian | **0,912** | 0,769 | RF vượt trội (p < 0,001) |

- Dữ liệu hành vi định lượng (khiếu nại, cuộc gọi CSKH, tần suất dùng): RF hơn rõ hai mô hình tuyến tính,
  dẫn đầu Orange; trên Iranian ngang KNN (AP 0,927) và SVM_RBF (0,913)
- IBM nhiều biến phân loại → mô hình tuyến tính đã làm khá tốt

**Ghi chú thuyết trình:** Mỗi con số là trung bình của 10 lần chia dữ liệu khác nhau, không phải một lần
may mắn. Trên Orange và Iranian, RF thắng LogReg ở cả 10 lần chia; trên Iranian, KNN và SVM_RBF ngang RF
về AP và ROC-AUC (p Holm ≥ 0,101). p-value tính bằng kiểm định t có hiệu chỉnh
(Nadeau và Bengio), vì 10 tập train chồng lên nhau nên kiểm định t thông thường quá lạc quan. Trên IBM,
nhóm ghi nhận trung thực là RF không hơn LogReg về khả năng xếp hạng.

---

## Slide 11 — Mô hình dựa vào đâu để dự đoán

**Nội dung trên slide**
- IBM: thời gian gắn bó, loại hợp đồng, cáp quang, mức cước
- Iranian: khiếu nại, trạng thái thuê bao, tần suất sử dụng
- Orange: số cuộc gọi chăm sóc khách hàng, cước ban ngày, gói quốc tế
- Giải thích từng khách: vì sao bị đánh giá rủi ro cao/thấp
- ⚠ Đây là tương quan mô hình học được, không phải nhân quả

**Hình:** `figures/rf/local_shap_ibm.png` (hoặc `importance_methods_ibm.png`)

**Ghi chú thuyết trình:** Khách bị dự đoán đúng là churn mới dùng 1 tháng, cáp quang, hợp đồng theo
tháng. Khách bị bỏ sót đã gắn bó 48 tháng — lý do rời đi không nằm trong dữ liệu. Ba cách đo độ quan
trọng có thể lệch nhau, ví dụ `State` trên Orange được MDI đánh giá cao nhưng thực tế gần như không ảnh
hưởng hiệu năng.

---

## Slide dự phòng — Calibration và ablation (dùng khi hội đồng hỏi)

- Calibration: ECE giảm từ 0,121 xuống 0,029; RF chưa calibrate dự đoán trung bình 0,386 trong khi tỉ lệ
  churn thật là 0,265 (do `class_weight`)
- Deploy 1 rừng + sigmoid: chất lượng như 5 rừng, model 73,9 MB → 16,9 MB
- A1: bỏ `TotalCharges` gần như không mất gì (thông tin trùng `tenure × MonthlyCharges`)
- A2: `class_weight` và SMOTE đều không làm AP tốt hơn, chỉ dời điểm vận hành ở ngưỡng 0,5; điểm vận hành
  cuối cùng chọn trên validation sau khi calibrate (top-k, k = 20%)
- A3: chuẩn hóa không ảnh hưởng tới cây (F1 và AP khác nhau ≤ 0,0012)

**Hình:** `figures/rf/reliability_ibm.png`
