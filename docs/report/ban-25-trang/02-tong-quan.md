# Chương 2. Tổng quan nghiên cứu

## 2.1. Các hướng tiếp cận

Dự đoán churn là bài toán phân loại nhị phân trên dữ liệu dạng bảng, với lớp rời mạng là lớp thiểu số và hai
loại lỗi có chi phí khác nhau; vì vậy giá trị của mô hình nên được đo bằng lợi nhuận của chiến dịch giữ chân chứ
không chỉ bằng độ đo thống kê [@verbeke2012profit]. Hồi quy logistic và cây quyết định phổ biến vì vừa dự đoán
tốt vừa dễ hiểu; các mô hình tổ hợp (ensemble) dạng cây như RF và XGBoost thường cho kết quả tốt hơn
[@ahmad2019churn], bên cạnh SVM, KNN và mạng nơ-ron [@keramati2014improved]. Trên dữ
liệu bảng cỡ vừa (khoảng 10.000 mẫu), mô hình dạng cây vẫn tốt hơn học sâu [@grinsztajn2022tree], nên đề tài dùng
học máy cổ điển cho ba bộ dữ liệu chỉ có 3.150 đến 7.043 khách. Trên 11 bộ dữ liệu churn, một nhóm lớn bộ phân
loại có hiệu năng tương đương nhau [@verbeke2012profit], nên chênh lệch nhỏ giữa hai mô hình cần được kiểm tra
trên nhiều lần chia và nhiều bộ dữ liệu trước khi kết luận. Bảng 2.1 tóm tắt các nghiên cứu chính.

**Bảng 2.1.** Một số nghiên cứu tiêu biểu về dự đoán churn trong viễn thông.

| Nghiên cứu | Dữ liệu | Mô hình | Kết quả chính và lưu ý |
|---|---|---|---|
| Verbeke và cộng sự 2012 [@verbeke2012profit] | 11 bộ dữ liệu churn | Nhiều bộ phân loại | Hiệu năng tương đương; tăng mẫu không cải thiện có ý nghĩa; đề xuất tiêu chí lợi nhuận |
| Keramati và cộng sự 2014 [@keramati2014improved] | Nhà mạng Iran, 3.150 khách | DT, mạng nơ-ron, KNN, SVM | Mạng nơ-ron có F1 cao nhất (0,862); chia theo dòng, không xét dòng trùng |
| Ahmad và cộng sự 2019 [@ahmad2019churn] | SyriaTel, 9 tháng | DT, RF, GBM, XGBoost | XGBoost tốt nhất, ROC-AUC 93,3% |
| Chen và cộng sự 2025 [@chen2025churn] | IBM Telco | LogReg, DT, RF, mạng nơ-ron | Mạng nơ-ron đạt Accuracy 0,823; chỉ một lần chia 80:20 |
| Roy 2026 [@roy2026hidden] | IBM Telco | 10 bộ phân loại, 15 seed | SMOTE trước khi chia làm F1 tăng ảo 13,1 điểm phần trăm |

## 2.2. Vấn đề phương pháp và khoảng trống

**Mất cân bằng nhãn.** Có hai nhóm giải pháp: lấy mẫu lại tập train, ví dụ SMOTE sinh mẫu thiểu số bằng nội
suy giữa các láng giềng [@chawla2002smote], hoặc đặt trọng số lớn hơn cho lớp thiểu số khi học. Bằng chứng chưa
thống nhất: trên 11 bộ dữ liệu, tăng mẫu nhìn chung không cải thiện có ý nghĩa [@verbeke2012profit].

**Đánh giá.** Khi lớp dương hiếm, đồ thị Precision–Recall phản ánh hiệu năng thực tế tốt hơn đường ROC
[@saito2015precision]. Quyết định theo chi phí kỳ vọng còn cần xác suất khớp với tần suất thật; Platt scaling và
hồi quy đơn điệu sửa được độ méo xác suất của các mô hình như RF và SVM [@niculescu2005predicting].

**Rò rỉ dữ liệu.** Kapoor và Narayanan ghi nhận rò rỉ dữ liệu ở 17 lĩnh vực, ảnh hưởng tới 294 bài báo, gồm tiền
xử lý trên cả train lẫn test, dòng trùng giữa các tập và rò rỉ theo thời gian [@kapoor2023leakage]. Trên IBM
Telco, SMOTE đặt trước bước chia làm F1 lớp churn tăng ảo 13,1 điểm phần trăm [@roy2026hidden]. Biến dư thừa như
`TotalCharges` (gần như bằng `tenure` × `MonthlyCharges`) còn làm lệch cách diễn giải SHAP [@lundberg2017shap];
hơn nữa, SHAP chỉ cho biết mô hình dựa vào đâu, không cho biết nguyên nhân rời mạng. Bảng 2.2 nêu năm khoảng
trống nhóm rút ra và cách đề tài xử lý.

**Bảng 2.2.** Khoảng trống trong tài liệu và cách đề tài xử lý.

| Khoảng trống | Cách đề tài xử lý | Mục |
|---|---|---|
| Một lần chia; chỉ báo Accuracy và F1 | 10 lần chia; thêm ROC-AUC, AP, Brier, ECE; kiểm định t có hiệu chỉnh kèm Holm | 4.4, 5.1 |
| Tiền xử lý hoặc SMOTE trước khi chia; dòng trùng giữa train và test | Mọi bước học từ dữ liệu nằm trong pipeline chỉ fit trên train; chia theo nhóm cho Iranian | 4.1 |
| Biến dư thừa làm lệch giải thích | Bỏ `TotalCharges`, đo lại bằng ablation; đối chiếu ba cách đo độ quan trọng | 3.3, 5.2 |
| Xác suất chưa hiệu chỉnh; ngưỡng 0,5 bỏ qua chi phí | Platt scaling; ngưỡng theo chi phí trong ba kịch bản; chính sách top-k | 4.2, 5.3 |
| Kết luận từ một bộ dữ liệu | IBM là bộ chính; Orange và Iranian là hai bộ đối chiếu độc lập | 5.4 |
