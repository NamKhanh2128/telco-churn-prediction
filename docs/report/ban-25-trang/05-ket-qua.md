# Chương 5. Kết quả thực nghiệm

Mọi số liệu lấy từ lượt chạy `python -m src.reproduce` ở chế độ `final` trên commit `90dd7dc` (khoảng 74 phút;
Python 3.13.11, scikit-learn 1.8.0), đóng băng tại tag `v1.0-results`. Ngưỡng và mốc cắt luôn được chọn trên
validation; các chỉ số được báo cáo trên tập test.

## 5.1. So sánh các mô hình trên IBM Telco

**Bảng 5.1.** Hiệu năng trên tập test IBM ($n$ = 1.057, seed 42, ngưỡng 0,5 cho lớp churn). `RF` là rừng chưa
hiệu chỉnh, `RF (Platt)` là mô hình triển khai; in đậm là giá trị tốt nhất của mỗi cột.

| Mô hình | Accuracy | Precision | Recall | F1 | ROC-AUC | AP | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy | 0,735 | 0,000 | 0,000 | 0,000 | 0,500 | 0,265 | 0,265 | 0,265 |
| LogReg | 0,807 | 0,671 | 0,532 | 0,594 | **0,853** | **0,672** | **0,133** | **0,016** |
| DT | 0,754 | 0,523 | **0,825** | **0,640** | 0,849 | 0,638 | 0,164 | 0,153 |
| RF | 0,767 | 0,544 | 0,757 | 0,633 | 0,851 | 0,665 | 0,152 | 0,121 |
| KNN | 0,788 | 0,613 | 0,543 | 0,576 | 0,838 | 0,642 | 0,139 | 0,026 |
| `SVM_Linear` | **0,813** | **0,681** | 0,550 | 0,609 | 0,852 | **0,672** | **0,133** | 0,028 |
| `SVM_RBF` | 0,809 | 0,663 | 0,568 | 0,612 | 0,848 | 0,660 | 0,136 | 0,048 |
| RF (Platt) | 0,798 | 0,633 | 0,561 | 0,595 | 0,851 | 0,665 | 0,135 | 0,029 |

Dummy đạt Accuracy 0,735 dù không tìm được khách rời nào, minh họa vì sao Accuracy không được dùng để chọn mô
hình. Về khả năng xếp hạng, LogReg và `SVM_Linear` dẫn đầu AP (0,672), RF sát sau (0,665) và ngang nhóm đầu về
ROC-AUC (0,851). Ở ngưỡng 0,5, DT và RF có Recall và F1 cao nhất vì trọng số lớp đẩy xác suất lên (trung bình
0,415 và 0,386), đổi lại Precision thấp và ECE cao. Platt scaling giữ nguyên AP và ROC-AUC của RF nhưng hạ ECE
từ 0,121 xuống 0,029. Vì F1 tại ngưỡng 0,5 thay đổi theo hiệu chỉnh, nhóm so sánh mô hình bằng AP và ROC-AUC qua
10 lần chia (Bảng 5.2).

Qua 10 lần chia, RF hơn có ý nghĩa DT và KNN về cả AP lẫn ROC-AUC, nhưng không khác biệt có ý nghĩa với LogReg
(AP của LogReg còn nhỉnh hơn 0,002), `SVM_Linear` và `SVM_RBF` (`p Holm` ≥ 0,730). Trên IBM, nơi 15 trong 18 đặc
trưng là biến phân loại, một ranh giới tuyến tính đã đủ nắm bắt phần lớn tín hiệu. Số liệu của Chen và cộng sự
trên cùng bộ dữ liệu (RF đạt Accuracy 0,727, F1 0,601) [@chen2025churn] chỉ để tham khảo, vì nghiên cứu đó dùng
một lần chia 80:20 và không nêu cách tính F1.

**Bảng 5.2.** Trung bình ± độ lệch chuẩn qua 10 lần chia trên tập test IBM (RF chưa hiệu chỉnh) và `p Holm` của
kiểm định t có hiệu chỉnh so với RF; in đậm là `p Holm` < 0,05.

| Mô hình | F1 (ngưỡng 0,5) | ROC-AUC | AP | `p Holm` (AP / ROC-AUC) |
|---|---:|---:|---:|---:|
| LogReg | 0,578 ± 0,017 | 0,846 ± 0,009 | 0,668 ± 0,015 | 1,000 / 1,000 |
| DT | 0,609 ± 0,014 | 0,826 ± 0,014 | 0,613 ± 0,022 | **< 0,001** / **0,005** |
| RF (mốc so sánh) | 0,628 ± 0,014 | 0,845 ± 0,009 | 0,666 ± 0,020 | — |
| KNN | 0,564 ± 0,029 | 0,835 ± 0,011 | 0,636 ± 0,023 | **0,002** / **0,014** |
| `SVM_Linear` | 0,590 ± 0,020 | 0,845 ± 0,010 | 0,667 ± 0,016 | 1,000 / 1,000 |
| `SVM_RBF` | 0,589 ± 0,021 | 0,842 ± 0,011 | 0,660 ± 0,019 | 0,730 / 1,000 |

## 5.2. Phân tích Random Forest

**Độ tin cậy của ước lượng.** Trên IBM, AP của RF theo OOB (0,662), CV 5 fold (0,663 ± 0,024), tập test seed 42
(0,665) và trung bình 10 lần chia (0,666) gần như trùng nhau, không có dấu hiệu lạc quan. Trên Orange, AP test
của seed 42 (0,768) thấp hơn CV 0,072, nhưng trung bình 10 lần chia (0,835) khớp CV (0,840) và OOB (0,847):
chênh lệch đến từ một lần chia khó với tập test chỉ 500 khách. Vì vậy mọi kết luận so sánh dựa trên 10 lần chia
chứ không dựa trên một tập test.

**Hiệu chỉnh xác suất.** Bảng 5.3 so các phương án hiệu chỉnh của RF trên IBM.

**Bảng 5.3.** Các phương án hiệu chỉnh xác suất của RF trên IBM (seed 42). AP và Brier trên validation là hai cột
dùng để chọn; các cột còn lại đo trên tập test, nơi tỉ lệ churn thật là 0,265. Dung lượng là file mô hình, trong
ngoặc là khi nén.

| Phương án | AP (val.) | Brier (val.) | AP (test) | Brier (test) | ECE (test) | Xác suất TB (test) | Dung lượng (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF chưa hiệu chỉnh | 0,6275 | 0,1549 | 0,665 | 0,152 | 0,121 | 0,386 | 17,0 (6,7) |
| Sigmoid, 5 rừng | 0,6281 | 0,1381 | 0,663 | 0,135 | 0,028 | 0,269 | 73,9 (28,6) |
| **Sigmoid, 1 rừng (triển khai)** | **0,6275** | **0,1383** | **0,665** | **0,135** | **0,029** | **0,272** | **16,9 (6,6)** |
| Isotonic, 5 rừng | 0,6279 | 0,1390 | 0,661 | 0,134 | 0,026 | 0,268 | 73,9 (28,6) |

Trên validation, phương án một rừng chỉ kém phương án năm rừng 0,0006 AP và 0,0002 Brier, nằm trong ngưỡng
chấp nhận nhóm đặt trước, nhưng file mô hình nhỏ hơn 4,4 lần. Isotonic không tốt hơn trên validation và cũng
cần năm rừng; Brier và ECE trên test của isotonic tốt hơn một chút nhưng không được dùng để chọn, vì như vậy là
chọn trên tập test. Sau hiệu chỉnh, xác suất trung bình của RF (0,272) sát tỉ lệ churn thật, song vẫn kém LogReg
một chút (ECE 0,029 so với 0,016, Bảng 5.1).

**Độ quan trọng đặc trưng.** Trên IBM, ba cách đo đồng thuận (tương quan hạng Spearman 0,843–0,959): `tenure`,
`Contract` và `InternetService` nằm trong top 5 của cả ba (Hình 5.1). Xáo `tenure` phá luôn đặc trưng
`charges_per_tenure` tạo từ nó, nên `tenure` đứng đầu theo hoán vị với mức giảm AP 0,167, gấp hơn ba lần
`Contract` (0,049). Trên Iranian, các cách đo lệch nhau (Spearman giữa MDI và hoán vị chỉ 0,308): `Complains`
đứng đầu theo hoán vị nhưng thứ năm theo MDI, vì MDI thiên về biến liên tục, còn các biến sử dụng tương quan mạnh
bù thông tin cho nhau khi một cột bị xáo. Trên Orange, `State` (50 cột one-hot) đứng thứ năm theo MDI và SHAP
nhưng xáo cột này chỉ làm AP giảm 0,001, nên nhóm không kết luận bang cư trú ảnh hưởng tới việc rời mạng. Chỉ
đặc trưng được cả ba cách đo xếp cao mới là kết luận vững.

![Hình 5.1. Độ quan trọng đặc trưng của RF trên IBM theo ba cách đo (seed 42). Mỗi hàng là một đặc trưng thuộc top 10 của ít nhất một cách đo; thanh xanh: trong top 10 của cách đo đó. Phép hoán vị chỉ xáo cột gốc nên không áp dụng cho đặc trưng tạo thêm.](../../../figures/rf/importance_methods_ibm_compact.png){width=100%}

**Giải thích từng khách.** SHAP cho thấy giới hạn của dữ liệu. Trên IBM, khách rời mạng có điểm cao nhất (0,942)
và khách ở lại bị dự đoán nhầm có điểm cao nhất (0,935) có hồ sơ gần như giống hệt nhau (1–2 tháng, cáp quang,
hợp đồng theo tháng, Electronic check); còn khách rời mạng bị bỏ sót (điểm 0,092) có hồ sơ của khách trung thành
(48 tháng, hợp đồng một năm, có bảo mật và hỗ trợ kỹ thuật), tức lý do rời mạng nằm ngoài dữ liệu. Trên Iranian,
các dự đoán mạnh nhất dựa vào khiếu nại, trạng thái không hoạt động và việc không có cuộc gọi, đúng những cột
có rủi ro rò rỉ theo thời gian (mục 3.3).

**Ablation.** Mỗi thí nghiệm thay đúng một yếu tố của RF đã tinh chỉnh. Ablation A1 (giữ `TotalCharges`, một
lần chia) chỉ làm AP tăng từ 0,665 lên 0,668, nhỏ hơn nhiều độ lệch chuẩn 0,020 qua 10 lần chia, nên bỏ cột này
không mất thông tin đáng kể. Ablation A2 (cách xử lý mất cân bằng) và A3 (thêm `StandardScaler`) chạy trên 5
lần chia; kết quả A2 ở Bảng 5.4.

**Bảng 5.4.** Ablation A2 của RF: trung bình qua 5 lần chia (seed 42–46). F1 và Recall của lớp churn ở ngưỡng
0,5 trên test; ECE và AP không phụ thuộc ngưỡng.

| Bộ dữ liệu | Biến thể | F1 | Recall | ECE | AP (test) | AP (val.) |
|---|---|---:|---:|---:|---:|---:|
| IBM | `class_weight` (mặc định) | 0,642 | 0,751 | 0,118 | 0,678 | 0,652 |
| IBM | Không xử lý | 0,582 | 0,509 | 0,027 | 0,678 | 0,653 |
| IBM | SMOTE | 0,624 | 0,639 | 0,064 | 0,663 | 0,643 |
| Orange | `class_weight` (mặc định) | 0,728 | 0,628 | 0,092 | 0,816 | 0,829 |
| Orange | Không xử lý | 0,687 | 0,545 | 0,069 | 0,829 | 0,850 |
| Orange | SMOTE | 0,749 | 0,694 | 0,095 | 0,792 | 0,796 |
| Iranian | `class_weight` (mặc định) | 0,827 | 0,808 | 0,041 | 0,882 | 0,928 |
| Iranian | Không xử lý | 0,835 | 0,819 | 0,033 | 0,925 | 0,947 |
| Iranian | SMOTE | 0,856 | 0,886 | 0,043 | 0,898 | 0,932 |

Theo AP trên validation, không xử lý mất cân bằng không kém hai phương án còn lại ở bộ nào; riêng trên Iranian,
bỏ `class_weight` cho AP cao hơn ở cả 5 seed, trên cả validation lẫn test. Trên IBM, `class_weight` chỉ dời điểm
vận hành ở ngưỡng 0,5 (Recall 0,751 so với 0,509) và làm xác suất lệch hơn (ECE 0,118 so với 0,027). SMOTE có AP
thấp nhất ở cả ba bộ, một phần vì nó chạy sau bước one-hot nên nội suy cả các cột 0/1 thành giá trị không thể có
thật. A3 xác nhận RF gần như bất biến với chuẩn hóa: AP thay đổi tối đa 0,0004. Giao thức chính vẫn giữ
`class_weight` để mọi so sánh nhất quán, nên AP của RF trên Iranian có thể đang bị đánh giá thấp (mục 7.2).

## 5.3. Ngưỡng quyết định và chính sách liên hệ

**Bảng 5.5.** Các chính sách liên hệ trên tập test IBM (seed 42; ngưỡng và mốc cắt chọn trên validation). Chi phí
chính sách và khoản tiết kiệm mô phỏng (so với không liên hệ ai) tính theo kịch bản của từng dòng ngưỡng tối ưu;
các dòng còn lại theo kịch bản trung bình.

| Chính sách | Ngưỡng / mốc cắt | Tỉ lệ liên hệ | Precision | Recall | Lift | Chi phí (USD) | Tiết kiệm (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ngưỡng mặc định 0,5 | 0,500 | 23,5% | 0,633 | 0,561 | 2,390 | 40.505 | 34.764 |
| Ngưỡng tối ưu, thận trọng | 0,242 | 41,3% | 0,526 | 0,821 | 1,987 | 30.811 | 19.369 |
| Ngưỡng tối ưu, trung bình | 0,103 | 57,6% | 0,425 | 0,925 | 1,605 | 23.915 | 51.354 |
| Ngưỡng tối ưu, lạc quan | 0,034 | 95,0% | 0,279 | 1,000 | 1,053 | 20.080 | 230.817 |
| Top-k, k = 10% | 0,688 | 9,6% | 0,784 | 0,286 | 2,961 | 56.824 | 18.445 |
| **Top-k, k = 20% (demo, D4)** | **0,535** | **21,1%** | **0,650** | **0,518** | **2,455** | **42.980** | **32.289** |
| Top-k, k = 30% | 0,373 | 31,9% | 0,567 | 0,682 | 2,140 | 34.035 | 41.234 |

**Ngưỡng 0,5 so với ngưỡng theo chi phí (A4).** Ngưỡng 0,5 và ngưỡng 0,103 của kịch bản trung bình có F1 gần
bằng nhau (0,595 và 0,583), nhưng ngưỡng 0,103 bắt thêm 102 trong 280 khách rời mạng (Recall từ 0,561 lên 0,925)
và giảm chi phí chính sách 41,0% (từ 40.505 xuống 23.915 USD). F1 vì vậy không phù hợp để chọn ngưỡng khi chi
phí bất đối xứng.

**Ngưỡng tối ưu do giả định quyết định.** Qua ba kịch bản, ngưỡng tối ưu đi từ 0,242 xuống 0,034 và tỉ lệ liên
hệ từ 41,3% lên 95,0%; khi quét $m/c \in \{2, 3, 5, 10, 20\}$, ngưỡng giảm đơn điệu từ 0,548 xuống 0,051. Qua 10
lần chia, kịch bản trung bình cho ngưỡng 0,097 ± 0,022, tỉ lệ liên hệ 60,5% ± 4,6% và tiết kiệm mô phỏng
50.467 ± 893 USD, so với 32.183 ± 2.465 USD của top-k 20%.

**Chính sách cho demo (D4).** Ngưỡng tối ưu tiết kiệm mô phỏng nhiều hơn (51.354 so với 32.289 USD) nhưng đòi
liên hệ từ 41,3% đến 95,0% khách tùy giả định, khó khả thi về vận hành. Nhóm chọn top-k với k = 20%: hai mốc cắt
0,5352 và 0,2458 (phân vị 80% và 60% của xác suất trên validation) chia khách thành ba mức rủi ro (Bảng 6.1).
Trên tập test, nhóm được liên hệ gồm 223 khách (21,1%), trúng 145 trong 280 khách rời mạng (Precision 0,650,
Recall 0,518, lift 2,455), với chi phí ưu đãi 6.690 USD. Thu hẹp ngân sách xuống 10% tăng Precision lên 0,784
nhưng chỉ bắt được 28,6% khách rời; nới lên 30% làm điều ngược lại (Bảng 5.5).

**Công bằng.** Chính sách top-20% gần như cân bằng theo `gender` (tỉ lệ liên hệ 21,2% và 21,0%, Recall 0,517 và
0,518). Khách cao tuổi được liên hệ nhiều gấp đôi (37,3% so với 18,0%), phản ánh tỉ lệ rời thật cũng cao gấp đôi
(44,4% so với 23,1%), trong khi Precision (0,667 và 0,644) và Recall (0,560 và 0,502) tương đương giữa hai nhóm.

## 5.4. So sánh trên ba bộ dữ liệu

**Bảng 5.6.** Hiệu năng sáu mô hình trên tập test Orange và Iranian qua 10 lần chia (trung bình ± độ lệch chuẩn;
F1 ở ngưỡng 0,5) và `p Holm` so với RF; in đậm là giá trị tốt nhất của mỗi bộ và `p Holm` < 0,05.

| Bộ | Mô hình | F1 (ngưỡng 0,5) | AP | ROC-AUC | `p Holm` (AP / ROC-AUC) |
|---|---|---:|---:|---:|---:|
| Orange | RF | **0,755 ± 0,037** | **0,835 ± 0,047** | **0,909 ± 0,030** | — |
| Orange | DT | 0,630 ± 0,028 | 0,760 ± 0,043 | 0,884 ± 0,022 | **0,015** / 0,572 |
| Orange | `SVM_RBF` | 0,643 ± 0,054 | 0,750 ± 0,039 | 0,900 ± 0,024 | **0,011** / 0,572 |
| Orange | KNN | 0,100 ± 0,035 | 0,696 ± 0,041 | 0,863 ± 0,022 | **< 0,001** / **0,028** |
| Orange | `SVM_Linear` | 0,272 ± 0,072 | 0,466 ± 0,060 | 0,820 ± 0,028 | **< 0,001** / **< 0,001** |
| Orange | LogReg | 0,266 ± 0,071 | 0,465 ± 0,059 | 0,820 ± 0,028 | **< 0,001** / **< 0,001** |
| Iranian | KNN | 0,842 ± 0,030 | **0,927 ± 0,017** | 0,980 ± 0,006 | 0,244 / 0,101 |
| Iranian | `SVM_RBF` | 0,850 ± 0,030 | 0,913 ± 0,036 | 0,982 ± 0,008 | 0,975 / 0,282 |
| Iranian | RF | **0,863 ± 0,030** | 0,912 ± 0,021 | **0,985 ± 0,003** | — |
| Iranian | DT | 0,775 ± 0,028 | 0,855 ± 0,034 | 0,960 ± 0,010 | **0,003** / **0,002** |
| Iranian | LogReg | 0,577 ± 0,038 | 0,769 ± 0,028 | 0,938 ± 0,014 | **< 0,001** / **< 0,001** |
| Iranian | `SVM_Linear` | 0,580 ± 0,042 | 0,759 ± 0,025 | 0,937 ± 0,013 | **< 0,001** / **< 0,001** |

Trên **Orange**, RF có AP cao hơn có ý nghĩa cả năm đối thủ (`p Holm` ≤ 0,015). Hai mô hình tuyến tính chỉ đạt
AP khoảng 0,465 vì tín hiệu nằm ở ngưỡng và tương tác (lần gọi tổng đài thứ tư, gói quốc tế), đúng như EDA dự
báo (mục 3.2). F1 rất thấp của KNN (0,100) là hiệu ứng điểm vận hành: không có trọng số lớp trên dữ liệu 14,5%
churn, xác suất của KNN hiếm khi vượt 0,5 dù AP đạt 0,696. Trên **Iranian**, KNN dẫn đầu AP (0,927) còn RF dẫn
đầu ROC-AUC (0,985); KNN, `SVM_RBF` và RF không khác biệt có ý nghĩa (`p Holm` ≥ 0,101) nhưng đều vượt DT và hai
mô hình tuyến tính, vì `Status` và `Complains` tách lớp rất mạnh.

**Cơ sở chọn RF.** Xét hạng AP trên IBM, Orange và Iranian, RF là mô hình duy nhất luôn trong top 3 (hạng 3, 1
và 3) và không thua có ý nghĩa đối thủ nào về AP lẫn ROC-AUC trên cả ba bộ, trong khi mỗi đối thủ đều kém RF có ý
nghĩa về AP trên ít nhất một bộ: LogReg và `SVM_Linear` trên Orange và Iranian, `SVM_RBF` trên Orange, KNN trên
IBM và Orange, DT trên cả ba bộ. Cộng với xác suất được hiệu chỉnh tốt và khả năng giải thích từng khách, RF là
lựa chọn tổng quát nhất. Đánh đổi là kích thước: riêng trên IBM, LogReg xếp hạng tương đương mà file mô hình
dưới 0,1 MB, so với 16,9 MB của RF.
