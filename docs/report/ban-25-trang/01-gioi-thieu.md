# Chương 1. Giới thiệu

## 1.1. Bối cảnh và phát biểu bài toán

Khách hàng rời mạng (churn) là khách chuyển sang nhà cung cấp khác. Churn tác động trực tiếp tới doanh thu,
trong khi tìm một khách mới tốn kém hơn nhiều so với giữ một khách cũ (gấp 6 lần ở nhà mạng SyriaTel
[@ahmad2019churn]); vì vậy các chiến dịch giữ chân ngày càng dựa vào mô hình dự đoán để dồn ưu đãi vào đúng
khách sắp rời thay vì gửi đại trà [@verbeke2012profit]. Dữ liệu nhà mạng đang lưu đã chứa tín hiệu: trong
IBM Telco, 42,7% khách dùng hợp đồng theo tháng đã rời mạng, so với 2,8% ở hợp đồng hai năm; trong Iranian,
83,0% khách từng khiếu nại rời mạng, so với 10,1% ở khách chưa khiếu nại. Đây mới là tương quan, chưa phải nhân
quả, và luật thủ công chỉ bao được vài tổ hợp đặc trưng; học máy học đồng thời nhiều đặc trưng và trả về mức
rủi ro riêng cho từng khách.

Đề tài đặt bài toán là **phân loại nhị phân**: với thông tin của một khách tại thời điểm dự đoán (nhân khẩu
học, dịch vụ, hợp đồng, cước phí, hành vi sử dụng), dự đoán nhãn churn = 1 (rời mạng) hoặc 0 (ở lại). Đầu ra
cần là **xác suất đã hiệu chỉnh**, để xếp hạng khách khi ngân sách chăm sóc có hạn và để chọn ngưỡng quyết định
(decision threshold) theo chi phí. Hai loại lỗi có giá khác nhau: liên hệ nhầm khách sẽ ở lại (dương tính giả,
FP) tốn chi phí ưu đãi, còn bỏ sót khách sắp rời (âm tính giả, FN) gây thiệt hại gấp 3,6 đến 44,8 lần chi phí
đó trong ba kịch bản giả định của nhóm (mục 4.4). Bài toán có hai khó khăn chính:

1. **Mất cân bằng nhãn.** Khách rời mạng chỉ chiếm 26,5% (IBM), 15,7% (Iranian) và 14,5% (Orange). Mô hình
   Dummy luôn đoán "ở lại" vẫn đạt độ chính xác (Accuracy) 0,735 trên tập test IBM mà không tìm ra khách rời
   nào. Vì vậy đề tài dùng diện tích dưới đường Precision–Recall (Average Precision, AP) làm độ đo chính: trên
   dữ liệu lệch lớp, đường Precision–Recall cho nhiều thông tin hơn đường ROC [@saito2015precision].
2. **Rò rỉ dữ liệu (data leakage).** Mô hình học từ thông tin mà lúc dự đoán thật không có sẽ cho kết quả đánh
   giá cao giả tạo [@kaufman2011leakage]. Bộ Iranian có 300 dòng trùng hoàn toàn: nếu chia ngẫu nhiên theo dòng
   (seed 42), 71 dòng của tập test trùng vector đặc trưng với tập train.

## 1.2. Mục tiêu và phạm vi

Mục tiêu chung là xây dựng mô hình học máy dự đoán khả năng khách hàng rời bỏ dịch vụ viễn thông dựa trên
thông tin và hành vi sử dụng dịch vụ (thời gian đăng ký, tần suất sử dụng, mức phí, khiếu nại, gói cước). Cụ
thể, đề tài:

1. dùng rừng ngẫu nhiên (Random Forest, RF) [@breiman2001rf] làm phương pháp chính, so sánh với cây quyết định
   (Decision Tree, DT), k láng giềng gần nhất (KNN), máy vectơ hỗ trợ (SVM) nhân tuyến tính (`SVM_Linear`) và
   nhân RBF (`SVM_RBF`), cùng hai mô hình cơ sở Dummy và hồi quy logistic (LogReg);
2. đánh giá bằng Accuracy, độ chuẩn xác (Precision), độ phủ (Recall), F1, ROC-AUC, AP, điểm Brier và sai số
   hiệu chỉnh kỳ vọng (ECE); kiểm tra độ ổn định qua 10 lần chia và kiểm định thống kê khác biệt giữa các mô
   hình;
3. giải thích mô hình ở mức toàn cục và ở mức từng khách;
4. thay ngưỡng mặc định 0,5 bằng chính sách quyết định gắn với chi phí và ngân sách liên hệ;
5. xây dựng ứng dụng web demo: nhập thông tin một khách, nhận xác suất rời mạng, mức rủi ro và gợi ý chăm sóc.

**Phạm vi.** Ba bộ dữ liệu công khai được xử lý và đánh giá riêng, không gộp (chương 3). Theo quyết định D1 của
nhóm, IBM Telco là bộ chính cho các phân tích sâu và cho demo, vì lớn nhất, có cước tháng bằng tiền
(`MonthlyCharges`) để ước lượng giá trị khách và có `gender`, `SeniorCitizen` để kiểm tra công bằng. Orange và
Iranian là hai bộ đối chiếu độc lập; Iranian có các cột khớp nhất với mô tả đề tài (`Complains`,
`Frequency of use`, `Subscription Length`, `Charge Amount`, `Tariff Plan`). Đề tài giới hạn ở học máy cổ điển
cho dữ liệu dạng bảng; chi phí là giả định theo kịch bản nên mọi khoản tiết kiệm đều là mô phỏng. Hình 1.1 tóm
tắt quy trình thực hiện.

![Hình 1.1. Quy trình tổng thể của đề tài: dữ liệu, pipeline tiền xử lý và huấn luyện, đánh giá, chính sách quyết định và hệ thống demo.](../../../figures/diagrams/h1_1_quy_trinh.png){width=100%}

## 1.3. Đóng góp và bố cục báo cáo

Đề tài không đề xuất thuật toán mới; đóng góp nằm ở quy trình thực nghiệm và sản phẩm: (i) pipeline chống rò rỉ
dữ liệu, trong đó mọi lựa chọn dựa trên tập train hoặc validation và Iranian được chia theo nhóm; (ii) so sánh
sáu mô hình trên ba bộ dữ liệu, mỗi bộ 10 lần chia, bằng kiểm định có hiệu chỉnh; (iii) phân tích sâu RF gồm hiệu
chỉnh xác suất, ablation và ba cách đo độ quan trọng đặc trưng; (iv) chính sách liên hệ top-k thay cho ngưỡng
0,5; (v) demo web đóng gói bằng Docker. Toàn bộ số liệu tái lập được bằng một lệnh (`python -m src.reproduce`)
và được đóng băng ở tag `v1.0-results` của kho mã nguồn.

Chương 2 tổng quan các nghiên cứu liên quan. Chương 3 mô tả dữ liệu và kết quả phân tích khám phá. Chương 4
trình bày phương pháp, chương 5 trình bày kết quả thực nghiệm, chương 6 mô tả hệ thống demo, và chương 7 nêu
kết luận, hạn chế cùng hướng phát triển.
