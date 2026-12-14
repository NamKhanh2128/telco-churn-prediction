# Chương 2. Tổng quan nghiên cứu

> Phụ trách: Quách Nguyễn Quỳnh Anh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Chương này tổng quan các nghiên cứu về dự đoán khách hàng rời mạng (churn) trong viễn thông: cách đặt bài
toán, các nhóm mô hình, cách xử lý dữ liệu mất cân bằng, cách đánh giá và giải thích mô hình, các bộ dữ liệu
công khai và những lỗi phương pháp thường gặp. Bảng 2.1 tóm tắt tám nghiên cứu liên quan. Mục 2.7 nêu các
khoảng trống trong tài liệu và cách đề tài xử lý chúng (Bảng 2.2).

## 2.1. Bài toán dự đoán churn trong viễn thông

Trong viễn thông, churn là việc khách chuyển sang nhà cung cấp khác [@guyon2009kddcup]. Mô hình dự đoán churn
chỉ ra những khách có khả năng rời mạng cao nhất. Nhờ đó, chiến dịch giữ chân dùng ngân sách hiệu quả hơn và
giảm chi phí do churn gây ra [@verbeke2012profit]. Về mặt học máy, đây là bài toán phân loại nhị phân trên
dữ liệu dạng bảng. Mỗi dòng là một khách. Đặc trưng mô tả hợp đồng, cước phí, mức sử dụng và khiếu nại; nhãn
cho biết khách có rời mạng sau thời điểm quan sát hay không. Bộ Iranian minh họa rõ cách đặt bài toán này: đặc
trưng là số liệu gộp của 9 tháng đầu, nhãn là trạng thái của khách vào cuối tháng 12, ba tháng ở giữa là
khoảng thời gian để nhà mạng hành động [@uci563iranian].

Hai đặc điểm của bài toán chi phối việc chọn phương pháp. Thứ nhất, khách rời mạng là lớp thiểu số: 7,3%
trong dữ liệu của Orange ở KDD Cup 2009 [@guyon2009kddcup], từ 14,5% đến 26,5% trong ba bộ dữ liệu của đề tài (§3).
Thứ hai, hai loại lỗi có chi phí khác nhau. Bỏ sót một mẫu của lớp hiếm thường đắt hơn nhiều so với
lỗi ngược lại [@chawla2002smote]. Trong ba kịch bản giả định của nhóm, thiệt hại bỏ sót một khách sắp rời gấp
3,6 đến 44,8 lần chi phí ưu đãi (§10). Vì vậy, giá trị của mô hình cần được đo bằng lợi nhuận của chiến dịch
giữ chân, không chỉ bằng độ đo thống kê [@verbeke2012profit].

## 2.2. Các hướng tiếp cận

**Mô hình thống kê và cây quyết định.** Hồi quy logistic (Logistic Regression, LogReg) và cây quyết định
(Decision Tree, DT) là hai thuật toán rất phổ biến trong dự đoán churn, vì vừa dự đoán tốt vừa dễ hiểu
[@decaigny2018hybrid]. Mỗi thuật toán có một điểm yếu: DT khó biểu diễn quan hệ tuyến tính, còn LogReg khó
nắm bắt tương tác giữa các biến. De Caigny và cộng sự ghép hai thuật toán thành logit leaf model: cây chia
khách thành các nhóm, mỗi lá có một LogReg riêng. Mô hình lai này tốt hơn có ý nghĩa cả LogReg lẫn DT và ít
nhất ngang rừng ngẫu nhiên (Random Forest, RF) [@decaigny2018hybrid].

**Mô hình tổ hợp (ensemble) dạng cây.** RF huấn luyện nhiều cây trên các mẫu bootstrap. Tại mỗi nút, cây chỉ
xét một tập con đặc trưng chọn ngẫu nhiên; dự đoán cuối cùng là kết quả bỏ phiếu của các cây [@breiman2001rf].
Trên dữ liệu của một nhà mạng di động ở Mỹ, bagging và boosting cây phân loại đều cải thiện có ý nghĩa độ chính
xác dự đoán churn [@lemmens2006bagging]. Ban tổ chức KDD Cup 2009 kết luận rằng ensemble rất hiệu quả, và
ensemble cây quyết định là giải pháp dùng được ngay cho dữ liệu lớn, nhiều kiểu biến và nhiều giá trị thiếu
[@guyon2009kddcup]. Trên dữ liệu 9 tháng của nhà mạng SyriaTel, XGBoost tốt hơn DT, RF và máy tăng cường
gradient (Gradient Boosting Machine, GBM), với diện tích dưới đường ROC (ROC-AUC) 93,3% [@ahmad2019churn].

**SVM, KNN và mạng nơ-ron.** Cây quyết định, mạng nơ-ron (neural network), máy vectơ hỗ trợ (Support Vector
Machine, SVM) và hồi quy là các kỹ thuật được dùng phổ biến trong dự đoán churn viễn thông
[@keramati2014improved]. Keramati và cộng sự so sánh DT, mạng nơ-ron, k láng giềng gần nhất (k-Nearest
Neighbors, KNN) và SVM trên 3.150 khách của một nhà mạng Iran. Qua 5 lần chia, mạng nơ-ron có F1 trung bình cao
nhất (0,862), trên DT tốt nhất (0,838), SVM (0,829) và KNN (0,749). Các tác giả kết luận mạng nơ-ron tốt hơn có
ý nghĩa ba mô hình còn lại, nhưng chỉ dựa trên một phép phân tích phương sai (Analysis of Variance, ANOVA) chung cho cả bốn mô hình, không có kiểm định từng
cặp. SVM có độ phủ (Recall) cao nhất trong bốn mô hình đơn, từ 0,912 đến 0,939, nhưng độ chuẩn xác
(Precision) chỉ từ 0,715 đến 0,813; KNN có Recall thấp nhất [@keramati2014improved]. Chen và cộng sự báo cáo
một mạng nơ-ron ba lớp ẩn đạt độ chính xác (Accuracy) 0,823 trên IBM Telco, cao hơn LogReg (0,732) và RF
(0,727) [@chen2025churn]. Đây là bản tiền ấn phẩm (preprint), đánh giá trên một lần chia 80:20 (Bảng 2.1).
Ngược lại, một nghiên cứu so sánh (benchmark) trên 45 bộ dữ liệu dạng bảng cho thấy với dữ liệu cỡ vừa
(khoảng 10.000 mẫu), các mô hình dạng cây như XGBoost và RF vẫn tốt nhất, hơn cả các mô hình học sâu
[@grinsztajn2022tree]. Ba bộ dữ liệu của đề tài chỉ có từ 3.150 đến 7.043 khách (§3), nên đề tài dùng học máy
cổ điển.

**Nhận xét chung.** Một nghiên cứu so sánh trên 11 bộ dữ liệu churn của các nhà mạng cho thấy một nhóm lớn bộ
phân loại có hiệu năng tương đương nhau [@verbeke2012profit]. Vì vậy, chênh lệch nhỏ giữa hai mô hình cần được
kiểm tra trên nhiều lần chia và nhiều bộ dữ liệu trước khi kết luận. Bảng 2.1 tóm tắt các nghiên cứu chính của
chương.

**Bảng 2.1.** Tám nghiên cứu liên quan về dự đoán churn. Kết quả lấy từ tóm tắt hoặc toàn văn bài báo; "không
nêu" nghĩa là nguồn nhóm đọc được không ghi thông tin đó.

| Tác giả và năm | Dữ liệu | Mô hình | Kết quả chính | Ghi chú |
|---|---|---|---|---|
| Lemmens và Croux, 2006 [@lemmens2006bagging] | Một nhà mạng di động ẩn danh ở Mỹ: hai mẫu huấn luyện 51.306 khách (một mẫu theo tỉ lệ thật, khoảng 1,8% churn; một mẫu cân bằng), mẫu kiểm tra 100.462 khách | Cây phân loại với bagging và boosting | Cả hai kỹ thuật cải thiện có ý nghĩa độ chính xác dự đoán churn | Khuyến nghị lấy mẫu cân bằng khi dự đoán sự kiện hiếm trên dữ liệu lớn, kèm hiệu chỉnh độ lệch |
| Guyon và cộng sự, 2009 [@guyon2009kddcup] | Orange (KDD Cup 2009): 50.000 khách để huấn luyện, 15.000 biến (bản nhỏ 230 biến), 7,3% churn | Bài dự thi của hơn 450 người tham gia | Ensemble rất hiệu quả; ensemble cây quyết định dùng được ngay cho dữ liệu lớn, nhiều giá trị thiếu | Dữ liệu đã ẩn danh; khác bộ "Orange Telecom" 3.333 dòng (mục 2.6) |
| Verbeke và cộng sự, 2012 [@verbeke2012profit] | 11 bộ dữ liệu churn của các nhà mạng trên thế giới | Nhiều kỹ thuật phân loại, có và không có tăng mẫu lớp thiểu số (oversampling) | Một nhóm lớn bộ phân loại có hiệu năng tương đương; oversampling nhìn chung không cải thiện có ý nghĩa; chỉ cần ít biến | Đề xuất tiêu chí lợi nhuận tối đa |
| Keramati và cộng sự, 2014 [@keramati2014improved] | Một nhà mạng di động Iran: 3.150 khách, 495 khách rời mạng, 12 tháng | DT, mạng nơ-ron, KNN, SVM và một phương pháp lai bỏ phiếu từ bốn mô hình | Mạng nơ-ron có F1 trung bình cao nhất trong bốn mô hình đơn; phương pháp lai đạt Precision bằng 1 ở 4/5 lần chia (Recall khi đó 0,290–0,385) hoặc Recall trên 0,96 (Precision 0,748–0,821), tùy luật bỏ phiếu; F1 ngang mạng nơ-ron (p = 0,509) | Chia ngẫu nhiên 70/30 theo dòng, giữ tỉ lệ lớp, 5 lần; không đề cập dòng trùng |
| De Caigny và cộng sự, 2018 [@decaigny2018hybrid] | Nhiều bộ dữ liệu churn; số bộ không nêu trong tóm tắt | Logit leaf model so với DT, LogReg, RF, logistic model tree | Tốt hơn có ý nghĩa LogReg và DT về ROC-AUC và top-decile lift; ít nhất ngang RF | Giữ được tính dễ hiểu của DT và LogReg |
| Ahmad và cộng sự, 2019 [@ahmad2019churn] | SyriaTel, dữ liệu 9 tháng, xử lý trên Spark | DT, RF, GBM, XGBoost | XGBoost tốt nhất, ROC-AUC 93,3%; đặc trưng mạng xã hội nâng ROC-AUC từ 84% lên 93,3% | Dữ liệu do nhà mạng cung cấp |
| Chen và cộng sự, 2025 [@chen2025churn] | IBM Telco, 7.043 khách, chia train/test 80:20 | LogReg, SGD, DT, RF, mạng nơ-ron ba lớp ẩn | Accuracy / F1: LogReg 0,732 / 0,613; DT 0,744 / 0,599; RF 0,727 / 0,601; mạng nơ-ron 0,823 / 0,821 | Preprint; không nêu chia phân tầng, seed; không rõ F1 tính cho lớp nào |
| Roy, 2026 [@roy2026hidden] | IBM Telco; lặp lại một phần trên Iranian và một bộ churn ngân hàng | 10 bộ phân loại, 15 seed | SMOTE trước khi chia làm F1 lớp churn tăng ảo 13,1 điểm phần trăm; ngưỡng tối ưu chi phí thấp hơn ngưỡng tối ưu F1 khoảng 5–10 lần | Preprint, chưa qua bình duyệt |

## 2.3. Dữ liệu mất cân bằng

Trên dữ liệu mất cân bằng, Accuracy có thể cao dù mô hình không tìm ra khách rời mạng nào. Mô hình Dummy luôn
đoán "ở lại" vẫn đạt Accuracy 0,735 trên tập test IBM (§1). Có hai nhóm giải pháp. Nhóm thứ nhất lấy mẫu lại tập
train: giảm mẫu lớp đa số (under-sampling) hoặc tăng mẫu lớp thiểu số (oversampling). SMOTE (Synthetic Minority
Over-sampling Technique) tăng mẫu bằng cách tạo mẫu thiểu số nhân tạo, nội suy giữa các láng giềng gần
[@chawla2002smote]. Nhóm thứ hai đặt trọng số cao hơn cho lớp thiểu số khi học, ví dụ RF có trọng số (weighted
random forest) [@burez2009handling].

Bằng chứng trong dự đoán churn chưa thống nhất. Burez và Van den Poel thấy giảm mẫu ngẫu nhiên có thể tăng
ROC-AUC và không cần cân bằng hai lớp theo tỉ lệ 50/50, còn kỹ thuật lấy mẫu phức tạp CUBE không giúp thêm. RF
có trọng số tốt hơn có ý nghĩa RF thường, nhưng vẫn cần được so với LogReg [@burez2009handling]. Trên 11 bộ dữ
liệu của Verbeke và cộng sự, oversampling nhìn chung không cải thiện có ý nghĩa [@verbeke2012profit]. Lemmens và
Croux khuyến nghị lấy mẫu cân bằng khi dự đoán sự kiện hiếm trên dữ liệu lớn, nhưng phải kèm hiệu chỉnh độ lệch
(bias correction) [@lemmens2006bagging]. Đề tài dùng trọng số lớp cho RF và kiểm tra SMOTE đặt trong pipeline
bằng ablation (mục 5.2).

## 2.4. Đánh giá mô hình

**ROC và Precision–Recall.** ROC-AUC không phụ thuộc ngưỡng quyết định (decision threshold) nên tốt hơn Accuracy
khi làm độ đo tổng quát [@burez2009handling]. Tuy vậy, khi lớp dương hiếm, đồ thị Precision–Recall phản ánh hiệu
năng thực tế tốt hơn đường ROC, vì Precision đo tỉ lệ dự đoán dương là đúng [@saito2015precision]. Diện tích
dưới đường này là AP (Average Precision, PR-AUC), tiêu chí tinh chỉnh siêu tham số của đề tài (mục 4.1).

**Đánh giá theo lợi nhuận.** Chọn mô hình theo độ đo thống kê có thể cho lựa chọn kém về lợi nhuận. Verbeke và
cộng sự đề xuất tiêu chí lợi nhuận tối đa: chọn cùng lúc mô hình và tỉ lệ khách rủi ro nhất cần đưa vào chiến
dịch giữ chân. Cách chọn này cho lợi nhuận cao hơn đáng kể so với chọn theo độ đo thống kê [@verbeke2012profit].
Trên IBM Telco và Maven Telecom, độ đo e-Profits, dựa trên giá trị khách hàng, xác suất giữ chân và chi phí can
thiệp, xếp hạng sáu bộ phân loại khác với ROC-AUC và F1 [@manzoor2026eprofits]. Cũng trên IBM Telco, với giả
định ưu đãi 50 USD và giá trị khách tính trên 24 tháng, Roy ước tính ngưỡng tối ưu theo chi phí thấp hơn ngưỡng
tối ưu F1 khoảng 5–10 lần [@roy2026hidden].

**Hiệu chỉnh xác suất (calibration).** Khi quyết định dựa trên chi phí kỳ vọng, xác suất dự đoán phải khớp với
tần suất thật (mục 4.4). Niculescu-Mizil và Caruana chỉ ra rằng các phương pháp biên cực đại như cây tăng
cường (boosted trees) làm méo xác suất theo hình chữ S. Platt scaling [@platt1999] và hồi quy đơn điệu
(isotonic regression) sửa được độ méo này; sau khi hiệu chỉnh, cây tăng cường, RF và SVM cho xác suất tốt
nhất [@niculescu2005predicting]. Trên IBM Telco, Roy ghi nhận hồi quy đơn điệu là lựa chọn mặc định tốt
nhất, còn temperature scaling thất bại với ensemble cây có trọng số lớp [@roy2026hidden]. Đề tài đo chất lượng
xác suất bằng điểm Brier và sai số hiệu chỉnh kỳ vọng (Expected Calibration Error, ECE) (mục 4.4).

## 2.5. Giải thích mô hình

Ngoài khả năng dự đoán, tính dễ hiểu là lý do LogReg và DT được dùng nhiều trong dự đoán churn
[@decaigny2018hybrid]. Với RF có hai cách đo tầm quan trọng toàn cục thường dùng. Mức giảm độ hỗn tạp trung bình
(Mean Decrease in Impurity, MDI) được tính khi xây cây. Tầm quan trọng hoán vị (permutation importance) là mức
giảm hiệu năng khi xáo trộn giá trị của một đặc trưng [@breiman2001rf]. SHAP (SHapley Additive exPlanations) gán
cho mỗi đặc trưng một phần đóng góp dựa trên giá trị Shapley của lý thuyết trò chơi. Tổng các phần đóng góp bằng
chênh lệch giữa dự đoán cho khách đó và giá trị nền, nên SHAP giải thích được từng khách [@lundberg2017shap].

Có hai lưu ý khi đọc các giải thích này. Thứ nhất, biến dư thừa làm sai lệch cách diễn giải. Trên IBM Telco,
`TotalCharges` gần như bằng `tenure` nhân `MonthlyCharges` (R² = 0,999). Bỏ biến này làm Accuracy đổi chưa tới
0,2 điểm phần trăm, nhưng TreeSHAP (SHAP cho mô hình cây) vẫn xếp nó thứ chín về độ lớn đóng góp trung bình
[@roy2026hidden]. Thứ hai, SHAP chỉ cho thấy các tương quan mà mô hình đã học, không phải quan hệ nhân quả.
Muốn biết tác động của một can thiệp, ví dụ một ưu đãi giữ chân, cần mô hình nhân quả hoặc thử nghiệm
[@dillon2021causal].

## 2.6. Các bộ dữ liệu công khai và lỗi thường gặp

Đề tài dùng ba bộ dữ liệu công khai, mô tả chi tiết ở chương 3:

- **IBM Telco** là dữ liệu mẫu của IBM về một công ty viễn thông hư cấu [@ibmtelco], gồm 7.043 khách, 26,5% rời
  mạng (§3). Đây là bộ dữ liệu phổ biến để so sánh mô hình. Theo Roy, các nghiên cứu trên bộ này thường báo
  Accuracy trên 95%; nghiên cứu được trích dẫn nhiều nhất báo 99,01% [@roy2026hidden].
- **Iranian Churn** (UCI, mã 563) gồm 3.150 khách của một nhà mạng Iran [@uci563iranian]. Keramati và cộng sự
  mô tả dữ liệu của một nhà mạng di động Iran có cùng 3.150 khách, cùng 495 khách rời mạng và phần lớn các biến
  của bộ UCI, nhiều khả năng là cùng một bộ [@keramati2014improved]. Đây là bộ có đặc trưng khớp nhất với mô tả
  đề tài: khiếu nại (`Complains`), tần suất sử dụng (`Frequency of use`), thời gian đăng ký
  (`Subscription Length`), mức phí (`Charge Amount`) và gói cước (`Tariff Plan`).
- **Orange Telecom** (3.333 khách, 14,5% rời mạng) [@orangetelecom] không phải dữ liệu Orange của KDD Cup 2009,
  vốn có 100.000 khách (50.000 để huấn luyện) và 15.000 biến đã ẩn danh [@guyon2009kddcup]. Khi đối chiếu, nhóm
  thấy tệp `telecom_churn.csv` trùng khớp từng dòng, đúng thứ tự, với 3.333 dòng đầu của bộ `mlc_churn` (5.000
  dòng) trong gói R `modeldata`. Tài liệu của gói ghi bộ này lấy từ phần mềm MLC++ và là dữ liệu nhân tạo
  ("artificial based on claims similar to real world") [@kuhn2026modeldata]. Vì vậy, kết quả trên Orange chỉ
  dùng để đối chiếu phương pháp.

**Lỗi phương pháp thường gặp.** Rò rỉ dữ liệu (data leakage) là việc mô hình học từ thông tin về nhãn mà lúc dự
đoán thật không có [@kaufman2011leakage]. Qua khảo sát tài liệu, Kapoor và Narayanan tổng hợp 17 lĩnh vực đã
phát hiện rò rỉ, ảnh hưởng tới 294 bài báo, và chia rò rỉ thành tám loại, trong đó có tiền xử lý trên cả tập
train lẫn tập test, dòng trùng giữa các tập và rò rỉ theo thời gian [@kapoor2023leakage]. Với dữ liệu churn, ba
lỗi hay gặp là:

1. **Tăng mẫu trước khi chia.** Oversampling trước khi chia train/test cho kết quả lạc quan quá mức
   [@vandewiele2021overly]. Trên IBM Telco, SMOTE đặt trước bước chia làm F1 lớp churn tăng ảo 13,1 điểm phần
   trăm, tính trên 10 bộ phân loại và 15 seed [@roy2026hidden].
2. **Dòng trùng.** Iranian có 300 dòng trùng hoàn toàn. Nếu chia ngẫu nhiên theo dòng (seed 42), 71 dòng của
   tập test có vector đặc trưng trùng với một dòng của tập train (chương 3). Keramati và cộng sự chia ngẫu nhiên
   theo dòng và không đề cập dòng trùng [@keramati2014improved].
3. **Biến dư thừa và rò rỉ theo thời gian.** `TotalCharges` của IBM gần như là hàm của hai biến khác (mục 2.5).
   Cả ba bộ không có mốc thời gian cho từng dòng, nên không kiểm chứng được `Complains` hay `Status` của Iranian
   đã có trước thời điểm dự đoán (mục 7.2).

## 2.7. Khoảng trống và vị trí của đề tài

Các nghiên cứu trên để lại bốn khoảng trống về phương pháp:

1. Kết quả thường được báo bằng Accuracy và F1 [@roy2026hidden], nhiều khi trên một lần chia duy nhất như ở
   Chen và cộng sự [@chen2025churn].
2. Rò rỉ dữ liệu đã làm sai kết luận của nhiều nghiên cứu [@kapoor2023leakage]. Các lỗi như SMOTE trước khi
   chia hay biến dư thừa không lộ ra trong bảng Accuracy và F1 [@roy2026hidden].
3. Mô hình churn thường được chọn theo độ đo thống kê [@verbeke2012profit], trong khi đánh giá theo lợi nhuận
   có thể đổi thứ hạng các mô hình [@manzoor2026eprofits]. Xác suất chưa hiệu chỉnh và ngưỡng chưa tính chi
   phí cũng không lộ ra khi chỉ báo Accuracy và F1 [@roy2026hidden].
4. Nhiều nghiên cứu chỉ dùng một bộ dữ liệu [@keramati2014improved; @ahmad2019churn; @chen2025churn], trong
   khi một nhóm lớn bộ phân loại có hiệu năng tương đương nhau [@verbeke2012profit].

Đề tài không đề xuất thuật toán mới. Đóng góp của đề tài là một quy trình đánh giá lấp các khoảng trống trên
(Bảng 2.2).

**Bảng 2.2.** Khoảng trống trong tài liệu và cách đề tài xử lý.

| Khoảng trống | Cách đề tài xử lý | Mục |
|---|---|---|
| Một lần chia; chỉ báo Accuracy và F1 | Chia phân tầng 70/15/15 và lặp lại 10 lần chia; báo Accuracy, Precision, Recall, F1 cùng ROC-AUC và AP; kiểm định t có hiệu chỉnh, kèm hiệu chỉnh Holm | 5.1 |
| Tiền xử lý hoặc SMOTE trước khi chia | Mọi bước học từ dữ liệu nằm trong pipeline, chỉ fit trên tập train; SMOTE chỉ dùng trong ablation | 4.1, 5.2 |
| Dòng trùng giữa train và test | Kiểm tra trùng lặp; chia theo nhóm (group-aware split) cho Iranian | 3, 4.1 |
| Biến dư thừa | Bỏ `TotalCharges`; ablation A1 đo ảnh hưởng của biến này | 3, 5.2 |
| Xác suất chưa hiệu chỉnh | Platt scaling cho RF triển khai; báo điểm Brier và ECE | 4.2, 5.1 |
| Ngưỡng 0,5 bỏ qua chi phí | Ngưỡng chọn trên validation; ngưỡng theo chi phí trong ba kịch bản giả định; chính sách top-k với k = 20% | 4.4, 5.3 |
| Kết luận từ một bộ dữ liệu | IBM là bộ chính; Iranian và Orange là hai bộ đối chiếu độc lập | 5.4 |

Với quy trình này, lợi thế của RF phụ thuộc vào dữ liệu, phù hợp với nhận định của Verbeke và cộng sự
[@verbeke2012profit]. Trên IBM, AP trung bình qua 10 lần chia của RF (0,666) không khác biệt có ý nghĩa so với
LogReg (0,668) và `SVM_Linear` (0,667). Trên Orange, RF (0,835) hơn có ý nghĩa cả năm mô hình còn lại. Trên
Iranian, RF (0,912) hơn có ý nghĩa DT, LogReg và `SVM_Linear`, nhưng không khác biệt có ý nghĩa với KNN và
`SVM_RBF`; AP trung bình của KNN (0,927) còn cao hơn RF (§7).

## Nguồn trích dẫn của mục

- [@guyon2009kddcup] I. Guyon, V. Lemaire, M. Boullé, G. Dror, and D. Vogel, "Analysis of the KDD Cup 2009: Fast scoring on a large Orange customer database," in *Proc. KDD-Cup 2009 Competition*, Proceedings of Machine Learning Research (JMLR Workshop and Conference Proceedings), vol. 7, 2009, pp. 1–22. — https://proceedings.mlr.press/v7/guyon09.html
- [@verbeke2012profit] W. Verbeke, K. Dejaeger, D. Martens, J. Hur, and B. Baesens, "New insights into churn prediction in the telecommunication sector: A profit driven data mining approach," *European Journal of Operational Research*, vol. 218, no. 1, pp. 211–229, Apr. 2012, doi: 10.1016/j.ejor.2011.09.031. — https://doi.org/10.1016/j.ejor.2011.09.031
- [@uci563iranian] "Iranian Churn," UCI Machine Learning Repository, dataset ID 563, 2020, license CC BY 4.0, doi: 10.24432/C5JW3Z. — https://doi.org/10.24432/C5JW3Z
- [@chawla2002smote] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, Jun. 2002, doi: 10.1613/jair.953. — https://doi.org/10.1613/jair.953
- [@decaigny2018hybrid] A. De Caigny, K. Coussement, and K. W. De Bock, "A new hybrid classification algorithm for customer churn prediction based on logistic regression and decision trees," *European Journal of Operational Research*, vol. 269, no. 2, pp. 760–772, Sep. 2018, doi: 10.1016/j.ejor.2018.02.009. — https://doi.org/10.1016/j.ejor.2018.02.009
- [@breiman2001rf] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001, doi: 10.1023/A:1010933404324. — https://doi.org/10.1023/A:1010933404324
- [@lemmens2006bagging] A. Lemmens and C. Croux, "Bagging and boosting classification trees to predict churn," *Journal of Marketing Research*, vol. 43, no. 2, pp. 276–286, May 2006, doi: 10.1509/jmkr.43.2.276. — https://doi.org/10.1509/jmkr.43.2.276
- [@ahmad2019churn] A. K. Ahmad, A. Jafar, and K. Aljoumaa, "Customer churn prediction in telecom using machine learning in big data platform," *Journal of Big Data*, vol. 6, no. 1, Art. no. 28, Mar. 2019, doi: 10.1186/s40537-019-0191-6. — https://doi.org/10.1186/s40537-019-0191-6
- [@keramati2014improved] A. Keramati, R. Jafari-Marandi, M. Aliannejadi, I. Ahmadian, M. Mozaffari, and U. Abbasi, "Improved churn prediction in telecommunication industry using data mining techniques," *Applied Soft Computing*, vol. 24, pp. 994–1012, Nov. 2014, doi: 10.1016/j.asoc.2014.08.041. — https://doi.org/10.1016/j.asoc.2014.08.041
- [@chen2025churn] X. Chen, B. Lv, M. Wang, X. Xiang, S. Wu, S. Luo, and W. Zhang, "A comprehensive analysis of churn prediction in telecommunications using machine learning," arXiv:2509.22654, 2025. Preprint; bản arXiv ghi "Accepted by CAIT 2025", nhóm chưa tìm thấy bản đăng trong kỷ yếu. — https://arxiv.org/abs/2509.22654
- [@grinsztajn2022tree] L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?," in *Advances in Neural Information Processing Systems 35 (NeurIPS 2022), Datasets and Benchmarks Track*, 2022, pp. 507–520, doi: 10.52202/068431-0037. — https://doi.org/10.52202/068431-0037
- [@roy2026hidden] S. Roy, "The hidden costs of 99% accuracy: A trustworthiness audit of the Telco Customer Churn benchmark," arXiv:2610.00118, Sep. 2026. Preprint, chưa qua bình duyệt. — https://arxiv.org/abs/2610.00118
- [@burez2009handling] J. Burez and D. Van den Poel, "Handling class imbalance in customer churn prediction," *Expert Systems with Applications*, vol. 36, no. 3, pp. 4626–4636, Apr. 2009, doi: 10.1016/j.eswa.2008.05.027. — https://doi.org/10.1016/j.eswa.2008.05.027
- [@saito2015precision] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, Mar. 2015, doi: 10.1371/journal.pone.0118432. — https://doi.org/10.1371/journal.pone.0118432
- [@manzoor2026eprofits] A. Manzoor, M. A. Qureshi, E. Kidney, and L. Longo, "e-Profits: A business-aligned evaluation metric for profit-sensitive customer churn prediction," *International Journal of Data Science and Analytics*, vol. 22, no. 1, Art. no. 75, 2026, doi: 10.1007/s41060-026-01044-6. — https://doi.org/10.1007/s41060-026-01044-6
- [@platt1999] J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, A. J. Smola, P. Bartlett, B. Schölkopf, and D. Schuurmans, Eds. Cambridge, MA, USA: MIT Press, 2000, pp. 61–74. — https://doi.org/10.7551/mitpress/1113.003.0008 (MIT Press đăng chương này với tên "Probabilities for SV Machines"; bản thảo năm 1999)
- [@niculescu2005predicting] A. Niculescu-Mizil and R. Caruana, "Predicting good probabilities with supervised learning," in *Proc. 22nd Int. Conf. Machine Learning (ICML '05)*, Bonn, Germany, 2005, pp. 625–632, doi: 10.1145/1102351.1102430. — https://doi.org/10.1145/1102351.1102430
- [@lundberg2017shap] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 2017. — https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html
- [@dillon2021causal] E. Dillon, J. LaRiviere, S. Lundberg, J. Roth, and V. Syrgkanis, "Be careful when interpreting predictive models in search of causal insights," *SHAP documentation* (bài viết đăng lần đầu trên Towards Data Science, 2021; không qua bình duyệt). Accessed: Dec. 3, 2026. — https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html
- [@ibmtelco] IBM, "Telco customer churn," *IBM Cognos Analytics 11.1.x Documentation*, sample data module. [Online]. Available: https://www.ibm.com/docs/SSEP7J_11.1.0/com.ibm.swg.ba.cognos.ig_smples.doc/c_telco_dm_sam.html. CSV file used: Kaggle mirror "Telco Customer Churn" (blastchar), https://www.kaggle.com/datasets/blastchar/telco-customer-churn. Accessed: Dec. 3, 2026. — https://www.ibm.com/docs/SSEP7J_11.1.0/com.ibm.swg.ba.cognos.ig_smples.doc/c_telco_dm_sam.html
- [@orangetelecom] "telecom_churn.csv," *mlcourse.ai*, GitHub repository Yorko/mlcourse.ai (course content under CC BY-NC-SA 4.0; no separate licence for the data file). [Online]. Available: https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/telecom_churn.csv. Accessed: Dec. 3, 2026. — https://github.com/Yorko/mlcourse.ai
- [@kuhn2026modeldata] M. Kuhn, "modeldata: Data sets useful for modeling examples," R package version 1.6.0, CRAN, Aug. 2026, data set `mlc_churn`. [Online]. Available: https://CRAN.R-project.org/package=modeldata — https://modeldata.tidymodels.org/reference/mlc_churn.html
- [@kaufman2011leakage] S. Kaufman, S. Rosset, and C. Perlich, "Leakage in data mining: Formulation, detection, and avoidance," in *Proc. 17th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD '11)*, San Diego, CA, USA, Aug. 2011, pp. 556–563, doi: 10.1145/2020408.2020496. — https://doi.org/10.1145/2020408.2020496
- [@kapoor2023leakage] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, Art. no. 100804, Sep. 2023, doi: 10.1016/j.patter.2023.100804. — https://doi.org/10.1016/j.patter.2023.100804
- [@vandewiele2021overly] G. Vandewiele, I. Dehaene, G. Kovács, L. Sterckx, O. Janssens, F. Ongenae, F. De Backere, F. De Turck, K. Roelens, J. Decruyenaere, S. Van Hoecke, and T. Demeester, "Overly optimistic prediction results on imbalanced data: A case study of flaws and benefits when applying over-sampling," *Artificial Intelligence in Medicine*, vol. 111, Art. no. 101987, Jan. 2021, doi: 10.1016/j.artmed.2020.101987. — https://doi.org/10.1016/j.artmed.2020.101987
