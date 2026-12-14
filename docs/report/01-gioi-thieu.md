# Chương 1. Giới thiệu

> Phụ trách: Lê Hải Anh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

## 1.1. Bối cảnh

Viễn thông là thị trường cạnh tranh cao, và mức cạnh tranh tăng theo số nhà mạng [@ahmad2019churn]. Khách
hàng rời mạng (churn) là khách chuyển sang nhà cung cấp khác. Churn tác động trực tiếp tới doanh thu nên là
mối quan tâm lớn của nhà mạng [@ahmad2019churn]. Giữ một khách cũ thường rẻ hơn nhiều so với tìm một khách
mới: tùy ngành và tùy nghiên cứu, chi phí tìm khách mới cao gấp 5 đến 25 lần [@gallo2014value]; với nhà
mạng SyriaTel, con số được nêu là 6 lần [@ahmad2019churn]. Vì vậy các chiến dịch giữ chân ngày càng dựa vào
mô hình dự đoán [@hoppner2020profit] để dồn ngân sách chăm sóc (ưu đãi, gói cước phù hợp, hỗ trợ kỹ thuật)
vào đúng khách sắp rời thay vì gửi ưu đãi đại trà.

Dữ liệu nhà mạng đang lưu chứa tín hiệu về khả năng rời mạng. Trong bộ IBM Telco, 42,7% khách dùng hợp
đồng theo tháng đã rời mạng, so với 2,8% ở khách có hợp đồng hai năm; trong bộ Iranian, tỉ lệ này là 83,0%
ở khách từng khiếu nại và 10,1% ở khách chưa khiếu nại (chương 3). Đây là tương quan, chưa phải nhân quả. Luật
cố định chỉ bao được vài tổ hợp đặc trưng và không cho biết mức rủi ro. Học máy học quan hệ giữa nhiều đặc
trưng từ dữ liệu lịch sử và trả về xác suất rời mạng của từng khách [@hoppner2020profit].

## 1.2. Phát biểu bài toán

Cho thông tin của một khách tại thời điểm dự đoán (nhân khẩu học, dịch vụ đang dùng, hợp đồng, cước phí,
hành vi sử dụng), cần dự đoán khách đó có rời mạng hay không. Đây là bài toán **phân loại nhị phân**
[@hoppner2020profit] với nhãn churn = 1 (rời mạng) và churn = 0 (ở lại). Đầu ra cần là **xác suất rời
mạng**, để xếp hạng khách khi ngân sách chăm sóc có hạn và để chọn ngưỡng quyết định (decision threshold)
theo chi phí. Hai loại lỗi có chi phí khác nhau [@hoppner2020profit]: liên hệ nhầm khách sẽ ở lại (dương
tính giả, false positive) tốn chi phí ưu đãi, còn bỏ sót khách sắp rời (âm tính giả, false negative) gây
thiệt hại bỏ sót, gấp 3,6 đến 44,8 lần chi phí ưu đãi trong ba kịch bản giả định của nhóm (§10). Ngưỡng
mặc định 0,5 không tính tới chênh lệch này.

Bài toán có hai khó khăn chính:

1. **Mất cân bằng nhãn.** Khách rời mạng chỉ chiếm 26,5% (IBM), 15,7% (Iranian) và 14,5% (Orange) (§3).
   Mô hình cơ sở Dummy luôn đoán "ở lại" vẫn đạt độ chính xác (Accuracy) 0,735 trên tập test IBM mà không
   tìm ra khách rời mạng nào (§1). Vì vậy nhóm dùng thêm diện tích dưới đường PR (Average Precision, AP;
   còn gọi là PR-AUC): trên dữ liệu mất cân bằng, đồ thị độ chuẩn xác–độ phủ (Precision–Recall, PR) cho
   nhiều thông tin hơn đường ROC [@saito2015precision].
2. **Rò rỉ dữ liệu (data leakage).** Rò rỉ xảy ra khi mô hình học từ thông tin về nhãn mà lúc dự đoán
   thật không có, làm kết quả đánh giá cao hơn hiệu năng khi triển khai [@kaufman2011leakage]. Bộ Iranian
   có 300 dòng trùng hoàn toàn: nếu chia ngẫu nhiên theo dòng (seed 42), 71 dòng của tập test trùng vector
   đặc trưng với tập train. Cả ba bộ đều không có mốc thời gian cho từng bản ghi, nên không kiểm chứng được mọi đặc
   trưng (ví dụ `Complains`, `Status` của Iranian) đã có trước thời điểm dự đoán (chương 3).

## 1.3. Mục tiêu

Mục tiêu chung là xây dựng mô hình học máy dự đoán khả năng khách hàng rời bỏ dịch vụ viễn thông dựa trên
thông tin và hành vi sử dụng dịch vụ (thời gian đăng ký, tần suất sử dụng, mức phí, khiếu nại, gói cước).
Cụ thể:

1. Dùng rừng ngẫu nhiên (Random Forest, RF) [@breiman2001rf] làm phương pháp chính, so sánh với cây quyết
   định (Decision Tree, DT) [@breiman1984cart], k láng giềng gần nhất (k-Nearest Neighbors, KNN)
   [@cover1967knn], máy vectơ hỗ trợ (Support Vector Machine, SVM) [@cortes1995svm] với nhân tuyến tính
   (`SVM_Linear`) và nhân RBF (`SVM_RBF`), cùng hai mô hình cơ sở Dummy và hồi quy logistic (Logistic
   Regression, LogReg).
2. Đánh giá bằng độ chính xác, độ chuẩn xác (Precision), độ phủ (Recall) và F1; thêm ROC-AUC, AP, điểm
   Brier và sai số hiệu chỉnh kỳ vọng (Expected Calibration Error, ECE) để đo chất lượng xếp hạng và hiệu
   chỉnh xác suất (calibration). Kiểm tra độ ổn định qua 10 lần chia dữ liệu và kiểm định thống kê khác biệt
   giữa các mô hình.
3. Giải thích mô hình: đặc trưng nào ảnh hưởng nhiều nhất tới xác suất rời mạng, ở mức toàn bộ dữ liệu và ở
   mức từng khách.
4. Thay ngưỡng mặc định 0,5 bằng chính sách quyết định: phân tích ngưỡng theo chi phí giả định, và chọn cho
   demo chính sách top-k theo ngân sách liên hệ.
5. Xây dựng ứng dụng web demo: nhập thông tin một khách, nhận xác suất rời mạng, mức rủi ro, các yếu tố
   chính và khuyến nghị chăm sóc.

Hình 1.1 tóm tắt quy trình thực hiện các mục tiêu trên, từ dữ liệu thô tới giao diện demo.

![Hình 1.1. Quy trình tổng thể của đề tài: dữ liệu, pipeline tiền xử lý và huấn luyện, mô hình, API và giao diện demo.](../../figures/diagrams/h1_1_quy_trinh.png)

*Hình 1.1. Quy trình tổng thể của đề tài: dữ liệu, pipeline tiền xử lý và huấn luyện, mô hình, API và giao diện demo.*

## 1.4. Phạm vi

- **Dữ liệu.** Ba bộ dữ liệu công khai, xử lý và đánh giá riêng, không gộp với nhau: IBM Telco Customer
  Churn [@ibmtelco] (7.043 khách, 26,5% rời mạng), Iranian Churn, mã UCI 563 [@uci563iranian] (3.150
  khách, 15,7%) và Orange Telecom [@orangetelecom] (3.333 khách, 14,5%) (§3).
- **Bộ dữ liệu chính là IBM Telco.** Các phân tích sâu (hiệu chỉnh xác suất, chi phí, chính sách liên hệ,
  chênh lệch giữa các nhóm khách) và bản demo đều dùng bộ này. IBM là bộ lớn nhất trong ba bộ; có cước
  tháng tính bằng tiền (`MonthlyCharges`) để ước lượng giá trị còn lại của khách trong phân tích chi phí;
  có thuộc tính nhân khẩu học (`gender`, `SeniorCitizen`) để kiểm tra chênh lệch giữa các nhóm khách. Bộ này cũng đã
  được các nghiên cứu khác sử dụng, ví dụ Chen và cộng sự [@chen2025churn] dùng đúng 7.043 khách này, nên
  kết quả có thể đặt trong bối cảnh các nghiên cứu trước, dù số liệu của nghiên cứu đó không so trực tiếp
  được với Bảng 5.1 (mục 5.1.4).
- **Hai bộ đối chiếu độc lập (benchmark).** Iranian và Orange dùng để kiểm tra kết luận rút ra trên IBM
  có tổng quát hóa sang dữ liệu khác hay không. Iranian là bộ có đặc trưng khớp nhất với mô tả đề tài:
  khiếu nại (`Complains`), tần suất sử dụng (`Frequency of use`), thời gian đăng ký
  (`Subscription Length`), mức phí (`Charge Amount`) và gói cước (`Tariff Plan`).
- **Mô hình.** Học máy cổ điển cho dữ liệu dạng bảng; không dùng học sâu, không mô hình hóa chuỗi thời
  gian vì dữ liệu không có mốc thời gian.
- **Chi phí.** Chi phí ưu đãi, tỉ lệ giữ chân và giá trị còn lại của khách là giả định trong ba kịch bản
  (thận trọng, trung bình là mặc định, lạc quan). Mọi khoản tiết kiệm là mô phỏng, không phải lợi nhuận
  thật.
- **Hệ thống.** Demo dự đoán cho từng khách; không gồm giám sát, huấn luyện lại tự động hay xác thực người
  dùng.

## 1.5. Đóng góp

1. **Quy trình thực nghiệm chống rò rỉ dữ liệu:** chia phân tầng 70/15/15 thành tập train, validation và
   test với seed 42 (IBM: 4.929/1.057/1.057 khách); chia theo nhóm (group-aware split) cho Iranian để các
   dòng có vector đặc trưng giống hệt nhau nằm cùng một tập; tiền xử lý nằm trong pipeline, chỉ fit trên
   tập train; siêu tham số chọn bằng `RandomizedSearchCV` (5-fold CV trên tập train, tiêu chí AP); ngưỡng
   chọn trên validation, số liệu báo cáo trên test.
2. **So sánh 6 mô hình trên 3 bộ dữ liệu, mỗi bộ 10 lần chia ngẫu nhiên**, kiểm định RF với từng mô hình
   còn lại bằng kiểm định t có hiệu chỉnh cho các lần chia lặp lại (corrected resampled t-test)
   [@nadeau2003inference] và hiệu chỉnh Holm [@holm1979simple] (§7). Ở mức ý nghĩa 0,05, lợi thế của RF
   phụ thuộc vào dữ liệu. Trên IBM, AP trung bình của RF (0,666) ngang LogReg (0,668), `SVM_Linear`
   (0,667) và `SVM_RBF` (0,660), không khác biệt có ý nghĩa về AP lẫn ROC-AUC; RF chỉ hơn có ý nghĩa KNN
   và DT. Trên Orange, RF (AP 0,835) hơn có ý nghĩa về AP so với cả năm mô hình còn lại. Trên Iranian, RF
   (AP 0,912) hơn có ý nghĩa DT, LogReg và `SVM_Linear`, nhưng không khác biệt có ý nghĩa với `SVM_RBF`
   (0,913) và KNN; AP trung bình của KNN (0,927) còn cao hơn RF.
3. **Phân tích Random Forest.** Hiệu chỉnh xác suất bằng Platt scaling (hàm sigmoid) giảm ECE trên tập test
   IBM từ 0,121 xuống 0,029, AP giữ nguyên 0,665 (§8). Ablation đo ảnh hưởng của `TotalCharges`, cách xử lý
   mất cân bằng và chuẩn hóa (§3, §6). Ba cách đo tầm quan trọng đặc trưng được đối chiếu: giảm độ hỗn tạp
   trung bình (Mean Decrease in Impurity, MDI), độ quan trọng hoán vị (permutation importance) và SHAP
   [@lundberg2017shap], kèm giải thích SHAP cho từng khách (§9).
4. **Chính sách liên hệ top-k** với ngân sách k = 20% khách có xác suất rời mạng cao nhất. Trên tập test
   IBM, chính sách liên hệ 21,1% khách, độ chuẩn xác 0,650 và độ phủ 0,518; tỉ lệ rời mạng trong nhóm được
   liên hệ gấp 2,455 lần so với chọn ngẫu nhiên (§10). Ngưỡng tối ưu theo chi phí được báo cáo ở mục 5.3
   để so sánh.
5. **Ứng dụng web demo** (API FastAPI, giao diện web, đóng gói bằng Docker) dùng RF đã hiệu chỉnh và
   chính sách top-k để xếp khách vào ba mức rủi ro: Cao ("Nên liên hệ"), Trung bình ("Theo dõi") và Thấp
   ("Không cần liên hệ"); chỉ khách ở mức Cao được liên hệ. Demo chạy cục bộ hoặc trong Docker; nền tảng
   triển khai dự kiến là Hugging Face Spaces, hiện chưa có URL công khai (chương 6).

## 1.6. Bố cục báo cáo

Chương 2 tổng quan các nghiên cứu về dự đoán churn. Chương 3 mô tả ba bộ dữ liệu và kết quả phân tích khám
phá dữ liệu (Exploratory Data Analysis, EDA). Chương 4 trình bày phương pháp: tiền xử lý và pipeline chống
rò rỉ dữ liệu (4.1), Random Forest và hiệu chỉnh xác suất (4.2), các mô hình so sánh DT, KNN và SVM (4.3),
độ đo đánh giá và cách chọn ngưỡng quyết định (4.4). Chương 5 trình bày kết quả: thiết lập thực nghiệm và
so sánh các mô hình (5.1), phân tích Random Forest và ablation (5.2), ngưỡng quyết định và phân tích kinh
doanh (5.3), so sánh trên ba bộ dữ liệu (5.4). Chương 6 mô tả hệ thống demo. Chương 7 nêu kết luận, hướng
phát triển (7.1) và các hạn chế của nghiên cứu (7.2).

## Nguồn trích dẫn của mục

- [@ahmad2019churn] A. K. Ahmad, A. Jafar, and K. Aljoumaa, "Customer churn prediction in telecom using machine learning in big data platform," *Journal of Big Data*, vol. 6, no. 1, Art. no. 28, Mar. 2019. — https://doi.org/10.1186/s40537-019-0191-6
- [@gallo2014value] A. Gallo, "The value of keeping the right customers," *Harvard Business Review*, Oct. 29, 2014. [Online]. Available: https://hbr.org/2014/10/the-value-of-keeping-the-right-customers — https://hbr.org/2014/10/the-value-of-keeping-the-right-customers
- [@hoppner2020profit] S. Höppner, E. Stripling, B. Baesens, S. vanden Broucke, and T. Verdonck, "Profit driven decision trees for churn prediction," *European Journal of Operational Research*, vol. 284, no. 3, pp. 920–933, Aug. 2020. — https://doi.org/10.1016/j.ejor.2018.11.072
- [@saito2015precision] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, Mar. 2015. — https://doi.org/10.1371/journal.pone.0118432
- [@kaufman2011leakage] S. Kaufman, S. Rosset, and C. Perlich, "Leakage in data mining: Formulation, detection, and avoidance," in *Proc. 17th ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD '11)*, San Diego, CA, USA, Aug. 2011, pp. 556–563. — https://doi.org/10.1145/2020408.2020496
- [@breiman2001rf] L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001. — https://doi.org/10.1023/A:1010933404324
- [@breiman1984cart] L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*. Belmont, CA, USA: Wadsworth International Group, 1984. — https://doi.org/10.1201/9781315139470 (bản in lại của Routledge, 2017)
- [@cover1967knn] T. Cover and P. Hart, "Nearest neighbor pattern classification," *IEEE Transactions on Information Theory*, vol. 13, no. 1, pp. 21–27, Jan. 1967. — https://doi.org/10.1109/TIT.1967.1053964
- [@cortes1995svm] C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, Sep. 1995. — https://doi.org/10.1007/BF00994018
- [@ibmtelco] IBM, "Telco Customer Churn," IBM sample data set (file `WA_Fn-UseC_-Telco-Customer-Churn.csv`), Kaggle mirror. Accessed: Nov. 27, 2026. [Online]. Available: https://www.kaggle.com/datasets/blastchar/telco-customer-churn — https://www.kaggle.com/datasets/blastchar/telco-customer-churn (bản của IBM: https://github.com/IBM/telco-customer-churn-on-icp4d)
- [@uci563iranian] "Iranian Churn," UCI Machine Learning Repository, dataset ID 563, 2020, license CC BY 4.0. — https://doi.org/10.24432/C5JW3Z
- [@orangetelecom] "Orange Telecom churn data set" (file `telecom_churn.csv`), mirror in the mlcourse.ai repository. Accessed: Nov. 27, 2026. [Online]. Available: https://github.com/Yorko/mlcourse.ai — https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/telecom_churn.csv
- [@chen2025churn] X. Chen, B. Lv, M. Wang, X. Xiang, S. Wu, S. Luo, and W. Zhang, "A comprehensive analysis of churn prediction in telecommunications using machine learning," arXiv:2509.22654, 2025 (accepted at CAIT 2025). — https://arxiv.org/abs/2509.22654
- [@nadeau2003inference] C. Nadeau and Y. Bengio, "Inference for the generalization error," *Machine Learning*, vol. 52, no. 3, pp. 239–281, Sep. 2003. — https://doi.org/10.1023/A:1024068626366
- [@holm1979simple] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979. — https://www.jstor.org/stable/4615733
- [@lundberg2017shap] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 2017. — https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html
