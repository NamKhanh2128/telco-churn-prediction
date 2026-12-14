# 7.1. Kết luận và hướng phát triển

> Phụ trách: Lê Hải Anh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Nhóm đã dùng RF làm phương pháp chính trên bộ dữ liệu chính IBM Telco (7.043 khách), kiểm tra lại trên
hai bộ độc lập Iranian (3.150 khách) và Orange (3.333 khách) (§3), rồi đóng gói RF đã hiệu chỉnh của IBM
thành một ứng dụng web demo (chương 6).

## 7.1.1. Mức độ hoàn thành mục tiêu

**Bảng 7.1.** Mục tiêu ở mục 1.3 và kết quả chính (tập test; ngưỡng và mốc cắt chọn trên validation).

| Mục tiêu | Kết quả chính | Xem mục |
|---|---|---|
| 1. RF và các mô hình so sánh | Đạt trên cả 3 bộ dữ liệu: RF được so với DT, KNN, `SVM_Linear`, `SVM_RBF`, Dummy và LogReg. Trên IBM, RF đạt ROC-AUC 0,851 và AP 0,665 (§1). | 5.1, 5.4 |
| 2. Độ đo, độ ổn định, kiểm định | Đạt. Đủ độ chính xác, độ chuẩn xác, độ phủ, F1, ROC-AUC, AP, Brier và ECE; độ ổn định qua 10 lần chia (AP của RF trên IBM: 0,666 ± 0,020); RF được so với năm mô hình còn lại (trừ Dummy) bằng kiểm định t có hiệu chỉnh và hiệu chỉnh Holm (§7). | 4.4, 5.1 |
| 3. Giải thích toàn cục và từng khách | Đạt. Trên IBM, MDI, hoán vị và SHAP đồng thuận (hệ số Spearman ρ từ 0,843 đến 0,959) và cùng xếp `tenure`, `Contract`, `InternetService` vào nhóm 5 đặc trưng đầu (§9); SHAP giải thích từng khách. Đây là tương quan, không phải nhân quả. | 5.2 |
| 4. Chính sách quyết định theo chi phí và ngân sách | Đạt. Ngưỡng tối ưu chi phí (chọn trên validation) giảm từ 0,548 xuống 0,051 khi tỉ lệ thiệt hại bỏ sót trên chi phí ưu đãi tăng từ 2 lên 20 (§10); vì ngưỡng nhạy với giả định, demo dùng chính sách top-k với ngân sách liên hệ k = 20%. | 5.3 |
| 5. Ứng dụng web demo | Đạt ở bản chạy cục bộ và trong Docker: nhập một khách IBM, nhận xác suất đã hiệu chỉnh, một trong ba mức rủi ro (Cao: "Nên liên hệ", Trung bình: "Theo dõi", Thấp: "Không cần liên hệ"; chỉ mức Cao được liên hệ), các yếu tố chính (theo độ quan trọng chung của mô hình, giống nhau cho mọi khách) và khuyến nghị. Mô hình 16,9 MB, nén còn 6,6 MB (§8). Chưa triển khai lên Hugging Face Spaces nên chưa có URL công khai. | 6 |

Về quy trình, tiền xử lý nằm trong pipeline và chỉ học trên tập train; Iranian được chia theo nhóm để không
vector đặc trưng nào của tập test xuất hiện trong tập train; ngưỡng và mốc cắt chọn trên validation, tập test
chỉ dùng để báo cáo (mục 4.1, 4.4). Toàn bộ số liệu kết quả tái lập được bằng một lệnh
(`python -m src.reproduce`), và lần chạy ghi lại mã băm SHA-256 của ba bộ dữ liệu cùng phiên bản thư viện.

## 7.1.2. Bốn kết luận chính

**Thứ nhất, lợi thế của RF phụ thuộc vào bộ dữ liệu.** Xét AP trung bình qua 10 lần chia
trên tập test (§7): trên IBM, RF (0,666) ngang LogReg (0,668), `SVM_Linear` (0,667) và `SVM_RBF` (0,660)
ở cả AP lẫn ROC-AUC, với p sau hiệu chỉnh Holm (p Holm) từ 0,730 đến 1, và chỉ hơn có ý nghĩa KNN và DT
(p Holm ≤ 0,014 ở cả hai độ đo). Trên Orange, RF (0,835) hơn có ý nghĩa mọi đối thủ (p Holm ≤ 0,015), dù
về ROC-AUC chỉ hơn có ý nghĩa KNN, LogReg và `SVM_Linear`. Trên Iranian, RF (0,912) hơn DT, LogReg và
`SVM_Linear` nhưng ngang `SVM_RBF` (0,913; p Holm = 0,975) và KNN, dù AP trung bình của KNN còn cao hơn RF
(0,927; p Holm = 0,244). Không đối thủ nào có AP cao hơn RF một cách có ý nghĩa (p Holm < 0,05) ở bộ nào,
và cả năm đối thủ đều có AP thấp hơn RF một cách có ý nghĩa ở ít nhất một bộ. Khác biệt giữa ba bộ có thể
đến từ kiểu dữ liệu, nhưng nhóm chưa kiểm chứng trực tiếp (mục 5.4): trên IBM, 15 trong 18 đặc trưng đầu
vào là biến phân loại và hai mô hình tuyến tính LogReg, `SVM_Linear` đã ngang RF; trên Orange và Iranian,
phần lớn đặc trưng là biến định lượng và hai mô hình này chỉ đạt AP 0,465 và 0,759–0,769 (§7). Kết quả này
cho thấy việc dùng RF làm phương pháp chính, như đề tài đặt ra, là hợp lý, dù RF không phải lúc nào cũng
hơn các mô hình khác. Chênh lệch F1 ở ngưỡng 0,5 (trên IBM, RF 0,628 so với 0,578 của LogReg) chỉ so sánh
hai điểm vận hành: RF dùng trọng số lớp và chưa hiệu chỉnh, còn LogReg đã hiệu chỉnh Platt.

**Thứ hai, độ chính xác (Accuracy) một mình không đủ để đánh giá.** Trên tập test IBM, mô hình Dummy luôn
đoán "ở lại" đạt độ chính xác 0,735 mà không tìm ra khách rời mạng nào (§1). Trên tập test Orange, ở ngưỡng
0,5, KNN có độ chính xác 0,862, hơn Dummy (0,856) 0,006, nhưng chỉ tìm ra 4,2% khách rời mạng (§5). Vì vậy
nhóm so sánh mô hình bằng AP và ROC-AUC, và báo cáo độ chuẩn xác, độ phủ, F1 cho lớp rời mạng.

**Thứ ba, hiệu chỉnh xác suất làm xác suất của RF dùng được.** RF dùng trọng số lớp (`class_weight`) nên
xác suất bị đẩy lên: trong ablation trên IBM, bỏ trọng số lớp làm ECE trung bình qua 5 seed giảm từ 0,118
xuống 0,027 (§6). Trên tập test IBM, hiệu chỉnh Platt đưa ECE của RF từ 0,121 xuống 0,029 và xác suất trung
bình từ 0,386 về 0,272, sát tỉ lệ rời thật 0,265, trong khi ROC-AUC (0,851) và AP (0,665) giữ nguyên (§8).
Mốc rủi ro của demo và phân tích chi phí (mục 5.3) đều dùng xác suất này.

**Thứ tư, ngưỡng tối ưu phụ thuộc giả định chi phí, nên demo dùng ngân sách liên hệ.** Trên IBM, ba kịch
bản chi phí giả định cho ngưỡng từ 0,034 (lạc quan) đến 0,242 (thận trọng), tức liên hệ từ 95,0% xuống
41,3% khách (§10). Demo vì vậy dùng chính sách top-k với ngân sách liên hệ k = 20% và ba mức rủi ro, với hai
mốc cắt tính trên validation: chỉ mức Cao (xác suất từ 0,535 trở lên) được liên hệ, mức Trung bình (từ 0,246
đến dưới 0,535) được theo dõi, mức Thấp không cần liên hệ. Trên tập test, mức Cao gồm 21,1% khách, với độ
chuẩn xác 0,650, gấp 2,455 lần tỉ lệ rời mạng chung, và độ phủ 0,518 (§10). Đổi lại, ở kịch bản trung
bình, top-k tiết kiệm mô phỏng 32.289 USD, ít hơn 51.354 USD của ngưỡng tối ưu chi phí, vốn phải liên hệ
57,6% khách (§10).

## 7.1.3. Hướng phát triển

- **Chi phí và tỉ lệ giữ chân thật:** lấy chi phí ưu đãi từ số liệu của nhà mạng và đo tỉ lệ giữ chân bằng
  thí nghiệm có nhóm đối chứng (A/B test), thay cho giả định.
- **Mô hình hóa tác động của ưu đãi (uplift modelling)** [@devriendt2018uplift; @ascarza2018retention]:
  dự đoán ai ở lại nhờ được liên hệ.
- **Dữ liệu có mốc thời gian:** dùng dữ liệu của một nhà mạng có thời điểm ghi nhận cho từng bản ghi để
  kiểm tra theo thời gian (out-of-time validation) và dự đoán theo từng kỳ.
- **Quy trình thực nghiệm chặt hơn:** đưa `class_weight` vào lưới tinh chỉnh, ước lượng hiệu năng bằng
  cross-validation lồng nhau (nested cross-validation) [@cawley2010overfitting] và thử SMOTE-NC cho biến
  phân loại thay cho SMOTE sau one-hot (mục 7.2.2).
- **Mô hình khác:** tăng cường gradient (gradient boosting) như XGBoost [@chen2016xgboost], LightGBM
  [@ke2017lightgbm], CatBoost [@prokhorenkova2018catboost] (xử lý trực tiếp biến phân loại, vốn chiếm 15
  trong 18 trường đầu vào của IBM) và xếp chồng mô hình (stacking) [@wolpert1992stacking].
- **Phân tích sống sót (survival analysis):** dự đoán *khi nào* khách rời mạng, không chỉ *có* rời hay
  không, ví dụ bằng rừng sống sót ngẫu nhiên (random survival forests), phần mở rộng của RF cho dữ liệu bị
  kiểm duyệt (censored) [@ishwaran2008survival]. Với IBM, `tenure` (số tháng gắn bó) có thể dùng làm thời
  gian theo dõi, còn khách chưa rời là quan sát bị kiểm duyệt.
- **Đặc trưng hành vi trong demo:** thêm các trường như `Complains`, `Frequency of use` của Iranian (bộ
  khớp đề tài nhất, RF đạt AP 0,912) khi xác nhận chúng có trước thời điểm dự đoán.
- **Giám sát trôi dữ liệu và trôi khái niệm (concept drift)** [@gama2014drift]: theo dõi phân phối dữ liệu
  đầu vào, cùng AP và ECE khi đã biết khách nào rời; hiệu chỉnh hoặc huấn luyện lại định kỳ khi chúng xấu đi.
- **Hoàn thiện hệ thống:** triển khai lên Hugging Face Spaces để có URL công khai; trả về giải thích SHAP
  cho từng khách thay cho độ quan trọng chung; từ chối giá trị phân loại không hợp lệ (hiện API nhận mọi
  chuỗi và bộ mã hóa one-hot bỏ qua giá trị lạ); thêm xác thực người dùng, ghi log và dự đoán theo lô
  (batch scoring) cho toàn bộ tập khách.
- **Công bằng:** xét thêm `Age Group` (Iranian) và `State` (Orange), ngoài `SeniorCitizen`, `gender` của IBM.

## Nguồn trích dẫn của mục

- [@ascarza2018retention] E. Ascarza, "Retention futility: Targeting high-risk customers might be ineffective," *Journal of Marketing Research*, vol. 55, no. 1, pp. 80–98, Feb. 2018. — https://doi.org/10.1509/jmr.16.0163
- [@devriendt2018uplift] F. Devriendt, D. Moldovan, and W. Verbeke, "A literature survey and experimental evaluation of the state-of-the-art in uplift modeling: A stepping stone toward the development of prescriptive analytics," *Big Data*, vol. 6, no. 1, pp. 13–41, Mar. 2018. — https://doi.org/10.1089/big.2017.0104
- [@chen2016xgboost] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD '16)*, San Francisco, CA, USA, Aug. 2016, pp. 785–794. — https://doi.org/10.1145/2939672.2939785
- [@ke2017lightgbm] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, "LightGBM: A highly efficient gradient boosting decision tree," in *Advances in Neural Information Processing Systems 30 (NIPS 2017)*, 2017, pp. 3146–3154. — https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html
- [@prokhorenkova2018catboost] L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin, "CatBoost: Unbiased boosting with categorical features," in *Advances in Neural Information Processing Systems 31 (NeurIPS 2018)*, 2018, pp. 6638–6648. — https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html
- [@wolpert1992stacking] D. H. Wolpert, "Stacked generalization," *Neural Networks*, vol. 5, no. 2, pp. 241–259, 1992. — https://doi.org/10.1016/S0893-6080(05)80023-1
- [@gama2014drift] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia, "A survey on concept drift adaptation," *ACM Computing Surveys*, vol. 46, no. 4, Art. no. 44, pp. 1–37, Apr. 2014. — https://doi.org/10.1145/2523813
- [@ishwaran2008survival] H. Ishwaran, U. B. Kogalur, E. H. Blackstone, and M. S. Lauer, "Random survival forests," *The Annals of Applied Statistics*, vol. 2, no. 3, pp. 841–860, Sep. 2008. — https://doi.org/10.1214/08-AOAS169
- [@cawley2010overfitting] G. C. Cawley and N. L. C. Talbot, "On over-fitting in model selection and subsequent selection bias in performance evaluation," *Journal of Machine Learning Research*, vol. 11, pp. 2079–2107, 2010. — https://jmlr.org/papers/v11/cawley10a.html
