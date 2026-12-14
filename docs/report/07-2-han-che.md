# 7.2. Hạn chế của nghiên cứu

> Phụ trách: Nguyễn Nhật Linh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Các kết quả ở chương 5 và demo ở chương 6 chỉ đúng trong những giới hạn dưới đây.

## 7.2.1. Dữ liệu

- **Dữ liệu công khai, cũ, có phần không có thật.** Không bộ nào ghi năm thu thập. Iranian được đưa lên UCI
  năm 2020 [@uci563iranian], nên đã cũ ít nhất 6 năm, và còn cũ hơn nếu đây là dữ liệu 3.150 khách mà
  Keramati và cộng sự đã dùng năm 2014 [@keramati2014improved] (mục 3.1). IBM mô tả bộ Telco là dữ liệu của
  "một công ty viễn thông hư cấu" [@ibmtelco]. Kết quả vì vậy không tự động đúng với một nhà mạng thật hiện
  nay.
- **Nguồn gốc bộ Orange chưa rõ.** Kho học liệu `mlcourse.ai` [@orangetelecom] chỉ có giấy phép chung
  CC BY-NC-SA 4.0, không ghi nguồn hay giấy phép riêng của tệp. Khi đối chiếu ngày 03/12/2026, cả 3.333 dòng
  của tệp trùng khớp, đúng thứ tự, với 3.333 dòng đầu của bộ `mlc_churn` trong gói R `modeldata`, mà theo tài
  liệu của gói là dữ liệu nhân tạo, lấy từ phần mềm MLC++ [@kuhn2026modeldata]. Orange vì vậy chỉ dùng để
  kiểm tra thuật toán, không dùng để rút kết luận về hành vi khách hàng (mục 3.1).
- **Không có mốc thời gian.** Cả ba bộ không có mốc thời gian cho từng dòng: mô hình học từ một ảnh chụp dữ
  liệu tại một thời điểm. Giá cước, đối thủ và hành vi khách đổi theo thời gian, nên quan hệ giữa đặc trưng
  và việc rời mạng cũng có thể đổi (trôi khái niệm, concept drift) [@gama2014drift]; nhóm không kiểm tra được
  mô hình có giữ chất lượng trên dữ liệu mới hơn hay không (kiểm tra theo thời gian, out-of-time
  validation). Riêng Iranian, UCI ghi đặc trưng là số liệu gộp của 9 tháng đầu, còn nhãn là trạng thái của
  khách ở cuối tháng thứ 12 [@uci563iranian], nhưng không nói riêng `Complains`, `Status` và `Customer Value`
  được ghi nhận lúc nào. Nếu các cột này được ghi sau khi khách đã quyết định rời thì đó là rò rỉ dữ liệu
  theo thời gian. Vì `Status` và `Complains` thuộc năm đặc trưng quan trọng nhất theo cả ba cách đo (§9),
  AP 0,912 của RF trên Iranian có thể lạc quan (§3). Nhóm chưa xác nhận được thời điểm ghi nhận với chủ dữ
  liệu và chưa thử huấn luyện lại khi bỏ ba cột này (mục 3.5.3).
- **Dòng trùng và nhãn mâu thuẫn ở Iranian.** Có 300 dòng trùng hoàn toàn và 14 nhóm cùng vector đặc trưng
  nhưng khác nhãn, gồm 64 dòng (2,0% dữ liệu; mục 3.5.2). Tệp không có mã khách để biết dòng nào là bản chép
  lặp, nên nhóm giữ mọi dòng. Chia theo nhóm (group-aware split) giữ cho không vector đặc trưng nào của tập
  test xuất hiện trong tập train, nhưng không sửa được nhãn: các dòng cùng vector nhận cùng một xác suất, nên
  luôn có dòng bị đoán sai.

## 7.2.2. Thiết kế đánh giá

- **Siêu tham số chỉ được tinh chỉnh một lần**, trên tập train của seed 42, rồi dùng lại cho cả 10 lần
  chia (§7). Tập test của các seed khác chứa dữ liệu đã dùng để tinh chỉnh, nên kết quả 10 seed có thể hơi
  lạc quan cho mọi mô hình; AP cross-validation dùng lại các fold đã chọn tham số nên cũng lạc quan (§9).
  Muốn loại sai lệch này cần cross-validation lồng nhau (nested cross-validation) [@cawley2010overfitting];
  nhóm chưa làm.
- **Trọng số lớp cố định, không tinh chỉnh.** RF dùng `class_weight="balanced_subsample"` cố định; tham số
  này không nằm trong lưới tinh chỉnh (`models/tuned_params.json`). DT, LogReg và hai mô hình SVM cũng dùng
  trọng số lớp cố định (`balanced`), và ablation không thử bỏ trọng số lớp ở các mô hình này. Ablation A2 của
  RF cho thấy trên Iranian, bỏ trọng số lớp làm AP trung bình tăng từ 0,882 lên 0,925 trên tập test và từ
  0,928 lên 0,947 trên validation, và AP cao hơn ở cả 5 seed trên cả hai tập (mục 5.2.6) (§6). Trong các so
  sánh trên Iranian, và có thể cả Orange (AP test 0,816 so với 0,829), RF vì vậy có thể bị đánh giá thấp.
  Nhóm chưa kiểm tra RF không dùng trọng số lớp có vượt KNN và `SVM_RBF` trên Iranian hay không. A2 cũng chỉ
  có 5 seed và không có kiểm định thống kê.
- **SMOTE chưa được cài cho biến phân loại.** Trong ablation A2, SMOTE chạy sau bước tiền xử lý và nội suy
  mọi cột như biến liên tục: các cột 0/1 của mã hóa one-hot (IBM, Orange) và các cột mã hóa bằng số nguyên
  như `Complains`, `Status` của Iranian đều nhận giá trị lẻ, tức sinh ra những khách không thể có thật; đây
  có thể là một phần lý do AP giảm. Biến thể SMOTE-NC, xử lý riêng biến phân loại [@chawla2002smote], chưa
  được thử, nên kết luận rằng SMOTE không giúp RF xếp hạng tốt hơn (mục 5.2.6) chỉ đúng với cách cài đặt này.
- **Tập test nhỏ, kiểm định kém nhạy.** Ở seed 42, tập test của Iranian và Orange chỉ có 452 và 500 khách,
  với 71 và 72 khách rời mạng (§5, §7). Chỉ một khách rời mạng được đoán đúng hay sai cũng làm độ phủ
  (Recall) đổi khoảng 1,4 điểm phần trăm, và độ lệch chuẩn độ phủ của RF qua 10 lần chia (0,051 và 0,047)
  gấp khoảng đôi IBM (0,023). Với 10 lần chia, kiểm định t có hiệu chỉnh [@nadeau2003inference] chỉ nhận ra
  chênh lệch khá lớn so với độ dao động giữa các lần chia: trên Iranian, AP trung bình của KNN cao hơn RF
  0,015 (0,927 so với 0,912) mà p sau hiệu chỉnh Holm vẫn là 0,244 (§7). Việc RF không khác biệt có ý nghĩa
  với KNN và `SVM_RBF` về AP và ROC-AUC trên Iranian vì vậy chỉ cho thấy chưa đủ bằng chứng, không chứng minh
  các mô hình ngang nhau. Hiệu chỉnh Holm cũng chỉ áp cho các đối thủ của RF trong cùng một bộ dữ liệu, không
  áp chung giữa ba bộ và giữa các độ đo (§7).

## 7.2.3. Chi phí, can thiệp và nhân quả

- **Chi phí là giả định.** Chi phí ưu đãi, tỉ lệ giữ chân, số tháng còn lại và ngân sách liên hệ 20% đều do
  nhóm giả định, không phải số liệu của một nhà mạng (mục 5.3). Thiệt hại bỏ sót cũng lấy bằng nhau cho mọi
  khách, tính từ cước tháng trung bình của khách rời mạng trên tập train (mục 5.3.1), nên chính sách không
  tính tới việc mất một khách cước cao thiệt hại hơn mất một khách cước thấp. Giữa ba kịch bản chi phí,
  ngưỡng tối ưu trên IBM đi từ 0,242 đến 0,034, và khoản tiết kiệm mô phỏng trên tập test từ 19.369 USD đến
  230.817 USD (§10). Đây là mô phỏng, không phải lợi nhuận thật. Nhóm giảm rủi ro này bằng cách báo cáo ba
  kịch bản và quét tỉ lệ thiệt hại bỏ sót trên chi phí ưu đãi từ 2 đến 20 (§10). Chỉ nên dựa vào các xu
  hướng đúng trên cả dải này, như ngưỡng tối ưu giảm và tỉ lệ liên hệ tăng khi tỉ lệ đó tăng, không dựa vào
  một con số tiền cụ thể.
- **Không có dữ liệu can thiệp.** Cả ba bộ chỉ ghi khách có rời mạng hay không, không ghi khách nào đã nhận
  ưu đãi. Mô hình vì vậy dự đoán ai sắp rời, không dự đoán ai ở lại nhờ được liên hệ. Hai nhóm này khác
  nhau: có khách sắp rời mà ưu đãi nào cũng không giữ được, và có khách đằng nào cũng ở lại; nhắm vào khách
  rủi ro cao nhất có thể kém hiệu quả hơn nhắm vào khách nhạy nhất với ưu đãi [@ascarza2018retention]. Tỉ lệ
  giữ chân $r$ trong mô hình chi phí vì vậy là giả định, không đo được từ dữ liệu này, và nhóm không kết luận
  về tác động tăng thêm (uplift) của việc liên hệ. Muốn đo cần thí nghiệm có nhóm đối chứng (A/B test): chia
  ngẫu nhiên khách rủi ro cao thành nhóm được liên hệ và nhóm không, rồi so tỉ lệ rời mạng giữa hai nhóm.
- **Độ quan trọng đặc trưng không phải nguyên nhân.** Độ quan trọng đặc trưng và SHAP chỉ cho biết mô hình
  dựa vào đặc trưng nào, không cho biết nguyên nhân rời mạng [@dillon2021causal]. `Contract` và `tenure` nằm
  trong năm đặc trưng quan trọng nhất của RF trên IBM theo cả ba cách đo (§9), nhưng đổi hợp đồng của một
  khách sang hai năm chưa chắc giữ được khách đó: khách chọn hợp đồng theo tháng có thể vốn đã ít gắn bó.
  Gợi ý chăm sóc của demo, như ưu đãi khi chuyển sang hợp đồng 1 hoặc 2 năm (mục 6.4), vì vậy là giả thuyết
  cần kiểm chứng, không phải kết luận.

## 7.2.4. Công bằng, triển khai và các quyết định của nhóm

- **Kiểm tra công bằng còn hẹp.** Nhóm chỉ xét `SeniorCitizen` và `gender` trên tập test IBM của seed 42, cho
  chính sách top-k 20%, và chỉ báo cáo chứ không điều chỉnh (mục 5.3.5). Độ phủ của người cao tuổi là 0,560
  so với 0,502 ở nhóm còn lại (§10), nhưng nhóm này chỉ có 169 khách, trong đó 75 khách rời mạng. Phân tích
  chỉ đánh dấu nhóm có dưới 50 khách rời mạng, không có khoảng tin cậy hay kiểm định, nên chênh lệch có thể
  chỉ là nhiễu. Nhóm cũng chưa đặt tiêu chí cụ thể, như độ phủ bằng nhau giữa các nhóm (cơ hội ngang nhau,
  equal opportunity) [@hardt2016equality]. Mô hình còn dùng chính `gender` và `SeniorCitizen` làm đầu vào,
  và nhóm chưa thử bỏ hai đặc trưng này.
- **Demo chưa triển khai công khai, chưa có giám sát và huấn luyện lại.** Kênh đã chọn là Hugging Face Spaces
  với Docker, nhưng đến khi hoàn thành báo cáo nhóm chưa đưa demo lên nên chưa có URL công khai; demo chỉ
  chạy cục bộ hoặc trong Docker (mục 6.5). Mô hình RF của demo được huấn luyện một lần trên IBM; hệ thống
  không theo dõi dữ liệu đầu vào, không đối chiếu dự đoán với kết quả thật và không huấn luyện lại. Năm yếu
  tố chính mà API trả về là độ quan trọng chung của mô hình, giống nhau cho mọi khách và không cho biết yếu
  tố nào đẩy xác suất lên hay kéo xuống; giải thích SHAP riêng từng khách đã có nhưng chưa nối vào API
  (mục 6.6). Hai mốc cắt mức rủi ro 0,535 và 0,246 tính trên tập validation, và ngay trên tập test mức Cao
  đã chiếm 21,1% khách thay vì 20% (§10).
- **Quyết định chưa được kiểm chứng từ bên ngoài.** Việc chọn IBM làm bộ dữ liệu chính (quyết định D1 của
  nhóm, 03/12/2026) và các giả định chi phí (quyết định D3) chưa được nhà mạng hay chuyên gia kinh doanh kiểm
  chứng. IBM không có cột khiếu nại hay tần suất sử dụng; Iranian khớp mô tả đề tài nhất (`Complains`,
  `Frequency of use`, `Subscription Length`, `Charge Amount`, `Tariff Plan`), nhưng phân tích hiệu chỉnh xác
  suất chi tiết (§8), chi phí và chính sách liên hệ (§10), kiểm tra công bằng và demo chỉ làm trên IBM.

## Nguồn trích dẫn của mục

- [@uci563iranian] "Iranian Churn," UCI Machine Learning Repository, 2020, doi: 10.24432/C5JW3Z. — https://doi.org/10.24432/C5JW3Z
- [@ibmtelco] IBM, "Telco customer churn," *IBM Cognos Analytics 11.1.x Documentation*, sample data modules. [Online]. Available: https://www.ibm.com/docs/SSEP7J_11.1.0/com.ibm.swg.ba.cognos.ig_smples.doc/c_telco_dm_sam.html. Accessed: Dec. 3, 2026. CSV file used: "Telco Customer Churn," Kaggle (blastchar), https://www.kaggle.com/datasets/blastchar/telco-customer-churn. — https://www.ibm.com/docs/SSEP7J_11.1.0/com.ibm.swg.ba.cognos.ig_smples.doc/c_telco_dm_sam.html
- [@orangetelecom] "telecom_churn.csv," *mlcourse.ai*, GitHub repository Yorko/mlcourse.ai (repository licence CC BY-NC-SA 4.0; no separate source or licence for the data file). [Online]. Available: https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/telecom_churn.csv. Accessed: Dec. 3, 2026. — https://github.com/Yorko/mlcourse.ai
- [@keramati2014improved] A. Keramati, R. Jafari-Marandi, M. Aliannejadi, I. Ahmadian, M. Mozaffari, and U. Abbasi, "Improved churn prediction in telecommunication industry using data mining techniques," *Applied Soft Computing*, vol. 24, pp. 994–1012, Nov. 2014, doi: 10.1016/j.asoc.2014.08.041. — https://doi.org/10.1016/j.asoc.2014.08.041
- [@kuhn2026modeldata] M. Kuhn, "modeldata: Data sets useful for modeling examples," R package version 1.6.0, CRAN, Aug. 21, 2026, data set `mlc_churn` ("artificial based on claims similar to real world," from the MLC++ software). [Online]. Available: https://CRAN.R-project.org/package=modeldata; documentation of `mlc_churn`: https://modeldata.tidymodels.org/reference/mlc_churn.html — https://CRAN.R-project.org/package=modeldata
- [@gama2014drift] J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, and A. Bouchachia, "A survey on concept drift adaptation," *ACM Computing Surveys*, vol. 46, no. 4, Art. no. 44, pp. 1–37, Apr. 2014, doi: 10.1145/2523813. — https://doi.org/10.1145/2523813
- [@cawley2010overfitting] G. C. Cawley and N. L. C. Talbot, "On over-fitting in model selection and subsequent selection bias in performance evaluation," *Journal of Machine Learning Research*, vol. 11, pp. 2079–2107, 2010. — https://jmlr.org/papers/v11/cawley10a.html
- [@nadeau2003inference] C. Nadeau and Y. Bengio, "Inference for the generalization error," *Machine Learning*, vol. 52, no. 3, pp. 239–281, Sep. 2003, doi: 10.1023/A:1024068626366. — https://doi.org/10.1023/A:1024068626366
- [@chawla2002smote] N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic minority over-sampling technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321–357, Jun. 2002, doi: 10.1613/jair.953. — https://doi.org/10.1613/jair.953
- [@ascarza2018retention] E. Ascarza, "Retention futility: Targeting high-risk customers might be ineffective," *Journal of Marketing Research*, vol. 55, no. 1, pp. 80–98, Feb. 2018, doi: 10.1509/jmr.16.0163. — https://doi.org/10.1509/jmr.16.0163
- [@dillon2021causal] E. Dillon, J. LaRiviere, S. Lundberg, J. Roth, and V. Syrgkanis, "Be careful when interpreting predictive models in search of causal insights," SHAP documentation, example notebook; also published in *Towards Data Science*, 2021. [Online]. Available: https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html. Accessed: Dec. 3, 2026. — https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html
- [@hardt2016equality] M. Hardt, E. Price, and N. Srebro, "Equality of opportunity in supervised learning," in *Advances in Neural Information Processing Systems 29 (NIPS 2016)*, 2016, pp. 3315–3323. — https://proceedings.neurips.cc/paper_files/paper/2016/hash/6a9659feb1216f14f7384ba499518b38-Abstract.html
