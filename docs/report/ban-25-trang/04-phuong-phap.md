# Chương 4. Phương pháp

## 4.1. Pipeline chống rò rỉ dữ liệu

Nhóm áp dụng ba quy tắc. Thứ nhất, **chia dữ liệu trước mọi bước học từ dữ liệu**; trước khi chia chỉ có các
bước làm sạch không dùng thống kê nào (chuẩn hóa tên cột, ép kiểu, đổi nhãn sang 0/1, bỏ `customerID` và
`TotalCharges`). Thứ hai, **mọi bước học từ dữ liệu nằm trong `Pipeline` của scikit-learn**
[@pedregosa2011scikit] và chỉ được fit trên tập train; trong kiểm định chéo (cross-validation, CV), cả pipeline
được fit lại trên phần train của từng fold. Thứ ba, **mọi lựa chọn dựa trên train hoặc validation**: siêu tham
số chọn bằng CV trên train; ngưỡng, mốc cắt, phương án hiệu chỉnh và biến thể ablation chọn trên validation;
tập test chỉ dùng để báo cáo.

**Chia dữ liệu.** Mỗi bộ được chia phân tầng theo nhãn thành train/validation/test với tỉ lệ 70/15/15, seed 42
(Bảng 4.1). Với Iranian, mỗi vector đặc trưng được băm thành một mã nhóm và `StratifiedGroupKFold` giữ trọn mỗi
nhóm trong một tập, nên tỉ lệ thực tế là 71,2/14,4/14,3; các fold CV khi tinh chỉnh và khi hiệu chỉnh xác suất
trên Iranian cũng chia theo nhóm. Một kiểm thử tự động xác nhận không vector đặc trưng nào của Iranian nằm ở cả
train và test. Để đo dao động do cách chia, phép chia được lặp lại với 10 seed khác nhau.

**Bảng 4.1.** Kích thước ba tập sau khi chia với seed 42, số cột đầu vào và tỉ lệ churn trong từng tập.

| Bộ dữ liệu | Số dòng | Số cột (gốc → sau mã hóa) | Train | Validation | Test | Tỉ lệ churn (train / val. / test) |
|---|---:|---:|---:|---:|---:|---|
| IBM Telco | 7.043 | 18 → 35 | 4.929 | 1.057 | 1.057 | 26,5% / 26,6% / 26,5% |
| Orange Telecom | 3.333 | 19 → 69 | 2.333 | 500 | 500 | 14,5% / 14,6% / 14,4% |
| Iranian (chia theo nhóm) | 3.150 | 13 → 13 | 2.244 | 454 | 452 | 15,7% / 15,9% / 15,7% |

**Các bước trong pipeline** (bước 4 của Hình 1.1). (1) Với IBM, `TelcoFeatureEngineer` tạo 6 đặc trưng tính trên từng
dòng: `charges_per_tenure` = `MonthlyCharges`/(`tenure` + 1), số dịch vụ cộng thêm, số dịch vụ giải trí, số dịch
vụ bảo mật và hỗ trợ, cờ `is_high_risk_contract` (hợp đồng theo tháng và trả bằng Electronic check, nhóm có tỉ
lệ rời 53,7% so với 16,8%) và cờ `has_bundle`. (2) Nhánh số điền giá trị thiếu bằng trung vị của train; riêng
LogReg, KNN và SVM được chuẩn hóa thêm bằng `StandardScaler`. (3) Nhánh phân loại điền giá trị phổ biến nhất
rồi mã hóa one-hot (`drop="first"`, `handle_unknown="ignore"`). (4) SMOTE, chỉ dùng trong ablation A2, nằm trong
pipeline nên chỉ sinh mẫu từ tập train. (5) Mô hình. Mọi tham số của bước (2) và (3) (trung vị, giá trị phổ
biến, trung bình, độ lệch chuẩn, danh sách mức) chỉ học từ train rồi áp nguyên cho validation và test.

**Tinh chỉnh siêu tham số.** Mỗi mô hình trừ Dummy được tinh chỉnh trên train bằng `RandomizedSearchCV`
[@bergstra2012random]: thử tối đa 30 tổ hợp ngẫu nhiên, chấm bằng CV 5 fold (`StratifiedKFold`; Iranian dùng
`StratifiedGroupKFold`) và chọn tổ hợp có AP trung bình cao nhất. Tham số được chọn ghi vào
`models/tuned_params.json` và giữ cố định cho mọi phân tích sau, kể cả 10 lần chia (Bảng 4.2).

## 4.2. Rừng ngẫu nhiên: phương pháp chính

Cây quyết định theo CART [@breiman1984cart] chia dữ liệu bằng câu hỏi nhị phân $x_j \le s$, chọn đặc trưng $j$
và ngưỡng $s$ làm độ hỗn tạp Gini $G(t) = 1 - \sum_k p_k(t)^2$ giảm nhiều nhất. Cây sâu khớp sát train nhưng có
phương sai cao. RF [@breiman2001rf] giảm phương sai bằng cách lấy trung bình $B$ cây khác nhau nhờ hai nguồn
ngẫu nhiên: mỗi cây học trên một mẫu bootstrap (bagging), và tại mỗi nút cây chỉ xét một tập con ngẫu nhiên
gồm `max_features` cột. Nếu mỗi cây có phương sai $\sigma^2$ và hai cây bất kỳ có hệ số tương quan $\rho$, phương
sai của trung bình là [@hastie2009elements]

$$\mathrm{Var}\Big(\frac{1}{B}\sum_{b=1}^{B} T_b(x)\Big) = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2 .$$

Tăng $B$ chỉ triệt tiêu số hạng thứ hai, nên thêm cây không làm rừng quá khớp; muốn giảm tiếp phải giảm tương
quan $\rho$, và đó là vai trò của bước chọn ngẫu nhiên đặc trưng. Xác suất churn của rừng là trung bình tỉ lệ lớp
churn trong lá của các cây. Mỗi dòng nằm ngoài mẫu bootstrap của khoảng $e^{-1} \approx 36,8\%$ số cây, nên có
thể ước lượng ngoài túi (out-of-bag, OOB) mà không cần huấn luyện thêm.

**Siêu tham số và trọng số lớp.** Lưới của RF có 216 tổ hợp (Bảng 4.2). Trọng số
`class_weight="balanced_subsample"` được cố định: mỗi mẫu lớp $k$ có trọng số $n/(2n_k)$, tính lại trên mẫu
bootstrap của từng cây. Trên train IBM, một khách rời mạng nặng khoảng 1,88 so với 0,68 của khách ở lại. Trọng
số này dời điểm vận hành về phía tăng độ phủ nhưng đẩy xác suất lên: xác suất trung bình của RF trên tập test
IBM là 0,386, trong khi tỉ lệ churn thật là 0,265.

**Hiệu chỉnh xác suất (calibration).** Chọn ngưỡng theo chi phí và con số hiển thị trong demo cần xác suất khớp
với tần suất thật. Platt scaling [@platt1999] học hàm $\hat{p} = 1/\big(1 + \exp(A f + B)\big)$ từ điểm $f$ của
rừng; hàm này đồng biến nên giữ nguyên thứ tự khách, tức giữ nguyên ROC-AUC và AP. Mô hình triển khai dùng
`CalibratedClassifierCV(method="sigmoid", cv=5, ensemble=False)`: hàm sigmoid được khớp trên dự đoán ngoài fold
của 5 fold trên train, rồi rừng được huấn luyện lại trên toàn bộ train, nên mô hình chỉ chứa một rừng. Phương
án này được so với phương án năm rừng (`ensemble=True`) và với hồi quy đơn điệu (isotonic regression)
[@niculescu2005predicting] trên validation (mục 5.2).

**Giải thích mô hình.** Nhóm đối chiếu ba cách đo độ quan trọng: mức giảm độ hỗn tạp trung bình (MDI), tính
trên train và thiên vị biến có nhiều điểm chia [@strobl2007bias]; độ quan trọng hoán vị, là mức giảm AP trên
test khi xáo trộn một cột gốc (lặp 10 lần); và SHAP [@lundberg2017shap], tính chính xác cho mô hình cây trên 300
khách của tập test, dùng được cho cả giải thích toàn cục lẫn từng khách. Đóng góp của các cột one-hot được cộng
về biến gốc trước khi so sánh.

## 4.3. Các mô hình so sánh

**Cây quyết định (DT)** dùng CART với tỉa trước (`max_depth`, `min_samples_split`, `min_samples_leaf`), tỉa sau
theo độ phức tạp chi phí (`ccp_alpha`), trọng số `class_weight="balanced"` và không hiệu chỉnh xác suất.
**KNN** [@cover1967knn] ước lượng xác suất bằng tỉ lệ phiếu của $k$ láng giềng gần nhất; mô hình bắt buộc chuẩn
hóa để biến có biên độ lớn không lấn át các cột 0/1, và không có trọng số lớp. **SVM** [@cortes1995svm] cực đại
hóa lề mềm với trọng số lớp $C_y = C\cdot n/(2n_y)$:

$$\min_{w,\,b,\,\xi}\ \frac{1}{2}\|w\|^2 + \sum_{i=1}^{n} C_{y_i}\,\xi_i \quad \text{sao cho} \quad y_i\big(w^\top \phi(x_i) + b\big) \ge 1 - \xi_i,\ \ \xi_i \ge 0 .$$

`SVM_Linear` dùng `LinearSVC`, còn `SVM_RBF` dùng nhân $K(x,x')=\exp(-\gamma\|x-x'\|^2)$; hai mô hình này cùng
LogReg được bọc trong `CalibratedClassifierCV` (sigmoid, 5 fold) ngay trong pipeline để cho xác suất.

Lưới tìm kiếm có 216 tổ hợp với RF (100–500 cây, độ sâu 5–15 hoặc không giới hạn, `min_samples_split` 2–10,
`min_samples_leaf` 1–5, `max_features` là `sqrt` hoặc `log2`), 960 với DT (thêm tiêu chí Gini hoặc entropy và
`ccp_alpha`), 32 với KNN ($k$ từ 3 đến 51), 36 với `SVM_RBF`, 6 với `SVM_Linear` và 5 với LogReg. Bảng 4.2 cho
tham số được chọn. IBM chọn ranh giới mượt (DT sâu 5, KNN với $k$ = 51, $\gamma$ = 0,001), còn Orange và Iranian
chọn cây sâu; vài tham số chạm biên lưới ($k$ = 51, $C$ = 50, 500 cây), là giới hạn của ngân sách tìm kiếm.

**Bảng 4.2.** Cấu hình (chuẩn hóa / cân bằng lớp / cách cho xác suất) và tham số được chọn trên train seed 42.
Ký hiệu: d là `max_depth`, s là `min_samples_split`, l là `min_samples_leaf`.

| Mô hình | Cấu hình | IBM | Orange | Iranian |
|---|---|---|---|---|
| RF | Không / `balanced_subsample` / Platt | 500 cây, d=10, s=5, l=5, `log2` | 500 cây, d=None, s=5, l=2, `sqrt` | 200 cây, d=None, s=2, l=1, `log2` |
| DT | Không / `balanced` / tỉ lệ ở lá | Gini, d=5, s=10, l=5 | entropy, d=15, s=20, l=10 | entropy, d=15, s=20, l=10 |
| KNN | Có / không / tỉ lệ phiếu | k=51, uniform, Manhattan | k=51, distance, Manhattan | k=11, distance, Manhattan |
| `SVM_Linear` | Có / `balanced` / Platt | C=0,1 | C=0,01 | C=50 |
| `SVM_RBF` | Có / `balanced` / Platt | C=5, $\gamma$=0,001 | C=1, $\gamma$=scale | C=50, $\gamma$=scale |
| LogReg | Có / `balanced` / Platt | C=5 | C=0,1 | C=10 |

## 4.4. Độ đo, chính sách quyết định và kiểm định

**Độ đo.** Precision, Recall và F1 được tính cho lớp churn tại một ngưỡng. ROC-AUC và AP đo khả năng xếp hạng,
không phụ thuộc ngưỡng; AP là tiêu chí chính vì mốc ngẫu nhiên của nó bằng tỉ lệ churn và nó nhạy với số ca
liên hệ nhầm. Chất lượng xác suất được đo bằng điểm Brier và ECE trên 10 khoảng xác suất đều nhau:

$$\text{Brier} = \frac{1}{n}\sum_{i=1}^{n} (p_i - y_i)^2, \qquad \text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{n} \left| \bar{y}_{B_b} - \bar{p}_{B_b} \right| ,$$

với $B_b$ là tập khách có xác suất rơi vào khoảng thứ $b$, $\bar{y}_{B_b}$ và $\bar{p}_{B_b}$ là tỉ lệ rời thật
và xác suất dự đoán trung bình của khoảng đó.

**Chi phí và ngưỡng.** Cấu hình ban đầu (50 USD cho mỗi FP, 500 USD cho mỗi FN) ngầm coi ưu đãi gửi cho khách
sắp rời là miễn phí và hiệu quả 100%, nên cho ngưỡng 0,054 và phải liên hệ 74,3% khách. Nhóm thay bằng chi phí
chính sách (quyết định ADR 0001):

$$C = (TP + FP)\cdot c + FN\cdot m, \qquad m = r \times \text{CLV},$$

trong đó $c$ là chi phí ưu đãi cho mỗi khách được liên hệ, $r$ là tỉ lệ giữ chân giả định, và giá trị còn lại
của khách (customer lifetime value, CLV) bằng cước tháng trung bình của khách rời mạng trên train IBM
(74,67 USD) nhân số tháng còn lại. Hàm này chỉ khác chi phí kỳ vọng
đầy đủ một hằng số nên cho cùng ngưỡng tối ưu. Khi xác suất được hiệu chỉnh tốt, liên hệ một khách có xác suất
$p$ chỉ có lợi nếu $p\,m > c$, nên ngưỡng lý thuyết là $c/m$. Ba kịch bản giả định được cho ở Bảng 4.3; ngưỡng thực tế được chọn bằng cách quét lưới
trên validation.

**Bảng 4.3.** Ba kịch bản chi phí giả định trên train IBM (seed 42).

| Kịch bản | Chi phí ưu đãi $c$ | Tỉ lệ giữ chân $r$ | Số tháng còn lại | Thiệt hại bỏ sót $m$ | $m/c$ | Ngưỡng lý thuyết $c/m$ |
|---|---:|---:|---:|---:|---:|---:|
| Thận trọng | 50 USD | 0,2 | 12 | 179,21 USD | 3,58 | 0,279 |
| Trung bình (mặc định) | 30 USD | 0,3 | 12 | 268,82 USD | 8,96 | 0,112 |
| Lạc quan | 20 USD | 0,5 | 24 | 896,06 USD | 44,80 | 0,022 |

**Chính sách top-k.** Thay vì một ngưỡng, nhà mạng liên hệ k% khách có xác suất cao nhất; mốc cắt là phân vị
$(1-k)$ của xác suất trên validation. Hiệu quả được đo thêm bằng lift, tỉ số giữa Precision của nhóm được liên
hệ và tỉ lệ churn chung; lift bằng 1 nghĩa là không hơn chọn ngẫu nhiên.

**Kiểm định thống kê.** Sáu mô hình được huấn luyện lại trên 10 lần chia với tham số cố định. Gọi $d_s$ là hiệu
điểm của RF trừ một đối thủ ở seed $s$, $\bar{d}$ và $s_d^2$ là trung bình và phương sai mẫu của $J$ = 10 hiệu.
Vì các tập train chồng lên nhau, nhóm dùng kiểm định t có hiệu chỉnh của Nadeau và Bengio
[@nadeau2003inference] với 9 bậc tự do:

$$t = \frac{\bar{d}}{\sqrt{\left(\dfrac{1}{J} + \dfrac{n_{\text{test}}}{n_{\text{train}}}\right) s_d^2}} ,$$

rồi hiệu chỉnh Holm [@holm1979simple] trên năm p-value của năm đối thủ trong cùng bộ dữ liệu và cùng độ đo, với
mức ý nghĩa 0,05 (ký hiệu `p Holm`). Với IBM, hệ số trong căn tăng từ 0,1 lên khoảng 0,31, tránh việc báo có
khác biệt khi thật ra không có.
