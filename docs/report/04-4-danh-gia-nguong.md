# 4.4. Độ đo đánh giá, hiệu chỉnh xác suất và ngưỡng theo chi phí

> Phụ trách: Nguyễn Nhật Linh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.

Mỗi mô hình trả về xác suất khách hàng rời mạng (churn) $p_i$ cho từng khách $i$. Nhóm đánh giá xác suất
này theo bốn câu hỏi: mô hình **xếp hạng** khách tốt đến đâu, xác suất có **đáng tin** không, nên **liên
hệ** (contact) những khách nào, và chênh lệch giữa hai mô hình có vượt dao động do chia dữ liệu không. Bảng
4.9 tóm tắt độ đo cho ba câu hỏi đầu; mục 4.4.6 trình bày kiểm định cho câu hỏi cuối. Số liệu kết quả đều
tính trên tập test. Tập validation chỉ dùng để chọn ngưỡng quyết định (decision threshold), mốc cắt của
chính sách và các lựa chọn thiết kế như cách hiệu chỉnh xác suất (calibration) (giao thức D2, mục 4.1).

**Bảng 4.9.** Các độ đo đánh giá và vai trò trong báo cáo. Mốc tham chiếu tính trên tập test IBM (1.057
khách, 26,5% rời mạng); với các độ đo phụ thuộc ngưỡng, Dummy được chấm ở ngưỡng 0,5. (§1)

| Độ đo | Phụ thuộc ngưỡng | Mốc tham chiếu | Vai trò |
|---|---|---|---|
| Độ chính xác (Accuracy) | Có | Dummy: 0,735 | Báo cáo theo yêu cầu đề tài, không dùng để chọn mô hình |
| Độ chuẩn xác (Precision), độ phủ (Recall), F1 của lớp churn | Có | Dummy: 0,000 | Mô tả điểm vận hành |
| ROC-AUC | Không | Ngẫu nhiên: 0,500 | Độ đo phụ khi so sánh mô hình |
| AP, diện tích dưới đường PR (Average Precision, PR-AUC) | Không | Ngẫu nhiên: 0,265, bằng tỉ lệ churn | Độ đo chính: tiêu chí tinh chỉnh và so sánh mô hình |
| Điểm Brier (Brier score), sai số hiệu chỉnh kỳ vọng (ECE) | Không | Dummy: 0,265 | Độ tin cậy của xác suất |
| Lift của nhóm được liên hệ | Theo ngưỡng hoặc k | Liên hệ ngẫu nhiên: 1 | Chất lượng nhóm được liên hệ |
| Chi phí chính sách, khoản tiết kiệm | Theo ngưỡng hoặc k | Không liên hệ ai | So sánh ngưỡng theo chi phí với chính sách top-k (mục 5.3) |

## 4.4.1. Độ đo tại một ngưỡng

Với ngưỡng $t$, khách $i$ được dự đoán rời mạng khi $p_i \ge t$; lớp dương là "rời mạng". Từ bốn ô TP, FP,
FN, TN của ma trận nhầm lẫn (confusion matrix) và số khách $n$, nhóm tính độ chính xác (Accuracy), độ chuẩn
xác (Precision), độ phủ (Recall) và F1:

$$\text{Accuracy} = \frac{TP + TN}{n}, \quad
\text{Precision} = \frac{TP}{TP + FP}, \quad
\text{Recall} = \frac{TP}{TP + FN},$$

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}.$$

Precision là phần khách được liên hệ thật sự sắp rời; Recall là phần khách sắp rời được liên hệ. Ba độ đo
này tính cho lớp churn (`pos_label=1` trong `compute_metrics`, `src/evaluate.py`). Accuracy không là độ đo
chính vì dễ gây hiểu lầm khi khách rời mạng là lớp thiểu số [@he2009learning; @lemmens2006bagging]: mô hình Dummy luôn đoán
"ở lại" vẫn đạt Accuracy 0,735 trên tập test IBM dù F1 bằng 0 (§1).

Các bảng so sánh ở chương 5 dùng chung ngưỡng 0,5, nhưng ngưỡng này không cùng nghĩa với mọi mô hình. Rừng
ngẫu nhiên (Random Forest, RF) và cây quyết định (Decision Tree, DT) dùng trọng số lớp mà không hiệu chỉnh
xác suất nên điểm bị đẩy lên; LogReg và hai SVM đã qua Platt scaling [@platt1999]; KNN không có cả trọng số
lớp lẫn hiệu chỉnh (mục 4.2, 4.3). Vì vậy Precision, Recall và F1 ở ngưỡng 0,5 so sánh các **điểm vận
hành**, không so sánh chất lượng mô hình.

## 4.4.2. Độ đo xếp hạng: ROC-AUC và AP

Hai độ đo này chỉ dùng thứ tự của $p_i$, không phụ thuộc ngưỡng. **ROC-AUC** là diện tích dưới đường cong
của tỉ lệ dương tính thật $TP/(TP+FN)$ theo tỉ lệ dương tính giả $FP/(FP+TN)$. Nó bằng xác suất một khách
rời mạng chọn ngẫu nhiên được xếp trên một khách ở lại chọn ngẫu nhiên, nên mô hình ngẫu nhiên đạt 0,5
[@fawcett2006introduction]. **AP**, diện tích dưới đường PR (Average Precision, PR-AUC), là trung bình
Precision trên các ngưỡng, có trọng số là phần Recall tăng thêm:

$$\text{AP} = \sum_{j} (R_j - R_{j-1}) \, P_j ,$$

trong đó mỗi giá trị điểm số phân biệt là một ngưỡng $j$, các ngưỡng xếp từ cao xuống thấp, $P_j$ và $R_j$
là Precision và Recall tại ngưỡng thứ $j$, và $R_0 = 0$. Hàm `average_precision_score` của scikit-learn
[@pedregosa2011scikit] cộng theo bậc thang như trên, không nội suy tuyến tính giữa các điểm, vì nội suy
tuyến tính trong không gian Precision–Recall là sai [@davis2006relationship].

AP là độ đo chính vì dữ liệu mất cân bằng. Hai tỉ lệ của đường ROC đều tính trong một lớp nên không đổi khi
tỉ lệ giữa hai lớp đổi [@fawcett2006introduction]. Tỉ lệ dương tính giả chia cho số khách ở lại, vốn chiếm
đa số, nên thêm nhiều khách bị liên hệ nhầm vẫn chỉ làm nó tăng ít. Precision chia cho số khách được liên
hệ, gồm cả hai lớp, nên mỗi khách bị liên hệ nhầm đều kéo nó xuống. Mốc ngẫu nhiên của AP vì thế bằng tỉ lệ
churn của tập được đánh giá [@saito2015precision]. Trên tập test, mốc này là 0,265 với IBM, 0,157 với
Iranian và 0,144 với Orange, đúng bằng AP của Dummy (§5). AP của hai bộ dữ liệu chỉ so được khi tính đến
mốc này. AP cũng khớp với cách dùng mô hình: xếp khách theo rủi ro rồi liên hệ nhóm đầu danh sách. Vì vậy
nhóm tinh chỉnh siêu tham số theo AP (`PRIMARY_SCORING = 'average_precision'`) và so sánh mô hình chủ yếu
bằng AP; ROC-AUC là độ đo phụ.

## 4.4.3. Độ đo xác suất: điểm Brier và ECE

Chọn ngưỡng theo chi phí (mục 4.4.4) cần $p_i$ đúng nghĩa xác suất, không chỉ đúng thứ tự: trong các khách
có $p_i$ quanh 0,3, khoảng 30% phải thật sự rời mạng. Nhóm kiểm tra điều này bằng điểm Brier
[@brier1950verification] và sai số hiệu chỉnh kỳ vọng (Expected Calibration Error, ECE) [@naeini2015obtaining]:

$$\text{Brier} = \frac{1}{n}\sum_{i=1}^{n} (p_i - y_i)^2, \qquad
\text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{n} \left| \bar{y}_{B_b} - \bar{p}_{B_b} \right| ,$$

với $y_i$ bằng 1 nếu khách $i$ rời mạng và 0 nếu ở lại. Hàm `expected_calibration_error`
(`src/evaluate.py`) chia đoạn [0; 1] thành 10 khoảng đều độ rộng [0; 0,1), [0,1; 0,2), …, [0,9; 1]. $B_b$
là tập khách có $p_i$ thuộc khoảng $b$; $\bar{p}_{B_b}$ và $\bar{y}_{B_b}$ là xác suất dự đoán trung bình và
tỉ lệ rời thật trong khoảng đó; khoảng rỗng bị bỏ qua. ECE vì vậy là độ lệch giữa xác suất và tần suất thật,
lấy trung bình có trọng số theo số khách của từng khoảng. Giá trị ECE đổi theo cách chia khoảng, nên nhóm
chỉ so các ECE tính cùng một cách. Hai độ đo bổ sung cho nhau: mô hình gán cho mọi khách đúng tỉ lệ churn
$\pi$ có ECE bằng 0 nhưng Brier bằng $\pi(1-\pi)$, vì nó không phân biệt được ai sắp rời. Do đó ECE luôn
được đọc cùng AP và Brier.

Trên IBM, RF chưa hiệu chỉnh dự đoán xác suất trung bình 0,386 trong khi tỉ lệ churn của tập test là 0,265;
ECE của nó là 0,121 và Brier là 0,152 (§8). Nguyên nhân chính là trọng số lớp: trong ablation A2, bỏ trọng
số lớp làm ECE trung bình qua 5 seed giảm từ 0,118 xuống 0,027 (mục 4.2.5) (§6). Mô hình triển khai hiệu
chỉnh bằng Platt scaling với `ensemble=False`, tức một rừng và một hàm sigmoid đồng biến (mục 4.2.6). Sau
bước này, xác suất trung bình còn 0,272, ECE 0,029 và Brier 0,135, còn ROC-AUC (0,851) và AP (0,665) giữ
nguyên vì hàm đồng biến không đổi thứ hạng (§1, §8). Mọi bước chọn ngưỡng và tính chi phí dưới đây vì vậy
dùng RF đã hiệu chỉnh. Chính sách top-k (mục 4.4.5) chỉ dựa vào thứ tự xác suất, vì mốc cắt là phân vị;
hiệu chỉnh vẫn cần để xác suất hiển thị trên demo và chi phí chính sách có nghĩa.

## 4.4.4. Chọn ngưỡng theo chi phí

Hàm `find_cost_optimal_threshold` (`src/optimize_threshold.py`) thử mọi ngưỡng $t$ là một giá trị xác suất
phân biệt trên tập validation, thêm 0 và 1. Khách có $p_i \ge t$ được liên hệ, tức được gửi ưu đãi giữ chân.
Ngưỡng có chi phí nhỏ nhất được chọn; nếu nhiều ngưỡng cùng chi phí, ngưỡng thấp nhất được chọn. Hàm có hai
cách tính chi phí:

- `classification`: $C = FP \cdot c_{FP} + FN \cdot c_{FN}$. Liên hệ một khách sắp rời không tốn gì.
- `action`: $C = (TP + FP) \cdot c + FN \cdot m$, với $c$ là **chi phí ưu đãi** (offer cost) cho mỗi khách
  được liên hệ và $m$ là **thiệt hại bỏ sót** (miss cost) cho mỗi khách sắp rời không được liên hệ. $C$ là
  **chi phí chính sách** (policy cost).

Chi phí giữ chỗ `COST_FP` = 50 USD và `COST_FN` = 500 USD trong `src/config.py` dùng cách `classification`.
Các ngưỡng theo chi phí trong bảng kết quả chung của pipeline, như 0,054 của RF trên IBM (§2), vì vậy chỉ có
giá trị minh họa (mục 5.3.1). Theo quyết định D3 của nhóm
(`docs/adr/0001-chi-phi-hanh-dong-gop-ti-le-giu-chan.md`), phân tích chi phí dùng cách `action`. Cách
`classification` coi ưu đãi gửi cho khách sắp rời là miễn phí và giữ được 100% khách đó. Thực tế mọi khách
được liên hệ đều tốn $c$, và chỉ một phần $r$ khách sắp rời ở lại; $r$ là **tỉ lệ giữ chân** (retention
rate). Vì vậy $m = r \times \text{CLV}$, với CLV là **giá trị còn lại của khách** (remaining customer
value), bằng cước tháng trung bình của khách rời nhân số tháng kỳ vọng còn lại. Chi phí kỳ vọng đầy đủ là
$(TP+FP)\,c + FN \cdot \text{CLV} + TP\,(1-r)\,\text{CLV}$, vì khách sắp rời được liên hệ vẫn rời với xác
suất $1-r$. Thay $TP = P - FN$ vào số hạng cuối, với $P$ là số khách sắp rời, biểu thức này bằng
$C + P\,(1-r)\,\text{CLV}$. Phần chênh là hằng số, nên hai công thức cho cùng ngưỡng tối ưu và cùng chênh
lệch chi phí giữa các chính sách.

Theo lập luận chi phí kỳ vọng của Elkan [@elkan2001foundations], với xác suất đã hiệu chỉnh, liên hệ khách
$i$ là quyết định tối ưu khi chi phí kỳ vọng của việc liên hệ không lớn hơn chi phí kỳ vọng của việc không
liên hệ, tức $c \le p_i \cdot m$. Ngưỡng lý thuyết vì vậy là $c/m$ và chỉ phụ thuộc tỉ lệ $m/c$, không phụ
thuộc giá trị tuyệt đối của chi phí. Ngưỡng mặc định 0,5 chỉ tối ưu khi thiệt hại bỏ sót gấp đôi chi phí ưu
đãi ($m/c$ = 2). Với cách `classification`, cùng lập luận cho ngưỡng $c_{FP}/(c_{FP} + c_{FN})$, tức
50/550 ≈ 0,091 với hai chi phí giữ chỗ. Ngưỡng thực tế được chọn trên validation nên có thể lệch khỏi ngưỡng
lý thuyết (mục 5.3). Nhóm không chọn ngưỡng trên test, vì như vậy là khớp ngưỡng vào chính dữ liệu dùng để
báo cáo và làm kết quả lạc quan hơn thực tế. Theo quyết định D4, ngưỡng tối ưu theo chi phí chỉ là phương án
so sánh; demo dùng chính sách top-k (mục 4.4.5).

**Kịch bản chi phí.** $c$, $r$ và số tháng còn lại là giả định của nhóm, không phải số liệu của một nhà mạng
thật (Bảng 4.10). CLV dùng cước tháng `MonthlyCharges` trung bình của khách rời trong tập train IBM, khoảng
74,67 USD; ví dụ, kịch bản Thận trọng có $m$ = 0,2 × 74,67 × 12 ≈ 179,21 USD. Hàm `resolve_scenarios`
(`src/policy_analysis.py`) chỉ dùng tập train để tính số này, tránh rò rỉ dữ liệu (data leakage) từ tập
validation và test vào giả định chi phí. Ngoài ba kịch bản, nhóm giữ $c$ = 30 USD và quét $m/c$ = 2, 3, 5,
10, 20 để xem kết luận đổi thế nào khi giả định sai (mục 5.3).

**Bảng 4.10.** Các kịch bản chi phí `action` trên IBM. CLV tính trên tập train; mọi giá trị là giả định.
(§10)

| Kịch bản | Chi phí ưu đãi $c$ (USD) | Tỉ lệ giữ chân $r$ | Số tháng còn lại | Thiệt hại bỏ sót $m$ (USD) | $m/c$ | Ngưỡng lý thuyết $c/m$ |
|---|---:|---:|---:|---:|---:|---:|
| Thận trọng | 50 | 0,2 | 12 | 179,21 | 3,58 | 0,279 |
| Trung bình (mặc định) | 30 | 0,3 | 12 | 268,82 | 8,96 | 0,112 |
| Lạc quan | 20 | 0,5 | 24 | 896,06 | 44,80 | 0,022 |
| Quét tỉ lệ | 30 | — | — | 60; 90; 150; 300; 600 | 2; 3; 5; 10; 20 | 0,500; 0,333; 0,200; 0,100; 0,050 |

**Khoản tiết kiệm** (savings) của một chính sách là chi phí của việc không liên hệ ai, $P \cdot m$, trừ chi
phí chính sách đó. Đây là số mô phỏng theo giả định chi phí, không phải lợi nhuận thật.

## 4.4.5. Chính sách top-k, mức rủi ro và lift

Khi ngân sách của một đợt giữ chân có hạn, nhà mạng chỉ liên hệ được k% khách; k là **ngân sách liên hệ**.
**Chính sách top-k** liên hệ k% khách có xác suất rời cao nhất, với k bằng 5%, 10%, 20% hoặc 30%. Mốc cắt là
phân vị $1-k$ của xác suất trên tập validation (hàm `topk_cutoffs`), nên tỉ lệ liên hệ trên tập test chỉ xấp
xỉ k: 4,4%, 9,6%, 21,1% và 31,9% (§10). Mốc cắt thứ hai, phân vị $1-2k$, chia khách thành ba **mức rủi
ro**: Cao là k% khách rủi ro nhất và là nhóm được liên hệ, Trung bình là k% kế tiếp, Thấp là phần còn lại.
Theo quyết định D4 của nhóm, demo dùng k = 20%; hai mốc cắt và ba mức rủi ro của demo được nêu ở mục 4.1.4 và
5.3.6. k là đầu vào kinh doanh, không chọn theo chi phí: ở cả ba kịch bản, ngưỡng tối ưu theo chi phí liên hệ
41,3–95,0% khách của tập test (§10), vượt mọi mức k đã xét, nên chọn k theo chi phí luôn ra mức lớn nhất.
Ngân sách vì vậy mới là ràng buộc thật (mục 5.3.3).

Độ đo đi kèm là **lift**:

$$\text{lift} = \frac{\text{Precision của nhóm được liên hệ}}{\text{tỉ lệ churn của tập được đánh giá}} .$$

Lift bằng 1 nghĩa là không hơn liên hệ ngẫu nhiên. Với k = 10%, đây là top-decile lift mà Lemmens và Croux
dùng để đánh giá mô hình churn [@lemmens2006bagging]. Hàm `lift_at_fraction` (`src/evaluate.py`) lấy đúng
$\lceil k \cdot n \rceil$ khách điểm cao nhất của tập được đánh giá. Hàm `evaluate_policy`
(`src/policy_analysis.py`) dùng mốc cắt từ validation như khi triển khai thật; mục 5.3 dùng cách này. Với
k = 5%, nhóm được liên hệ có Precision 0,830 và lift 3,132 (§10): tỉ lệ khách rời trong nhóm này gấp khoảng
3,1 lần khi liên hệ ngẫu nhiên.

## 4.4.6. Kiểm định thống kê khi so sánh mô hình

`src/model_stability.py` chia lại dữ liệu 70/15/15 với 10 seed (danh sách ở mục 4.1.2); Iranian được chia theo
nhóm (group-aware split). Ở mỗi seed, sáu mô hình (trừ Dummy) được huấn luyện lại trên tập train với siêu
tham số đã tinh chỉnh ở seed 42, rồi chấm trên tập test ở ngưỡng 0,5; RF ở đây là rừng chưa hiệu chỉnh xác
suất. RF được so với từng mô hình trong năm mô hình còn lại bằng các kiểm định ở Bảng 4.11, đều hai phía,
mức ý nghĩa 0,05.

**Bảng 4.11.** Các kiểm định so sánh RF với từng mô hình khác (`src/model_stability.py`): điểm trên tập test
của 10 lần chia; F1 và McNemar dùng ngưỡng 0,5. Kết quả ở mục 5.1 và 5.4. (§7)

| Kiểm định | Dữ liệu đầu vào | Độ đo | Đặc điểm | Vai trò |
|---|---|---|---|---|
| t lấy mẫu lại có hiệu chỉnh (corrected resampled t-test) [@nadeau2003inference] | 10 cặp điểm theo seed | AP, ROC-AUC, F1 | Phóng to phương sai vì các tập train chồng nhau; 9 bậc tự do | Chính |
| Wilcoxon dấu hạng [@wilcoxon1945individual] | 10 cặp điểm theo seed | AP, ROC-AUC, F1 | Không giả định phân phối chuẩn nhưng bỏ qua phần chồng lấn nên lạc quan; với 10 cặp, p nhỏ nhất là 0,002 | Đối chiếu |
| McNemar chính xác [@mcnemar1947note] | Dự đoán từng khách trên tập test của seed 42 | Accuracy | So số khách chỉ RF đoán đúng với số khách chỉ đối thủ đoán đúng, bằng kiểm định nhị thức với xác suất 0,5 | Đối chiếu, một lần chia |
| Holm–Bonferroni [@holm1979simple] | Năm p-value của năm đối thủ, cùng bộ dữ liệu và cùng kiểm định | — | Giữ xác suất có ít nhất một kết luận sai không quá 5% | Hiệu chỉnh p-value |

Kiểm định chính là kiểm định t lấy mẫu lại có hiệu chỉnh của Nadeau và Bengio [@nadeau2003inference]. Gọi
$d_s$ là hiệu điểm của RF trừ đối thủ ở seed $s$; $\bar{d}$ và $s_d^2$ là trung bình và phương sai mẫu của
$J = 10$ hiệu:

$$t = \frac{\bar{d}}{\sqrt{\left(\dfrac{1}{J} + \dfrac{n_{\text{test}}}{n_{\text{train}}}\right) s_d^2}},
\qquad \text{bậc tự do } J - 1 = 9 .$$

Các tập train của 10 lần chia chồng lên nhau nên các $d_s$ không độc lập. Kiểm định t ghép cặp thông thường,
chỉ với hệ số $1/J$, đánh giá thấp phương sai và dễ báo có khác biệt khi thật ra không có
[@dietterich1998approximate]. Với IBM, $n_{\text{test}}/n_{\text{train}}$ = 1.057/4.929 ≈ 0,214 (Orange
tương tự, Iranian khoảng 0,20), nên hệ số tăng từ 0,1 lên khoảng 0,31 và sai số chuẩn lớn gấp khoảng 1,77
lần. McNemar có sai lầm loại I thấp khi chỉ có một lần chia [@dietterich1998approximate], nên được dùng cho
tập test của seed 42.

Trong một bộ dữ liệu và một kiểm định, năm p-value của năm đối thủ được sắp tăng dần
$p_{(1)} \le \dots \le p_{(5)}$ rồi hiệu chỉnh theo Holm thành
$\tilde{p}_{(i)} = \max_{j \le i} \min\{1,\ (6 - j)\, p_{(j)}\}$ [@holm1979simple], gọi tắt là p Holm. Nhờ đó
một kết luận dạng "RF hơn từng mô hình A, B, C" giữ xác suất có ít nhất một kết luận sai không quá 5%. Các bộ
dữ liệu và các độ đo không được hiệu chỉnh chung với nhau.

Một kiểm định bỏ qua phần chồng lấn có thể cho kết luận khác. Trên Iranian, Wilcoxon cho thấy RF hơn KNN về
ROC-AUC (p Holm = 0,010), còn kiểm định t có hiệu chỉnh chưa thấy khác biệt có ý nghĩa (p Holm = 0,101) (§7).
Nhóm kết luận theo kiểm định t có hiệu chỉnh.

Kiểm định trên AP và ROC-AUC so sánh chất lượng xếp hạng, tức chất lượng mô hình; kiểm định trên F1 và
McNemar chỉ so sánh điểm vận hành ở ngưỡng 0,5 (mục 4.4.1). p lớn không chứng minh hai mô hình bằng nhau; nó
chỉ cho thấy chênh lệch chưa tách được khỏi dao động do chia dữ liệu. Siêu tham số được chọn trên tập train
của seed 42, tập này chứa một phần tập test của các seed khác, nên kết quả 10 seed có thể hơi lạc quan cho mọi
mô hình đã tinh chỉnh (mục 4.1.4).

## Nguồn trích dẫn của mục

- [@he2009learning] H. He and E. A. Garcia, "Learning from imbalanced data," *IEEE Transactions on Knowledge and Data Engineering*, vol. 21, no. 9, pp. 1263–1284, Sep. 2009, doi: 10.1109/TKDE.2008.239. — https://doi.org/10.1109/TKDE.2008.239
- [@lemmens2006bagging] A. Lemmens and C. Croux, "Bagging and boosting classification trees to predict churn," *Journal of Marketing Research*, vol. 43, no. 2, pp. 276–286, May 2006, doi: 10.1509/jmkr.43.2.276. — https://doi.org/10.1509/jmkr.43.2.276
- [@platt1999] J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," in *Advances in Large Margin Classifiers*, A. J. Smola, P. Bartlett, B. Schölkopf, and D. Schuurmans, Eds. Cambridge, MA, USA: MIT Press, 2000, pp. 61–74. — https://doi.org/10.7551/mitpress/1113.003.0008
- [@fawcett2006introduction] T. Fawcett, "An introduction to ROC analysis," *Pattern Recognition Letters*, vol. 27, no. 8, pp. 861–874, Jun. 2006, doi: 10.1016/j.patrec.2005.10.010. — https://doi.org/10.1016/j.patrec.2005.10.010
- [@pedregosa2011scikit] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, no. 85, pp. 2825–2830, 2011. — https://jmlr.org/papers/v12/pedregosa11a.html
- [@davis2006relationship] J. Davis and M. Goadrich, "The relationship between precision-recall and ROC curves," in *Proc. 23rd Int. Conf. Machine Learning (ICML '06)*, Pittsburgh, PA, USA, 2006, pp. 233–240, doi: 10.1145/1143844.1143874. — https://doi.org/10.1145/1143844.1143874
- [@saito2015precision] T. Saito and M. Rehmsmeier, "The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets," *PLOS ONE*, vol. 10, no. 3, Art. no. e0118432, Mar. 2015, doi: 10.1371/journal.pone.0118432. — https://doi.org/10.1371/journal.pone.0118432
- [@brier1950verification] G. W. Brier, "Verification of forecasts expressed in terms of probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, Jan. 1950, doi: 10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2. — https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2
- [@naeini2015obtaining] M. P. Naeini, G. F. Cooper, and M. Hauskrecht, "Obtaining well calibrated probabilities using Bayesian binning," in *Proc. 29th AAAI Conf. Artificial Intelligence (AAAI-15)*, vol. 29, no. 1, 2015, pp. 2901–2907, doi: 10.1609/aaai.v29i1.9602. — https://doi.org/10.1609/aaai.v29i1.9602
- [@elkan2001foundations] C. Elkan, "The foundations of cost-sensitive learning," in *Proc. 17th Int. Joint Conf. Artificial Intelligence (IJCAI-01)*, Seattle, WA, USA, 2001, pp. 973–978. — https://ijcai.org/proceedings/2001/133
- [@nadeau2003inference] C. Nadeau and Y. Bengio, "Inference for the generalization error," *Machine Learning*, vol. 52, no. 3, pp. 239–281, Sep. 2003, doi: 10.1023/A:1024068626366. — https://doi.org/10.1023/A:1024068626366
- [@wilcoxon1945individual] F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bulletin*, vol. 1, no. 6, pp. 80–83, Dec. 1945, doi: 10.2307/3001968. — https://doi.org/10.2307/3001968
- [@mcnemar1947note] Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, Jun. 1947, doi: 10.1007/BF02295996. — https://doi.org/10.1007/BF02295996
- [@holm1979simple] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979. — https://www.jstor.org/stable/4615733
- [@dietterich1998approximate] T. G. Dietterich, "Approximate statistical tests for comparing supervised classification learning algorithms," *Neural Computation*, vol. 10, no. 7, pp. 1895–1923, Oct. 1998, doi: 10.1162/089976698300017197. — https://doi.org/10.1162/089976698300017197
