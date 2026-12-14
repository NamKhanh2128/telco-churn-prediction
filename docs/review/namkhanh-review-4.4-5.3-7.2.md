# Review chéo mục 4.4, 5.3, 7.2 (Nhật Linh) — người review: Nam Khánh

Nguồn đối chiếu: `reports/results_snapshot.md` tại tag `v1.0-results` (lượt chạy tại `90dd7dc`), `models/policy.json`,
`src/policy_analysis.py`, `docs/de-xuat-d3-d4.md`; thêm `results/policy/*.csv`, `results/model_stability/stability_runs.csv`,
`results/ablation/ablation_runs.csv`, `data/raw/` và các regex của `docs/report/build_report.py`. Số dòng theo bản nháp
gộp vào `main` ngày 04/12/2026: commit `8972284` (04-4, 07-2) và `dd786cd` (05-3). Dòng "→ Bản cuối" mô tả bản cuối của
báo cáo.

Mức độ: [Cao] phải sửa trước khi ráp · [TB] nên sửa · [Thấp] trình bày, câu chữ, chi tiết.

**Kết quả kiểm số:** mọi số trong năm bảng và phần chữ của bản nháp 5.3 khớp §2, §8 và §10 sau khi làm tròn, trừ độ phủ của
nhóm `Female` (ý 1 của mục 5.3). Các số của 4.4 (0,735; 0,265; 0,851; 0,665; 0,386; 0,121; 0,029) khớp §1 và §8. Bản
nháp 7.2 không có số liệu. Các lỗi nằm ở quan hệ với D4, các phần còn thiếu (kiểm định thống kê ở 4.4, hạn chế về dữ liệu
và thiết kế đánh giá ở 7.2), cách `build_report.py` xử lý thẻ nguồn, quy ước trình bày và trích dẫn.

---

## Mục 5.3 — `05-3-nguong-chi-phi.md` (15 vấn đề)

1. **[TB] 05-3:155, 158 — Độ phủ của nhóm `Female`.** Bảng 5.4e ghi 0,518 và dòng 158 viết hai giới có "recall đều
   0,518". Giá trị gốc là 0,51748 (74/143, `results/policy/fairness.csv`); §10 in 0,5175 nên làm tròn lần hai thành
   0,518. Độ phủ đúng là 0,517 (`Female`) và 0,518 (`Male`).
   → Bản cuối: Bảng 5.12 và phần chữ ghi 0,517 và 0,518; Hình 5.11 in cùng hai số này.
2. **[TB] 05-3:19 — Số tiền và dấu phân cách hàng nghìn.** 15 số tiền trên 11 dòng (19 đến 138) viết kiểu "$30",
   "$268,82", "$19 369", trong khi file dùng `$…$` cho công thức; dòng 19 có cả "$c$ = $30". Một ký hiệu mang hai nghĩa
   trong cùng câu dễ đọc nhầm và dễ hỏng khi sửa câu. Hàng nghìn ngăn bằng khoảng trắng (1 057; 30 811; 75 269) thay vì
   dấu chấm theo quy ước của báo cáo (7.043).
   → Bản cuối: mọi số tiền viết dạng "N USD" với dấu chấm hàng nghìn (1.057 khách; 23.915 USD). Dấu `$` đứng trước chữ
   số chỉ còn trong công thức $1-k$.
3. **[TB] 05-3:1-175 — Không có trích dẫn.** Bản nháp không trích nguồn nào và thiếu mục "## Nguồn trích dẫn của mục",
   dù dựa vào Platt scaling (dòng 11), quy tắc ngưỡng $c/m$ (dòng 63–65) và tiêu chí công bằng giữa các nhóm (mục 5.3.6).
   → Bản cuối: trích `[@platt1999]`, `[@elkan2001foundations]`, `[@verbeke2012profit]`, `[@hardt2016equality]` và
   `[@ascarza2018retention]`; cả năm khóa có mục IEEE đầy đủ ở cuối, không thừa, không thiếu.
4. **[TB] 05-3:56-59 — Hình và số tạm.** Alt text "Chi phí chính sách theo ngưỡng" khác chú thích, còn chú thích là đoạn
   in đậm "**Hình 5.3.**" chứ không phải dòng in nghiêng. `build_report.py` vì vậy lấy alt text ngắn, không có số, làm
   chú thích hình và để đoạn in đậm lại thành một đoạn thường. Số Hình 5.3 trùng Hình 5.3 của 05-4 trên `main`. Chú giải
   của hình bằng tiếng Anh (conservative, moderate, optimistic) nhưng chú thích không nêu ba tên này ứng với kịch bản
   nào. Bảng đánh số tạm 5.4a–5.4e, có cả mã dàn ý "(B5.4)" ở dòng 84.
   → Bản cuối: Hình 5.8–5.11 có alt text trùng dòng chú thích in nghiêng, cách nhau một dòng trống; chú thích Hình 5.8
   ghi conservative, moderate, optimistic là Thận trọng, Trung bình, Lạc quan. Bảng đánh số 5.9–5.12.
5. **[TB] 05-3:42-43 — Thẻ nguồn trong chú thích bảng.** Năm chú thích bảng (dòng 42–43, 84–85, 110–111, 128–129,
   148–149) gộp tập dữ liệu, ngưỡng và "nguồn §10" trong một ngoặc trải hai dòng. Regex `SOURCE_TAG` xử lý từng dòng
   nên không bỏ được các ngoặc này: "§10" lọt vào bản Word và build báo năm cảnh báo. Nếu gộp ngoặc về một dòng, regex
   lại xóa cả ngoặc, mất thông tin tập dữ liệu và ngưỡng mà quy ước yêu cầu. Ở dòng 14, "(§8, Hình 4.3)" nằm trên một
   dòng nên bị xóa cả tham chiếu Hình 4.3.
   → Bản cuối: chú thích tự nêu tập dữ liệu và ngưỡng, rồi kết thúc bằng "(§10)" riêng; phần mở đầu viết
   "(Hình 4.3) (§8)". Chạy thử `clean_chapter` trên bản cuối: không có cảnh báo, chú thích giữ nguyên.
6. **[TB] 05-3:32-35 — Đoạn "Lưu ý về §2 của snapshot".** Đoạn này đưa ký hiệu § đứng riêng ("Bảng §2", "Các số ở §2",
   "nằm ở §10") và việc quản lý nguồn số ("nguồn số duy nhất của mục 5.3") vào thân báo cáo. Build giữ nguyên các ký
   hiệu này trong bản Word và báo cảnh báo ở cả ba dòng.
   → Bản cuối: 5.3.1 giải thích vì sao bỏ ngưỡng 0,054 của §2: hai chi phí giữ chỗ `COST_FP` = 50 USD và `COST_FN` =
   500 USD làm chính sách liên hệ 785 trong 1.057 khách (74,3%), lift 1,327. Mọi thẻ § nằm trong ngoặc một dòng; không
   còn § đứng riêng.
7. **[TB] 05-3:104-106 — "Giá của ngân sách" chỉ so với ngưỡng tối ưu.** Đoạn này chỉ so top-k 20% với ngưỡng tối ưu
   (khoản tiết kiệm 32.289 so với 51.354 USD). Nó bỏ qua việc liên hệ toàn bộ khách còn rẻ hơn top-k 20% ở kịch bản
   Trung bình (chi phí chính sách 31.710 so với 42.980 USD) và Lạc quan (21.140 so với 125.428 USD) (§10). Người đọc dễ
   hiểu k = 20% là lựa chọn tiết kiệm, trong khi nó là giả định về ngân sách.
   → Bản cuối: 5.3.6 đưa thang chi phí của kịch bản Trung bình (không liên hệ ai 75.269, top-k 20% 42.980, liên hệ toàn
   bộ 31.710, ngưỡng tối ưu 23.915 USD), so thêm kịch bản Lạc quan, nêu chỉ ở kịch bản Thận trọng top-k 20% mới rẻ hơn
   liên hệ toàn bộ (35.344 so với 52.850 USD), và ghi k = 20% là giả định về ngân sách một đợt, không phải kết quả tối ưu
   chi phí.
8. **[TB] 05-3:139-140 — "Thứ tự giữa hai chính sách không đổi".** Trong mục độ nhạy theo seed, câu này đọc như thứ tự
   giữ ở mọi seed. `results/policy/seed_sensitivity.csv` chỉ lưu trung bình và độ lệch chuẩn theo kịch bản, nên chỉ so
   được giá trị trung bình.
   → Bản cuối: chỉ so trung bình: khoản tiết kiệm mô phỏng trung bình của top-k 20% bằng 83,1%, 63,8% và 54,2% khoản
   tiết kiệm trung bình của ngưỡng tối ưu ở ba kịch bản.
9. **[Thấp] 05-3:120-122 — "Ngưỡng 0,5 cũng không có ý nghĩa kinh doanh riêng".** Câu này trái quy tắc $c/m$ của mục
   4.4.4: với xác suất đã hiệu chỉnh, 0,5 là ngưỡng tối ưu khi $m/c$ = 2.
   → Bản cuối: "Với xác suất đã hiệu chỉnh, ngưỡng 0,5 chỉ tối ưu khi $m/c$ = 2 (dòng đầu của Bảng 5.9)". F1 bị loại
   làm tiêu chí vì coi FP và FN nặng như nhau, trong khi bỏ sót một khách rời thiệt gấp 8,96 lần một ưu đãi.
10. **[Thấp] 05-3:98-99 — "tăng đều theo k".** Khoản tiết kiệm tăng theo k, nhưng mỗi phần ngân sách thêm kém hiệu quả
    dần: tỉ lệ khách rời trong phần liên hệ thêm giảm từ 53,7% (k từ 10% lên 20%) xuống 40,4% (k từ 20% lên 30%)
    (`results/policy/topk.csv`).
    → Bản cuối: 5.3.3 phân tích biên: 121 khách liên hệ thêm có 65 khách rời, rồi 114 khách thêm có 46 khách rời; khoản
    tiết kiệm vẫn tăng vì 0,404 còn cao hơn $c/m$ của cả ba kịch bản (cao nhất 0,279).
11. **[Thấp] 05-3:133-135, 141 — Độ lệch chuẩn của tỉ lệ.** "40,8% ± 4,4%" và "dao động ± 6,7%" không rõ là phần trăm
    tương đối hay điểm phần trăm; đây là điểm phần trăm.
    → Bản cuối: Bảng 5.11 ghi đơn vị "(%)" ở tiêu đề cột; phần chữ viết "4,4–6,7 điểm phần trăm".
12. **[Thấp] 05-3:126 — Cách lặp 10 seed chưa rõ.** Câu "lặp lại phân tích trên 10 lần chia" không nói siêu tham số giữ
    như khi tinh chỉnh trên seed 42, RF và bước hiệu chỉnh được huấn luyện lại trên tập train của từng lần chia, và $m$
    được tính lại từ tập train đó (`fit_deployed_rf` và `resolve_scenarios` trong `analyse_seed`).
    → Bản cuối: 5.3.4 nêu đủ ba điểm, dẫn 10 seed của mục 4.1.2 và `src/policy_analysis.py`.
13. **[Thấp] 05-3:11-12 — Thuật ngữ.** Thân bài dùng "calibrate", "deploy", "precision", "recall" thay cho thuật ngữ đã
    thống nhất. Cụm "mô hình được deploy" còn ngụ ý demo đã chạy công khai, trong khi theo D5 demo chưa được đưa lên
    Hugging Face Spaces.
    → Bản cuối: sau lần đầu chỉ dùng tiếng Việt (hiệu chỉnh xác suất, độ chuẩn xác, độ phủ); mô hình được gọi là "RF mà
    demo dùng (chương 6)".
14. **[Thấp] 05-3:167-170 — Mốc cắt của demo.** Hai mốc chỉ có ba chữ số (0,535; 0,246), mốc 0,246 dẫn nguồn
    `results/policy/api_policy.json` "không có trong snapshot", và mục không nói API đọc mốc từ đâu. API đọc bản chép
    của file này, với 0,5352 và 0,2458.
    → Bản cuối: 5.3.6 ghi 0,5352 và 0,2458, làm tròn thành 0,535 và 0,246 trong mục; nêu `src/policy_analysis.py` ghi
    `results/policy/api_policy.json` và file này được chép sang `models/policy.json` cho API; chỉ mức Cao được liên hệ.
15. **[Thấp] 05-3:3-6 — Header.** Header là ghi chú bản nháp: có chữ "Bản nháp", ký hiệu "§ = mục trong snapshot", số
    bảng tạm và việc đánh số lại khi ráp; không theo mẫu "> Phụ trách: … · Số liệu: …".
    → Bản cuối: dòng 3 là "> Phụ trách: Nguyễn Nhật Linh · Số liệu: reports/results_snapshot.md tại tag
    v1.0-results."; regex `LEFTOVER` không còn bắt dấu nào trong file.

## Mục 4.4 — `04-4-danh-gia-nguong.md` (18 vấn đề)

1. **[TB] 04-4:56 — Ngưỡng theo chi phí được trình bày như chính sách cuối cùng.** Câu "Nhóm chọn ngưỡng làm nhỏ nhất
   **chi phí chính sách**" trái D4: demo dùng top-k với k = 20% (mốc cắt 0,5352 và 0,2458, `models/policy.json`), còn
   ngưỡng theo chi phí chỉ để so sánh. Dòng 94 lại ghi demo dùng k = 20%, nên hai chỗ trong cùng mục mâu thuẫn. Cùng điểm
   với ý 1 (mục 4.1) và ý 5 (mục 5.2) trong review chéo trước.
   → Bản cuối: 4.4.4 mô tả `find_cost_optimal_threshold` như một hàm và cách tính `action` theo D3, rồi kết bằng "Theo
   quyết định D4, ngưỡng tối ưu theo chi phí chỉ là phương án so sánh; demo dùng chính sách top-k (mục 4.4.5)". Dòng chi
   phí chính sách của Bảng 4.9 có vai trò "So sánh ngưỡng theo chi phí với chính sách top-k". 4.4.5 nêu D4, k = 20% và
   chỉ mức Cao được liên hệ.
2. **[TB] 04-4:94-96 — "nhiều hơn 30% khách" quá rộng.** "Với các kịch bản chi phí ở trên" gồm cả phần quét $m/c$
   (dòng 76). Ở $m/c$ = 2 và 3, ngưỡng tối ưu chỉ liên hệ 20,3% và 29,4% khách của tập test (§10). Nhận định chỉ đúng với
   ba kịch bản D3 (41,3–95,0%).
   → Bản cuối: 4.4.5 viết "ở cả ba kịch bản, ngưỡng tối ưu theo chi phí liên hệ 41,3–95,0% khách của tập test (§10),
   vượt mọi mức k đã xét" (tỉ lệ liên hệ cao nhất của top-k là 31,9%) và dẫn sang mục 5.3.3.
3. **[TB] 04-4:51-52 — "Calibration ... giữ thứ hạng".** Câu này chỉ đúng với phương án triển khai `ensemble=False`
   (một rừng, một hàm sigmoid). Với `ensemble=True`, AP trên test đổi từ 0,665 thành 0,663 (sigmoid) và 0,661 (isotonic)
   (§8). Cùng điểm với ý 5 (mục 4.2) trong review chéo trước.
   → Bản cuối: 4.4.3 ghi mô hình triển khai hiệu chỉnh bằng Platt scaling với `ensemble=False`, tức một rừng và một hàm
   sigmoid đồng biến (mục 4.2.6), nên ROC-AUC 0,851 và AP 0,665 giữ nguyên (§1, §8).
4. **[TB] 04-4:1-97 — Thiếu phương pháp kiểm định thống kê.** Bản nháp 5.1, 5.2 và 5.4 trên `main` dùng kiểm định t lấy
   mẫu lại có hiệu chỉnh Nadeau–Bengio, Wilcoxon, McNemar chính xác và hiệu chỉnh Holm (§7), nhưng không mục nào của
   chương 4 trình bày các kiểm định này, công thức hay lý do chọn.
   → Bản cuối: mục 4.4.6 có Bảng 4.11 và công thức t có hiệu chỉnh với $n_{test}/n_{train}$ (IBM 1.057/4.929 ≈ 0,214,
   sai số chuẩn lớn gấp khoảng 1,77 lần; khớp `stability_runs.csv`), công thức Holm, phạm vi của từng kiểm định (AP và
   ROC-AUC so sánh mô hình; F1 và McNemar so sánh điểm vận hành) và độ lạc quan do tinh chỉnh trên seed 42. Mục 5.1 dẫn
   sang 4.4.6.
5. **[TB] 04-4:11-23 — Ngưỡng 0,5 không cùng nghĩa với mọi mô hình.** Mục thiếu cảnh báo rằng ngưỡng 0,5 là điểm vận
   hành khác nhau giữa các mô hình. RF và DT dùng trọng số lớp, không hiệu chỉnh (xác suất trung bình 0,386 và 0,415 so
   với tỉ lệ churn 0,265, §8); LogReg và hai SVM qua Platt scaling; KNN không có cả hai. §7 ghi F1 và McNemar "compare
   operating points, not models". Thiếu câu này, các so sánh F1 ở 5.1 và 5.4 dễ được đọc như so sánh mô hình.
   → Bản cuối: đoạn cuối 4.4.1 nêu ba nhóm và kết luận Precision, Recall, F1 ở ngưỡng 0,5 so sánh điểm vận hành, không
   so sánh chất lượng mô hình. 4.4.6 nhắc lại cho F1 và McNemar, và ghi RF trong 10 lần chia là rừng chưa hiệu chỉnh.
6. **[TB] 04-4:23, 38 — Số liệu chung ngoặc với thẻ nguồn.** "(F1 = 0; §1)" và "(0,265 trên IBM; §1)" nằm trên một
   dòng, nên regex `SOURCE_TAG` của `build_report.py` xóa cả ngoặc: bản Word mất "F1 = 0" và mốc 0,265 (đã chạy thử
   `clean_chapter` trên bản nháp).
   → Bản cuối: mỗi thẻ § có ngoặc riêng, ví dụ "dù F1 bằng 0 (§1)" và "(mục 4.2.5) (§6)". Chạy thử trên bản cuối: chỉ
   thẻ nguồn bị bỏ, không có cảnh báo, không còn § đứng riêng.
7. **[TB] 04-4:1-97 — Không có trích dẫn.** Bản nháp không trích nguồn nào và thiếu mục "## Nguồn trích dẫn của mục",
   dù có nhiều định nghĩa và nhận định cần nguồn: ROC-AUC là xác suất xếp đúng một cặp chọn ngẫu nhiên (Fawcett 2006),
   mốc AP bằng tỉ lệ lớp dương (Saito và Rehmsmeier 2015), Brier (1950), ECE (Naeini 2015), ngưỡng $c/m$ (Elkan 2001),
   lift của nhóm 10% đầu (Lemmens và Croux 2006).
   → Bản cuối: 14 khóa IEEE dạng `[@key]`, mỗi khóa có mục tham khảo đầy đủ kèm URL ở "Nguồn trích dẫn của mục"; khóa
   dùng trong bài trùng đúng khóa liệt kê.
8. **[Thấp] 04-4:3-5 — Header.** Header có "Bản nháp — Nhật Linh" và ký hiệu "§ = mục trong snapshot", không theo mẫu
   "> Phụ trách: … · Số liệu: …".
   → Bản cuối: dòng 3 là "> Phụ trách: Nguyễn Nhật Linh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.".
9. **[Thấp] 04-4:38-39 — "AP cho thấy còn nhiều chỗ cải thiện mà ROC-AUC che đi".** Câu này so độ lớn của hai độ đo có
   mốc ngẫu nhiên khác nhau (0,5 và 0,265), nên không có căn cứ. Trên IBM, AP của LogReg (0,672) còn cao hơn RF (0,665)
   (§1), nên "chỗ cải thiện" không riêng gì RF.
   → Bản cuối: bỏ câu này. 4.4.2 nêu mốc ngẫu nhiên của AP trên cả ba bộ dữ liệu và ghi AP chỉ so được khi tính đến mốc
   đó.
10. **[Thấp] 04-4:56 — "Ngưỡng 0,5 không có ý nghĩa kinh doanh".** Nhận định không có căn cứ: với xác suất đã hiệu chỉnh
    và chi phí `action`, ngưỡng lý thuyết là $c/m$ (dòng 71), nên 0,5 là ngưỡng tối ưu khi $m/c$ = 2.
    → Bản cuối: 4.4.4, ngay sau lập luận của Elkan: "Ngưỡng mặc định 0,5 chỉ tối ưu khi thiệt hại bỏ sót gấp đôi chi phí
    ưu đãi ($m/c$ = 2)".
11. **[Thấp] 04-4:84-86 — "liên hệ đúng k% khách".** Cụm này mâu thuẫn với câu sau trong cùng đoạn ("trên tập test tỉ
    lệ liên hệ chỉ xấp xỉ k%"). "Đúng k%" chỉ đúng trên validation, do cách đặt mốc cắt.
    → Bản cuối: 4.4.5 ghi mốc cắt là phân vị $1-k$ trên validation, nên tỉ lệ liên hệ trên test chỉ xấp xỉ k: 4,4%,
    9,6%, 21,1% và 31,9% (§10).
12. **[Thấp] 04-4:90 — Công thức lift@k.** Mẫu số "tỉ lệ khách rời" không nói của tập nào, và mục không tách hai cách
    tính trong code: `lift_at_fraction` (`src/evaluate.py`) lấy đúng $\lceil k \cdot n \rceil$ khách; `evaluate_policy`
    (`src/policy_analysis.py`), nguồn của §10, dùng mốc cắt từ validation nên nhóm được liên hệ không đúng bằng k%.
    → Bản cuối: 4.4.5 định nghĩa lift là Precision của nhóm được liên hệ chia cho tỉ lệ churn của tập được đánh giá,
    nêu cả hai hàm và ghi 5.3 dùng `evaluate_policy`.
13. **[Thấp] 04-4:48-49 — Mô tả ECE chưa đủ.** Phần chữ gọi ECE là "độ lệch trung bình" mà không nói đây là trung bình
    có trọng số theo số khách của từng khoảng (trọng số $|B_b|/n$ chỉ có trong công thức). Mục không nêu biên các khoảng
    (khoảng cuối [0,9; 1] đóng, theo `np.digitize`), việc bỏ qua khoảng rỗng, việc ECE đổi theo cách chia khoảng, và
    việc mô hình gán cho mọi khách đúng tỉ lệ churn $\pi$ có ECE bằng 0, nên ECE phải đọc cùng Brier và AP. Cách viết
    "[0, 1]" dễ đọc nhầm khi dùng dấu phẩy thập phân.
    → Bản cuối: 4.4.3 nêu đủ các điểm trên, khớp `expected_calibration_error` trong `src/evaluate.py`, và viết [0; 1],
    [0; 0,1), …, [0,9; 1].
14. **[Thấp] 04-4:49-51 — Brier không có số, độ lệch xác suất không có nguyên nhân.** Brier được định nghĩa nhưng không
    có giá trị nào. Độ lệch 0,386 so với 0,265 được nêu mà không nói do đâu.
    → Bản cuối: 4.4.3 báo Brier 0,152 → 0,135 (§8) và bằng chứng từ A2: bỏ trọng số lớp làm ECE trung bình qua 5 seed
    giảm từ 0,118 xuống 0,027 (§6, mục 4.2.5).
15. **[Thấp] 04-4:59, 67, 74-77 — Giả định chi phí chưa đủ chi tiết.** Mục không nói ngưỡng 0,054 ở §1 và §2 đến từ hai
    chi phí giữ chỗ `COST_FP` = 50 và `COST_FN` = 500 theo cách `classification` (`src/config.py`). CLV chỉ có công thức
    với chữ viết tắt "cước tháng TB", không có giá trị cước tháng trung bình của khách rời (khoảng 74,67 USD) và không nói
    số này chỉ tính trên tập train để tránh rò rỉ dữ liệu. Không có bảng $c$, $r$, số tháng, $m$, $m/c$ của ba kịch bản,
    dù 5.3 cần dẫn tới.
    → Bản cuối: 4.4.4 nêu `COST_FP` và `COST_FN`, ghi ngưỡng 0,054 (§2) chỉ có giá trị minh họa (mục 5.3.1), nêu cước
    tháng trung bình khoảng 74,67 USD tính trên tập train bằng `resolve_scenarios`. Bảng 4.10 liệt kê ba kịch bản và phần
    quét $m/c$ kèm $c/m$ (§10); 5.3 dẫn "Bảng 4.10".
16. **[Thấp] 04-4:21-23, 28, 49, 67 — Thuật ngữ.** "Precision", "recall", "accuracy" xuất hiện lần đầu không kèm thuật
    ngữ tiếng Việt (độ chuẩn xác, độ phủ, độ chính xác). "calibrate" được dùng như động từ tiếng Việt. "PR-AUC, tính bằng
    average precision" thay cho thuật ngữ của dàn ý "diện tích dưới đường PR (Average Precision, AP)". "cước tháng TB" là
    chữ viết tắt trong công thức.
    → Bản cuối: thuật ngữ theo dàn ý §3 và `GLOSSARY.md`: độ chính xác (Accuracy), độ chuẩn xác (Precision), độ phủ
    (Recall), hiệu chỉnh xác suất (calibration), AP là diện tích dưới đường PR (Average Precision, PR-AUC), sai số hiệu
    chỉnh kỳ vọng (ECE), giá trị còn lại của khách (remaining customer value); công thức CLV không còn chữ viết tắt.
17. **[Thấp] 04-4:38 — Chỉ có mốc AP của IBM.** Mục 5.4 so AP trên Iranian và Orange nên cần mốc 0,157 và 0,144 (AP của
    Dummy, §5).
    → Bản cuối: 4.4.2 nêu cả ba mốc, ghi chúng bằng tỉ lệ churn của tập test và bằng AP của Dummy (§5), và ghi AP giữa
    các bộ dữ liệu chỉ so được khi tính đến mốc này.
18. **[Thấp] 04-4:1 — Tiêu đề.** "Độ đo đánh giá và chọn ngưỡng quyết định" khác dàn ý ("Độ đo đánh giá, calibration,
    ngưỡng theo chi phí") và bỏ phần hiệu chỉnh xác suất mà mục có viết.
    → Bản cuối: "4.4. Độ đo đánh giá, hiệu chỉnh xác suất và ngưỡng theo chi phí".

## Mục 7.2 — `07-2-han-che.md` (13 vấn đề)

1. **[Cao] 07-2:6-8 — Mục 7.2.1 chỉ là dòng giữ chỗ.** Mục chỉ có "_(Chờ …)_". Regex `LEFTOVER` của `build_report.py`
   chỉ bắt "[chờ", nên dòng này lọt nguyên vào bản Word mà không có cảnh báo. Mục thiếu toàn bộ hạn chế về dữ liệu mà
   chương 2, 3 và các mục 4.1, 5.2, 5.4 dẫn sang 7.2: dữ liệu công khai, cũ, IBM là công ty hư cấu; nguồn gốc Orange chưa
   rõ (mục 3.1); không có mốc thời gian, và `Complains`, `Status`, `Customer Value` của Iranian có thể rò rỉ theo thời
   gian (`Status` và `Complains` thuộc top 5 của cả ba cách đo, §9, nên AP 0,912 có thể lạc quan); 300 dòng trùng và
   14 nhóm nhãn mâu thuẫn (64 dòng) ở Iranian.
   → Bản cuối: 7.2.1 có bốn ý, số liệu khớp §3, §9 và `data/raw/` (300 dòng trùng; 14 nhóm, 64 dòng, 2,0%). Ý về thời
   gian thêm việc nhãn là trạng thái ở cuối tháng thứ 12, việc chưa thử bỏ ba cột, và khả năng dữ liệu Iranian đã được
   dùng từ năm 2014 (`[@keramati2014improved]`); dẫn mục 3.1, 3.5.2, 3.5.3.
2. **[Cao] 07-2:10-46 — Thiếu hạn chế về trọng số lớp cố định.** Review chéo 5.2 (ý 8) đề nghị đưa ý này vào 7.2. RF
   dùng `class_weight="balanced_subsample"` cố định, không tinh chỉnh. Theo A2, trên Iranian bỏ trọng số lớp làm AP tăng
   từ 0,882 lên 0,925 trên test và từ 0,928 lên 0,947 trên validation (§6), nên các so sánh RF với KNN và `SVM_RBF` trên
   Iranian có thể bất lợi cho RF.
   → Bản cuối: 7.2.2 có ý "Trọng số lớp cố định, không tinh chỉnh": AP cao hơn ở cả 5 seed trên cả hai tập
   (`results/ablation/ablation_runs.csv`); Orange 0,816 so với 0,829; DT, LogReg và hai SVM cũng dùng `balanced` cố
   định; A2 chỉ có 5 seed và không có kiểm định.
3. **[TB] 07-2:10-46 — Thiếu hạn chế về SMOTE.** Review chéo 5.2 (ý 16) nêu SMOTE trong A2 chạy sau bước tiền xử lý
   (`src/ablation.py:95-100`), nên nội suy các cột 0/1 của one-hot thành giá trị lẻ; SMOTE-NC chưa được thử. Kết luận
   "SMOTE không giúp RF" vì vậy chỉ đúng với cách cài này.
   → Bản cuối: 7.2.2 có ý "SMOTE chưa được cài cho biến phân loại", nêu cả các cột mã hóa bằng số nguyên của Iranian,
   trích `[@chawla2002smote]`.
4. **[TB] 07-2:10-46 — Thiếu hạn chế của thiết kế đánh giá.** (1) Siêu tham số được tinh chỉnh một lần trên seed 42 rồi
   dùng lại cho 10 lần chia (§7); AP cross-validation dùng lại các fold đã chọn tham số nên lạc quan (§9); chưa có
   cross-validation lồng nhau. (2) Tập test của Iranian và Orange nhỏ (452 và 500 khách, 71 và 72 khách rời); độ lệch
   chuẩn độ phủ của RF qua 10 lần chia là 0,051 và 0,047, so với 0,023 của IBM (§7). (3) p lớn không chứng minh hai mô
   hình ngang nhau. (4) Holm chỉ hiệu chỉnh trong từng bộ dữ liệu (§7). Mục 5.2 và 5.4 dẫn sang 7.2 cho các ý này.
   → Bản cuối: 7.2.2 có ý "Siêu tham số chỉ được tinh chỉnh một lần" (`[@cawley2010overfitting]`) và ý "Tập test nhỏ,
   kiểm định kém nhạy" (seed 42; KNN 0,927 so với RF 0,912, p Holm 0,244; phạm vi của Holm; `[@nadeau2003inference]`).
5. **[TB] 07-2:27-32 — Thiếu hạn chế của demo.** Demo chưa được đưa lên Hugging Face Spaces (D5) nên chưa có URL công
   khai; không giám sát, không huấn luyện lại; `top_factors` của API là độ quan trọng MDI chung, giống nhau cho mọi khách,
   còn SHAP của từng khách chưa nối vào API; hai mốc cắt lấy từ validation nên mức Cao chiếm 21,1% khách của tập test
   thay vì 20% (§10). Chương 6 dẫn sang 7.2 cho các ý này.
   → Bản cuối: 7.2.4 có ý "Demo chưa triển khai công khai, chưa có giám sát và huấn luyện lại", dẫn mục 6.5 và 6.6; mốc
   cắt 0,535 và 0,246 khớp `models/policy.json`.
6. **[TB] 07-2:31-32 — Sai chiều với ECE.** Câu "theo dõi AP và ECE theo từng tháng và huấn luyện lại khi chúng giảm"
   sai với ECE: ECE càng thấp càng tốt, nên phải huấn luyện lại khi ECE tăng. AP cũng chỉ đo được khi đã biết khách nào
   rời.
   → Bản cuối: bỏ câu này; 7.2 chỉ nêu hạn chế (không giám sát, không huấn luyện lại, không kiểm tra theo thời gian).
   Hướng giám sát nằm ở 7.1.3: theo dõi AP và ECE "khi đã biết khách nào rời", huấn luyện lại "khi chúng xấu đi".
7. **[TB] 07-2:3-4 — Header.** Header có chữ "Bản nháp", ký hiệu "§ = mục trong snapshot" và ghi việc phân công giữa
   các thành viên; không theo mẫu "> Phụ trách: … · Số liệu: …".
   → Bản cuối: dòng 3 là "> Phụ trách: Nguyễn Nhật Linh · Số liệu: reports/results_snapshot.md tại tag v1.0-results.";
   regex `LEFTOVER` không còn bắt dấu nào trong file.
8. **[Thấp] 07-2:1 — Tiêu đề.** "7.2. Hạn chế" khác dàn ý ("Hạn chế của nghiên cứu" trong `00-outline.md` và
   `PLAN.md`).
   → Bản cuối: "# 7.2. Hạn chế của nghiên cứu".
9. **[Thấp] 07-2:12-46 — Không có trích dẫn.** Bản nháp không trích nguồn nào và thiếu mục "## Nguồn trích dẫn của mục",
   dù có các nhận định cần nguồn: khách rủi ro cao khác khách nhạy với ưu đãi, SHAP không phải nhân quả, trôi khái niệm
   (concept drift), tiêu chí công bằng.
   → Bản cuối: trích `[@ascarza2018retention]`, `[@dillon2021causal]`, `[@gama2014drift]`, `[@hardt2016equality]`,
   `[@cawley2010overfitting]`, `[@nadeau2003inference]`, `[@chawla2002smote]` và năm nguồn về dữ liệu, tổng 12 khóa;
   khóa dùng trong bài trùng đúng khóa liệt kê.
10. **[Thấp] 07-2:34-39 — Mục công bằng không có số liệu.** Mục không có số: độ phủ 0,560 so với 0,502; nhóm cao tuổi
    chỉ có 169 khách, trong đó 75 khách rời; một seed, không có khoảng tin cậy (§10). Mục dùng "precision và recall"
    thay cho độ chuẩn xác và độ phủ, và không nêu mô hình dùng chính `gender` và `SeniorCitizen` làm đầu vào
    (`models/metadata.json`).
    → Bản cuối: ý "Kiểm tra công bằng còn hẹp" có đủ số (§10), cờ dưới 50 khách rời, tiêu chí cơ hội ngang nhau (equal
    opportunity) và việc mô hình dùng hai thuộc tính này (mục 5.3.5).
11. **[Thấp] 07-2:41-46 — Mục chi phí không có số liệu.** Mục không có số: ngưỡng tối ưu đi từ 0,242 đến 0,034 giữa ba
    kịch bản, khoản tiết kiệm mô phỏng từ 19.369 đến 230.817 USD (§10). Mục bỏ sót hai giả định: ngân sách liên hệ 20%,
    và thiệt hại bỏ sót như nhau cho mọi khách.
    → Bản cuối: ý "Chi phí là giả định" có số liệu của §10, nêu hai giả định này (mục 5.3.1) và giữ ý quét tỉ lệ từ 2
    đến 20 của bản nháp.
12. **[Thấp] 07-2:24-25 — Đề xuất rút từ SHAP chưa nối với demo.** Câu "đề xuất kinh doanh rút từ SHAP là giả thuyết"
    đúng nhưng chưa nối tới trường hợp của đề tài: khi `Contract` nằm trong các yếu tố chính, demo gợi ý hợp đồng dài hạn
    ("offer a longer-term contract with discount" trong `api/predict.py` trên `main`), chính là loại đề xuất này.
    → Bản cuối: ý "Độ quan trọng đặc trưng không phải nguyên nhân" nêu gợi ý "ưu đãi khi chuyển sang hợp đồng 1 hoặc 2
    năm" của demo (mục 6.4) là giả thuyết cần kiểm chứng.
13. **[Thấp] 07-2:10-46 — Thiếu hai ý về phạm vi.** Quyết định D1 và D3 chưa được kiểm chứng từ bên ngoài. Các phân
    tích sâu (hiệu chỉnh ở §8, chi phí và chính sách ở §10, công bằng, demo) chỉ làm trên IBM, trong khi Iranian là bộ có
    các cột gần mô tả đề tài nhất (khiếu nại, tần suất sử dụng, thời gian đăng ký, mức phí, gói cước; chương 1). Mục 5.3
    dẫn sang 7.2 cho ý này.
    → Bản cuối: ý cuối của 7.2.4 nêu cả hai điều, kèm các cột `Complains`, `Frequency of use`, `Subscription Length`,
    `Charge Amount`, `Tariff Plan`.
