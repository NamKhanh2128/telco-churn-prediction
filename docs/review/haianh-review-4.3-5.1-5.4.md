# Review chéo mục 4.3, 5.1, 5.4 (Thùy Linh) — người review: Hải Anh

Nguồn đối chiếu: `reports/results_snapshot.md` và `models/tuned_params.json` tại tag `v1.0-results`;
code `src/config.py`, `src/compare_datasets.py` tại cùng tag; `docs/report/00-outline.md`, `GLOSSARY.md`,
`04-1`, `04-2`, `05-2` trên `main`. Số dòng theo file trên nhánh `origin/thuylinh/model-comparison`.

**Kết quả kiểm số:** mọi số trong Bảng 4.1, 5.1, 5.2, 5.5 và trong phần thảo luận đều khớp snapshot
(làm tròn 3 chữ số). Các lỗi nằm ở **hình**, **một cấu hình sai** và **cách diễn giải**.

Mức độ: [Cao] phải sửa trước khi ráp · [TB] nên sửa · [Thấp] trình bày.

---

## Mục 5.4 — `05-4-ba-dataset.md` (14 vấn đề)

1. **[Cao] :36–37, Hình 5.3 lệch số so với Bảng 5.5.**
   `figures/models/heatmap_f1_roc_auc.png` được sinh ở commit `ce94380` (27/11), trước lần chạy chốt `90dd7dc` 56 commit.
   Số in trên hình khác §5: F1 của RF là 0.636 / 0.703 / 0.894 (đúng: 0,633 / 0,694 / 0,870);
   ROC-AUC của RF trên Orange 0.902 (đúng 0,906), Iranian 0.986 (đúng 0,987); ROC-AUC Iranian của DT 0.964 (đúng 0,963), của SVM_RBF 0.988 (đúng 0,989).
   Hình còn dùng dấu chấm thập phân.
   → Chạy lại notebook `03_model_comparison.ipynb` từ `results/` của tag, hoặc dùng hình của dàn ý H5.3
   (`figures/dataset_runs/dataset_comparison_metrics.png`). Hình 5.4 (`stability_f1_3datasets.png`) sinh cùng lúc, cũng cần vẽ lại.
2. **[Cao] :68, kết luận chọn RF đi ngược D1.** IBM là bộ chính (D1), nhưng trên IBM RF **không** hơn LogReg/SVM_Linear:
   AP 0,666 so với 0,668 / 0,667, p Holm = 1,000 (§7). LogReg còn nhẹ hơn nhiều (< 0,1 MB so với 17,0 MB, §8).
   Câu "khẳng định hoàn toàn cơ sở chọn RF" quá mạnh. Câu này cũng mâu thuẫn với `05-2:127` và `04-2:97–99`.
   → Viết lại: "Trên IBM (bộ chính), RF ngang mô hình tuyến tính về khả năng xếp hạng. RF được chọn vì là mô hình duy nhất không thua có ý nghĩa thống kê đối thủ nào về AP trên cả 3 bộ (§7), và giải thích được bằng SHAP." (Đã kiểm: SVM_RBF thua trên Orange, KNN thua trên IBM và Orange, LogReg/SVM_Linear thua trên Orange và Iranian, DT thua trên cả 3.)
3. **[Cao] :50, "Random Forest vượt trội toàn diện" trên Orange.** Về ROC-AUC, RF không khác biệt có ý nghĩa với DT (p Holm = 0,572) và SVM_RBF (p Holm = 0,572) (§7).
   → Chỉ nói "AP cao hơn có ý nghĩa thống kê so với cả 5 đối thủ". Bỏ "toàn diện".
4. **[TB] :52, giải thích KNN trên Orange sai.** "19 chiều" là số cột gốc (§3). Sau one-hot (`State` có 51 giá trị) số chiều lớn hơn nhiều.
   F1 0,100 là do KNN gần như không dự đoán churn ở ngưỡng 0,5: Precision 1,000, Recall 0,053 (§7). KNN không có `class_weight` (4.3:70), k = 51, tỉ lệ churn 14,5%.
   Khả năng xếp hạng không tệ: AP 0,696.
   → Nói đây là hiệu ứng điểm vận hành ở ngưỡng 0,5, không phải "nhiễu khoảng cách".
5. **[TB] :53, "dẫn đầu ổn định nhất".** Trên Orange, độ lệch chuẩn của RF không nhỏ nhất: F1 0,037 (DT 0,028; KNN 0,035), AP 0,047 (DT 0,043; SVM_RBF 0,039) (§7).
   → Bỏ "ổn định nhất". Đổi "vượt trội có ý nghĩa" thành "cao hơn có ý nghĩa thống kê".
6. **[TB] :65, "độ ổn định ... luôn thấp hơn RF" sai trên Orange.** AP std của DT 0,043 < RF 0,047 (§7).
   → Chỉ giữ ý AP thấp hơn 0,05–0,08 (phần này đúng: 0,052 / 0,075 / 0,058; p Holm ≤ 0,015).
7. **[TB] :66–67, nhận định không có số liệu.** KNN "rất yếu trên IBM": AP của KNN 0,636 còn cao hơn DT 0,614 (§7).
   "Chậm khi dự đoán" (KNN) và "huấn luyện chậm" (SVM_RBF): snapshot không đo thời gian.
   → Bỏ, hoặc đo thời gian rồi dẫn nguồn.
8. **[TB] :11 và :13, nói "7 mô hình" nhưng Bảng 5.5 chỉ có 6** (thiếu Dummy).
   → Thêm 3 dòng Dummy từ §5, hoặc viết "6 mô hình và mô hình cơ sở Dummy".
9. **[TB] :11, chưa nêu D1.** → Thêm một câu: IBM là bộ dữ liệu chính, Orange và Iranian là benchmark phụ để kiểm tra khả năng tổng quát hóa.
10. **[Thấp] :64, "thất bại trên ... Iranian" quá mạnh.** LogReg trên Iranian có ROC-AUC 0,938 (§7).
    → "kém rõ rệt (AP 0,769 so với 0,912)".
11. **[Thấp] :46, :47, :55, tiêu đề và giải thích chưa khớp số liệu.**
    :46 ghi "ngang ngửa mô hình cây", nhưng DT thua rõ (p Holm < 0,001) → sửa thành "ngang RF".
    :55 ghi "các mô hình phi tuyến đều rất cao", nhưng DT cũng phi tuyến mà đứng sau → nêu tên RF, SVM RBF, KNN.
    :47 ghi "không gian tuyến tính khá tách biệt" là suy đoán; ROC-AUC ≈ 0,85 chưa thể gọi là "tách biệt".
12. **[Thấp] :56, đặc trưng Iranian chưa khớp §9.** `Charge Amount` không nằm trong top-5 của cách đo nào. `Status` đứng đầu theo MDI và SHAP, còn `Complains` đứng đầu theo permutation.
    → Lấy danh sách đặc trưng từ §9.
13. **[Thấp] :57.** Nên ghi thêm rằng KNN có AP trung bình cao nhất trên Iranian (0,927 so với 0,912 của RF). Đọc "đồng hạng" như hiện tại dễ hiểu là RF dẫn đầu.
14. **[Thấp] :36–40, đánh số hình lệch dàn ý.** Hình 5.4 chưa có trong danh sách hình. Hình 5.3 dùng file khác với H5.3 của dàn ý. → Báo Hải Anh cập nhật mục 2 của dàn ý.

## Mục 5.1 — `05-1-so-sanh-mo-hinh.md` (13 vấn đề)

1. **[Cao] :50, Hình 5.1 lệch số so với §7.** `stability_4metrics_ibm.png` cũng sinh ở `ce94380`. Các cột RF khác §7:
   Accuracy 0.769 (đúng 0,770), Precision 0.548 (đúng 0,550), Recall 0.733 (đúng 0,732), F1 0.627 (đúng 0,628). Hình dùng dấu chấm thập phân.
   → Vẽ lại từ kết quả của tag.
2. **[Cao] :67, "Sự khác biệt F1 ở ngưỡng 0,5 (p < 0,001)" không có trong snapshot.**
   §7 chỉ kiểm định F1 giữa RF và LogReg: p = 0,000465, **p Holm = 0,002**. Không có kiểm định F1 so với SVM_Linear hay SVM_RBF.
   → "F1 của RF cao hơn LogReg (0,628 so với 0,578; kiểm định t hiệu chỉnh, p Holm = 0,002)".
3. **[Cao] :84, giải thích vì sao nhóm hơn Chen et al. không có căn cứ.**
   Bỏ `TotalCharges` gần như không đổi kết quả: giữ cột này thì AP của RF là 0,668 so với 0,665, F1 0,631 so với 0,633 (§3, §5).
   Chống rò rỉ dữ liệu thường làm điểm **thấp đi**, không cao lên. Hai bên cũng dùng tập test khác nhau.
   Ngoài ra, F1 của Chen (MLP 0,823 / 0,821, Accuracy gần bằng F1) có thể là F1 weighted, không phải F1 lớp churn.
   → Kiểm tra lại định nghĩa F1 trong bài [9]. Nếu là F1 weighted/macro thì so với cột F1 macro ở §1 (RF 0,731; LogReg 0,734; DT 0,727) hoặc bỏ cột F1.
   Viết lại thành "số liệu tham khảo, không so sánh trực tiếp được" và bỏ câu "nhờ ...".
4. **[TB] :78, bảng so sánh với Chen chưa có số và chú thích.** Dàn ý §3 yêu cầu mỗi bảng có chú thích ở trên, ghi rõ tập dữ liệu và ngưỡng.
   → "Bảng 5.x. ... (nhóm: tập test, seed 42, ngưỡng 0,5; Chen et al.: số liệu theo bài báo [9])".
5. **[TB] :66, "vượt trội có ý nghĩa thống kê" quá mạnh, và câu chưa nói hết.**
   Chênh lệch AP chỉ là 0,052 (so với DT) và 0,030 (so với KNN). Câu có nhắc ROC-AUC nhưng chỉ dẫn p-value của AP.
   → "AP cao hơn có ý nghĩa thống kê (p Holm < 0,001 so với DT; 0,002 so với KNN). ROC-AUC cũng vậy (p Holm 0,005 và 0,014)."
   Thêm một câu: Holm chỉ hiệu chỉnh giữa các đối thủ trong một bộ dữ liệu, không hiệu chỉnh giữa các bộ dữ liệu hay các độ đo (§7).
6. **[TB] :67, "ngang nhau" suy ra từ p = 1,000.** Không bác bỏ được giả thuyết không có nghĩa là hai mô hình tương đương; với 10 seed, sức mạnh kiểm định thấp.
   → "không khác biệt có ý nghĩa thống kê". Ghi thêm: AP trung bình của LogReg còn nhỉnh hơn (0,668 so với 0,666).
7. **[TB] :63, giải thích KNN không khớp số liệu.** AP của KNN (0,636) cao hơn DT (0,614) (§7), nên về xếp hạng KNN không phải mô hình yếu nhất.
   F1 thấp ở ngưỡng 0,5 khớp với việc KNN không có `class_weight`, nên Recall chỉ 0,508 (§7).
   → Bỏ lập luận "lời nguyền số chiều", hoặc ghi rõ đó là giả thuyết.
8. **[TB] :70, nhận định về thời gian không có trong snapshot.** §8 chỉ có dung lượng, không có thời gian huấn luyện.
   Đoạn này cũng bỏ sót RF, mô hình lớn nhất (17,0 MB; nén 6,7 MB), và SVM RBF (3,3 MB). SVM_Linear cũng < 0,1 MB.
   → Chỉ dùng dung lượng từ §8; viết "< 0,1 MB" thay cho "~0,0 MB" (như `05-2:119`). Nếu muốn nói thời gian thì phải đo.
9. **[Thấp] :13, mô tả chia theo nhóm trên Iranian chưa khớp 4.1.** Nhóm được tạo theo vector đặc trưng: 162 nhóm, 314 bản lặp, chứ không chỉ "300 dòng trùng". Tỉ lệ thực tế ≈ 71/14/14 (`04-1:29–34`).
   Cả mục 5.1.1 lặp lại `04-1:12–27` và `04-1:88–93`. → Rút còn 3–4 dòng và dẫn sang mục 4.1.
10. **[Thấp] :19, mô tả kiểm định chưa chính xác.** Wilcoxon chạy trên 10 seed; chỉ McNemar dùng seed 42. Cả hai chỉ so với đối thủ mạnh nhất (§7, dòng chú thích bảng kiểm định).
    Nadeau & Bengio (2003) chưa có trong `references.md`. → Sửa câu và thêm tài liệu.
11. **[Thấp] :4, mã commit.** Tag `v1.0-results` trỏ tới `9c8aa0d`; `90dd7dc` là commit dùng để chạy. → "chạy tại `90dd7dc`, đóng băng ở tag `v1.0-results`".
12. **[Thấp] :51, Hình 5.1 trùng mã H5.1 của dàn ý** (H5.1 là hình độ quan trọng ở mục 5.2). → Báo Hải Anh đánh lại số hình chương 5.
13. **[Thấp] Thuật ngữ.** Lần đầu dùng phải viết tiếng Việt kèm tiếng Anh theo bảng ở dàn ý §3: "độ chuẩn xác (Precision)", "độ phủ (Recall)". Hiện bản nháp chỉ dùng tiếng Anh.

## Mục 4.3 — `04-3-dt-knn-svm.md` (8 vấn đề)

1. **[Cao] :71, `SVM_Linear` không tune `loss`.** Vì `CALIBRATE_PROBABILITIES = True`, `MODEL_PARAM_GRIDS` chỉ tune `C` (`src/compare_datasets.py:129–138`). `tuned_params.json` cũng chỉ có `C`.
   → Xóa "`loss` (`hinge`, `squared_hinge`)" và ghi "chỉ tune `C`, `loss` để mặc định `squared_hinge`".
2. **[TB] :74–81, Bảng 4.1 thiếu LogReg.** LogReg ngang RF trên IBM (D1), nhưng tham số của nó chưa xuất hiện ở mục nào trong báo cáo.
   → Thêm dòng LogReg: `C` = 5,0 (IBM) / 0,1 (Orange) / 10,0 (Iranian), `class_weight="balanced"` + Platt. Thêm LogReg vào bảng cấu hình ở :67.
3. **[TB] :74, chú thích Bảng 4.1 thiếu chi tiết giao thức.** → Ghi thêm: tối đa 30 tổ hợp, trên tập train của seed 42; Iranian dùng `StratifiedGroupKFold` (`tuned_params.json`, khóa `provenance`).
4. **[TB] :40, nhận định quá rộng.** Câu "làm KNN dễ yếu thế hơn mô hình tuyến tính và mô hình cây" không đúng với DT: trên IBM, AP của KNN 0,636 > DT 0,614 (§7).
   → Bỏ "và mô hình cây", hoặc ghi rõ đó là giả thuyết.
5. **[TB] :61, Platt `cv=5` chưa đúng cho Iranian.** Trên Iranian, các fold của Platt chia theo nhóm (`DuplicateGroupKFold`, `compare_datasets.py:426–433`; `04-1:35–37`). → Thêm một vế câu.
6. **[Thấp] :67 và :74, đánh số bảng.** Bảng cấu hình (:67) chưa có số và chú thích. "Bảng 4.1" đặt trong mục 4.3 sẽ trùng số khi mục 4.1 và 4.2 đánh số bảng của họ.
   → Thống nhất số bảng chương 4 với Nam Khánh và Hải Anh.
7. **[Thấp] :13, :32, :47, :61, trích dẫn chưa theo IEEE.** Đang viết kiểu tác giả–năm (Breiman et al., 1984), trong khi `references.md` đã có [1], [3], [4], [5]. → Đổi sang số trong ngoặc vuông.
8. **[Thấp] Thuật ngữ, định dạng và nội dung trùng mục khác.**
   :60–61 dùng "hiệu chuẩn"; dàn ý quy định "hiệu chỉnh xác suất (calibration)".
   :13 dùng cả "hỗn tạp" và "bất thuần" cho impurity → chọn một từ.
   :24 viết "`0.5`" → đổi thành 0,5.
   Lặp nội dung: :15 (Gini) lặp `04-2:7–13`; :25 (không chuẩn hóa cho cây) lặp `04-1:77–79`; :61 (Platt) lặp `04-2:78–85`.
   → Dẫn sang các mục đó thay vì viết lại.

---

## Ngoài phạm vi (báo cho người viết khác, không phải lỗi của Thùy Linh)

- `05-2:3` vẫn ghi commit `89fa839`. `05-2:36` ghi "p-value chưa hiệu chỉnh", trong khi §7 của tag đã có Holm. `05-2` còn dùng dấu chấm thập phân. → Nam Khánh cập nhật.
- ECE của LogReg (0,0155 ở §1) được làm tròn khác nhau: 5.1 ghi 0,016, `05-2:119` ghi 0.015. → Chốt một cách làm tròn.
