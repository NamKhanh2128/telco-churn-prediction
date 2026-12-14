# Review chéo mục 4.1, 4.2, 5.2 (Nam Khánh) — người review: Nhật Linh

Đối chiếu với `reports/results_snapshot.md` (tag `v1.0-results`, lượt chạy tại `90dd7dc`), `models/tuned_params.json`
và code trong `src/`. Quy ước theo `docs/report/00-outline.md` §3 và `GLOSSARY.md`. Quyết định: D1 = IBM là
dataset chính; D4 = top-k, k = 20%.

Mức độ: **[Cao]** sai số liệu/kết luận, phải sửa trước khi ráp; **[TB]** sai quy trình, quy ước hoặc nhận định quá
mạnh; **[Thấp]** câu chữ, trích nguồn, trình bày.

Kiểm tra review trước:
- 05-2 vẫn ghi commit `89fa839`: **đúng** (05-2:3-4). `89fa839` là commit tài liệu, không phải lượt chạy.
- 05-2 ghi "p-value chưa hiệu chỉnh" trong khi §7 đã có Holm: **đúng** (05-2:36-37).
- 05-2 dùng dấu chấm thập phân: **đúng**. 04-1 và 04-2 cũng vậy. Không file nào dùng dấu phẩy.

Phần số liệu khớp snapshot: tham số tune (5.2.1, 4.2.5), bảng OOB/CV/test (5.2.4), A1, bảng A2 (5.2.7), bảng
calibration (5.2.8), AP chia theo nhóm/theo dòng (4.1.2), số liệu calibration ở 4.1.4. Lỗi nằm ở các mục dưới.

---

## Mục 5.2 — `05-2-phan-tich-rf-ablation.md` (19 mục)

1. **[Cao] 05-2:21, 25-32, 125-126 — So với sai đối thủ.** Văn bản nói đối thủ mạnh nhất "hiện là Logistic
   Regression". §7 (đối thủ có AP trung bình cao nhất) cho kết quả khác: IBM là LogReg, Orange là DecisionTree
   (AP 0,760), Iranian là **KNN (AP 0,927, cao hơn RF 0,912)**. So với đối thủ mạnh nhất thì "RF vượt trội cả về AP
   và ROC-AUC" là sai:
   - Orange, so với DT: AP 0,835/0,760, p Holm 0,015. ROC-AUC 0,909/0,884, **p Holm 0,572**, không có ý nghĩa.
   - Iranian, so với KNN: AP 0,912/0,927, p Holm 0,244. ROC-AUC p Holm 0,101. So với SVM_RBF: AP 0,913, p Holm 0,975.
   - Câu "DT, KNN, SVM sẽ được bổ sung ở mục 5.1" đã lỗi thời: §7 đã có đủ 5 mô hình này.

   **Đề xuất:** làm lại bảng theo đối thủ mạnh nhất của từng dataset, kèm cột p Holm. Viết lại kết luận: RF hơn hẳn
   mô hình tuyến tính trên Orange và Iranian. Trên Iranian, RF ngang KNN và SVM_RBF. Trên Orange, RF hơn DT về AP
   nhưng ROC-AUC không khác biệt có ý nghĩa. Mục 5.2.9 ý 1 sửa theo.
2. **[Cao] 05-2:36-37 (và 31-32) — Holm.** Câu "Các p-value chưa hiệu chỉnh cho việc so sánh nhiều lần" sai với §7.
   Bảng "RandomForest vs every other model" và bảng kiểm định đều có cột `p Holm`. McNemar "p = 0.002" (05-2:31) là
   p chưa hiệu chỉnh (0,00159); p Holm là 0,00476. Chữ "kiểm định đã hiệu chỉnh" ở dòng 32 và 126 không rõ là
   Nadeau–Bengio hay Holm. **Đề xuất:** xóa câu ở dòng 36-37. Báo p Holm, ví dụ "McNemar, p Holm = 0,005". Gọi đúng
   tên: "kiểm định t hiệu chỉnh Nadeau–Bengio, p đã hiệu chỉnh Holm".
3. **[TB] 05-2:3-4 — Header lỗi thời.** Header vẫn ghi `89fa839` và "sẽ cập nhật theo tag `v1.0-results`". Snapshot
   chạy tại `90dd7dc` (snapshot dòng 6), tag đã có. **Đề xuất:** ghi như 04-4:3-4: "tag `v1.0-results`, lượt chạy
   tại commit `90dd7dc`".
4. **[TB] 05-2:29 — Sai số Iranian/LogReg.** Văn bản ghi AP "0.768 ± 0.029". §7 ghi 0,7686 ± 0,0284, tức
   **0,769 ± 0,028**. Có thể số này còn từ lượt chạy cũ. Mục này sẽ bị thay khi sửa mục 1, nhưng cần soát lại cả bảng.
5. **[TB] 05-2:31, 102, 131-132 — Trái D4.** Văn bản nói "Ngưỡng cuối cùng được chọn theo chi phí". D4 chốt chính
   sách top-k với k = 20% (04-4:94). Ngưỡng theo chi phí chỉ là phương án so sánh (§10). Ý 5 ở 5.2.9 ghi
   "calibration là bắt buộc trước khi chọn ngưỡng theo chi phí". Với top-k, sigmoid đơn điệu (`ensemble=False`)
   không đổi danh sách khách được liên hệ. **Đề xuất:** viết "chính sách cuối cùng là top-k, k = 20% (D4, mục 4.4.5).
   Calibration cần để xác suất hiển thị và chi phí chính sách có nghĩa."
6. **[TB] 05-2:123-127 — Trên IBM, RF không hơn LogReg.** IBM là dataset chính (D1). Tóm tắt mở đầu bằng Orange và
   Iranian. Trên IBM, RF không hơn LogReg ở bất kỳ độ đo xác suất nào: AP 0,666/0,668 (§7), ECE 0,029/0,016 và AP
   validation 0,628/0,639 (§8). **Đề xuất:** ý đầu tiên nói thẳng điều này. Nêu lý do vẫn deploy RF (giải thích
   SHAP, ổn định trên 3 dataset; mục 4.2.7). Để lý do này cho người đọc tự đoán thì hội đồng sẽ hỏi.
7. **[TB] 05-2:102 — Kết luận A2 quá mạnh.** Văn bản viết "thấp hơn" và "giảm AP trên cả ba dataset". Kết quả chỉ có
   5 seed và chưa kiểm định. Nhiều chênh lệch nhỏ hơn độ lệch chuẩn (§6):
   - Orange, class_weight so với không xử lý: 0,816 ± 0,042 so với 0,829 ± 0,044.
   - IBM, SMOTE so với không xử lý: 0,662 ± 0,013 so với 0,677 ± 0,013.

   Chỉ Iranian chênh rõ (0,882 so với 0,925). **Đề xuất:** viết "không làm AP tăng. Chênh lệch rõ chỉ ở Iranian.
   Các chênh lệch khác nằm trong độ dao động giữa các seed."
8. **[TB] 05-2:104-105 — Đề xuất còn treo.** Ghi chú "chờ nhóm quyết định trước 06/12" đã quá hạn: số liệu đã đóng
   băng ở tag. Kết quả A2 lại liên quan trực tiếp mục 1. Bỏ `class_weight`, AP của RF trên Iranian là 0,925 (§6,
   5 seed), ngang KNN. **Đề xuất:** bỏ khung "chờ quyết định". Chuyển thành hạn chế ở mục 7.2: "`class_weight` cố
   định, không tune; A2 cho thấy trên Iranian bỏ nó tăng AP". Báo Nhật Linh để thêm vào 07-2.
9. **[TB] 05-2:121 — Chỉ trích một phần ECE validation.** Văn bản dẫn ECE validation khi nó có lợi cho sigmoid so với
   isotonic (0,031 so với 0,024). Văn bản bỏ qua việc phương án 5 rừng có ECE validation **thấp hơn** phương án 1 rừng
   (0,015 so với 0,024, theo `results/calibration/calibration_comparison.csv` và output notebook 02). ECE validation
   cũng không có trong §8. **Đề xuất:** hoặc báo đủ ECE validation của mọi phương án, hoặc bỏ hẳn và chỉ dùng AP và
   Brier validation như §8. Câu chốt: "5 rừng nhỉnh hơn về ECE nhưng nặng gấp 4,4 lần".
10. **[TB] Toàn file — Dấu thập phân.** File dùng dấu chấm (52 dòng có số dạng `x.y`). Outline §3 yêu cầu dấu phẩy,
    3 chữ số. Vi phạm thêm:
    - Điểm RF ở 5.2.6 (05-2:74-76) có 2 chữ số. Nên ghi 0,942 / 0,092 / 0,935 (output notebook 02, ô 9).
    - Cột AP và Brier validation (05-2:113-121) có 4 chữ số. Nếu cần 4 chữ số để thấy chênh lệch thì chú thích lý do
      dưới bảng.
11. **[Thấp] 05-2:20-37 — Trùng với 5.1.** Bảng độ ổn định 10 seed kèm kiểm định là B5.2 của mục 5.1 (Thùy Linh,
    outline dòng 41). **Đề xuất:** 5.2.2 chỉ giữ dòng RF so với đối thủ mạnh nhất và dẫn chiếu Bảng 5.2.
12. **[Thấp] 05-2:121 — Con số "91 MB" không có trong snapshot.** Số này chỉ có ở `plans/namkhanh.md:109`. Snapshot
    §8 chỉ có 16,9 MB và 73,9 MB. **Đề xuất:** xóa câu, hoặc ghi rõ "bản deploy cũ, ngoài snapshot".
13. **[Thấp] 05-2:43-45, 62, 63, 74-76 — Số liệu không có trong snapshot.** Gồm điểm validation curve, `Customer
    Value` −0,014, `State` permutation 0,001 và điểm RF của các ca TP/FN/FP. Số của IBM khớp output notebook 02 (ô 3
    và 9). Điểm độ sâu 8 của Iranian và Orange (0,860; 0,808) và các giá trị permutation không kiểm được, vì
    `results/` không có trong git. **Đề xuất:** dẫn `results/rf_analysis/*.csv`, hoặc đưa vào danh sách số liệu lệch
    gửi ngày 18/12.
14. **[Thấp] 05-2:63 — Orange, "Customer service calls đứng đầu".** Theo §9, biến này đứng đầu theo permutation và
    SHAP. Đứng đầu theo MDI là `Total day charge`. **Đề xuất:** ghi "đứng đầu theo permutation và SHAP".
15. **[Thấp] 05-2:107 — A3.** A3 chỉ chạy trên RF (`src/ablation.py:66-72`), nên chưa "xác nhận" được gì cho cây
    quyết định. Recall Iranian đổi từ 0,808 thành 0,822 (§6), lớn hơn mức 0,0012 mà văn bản nêu. "Sai số làm tròn" mới
    là giả thuyết. **Đề xuất:** viết "Random Forest". Viết "chênh lệch có thể do sai số làm tròn".
16. **[Thấp] 05-2:102 — Rò rỉ và SMOTE.** Văn bản nói SMOTE thêm "rủi ro rò rỉ". Điều này trái 04-1:82-83: SMOTE
    nằm trong imblearn Pipeline nên không rò rỉ. Ngược lại, có một điểm chưa nêu: SMOTE chạy sau OneHotEncoder
    (`src/ablation.py:95-100`), nên nó nội suy cột dummy thành giá trị lẻ. Đây có thể là một phần lý do AP giảm.
    **Đề xuất:** bỏ chữ "rò rỉ". Thêm một câu về hạn chế này (SMOTENC là cách đúng cho biến phân loại).
17. **[Thấp] 05-2:80-82 — Chi phí và thuật ngữ.** Câu "gửi ưu đãi rẻ hơn nhiều so với mất khách" dựa trên giả định chi
    phí chưa được kiểm chứng (§10). **Đề xuất:** thêm "theo giả định chi phí ở mục 5.3". Thuật ngữ: bảng outline dùng
    "khách hàng rời mạng", còn file dùng "rời đi" hoặc "rời bỏ" (05-2:61, 74-76, 80). Lần đầu viết Recall, Accuracy,
    ECE nên kèm tiếng Việt: độ phủ, độ chính xác, sai số hiệu chỉnh kỳ vọng.
18. **[Thấp] 05-2:9, 25, 41, 49, 59, 70, 90, 111, 113 — Chú thích.** Không bảng nào có "Bảng 5.x" ở trên. Không hình
    nào có "Hình 5.x" ở dưới. Chú thích chưa ghi tập dữ liệu và ngưỡng, ví dụ bảng 5.2.7: "tập test, ngưỡng 0,5, 5 seed".
    H4.2 (validation curve) và H4.3 (reliability) theo outline thuộc 4.2 nhưng đang nằm ở 5.2. Cần thống nhất với
    Hải Anh.
19. **[Thấp] 05-2:22, 63 — Trích dẫn.** File dùng kiểu tác giả–năm ("Nadeau và Bengio (2003)", "Strobl et al.,
    2007"). Outline §3 yêu cầu IEEE [n]. Nadeau–Bengio, Holm (1979) và Strobl chưa có trong `references.md` (TODO ở
    references.md dòng 25).

## Mục 4.1 — `04-1-tien-xu-ly.md` (12 mục)

1. **[TB] 04-1:24, 84 — Vai trò tập validation.** Văn bản chỉ ghi "Chọn ngưỡng quyết định theo chi phí". Thực tế
   validation còn dùng để chọn ngưỡng cắt top-k (k = 20%, D4, cutoff 0,535; §10), chọn phương án calibration
   (`Val AP` và `Val Brier`, §8) và đọc ablation (`Val AP`, §6). Dòng 84 "ngưỡng cuối cùng được chọn theo chi phí"
   trái D4. **Đề xuất:** viết đủ ba vai trò. Chính sách cuối cùng là top-k 20%.
2. **[TB] 04-1:40, 81, 96-97 — Dấu thập phân.** Các số "0.910 ± 0.022", "14.5–26.5%", "0.6275" cần đổi thành
   0,910 ± 0,022; 14,5–26,5%; 0,6275. Nếu giữ 4 chữ số (0,6275/0,6281) thì ghi lý do.
3. **[Thấp] 04-1:3-4 — Header lỗi thời.** Câu "sẽ cập nhật theo tag `v1.0-results`" cần sửa: tag đã có. Mọi số của
   4.1 đã khớp tag. **Đề xuất:** ghi "tag `v1.0-results`, lượt chạy `90dd7dc`".
4. **[Thấp] 04-1:92-93 — "Tune một lần" chưa chính xác.** IBM được tune hai lần với cùng lưới, CV và seed:
   - `src/train.py:124-146` tự chạy RandomizedSearchCV. Model deploy `rf_best.joblib` dùng kết quả này
     (`train.py:339-344, 387`), không đọc `tuned_params.json`.
   - `src/compare_datasets.py:555-581` tune lại và ghi `tuned_params.json`.

   Kết quả trùng nhau (dòng RF ở §1 = §5), nhưng mô tả "mọi phân tích dùng lại bộ tham số này" chưa đúng cho model
   deploy. **Đề xuất:** thêm một câu ghi chú.
5. **[Thấp] 04-1:15-17 — Câu chữ về Pipeline và tập test.** Tuning (`RandomizedSearchCV`, compare_datasets.py:564) và
   calibration của RF (`CalibratedClassifierCV`, compare_datasets.py:546-552) **bọc quanh** pipeline, không nằm
   trong pipeline. Câu "Tập test chỉ dùng một lần" sai: test được chấm trong §1, §3, §5–§10. **Đề xuất:** viết
   "bọc quanh pipeline" và "test không dùng cho bất kỳ lựa chọn nào".
6. **[Thấp] 04-1:55 — Sơ đồ calibration.** Với LogReg và SVM, `CalibratedClassifierCV` là bước classifier bên trong
   pipeline (compare_datasets.py:462, 476, 481). Với RF, nó bọc cả pipeline (compare_datasets.py:546). Sơ đồ nên
   tách hai trường hợp.
7. **[Thấp] 04-1:81 — Trọng số lớp.** Câu "xử lý bằng trọng số lớp" không đúng cho mọi mô hình. KNN không có
   `class_weight` (config.py:107-110). RF dùng `balanced_subsample`, các mô hình còn lại dùng `balanced`.
   **Đề xuất:** ghi rõ từng mô hình.
8. **[Thấp] 04-1:78 — Phạm vi A3.** Câu "ablation A3 xác nhận" áp cho cả "Cây quyết định và Random Forest", nhưng A3
   chỉ chạy RF (ablation.py:66-72). **Đề xuất:** sửa thành "A3 xác nhận với RF".
9. **[Thấp] 04-1:108 — Thiếu bước.** Danh sách bước reproduce thiếu `src.policy_analysis` trước bước xuất snapshot
   (reproduce.py:64-66, 129). §10 của snapshot do bước này sinh ra.
10. **[Thấp] 04-1:111-113 — Thiếu bằng chứng.** Câu "hai lần chạy benchmark Iranian ... trùng nhau" không có số trong
    snapshot hay log. **Đề xuất:** dẫn thư mục hoặc log, hoặc bỏ câu.
11. **[Thấp] 04-1:29-31 — Nguồn số liệu audit.** Các số 300, 162, 476, 314, 14 không có trong snapshot. Chúng khớp
    `docs/brief_giang_vien.md:10` và `mustdo.md:44`. **Đề xuất:** dẫn chương 3 (Bảng 3.1, Quỳnh Anh) để không lệch
    giữa hai chương.
12. **[Thấp] 04-1:21, 46-56, 60, 89, 102 — Chú thích, thuật ngữ, trích dẫn.**
    - Bảng chưa có "Bảng 4.x". Sơ đồ chưa có "Hình 4.1" (H4.1 trong outline).
    - Lần đầu viết "average precision (AP)" nên theo bảng thuật ngữ: "diện tích dưới đường PR (Average Precision,
      AP)".
    - SMOTE thiếu trích dẫn Chawla et al. (2002).

## Mục 4.2 — `04-2-random-forest.md` (9 mục)

1. **[TB] 04-2:15-19, 45-47, 78, 101-110 — Trích dẫn.** File dùng kiểu tác giả–năm và một danh sách tài liệu riêng.
   Outline §3 yêu cầu IEEE [n]. `references.md` đã có Breiman 2001 [2] và Platt [5]. **Đề xuất:** đổi sang [n]. Gửi
   Thùy Linh các tài liệu Breiman 1996, Ho 1998, Lundberg 2017/2020, Niculescu-Mizil 2005, Strobl 2007. Công thức
   phương sai ở dòng 28 cần nguồn (Hastie et al., ESL, §15.2).
2. **[Thấp] 04-2:36, 73-76 — Dấu thập phân.** Sửa "36.8%" thành 36,8%; "0.386" thành 0,386; "0.265" thành 0,265;
   "0.3" thành 0,3.
3. **[Thấp] 04-2:73-74 — Bằng chứng cho "nguyên nhân chính".** §8 chỉ cho thấy xác suất trung bình bị lệch. Bằng
   chứng `class_weight` là nguyên nhân nằm ở §6 (A2): ECE 0,118 khi có `class_weight`, 0,027 khi không. **Đề xuất:**
   dẫn §6.
4. **[Thấp] 04-2:86 — Lặp với 4.4.** Brier và ECE xuất hiện trước khi được định nghĩa (định nghĩa ở 04-4:41-52). Bộ
   số 0,386/0,265/0,121 lặp ở ba nơi: 04-2:73, 04-4:49-51, 05-2:121. **Đề xuất:** 4.2 chỉ nêu cơ chế, dẫn "định
   nghĩa ở mục 4.4.3, số liệu ở mục 5.2.8".
5. **[Thấp] 04-2:85 — Thứ hạng sau calibration.** Thứ hạng chỉ giữ nguyên với `ensemble=False`. Với `ensemble=True`,
   AP đổi từ 0,665 thành 0,663 (§8). **Đề xuất:** thêm "với `ensemble=False`".
6. **[Thấp] 04-2:65-67 — Thiếu tham số.** Kết quả tune bỏ sót `min_samples_split` (IBM 5, Iranian 2, Orange 5) và
   `min_samples_leaf` của Iranian (1) và Orange (2). Bảng 5.2.1 cũng thiếu `min_samples_split`.
7. **[Thấp] 04-2:46-47 — Thiếu chi tiết cách đo.** Permutation chỉ xáo các cột gốc, nên không đo đặc trưng tạo thêm
   (rf_analysis.py:170-174). SHAP tính trên mẫu 300 dòng của tập test (rf_analysis.py:176). Nên ghi vào bảng để 5.2.5
   không gây khó hiểu.
8. **[Thấp] 04-2:92 — Nhận định chưa chính xác.** Câu "xử lý tốt hỗn hợp biến số và biến phân loại" không đúng với
   scikit-learn: RF vẫn cần one-hot (preprocessing.py:146-149). **Đề xuất:** nói giảm, hoặc ghi "sau khi mã hóa
   one-hot".
9. **[Thấp] 04-2:15, 43, 54, 86 — Thuật ngữ và chú thích.**
    - Lần đầu viết "rừng ngẫu nhiên (Random Forest, RF)" và "sai số hiệu chỉnh kỳ vọng (ECE)".
    - Bảng chưa có "Bảng 4.x".
    - Outline đặt H4.2 và H4.3 ở 4.2, nhưng 4.2 không có hình nào.

## Ghi chú liên mục (không tính vào số mục ở trên)

- **04-3:60 (Thùy Linh):** văn bản ghi Platt của SVM dùng `cv=5`. Trên Iranian, bước này dùng `DuplicateGroupKFold`
  (compare_datasets.py:426-433), đúng như 04-1:36-37 mô tả. Hai mục đang mâu thuẫn. Cần báo Thùy Linh sửa 04-3.
- 04-4 (của tôi) và 04-1, 04-2 thống nhất về việc tune trên train, chọn trên validation và calibration giữ thứ hạng.
  Mâu thuẫn duy nhất là "ngưỡng cuối cùng theo chi phí" so với D4 (mục 5.2 ý 5, mục 4.1 ý 1).
