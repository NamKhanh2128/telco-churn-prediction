# PLAN TỔNG — Dự đoán khả năng khách hàng rời bỏ dịch vụ viễn thông

> **Đề tài:** Xây dựng mô hình học máy dự đoán khả năng khách hàng rời bỏ dịch vụ viễn thông
> dựa trên thông tin và hành vi sử dụng dịch vụ (thời gian đăng ký, tần suất sử dụng, mức phí,
> khiếu nại, gói cước). **Random Forest là phương pháp chính**, so sánh với **Decision Tree, KNN
> và SVM**. Đánh giá bằng **Accuracy, Precision, Recall, F1-score**.
>
> Cập nhật: 05/12/2026 · Nhóm trưởng, điều phối: Nguyễn Đức Nam Khánh (kiêm mô hình chính & thí nghiệm)

---

## 1. Thành viên, vai trò và branch

**Nguyên tắc:** mỗi thành viên đều tự viết code (module, test hoặc notebook) cho mảng của mình
và tự trình bày phần đó khi bảo vệ.

Mỗi người làm **chỉ trên branch của mình**, mở Pull Request (PR) vào `main` khi xong từng phần.
Plan chi tiết của từng người nằm ở file `plans/<tên>.md`; cả 5 plan đã có trên `main`.

| Thành viên | Vai trò | Branch | Plan chi tiết |
|---|---|---|---|
| **Nguyễn Đức Nam Khánh** (trưởng nhóm) | Điều phối; Random Forest (mô hình chính) và các thí nghiệm AI: khung benchmark, ablation, độ ổn định, calibration, giải thích mô hình; tái lập kết quả | `namkhanh/rf-main-model` | `plans/namkhanh.md` |
| **Lê Hải Anh** | Hệ thống: môi trường, CI, API, giao diện, deploy; ráp báo cáo, slide và câu hỏi bảo vệ | `haianh/system-deploy` | `plans/haianh.md` |
| **Quách Nguyễn Quỳnh Anh** | Dữ liệu: script tải & kiểm tra dữ liệu, EDA, nguồn gốc dữ liệu; tổng quan tài liệu | `quynhanh/data-eda` | `plans/quynhanh.md` |
| **Mai Thùy Linh** | Các mô hình so sánh DT/KNN/SVM: siêu tham số, kiểm thử, phân tích và trình bày kết quả; xin ý kiến giảng viên (D1–D6) | `thuylinh/model-comparison` | `plans/thuylinh.md` |
| **Nguyễn Nhật Linh** | Đánh giá & kinh doanh: code phân tích ngưỡng/chi phí, chính sách quyết định, kiểm tra công bằng | `nhatlinh/evaluation-business` | `plans/nhatlinh.md` |

Xem plan của mình: mở `plans/<tên>.md` trên `main` (Nhật Linh có thêm `plans/nhatlinh-chi-tiet.md`).

---

## 2. Hiện trạng (05/12/2026)

Bốn branch đã merge vào `main` ngày 04/12: PR #7 (kết quả D1–D6), PR #8 (Nhật Linh), branch của
Thùy Linh và branch của Hải Anh. Số liệu đã đóng băng ở tag **`v1.0-results`**; "§N" dưới đây là
mục N của [`reports/results_snapshot.md`](reports/results_snapshot.md).

- **Dữ liệu (D1).** IBM Telco là dataset chính (7.043 khách, tỉ lệ rời bỏ 26,5%). Orange Telecom
  (3.333 dòng, 14,5%) và Iranian Churn (3.150 dòng, 15,7%) là benchmark phụ, chạy độc lập (§3).
  `python -m src.download_data` tải Iranian, Orange và kiểm tra SHA-256 cả 3 file (IBM tải tay từ
  Kaggle). EDA: `notebooks/01a–01c`; từ điển dữ liệu: `docs/data_dictionary.md`; nguồn gốc, giấy
  phép và audit dữ liệu: chương 3.
- **Giao thức (D2).** Chia 70/15/15 phân tầng (IBM, seed 42: 4.929 / 1.057 / 1.057); Iranian chia
  theo nhóm dòng trùng đặc trưng (group-aware); tinh chỉnh bằng CV 5 fold theo AP; ngưỡng và mốc cắt
  chỉ chọn trên validation. Feature engineering, imputation và scaling nằm **trong** pipeline
  (`src/preprocessing.py`).
- **Mô hình.** 7 mô hình (Dummy, LogReg, DecisionTree, RandomForest, KNN, SVM_Linear, SVM_RBF); mọi
  mô hình trừ Dummy có tinh chỉnh trên cả 3 dataset (`src/compare_datasets.py`, §5); tham số tốt nhất ở
  `models/tuned_params.json`. Model triển khai: RF đã tinh chỉnh + Platt (sigmoid, cv=5,
  `ensemble=False`), 16,9 MB, nén còn 6,6 MB (§8).
- **Thí nghiệm.** Độ ổn định 10 lần chia × 6 mô hình × 3 dataset, kiểm định t có hiệu chỉnh
  Nadeau–Bengio và hiệu chỉnh Holm (§7); ablation A1 (§3), A2–A3 (§6), A4 (§10); calibration (§8);
  OOB, CV, test và 3 cách đo độ quan trọng đặc trưng (§9); chi phí, top-k, độ nhạy theo tỉ lệ chi phí
  và theo seed, kiểm tra công bằng (`src/policy_analysis.py`, §10).
- **Số liệu.** `python -m src.reproduce` (chế độ final) chạy trên commit `90dd7dc` với cây sạch, xong
  ngày 02/12; snapshot, tham số và hình được commit ở `9c8aa0d` và gắn tag `v1.0-results`. **Mọi con
  số trong báo cáo lấy từ snapshot của tag này.**
- **Demo.** FastAPI + giao diện web (`api/`, `frontend/`) áp chính sách D4 đọc từ
  `models/policy.json`: mức Cao (p ≥ 0,5352) "Nên liên hệ", là mức duy nhất có `contact = true`;
  Trung bình (0,2458 ≤ p < 0,5352) "Theo dõi"; Thấp "Không cần liên hệ". Khách mẫu:
  `/?sample=high`, `/?sample=low` (`api/samples.py`). Chạy local bằng `uvicorn` hoặc
  `docker compose up --build`. **Chưa deploy** lên Hugging Face Spaces (D5), chưa có URL công khai.
- **Kiểm thử.** 123 test (`python -m pytest -q`); test cần CSV hoặc model tự skip khi thiếu file;
  CI chạy test cho mọi PR (`.github/workflows/ci.yml`).
- **Báo cáo (D6).** Bản cuối chương 1–7, tóm tắt và danh mục viết tắt nằm trong `docs/report/`
  (chương 6 có ảnh chụp giao diện chạy cục bộ, Hình 6.2 và 6.3). `python docs/report/build_report.py` ráp thành
  `docs/bao-cao/Bao_cao_cuoi_ki_Nhom3_IT3190.docx` (thêm `--pdf` để xuất `.pdf`; bản 05/12 dài 145 trang), trích dẫn IEEE
  từ `references.bib` + `ieee.csl`. Review chéo trong `docs/review/`: 4.3, 5.1, 5.4 (Hải Anh);
  4.1, 4.2, 5.2 (Nhật Linh); 4.4, 5.3, 7.2 (Nam Khánh).
- **Còn mở:** deploy công khai; ghép slide và kiểm lại số trên bản slide cuối; tái lập trên máy sạch với tag;
  review chéo chương 1–3, 6, 7.1;
  câu trả lời bảo vệ của Quỳnh Anh; 2 buổi tổng duyệt (mục 8 và `mustdo.md`).

### Phát hiện quan trọng (kết quả tại tag `v1.0-results`)

1. **Trên IBM, RF không thắng rõ ràng.** Qua 10 lần chia, AP của RF là 0,666 ± 0,020, của LogReg
   0,668 ± 0,015 và của SVM_Linear 0,667 ± 0,016; ROC-AUC của RF 0,845, của LogReg 0,846. Khác biệt
   với LogReg, SVM_Linear và SVM_RBF không có ý nghĩa (p Holm ≥ 0,73). RF hơn có ý nghĩa
   DecisionTree (AP 0,613; p Holm < 0,001) và KNN (AP 0,636; p Holm 0,002) (§7). Báo cáo trình bày
   thẳng điều này (mục 5.1, 5.2).
2. **RF dẫn đầu trên Orange và thuộc nhóm đầu trên Iranian.** Trên Orange, AP của RF là
   0,835 ± 0,047, cao nhất, hơn có ý nghĩa DecisionTree (0,760; p Holm 0,015) và SVM_RBF (0,750;
   p Holm 0,011). Trên Iranian, RF đạt 0,912 ± 0,021, không khác có ý nghĩa KNN (0,927 ± 0,017;
   p Holm 0,244) và SVM_RBF (0,913 ± 0,036; p Holm 0,975), có ROC-AUC cao nhất (0,985 ± 0,003) và hơn
   có ý nghĩa DecisionTree, LogReg, SVM_Linear (p Holm < 0,01) (§7, mục 5.4). Lập luận cho RF dựa
   trên các dataset có nhiều biến định lượng này.
3. **Iranian là dataset duy nhất có đúng các đặc trưng đề tài nêu** (khiếu nại `Complains`, tần suất
   sử dụng `Frequency of use`, thời gian đăng ký `Subscription Length`, mức phí `Charge Amount`, gói
   cước `Tariff Plan`). D1 chọn IBM làm dataset chính; Iranian là benchmark phụ với hai rủi ro đã ghi
   trong báo cáo (mục 3.5, 7.2): 300 dòng trùng hoàn toàn và 14 nhóm trùng đặc trưng nhưng khác nhãn;
   `Complains`, `Status` có thể chưa có tại thời điểm dự đoán (chưa xác nhận được với chủ dữ liệu).
   Chia group-aware cho AP của RF 0,910 ± 0,022 qua 10 seed, so với 0,890 ± 0,034 khi chia theo dòng
   (§4); `Status` và `Complains` đứng đầu theo SHAP (§9).
4. **Chi phí FP = $50, FN = $500 chỉ là giả định** và cho ngưỡng 0,054 trên IBM: recall 0,986 nhưng
   precision 0,352 (§1, §2). D3 thay bằng action cost, kịch bản moderate (c = $30, thiệt hại bỏ sót
   m = $268,82); ngưỡng tối ưu khi đó là 0,103 và vẫn phải liên hệ 57,6% khách (§10). D4 chọn top-k
   20% (mốc cắt 0,5352 chọn trên validation): trên test liên hệ 21,1% khách, precision 0,650,
   recall 0,518, lift 2,455; tiết kiệm $32.289 so với không liên hệ ai, ít hơn $51.354 của ngưỡng tối
   ưu nhưng giữ đúng ngân sách liên hệ (§10, mục 5.3). Demo không còn liên hệ khách hợp đồng 2 năm,
   tenure 60 tháng (`tests/test_api.py`).

---

## 3. Các quyết định cần chốt (gate của cả dự án)

Mai Thùy Linh mang bảng này đi gặp giảng viên **trước 29/11**, rồi điền cột "Kết quả" bằng một PR nhỏ vào `main`.

| # | Quyết định | Phương án | Đề xuất bởi | Hạn | Kết quả |
|---|---|---|---|---|---|
| D1 | Dataset chính | IBM Telco (hiện tại) **hoặc** Iranian (khớp mô tả đề tài); 2 dataset còn lại làm benchmark phụ | Hải Anh + Quỳnh Anh | 29/11 | ✅ IBM Telco là dataset chính (theo nhánh Khánh, tag `v1.0-results`, báo cáo tiến độ); Iranian, Orange là benchmark phụ |
| D2 | Giao thức đánh giá | 70/15/15 stratified; Iranian dùng group-aware; tuning 5-fold CV theo AP | Thùy Linh + Nam Khánh | 29/11 | ✅ 70/15/15 stratified; Iranian chia theo nhóm dòng trùng; tuning 5-fold CV theo AP |
| D3 | Chi phí FP/FN và cách tính | classification cost (FP·c_FP + FN·c_FN) **hoặc** action cost (số KH được liên hệ·c_action + FN·c_FN); 2–3 kịch bản có căn cứ | Nhật Linh | 29/11 | ✅ Action cost, kịch bản mặc định "moderate" (c = $30, r = 0.3, 12 tháng), xem `docs/de-xuat-d3-d4.md` |
| D4 | Chính sách quyết định cho demo | ngưỡng tối ưu chi phí / top-k theo ngân sách / 3 mức rủi ro | Nhật Linh + Hải Anh | 04/12 | ✅ Top-k, k = 20%, 3 mức rủi ro theo mốc cắt trên validation, xem `docs/de-xuat-d3-d4.md` |
| D5 | Kênh deploy | Render (Docker) / Hugging Face Spaces (Docker) | Hải Anh | 04/12 | ✅ Hugging Face Spaces (Docker), Hải Anh chốt 01/12 |
| D6 | Định dạng báo cáo nộp | Word / LaTeX (Overleaf) — theo yêu cầu của giảng viên | Hải Anh | 29/11 | ✅ Word, theo mẫu báo cáo tiến độ của giảng viên |

**Nếu D1 = Iranian**, ảnh hưởng: Nam Khánh phân tích RF/SHAP trên Iranian; Hải Anh đổi schema
API/giao diện; Thùy Linh lấy Iranian làm bảng so sánh chính; Quỳnh Anh làm data dictionary cho Iranian.

---

## 4. Lộ trình 4 tuần

> Ngày dưới đây tính từ 24/11/2026. **Nếu hạn nộp khác, Hải Anh dời toàn bộ mốc tương ứng.**

| Tuần | Thời gian | Mốc | Hoàn thành khi |
|---|---|---|---|
| 0 | 24–25/11 | **M0 – Sẵn sàng** | Cả 5 người có quyền push, đủ 3 file dữ liệu (đúng SHA-256), chạy được `python -m src.reproduce --quick`, đã checkout branch của mình |
| 1 | 24/11–29/11 | **M1 – Chốt giao thức** | D1, D2, D3, D6 có kết quả; EDA bản nháp; khung báo cáo (`docs/report/00-outline.md`) |
| 2 | 30/11–06/12 | **M2 – Đóng băng số liệu** | Mọi code thực nghiệm đã merge; Nam Khánh chạy `python -m src.reproduce` trên `main` sạch → tag **`v1.0-results`** |
| 3 | 07/12–13/12 | **M3 – Bản nháp đầy đủ** | Tất cả chương nháp đã merge vào `docs/report/`; có URL demo công khai |
| 4 | 14/12–20/12 | **M4 – Nộp & bảo vệ** | Review chéo xong; báo cáo định dạng cuối; slide; 2 buổi tổng duyệt |

**Quy tắc số liệu:** sau tag `v1.0-results`, báo cáo/slide **chỉ** dùng số trong
`reports/results_snapshot.md` của tag đó. Nếu phải sửa code thí nghiệm sau M2 → chạy lại toàn bộ,
tạo tag `v1.1-results`, cập nhật lại mọi con số.

### Phụ thuộc giữa các thành viên

```
Thùy Linh (D1, D6) ─┬─► Nam Khánh: phân tích RF trên dataset chính
                  ├─► Quỳnh Anh: EDA/data dictionary cho dataset chính
                  ├─► Thùy Linh: bảng so sánh chính trên dataset chính
                  └─► Hải Anh: schema API/giao diện (nếu đổi dataset)
Quỳnh Anh (src/download_data.py, 29/11) ─► cả nhóm: tự tải đúng phiên bản dữ liệu
Nam Khánh (chạy DT/KNN/SVM trên 3 dataset, 01/12) ─► Thùy Linh: chỉnh lưới tham số (04/12), phân tích
Nam Khánh (độ ổn định 10 seed + kiểm định cho cả 6 mô hình) ─► Thùy Linh: viết mục 4.3, 5.1, 5.4
Nhật Linh (D3 → COST_*, src/policy_analysis.py) ─► Nam Khánh: nối vào src/reproduce.py trước tag
Nhật Linh (D4) ─► Hải Anh: chính sách quyết định trong API
Code thí nghiệm merge trước 05/12 ─► Nam Khánh: tag v1.0-results ─┬─► tất cả: số liệu vào báo cáo/slide
                                                                  └─► Hải Anh: deploy model của tag
```

---

## 5. Báo cáo — ai viết phần nào

Viết nháp bằng Markdown trong `docs/report/` (mỗi người **chỉ tạo file của mình** → không xung đột
khi merge). Tuần 4, Hải Anh chuyển sang định dạng nộp (D6).

| Chương | Nội dung | Người viết | File nháp |
|---|---|---|---|
| 0 | Dàn ý, quy ước trình bày, danh sách hình/bảng | Hải Anh | `docs/report/00-outline.md` |
| 1 | Giới thiệu: bài toán, động cơ, mục tiêu, phạm vi | Hải Anh | `docs/report/01-gioi-thieu.md` |
| 2 | Tổng quan nghiên cứu liên quan | Quỳnh Anh | `docs/report/02-tong-quan.md` |
| 3 | Dữ liệu và phân tích khám phá (EDA), audit dữ liệu | Quỳnh Anh | `docs/report/03-du-lieu-eda.md` |
| 4.1 | Tiền xử lý & pipeline chống rò rỉ dữ liệu | Nam Khánh | `docs/report/04-1-tien-xu-ly.md` |
| 4.2 | Random Forest (lý thuyết, siêu tham số, calibration) | Nam Khánh | `docs/report/04-2-random-forest.md` |
| 4.3 | Decision Tree, KNN, SVM | Thùy Linh | `docs/report/04-3-dt-knn-svm.md` |
| 4.4 | Độ đo đánh giá, calibration, ngưỡng theo chi phí | Nhật Linh | `docs/report/04-4-danh-gia-nguong.md` |
| 5.1 | Thiết lập thực nghiệm & so sánh các mô hình | Thùy Linh | `docs/report/05-1-so-sanh-mo-hinh.md` |
| 5.2 | Phân tích Random Forest & ablation | Nam Khánh | `docs/report/05-2-phan-tich-rf-ablation.md` |
| 5.3 | Ngưỡng quyết định & phân tích kinh doanh | Nhật Linh | `docs/report/05-3-nguong-chi-phi.md` |
| 5.4 | So sánh trên 3 dataset | Thùy Linh | `docs/report/05-4-ba-dataset.md` |
| 6 | Hệ thống demo: API, giao diện, triển khai | Hải Anh | `docs/report/06-he-thong.md` |
| 7.1 | Kết luận & hướng phát triển | Hải Anh | `docs/report/07-1-ket-luan.md` |
| 7.2 | Hạn chế của nghiên cứu | Nhật Linh | `docs/report/07-2-han-che.md` |

**Review chéo (tuần 4):** Nam Khánh ↔ Nhật Linh · Quỳnh Anh → chương 1, 6, 7.1 (Hải Anh) ·
Thùy Linh → chương 2–3 (Quỳnh Anh) · Hải Anh → mục 4.3, 5.1, 5.4 (Thùy Linh).

**Slide:** mỗi người làm 2–3 slide cho phần của mình; Hải Anh làm khung slide (trước 06/12) và ghép bản cuối.

**Câu hỏi bảo vệ (`docs/defense_qa.md`):** mỗi người viết câu trả lời cho các câu hỏi trong plan
của mình; Hải Anh tổng hợp thành một file (hạn 17/12).

**Tài liệu tham khảo chung (`docs/report/references.md`):** mọi người gửi tài liệu của phần mình
cho Thùy Linh để gộp và thống nhất kiểu trích dẫn.

**Đối chiếu số liệu (tuần 4):** Nam Khánh kiểm tra mọi con số trong báo cáo và slide khớp
snapshot tag `v1.0-results`, gửi danh sách chỗ lệch cho người viết sửa.

---

## 6. Phân vùng file (tránh xung đột khi merge)

| Vùng | Chủ sở hữu | Người khác muốn sửa thì… |
|---|---|---|
| `src/download_data.py`, `tests/test_download.py`, `notebooks/01_*`, `figures/eda/`, `data/raw/**/README.md`, `docs/data_dictionary.md` | Quỳnh Anh | nhắn Quỳnh Anh |
| Khung thí nghiệm & mô hình chính trong `src/` (`train.py`, `compare_datasets.py` gồm cả nhánh DT/KNN/SVM, `preprocessing.py`, `data_loader.py`, `explain.py`, `optimize_threshold.py`, `evaluate.py`, `iranian_audit.py`, `ablation.py`, `model_stability.py`, `reproduce.py`, `export_results.py`); `DEFAULT_RF_PARAMS`/`RF_PARAM_GRID` trong `src/config.py`; `tests/test_pipeline.py`; `notebooks/02_*`, `figures/rf/` | Nam Khánh | nhắn Nam Khánh |
| `DEFAULT_*_PARAMS`/`*_PARAM_GRID` của DT, KNN, SVM trong `src/config.py`; `tests/test_models.py`; `notebooks/03_*`, `figures/models/`, `docs/report/references.md` | Thùy Linh | nhắn Thùy Linh |
| `src/policy_analysis.py`, `tests/test_policy.py`, `COST_*` trong `src/config.py`, `notebooks/04_*`, `figures/policy/` | Nhật Linh | nhắn Nhật Linh |
| `api/`, `frontend/`, `Dockerfile`, `docker-compose.yml`, `requirements*.txt`, `tests/test_api.py`, `.github/`, `README.md`, `.gitignore`, `docs/slides/`, `docs/defense_qa.md` | Hải Anh | nhắn Hải Anh |
| `PLAN.md`, `mustdo.md` | Hải Anh | PR nhỏ, Hải Anh duyệt |

Script phân tích mới chỉ cần ghi CSV vào `results/<vùng>/`. Nam Khánh sẽ nối nó vào
`src/reproduce.py` và thêm section vào `reports/results_snapshot.md` (qua `src/export_results.py`).
Mỗi người viết test cho code của mình trong file test riêng (`tests/test_<mảng>.py`) để tránh xung đột.

---

## 7. Cách làm việc với Git

### Bước 0 — Chuẩn bị (một lần)

1. Nam Khánh mời cả nhóm làm collaborator: GitHub → *Settings → Collaborators → Add people*.
2. Cài đặt:

   ```bash
   git clone https://github.com/NamKhanh2128/telco-churn-prediction.git
   cd telco-churn-prediction
   python -m venv venv
   venv\Scripts\activate            # Windows  (Linux/Mac: source venv/bin/activate)
   pip install -r requirements.txt
   git checkout <branch-của-bạn>     # ví dụ: git checkout quynhanh/data-eda
   ```

3. **Dữ liệu không nằm trong git** (`*.csv` bị ignore). Lấy 3 file (Nam Khánh chia sẻ qua Drive nhóm; từ 29/11 có thể chạy `python -m src.download_data`),
   đặt đúng đường dẫn và kiểm tra SHA-256:

   | Dataset | Đường dẫn | SHA-256 |
   |---|---|---|
   | IBM Telco | `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` | `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91` |
   | Iranian Churn | `data/raw/iranian-uci/Customer Churn.csv` | `90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1` |
   | Orange Telecom | `data/raw/orange-telecom/telecom_churn.csv` | `5d0aecc74b6feda887e9d2735363d51ff671b373153863562b7bbfb36464e0a4` |

   ```powershell
   Get-FileHash "data\raw\iranian-uci\Customer Churn.csv" -Algorithm SHA256
   ```

4. Kiểm tra môi trường: `python -m src.reproduce --quick` (vài phút; phải báo `completed`).
5. Tham gia buổi hướng dẫn kỹ thuật của Nam Khánh (trước 28/11): cấu trúc code, cách chạy pipeline,
   cách viết test và mở PR.

### Hằng ngày

```bash
git pull                              # cập nhật branch của mình
git fetch origin
git merge origin/main                 # lấy thay đổi mới của main — ít nhất 2 lần/tuần
# ... làm việc ...
python -m pytest -q                   # phải pass trước khi push
git add <đúng-file-của-mình>          # KHÔNG dùng "git add -A"
git commit -m "Add EDA notebook for Iranian dataset"
git push
```

### Pull Request vào `main`

- PR nhỏ, một chủ đề (ví dụ: "Add KNN/SVM to 3-dataset benchmark"). Mô tả: làm gì, chạy lệnh gì để kiểm tra.
- Reviewer: **code trong `src/` và test của nó → Nam Khánh**; **API, giao diện, CI, báo cáo/tài liệu
  → Hải Anh**. Cần 1 approval mới merge.
- `python -m pytest -q` phải pass.

### Không bao giờ commit

- Dữ liệu (`data/**/*.csv`), model (`*.joblib`), `results/` — đã nằm trong `.gitignore`.
- Secret: `.env`, token, mật khẩu, file credential.
- **Artifact dùng chung do pipeline sinh ra:** `reports/results_snapshot.md`, `models/config.json`,
  `models/metadata.json`, `figures/dataset_runs/*.png` — chỉ Nam Khánh commit sau lần chạy final
  trên `main`. `--quick` không đụng tới snapshot (ghi vào `results/quick/results/results_snapshot_quick.md`),
  nhưng mọi lần chạy `src.train`/`src.compare_datasets` vẫn ghi đè 3 file còn lại. Trước khi commit,
  khôi phục chúng:

  ```bash
  git restore reports/results_snapshot.md models/config.json models/metadata.json figures/dataset_runs
  ```

---

## 8. Checklist nghiệm thu cuối (Definition of Done)

- [x] D1–D6 đã chốt và ghi trong mục 3.
- [x] Bảng so sánh RF vs DT vs KNN vs SVM (Accuracy, Precision, Recall, F1 + ROC-AUC/PR-AUC) trên dataset chính, có mean ± std qua nhiều seed.
  → Mục 5.1 (Bảng 5.1–5.3); snapshot §1 (tập test) và §7 (10 lần chia, kiểm định có hiệu chỉnh Holm).
- [x] Ablation A1 (TotalCharges), A2 (SMOTE vs class_weight), A3 (scale), A4 (ngưỡng 0.5 vs tối ưu).
  → A1–A3: mục 5.2.6, snapshot §3 và §6; A4: mục 5.3, snapshot §10.
- [x] Phân tích ngưỡng với chi phí đã duyệt + độ nhạy theo tỉ lệ chi phí và seed.
  → Mục 5.3; snapshot §10 (3 kịch bản của D3, tỉ lệ m/c từ 2 đến 20, 10 seed).
- [x] EDA, data dictionary, nguồn gốc/license/citation của cả 3 dataset.
  → Chương 3; `notebooks/01a–01c`; `docs/data_dictionary.md` (phụ lục A); `data/raw/**/README.md`.
- [ ] Mọi số trong báo cáo/slide khớp `reports/results_snapshot.md` tại tag `v1.0-results` (hoặc tag mới hơn).
  → Các chương ghi nguồn "(§N)" theo snapshot của tag. Đã đối chiếu toàn bộ báo cáo, phụ lục A, slide nháp
  và câu trả lời bảo vệ (05/12), chỗ lệch đã sửa trong file. Còn kiểm lại số trên bản slide cuối khi ghép.
- [ ] Demo công khai chạy từ đúng model artifact của tag kết quả; có phương án demo offline dự phòng.
  → Demo offline đã có: `uvicorn` hoặc `docker compose up --build` (chương 6); `tests/test_api.py` kiểm tra
  mốc cắt trong `models/policy.json` khớp model. Chưa deploy lên Hugging Face Spaces, chưa có URL.
- [x] README, citation khớp dataset và kết quả thực tế.
  → `README.md` viết lại 05/12 theo D1 và snapshot tag `v1.0-results`; nguồn gốc, giấy phép và trích dẫn
  3 dataset ở chương 3.
- [ ] Mỗi thành viên trả lời được câu hỏi bảo vệ trong plan của mình (`docs/defense_qa.md`).
  → Đã gộp câu trả lời của 4 người (`docs/defense_qa.md`, `docs/defense_qa/`); còn phần của Quỳnh Anh
  và 2 buổi tổng duyệt.

Chi tiết từng việc: `plans/<tên>.md`. Danh sách việc thủ công còn mở (P0/P1) tiếp tục được theo dõi
trong [`mustdo.md`](mustdo.md).
