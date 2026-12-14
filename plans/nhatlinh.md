# Plan — Nguyễn Nhật Linh · Đánh giá, ngưỡng & góc nhìn kinh doanh

- **Branch:** `nhatlinh/evaluation-business`
- **Vùng file phụ trách:**
  - `src/policy_analysis.py` (mới), `tests/test_policy.py` (mới), `figures/policy/`, `notebooks/04_*`
  - `COST_*` trong `src/config.py` (chỉ sửa sau khi chốt D3)
  - `docs/report/04-4-danh-gia-nguong.md`, `05-3-nguong-chi-phi.md`, `07-2-han-che.md`
- **Mục tiêu:** biến xác suất của mô hình thành **quyết định có ý nghĩa kinh doanh**: đề xuất chi phí
  và chính sách có căn cứ, tự phân tích ngưỡng/chi phí bằng code, diễn giải kết quả cho người không
  chuyên và trình bày trung thực các giới hạn.

## Hiện trạng

- `find_cost_optimal_threshold` (trong `src/optimize_threshold.py`) hỗ trợ 2 cách tính chi phí:
  - `classification`: FP·c_FP + FN·c_FN
  - `action`: (số khách được liên hệ)·c_action + FN·c_FN
- Ngưỡng được chọn trên validation, đánh giá trên test (`results/policy_metrics.json`,
  `figures/cost_threshold.png`).
- Chi phí **giả định** FP = $50, FN = $500 → ngưỡng tối ưu trên IBM ≈ 0.06 (recall ≈ 0.98,
  precision ≈ 0.36). Hệ quả: demo gắn nhãn "Churn" cho cả khách hợp đồng 2 năm, xác suất 8.5%.
  **Đây là vấn đề lớn nhất về mặt thuyết phục của demo.**
- Cập nhật 05/12: demo dùng chính sách top-k D4 (`models/policy.json`); khách hợp đồng hai năm dùng
  60 tháng trong kiểm thử API có p = 0,098, ở mức Thấp, không cần liên hệ (chương 6).

## Đọc trước

- `PLAN.md` (D3, D4), `mustdo.md` (P0 chi phí), `reports/results_snapshot.md` §1–§2
- `src/optimize_threshold.py`, `src/evaluate.py` (ECE, lift, các hàm vẽ)
- `src/train.py` bước 7 (cách RF được calibrate và chọn ngưỡng), `src/compare_datasets.py`
  (`_split_data`, `_build_model` — dùng lại để chia dữ liệu và dựng mô hình; hỏi Nam Khánh khi cần)
- `api/predict.py` (cách API đổi xác suất thành nhãn và mức rủi ro High/Medium/Low)

## Việc cần làm

### Tuần 1 (24–29/11) — đề xuất chi phí, bắt đầu phân tích ngưỡng

- [x] **Đề xuất cho D3** (gửi Hải Anh **trước 27/11**). Bảng giả định chi phí có căn cứ:
  - Chi phí một ưu đãi giữ chân cho mỗi khách được liên hệ.
  - Giá trị mất đi khi mất một khách ≈ `MonthlyCharges` × số tháng kỳ vọng còn lại.
  - Tỉ lệ thành công của chiến dịch giữ chân (nếu có).

  Đưa ra 2–3 kịch bản (thận trọng / trung bình / lạc quan), nói rõ dùng `classification` hay
  `action` cost và vì sao.
- [x] **Đề xuất cho D4** — chính sách cho demo, phối hợp với Hải Anh (người làm API). Các phương án:
  - (a) ngưỡng tối ưu theo chi phí thật;
  - (b) **top-k theo ngân sách**: chỉ liên hệ 10–20% khách rủi ro nhất, dựa trên lift@k;
  - (c) 3 mức rủi ro theo quantile xác suất.

  So sánh ưu/nhược và chọn 1 phương án để API dùng.
  - ✅ Xong (01/12): `docs/de-xuat-d3-d4.md` (D3: cách tính `action`, ba kịch bản; D4: top-k, k = 20%,
    hai mốc cắt chọn trên validation); D3 và D4 chốt ở `PLAN.md` mục 3.
- [x] **Viết nháp mục 4.4 – Độ đo & ngưỡng** (đọc hiểu code đánh giá trước; chạy `python -m src.train`
  và xem các hình trong `figures/`). Phần này không phụ thuộc kết quả, nên viết sớm:
  - Định nghĩa và công thức: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier, ECE, lift@k.
  - Vì sao PR-AUC phù hợp hơn ROC-AUC khi dữ liệu mất cân bằng.
  - Công thức chi phí `classification` và `action`.
  - ✅ Bản cuối (05/12): `docs/report/04-4-danh-gia-nguong.md`.
- [x] **`src/policy_analysis.py` — phần 1** (chạy bằng `python -m src.policy_analysis`, ghi
  `results/policy/*.csv` và `figures/policy/`), trên model RF đã calibrate:
  - Độ nhạy theo tỉ lệ chi phí FN/FP ∈ {2, 3, 5, 10, 20}: ngưỡng tối ưu chọn trên validation;
    precision, recall, chi phí, savings trên test.
  - **A4:** RF @ ngưỡng 0.5 vs @ ngưỡng tối ưu (có sẵn 2 dòng `RF_Calibrated@…` trong snapshot §1 để đối chiếu).
- [x] **`src/policy_analysis.py` — phần 2:** chính sách top-k (k = 5%, 10%, 20%, 30%): precision@k,
  recall@k, lift@k, chi phí; so sánh với chính sách theo ngưỡng ở phần 1.
  - ✅ Xong phần 1 và 2: `src/policy_analysis.py`, kết quả ở snapshot §10.

### Tuần 2 (30/11–06/12) — hoàn thiện phân tích

- [ ] **Sau khi D3 chốt:** gửi PR nhỏ cập nhật `COST_FP`, `COST_FN`, `COST_ACTION` trong
  `src/config.py` (**trước 04/12**), rồi báo Nam Khánh (chạy final).
  - ⏸️ Giữ nguyên trên `v1.0-results` (`COST_FP = 50`, `COST_FN = 500` được báo cáo trích là chi phí giữ chỗ cho §1–§2; 3 kịch bản D3 chạy qua `src/policy_analysis.py`, §10). Chỉ sửa nếu nhóm chạy lại `v1.1-results`.
- [x] **`src/policy_analysis.py` — phần 3:** độ nhạy theo seed (10 seed chia dữ liệu: mean ± std của
  ngưỡng và savings) và kết quả tại chi phí đã chốt. Viết test trong `tests/test_policy.py`; gửi PR
  **trước 05/12** để Nam Khánh nối vào `src/reproduce.py` trước tag `v1.0-results`.
  - ✅ Xong: độ nhạy theo seed, `tests/test_policy.py`; `src.policy_analysis` chạy trong `src.reproduce`.
- [x] **Notebook `notebooks/04_threshold_business.ipynb`:**
  - Confusion matrix tại chính sách đã chọn, diễn giải theo kinh doanh: liên hệ bao nhiêu khách, giữ
    được bao nhiêu khách sắp rời, tốn bao nhiêu, bỏ sót bao nhiêu.
  - **Kiểm tra công bằng theo nhóm khách hàng:** recall/precision theo `SeniorCitizen`, `gender` (IBM)
    hoặc `Age Group` (Iranian), tính từ dự đoán trên tập test.
  - ✅ Xong (04/12, commit `c5316a8`): `notebooks/04_threshold_business.ipynb`.
- [x] **Bàn giao chính sách D4 cho Hải Anh** dưới dạng cấu hình cụ thể (ngưỡng quyết định, cách tính
  3 mức rủi ro) để đưa vào API (**trước 04/12**).
  - ✅ Xong: `models/policy.json` (top-k, k = 20%, mốc cắt 0,5352 và 0,2458); API đọc file này (chương 6).

### Tuần 3 (07–13/12) — viết

- [x] **Mục 5.3 – Ngưỡng & kinh doanh:** kết quả phân tích ngưỡng, A4, top-k, công bằng; phần
  calibration dùng reliability diagram của Nam Khánh. Nói rõ savings là **mô phỏng dựa trên giả định**,
  không phải lợi nhuận thực tế.
  - ✅ Bản cuối (05/12): `docs/report/05-3-nguong-chi-phi.md`.
- [x] **Mục 7.2 – Hạn chế:**
  - Không có dữ liệu can thiệp nên không biết ưu đãi có thực sự giữ chân được khách hay không.
  - Tương quan không phải nhân quả (kể cả SHAP).
  - Dữ liệu trôi theo thời gian (concept drift).
  - Thiên lệch giữa các nhóm khách hàng.
  - Chi phí là giả định.
  - Dữ liệu công khai, cũ, không có timestamp.

  Quỳnh Anh gửi phần hạn chế về dữ liệu.
  - ✅ Bản cuối (05/12): `docs/report/07-2-han-che.md`.
- [x] Hoàn thiện mục 4.4: bản cuối `docs/report/04-4-danh-gia-nguong.md` (05/12).
- [x] Làm 2–3 slide phần ngưỡng/kinh doanh và hạn chế theo khung của Hải Anh.
  - ✅ Xong (08/12): `docs/slides/nhatlinh-danh-gia.md` (slide 8, 12, 13, 16; đã khớp `v1.0-results` và mục 7.2 bản cuối).

### Tuần 4 (14–20/12)

- [x] Review chéo mục 4.1, 4.2, 5.2 (Nam Khánh): `docs/review/nhatlinh-review-4.1-4.2-5.2.md`.
- [x] Viết câu trả lời phần mình trong `docs/defense_qa.md`: `docs/defense_qa/nhatlinh.md` đã gộp vào `docs/defense_qa.md` (số liệu `v1.0-results`).
- [ ] Tham gia 2 buổi tổng duyệt.

## Phụ thuộc

- **Cần từ:**
  - Hải Anh: kết quả D1, D3; cách API dùng ngưỡng/mức rủi ro.
  - Nam Khánh: model RF đã calibrate, các hàm chia dữ liệu/dựng mô hình, reliability diagram; review PR code.
  - Quỳnh Anh: các hạn chế về dữ liệu.
- **Cung cấp cho:**
  - Hải Anh: đề xuất chi phí D3 (27/11); cấu hình chính sách D4 cho API (04/12).
  - Nam Khánh: `COST_*` (04/12); `src/policy_analysis.py` (05/12).

## Câu hỏi bảo vệ cần chuẩn bị

1. Vì sao không dùng Accuracy làm độ đo chính?
2. Khi dữ liệu mất cân bằng, PR-AUC khác ROC-AUC thế nào?
3. Vì sao chọn ngưỡng trên validation mà không chọn trên test?
4. Ngưỡng ≈ 0.06 có hợp lý không? Nó phụ thuộc vào giả định nào?
5. Calibration là gì? ECE đo cái gì? Vì sao phải calibrate trước khi tối ưu ngưỡng?
6. `classification` cost khác `action` cost thế nào? Nhóm chọn cách nào và vì sao?
7. Con số "tiết kiệm" có phải lợi nhuận thật không? Muốn kiểm chứng thì phải làm thí nghiệm gì
   (A/B test chiến dịch giữ chân)?

## Lệnh hay dùng

```bash
python -m src.train                       # sinh policy_metrics.json, cost_threshold.png
python -m src.policy_analysis             # phân tích ngưỡng của bạn
python -m src.reproduce --quick
jupyter notebook notebooks/
python -m pytest -q
git fetch origin && git merge origin/main
```
