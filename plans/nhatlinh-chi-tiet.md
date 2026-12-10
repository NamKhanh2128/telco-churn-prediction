# Plan chi tiết — Nguyễn Nhật Linh · Đánh giá, ngưỡng & kinh doanh

> Lập 01/12/2026 từ `plans/nhatlinh.md`, chốt qua 2 vòng hỏi đáp (Q1–Q16). Thuật ngữ theo
> [`GLOSSARY.md`](../GLOSSARY.md); quyết định chi phí theo
> [ADR 0001](../docs/adr/0001-chi-phi-hanh-dong-gop-ti-le-giu-chan.md).

## Thay đổi gì

Biến xác suất của RF đã calibrate thành quyết định liên hệ có căn cứ chi phí: đề xuất D3 (3 kịch bản
chi phí), chính sách D4 (top-k + 3 mức rủi ro) cho API, script `src/policy_analysis.py` có test và tự
vào snapshot §10, notebook diễn giải, các mục báo cáo 4.4, 5.3, 7.2, 4 slide và 7 câu trả lời bảo vệ.

## Thứ tự PR và phụ thuộc

| PR | Branch | Tách từ | Chờ | File được sửa | Hạn |
|---|---|---|---|---|---|
| PR-0 Đề xuất D3/D4 | `nhatlinh/d3-d4` | `main` | — | `docs/de-xuat-d3-d4.md`, `GLOSSARY.md`, `docs/adr/0001-*.md` | **01/12** |
| PR-A Lõi phân tích | `nhatlinh/policy-core` | `nhatlinh/evaluation-business` (đã merge nhánh Khánh) | bước S1 | `src/policy_analysis.py`, `tests/test_policy.py` | 03/12 |
| PR-B Seed, công bằng, bàn giao API | `nhatlinh/policy-seeds` | PR-A | PR-A | 2 file trên, `figures/policy/` | **05/12** |
| PR-C1 Bài viết không cần số cuối | `nhatlinh/docs-draft` | `main` | — | `docs/report/04-4-danh-gia-nguong.md`, `docs/report/07-2-han-che.md`, `docs/slides/nhatlinh-danh-gia.md`, `docs/defense_qa/nhatlinh.md` | 06/12 |
| PR-D `COST_*` | `nhatlinh/costs` | `main` | **D3 chốt** (Thùy Linh) | `src/config.py` (chỉ khối `COST_*`) | 04/12 nếu D3 kịp |
| PR-C2 Kết quả cuối | `nhatlinh/results-writeup` | `main` sau tag | **tag `v1.0-results`** (Khánh, 06/12) | `notebooks/04_threshold_business.ipynb`, `docs/report/05-3-nguong-chi-phi.md`, cập nhật PR-C1 | 10/12 |

```
main ─┬─ PR-0 (độc lập)
      ├─ PR-C1 (độc lập)
      ├─ PR-D ◄── D3 chốt
      └─ S1 merge nhánh Khánh ─► PR-A ─► PR-B ─► (Khánh nối reproduce, tag 06/12) ─► PR-C2
```

PR-0, PR-C1 và PR-A độc lập về file, làm song song được. PR-B xếp chồng lên PR-A. Không PR nào sửa
file của người khác ngoài `GLOSSARY.md`/`docs/adr/` (gốc repo, báo Hải Anh).

## Trạng thái (01/12)

- Đã merge vào `nhatlinh/evaluation-business` (local, chưa push): PR-0 (`nhatlinh/d3-d4`), PR-A + PR-B
  (`nhatlinh/policy-seeds`), PR-C1 (`nhatlinh/docs-draft`). Pytest: 55 pass, 7 fail đều do thiếu CSV.
- Đổi so với plan: `k` = 20% là ngân sách cố định, không chọn theo chi phí; không có tham số `--dataset`
  (chỉ IBM); `api_policy.json` ghi commit kèm `-dirty` nếu còn thay đổi chưa commit.
- Còn chặn: S0 (IBM CSV) cho live/perf check của PR-A/B; D3 (PR-D); tag `v1.0-results` (PR-C2);
  Quỳnh Anh (7.2.1); Hải Anh review PR-C1; gửi đề xuất D3/D4 và định dạng `api_policy.json`.

## Việc chặn ngoài PR

- [x] **S0 — Lấy dữ liệu IBM** (người dùng làm, tôi không làm thay được): đã có đủ `WA_Fn-UseC_-Telco-Customer-Churn.csv` (cùng Iranian, Orange) trong `data/raw/`.
- [x] **S1 — Merge `origin/namkhanh/rf-main-model` vào `nhatlinh/evaluation-business`** để có
  `fit_deployed_rf`, `OPTIONAL_STEPS`. Kiểm chứng: `python -m pytest -q` pass trên nhánh sau merge.

---

## PR-0 — Đề xuất D3/D4 (gửi ngay, D3 đã quá hạn)

- [x] Phụ thuộc: không.
- [x] File: `docs/de-xuat-d3-d4.md` (mới); kèm `GLOSSARY.md`, ADR 0001 đã viết.
- [x] Thay đổi: một trang gồm
  - Cách tính chi phí `action`, thiệt hại bỏ sót = `r × CLV` (tóm tắt ADR 0001, có phép tương đương).
  - Bảng 3 kịch bản (mặc định: Trung bình). CLV = cước tháng TB của khách rời × số tháng còn lại;
    $74 là số công khai của bộ IBM, ghi "chờ đối chiếu trên tập train khi có dữ liệu".

    | Kịch bản | Chi phí ưu đãi | r | Số tháng | Thiệt hại bỏ sót | Tỉ lệ |
    |---|---|---|---|---|---|
    | Thận trọng | $50 | 0.2 | 12 | ≈ $178 | ≈ 3.6 |
    | Trung bình | $30 | 0.3 | 12 | ≈ $266 | ≈ 8.9 |
    | Lạc quan | $20 | 0.5 | 24 | ≈ $888 | ≈ 44 |

  - D4: chính sách top-k, 3 mức rủi ro gắn theo k, k = 20% là ngân sách nhà mạng đặt (đổi 01/12: chọn
    theo chi phí luôn ra 30% vì tối ưu chi phí liên hệ > 30% khách). Giải thích vì sao bỏ ngưỡng 0.054 (liên hệ 74% khách,
    khách "rủi ro Thấp" vẫn bị gắn "Churn").
  - Savings tính so với "không liên hệ ai".
- [x] Kết quả thấy được: Thùy Linh có trang mang đi gặp giảng viên; Hải Anh điền được mục 4 của
  `docs/brief_giang_vien.md`.
- [ ] Kiểm chứng: tự tính lại 3 dòng bảng (ví dụ 0.3 × 74 × 12 = 266.4); nhắn Thùy Linh + Hải Anh link
  PR; báo Hải Anh về `GLOSSARY.md` ở gốc repo.

## PR-A — Lõi `src/policy_analysis.py` (phần 1 + 2)

- [x] Phụ thuộc: S1. Kiểm chứng trên dữ liệu thật cần S0.
- [x] File: `src/policy_analysis.py`, `tests/test_policy.py`.
- [x] Dạng dữ liệu (chốt trước khi code):
  - Kịch bản: `{'name', 'offer_cost', 'retention_rate', 'months'}` (3 kịch bản ở PR-0) +
    độ nhạy tỉ lệ FN/FP ∈ {2, 3, 5, 10, 20}.
  - Hàm thuần (test được, không đọc file):
    `miss_cost(monthly_charges_train, y_train, r, months)`,
    `policy_cost(y, contact, offer_cost, miss_cost)`,
    `savings(y, contact, offer_cost, miss_cost)` = `y.sum()·miss_cost − policy_cost`,
    `topk_cutoffs(p_val, k)` → `(high_cutoff, medium_cutoff)` là quantile trên validation,
    `evaluate_policy(y, contact, …)` → 1 dòng `{precision, recall, contact_rate, policy_cost, savings}`.
  - Đầu ra trong `RESULTS_DIR / 'policy'` (không viết cứng `results/`):
    `cost_sensitivity.csv` (ratio/kịch bản, ngưỡng chọn trên val, chỉ số trên test),
    `a4_threshold.csv` (RF @0.5 vs @ngưỡng tối ưu), `topk.csv` (k, cutoff, precision@k, recall@k,
    lift@k, policy_cost, savings), `snapshot.md` bắt đầu bằng `### `. Hình vào `FIGURES_DIR / 'policy'`.
  - Model: `fit_deployed_rf('ibm', seed)`; ngưỡng chọn bằng
    `find_cost_optimal_threshold(..., cost_mode='action', verbose=False)` trên validation.
  - CLI: `python -m src.policy_analysis [--dataset ibm] [--quick]`.
    `shortcut: CLV trung bình chung, chỉ cho IBM (Iranian không có cước bằng tiền); nâng cấp khi cần CLV từng khách.`
- [x] Kết quả thấy được: 3 file CSV + `snapshot.md` + hình chi phí theo ngưỡng.
- [x] Unit (dữ liệu giả, không CSV): (1) top-k liên hệ đúng k% khách xác suất cao nhất; (2) savings =
  `P × thiệt hại bỏ sót − chi phí chính sách`; (3) đổi tập test, mốc cắt không đổi (chỉ lấy từ val);
  (4) `policy_cost` khớp tính tay trên 6 khách.
- [x] Live (cần S0): `python -m src.policy_analysis --quick` chạy xong (08/12); tỉ lệ liên hệ mỗi `k` lệch không quá 2,1 điểm phần trăm so với `k`. (Ghi chú môi trường: `venv` cục bộ dùng Python 3.14.0 / sklearn 1.9.1 nên `RF_Calibrated@0.5` đạt precision `0.6275`, recall `0.5536` so với bản đóng băng Python 3.13.11 / sklearn 1.8.0 ở §1 là `0.6331` / `0.5607`.)
- [x] Perf: `fit_deployed_rf('ibm', 42)` baseline = `26,92s`; `--quick` (3 seed) = `148,42s` ≤ `4 × 26,92 + 60 = 167,68s` (08/12).

## PR-B — Seed, công bằng, bàn giao D4 (phần 3; hạn 05/12)

- [x] Phụ thuộc: PR-A.
- [x] File: `src/policy_analysis.py`, `tests/test_policy.py`, `figures/policy/`.
- [x] Thay đổi:
  - Lặp `SEEDS` (import từ `src.model_stability`; `--quick` dùng `QUICK_SEEDS`): `seed_sensitivity.csv`
    = mean ± std của ngưỡng, tỉ lệ liên hệ tối ưu theo chi phí, savings (ngưỡng và top-k 20%) theo kịch bản.
  - `fairness.csv` tại chính sách đã chọn, tập test seed 42, theo `SeniorCitizen`, `gender`: số khách,
    tỉ lệ rời, tỉ lệ được liên hệ, precision, recall, cờ "ít mẫu" khi < 50 khách rời. Chỉ báo cáo.
  - `api_policy.json`: `{k, high_cutoff, medium_cutoff, scenario, offer_cost, miss_cost, commit}`.
- [x] Kết quả thấy được: Hải Anh chép số từ `api_policy.json` vào API; snapshot §10 có bảng seed và công bằng.
  - ✅ Xong: API đọc `models/policy.json` (số chép từ `results/policy/api_policy.json` của lần chạy final);
    §10 của `reports/results_snapshot.md` (tag `v1.0-results`) có bảng seed và bảng công bằng.
- [x] Unit: (5) bảng công bằng có một dòng mỗi nhóm, tổng số khách = n; (6) `api_policy.json` có
  `high_cutoff ≥ medium_cutoff` và `k` ∈ {5, 10, 20, 30}.
- [x] Live (cần S0): `v1.0-results` đã chạy xong `src.reproduce` trên `90dd7dc` với đầy đủ §10 của `policy_analysis` trong `reports/results_snapshot.md`.
- [ ] Perf: bản đầy đủ (10 seed) ≤ 12 × baseline + 2 phút; vượt thì báo Khánh vì cộng vào ~40 phút của
  `reproduce`.
- [x] Bàn giao D4 cho Hải Anh (hạn 04/12): gửi định dạng `api_policy.json` + số tạm k = 20%; số cuối sau tag.

## PR-C1 — Bài viết không cần số cuối (làm song song)

- [x] Phụ thuộc: không (số tạm lấy từ snapshot hiện tại, đánh dấu "cập nhật theo tag").
- [x] Mục 4.4 (~2 trang): công thức Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier, ECE, lift@k;
  vì sao PR-AUC hợp hơn khi lệch lớp; chi phí `classification` vs `action` và lý do chọn `action` (ADR 0001).
- [x] Mục 7.2 phần không về dữ liệu: không có dữ liệu can thiệp; tương quan ≠ nhân quả (kể cả SHAP);
  concept drift; thiên lệch nhóm; chi phí là giả định. Chừa chỗ phần dữ liệu của Quỳnh Anh.
- [x] `docs/slides/nhatlinh-danh-gia.md`: slide 8 (đánh giá khi dữ liệu lệch), 12 (calibration, ECE
  0.121 → 0.029, `figures/rf/reliability_ibm.png`), khung slide 13 và 16.
- [x] `docs/defense_qa/nhatlinh.md`: 7 câu trong plan, mỗi câu 2–4 câu trả lời.
- [x] Kiểm chứng: mọi con số có nguồn là một dòng trong `reports/results_snapshot.md`; dùng đúng từ trong
  `GLOSSARY.md`; Nam Khánh đã review chéo (`docs/review/namkhanh-review-4.4-5.3-7.2.md`) và các mục 4.4, 5.3, 7.2 đã vào bản báo cáo cuối.

## PR-D — `COST_*` (CHỜ D3)

- [ ] Phụ thuộc: kết quả D3 từ Thùy Linh.
- [ ] File: khối `COST_*` trong `src/config.py`: `COST_ACTION` = chi phí ưu đãi, `COST_FN` = thiệt hại
  bỏ sót của kịch bản chốt, `COST_FP = COST_ACTION`.
- [ ] Kiểm chứng: `python -m pytest -q` pass; báo Khánh chạy lại `python -m src.train --tune --with-shap`
  để `models/config.json` có ngưỡng mới, rồi báo Hải Anh.

## PR-C2 — Kết quả cuối (CHỜ tag `v1.0-results`)

- [x] Phụ thuộc: tag `v1.0-results` (Khánh, 06/12), PR-B đã merge.
- [x] `notebooks/04_threshold_business.ipynb`: chỉ đọc CSV/hình của PR-A/B; confusion matrix tại chính
  sách chọn, diễn giải "liên hệ bao nhiêu, giữ được bao nhiêu, tốn bao nhiêu, bỏ sót bao nhiêu"; bảng công bằng.
- [x] Mục 5.3 (2–3 trang): độ nhạy chi phí, A4, top-k, seed, công bằng, bảng B5.4; nói rõ savings là mô phỏng.
- [x] Cập nhật số trong 4.4, slide 12–13, câu trả lời bảo vệ theo snapshot của tag; gửi Hải Anh số cuối
  `api_policy.json`.
- [x] Kiểm chứng: notebook chạy lại từ đầu không lỗi; mọi số khớp snapshot của tag.

## Việc CHỜ người khác

| Việc | Chờ ai | Khi có thì làm |
|---|---|---|
| PR-D `COST_*` | Thùy Linh (D3) | PR-D |
| Chạy Iranian, công bằng theo `Age Group` | Thùy Linh (D1 = Iranian) | Thêm `--dataset iranian` vào PR-B/C2 |
| Phần hạn chế về dữ liệu trong 7.2 | Quỳnh Anh | Ghép vào 7.2. Mục 7.2.1 (Dữ liệu) đã có trong bản cuối 05/12; Quỳnh Anh đọc lại, bổ sung nếu thiếu |
| Số cuối cho 5.3, slide 13, `api_policy.json` | Khánh (tag 06/12) | PR-C2. ✅ Xong: tag `v1.0-results` (03/12), PR-C2 đã merge (#8) |
| Review chéo 4.1, 4.2, 5.2 | Tuần 4, sau tag | Đọc nháp của Khánh, gửi góp ý. ✅ Xong (04/12): `docs/review/nhatlinh-review-4.1-4.2-5.2.md` |
| 2 buổi tổng duyệt | Hải Anh tổ chức | Tham gia |

## Kiểm chứng bổ sung (08/12)

- [x] Phép tương đương ở ADR 0001 đã kiểm chứng bằng số trên lưới 1.000 ngưỡng validation IBM (seed 42): chênh lệch giữa chi phí kỳ vọng đầy đủ và `action` cost bằng đúng hằng số `P·(1−r)·CLV = 176.255,1103` (`max_diff = 0.000000000`) và cho cùng ngưỡng tối ưu (`0,091421` trên lưới đều).
- [x] Cước tháng trung bình của khách rời trên tập train IBM (seed 42) = `74,6717 USD` (khớp 74,67 USD trong mục 5.3 và `miss_cost = 268,82 USD` kịch bản Trung bình); thời gian chạy 1 lần `fit_deployed_rf('ibm', 42)` = `26,92s`.
- Ghi chú: `r` và chi phí ưu đãi vẫn là giả định kịch bản (chưa có dữ liệu can thiệp từ nhà mạng thật, đã nêu ở mục 7.2.3).
