# Telco Customer Churn Prediction

Predicting which telecom customers will leave the service (churn) from their account data and service
usage. Course project of Group 3, *Introduction to Machine Learning and Data Mining* (IT3190), School
of Information and Communication Technology, Hanoi University of Science and Technology, semester 20261.

**IBM Telco Customer Churn** (7,043 customers, 26.5% churn) is the main dataset (decision D1).
**Orange Telecom** (3,333 rows, 14.5% churn) and **Iranian Churn** (UCI, 3,150 rows, 15.7% churn) are
secondary benchmarks, each run on its own with the same protocol. **Random Forest (RF)** is the main
method; it is compared with Decision Tree, KNN, linear and RBF SVM, Logistic Regression and a Dummy
baseline. The protocol (D2) is a stratified 70/15/15 train/validation/test split (group-aware for
Iranian, so duplicate feature vectors never cross splits), all preprocessing inside the model pipeline,
hyper-parameters tuned by 5-fold cross-validation on average precision (AP), and thresholds chosen on
the validation split only. The deployed model is the tuned RF with Platt calibration. A FastAPI service
with a web form applies the contact policy (D4): contact the 20% of customers with the highest
predicted churn risk.

**Status:** results frozen at tag `v1.0-results`; report chapters 1–7 (Vietnamese) in `docs/report/`;
the web app is live at <https://canh-bao-roi-mang-production.up.railway.app> (Railway, Docker). The
plan named Hugging Face Spaces (D5), but Docker Spaces need a paid plan since July 2026; see
[Deploy](#deploy). Team plan and decisions D1–D6: [`PLAN.md`](PLAN.md).

## Key results

All numbers below are copied from [`reports/results_snapshot.md`](reports/results_snapshot.md) at tag
[`v1.0-results`](https://github.com/NamKhanh2128/telco-churn-prediction/tree/v1.0-results): the final
`python -m src.reproduce` run on commit `90dd7dc`, finished 2026-12-02. Cite the snapshot; do not copy
numbers into documents by hand.

**Deployed model: calibrated RF on the IBM test split** (1,057 customers, seed 42, threshold 0.5;
snapshot §1)

| Model | Accuracy | Precision (churn) | Recall (churn) | F1 (churn) | F1 macro | ROC-AUC | PR-AUC (AP) | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RF_Calibrated@0.5 | 0.7975 | 0.6331 | 0.5607 | 0.5947 | 0.7299 | 0.8514 | 0.6650 | 0.1345 | 0.0292 |

**Stability: AP over 10 repeated 70/15/15 splits** (mean ± std on the test split; the rival is the
other model with the highest mean AP; `p Holm` = Nadeau–Bengio corrected resampled t-test, two-sided,
Holm-adjusted over the five rivals of the dataset; snapshot §7)

| Dataset | RF AP | Best rival | Rival AP | p Holm (AP) |
|---|---:|---:|---:|---:|
| IBM Telco | 0.6656 ± 0.0197 | LogReg | 0.6682 ± 0.0145 | 1 |
| Orange Telecom | 0.8354 ± 0.0473 | DecisionTree | 0.7600 ± 0.0432 | 0.0148 |
| Iranian Churn | 0.9122 ± 0.0212 | KNN | 0.9268 ± 0.0172 | 0.244 |

On IBM, RF ranks customers as well as the linear models but not better; it is significantly better than
DecisionTree and KNN (p Holm 0.000569 and 0.0019). On Orange, RF has the highest
AP and the difference to every rival is significant. On Iranian, RF is in the top group with KNN and
SVM_RBF, with no significant difference between them.

**Contact policy (D4): top-k with k = 20%** (deployed calibrated RF, IBM, seed 42; cutoff chosen on
validation, scored on test; snapshot §10)

| k | Cutoff | Contact rate | Precision | Recall | Lift |
|---:|---:|---:|---:|---:|---:|
| 0.2000 | 0.5352 | 0.2110 | 0.6502 | 0.5179 | 2.4546 |

The API puts each customer in one of three tiers ([`models/policy.json`](models/policy.json)): *Cao*
(high, p ≥ 0.5352, "Nên liên hệ" = contact; the only tier with `contact = true`), *Trung bình* (medium,
0.2458 ≤ p < 0.5352, "Theo dõi" = monitor) and *Thấp* (low, "Không cần liên hệ" = no contact needed).
Savings under the cost scenarios of D3 (action cost; default "moderate": offer cost $30, retention rate
0.3, 12 remaining months; [`docs/de-xuat-d3-d4.md`](docs/de-xuat-d3-d4.md)) are in snapshot §10. The
costs are assumptions, so the savings are illustrative.

## Quick start

Python 3.13 (the version the model was trained with). Library versions in `requirements.txt` are pinned
to the training environment, because `models/*.joblib` only loads reliably with the same scikit-learn.

```bash
git clone https://github.com/NamKhanh2128/telco-churn-prediction.git
cd telco-churn-prediction
python -m venv venv
venv\Scripts\activate             # Windows; Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

**Data.** The CSV files are not in git.

```bash
python -m src.download_data               # download Iranian and Orange, check SHA-256 of all three
python -m src.download_data --check-only  # check only, no download
```

IBM Telco needs a Kaggle login: download it from
<https://www.kaggle.com/datasets/blastchar/telco-customer-churn>, save it as
`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` and run the check. Expected hashes, sources and
licenses are in `data/raw/**/README.md`.

**Reproduce every reported number.**

```bash
python -m src.reproduce --quick   # untuned smoke run; all outputs go to results/quick/, no tracked file changes
python -m src.reproduce           # final protocol; rewrites models/, figures/, results/ and reports/results_snapshot.md
```

The final mode runs the tests, then the IBM training run, the tuned 3-dataset benchmark, ablation A1,
the Iranian audit, ablations A2–A3, the 10-seed stability tests, the calibration, RF and policy
analyses, and finally writes the snapshot. The `v1.0-results` run took about 75 minutes. Compare your
snapshot with the one at the tag.

Single steps (all except `src.export_results`, which takes no options, accept `--help`):

| Command | What it does |
|---|---|
| `python -m src.train --tune --with-shap` | IBM: 7 models, deployed calibrated RF (`models/rf_best.joblib`), SHAP figures |
| `python -m src.compare_datasets --dataset all --tune` | 3-dataset benchmark of all models; writes `models/tuned_params.json` |
| `python -m src.compare_datasets --dataset ibm --keep-total-charges --tune --models LogReg RandomForest` | Ablation A1 (keep `TotalCharges`), in its own run folder |
| `python -m src.iranian_audit` | Iranian duplicate and leakage audit, row-wise vs group-aware stability |
| `python -m src.ablation` | Ablations A2 (SMOTE vs `class_weight`) and A3 (scaling) |
| `python -m src.model_stability` | All models × 10 seeds, tests of RF against every rival |
| `python -m src.calibration_analysis` | Calibration quality vs model size of the deployed RF |
| `python -m src.rf_analysis` | Validation curves, OOB vs CV vs test, MDI / permutation / SHAP importance, local SHAP |
| `python -m src.policy_analysis` | Cost-optimal threshold, top-k policy, cost-ratio and seed sensitivity, fairness |
| `python -m src.export_results` | `results/` → `reports/results_snapshot.md` |

Single steps write to the official `models/`, `figures/` and `results/` folders, and
`src.export_results` writes `reports/results_snapshot.md`. Set the environment variable
`CHURN_OUTPUT_ROOT=<folder>` to send all their outputs to a sandbox folder instead (data is still read
from `data/raw/`).

## Run the demo

The API needs the trained model `models/rf_best.joblib` (about 17 MB, not in git). Create it with
`python -m src.train --tune --with-shap` or the final reproduce run. `models/metadata.json` and
`models/policy.json` are tracked; see [`models/README.md`](models/README.md) before retraining.

```bash
uvicorn api.main:app --port 8000
```

- <http://localhost:8000>: the web app, in three screens. It is built on the Tabler 1.7.5 dashboard
  theme (MIT, vendored in `frontend/vendor/tabler/` with its license header; Tabler Icons as an inline
  sprite), so it needs no build step and no CDN.
  - *Danh sách gọi*: upload a customer file, Excel (.xlsx) or CSV (or use the 1,057 test customers
    in `frontend/data/khach_hang_mau.csv`, made by `python -m src.make_demo_batch`). Four stat cards
    (customers, monthly revenue at risk, hit rate, expected net benefit), then the call plan: how many
    to call, the share of the expected churners it reaches against calling at random (click the chart
    to pick a size), and the cost assumptions of the report in a dialog (editable). Below, the call
    list and the selected customer sit side by side, like an inbox: the offer to propose, points for the call, the model's reasons, and the call
    outcome with a note (keys 1–4, ↑/↓ to move; undo after each). Outcomes, notes and the chosen
    capacity are kept in the browser (`localStorage`, per file); *Xuất Excel* downloads the call list
    with them.
  - *Thử một khách*: one customer; every change re-scores at once (probability and tier while a
    slider moves, then reasons and offers). `?sample=high` or `?sample=low` fills in a sample customer
    (`api/samples.py`) and checks it at once.
  - *Về mô hình*: what the model does in business terms, with the technical card
    (`models/model_card.json`, numbers from `reports/results_snapshot.md`) folded away.
- <http://localhost:8000/docs>: interactive API documentation.
- Endpoints: `GET /health` (model status and the policy in use), `GET /samples`, `POST /predict`
  (calibrated churn probability, tier, action, `contact` flag, SHAP explanation, retention offers
  (`api/offers.py`), recommendation; `?explain=false` skips SHAP and offers), `POST /batch` (a CSV or
  Excel file of up to 20,000 customers as the body: scores the valid rows with their best offer and
  reports the invalid ones by line), `GET /model-info` (the model card).

With Docker:

```bash
docker compose up --build         # http://localhost:8000
```

Compose mounts `./models` read-only, so train the model first. The image uses Python 3.13, installs
only `requirements-api.txt`, runs as user 1000 and listens on `$PORT` (default 8000).

### Deploy

The image builds from an upload, so both hosts below get the same files:
`python deploy/stage_app.py <folder>` copies the Dockerfile, `requirements-api.txt`, `src/`, `api/`,
`frontend/` and the model files into a folder outside the repository (the repository's `.gitignore`
would hide the model).

**Railway** (live at <https://canh-bao-roi-mang-production.up.railway.app>; Railway builds the
Dockerfile on its own servers):

```bash
python deploy/stage_app.py ../canh-bao-roi-mang-deploy
cd ../canh-bao-roi-mang-deploy
railway up --new --name canh-bao-roi-mang -y --ci   # first time: new project and service
railway domain --port 8080                          # public URL; Railway sets PORT=8080
railway up --ci                                     # later deploys, from the same folder
```

Once, in the service settings, set *Healthcheck Path* to `/health` so a new deploy only takes
traffic after the model has loaded (Railway no longer reads `railway.json`).

**Hugging Face Spaces** (Docker Spaces need a paid plan since July 2026; a free account gets
HTTP 402):

```bash
pip install huggingface_hub                            # provides the hf command
hf auth login                                          # once, token with Write permission
python deploy/huggingface/push_space.py <user>/<space-name>
```

The script creates the Docker Space and uploads the staged files with
`deploy/huggingface/README.md` as the Space card; the app is then at
`https://<user>-<space-name>.hf.space`.

## Tests

```bash
python -m pytest -q
```

123 tests. Tests that need the raw CSVs or the trained model skip themselves when those files are
missing. CI runs the suite on every pull request (`.github/workflows/ci.yml`).

## Build the report

The report is written in Vietnamese as Markdown chapters in `docs/report/` and assembled into Word
(decision D6). It needs pandoc ≥ 3.0 (install pandoc, or `pip install pypandoc_binary`) and
`python-docx`. The PDF export and the page numbers of the table of contents need Microsoft Word and
`pywin32` (Windows).

```bash
pip install python-docx pypandoc_binary
python docs/report/build_report.py          # -> docs/bao-cao/Bao_cao_cuoi_ki_Nhom3_IT3190.docx
python docs/report/build_report.py --pdf    # also updates the table of contents in Word and exports the .pdf
```

Citations (`[@key]`) are numbered in IEEE style from `docs/report/references.bib` with
`docs/report/ieee.csl`, and the script rewrites `docs/report/references.md` from the same sources. On
Windows it also opens Word to update the table of contents (skip this with `--no-word`). Other options:
`--pandoc PATH`, `--out FILE`. Without Word, open the `.docx`, press Ctrl+A and then F9 to update the
table of contents. The three diagrams (Hình 1.1, 4.1 and 6.1) are drawn with matplotlib by
`python docs/report/draw_diagrams.py`, which writes them to `figures/diagrams/`.

## Project structure

```
telco-churn-prediction/
├── data/raw/                     # CSVs (not in git) + one README per dataset: source, license, SHA-256
├── src/
│   ├── config.py                 # paths, split sizes, seed, default parameters, output sandbox
│   ├── download_data.py          # download the datasets and check SHA-256
│   ├── data_loader.py            # loading and validation
│   ├── preprocessing.py          # leak-free feature engineering and preprocessing pipeline
│   ├── train.py                  # IBM: 7 models, deployed calibrated RF, SHAP
│   ├── compare_datasets.py       # 3-dataset benchmark, tuning, group-aware split
│   ├── evaluate.py               # metrics (incl. ECE, lift) and figures
│   ├── explain.py                # SHAP aggregated to the original features
│   ├── optimize_threshold.py     # cost-based threshold search
│   ├── iranian_audit.py          # Iranian leakage audit and split stability
│   ├── ablation.py               # ablations A2 (imbalance handling) and A3 (scaling)
│   ├── model_stability.py        # 10-seed stability and tests against RF
│   ├── calibration_analysis.py   # calibration quality vs model size
│   ├── rf_analysis.py            # hyper-parameters, OOB, feature importance, local SHAP
│   ├── policy_analysis.py        # cost and top-k contact policies, seeds, fairness
│   ├── reproduce.py              # one command for every reported artifact
│   └── export_results.py         # results/ -> reports/results_snapshot.md
├── api/                          # FastAPI: main.py, predict.py, batch.py, offers.py, schemas.py, samples.py
├── frontend/                     # web app served at / (index.html, app.js, xlsx.js, style.css, vendor/tabler)
├── models/                       # policy.json, metadata.json, config.json, tuned_params.json (+ rf_best.joblib, not in git)
├── notebooks/                    # 01a–01c EDA (IBM, Iranian, Orange), 02 RF analysis, 03 model comparison, 04 threshold and business
├── reports/results_snapshot.md   # every reported number (tracked)
├── results/                      # raw outputs of the runs (not in git)
├── figures/                      # eda/, models/, rf/, policy/, dataset_runs/, demo/, diagrams/
├── docs/
│   ├── bao-cao/                  # submitted reports (.docx, .pdf): progress reports and the final report
│   ├── report/                   # report chapters, build_report.py, draw_diagrams.py, ieee.csl, references
│   ├── review/                   # cross-reviews of the report sections
│   ├── slides/                   # slide content per member
│   ├── defense_qa.md             # defense questions and answers (+ defense_qa/)
│   ├── data_dictionary.md        # data dictionary (report appendix A)
│   └── de-xuat-d3-d4.md          # cost and contact-policy proposal (D3, D4)
├── tests/                        # pytest suite
├── PLAN.md, plans/, mustdo.md    # team plan, per-member plans, open manual checks
├── deploy/                      # stage_app.py (files for an upload build), Hugging Face Space card
├── Dockerfile, docker-compose.yml
└── requirements.txt, requirements-api.txt
```

## Team

| Member | Role |
|---|---|
| Nguyễn Đức Nam Khánh (team leader) | Coordination; Random Forest (main model) and the experiments: benchmark framework, ablation, stability, calibration, model explanation; reproducibility |
| Lê Hải Anh | System: environment, CI, API, web interface, deployment; assembling the report, slides and defense questions |
| Quách Nguyễn Quỳnh Anh | Data: download and validation scripts, EDA, data provenance; literature review |
| Mai Thùy Linh | Comparison models DT, KNN, SVM: hyper-parameters, tests, analysis and presentation of the results; consulting the lecturer on decisions D1–D6 |
| Nguyễn Nhật Linh | Evaluation and business: threshold and cost analysis, decision policy, fairness check |

## References

The full reference list (IEEE style) is [`docs/report/references.md`](docs/report/references.md),
regenerated by the report build.

Dataset sources (details and limits in chapter 3 of the report and in `data/raw/**/README.md`):

- IBM Telco Customer Churn: IBM sample data, Kaggle mirror
  <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>; no license is stated for the data.
- Iranian Churn: UCI Machine Learning Repository, dataset 563, DOI
  [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z), CC BY 4.0.
- Orange Telecom churn: `telecom_churn.csv` from the mlcourse.ai repository
  (<https://github.com/Yorko/mlcourse.ai>); its original source and license could not be verified.
