# Orange Telecom Churn Dataset

## Metadata

- **Source:** `telecom_churn.csv` from the `mlcourse.ai` course repository. The name "Orange Telecom" comes from redistributions (for example a Kaggle dataset subtitled "Cleaned Orange Telecom Customer Churn Dataset"); no document from Orange confirms it. On 2026-12-03 all 3,333 rows matched, in order, the first 3,333 rows of `mlc_churn` (5,000 rows) in the R package `modeldata`, whose documentation says the data come from the MLC++ machine learning software and quotes a note that they are "artificial based on claims similar to real world". The area codes `408`, `415` and `510` appear in all 51 states. The project therefore uses this dataset only as an algorithm benchmark, not to draw conclusions about customer behaviour (report, section 3.1).
- **Download URL:** https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/telecom_churn.csv
- **Upstream Mirror Repo:** https://github.com/Yorko/mlcourse.ai
- **License & Provenance Limitation:** The `mlcourse.ai` repository is licensed under `CC BY-NC-SA 4.0`, whereas the underlying `telecom_churn.csv` mirror does not include an explicit standalone upstream dataset license from Orange S.A. / BigML. **Limitation:** the original source, collection period and licence of the data cannot be verified.
- **Downloaded / Verified:** 2026-11-27 (via `python -m src.download_data`)
- **File:** `telecom_churn.csv`
- **Format:** CSV
- **Rows / Features:** 3,333 rows × 19 predictive attributes + 1 binary target (`Churn`: True 483 [14.49%], False 2,850 [85.51%])
- **SHA-256:** `5d0aecc74b6feda887e9d2735363d51ff671b373153863562b7bbfb36464e0a4`

## Feature Overview

- **Customer Account:** `State`, `Account length`, `Area code`, `International plan`, `Voice mail plan`, `Number vmail messages`
- **Day Usage:** `Total day minutes`, `Total day calls`, `Total day charge`
- **Evening Usage:** `Total eve minutes`, `Total eve calls`, `Total eve charge`
- **Night Usage:** `Total night minutes`, `Total night calls`, `Total night charge`
- **International Usage:** `Total intl minutes`, `Total intl calls`, `Total intl charge`
- **Customer Care Activity:** `Customer service calls`

## Role in Research

Serves as the **Intermediate Benchmark (Continuous Usage Dominant)** bridging the gap between IBM Telco (categorical-dominant, noisy) and Iranian Churn (high-separability). Demonstrates the advantage of tree-based models (Random Forest) over linear models on non-linear usage thresholds (e.g., high customer service calls or international plan usage).
