# Iranian Churn Dataset

## Metadata

- **Source:** UCI Machine Learning Repository, Iranian Churn, dataset id `563`
- **Official Page:** https://archive.ics.uci.edu/dataset/563/iranian%2Bchurn%2Bdataset
- **Direct Archive URL:** https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip
- **DOI:** `10.24432/C5JW3Z` (https://doi.org/10.24432/C5JW3Z)
- **License:** CC BY 4.0 (Creative Commons Attribution 4.0 International)
- **Downloaded / Verified:** 2026-11-27 (via `python -m src.download_data`)
- **File:** `Customer Churn.csv`
- **Rows / Features:** 3,150 rows × 13 predictive features + 1 binary target (`Churn`, 15.71% churn rate)
- **SHA-256:** `90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1`

## Related Paper

UCI lists no creators and no introductory paper for this dataset (checked 2026-12-05). The closest
published description is:

- A. Keramati, R. Jafari-Marandi, M. Aliannejadi, I. Ahmadian, M. Mozaffari, and U. Abbasi, "Improved churn
  prediction in telecommunication industry using data mining techniques," *Applied Soft Computing*, vol. 24,
  pp. 994–1012, 2014, doi: `10.1016/j.asoc.2014.08.041`.

It describes 3,150 customers of an Iranian mobile operator sampled over 12 months, 495 of whom churned, with
most attribute names matching the UCI file (but no `Age` or `Customer Value`). It is probably the same source,
but UCI does not confirm it (report, section 3.1).

## Notes

- Features aggregate customer activity over months 1–9, and `Churn` is observed at month 12 (3-month planning horizon per UCI metadata), though the CSV lacks per-row timestamps.
- Contains 300 exact duplicate rows and 14 conflicting feature-duplicate groups; `src/compare_datasets.py` uses a leak-free group-aware split by default and never concatenates this dataset with IBM Telco.
