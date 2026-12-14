"""
Write the demo's sample batch: the customers of the IBM test split (seed 42).

    python -m src.make_demo_batch
    # -> frontend/data/khach_hang_mau.csv

The web app scores this file when it opens and offers it as the CSV template.
These customers are the test split of the v1.0-results run, which the deployed
model never saw in training or in calibration. The file keeps customerID and
the raw input columns (TotalCharges included, as in an export of the IBM data)
and drops Churn, which a real scoring file would not have.
"""

import pandas as pd

from src.compare_datasets import _split_data, load_dataset
from src.config import DATASET_PATH, ID_COL, PROJECT_ROOT

OUT_PATH = PROJECT_ROOT / "frontend" / "data" / "khach_hang_mau.csv"


def main():
    X, y, _, _ = load_dataset("ibm")
    X_test = _split_data(X, y, dataset_name="ibm")[2]  # keeps the row index of the raw CSV
    raw = pd.read_csv(DATASET_PATH, dtype=str, keep_default_na=False)
    columns = [ID_COL, *X.columns, "TotalCharges"]
    out = raw.loc[X_test.index, columns]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False, encoding="utf-8")
    print(f"{len(out)} customers -> {OUT_PATH.relative_to(PROJECT_ROOT).as_posix()}")


if __name__ == "__main__":
    main()
