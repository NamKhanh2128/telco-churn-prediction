"""
Batch scoring of a CSV of customers (POST /batch).

The CSV has one row per customer and the IBM Telco column names (the export
the demo offers as a template, frontend/data/khach_hang_mau.csv). An id column
(customerID, customer_id, id, ...) is optional; other extra columns, such as
Churn or TotalCharges, are reported and ignored. Every row is validated with
the same schema as /predict: invalid rows are listed with the reason and
skipped, valid rows are scored in one call to the model.

The file is processed in memory and not stored.
"""

import io

import pandas as pd
from pydantic import ValidationError

from api.predict import assign_tier, get_policy, predict_many
from api.schemas import CustomerInput

MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 20_000
MAX_REPORTED_ERRORS = 100
ID_COLUMNS = ("customerID", "customer_id", "CustomerID", "customerId", "id", "ID")
INPUT_COLUMNS = list(CustomerInput.model_fields)
REQUIRED_COLUMNS = [name for name, field in CustomerInput.model_fields.items() if field.is_required()]


class BatchFormatError(ValueError):
    """The file cannot be scored at all (encoding, size, missing columns)."""


def read_csv(raw: bytes) -> pd.DataFrame:
    """CSV bytes -> frame of strings (column names and values stripped)."""
    if not raw.strip():
        raise BatchFormatError("File rỗng.")
    if len(raw) > MAX_BYTES:
        raise BatchFormatError(f"File lớn hơn {MAX_BYTES // (1024 * 1024)} MB.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise BatchFormatError("File không ở mã UTF-8. Hãy lưu lại file CSV với mã UTF-8.") from None
    try:
        frame = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False,
                            skipinitialspace=True, sep=None, engine="python")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as exc:
        raise BatchFormatError(f"Không đọc được file CSV: {exc}") from None
    frame.columns = [str(c).strip() for c in frame.columns]
    if len(frame) > MAX_ROWS:
        raise BatchFormatError(f"File có {len(frame):,} khách, vượt giới hạn {MAX_ROWS:,} khách mỗi lần.")
    if frame.empty:
        raise BatchFormatError("File không có dòng dữ liệu nào.")
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise BatchFormatError("Thiếu cột: " + ", ".join(missing)
                               + ". Tải file mẫu để xem đúng tên cột.")
    return frame.apply(lambda col: col.str.strip())


def _row_error(exc: ValidationError) -> str:
    """First problem of a row, in Vietnamese, with the column and the bad value."""
    first = exc.errors()[0]
    column = ".".join(str(part) for part in first.get("loc", ()))
    value = first.get("input")
    if first.get("type") == "value_error" or not column:  # cross-column check of the schema
        return str(first.get("msg", "")).removeprefix("Value error, ")
    if first.get("type") == "missing":
        return f"Cột {column}: thiếu giá trị."
    if isinstance(value, (str, int, float)):
        return f"Cột {column}: giá trị '{value}' không hợp lệ."
    return f"Cột {column}: giá trị không hợp lệ."


def score_csv(raw: bytes) -> dict:
    """Validate and score every row; returns the /batch response as a dict."""
    frame = read_csv(raw)
    id_column = next((c for c in ID_COLUMNS if c in frame.columns), None)
    ignored = [c for c in frame.columns if c not in INPUT_COLUMNS and c != id_column]

    customers, kept, errors = [], [], []
    for position, record in enumerate(frame.to_dict(orient="records")):
        line = position + 2  # header is line 1
        customer_id = record.get(id_column) if id_column else None
        data = {c: record[c] for c in INPUT_COLUMNS if c in record}
        if data.get("TotalCharges", "") == "":  # blank for new customers in the IBM data
            data["TotalCharges"] = None
        try:
            customer = CustomerInput.model_validate(data)
        except ValidationError as exc:
            errors.append({"row": line, "customer_id": customer_id or None, "message": _row_error(exc)})
            continue
        customers.append(customer)
        kept.append((line, customer_id or f"Dòng {line}"))

    policy = get_policy()
    rows = []
    if customers:
        probabilities = predict_many(c.model_dump() for c in customers)
        for (line, customer_id), customer, p in zip(kept, customers, probabilities):
            p = float(p)
            rows.append({
                "row": line,
                "customer_id": customer_id,
                "churn_probability": round(p, 6),
                "tier": assign_tier(p, policy["high_cutoff"], policy["medium_cutoff"]),
                "customer": customer,
            })

    return {
        "n_rows": len(frame),
        "n_scored": len(rows),
        "n_errors": len(errors),
        "id_column": id_column,
        "ignored_columns": ignored,
        "rows": rows,
        "errors": errors[:MAX_REPORTED_ERRORS],
        "policy": policy,
    }
