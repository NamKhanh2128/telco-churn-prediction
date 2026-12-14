"""API contract tests: what the frontend and a demo user can observe over HTTP.

The first group tests the contact policy (D4: top-k, k = 20%, three risk
levels) and needs no model. Tests that call /predict skip themselves when
models/rf_best.joblib is missing (CI has no trained model).
"""

import json
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.predict as predict_module
from api.main import app
from api.predict import MODEL_PATH, POLICY_PATH, assign_tier, decide, read_policy
from api.samples import HIGH_RISK, LOW_RISK, SAMPLES
from src.config import DATASET_PATH

needs_model = pytest.mark.skipif(
    not MODEL_PATH.exists(),
    reason="models/rf_best.joblib not trained (python -m src.train --tune --with-shap)",
)
needs_ibm_data = pytest.mark.skipif(
    not DATASET_PATH.exists(), reason="IBM Telco CSV not downloaded (data/ is not in git)"
)

# Policy the API applies: models/policy.json (tracked in git, so it also exists on CI).
D4 = read_policy()
HIGH_CUTOFF, MEDIUM_CUTOFF = D4["high_cutoff"], D4["medium_cutoff"]
D4_LABELS = {
    "high": ("Cao", "Nên liên hệ"),
    "medium": ("Trung bình", "Theo dõi"),
    "low": ("Thấp", "Không cần liên hệ"),
}

# Old demo bug: the cost threshold (0.054, models/config.json) labelled this
# two-year customer with 60 months of tenure "Churn".
TWO_YEAR_TENURE_60 = {
    "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 60, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Two year", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 75.5,
}


def below(x):
    return math.nextafter(x, 0.0)


def above(x):
    return math.nextafter(x, 1.0)


def tier(p):
    return assign_tier(p, HIGH_CUTOFF, MEDIUM_CUTOFF)


# ─── Contact policy (no model needed) ───────────────────

def test_policy_file_is_the_d4_top_k_policy():
    assert D4["fallback"] is False
    assert D4["loaded_from"] == "models/policy.json"
    assert (D4["name"], D4["k"], D4["scenario"]) == ("top_k", 0.2, "moderate")
    assert 0 < MEDIUM_CUTOFF < HIGH_CUTOFF < 1
    assert {code: (t["label"], t["action"]) for code, t in D4["tiers"].items()} == D4_LABELS


def test_high_cutoff_itself_is_high_tier():
    assert tier(HIGH_CUTOFF) == "high"
    assert tier(above(HIGH_CUTOFF)) == "high"
    assert tier(below(HIGH_CUTOFF)) == "medium"
    assert tier(HIGH_CUTOFF - 1e-4) == "medium"
    assert tier(1.0) == "high"


def test_medium_cutoff_itself_is_medium_tier():
    assert tier(MEDIUM_CUTOFF) == "medium"
    assert tier(above(MEDIUM_CUTOFF)) == "medium"
    assert tier(below(MEDIUM_CUTOFF)) == "low"
    assert tier(MEDIUM_CUTOFF - 1e-4) == "low"
    assert tier(0.0) == "low"


@pytest.mark.parametrize("p", [-0.01, 1.01, float("nan")])
def test_probability_outside_unit_interval_is_rejected(p):
    with pytest.raises(ValueError):
        tier(p)


@pytest.mark.parametrize(
    "p",
    [0.0, below(MEDIUM_CUTOFF), MEDIUM_CUTOFF, 0.4, below(HIGH_CUTOFF), HIGH_CUTOFF, 0.9, 1.0],
)
def test_contact_iff_high_tier(p):
    decision = decide(p, D4)
    assert decision["contact"] == (decision["tier"] == "high")
    assert (decision["tier_label"], decision["action"]) == D4_LABELS[decision["tier"]]
    assert decision["tier_reason"]


def test_tier_reason_states_the_budget():
    assert "20%" in decide(HIGH_CUTOFF, D4)["tier_reason"]
    assert "40%" in decide(below(MEDIUM_CUTOFF), D4)["tier_reason"]


def test_missing_policy_falls_back_to_config_threshold(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"threshold": 0.054}), encoding="utf-8")
    policy = read_policy(tmp_path / "policy.json", config)
    assert policy["fallback"] is True and policy["name"] == "threshold"
    assert policy["high_cutoff"] == policy["medium_cutoff"] == 0.054
    assert "policy.json" in policy["note"] and "0,054" in policy["note"]
    # One threshold: two tiers only, and the contact flag still follows the tier.
    assert decide(0.054, policy)["tier"] == "high"
    low = decide(0.053, policy)
    assert low["tier"] == "low" and low["contact"] is False


def test_missing_policy_and_config_fall_back_to_half(tmp_path):
    policy = read_policy(tmp_path / "policy.json", tmp_path / "config.json")
    assert policy["fallback"] is True
    assert policy["high_cutoff"] == policy["medium_cutoff"] == 0.5


@pytest.mark.parametrize(
    "change",
    [
        {"medium_cutoff": 0.9},                    # above high_cutoff
        {"high_cutoff": 1.5},                      # not a probability
        {"k": 0.7},                                # two top tiers do not fit
        {"high_cutoff": None},                     # not a number
        {"tiers": {"high": {"label": "Cao"}}},     # labels/actions missing
    ],
)
def test_inconsistent_policy_file_is_rejected(tmp_path, change):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({**json.loads(POLICY_PATH.read_text(encoding="utf-8")), **change}),
                    encoding="utf-8")
    with pytest.raises(ValueError):
        read_policy(path, tmp_path / "config.json")


@pytest.mark.parametrize("content", ["[0.2, 0.5, 0.25]", "{not json", "{}"])
def test_unreadable_policy_file_is_rejected(tmp_path, content):
    path = tmp_path / "policy.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        read_policy(path, tmp_path / "config.json")


# ─── HTTP (no model needed) ─────────────────────────────

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the lifespan: loads the policy, and the model if present
        yield c


def test_health_reports_model_status_and_policy(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] == MODEL_PATH.exists()
    assert "threshold" not in body  # the cost threshold no longer drives the demo
    policy = body["policy"]
    assert (policy["name"], policy["k"], policy["scenario"]) == ("top_k", 0.2, "moderate")
    assert policy["high_cutoff"] == HIGH_CUTOFF and policy["medium_cutoff"] == MEDIUM_CUTOFF
    assert policy["fallback"] is False and policy["note"] is None


def test_health_says_when_the_fallback_is_used(tmp_path, monkeypatch):
    monkeypatch.setattr(predict_module, "POLICY_PATH", tmp_path / "policy.json")
    monkeypatch.setattr(predict_module, "_policy", None)  # restored after the test
    policy = TestClient(app).get("/health").json()["policy"]  # no lifespan: policy read on first use
    assert policy["fallback"] is True and policy["name"] == "threshold"
    assert "policy.json" in policy["note"]


def test_samples_endpoint_serves_the_demo_customers(client):
    r = client.get("/samples")
    assert r.status_code == 200
    assert r.json() == SAMPLES


def test_frontend_offers_both_sample_customers(client):
    page = client.get("/")
    assert page.status_code == 200
    assert 'data-sample="high"' in page.text and 'data-sample="low"' in page.text
    assert client.get("/static/app.js").status_code == 200


def test_missing_required_field_is_422(client):
    customer = {k: v for k, v in HIGH_RISK.items() if k != "tenure"}
    assert client.post("/predict", json=customer).status_code == 422


def test_wrong_type_is_422(client):
    assert client.post("/predict", json={**HIGH_RISK, "tenure": "abc"}).status_code == 422


# ─── Predictions (need the trained model) ───────────────

def _predict(client, customer):
    r = client.post("/predict", json=customer)
    assert r.status_code == 200, r.text
    body = r.json()
    # Tier, action and contact flag follow one rule (D4).
    assert body["contact"] == (body["tier"] == "high")
    assert (body["tier_label"], body["action"]) == D4_LABELS[body["tier"]]
    # The old label, risk level and threshold came from the cost threshold and a fixed 0.7: removed.
    assert not {"prediction", "risk_level", "threshold"} & body.keys()
    return body


@needs_model
def test_high_risk_sample_is_contacted(client):
    body = _predict(client, HIGH_RISK)
    assert body["tier"] == "high" and body["contact"] is True
    assert body["churn_probability"] >= HIGH_CUTOFF
    assert body["top_factors"] and body["recommendation"] and body["tier_reason"]
    assert body["policy"]["name"] == "top_k"


@needs_model
def test_low_risk_sample_is_not_contacted(client):
    body = _predict(client, LOW_RISK)
    assert body["tier"] == "low" and body["contact"] is False
    assert body["churn_probability"] < MEDIUM_CUTOFF


@needs_model
def test_two_year_customer_with_long_tenure_is_not_contacted(client):
    body = _predict(client, TWO_YEAR_TENURE_60)
    assert body["contact"] is False
    assert body["tier"] == "low"


@needs_model
def test_total_charges_is_optional(client):
    customer = {k: v for k, v in HIGH_RISK.items() if k != "TotalCharges"}
    r = client.post("/predict", json=customer)
    assert r.status_code == 200
    assert 0 <= r.json()["churn_probability"] <= 1


@needs_model
@needs_ibm_data
def test_policy_cutoffs_match_the_deployed_model(client):
    """Cutoffs = 1-k and 1-2k quantiles of the deployed model on the validation split.

    Fails when models/rf_best.joblib was retrained but models/policy.json was
    not refreshed from results/policy/api_policy.json of the same run.
    """
    from src.compare_datasets import _split_data, load_dataset

    X, y, _, _ = load_dataset("ibm")
    _, X_val, _, _, _, _ = _split_data(X, y, dataset_name="ibm")
    p_val = predict_module._pipeline.predict_proba(X_val)[:, 1]
    assert np.quantile(p_val, 1 - D4["k"]) == pytest.approx(HIGH_CUTOFF, abs=1e-9)
    assert np.quantile(p_val, 1 - 2 * D4["k"]) == pytest.approx(MEDIUM_CUTOFF, abs=1e-9)


# ─── Input checks, model card and CSV batches ───────────

import api.batch as batch_module  # noqa: E402
from api.batch import INPUT_COLUMNS  # noqa: E402

DEMO_CSV = predict_module.PROJECT_ROOT / "frontend" / "data" / "khach_hang_mau.csv"
NO_INTERNET = {"OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
               "StreamingTV", "StreamingMovies"}


def _csv(*customers, extra_header=None):
    """CSV text with customerID plus the API columns, one line per customer dict."""
    header = ["customerID", *INPUT_COLUMNS] + (extra_header or [])
    lines = [",".join(header)]
    for i, customer in enumerate(customers):
        values = [f"C{i}"] + ["" if customer.get(c) is None else str(customer.get(c)) for c in INPUT_COLUMNS]
        lines.append(",".join(values + ["x"] * len(extra_header or [])))
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("change", [
    {"Contract": "Weekly"},
    {"gender": "male"},
    {"SeniorCitizen": 2},
    {"tenure": -1},
    {"MonthlyCharges": -5},
])
def test_value_outside_the_allowed_set_is_422(client, change):
    assert client.post("/predict", json={**HIGH_RISK, **change}).status_code == 422


@pytest.mark.parametrize("change", [
    {"InternetService": "No"},                         # add-ons still say Yes/No
    {"OnlineSecurity": "No internet service"},         # but the customer has fibre
    {"PhoneService": "No"},                            # MultipleLines still says No
    {"MultipleLines": "No phone service"},             # but the customer has a phone line
])
def test_services_that_contradict_each_other_are_422(client, change):
    r = client.post("/predict", json={**HIGH_RISK, **change})
    assert r.status_code == 422
    assert "khi và chỉ khi" in r.text


def test_model_card_matches_the_policy(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    card = r.json()
    assert card["release"] == "v1.0-results"
    assert card["policy"]["k"] == D4["k"]
    deployed = [row for row in card["top_k_policy"]["rows"] if row["k"] == D4["k"]]
    assert len(deployed) == 1
    policy_file = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
    scenario = {row["id"]: row for row in card["cost_scenarios"]["rows"]}[policy_file["scenario"]]
    assert (scenario["offer_cost"], scenario["miss_cost"]) == (policy_file["offer_cost"], policy_file["miss_cost"])
    assert card["data"]["train"] + card["data"]["validation"] + card["data"]["test"] == card["data"]["customers"]


def test_demo_file_has_every_api_column():
    frame = batch_module.read_csv(DEMO_CSV.read_bytes())
    assert len(frame) == 1057  # the test split of seed 42
    assert set(INPUT_COLUMNS) <= set(frame.columns)
    assert "Churn" not in frame.columns  # the label must not be in the file a user scores
    assert frame["customerID"].is_unique


@pytest.mark.parametrize("raw, message", [
    (b"", "rỗng"),
    (b"customerID,tenure\nA,1\n", "Thiếu cột"),
    ("customerID,tenure\nA,1\n".encode("utf-16"), "UTF-8"),
    (b"PK\x03\x04 not really a zip", "file Excel"),
])
def test_file_that_cannot_be_scored_is_rejected(raw, message):
    with pytest.raises(batch_module.BatchFormatError, match=message):
        batch_module.read_csv(raw)


@needs_model
def test_batch_without_columns_is_422(client):
    r = client.post("/batch", content=b"customerID,tenure\nA,1\n", headers={"Content-Type": "text/csv"})
    assert r.status_code == 422
    assert "Thiếu cột" in r.json()["detail"]


@needs_model
def test_prediction_comes_with_an_explanation(client):
    body = _predict(client, HIGH_RISK)
    explanation = body["explanation"]
    assert 0 < len(explanation) <= predict_module.EXPLAIN_TOP_N
    for item in explanation:
        assert item["direction"] == ("increases_churn" if item["contribution"] > 0 else "decreases_churn")
    impacts = [abs(item["contribution"]) for item in explanation]
    assert impacts == sorted(impacts, reverse=True)


@needs_model
def test_explanation_can_be_skipped(client):
    r = client.post("/predict?explain=false", json=HIGH_RISK)
    assert r.status_code == 200
    assert r.json()["explanation"] == []
    with_explanation = client.post("/predict", json=HIGH_RISK).json()
    assert r.json()["churn_probability"] == with_explanation["churn_probability"]


@needs_model
def test_batch_scores_the_demo_file_like_predict(client):
    r = client.post("/batch", content=DEMO_CSV.read_bytes(), headers={"Content-Type": "text/csv"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["n_rows"], body["n_scored"], body["n_errors"]) == (1057, 1057, 0)
    assert body["id_column"] == "customerID" and body["ignored_columns"] == []
    for row in body["rows"]:
        assert row["tier"] == tier(row["churn_probability"])
    first = body["rows"][0]
    single = client.post("/predict?explain=false", json=first["customer"]).json()
    assert single["churn_probability"] == pytest.approx(first["churn_probability"], abs=1e-6)
    # The policy puts about k of the customers in the high tier.
    share_high = sum(row["tier"] == "high" for row in body["rows"]) / body["n_scored"]
    assert share_high == pytest.approx(D4["k"], abs=0.03)


@needs_model
def test_batch_reports_bad_rows_and_scores_the_rest(client):
    no_internet_but_addon = {**HIGH_RISK, "InternetService": "No"}  # add-ons still say Yes/No
    text = _csv(HIGH_RISK, {**HIGH_RISK, "tenure": "abc"}, no_internet_but_addon, LOW_RISK,
                extra_header=["Ghi chú"])
    r = client.post("/batch", content=text.encode("utf-8"), headers={"Content-Type": "text/csv"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["n_rows"], body["n_scored"], body["n_errors"]) == (4, 2, 2)
    assert [e["row"] for e in body["errors"]] == [3, 4]  # line numbers count the header
    assert "tenure" in body["errors"][0]["message"]
    assert body["ignored_columns"] == ["Ghi chú"]
    assert [row["customer_id"] for row in body["rows"]] == ["C0", "C3"]


@needs_model
def test_batch_reads_semicolons_and_blank_total_charges(client):
    customer = {**HIGH_RISK, "TotalCharges": None}
    text = _csv(customer).replace(",", ";")
    r = client.post("/batch", content=text.encode("utf-8-sig"), headers={"Content-Type": "text/csv"})
    assert r.status_code == 200, r.text
    assert r.json()["n_scored"] == 1


# ─── Retention offers and Excel files ───────────────────

import io  # noqa: E402

import pandas as pd  # noqa: E402

from api.offers import MIN_DROP, OFFERS  # noqa: E402

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


@needs_model
def test_prediction_lists_every_offer_that_applies(client):
    body = _predict(client, HIGH_RISK)
    # Month-to-month, fibre without tech support or online security, electronic check: all apply.
    assert sorted(o["code"] for o in body["offers"]) == sorted(o["code"] for o in OFFERS)
    probabilities = [o["churn_probability"] for o in body["offers"]]
    assert probabilities == sorted(probabilities)
    for offer in body["offers"]:
        assert offer["change"] == pytest.approx(offer["churn_probability"] - body["churn_probability"], abs=2e-6)


@needs_model
def test_an_offer_is_the_prediction_of_the_changed_profile(client):
    offers = {o["code"]: o for o in _predict(client, HIGH_RISK)["offers"]}
    for offer in OFFERS:
        changed = client.post("/predict?explain=false", json={**HIGH_RISK, **offer["change"]}).json()
        assert offers[offer["code"]]["churn_probability"] == pytest.approx(changed["churn_probability"], abs=1e-6)


@needs_model
def test_customer_with_everything_in_place_gets_no_offer(client):
    settled = {**LOW_RISK, "PaymentMethod": "Credit card (automatic)"}  # two-year, no internet
    assert _predict(client, settled)["offers"] == []
    assert client.post("/predict?explain=false", json=HIGH_RISK).json()["offers"] == []


@needs_model
def test_batch_rows_carry_the_best_offer_of_predict(client):
    body = client.post("/batch", content=DEMO_CSV.read_bytes(), headers={"Content-Type": "text/csv"}).json()
    for row in body["rows"]:
        if row["offer"]:
            assert row["offer"]["change"] <= -MIN_DROP
            assert row["offer"]["churn_probability"] < row["churn_probability"]
    for row in body["rows"][:15]:
        offers = client.post("/predict", json=row["customer"]).json()["offers"]
        expected = offers[0] if offers and offers[0]["change"] <= -MIN_DROP else None
        if expected is None:
            assert row["offer"] is None
        else:
            assert row["offer"]["code"] == expected["code"]
            assert row["offer"]["churn_probability"] == pytest.approx(expected["churn_probability"], abs=1e-6)


@needs_model
def test_batch_reads_an_excel_file_like_the_csv(client):
    frame = pd.read_csv(DEMO_CSV).head(40)  # numbers as numbers, blank TotalCharges as NaN
    frame.loc[3, "TotalCharges"] = None
    excel = io.BytesIO()
    frame.to_excel(excel, index=False)
    from_excel = client.post("/batch", content=excel.getvalue(), headers={"Content-Type": XLSX})
    assert from_excel.status_code == 200, from_excel.text
    body = from_excel.json()
    assert (body["n_rows"], body["n_scored"], body["n_errors"]) == (40, 40, 0)
    from_csv = client.post("/batch", content=frame.to_csv(index=False).encode(), headers={"Content-Type": "text/csv"}).json()
    assert [r["customer_id"] for r in body["rows"]] == [r["customer_id"] for r in from_csv["rows"]]
    assert [r["churn_probability"] for r in body["rows"]] == [r["churn_probability"] for r in from_csv["rows"]]


def test_excel_rows_left_empty_are_skipped():
    frame = pd.read_csv(DEMO_CSV, dtype=str, keep_default_na=False).head(3)
    frame = pd.concat([frame, pd.DataFrame([[""] * frame.shape[1]], columns=frame.columns)], ignore_index=True)
    excel = io.BytesIO()
    frame.to_excel(excel, index=False)
    assert len(batch_module.read_csv(excel.getvalue())) == 3
