"""API contract tests: what the frontend and a demo user can observe over HTTP."""

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.predict import MODEL_PATH

needs_model = pytest.mark.skipif(
    not MODEL_PATH.exists(), reason="models/rf_best.joblib not trained (python -m src.train)"
)

HIGH_RISK = {
    "gender": "Female", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No",
    "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0, "TotalCharges": 95.0,
}

LOW_RISK = {
    "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "Yes",
    "tenure": 72, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "No", "OnlineSecurity": "No internet service",
    "OnlineBackup": "No internet service", "DeviceProtection": "No internet service",
    "TechSupport": "No internet service", "StreamingTV": "No internet service",
    "StreamingMovies": "No internet service", "Contract": "Two year",
    "PaperlessBilling": "No", "PaymentMethod": "Mailed check",
    "MonthlyCharges": 20.0, "TotalCharges": 1440.0,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs the lifespan, i.e. loads the model if present
        yield c


def test_health_reports_model_status(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["model_loaded"] == MODEL_PATH.exists()
    assert 0 < body["threshold"] < 1


def test_missing_required_field_is_422(client):
    customer = {k: v for k, v in HIGH_RISK.items() if k != "tenure"}
    assert client.post("/predict", json=customer).status_code == 422


def test_wrong_type_is_422(client):
    assert client.post("/predict", json={**HIGH_RISK, "tenure": "abc"}).status_code == 422


@needs_model
def test_high_and_low_risk_customers_are_separated(client):
    high = client.post("/predict", json=HIGH_RISK)
    low = client.post("/predict", json=LOW_RISK)
    assert high.status_code == low.status_code == 200
    high, low = high.json(), low.json()
    assert high["churn_probability"] > low["churn_probability"]
    assert (high["risk_level"], high["prediction"]) == ("High", "Churn")
    assert (low["risk_level"], low["prediction"]) == ("Low", "No Churn")
    assert high["top_factors"] and high["recommendation"]


@needs_model
def test_only_high_risk_is_flagged_churn(client):
    # D4: label and risk level follow one rule, so no "Low risk" customer is labelled Churn
    for customer in (HIGH_RISK, LOW_RISK, {**HIGH_RISK, "Contract": "One year", "tenure": 24}):
        body = client.post("/predict", json=customer).json()
        assert (body["prediction"] == "Churn") == (body["risk_level"] == "High")


@needs_model
def test_total_charges_is_optional(client):
    customer = {k: v for k, v in HIGH_RISK.items() if k != "TotalCharges"}
    r = client.post("/predict", json=customer)
    assert r.status_code == 200
    assert 0 <= r.json()["churn_probability"] <= 1
