"""
Sample customers of the demo.

One source for the "Khách mẫu" buttons and the ?sample=high|low URL of the
frontend (served by GET /samples) and for tests/test_api.py, so the screenshots
of the demo show the customers the tests check.
"""

# New fibre customer (tenure 1 month), month-to-month contract, electronic check; streaming TV
# and movies, but no online security, backup, device protection or tech support.
HIGH_RISK = {
    "gender": "Female", "SeniorCitizen": 1, "Partner": "No", "Dependents": "No",
    "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0, "TotalCharges": 95.0,
}

# Six-year customer, two-year contract, phone only.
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

SAMPLES = {"high": HIGH_RISK, "low": LOW_RISK}
