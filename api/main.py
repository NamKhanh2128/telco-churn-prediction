"""
FastAPI application — Telco Customer Churn Prediction API.

Endpoints:
    GET  /health            → Model status + contact policy in use
    POST /predict           → Churn probability, risk tier, action, contact flag and SHAP
                              explanation of one customer (?explain=false skips SHAP)
    POST /batch             → Score a CSV or Excel file of customers (raw file as the body)
    GET  /model-info        → Model card: version, training data, test metrics, policy
    GET  /samples           → Sample customers of the demo (high / low risk)
    GET  /                  → Web app (?sample=high|low opens a sample customer)

The contact policy (D4: top-k, k = 20%, three tiers) is read from
models/policy.json; see api/predict.py for the rule.

Run:
    uvicorn api.main:app --reload --port 8000
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api import batch as batch_module
from api.predict import (
    METADATA_PATH, MODELS_DIR, get_policy, is_model_loaded, load_model, load_policy, model_version,
    predict_churn,
)
from api.samples import SAMPLES
from api.schemas import BatchResponse, CustomerInput, HealthResponse, PredictionOutput

MODEL_CARD_PATH = MODELS_DIR / "model_card.json"
MODEL_NOT_LOADED = ("Model not loaded. Run 'python -m src.train --tune --with-shap' first "
                    "(models/policy.json matches that model).")


# ─── Lifespan: load policy and model on startup ─────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the contact policy and the ML model on startup."""
    # A missing policy.json falls back to config.json (reported by /health);
    # an inconsistent one raises and stops the startup.
    load_policy()
    try:
        load_model()
        print("[api] Model loaded successfully")
    except FileNotFoundError as e:
        print(f"[api] WARNING: {e}")
        print("[api] API will start but /predict and /batch will return 503")
    yield


# ─── App ─────────────────────────────────────────────────
app = FastAPI(
    title="Telco Customer Churn Prediction",
    description=(
        "Churn risk scoring for telecom customers, trained on the IBM Telco Customer Churn "
        "dataset. Returns the calibrated churn probability, the risk tier and action of the "
        "top-k contact policy (models/policy.json), the contact flag, the customer's SHAP "
        "explanation and a recommendation; scores a whole CSV of customers with /batch."
    ),
    version="1.1.0",
    lifespan=lifespan,
)
# A scored batch of 1,057 customers is about 560 KB of JSON; gzip cuts it about tenfold.
app.add_middleware(GZipMiddleware, minimum_size=2048)

# ─── Serve Frontend ─────────────────────────────────────
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ─── Routes ─────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    """Serve the frontend index.html."""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "Telco Churn API. Visit /docs for API documentation."}


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check: model status and the contact policy in use.

    ``policy.fallback`` is true (with a ``policy.note``) when models/policy.json
    is missing and the single threshold of models/config.json is used instead.
    """
    loaded = is_model_loaded()
    return HealthResponse(
        status="ok" if loaded else "model_not_loaded",
        model_loaded=loaded,
        model_version=model_version(),
        policy=get_policy(),
    )


@app.get("/samples", response_model=dict[str, CustomerInput])
async def samples():
    """Sample customers used by the demo buttons and by ?sample=high|low."""
    return SAMPLES


@app.post("/predict", response_model=PredictionOutput)
def predict(customer: CustomerInput,
            explain: bool = Query(True, description="Add the customer's SHAP explanation (about 0.2 s)")):
    """
    Predict customer churn probability.

    Returns the probability, the risk tier with its action ("Nên liên hệ",
    "Theo dõi", "Không cần liên hệ"), the contact flag (true iff the tier is
    high), the reason for the tier, the features the model relies on most,
    the customer's largest SHAP contributions and a recommendation.
    """
    if not is_model_loaded():
        raise HTTPException(status_code=503, detail=MODEL_NOT_LOADED)

    try:
        result = predict_churn(customer.model_dump(), explain=explain)
        return PredictionOutput(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/batch",
    response_model=BatchResponse,
    openapi_extra={"requestBody": {
        "required": True,
        "content": {"text/csv": {"schema": {"type": "string"}, "example": (
            "customerID,gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,"
            "InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,"
            "StreamingMovies,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges\n"
            "0001-DEMO,Female,1,No,No,1,Yes,No,Fiber optic,No,No,No,No,Yes,Yes,Month-to-month,Yes,"
            "Electronic check,95\n"
        )}},
    }},
)
async def batch(request: Request):
    """
    Score a CSV (UTF-8) or Excel (.xlsx, first sheet) file of customers, at most
    5 MB and 20,000 rows; send the file itself as the body.

    Columns: the IBM Telco names used by /predict; an id column (customerID) is
    optional and other columns are ignored. Rows that fail validation are
    listed in ``errors`` with the reason; the other rows are scored, each with
    its best retention offer (``offer``). The file is processed in memory and
    not stored.
    """
    if not is_model_loaded():
        raise HTTPException(status_code=503, detail=MODEL_NOT_LOADED)
    raw = await request.body()
    try:
        return await run_in_threadpool(batch_module.score_csv, raw)
    except batch_module.BatchFormatError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/model-info")
async def model_info():
    """Model card: version, training setup, test metrics and the contact policy."""
    card = json.loads(MODEL_CARD_PATH.read_text(encoding="utf-8")) if MODEL_CARD_PATH.exists() else {}
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}
    keys = ("model_version", "feature_columns", "rf_best_params", "calibration", "split",
            "dataset_sha256", "python_version", "sklearn_version")
    return {
        **card,
        "metadata": {k: metadata[k] for k in keys if k in metadata},
        "model_loaded": is_model_loaded(),
        "policy": get_policy(),
    }
