"""
FastAPI application — Telco Customer Churn Prediction API.

Endpoints:
    GET  /health            → Model status + contact policy in use
    POST /predict           → Churn probability, risk tier, action and contact flag of one customer
    GET  /samples           → Sample customers of the demo (high / low risk)
    GET  /                  → Serve frontend (?sample=high|low fills the form and predicts)

The contact policy (D4: top-k, k = 20%, three tiers) is read from
models/policy.json; see api/predict.py for the rule.

Run:
    uvicorn api.main:app --reload --port 8000
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from api.schemas import CustomerInput, PredictionOutput, HealthResponse
from api.predict import load_model, load_policy, get_policy, predict_churn, is_model_loaded
from api.samples import SAMPLES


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
        print("[api] API will start but /predict will return 503")
    yield


# ─── App ─────────────────────────────────────────────────
app = FastAPI(
    title="Telco Customer Churn Prediction",
    description=(
        "A machine-learning prototype for customer churn risk prediction "
        "based on the IBM Telco Customer Churn dataset. "
        "Returns the calibrated churn probability, the risk tier and action of the "
        "top-k contact policy (models/policy.json), the contact flag, top factors "
        "and a recommendation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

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
        policy=get_policy(),
    )


@app.get("/samples", response_model=dict[str, CustomerInput])
async def samples():
    """Sample customers used by the demo buttons and by ?sample=high|low."""
    return SAMPLES


@app.post("/predict", response_model=PredictionOutput)
async def predict(customer: CustomerInput):
    """
    Predict customer churn probability.

    Returns the probability, the risk tier with its action ("Nên liên hệ",
    "Theo dõi", "Không cần liên hệ"), the contact flag (true iff the tier is
    high), the reason for the tier, top contributing factors and a
    recommendation.
    """
    if not is_model_loaded():
        raise HTTPException(
            status_code=503,
            detail=("Model not loaded. Run 'python -m src.train --tune --with-shap' first "
                    "(models/policy.json matches that model)."),
        )

    try:
        result = predict_churn(customer.model_dump())
        return PredictionOutput(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
