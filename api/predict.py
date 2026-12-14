"""
Prediction logic: loads the model, its metadata and the contact policy once,
runs inference and turns the churn probability into a decision.

Separated from main.py so it can be unit-tested independently.

Contact policy (D4, docs/de-xuat-d3-d4.md), read from models/policy.json: a
top-k policy with contact budget k. The two cutoffs are the 1-k and 1-2k
quantiles of the deployed model's churn probabilities on the validation split
(python -m src.policy_analysis, results/policy/api_policy.json of the
v1.0-results run).

    tier "high"   p >= high_cutoff                   "Cao"          "Nên liên hệ"
    tier "medium" medium_cutoff <= p < high_cutoff   "Trung bình"   "Theo dõi"
    tier "low"    p < medium_cutoff                  "Thấp"         "Không cần liên hệ"

A customer is contacted iff the tier is "high", so the tier, the action and the
contact flag always agree. If models/policy.json is missing, the API falls back
to the single threshold of models/config.json (no medium tier) and /health
says so.
"""

import json
from pathlib import Path

import joblib
import pandas as pd

# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "rf_best.joblib"
CONFIG_PATH = MODELS_DIR / "config.json"
METADATA_PATH = MODELS_DIR / "metadata.json"
POLICY_PATH = MODELS_DIR / "policy.json"

TIER_CODES = ("high", "medium", "low")
DEFAULT_TIERS = {
    "high": {"label": "Cao", "action": "Nên liên hệ"},
    "medium": {"label": "Trung bình", "action": "Theo dõi"},
    "low": {"label": "Thấp", "action": "Không cần liên hệ"},
}
# Fallback threshold when neither policy.json nor config.json exists.
DEFAULT_THRESHOLD = 0.5

# Global state — loaded once at startup
_pipeline = None
_metadata = None
_policy = None
_feature_importance = {}
_original_columns = None


# ─── Contact policy ─────────────────────────────────────

def assign_tier(probability, high_cutoff, medium_cutoff):
    """Risk tier of one churn probability: "high", "medium" or "low".

    Pure function of the D4 rule: high iff p >= high_cutoff, medium iff
    medium_cutoff <= p < high_cutoff, low otherwise. A probability equal to a
    cutoff belongs to the upper tier. With medium_cutoff == high_cutoff (the
    single-threshold fallback) the medium tier is empty.
    """
    p = float(probability)
    if not 0.0 <= p <= 1.0:  # also rejects NaN
        raise ValueError(f"churn probability must be in [0, 1], got {probability!r}")
    if p >= high_cutoff:
        return "high"
    if p >= medium_cutoff:
        return "medium"
    return "low"


def decide(probability, policy=None):
    """Tier, its label and action, the contact flag and a one-line reason.

    ``policy`` defaults to the policy loaded at startup. The contact flag is
    derived from the tier, so a "Thấp" customer is never contacted.
    """
    policy = policy if policy is not None else get_policy()
    tier = assign_tier(probability, policy["high_cutoff"], policy["medium_cutoff"])
    return {
        "tier": tier,
        "tier_label": policy["tiers"][tier]["label"],
        "action": policy["tiers"][tier]["action"],
        "contact": tier == "high",
        "tier_reason": tier_reason(tier, policy),
    }


def _pct(share, decimals=1):
    """0.5352 -> '53,5%' (decimal comma, as in the report)."""
    return f"{share * 100:.{decimals}f}".replace(".", ",") + "%"


def _decimal(value):
    """0.054 -> '0,054' (decimal comma, as in the report)."""
    return f"{value:g}".replace(".", ",")


def tier_reason(tier, policy):
    """One line that explains the tier under the policy, shown by the demo.

    The cutoffs get 2 decimals, as on the model screen of the frontend
    (PCT_DIGITS in frontend/app.js), so a probability shown with 2 decimals
    can look equal to a cutoff it is below only within 0.01 percentage points.
    """
    high, medium = _pct(policy["high_cutoff"], 2), _pct(policy["medium_cutoff"], 2)
    if policy["fallback"]:
        if tier == "high":
            return f"Chính sách dự phòng: xác suất từ ngưỡng {high} trở lên thì liên hệ."
        return f"Chính sách dự phòng: xác suất dưới ngưỡng {high} thì không liên hệ."
    k = policy["k"]
    if tier == "high":
        return (f"Xác suất từ {high} trở lên: thuộc nhóm {_pct(k, 0)} khách "
                "có xác suất rời mạng cao nhất.")
    if tier == "medium":
        return (f"Xác suất từ {medium} đến dưới {high}: thuộc nhóm {_pct(k, 0)} "
                "khách kế tiếp, ngoài ngân sách liên hệ.")
    return (f"Xác suất dưới {medium}: ngoài nhóm {_pct(2 * k, 0)} khách "
            "có xác suất rời mạng cao nhất.")


def _display(path):
    """Path relative to the project root when possible (shown by /health)."""
    path = Path(path)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _unit_interval(value, name, origin):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{origin}: {name} must be a number, got {value!r}") from None
    if not 0.0 <= value <= 1.0:  # also rejects NaN
        raise ValueError(f"{origin}: {name} must be in [0, 1], got {value}")
    return value


def _default_tiers():
    return {code: dict(DEFAULT_TIERS[code]) for code in TIER_CODES}


def _tiers(raw_tiers, origin):
    if raw_tiers is None:
        return _default_tiers()
    tiers = {}
    for code in TIER_CODES:
        entry = raw_tiers.get(code) if isinstance(raw_tiers, dict) else None
        if not isinstance(entry, dict) or not entry.get("label") or not entry.get("action"):
            raise ValueError(f"{origin}: tiers.{code} needs a label and an action")
        tiers[code] = {"label": str(entry["label"]), "action": str(entry["action"])}
    return tiers


def read_policy(policy_path=None, config_path=None):
    """The contact policy the API applies, as a dict.

    Keys: name, k, high_cutoff, medium_cutoff, scenario, commit, loaded_from,
    fallback, note, tiers. Reads policy.json (top-k, D4; default
    models/policy.json). If it is missing, falls back to the single
    cost-optimal threshold of config.json (0.5 if that is missing too):
    contact iff p >= threshold, no medium tier, and ``fallback``/``note`` say
    so. A policy file with missing or inconsistent values raises ValueError
    instead of being replaced silently.
    """
    policy_path = Path(POLICY_PATH if policy_path is None else policy_path)
    config_path = Path(CONFIG_PATH if config_path is None else config_path)
    if not policy_path.exists():
        return _fallback_policy(policy_path, config_path)

    origin = _display(policy_path)
    raw = json.loads(policy_path.read_text(encoding="utf-8"))  # malformed JSON: ValueError too
    if not isinstance(raw, dict):
        raise ValueError(f"{origin}: expected a JSON object")
    missing = [key for key in ("k", "high_cutoff", "medium_cutoff") if key not in raw]
    if missing:
        raise ValueError(f"{origin}: missing {', '.join(missing)}")
    k = _unit_interval(raw["k"], "k", origin)
    high = _unit_interval(raw["high_cutoff"], "high_cutoff", origin)
    medium = _unit_interval(raw["medium_cutoff"], "medium_cutoff", origin)
    if not 0.0 < k <= 0.5:
        raise ValueError(f"{origin}: k must be in (0, 0.5] so that both upper tiers fit, got {k}")
    if medium > high:
        raise ValueError(f"{origin}: medium_cutoff {medium} is above high_cutoff {high}")
    return {
        "name": str(raw.get("name", "top_k")),
        "k": k,
        "high_cutoff": high,
        "medium_cutoff": medium,
        "scenario": raw.get("scenario"),
        "commit": raw.get("commit"),
        "loaded_from": origin,
        "fallback": False,
        "note": None,
        "tiers": _tiers(raw.get("tiers"), origin),
    }


def _fallback_policy(policy_path, config_path):
    """Single-threshold policy used when policy.json is missing."""
    if config_path.exists():
        origin = _display(config_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        threshold = _unit_interval(config.get("threshold", DEFAULT_THRESHOLD), "threshold", origin)
        source = f"ngưỡng {_decimal(threshold)} trong {origin}"
    else:
        origin = None
        threshold = DEFAULT_THRESHOLD
        source = f"ngưỡng mặc định {_decimal(threshold)} (không có {_display(config_path)})"
    return {
        "name": "threshold",
        "k": None,
        "high_cutoff": threshold,
        "medium_cutoff": threshold,  # one threshold: the medium tier is empty
        "scenario": None,
        "commit": None,
        "loaded_from": origin,
        "fallback": True,
        "note": (f"Không tìm thấy {_display(policy_path)}: dùng {source}. Liên hệ khi xác suất "
                 "từ ngưỡng trở lên; không có mức Trung bình."),
        "tiers": _default_tiers(),
    }


def load_policy():
    """Read the contact policy once (called at app startup) and return it."""
    global _policy
    _policy = read_policy()
    # Console messages stay ASCII: a redirected Windows console may not encode Vietnamese.
    if _policy["fallback"]:
        print(f"[predict] WARNING: {_display(POLICY_PATH)} not found; fallback to one threshold "
              f"{_policy['high_cutoff']} ({_policy['loaded_from'] or 'default'}), no medium tier")
    else:
        print(f"[predict] Policy {_policy['name']} (k={_policy['k']}) from {_policy['loaded_from']}: "
              f"high >= {_policy['high_cutoff']:.4f}, medium >= {_policy['medium_cutoff']:.4f}")
    return _policy


def get_policy():
    """The loaded policy; reads it on first use (e.g. when the app lifespan did not run)."""
    return _policy if _policy is not None else load_policy()


# ─── Model ──────────────────────────────────────────────

def load_model():
    """Load the trained pipeline and its metadata. Called once at app startup."""
    global _pipeline, _metadata, _feature_importance, _original_columns

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. "
            f"Run 'python -m src.train --tune --with-shap' first "
            f"(models/policy.json matches that model)."
        )

    _pipeline = joblib.load(MODEL_PATH)
    print(f"[predict] Loaded model from {MODEL_PATH}")

    if METADATA_PATH.exists():
        with open(METADATA_PATH, encoding="utf-8") as f:
            _metadata = json.load(f)
        print(f'[predict] Loaded metadata from {METADATA_PATH}')
    else:
        _metadata = {}
    _feature_importance = _metadata.get('global_feature_importance', {})

    # Store original column order for SHAP
    # These must match the columns the model was trained on
    _original_columns = [
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges",
    ]

    if _metadata.get('feature_columns'):
        _original_columns = list(_metadata['feature_columns'])


def predict_churn(customer_dict: dict, explain: bool = True) -> dict:
    """
    Run prediction for a single customer.

    Parameters
    ----------
    customer_dict : dict
        Customer features (from Pydantic model)
    explain : bool
        Add the customer's SHAP contributions (about 0.2 s) and the retention
        offers. Turn it off when only the probability is needed.

    Returns
    -------
    dict
        churn_probability, tier, tier_label, action, contact, tier_reason,
        top_factors, explanation, offers (api/offers.py), recommendation and
        the policy that was applied
    """
    from api.offers import evaluate_offers  # api.offers imports this module

    if _pipeline is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

    # Build DataFrame (model expects DataFrame input)
    df = pd.DataFrame([customer_dict])

    # Ensure column order matches training
    df = df.reindex(columns=_original_columns)

    # Predict probability; the tier is decided on the unrounded value, like the cutoffs.
    # The returned value keeps 6 decimals, so it lands on the other side of a cutoff
    # than its tier only when the probability is within 5e-7 of that cutoff.
    proba = float(_pipeline.predict_proba(df)[:, 1][0])
    policy = get_policy()
    decision = decide(proba, policy)

    return {
        "churn_probability": round(proba, 6),
        **decision,
        "top_factors": _get_top_factors(df),
        "explanation": _explain(df) if explain else [],
        "offers": evaluate_offers([customer_dict], [proba])[0] if explain else [],
        "recommendation": _generate_recommendation(decision["tier"], customer_dict),
        "policy": policy,
    }


EXPLAIN_TOP_N = 6


def _explain(customer_df):
    """The customer's largest SHAP contributions (src/explain.py: explain_customer).

    The explanation is extra information: if SHAP fails, the prediction is still
    returned, with an empty explanation and a console warning.
    """
    try:
        from src.explain import explain_customer  # imports shap: only when first needed

        return explain_customer(_pipeline, customer_df, top_n=EXPLAIN_TOP_N)
    except Exception as exc:  # noqa: BLE001
        print(f"[predict] WARNING: SHAP explanation failed: {type(exc).__name__}: {exc}")
        return []


def predict_many(customers):
    """Calibrated churn probabilities of many customers (list of dicts), in order."""
    if _pipeline is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")
    df = pd.DataFrame(list(customers)).reindex(columns=_original_columns)
    return _pipeline.predict_proba(df)[:, 1]


def model_version():
    """Model version recorded in models/metadata.json, if the model is loaded."""
    return (_metadata or {}).get("model_version") if _pipeline is not None else None


def _get_top_factors(customer_df, top_n=5):
    """
    Get the top factors driving the prediction.

    Uses a simplified approach for API speed:
    - Get RF feature importances
    - Map back to original features
    - Return top N with the customer's actual values

    The ranking is the model's global importance, the same for every customer;
    only the values are the customer's. For detailed SHAP per-instance, use
    src/explain.py.
    """
    try:
        if _feature_importance:
            sorted_features = sorted(
                _feature_importance.items(),
                key=lambda item: item[1],
                reverse=True,
            )
            max_imp = sorted_features[0][1] if sorted_features else 1
            return [
                {
                    'feature': feature,
                    'value': str(customer_df[feature].iloc[0]) if feature in customer_df else 'N/A',
                    'impact': (
                        'high' if importance / max_imp > 0.6
                        else 'medium' if importance / max_imp > 0.3
                        else 'low'
                    ),
                }
                for feature, importance in sorted_features[:top_n]
            ]

        base_pipeline = _pipeline
        calibrated = getattr(_pipeline, 'calibrated_classifiers_', None)
        if calibrated:
            base_pipeline = getattr(calibrated[0], 'estimator', base_pipeline)
        classifier = base_pipeline.named_steps['classifier']
        preprocessor = base_pipeline.named_steps['preprocessor']

        # Get feature importances
        importances = classifier.feature_importances_
        feature_names = list(preprocessor.get_feature_names_out())

        # Aggregate to original features
        aggregated = {}
        for orig_col in _original_columns:
            matching_indices = []
            for i, enc_name in enumerate(feature_names):
                clean_name = enc_name
                for prefix in ["num__", "cat__"]:
                    if clean_name.startswith(prefix):
                        clean_name = clean_name[len(prefix):]
                if clean_name == orig_col or clean_name.startswith(f"{orig_col}_"):
                    matching_indices.append(i)

            if matching_indices:
                aggregated[orig_col] = sum(importances[i] for i in matching_indices)

        # Sort by importance
        sorted_features = sorted(aggregated.items(), key=lambda x: x[1], reverse=True)
        max_imp = sorted_features[0][1] if sorted_features else 1

        factors = []
        for feat, imp in sorted_features[:top_n]:
            ratio = imp / max_imp if max_imp > 0 else 0
            impact = "high" if ratio > 0.6 else "medium" if ratio > 0.3 else "low"
            value = str(customer_df[feat].iloc[0]) if feat in customer_df.columns else "N/A"
            factors.append({
                "feature": feat,
                "value": value,
                "impact": impact,
            })

        return factors

    except Exception:
        return []


def _generate_recommendation(tier, customer):
    """Next step that matches the tier.

    For the high tier, the talking points are simple rules on the customer's
    own values of features the model relies on (contract, tenure, internet
    service, tech support). They illustrate a retention call; they are not
    effects measured by the model.
    """
    if tier == "low":
        return "Không cần liên hệ trong đợt này; tiếp tục chăm sóc như bình thường."
    if tier == "medium":
        return ("Theo dõi: khách chưa nằm trong ngân sách liên hệ của đợt này; "
                "xem lại ở lần chấm điểm sau hoặc khi ngân sách tăng.")

    points = []
    if customer.get("Contract") == "Month-to-month":
        points.append("ưu đãi khi chuyển sang hợp đồng 1 hoặc 2 năm")
    tenure = customer.get("tenure")
    if tenure is not None and tenure <= 12:
        points.append("chăm sóc khách mới trong năm đầu")
    if customer.get("InternetService") not in (None, "No") and customer.get("TechSupport") == "No":
        points.append("tặng hỗ trợ kỹ thuật trong một thời gian")
    if customer.get("InternetService") == "Fiber optic":
        points.append("kiểm tra chất lượng đường truyền cáp quang")
    if not points:
        points.append("hỏi nhu cầu và mức hài lòng với gói cước hiện tại")
    return "Nên liên hệ trong đợt này. Nội dung gợi ý: " + "; ".join(points[:3]) + "."


def is_model_loaded():
    """Check if model is loaded."""
    return _pipeline is not None
