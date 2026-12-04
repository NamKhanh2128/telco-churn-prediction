"""
Pydantic schemas for API request/response.

/predict response:
- churn_probability   calibrated probability of churn (0-1)
- tier                "high" / "medium" / "low" under the contact policy (models/policy.json)
- tier_label, action  "Cao" / "Nên liên hệ", "Trung bình" / "Theo dõi", "Thấp" / "Không cần liên hệ"
- contact             true iff tier == "high"
- tier_reason         one line that explains the tier under the policy
- top_factors         features the model relies on most, with the customer's values
- recommendation      next step that matches the tier
- policy              the policy that was applied (same as /health)
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class CustomerInput(BaseModel):
    """Input: customer profile features."""

    gender: str = Field(..., examples=["Male", "Female"])
    SeniorCitizen: int = Field(..., ge=0, le=1, examples=[0])
    Partner: str = Field(..., examples=["Yes", "No"])
    Dependents: str = Field(..., examples=["No"])
    tenure: int = Field(..., ge=0, examples=[12])
    PhoneService: str = Field(..., examples=["Yes"])
    MultipleLines: str = Field(..., examples=["No", "Yes", "No phone service"])
    InternetService: str = Field(..., examples=["Fiber optic", "DSL", "No"])
    OnlineSecurity: str = Field(..., examples=["No", "Yes", "No internet service"])
    OnlineBackup: str = Field(..., examples=["No", "Yes", "No internet service"])
    DeviceProtection: str = Field(..., examples=["No", "Yes", "No internet service"])
    TechSupport: str = Field(..., examples=["No", "Yes", "No internet service"])
    StreamingTV: str = Field(..., examples=["No", "Yes", "No internet service"])
    StreamingMovies: str = Field(..., examples=["No", "Yes", "No internet service"])
    Contract: str = Field(..., examples=["Month-to-month", "One year", "Two year"])
    PaperlessBilling: str = Field(..., examples=["Yes", "No"])
    PaymentMethod: str = Field(
        ...,
        examples=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    )
    MonthlyCharges: float = Field(..., ge=0, examples=[75.5])
    TotalCharges: Optional[float] = Field(
        None, ge=0, examples=[906.0],
        description="Optional; the deployed model does not use it (dropped as redundant)",
    )


class ChurnFactor(BaseModel):
    """A feature the model relies on, with the customer's value."""
    feature: str
    value: str
    impact: str = Field(..., description='"high", "medium" or "low": global importance relative to the top feature')


class TierInfo(BaseModel):
    """Label and action shown for one risk tier."""
    label: str
    action: str


class PolicyInfo(BaseModel):
    """Contact policy applied by the API."""
    name: str = Field(..., description='"top_k" (D4) or "threshold" (fallback without models/policy.json)')
    k: Optional[float] = Field(None, description="Contact budget: share of customers in the high tier")
    high_cutoff: float = Field(..., description="High tier (contact) iff probability >= high_cutoff")
    medium_cutoff: float = Field(..., description="Medium tier iff medium_cutoff <= probability < high_cutoff")
    scenario: Optional[str] = Field(None, description="Cost scenario recorded with the policy (D3)")
    commit: Optional[str] = Field(None, description="Commit of the run that computed the cutoffs")
    loaded_from: Optional[str] = Field(None, description="File the policy was read from")
    fallback: bool = Field(..., description="True when models/policy.json is missing")
    note: Optional[str] = Field(None, description="Why the fallback is used, if it is")
    tiers: dict[str, TierInfo]


class PredictionOutput(BaseModel):
    """Output: churn probability, risk tier and action under the contact policy."""

    churn_probability: float = Field(..., ge=0, le=1, description="Calibrated probability of churn (0-1)")
    tier: Literal["high", "medium", "low"] = Field(..., description="Risk tier under the contact policy")
    tier_label: str = Field(..., description="Cao, Trung bình or Thấp")
    action: str = Field(..., description="Nên liên hệ, Theo dõi or Không cần liên hệ")
    contact: bool = Field(..., description="Contact this customer (true iff tier is high)")
    tier_reason: str = Field(..., description="One line that explains the tier under the policy")
    top_factors: list[ChurnFactor] = Field(default_factory=list, description="Features the model relies on most")
    recommendation: str = Field(..., description="Next step that matches the tier")
    policy: PolicyInfo


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    policy: PolicyInfo
