"""
Pydantic schemas for API request/response.

/predict response:
- churn_probability   calibrated probability of churn (0-1)
- tier                "high" / "medium" / "low" under the contact policy (models/policy.json)
- tier_label, action  "Cao" / "Nên liên hệ", "Trung bình" / "Theo dõi", "Thấp" / "Không cần liên hệ"
- contact             true iff tier == "high"
- tier_reason         one line that explains the tier under the policy
- top_factors         features the model relies on most (global importance), with the customer's values
- explanation         this customer's SHAP contributions (empty with ?explain=false)
- offers              retention offers that apply, with the predicted probability (api/offers.py)
- recommendation      next step that matches the tier
- policy              the policy that was applied (same as /health)

/batch scores a CSV of customers (one row per customer, IBM Telco columns) and
returns one row per valid customer plus the rows it rejected.

Categorical inputs take the values of the IBM Telco data only, and the service
columns must agree with each other (no "No internet service" add-on for an
internet customer, for example): the model's one-hot encoder would silently
ignore an unknown or inconsistent value and still return a probability.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

YesNo = Literal["Yes", "No"]
InternetAddon = Literal["Yes", "No", "No internet service"]

# Add-on services that only exist with an internet subscription.
INTERNET_ADDONS = (
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
)


class CustomerInput(BaseModel):
    """Input: customer profile features (IBM Telco columns)."""

    gender: Literal["Male", "Female"] = Field(..., examples=["Female"])
    SeniorCitizen: int = Field(..., ge=0, le=1, examples=[0])
    Partner: YesNo = Field(..., examples=["Yes"])
    Dependents: YesNo = Field(..., examples=["No"])
    tenure: int = Field(..., ge=0, le=1200, examples=[12], description="Months with the company")
    PhoneService: YesNo = Field(..., examples=["Yes"])
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(..., examples=["No"])
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(..., examples=["Fiber optic"])
    OnlineSecurity: InternetAddon = Field(..., examples=["No"])
    OnlineBackup: InternetAddon = Field(..., examples=["No"])
    DeviceProtection: InternetAddon = Field(..., examples=["No"])
    TechSupport: InternetAddon = Field(..., examples=["No"])
    StreamingTV: InternetAddon = Field(..., examples=["Yes"])
    StreamingMovies: InternetAddon = Field(..., examples=["Yes"])
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(..., examples=["Month-to-month"])
    PaperlessBilling: YesNo = Field(..., examples=["Yes"])
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)",
    ] = Field(..., examples=["Electronic check"])
    MonthlyCharges: float = Field(..., ge=0, le=10000, examples=[75.5])
    TotalCharges: Optional[float] = Field(
        None, ge=0, examples=[906.0],
        description="Optional; the deployed model does not use it (dropped as redundant)",
    )

    @model_validator(mode="after")
    def _services_agree(self):
        if (self.PhoneService == "No") != (self.MultipleLines == "No phone service"):
            raise ValueError(
                "MultipleLines phải là 'No phone service' khi và chỉ khi PhoneService là 'No'"
            )
        no_internet = self.InternetService == "No"
        wrong = [name for name in INTERNET_ADDONS
                 if (getattr(self, name) == "No internet service") != no_internet]
        if wrong:
            raise ValueError(
                f"{', '.join(wrong)} phải là 'No internet service' khi và chỉ khi InternetService là 'No'"
            )
        return self


class ChurnFactor(BaseModel):
    """A feature the model relies on, with the customer's value."""
    feature: str
    value: str
    impact: str = Field(..., description='"high", "medium" or "low": global importance relative to the top feature')


class Contribution(BaseModel):
    """SHAP contribution of one model input to this customer's score.

    ``contribution`` is on the forest's churn score before Platt calibration
    (see src/explain.py: explain_customer), so it explains the ranking and the
    direction, not points of the calibrated probability.
    """
    feature: str
    value: str
    contribution: float
    direction: Literal["increases_churn", "decreases_churn"]
    impact: str
    source_features: list[str] = Field(default_factory=list,
                                       description="Raw columns the feature is computed from")


class Offer(BaseModel):
    """A retention offer and the probability the model predicts if the customer accepted it.

    The model was not trained on offers: ``change`` is the association it
    learned from the profiles, not a measured effect of the offer.
    """
    code: str
    label: str
    churn_probability: float = Field(..., ge=0, le=1)
    change: float = Field(..., description="Predicted probability minus the customer's own")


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
    explanation: list[Contribution] = Field(
        default_factory=list, description="This customer's largest SHAP contributions (empty with ?explain=false)",
    )
    offers: list[Offer] = Field(
        default_factory=list,
        description="Retention offers that apply to the customer, lowest predicted probability first "
                    "(empty with ?explain=false)",
    )
    recommendation: str = Field(..., description="Next step that matches the tier")
    policy: PolicyInfo


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_version: Optional[str] = None
    policy: PolicyInfo


class BatchRow(BaseModel):
    """One scored customer of a batch, in file order."""
    row: int = Field(..., description="Line number of the customer in the CSV (header = line 1)")
    customer_id: str
    churn_probability: float = Field(..., ge=0, le=1)
    tier: Literal["high", "medium", "low"]
    offer: Optional[Offer] = Field(
        None, description="Offer with the lowest predicted probability, if it lowers it by at least 1 point",
    )
    customer: CustomerInput


class BatchError(BaseModel):
    """A CSV row that was not scored."""
    row: int
    customer_id: Optional[str] = None
    message: str


class BatchResponse(BaseModel):
    """Scores of every valid row and the rows that were rejected."""
    n_rows: int
    n_scored: int
    n_errors: int
    id_column: Optional[str] = Field(None, description="CSV column used as customer id, if any")
    ignored_columns: list[str] = Field(default_factory=list, description="CSV columns the model does not use")
    rows: list[BatchRow]
    errors: list[BatchError] = Field(default_factory=list, description="First rejected rows (at most 100)")
    policy: PolicyInfo
