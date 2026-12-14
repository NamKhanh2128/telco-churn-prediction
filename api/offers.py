"""
Retention offers: profile changes a retention call can propose, and the churn
probability the model predicts if the customer accepted one.

/predict lists every offer that applies to the customer; /batch gives each row
its best offer, the one with the lowest predicted probability, so the call
list says what to propose to whom.

The model was never trained on offers. The change in probability is the
association it learned from the profiles (two-year contracts churn less, for
example), not a measured effect of the offer.
"""

from api.predict import predict_many

# An offer is suggested only if the model's probability drops by at least this much.
MIN_DROP = 0.01

OFFERS = (
    {
        "code": "contract_one_year",
        "label": "Chuyển sang hợp đồng 1 năm",
        "applies": lambda c: c["Contract"] == "Month-to-month",
        "change": {"Contract": "One year"},
    },
    {
        "code": "contract_two_year",
        "label": "Chuyển sang hợp đồng 2 năm",
        "applies": lambda c: c["Contract"] != "Two year",
        "change": {"Contract": "Two year"},
    },
    {
        "code": "tech_support",
        "label": "Tặng gói hỗ trợ kỹ thuật",
        "applies": lambda c: c["InternetService"] != "No" and c["TechSupport"] == "No",
        "change": {"TechSupport": "Yes"},
    },
    {
        "code": "online_security",
        "label": "Tặng gói bảo mật trực tuyến",
        "applies": lambda c: c["InternetService"] != "No" and c["OnlineSecurity"] == "No",
        "change": {"OnlineSecurity": "Yes"},
    },
    {
        "code": "auto_payment",
        "label": "Chuyển sang thanh toán tự động",
        "applies": lambda c: c["PaymentMethod"] in ("Electronic check", "Mailed check"),
        "change": {"PaymentMethod": "Bank transfer (automatic)"},
    },
)


def evaluate_offers(customers, probabilities):
    """Applicable offers of each customer, lowest predicted probability first.

    ``customers`` are input dicts (CustomerInput.model_dump()) and
    ``probabilities`` their churn probabilities. Every variant of every
    customer is scored in one call to the model. Returns one list per customer
    of {"code", "label", "churn_probability", "change"}, where change is the
    predicted probability minus the customer's own.
    """
    customers = list(customers)
    variants, owners = [], []
    for index, customer in enumerate(customers):
        for offer in OFFERS:
            if offer["applies"](customer):
                variants.append({**customer, **offer["change"]})
                owners.append((index, offer))

    result = [[] for _ in customers]
    if variants:
        for (index, offer), p in zip(owners, predict_many(variants)):
            p = float(p)
            result[index].append({
                "code": offer["code"],
                "label": offer["label"],
                "churn_probability": round(p, 6),
                "change": round(p - float(probabilities[index]), 6),
            })
    for offers in result:
        offers.sort(key=lambda o: o["churn_probability"])
    return result


def best_offer(offers):
    """The first offer (lowest probability) if it lowers the probability by MIN_DROP, else None."""
    if offers and offers[0]["change"] <= -MIN_DROP:
        return offers[0]
    return None
