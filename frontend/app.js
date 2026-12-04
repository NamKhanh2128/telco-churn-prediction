/**
 * Telco Churn Predictor — Frontend Logic
 *
 * Handles:
 * - Form submission → POST /predict → probability, risk level (mức rủi ro), action,
 *   reason, top factors, recommendation
 * - "Khách mẫu" buttons: fill the form with a sample customer from GET /samples
 * - URL ?sample=high|low: fill the form and predict on load (live demo, screenshots)
 * - GET /health → contact policy legend; warning when the model is not loaded
 * - Error handling and loading states
 *
 * Screenshot scripts can wait for <body data-state="done">; data-tier holds
 * high / medium / low. States: idle, loading, done, error.
 */

const API_BASE = window.location.origin;
const INT_FIELDS = ["tenure", "SeniorCitizen"];
const FLOAT_FIELDS = ["MonthlyCharges", "TotalCharges"];
const IMPORTANCE_LABELS = { high: "cao", medium: "vừa", low: "thấp" };
// The probability and the cutoffs are shown with the same 2 decimals (as in the tier reason
// from api/predict.py), so a shown probability can look equal to a cutoff it is below only
// within 0.01 percentage points of that cutoff.
const PCT_DIGITS = 2;

// ─── DOM Elements ───────────────────────────────────
const form = document.getElementById("predict-form");
const btnPredict = document.getElementById("btn-predict");
const btnText = btnPredict.querySelector(".btn-text");
const btnLoading = btnPredict.querySelector(".btn-loading");

const placeholderSection = document.getElementById("placeholder-section");
const resultSection = document.getElementById("result-section");
const probabilityValue = document.getElementById("probability-value");
const riskBadge = document.getElementById("risk-badge");
const actionText = document.getElementById("action-text");
const tierReason = document.getElementById("tier-reason");
const staleNote = document.getElementById("stale-note");
const factorsSection = document.getElementById("factors-section");
const factorsList = document.getElementById("factors-list");
const recommendationText = document.getElementById("recommendation-text");

const policyLegend = document.getElementById("policy-legend");
const policyNote = document.getElementById("policy-note");

const noticeBanner = document.getElementById("notice-banner");
const errorBanner = document.getElementById("error-banner");
const errorText = document.getElementById("error-text");

let samplesPromise = null;

// ─── Events ─────────────────────────────────────────
form.addEventListener("submit", (e) => {
    e.preventDefault();
    predict();
});
form.addEventListener("input", markStale);
form.addEventListener("change", markStale);

document.querySelectorAll("[data-sample]").forEach((button) => {
    button.addEventListener("click", async () => {
        hideError();
        try {
            await fillSample(button.dataset.sample);
        } catch (err) {
            showError(err.message);
        }
    });
});

loadHealth();
runSampleFromUrl();

// ─── Samples ────────────────────────────────────────
async function runSampleFromUrl() {
    const name = new URLSearchParams(window.location.search).get("sample");
    if (!name) return;
    try {
        await fillSample(name);
        await predict({ instant: true });
    } catch (err) {
        document.body.dataset.state = "error";
        showError(err.message);
    }
}

function getSamples() {
    if (!samplesPromise) {
        samplesPromise = fetchJson("/samples").catch((err) => {
            samplesPromise = null; // retry on the next click
            throw err;
        });
    }
    return samplesPromise;
}

async function fillSample(name) {
    const samples = await getSamples();
    const sample = samples[name];
    if (!sample) {
        throw new Error(`Không có khách mẫu "${name}". Dùng ?sample=high hoặc ?sample=low.`);
    }
    for (const [key, value] of Object.entries(sample)) {
        const field = form.elements.namedItem(key);
        if (!field) continue; // TotalCharges: accepted by the API, not used by the model, not in the form
        field.value = String(value);
        if (field.value !== String(value)) {
            throw new Error(`Giá trị mẫu "${value}" không có trong ô ${key}.`);
        }
    }
    markStale();
}

// ─── Predict ────────────────────────────────────────
function collectForm() {
    const data = {};
    for (const [key, value] of new FormData(form).entries()) {
        if (INT_FIELDS.includes(key)) {
            data[key] = parseInt(value, 10);
        } else if (FLOAT_FIELDS.includes(key)) {
            data[key] = parseFloat(value);
        } else {
            data[key] = value;
        }
    }
    return data;
}

async function predict({ instant = false } = {}) {
    const data = collectForm();

    // UI: loading state
    setLoading(true);
    hideError();
    document.body.dataset.state = "loading";

    try {
        const result = await fetchJson("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data),
        });
        displayResult(result, instant);
    } catch (err) {
        document.body.dataset.state = "error";
        showError(err.message);
    } finally {
        setLoading(false);
    }
}

// ─── Display Result ─────────────────────────────────
function displayResult(result, instant) {
    const tier = result.tier;

    // Probability, coloured by risk level
    probabilityValue.textContent = formatPct(result.churn_probability, PCT_DIGITS);
    probabilityValue.className = `probability-value tier-${tier}`;

    // Risk level badge, action and the reason under the policy
    riskBadge.className = `risk-badge risk-${tier}`;
    riskBadge.textContent = `Mức rủi ro: ${result.tier_label}`;
    actionText.className = `action-text action-${tier}`;
    actionText.textContent = result.action;
    tierReason.textContent = result.tier_reason;

    renderFactors(result.top_factors || []);
    recommendationText.textContent = result.recommendation;
    renderPolicy(result.policy);

    placeholderSection.hidden = true;
    resultSection.hidden = false;
    resultSection.classList.remove("stale");
    staleNote.hidden = true;
    document.body.dataset.tier = tier;
    document.body.dataset.state = "done";

    // Scroll only when the result is out of sight (one-column layout on small screens)
    const top = resultSection.getBoundingClientRect().top;
    if (top < 0 || top > window.innerHeight * 0.6) {
        resultSection.scrollIntoView({ behavior: instant ? "auto" : "smooth", block: "start" });
    }
}

function renderFactors(factors) {
    factorsList.replaceChildren(
        ...factors.map((factor) => {
            const item = el("div", `factor-item impact-${factor.impact}`);
            item.append(
                el("span", "factor-name", featureLabel(factor.feature)),
                el("span", "factor-value", formatValue(factor.feature, factor.value)),
                el(
                    "span",
                    `factor-impact impact-${factor.impact}`,
                    `quan trọng ${IMPORTANCE_LABELS[factor.impact] || factor.impact}`,
                ),
            );
            return item;
        }),
    );
    factorsSection.hidden = factors.length === 0;
}

// ─── Policy ─────────────────────────────────────────
async function loadHealth() {
    try {
        const health = await fetchJson("/health");
        renderPolicy(health.policy);
        if (!health.model_loaded) {
            showNotice(
                "Chưa nạp được model (models/rf_best.joblib): tạo lại bằng python -m src.train --tune --with-shap " +
                    "(xem models/README.md) rồi khởi động lại API. models/policy.json chỉ khớp với model này.",
            );
        }
    } catch (err) {
        policyNote.textContent = "Không tải được chính sách liên hệ.";
        showError(err.message);
    }
}

function renderPolicy(policy) {
    if (!policy) return;
    const high = formatPct(policy.high_cutoff, PCT_DIGITS);
    const medium = formatPct(policy.medium_cutoff, PCT_DIGITS);
    const rows = policy.fallback
        ? [["high", `p ≥ ${high}`], ["low", `p < ${high}`]]
        : [["high", `p ≥ ${high}`], ["medium", `${medium} ≤ p < ${high}`], ["low", `p < ${medium}`]];

    policyLegend.replaceChildren(
        ...rows.map(([code, rule]) => {
            const row = el("div", "legend-row");
            row.append(
                el("span", `risk-badge risk-${code}`, policy.tiers[code].label),
                el("span", "legend-rule", rule),
                el("span", "legend-action", policy.tiers[code].action),
            );
            return row;
        }),
    );

    if (policy.fallback) {
        policyNote.textContent = policy.note || "Đang dùng chính sách dự phòng một ngưỡng.";
        policyNote.classList.add("warning");
    } else {
        const k = formatPct(policy.k, 0);
        policyNote.textContent =
            `Chính sách top-k, ngân sách liên hệ k = ${k}: liên hệ ${k} khách có xác suất rời mạng ` +
            `cao nhất. Hai mốc cắt là phân vị ${formatPct(1 - policy.k, 0)} và ` +
            `${formatPct(1 - 2 * policy.k, 0)} của xác suất do mô hình dự đoán trên tập validation. ` +
            "k là giả định về ngân sách, không chọn theo chi phí.";
        policyNote.classList.remove("warning");
    }
}

// ─── Helpers ────────────────────────────────────────
async function fetchJson(path, options) {
    let response;
    try {
        response = await fetch(`${API_BASE}${path}`, options);
    } catch {
        throw new Error("Không kết nối được API. Máy chủ có đang chạy không?");
    }
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
        throw new Error(describeError(body.detail) || `Lỗi máy chủ: ${response.status}`);
    }
    return body;
}

function describeError(detail) {
    if (!detail) return "";
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
        // FastAPI 422: [{loc: ["body", "tenure"], msg: "..."}, ...]
        return detail
            .map((d) => `${(d.loc || []).slice(1).join(".") || "dữ liệu"}: ${d.msg}`)
            .join("; ");
    }
    return JSON.stringify(detail);
}

function formatPct(share, digits = 1) {
    // 0.5352 → "53,5%" (decimal comma, as in the report)
    return `${(share * 100).toFixed(digits).replace(".", ",")}%`;
}

function featureLabel(name) {
    const label = document.querySelector(`label[for="${name}"] .label-text`);
    return label ? label.textContent : name;
}

function formatValue(feature, value) {
    const field = form.elements.namedItem(feature);
    if (field && field.tagName === "SELECT") {
        const option = Array.from(field.options).find((o) => o.value === value);
        if (option) return option.textContent;
    }
    if (feature === "tenure") return `${value} tháng`;
    if (FLOAT_FIELDS.includes(feature) && !Number.isNaN(Number(value))) {
        return Number(value).toFixed(2).replace(".", ","); // the label carries the unit (USD)
    }
    return value;
}

function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
}

function markStale() {
    if (resultSection.hidden) return;
    resultSection.classList.add("stale");
    staleNote.hidden = false;
}

function setLoading(isLoading) {
    btnPredict.disabled = isLoading;
    btnText.hidden = isLoading;
    btnLoading.hidden = !isLoading;
}

function showNotice(message) {
    noticeBanner.textContent = message;
    noticeBanner.hidden = false;
}

function showError(message) {
    errorText.textContent = message || "Không kết nối được API. Máy chủ có đang chạy không?";
    errorBanner.hidden = false;
}

function hideError() {
    errorBanner.hidden = true;
}
