"use strict";
/**
 * Cảnh báo rời mạng: web app of the churn API.
 *
 * Three screens (hash routes):
 *   #chien-dich   score a CSV (POST /batch), plan the contact budget, ranked list, export
 *   #khach-hang   one customer (POST /predict): probability, tier, SHAP explanation, what-if
 *   #mo-hinh      model card (GET /model-info)
 *
 * ?sample=high|low opens a sample customer and predicts on load (screenshots, tests).
 * Screenshot scripts can wait for <body data-state="done">; data-tier holds high / medium / low.
 *
 * Values from the API and from uploaded files are always inserted as text (textContent),
 * never as markup.
 */
{
  const API = window.location.origin;
  const PAGE_SIZE = 20;
  const PCT_DIGITS = 2; // probability and cutoffs share 2 decimals, as in the tier reason of the API

  // ─── Formatting (Vietnamese: 1.057 and 0,665) ─────────────────────
  const nf0 = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 0 });
  const num = (x) => nf0.format(Math.round(x));
  const dec = (x, d = 3) => Number(x).toFixed(d).replace(".", ",");
  const pct = (x, d = 1) => `${(x * 100).toFixed(d).replace(".", ",")}%`;
  const usd = (x) => `${x < 0 ? "−" : ""}${nf0.format(Math.abs(Math.round(x)))} USD`;
  const money = (x) => Number(x).toFixed(2).replace(".", ",");

  const ICONS = {
    high: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 2 20h20L12 3z" fill="currentColor"/><path d="M12 9v5M12 16.5v.5" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/></svg>',
    medium: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10" fill="currentColor"/><path d="M12 7v5.5l3.5 2" stroke="#fff" stroke-width="2.2" fill="none" stroke-linecap="round"/></svg>',
    low: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10" fill="currentColor"/><path d="m7.5 12.5 3 3 6-6.5" stroke="#fff" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    check: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>',
  };
  const TIER_ORDER = ["high", "medium", "low"];
  const DEFAULT_TIERS = { high: "Cao", medium: "Trung bình", low: "Thấp" };
  const CONTRACT_VI = { "Month-to-month": "Theo tháng", "One year": "1 năm", "Two year": "2 năm" };
  const ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"];
  const INT_FIELDS = ["tenure", "SeniorCitizen"];
  const FLOAT_FIELDS = ["MonthlyCharges"];
  const ENGINEERED = {
    charges_per_tenure: "Cước so với thâm niên",
    total_additional_services: "Số dịch vụ cộng thêm",
    streaming_services: "Số dịch vụ giải trí",
    security_support_services: "Bảo mật và hỗ trợ kỹ thuật",
    is_high_risk_contract: "Hợp đồng tháng, trả bằng séc điện tử",
    has_bundle: "Dùng cả Internet và điện thoại",
  };
  const MODEL_NAMES = {
    RandomForest: "Random Forest", LogReg: "Hồi quy logistic", SVM_Linear: "SVM tuyến tính",
    SVM_RBF: "SVM nhân RBF", KNN: "KNN", DecisionTree: "Cây quyết định",
  };
  // What-if scenarios of the customer screen: profile changes a retention call could offer.
  const SCENARIOS = [
    { label: "Chuyển sang hợp đồng 1 năm", when: (c) => c.Contract === "Month-to-month", change: { Contract: "One year" } },
    { label: "Chuyển sang hợp đồng 2 năm", when: (c) => c.Contract !== "Two year", change: { Contract: "Two year" } },
    { label: "Tặng gói hỗ trợ kỹ thuật", when: (c) => c.InternetService !== "No" && c.TechSupport === "No", change: { TechSupport: "Yes" } },
    { label: "Tặng gói bảo mật trực tuyến", when: (c) => c.InternetService !== "No" && c.OnlineSecurity === "No", change: { OnlineSecurity: "Yes" } },
    { label: "Chuyển sang thanh toán tự động", when: (c) => c.PaymentMethod === "Electronic check" || c.PaymentMethod === "Mailed check", change: { PaymentMethod: "Bank transfer (automatic)" } },
  ];
  const FALLBACK_SCENARIOS = [
    { id: "conservative", label: "Thận trọng", offer_cost: 50, miss_cost: 179.21 },
    { id: "moderate", label: "Trung bình", offer_cost: 30, miss_cost: 268.82 },
    { id: "optimistic", label: "Lạc quan", offer_cost: 20, miss_cost: 896.06 },
  ];

  const S = {
    policy: null, card: null, cardShown: false, scenarios: FALLBACK_SCENARIOS,
    rows: [], cum: new Float64Array(1), totalP: 0, totalRev: 0, tierCount: { high: 0, medium: 0, low: 0 },
    budgetN: 0, offer: 30, miss: 268.82, filter: "budget", query: "", page: 0,
    batchLoaded: false, customerShown: false, context: null, predictToken: 0,
  };

  // ─── DOM helpers ───────────────────────────────────────────────────
  const $ = (sel) => document.querySelector(sel);
  function h(tag, props, ...kids) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value == null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "icon") node.insertAdjacentHTML("afterbegin", ICONS[value]); // static markup only
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const kid of kids.flat()) if (kid != null && kid !== false) node.append(kid instanceof Node ? kid : String(kid));
    return node;
  }
  const SVGNS = "http://www.w3.org/2000/svg";
  function sv(tag, attrs, text) {
    const node = document.createElementNS(SVGNS, tag);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
    if (text != null) node.textContent = text;
    return node;
  }
  const tierLabel = (tier) => S.policy?.tiers?.[tier]?.label || DEFAULT_TIERS[tier];
  const badge = (tier, text) => h("span", { class: `badge ${tier}`, icon: tier }, text ?? tierLabel(tier));

  async function getJson(path, options) {
    let response;
    try {
      response = await fetch(API + path, options);
    } catch {
      throw new Error("Không kết nối được máy chủ. Kiểm tra mạng rồi thử lại.");
    }
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(describeError(body.detail) || `Lỗi máy chủ (${response.status}).`);
    return body;
  }
  function describeError(detail) {
    if (!detail) return "";
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail.map((d) => {
        const where = (d.loc || []).slice(1).join(".");
        const msg = String(d.msg || "").replace(/^Value error, /, "");
        return where ? `${where}: ${msg}` : msg;
      }).join("; ");
    }
    return JSON.stringify(detail);
  }
  function notice(message) {
    const box = $("#notice");
    box.textContent = message || "";
    box.hidden = !message;
  }

  // ─── Tooltip ───────────────────────────────────────────────────────
  const tip = $("#tip");
  function showTip(event, lines) {
    tip.replaceChildren(...lines.map((line, i) => h("div", i === 0 ? { style: "font-weight:600" } : null, line)));
    tip.hidden = false;
    const x = Math.min(event.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    const y = Math.min(event.clientY + 14, window.innerHeight - tip.offsetHeight - 8);
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }
  const hideTip = () => { tip.hidden = true; };

  // ─── Routing ───────────────────────────────────────────────────────
  const ROUTES = { "chien-dich": "campaign", "khach-hang": "customer", "mo-hinh": "model" };
  function route() {
    const view = ROUTES[location.hash.slice(1)] || "campaign";
    for (const name of ["campaign", "customer", "model"]) $(`#view-${name}`).hidden = name !== view;
    document.querySelectorAll(".tabs a").forEach((a) => {
      if (a.dataset.tab === view) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    document.body.dataset.view = view;
    hideTip();
    if (view === "campaign" && !S.batchLoaded) loadDemo();
    if (view === "customer" && !S.customerShown) {
      S.customerShown = true;
      fillSample("high").then(() => predict({ instant: true })).catch((e) => notice(e.message));
    }
    if (view === "model") showModelCard();
  }
  window.addEventListener("hashchange", () => { route(); window.scrollTo(0, 0); });

  // ─── Health and model card ─────────────────────────────────────────
  const ready = (async () => {
    const status = $("#status");
    try {
      const health = await getJson("/health");
      S.policy = health.policy;
      if (health.model_loaded) {
        status.className = "status ok";
        $("#status-text").textContent = `Mô hình ${health.model_version || ""} sẵn sàng`.replace("  ", " ");
      } else {
        status.className = "status bad";
        $("#status-text").textContent = "Chưa nạp mô hình";
        notice("Máy chủ chưa nạp được mô hình (models/rf_best.joblib), nên chưa chấm điểm được. Xem models/README.md.");
      }
    } catch (e) {
      status.className = "status bad";
      $("#status-text").textContent = "Mất kết nối";
      notice(e.message);
    }
    try {
      S.card = await getJson("/model-info");
      if (S.card.cost_scenarios?.rows?.length) S.scenarios = S.card.cost_scenarios.rows;
    } catch { /* the card only feeds the model screen and the cost presets */ }
    const moderate = S.scenarios.find((s) => s.id === (S.policy?.scenario || "moderate")) || S.scenarios[0];
    S.offer = moderate.offer_cost;
    S.miss = moderate.miss_cost;
    renderScenarioButtons();
  })();

  // ─── Campaign: scoring a file ──────────────────────────────────────
  const fileInput = $("#file-input");
  fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    if (file) uploadFile(file);
    fileInput.value = "";
  });
  $("#btn-upload").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
  });
  $("#btn-demo").addEventListener("click", () => loadDemo());

  async function loadDemo() {
    S.batchLoaded = true;
    try {
      const response = await fetch("/static/data/khach_hang_mau.csv");
      if (!response.ok) throw new Error("Không tải được dữ liệu mẫu.");
      await scoreFile(await response.arrayBuffer(), { demo: true, name: "khach_hang_mau.csv" });
    } catch (e) {
      $("#batch-source").textContent = "Chưa có dữ liệu. Tải lên một file CSV để bắt đầu.";
      notice(e.message);
    }
  }
  async function uploadFile(file) {
    if (!/\.csv$/i.test(file.name) && file.type !== "text/csv") {
      notice(`"${file.name}" không phải file CSV.`);
      return;
    }
    await scoreFile(await file.arrayBuffer(), { demo: false, name: file.name });
  }
  async function scoreFile(buffer, { demo, name }) {
    await ready;
    const buttons = [$("#btn-demo"), $("#btn-export")];
    buttons.forEach((b) => { b.disabled = true; });
    $("#btn-upload").setAttribute("aria-disabled", "true");
    $("#batch-source").textContent = `Đang chấm điểm ${name}…`;
    try {
      const body = await getJson("/batch", { method: "POST", headers: { "Content-Type": "text/csv" }, body: buffer });
      notice("");
      applyBatch(body, demo, name);
    } catch (e) {
      $("#batch-source").textContent = S.rows.length
        ? "Không chấm được file mới; đang giữ kết quả trước đó."
        : "Chưa có dữ liệu. Tải lên một file CSV để bắt đầu.";
      notice(`Không chấm điểm được ${name}: ${e.message}`);
    } finally {
      buttons.forEach((b) => { b.disabled = false; });
      $("#btn-upload").removeAttribute("aria-disabled");
    }
  }

  function applyBatch(body, demo, name) {
    if (body.policy) S.policy = body.policy;
    const rows = body.rows.map((r) => ({ ...r, p: r.churn_probability }));
    rows.sort((a, b) => b.p - a.p);
    rows.forEach((r, i) => { r.rank = i + 1; });
    S.rows = rows;
    S.cum = new Float64Array(rows.length + 1);
    S.totalRev = 0;
    S.tierCount = { high: 0, medium: 0, low: 0 };
    rows.forEach((r, i) => {
      S.cum[i + 1] = S.cum[i] + r.p;
      S.totalRev += r.p * r.customer.MonthlyCharges;
      S.tierCount[r.tier] += 1;
    });
    S.totalP = S.cum[rows.length];

    const parts = [demo
      ? `Dữ liệu mẫu: ${num(rows.length)} khách của tập test IBM Telco, mô hình chưa thấy khi huấn luyện.`
      : `File ${name}: ${num(body.n_scored)} khách được chấm điểm.`];
    if (body.ignored_columns?.length) parts.push(`Bỏ qua cột không dùng: ${body.ignored_columns.join(", ")}.`);
    $("#batch-source").textContent = parts.join(" ");
    renderBatchErrors(body);

    S.filter = "budget";
    S.query = "";
    S.page = 0;
    $("#search").value = "";
    setBudget(Math.round(rows.length * (S.policy?.k || 0.2)));
    renderKpis();
    renderTierSplit();
    drawDist();
  }

  function renderBatchErrors(body) {
    const box = $("#batch-errors");
    if (!body.n_errors) {
      box.hidden = true;
      return;
    }
    const more = body.n_errors > body.errors.length ? h("li", null, `… và ${num(body.n_errors - body.errors.length)} dòng khác.`) : null;
    box.replaceChildren(h("details", null,
      h("summary", null, `${num(body.n_errors)} dòng không chấm được và đã bị bỏ qua`),
      h("ul", null, body.errors.map((e) => h("li", null, `Dòng ${e.row}${e.customer_id ? ` (${e.customer_id})` : ""}: ${e.message}`)), more)));
    box.hidden = false;
  }

  function renderKpis() {
    const n = S.rows.length;
    $("#kpi-n").textContent = num(n);
    $("#kpi-n-s").textContent = "khách trong file";
    $("#kpi-churn").textContent = num(S.totalP);
    $("#kpi-churn-s").textContent = `${pct(S.totalP / n)} số khách, tổng xác suất đã hiệu chỉnh`;
    $("#kpi-rev").textContent = usd(S.totalRev);
    $("#kpi-rev-s").textContent = "mỗi tháng, theo xác suất rời mạng × cước";
    $("#kpi-high").textContent = num(S.tierCount.high);
    $("#kpi-high-s").textContent = `${pct(S.tierCount.high / n)} số khách, xác suất từ ${pct(S.policy.high_cutoff, 1)}`;
  }

  // ─── Campaign: budget planner ──────────────────────────────────────
  const range = $("#budget-range");
  const budgetInput = $("#budget-n");
  range.addEventListener("input", () => setBudget(Math.round((Number(range.value) / 100) * S.rows.length)));
  budgetInput.addEventListener("change", () => setBudget(parseInt(budgetInput.value, 10) || 0));
  $("#btn-best").addEventListener("click", () => setBudget(bestBudget().n));
  $("#cost-offer").addEventListener("input", (e) => { S.offer = Math.max(0, Number(e.target.value) || 0); costChanged(); });
  $("#cost-miss").addEventListener("input", (e) => { S.miss = Math.max(0, Number(e.target.value) || 0); costChanged(); });

  function renderScenarioButtons() {
    const seg = $("#scenario-seg");
    seg.replaceChildren(...S.scenarios.map((s) => h("button", {
      type: "button", "data-id": s.id,
      onclick: () => { S.offer = s.offer_cost; S.miss = s.miss_cost; costChanged(); },
    }, s.label)));
    costChanged({ redraw: false });
  }
  function costChanged({ redraw = true } = {}) {
    const offer = $("#cost-offer");
    const miss = $("#cost-miss");
    if (document.activeElement !== offer) offer.value = S.offer;
    if (document.activeElement !== miss) miss.value = S.miss;
    for (const b of $("#scenario-seg").children) {
      const s = S.scenarios.find((x) => x.id === b.dataset.id);
      b.setAttribute("aria-pressed", String(s.offer_cost === S.offer && s.miss_cost === S.miss));
    }
    if (redraw && S.rows.length) { renderOutcome(); drawNet(); }
  }

  // Expected net benefit of calling the n customers with the highest probability:
  // expected churners reached × value kept per churner − n × offer cost (report, mục 4.4).
  const netOf = (n) => S.cum[n] * S.miss - n * S.offer;
  function bestBudget() {
    let best = { n: 0, net: 0 };
    for (let n = 1; n <= S.rows.length; n += 1) {
      const v = netOf(n);
      if (v > best.net) best = { n, net: v };
    }
    return best;
  }

  function setBudget(n) {
    const total = S.rows.length;
    S.budgetN = Math.max(0, Math.min(total, Math.round(n)));
    range.value = total ? Math.max(1, Math.round((S.budgetN / total) * 100)) : 20;
    budgetInput.max = total;
    budgetInput.value = S.budgetN;
    $("#budget-pct").textContent = total ? pct(S.budgetN / total, 0) : "—";
    if (S.filter === "budget") S.page = 0;
    renderOutcome();
    drawNet();
    renderFilters();
    renderList();
  }

  function renderOutcome() {
    const n = S.budgetN;
    const caught = S.cum[n];
    const net = netOf(n);
    const best = bestBudget();
    $("#out-caught").textContent = num(caught);
    $("#out-caught-s").textContent = `${pct(S.totalP ? caught / S.totalP : 0, 0)} số khách rời dự kiến`;
    $("#out-prec").textContent = n ? pct(caught / n) : "—";
    $("#out-cost").textContent = usd(n * S.offer);
    $("#out-cost-s").textContent = `${num(n)} khách × ${num(S.offer)} USD`;
    const netEl = $("#out-net");
    netEl.textContent = usd(net);
    netEl.classList.toggle("neg", net < 0);
    $("#out-net-s").textContent = best.n === n
      ? "đang ở mức cao nhất của kịch bản này"
      : `cao nhất ${usd(best.net)} khi gọi ${num(best.n)} khách`;
  }

  // ─── Charts ────────────────────────────────────────────────────────
  function niceStep(span, count) {
    const raw = span / Math.max(1, count);
    const mag = 10 ** Math.floor(Math.log10(raw || 1));
    const norm = raw / mag;
    return (norm >= 5 ? 10 : norm >= 2 ? 5 : norm >= 1 ? 2 : 1) * mag;
  }

  function drawNet() {
    const box = $("#chart-net");
    const W = box.clientWidth;
    const H = box.clientHeight;
    const n = S.rows.length;
    if (!W || !n) return;
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}` });
    const L = 66, R = 14, T = 16, B = 26;
    const stride = Math.max(1, Math.ceil(n / 400));
    const pts = [];
    for (let i = 0; i <= n; i += stride) pts.push([i, netOf(i)]);
    if (pts[pts.length - 1][0] !== n) pts.push([n, netOf(n)]);
    const best = bestBudget();
    const values = pts.map((p) => p[1]).concat(best.net, 0);
    let lo = Math.min(...values);
    let hi = Math.max(...values);
    if (hi - lo < 1) hi = lo + 1;
    const step = niceStep(hi - lo, 4);
    lo = Math.floor(lo / step) * step;
    hi = Math.ceil(hi / step) * step;
    const x = (i) => L + (i / n) * (W - L - R);
    const y = (v) => T + ((hi - v) / (hi - lo)) * (H - T - B);

    for (let v = lo; v <= hi + step / 2; v += step) {
      svg.append(sv("line", { class: v === 0 ? "zero" : "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }));
      svg.append(sv("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, num(v)));
    }
    for (const share of [0, 0.25, 0.5, 0.75, 1]) {
      svg.append(sv("text", { x: x(share * n), y: H - 6, "text-anchor": share === 0 ? "start" : share === 1 ? "end" : "middle" }, pct(share, 0)));
    }
    const d = pts.map(([i, v], k) => `${k ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
    svg.append(sv("path", { class: "area", d: `${d}L${x(n)},${y(0)}L${x(0)},${y(0)}Z` }));
    svg.append(sv("path", { class: "line", d }));

    const nowX = x(S.budgetN);
    svg.append(sv("line", { class: "now", x1: nowX, x2: nowX, y1: T, y2: H - B }));
    svg.append(sv("circle", { class: "now-dot", cx: nowX, cy: y(netOf(S.budgetN)), r: 5 }));
    if (best.n > 0) {
      const bx = x(best.n);
      const by = y(best.net);
      svg.append(sv("circle", { class: "best", cx: bx, cy: by, r: 5 }));
      const right = bx < W * 0.62;
      svg.append(sv("text", { class: "lbl", x: bx + (right ? 10 : -10), y: Math.max(T + 10, by - 8), "text-anchor": right ? "start" : "end" }, `Cao nhất ${usd(best.net)}`));
    }
    const cross = sv("line", { class: "cross", y1: T, y2: H - B, visibility: "hidden" });
    svg.append(cross);
    const hit = sv("rect", { class: "hit click", x: L, y: T, width: W - L - R, height: H - T - B });
    const at = (event) => {
      const rect = svg.getBoundingClientRect();
      const px = ((event.clientX - rect.left) / rect.width) * W;
      return Math.max(0, Math.min(n, Math.round(((px - L) / (W - L - R)) * n)));
    };
    hit.addEventListener("pointermove", (event) => {
      const i = at(event);
      cross.setAttribute("x1", x(i));
      cross.setAttribute("x2", x(i));
      cross.setAttribute("visibility", "visible");
      showTip(event, [`Gọi ${num(i)} khách (${pct(i / n, 0)})`, `Lợi ích ròng ${usd(netOf(i))}`, `Bắt được khoảng ${num(S.cum[i])} khách rời`]);
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
    hit.addEventListener("click", (event) => setBudget(at(event)));
    svg.append(hit);
    box.replaceChildren(svg);
  }

  function drawDist() {
    const box = $("#chart-dist");
    const W = box.clientWidth;
    const H = box.clientHeight;
    if (!W || !S.rows.length || !S.policy) return;
    const bins = 20;
    const counts = new Array(bins).fill(0);
    for (const r of S.rows) counts[Math.min(bins - 1, Math.floor(r.p * bins))] += 1;
    const L = 40, R = 6, T = 26, B = 26;
    const top = Math.max(...counts);
    const step = niceStep(top, 4);
    const hi = Math.ceil(top / step) * step || 1;
    const x = (p) => L + p * (W - L - R);
    const y = (v) => T + ((hi - v) / hi) * (H - T - B);
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}` });
    const med = S.policy.medium_cutoff;
    const high = S.policy.high_cutoff;
    const zones = [["low", 0, med], ["medium", med, high], ["high", high, 1]];
    for (const [tier, a, b] of zones) {
      if (b <= a) continue;
      svg.append(sv("rect", { class: `zone ${tier}`, x: x(a), y: T - 20, width: x(b) - x(a), height: H - B - T + 20 }));
      if (x(b) - x(a) > 54) svg.append(sv("text", { class: "lbl", x: (x(a) + x(b)) / 2, y: T - 6, "text-anchor": "middle" }, tierLabel(tier)));
    }
    for (let v = 0; v <= hi; v += step) {
      svg.append(sv("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }));
      svg.append(sv("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, num(v)));
    }
    const bw = (W - L - R) / bins;
    counts.forEach((c, i) => {
      const rect = sv("rect", { class: "bar", x: x(i / bins) + 1, y: y(c), width: Math.max(1, bw - 2), height: Math.max(0, y(0) - y(c)), rx: 2 });
      const hit = sv("rect", { class: "hit", x: x(i / bins), y: T, width: bw, height: H - T - B });
      hit.addEventListener("pointermove", (event) => {
        rect.classList.add("on");
        showTip(event, [`${pct(i / bins, 0)} – ${pct((i + 1) / bins, 0)}`, `${num(c)} khách`]);
      });
      hit.addEventListener("pointerleave", () => { rect.classList.remove("on"); hideTip(); });
      svg.append(rect, hit);
    });
    for (const cut of [med, high]) svg.append(sv("line", { class: "cut", x1: x(cut), x2: x(cut), y1: T - 20, y2: H - B }));
    for (const share of [0, 0.25, 0.5, 0.75, 1]) {
      svg.append(sv("text", { x: x(share), y: H - 6, "text-anchor": share === 0 ? "start" : share === 1 ? "end" : "middle" }, pct(share, 0)));
    }
    box.replaceChildren(svg);
  }
  const charts = new ResizeObserver(() => { drawNet(); drawDist(); });
  charts.observe($("#chart-net"));
  charts.observe($("#chart-dist"));

  function renderTierSplit() {
    const n = S.rows.length;
    const p = S.policy;
    const rules = {
      high: `p ≥ ${pct(p.high_cutoff, 1)}`,
      medium: `${pct(p.medium_cutoff, 1)} ≤ p < ${pct(p.high_cutoff, 1)}`,
      low: `p < ${pct(p.medium_cutoff, 1)}`,
    };
    $("#tier-split").replaceChildren(...TIER_ORDER.filter((t) => !(p.fallback && t === "medium")).map((tier) => {
      const share = S.tierCount[tier] / n;
      return h("div", { class: "row", title: rules[tier] },
        badge(tier),
        h("div", { class: "track" }, h("div", { class: `fill ${tier}`, style: `width:${(share * 100).toFixed(1)}%` })),
        h("span", { class: "v" }, `${num(S.tierCount[tier])} · ${pct(share, 0)}`));
    }));
    $("#dist-sub").textContent = `Số khách theo xác suất rời mạng. Mốc cắt ${pct(p.medium_cutoff, 1)} và ${pct(p.high_cutoff, 1)} của chính sách chia khách thành ba mức rủi ro.`;
  }

  // ─── Campaign: ranked list ─────────────────────────────────────────
  const HEADERS = ["Hạng", "Mã khách hàng", "Xác suất rời mạng", "Mức rủi ro", "Hợp đồng", "Thâm niên", "Cước tháng", "Trong danh sách gọi"];
  $("#search").addEventListener("input", (e) => { S.query = e.target.value.trim().toLowerCase(); S.page = 0; renderList(); });

  function renderFilters() {
    const filters = [
      ["budget", "Trong danh sách gọi", S.budgetN],
      ["all", "Tất cả", S.rows.length],
      ...TIER_ORDER.filter((t) => S.tierCount[t] > 0).map((t) => [t, tierLabel(t), S.tierCount[t]]),
    ];
    $("#filter-seg").replaceChildren(...filters.map(([id, label, count]) => h("button", {
      type: "button", "aria-pressed": String(S.filter === id),
      onclick: () => { S.filter = id; S.page = 0; renderFilters(); renderList(); },
    }, label, h("span", { class: "c" }, num(count)))));
  }

  function visibleRows() {
    return S.rows.filter((r) => {
      if (S.filter === "budget" && r.rank > S.budgetN) return false;
      if (TIER_ORDER.includes(S.filter) && r.tier !== S.filter) return false;
      return !S.query || r.customer_id.toLowerCase().includes(S.query);
    });
  }

  function renderList() {
    const rows = visibleRows();
    const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
    S.page = Math.min(S.page, pages - 1);
    const slice = rows.slice(S.page * PAGE_SIZE, (S.page + 1) * PAGE_SIZE);
    const body = $("#list-body");
    if (!slice.length) {
      body.replaceChildren(h("tr", { class: "empty-row" }, h("td", { colspan: 8 },
        S.rows.length ? "Không có khách nào khớp bộ lọc." : "Chưa có dữ liệu.")));
    } else {
      body.replaceChildren(...slice.map((r) => {
        const c = r.customer;
        const cells = [
          h("td", { class: "rank" }, num(r.rank)),
          h("td", { class: "cid" }, r.customer_id),
          h("td", null, h("div", { class: "pbar" }, h("b", null, pct(r.p, 1)), h("span", null, h("i", { style: `width:${(r.p * 100).toFixed(1)}%` })))),
          h("td", null, badge(r.tier)),
          h("td", null, CONTRACT_VI[c.Contract] || c.Contract),
          h("td", { class: "num" }, `${num(c.tenure)} tháng`),
          h("td", { class: "num" }, `${money(c.MonthlyCharges)} USD`),
          h("td", null, r.rank <= S.budgetN ? h("span", { class: "in-list", icon: "check" }, "Gọi") : ""),
        ];
        cells.forEach((td, i) => { td.dataset.l = HEADERS[i]; });
        const open = () => openCustomer(r);
        return h("tr", { tabindex: 0, onclick: open, onkeydown: (e) => { if (e.key === "Enter") open(); } }, cells);
      }));
    }
    const from = rows.length ? S.page * PAGE_SIZE + 1 : 0;
    const to = Math.min(rows.length, (S.page + 1) * PAGE_SIZE);
    $("#pager").replaceChildren(
      h("span", null, rows.length ? `${num(from)}–${num(to)} trong ${num(rows.length)} khách` : ""),
      h("div", { class: "pbtns" },
        h("button", { type: "button", disabled: S.page === 0, "aria-label": "Trang trước", onclick: () => { S.page -= 1; renderList(); } }, "‹ Trước"),
        h("button", { type: "button", disabled: S.page >= pages - 1, "aria-label": "Trang sau", onclick: () => { S.page += 1; renderList(); } }, "Sau ›")));
  }

  $("#btn-export").addEventListener("click", () => {
    const rows = S.rows.filter((r) => r.rank <= S.budgetN);
    if (!rows.length) {
      notice("Danh sách gọi đang trống: tăng ngân sách liên hệ trước khi xuất.");
      return;
    }
    const head = ["hang", "ma_khach_hang", "xac_suat_roi_mang", "muc_rui_ro", "hop_dong", "tham_nien_thang", "cuoc_thang_usd", "thanh_toan", "internet"];
    const quote = (v) => (/[",\n;]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
    const lines = rows.map((r) => [r.rank, r.customer_id, r.p.toFixed(4), tierLabel(r.tier), r.customer.Contract,
      r.customer.tenure, r.customer.MonthlyCharges, r.customer.PaymentMethod, r.customer.InternetService].map(quote).join(","));
    const blob = new Blob(["﻿" + [head.join(","), ...lines].join("\r\n")], { type: "text/csv;charset=utf-8" });
    const today = new Date();
    const stamp = `${today.getFullYear()}-${String(today.getMonth() + 1).padStart(2, "0")}-${String(today.getDate()).padStart(2, "0")}`;
    const link = h("a", { href: URL.createObjectURL(blob), download: `danh_sach_lien_he_${stamp}.csv` });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  });

  // Drag and drop a CSV anywhere on the campaign screen.
  const drop = $("#drop");
  let dragDepth = 0;
  const isFileDrag = (e) => document.body.dataset.view === "campaign" && [...(e.dataTransfer?.types || [])].includes("Files");
  window.addEventListener("dragenter", (e) => { if (isFileDrag(e)) { dragDepth += 1; drop.hidden = false; } });
  window.addEventListener("dragleave", (e) => { if (isFileDrag(e) && --dragDepth <= 0) { dragDepth = 0; drop.hidden = true; } });
  window.addEventListener("dragover", (e) => { if (isFileDrag(e)) e.preventDefault(); });
  window.addEventListener("drop", (e) => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    dragDepth = 0;
    drop.hidden = true;
    const file = e.dataTransfer.files[0];
    if (file) uploadFile(file);
  });

  // ─── Customer analysis ─────────────────────────────────────────────
  const form = $("#predict-form");
  const F = form.elements;
  form.addEventListener("submit", (e) => { e.preventDefault(); predict(); });
  form.addEventListener("change", (e) => {
    if (e.target.name === "InternetService" || e.target.name === "PhoneService") syncServices();
    markStale();
  });
  form.addEventListener("input", markStale);
  document.querySelectorAll("[data-sample]").forEach((button) => {
    button.addEventListener("click", async () => {
      try {
        S.context = null;
        await fillSample(button.dataset.sample);
        await predict();
      } catch (e) {
        notice(e.message);
      }
    });
  });
  $("#btn-back").addEventListener("click", () => { location.hash = "#chien-dich"; });

  // The add-on services exist only with internet, extra lines only with phone (the API checks it too).
  function syncServices() {
    const noInternet = F.InternetService.value === "No";
    for (const name of ADDONS) {
      const field = F[name];
      field.querySelector('option[value="No internet service"]').hidden = !noInternet;
      if (noInternet) field.value = "No internet service";
      else if (field.value === "No internet service") field.value = "No";
      field.disabled = noInternet;
    }
    const noPhone = F.PhoneService.value === "No";
    F.MultipleLines.querySelector('option[value="No phone service"]').hidden = !noPhone;
    if (noPhone) F.MultipleLines.value = "No phone service";
    else if (F.MultipleLines.value === "No phone service") F.MultipleLines.value = "No";
    F.MultipleLines.disabled = noPhone;
  }

  let samplesPromise = null;
  async function fillSample(name) {
    samplesPromise ||= getJson("/samples").catch((e) => { samplesPromise = null; throw e; });
    const sample = (await samplesPromise)[name];
    if (!sample) throw new Error(`Không có khách mẫu "${name}". Dùng ?sample=high hoặc ?sample=low.`);
    fillForm(sample);
    setContext(null, name === "high" ? "Khách mẫu rủi ro cao" : "Khách mẫu rủi ro thấp");
  }
  function fillForm(customer) {
    F.InternetService.value = customer.InternetService;
    F.PhoneService.value = customer.PhoneService;
    syncServices();
    for (const [key, value] of Object.entries(customer)) {
      const field = F.namedItem(key);
      if (!field) continue; // TotalCharges: accepted by the API, not used by the model
      field.value = String(value);
    }
  }
  function setContext(row, title) {
    S.context = row;
    $("#btn-back").hidden = !row;
    $("#customer-title").textContent = row ? `Khách ${row.customer_id}` : title || "Phân tích một khách hàng";
    $("#customer-lede").textContent = row
      ? `Hạng ${num(row.rank)} trên ${num(S.rows.length)} khách của file, ${row.rank <= S.budgetN ? "nằm" : "không nằm"} trong danh sách gọi hiện tại.`
      : "Nhập hồ sơ hoặc chọn khách mẫu, rồi bấm Phân tích. Kết quả cập nhật cả giải thích và kịch bản giữ chân.";
  }
  function openCustomer(row) {
    S.customerShown = true;
    fillForm(row.customer);
    setContext(row);
    location.hash = "#khach-hang";
    predict({ instant: true });
  }

  function collectForm() {
    const data = {};
    for (const field of form.querySelectorAll("select, input")) {
      if (!field.name) continue;
      if (INT_FIELDS.includes(field.name)) data[field.name] = parseInt(field.value, 10);
      else if (FLOAT_FIELDS.includes(field.name)) data[field.name] = parseFloat(field.value);
      else data[field.name] = field.value;
    }
    return data;
  }

  function markStale() {
    const result = $("#result");
    if (result.hidden) return;
    result.classList.add("stale-on");
    $("#stale-note").hidden = false;
  }

  async function predict({ instant = false } = {}) {
    await ready;
    const token = ++S.predictToken;
    const data = collectForm();
    const button = $("#btn-predict");
    button.disabled = true;
    button.querySelector(".btn-text").hidden = true;
    button.querySelector(".btn-loading").hidden = false;
    document.body.dataset.state = "loading";
    try {
      const result = await getJson("/predict", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
      });
      if (token !== S.predictToken) return;
      notice("");
      renderResult(result, data, instant);
      whatIf(data, result.churn_probability, token);
    } catch (e) {
      if (token !== S.predictToken) return;
      document.body.dataset.state = "error";
      notice(e.message);
    } finally {
      button.disabled = false;
      button.querySelector(".btn-text").hidden = false;
      button.querySelector(".btn-loading").hidden = true;
    }
  }

  function renderResult(r, data, instant) {
    const policy = r.policy || S.policy;
    S.policy = policy;
    const prob = $("#probability-value");
    prob.textContent = pct(r.churn_probability, PCT_DIGITS);
    prob.className = `hero-v ${r.tier}`;
    const tierBadge = $("#risk-badge");
    tierBadge.className = `badge ${r.tier}`;
    tierBadge.replaceChildren();
    tierBadge.insertAdjacentHTML("afterbegin", ICONS[r.tier]);
    tierBadge.append(`Mức rủi ro: ${r.tier_label}`);
    $("#action-text").textContent = r.action;
    $("#tier-reason").textContent = r.tier_reason;

    const zones = document.querySelectorAll("#scale .z");
    const med = policy.medium_cutoff;
    const high = policy.high_cutoff;
    zones[0].style.width = `${med * 100}%`;
    zones[1].style.width = `${(high - med) * 100}%`;
    zones[2].style.width = `${(1 - high) * 100}%`;
    $("#scale-marker").style.left = `${r.churn_probability * 100}%`;
    const ticks = [[0, "0%"], [med, pct(med, 1)], [high, pct(high, 1)], [1, "100%"]];
    $("#scale-ticks").replaceChildren(...ticks.filter(([v], i) => i === 0 || v !== ticks[i - 1][0])
      .map(([v, text]) => h("span", { style: `left:${v * 100}%` }, text)));

    renderContributions(r.explanation || [], data);
    $("#recommendation-text").textContent = r.recommendation;

    $("#result-empty").hidden = true;
    const result = $("#result");
    result.hidden = false;
    result.classList.remove("stale-on");
    $("#stale-note").hidden = true;
    document.body.dataset.tier = r.tier;
    document.body.dataset.state = "done";
    if (window.innerWidth < 1060) {
      const top = result.getBoundingClientRect().top;
      if (top < 0 || top > window.innerHeight * 0.6) result.scrollIntoView({ behavior: instant ? "auto" : "smooth", block: "start" });
    }
  }

  function optionText(name, value) {
    const field = F.namedItem(name);
    if (field?.tagName === "SELECT") {
      const option = [...field.options].find((o) => o.value === String(value));
      if (option) return option.textContent;
    }
    return String(value);
  }
  function featureLabel(name) {
    if (ENGINEERED[name]) return ENGINEERED[name];
    const label = document.querySelector(`label[for="${name}"] .label-text`);
    return label ? label.textContent : name;
  }
  function featureValue(name, value, data) {
    const n = Number(value);
    switch (name) {
      case "tenure": return `${num(n)} tháng`;
      case "MonthlyCharges": return `${money(n)} USD`;
      case "charges_per_tenure": return `${money(data.MonthlyCharges)} USD cước, ${num(data.tenure)} tháng thâm niên`;
      case "total_additional_services": return `${num(n)} trên 6 dịch vụ`;
      case "streaming_services":
      case "security_support_services": return `${num(n)} trên 2 gói`;
      case "is_high_risk_contract":
      case "has_bundle": return n === 1 ? "Có" : "Không";
      default: return optionText(name, value);
    }
  }
  function renderContributions(items, data) {
    const box = $("#contrib");
    if (!items.length) {
      box.replaceChildren(h("p", { class: "muted" }, "Chưa có giải thích cho khách này."));
      return;
    }
    const max = Math.max(...items.map((i) => Math.abs(i.contribution))) || 1;
    box.replaceChildren(...items.map((item) => {
      const up = item.contribution > 0;
      const width = (Math.abs(item.contribution) / max) * 50;
      return h("div", { class: "crow", title: `${up ? "+" : "−"}${dec(Math.abs(item.contribution), 3)} điểm của rừng` },
        h("div", { class: "cl" }, featureLabel(item.feature), h("small", null, featureValue(item.feature, item.value, data))),
        h("div", { class: "cb" }, h("i", { class: up ? "up" : "down", style: `width:${width.toFixed(1)}%` })));
    }));
  }

  async function whatIf(base, baseP, token) {
    const box = $("#whatif");
    const options = SCENARIOS.filter((s) => s.when(base));
    if (!options.length) {
      box.replaceChildren(h("div", { class: "wrow none" }, "Khách đã có hợp đồng 2 năm, thanh toán tự động và các gói hỗ trợ: không còn kịch bản nào để thử."));
      return;
    }
    box.replaceChildren(h("div", { class: "wrow none" }, "Đang tính các kịch bản…"));
    const results = await Promise.all(options.map((s) => getJson("/predict?explain=false", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...base, ...s.change }),
    }).then((r) => ({ s, r })).catch(() => null)));
    if (token !== S.predictToken) return;
    const ok = results.filter(Boolean).sort((a, b) => a.r.churn_probability - b.r.churn_probability);
    if (!ok.length) {
      box.replaceChildren(h("div", { class: "wrow none" }, "Không tính được kịch bản lúc này."));
      return;
    }
    box.replaceChildren(...ok.map(({ s, r }) => {
      const diff = (r.churn_probability - baseP) * 100;
      const sign = diff > 0 ? "+" : diff < 0 ? "−" : "±";
      return h("div", { class: "wrow" },
        h("span", null, s.label),
        h("span", { class: "wp" }, `${pct(baseP, 1)} → `, h("b", null, pct(r.churn_probability, 1)),
          h("span", { class: `delta${diff > 0 ? " up" : ""}` }, `  ${sign}${Math.abs(diff).toFixed(1).replace(".", ",")} điểm`)),
        badge(r.tier));
    }));
  }

  // ─── Model card ────────────────────────────────────────────────────
  async function showModelCard() {
    if (S.cardShown) return;
    await ready;
    const c = S.card;
    if (!c || !c.test_metrics) {
      $("#model-lede").textContent = "Chưa tải được thẻ mô hình.";
      return;
    }
    S.cardShown = true;
    const m = c.test_metrics;
    const meta = c.metadata || {};
    $("#model-lede").textContent = `${c.name}, bản ${c.release}${meta.model_version ? ` (${meta.model_version})` : ""}. `
      + `Huấn luyện trên ${num(c.data.train)} khách IBM Telco, đánh giá trên ${num(c.data.test)} khách mô hình chưa thấy.`;
    const kpi = (label, value, sub) => h("div", { class: "kpi" }, h("span", { class: "kpi-l" }, label), h("strong", null, value), h("span", { class: "kpi-s" }, sub));
    $("#model-kpis").replaceChildren(
      kpi("AP trên tập test", dec(m.average_precision), `chọn ngẫu nhiên chỉ đạt ${dec(m.baseline_average_precision)}`),
      kpi("ROC-AUC", dec(m.roc_auc), "khả năng xếp khách rời lên trước"),
      kpi("Sai số hiệu chỉnh (ECE)", dec(m.ece), `trước hiệu chỉnh: ${dec(m.ece_before_calibration)}`),
      kpi("Brier", dec(m.brier), `trước hiệu chỉnh: ${dec(m.brier_before_calibration)}`),
      h("p", { class: "model-kpi-note" }, "Xác suất đã hiệu chỉnh: trong nhóm khách được dự đoán 30%, khoảng 30% thực sự rời mạng. Nhờ vậy tổng xác suất dùng được để ước tính số khách rời và lợi ích của chiến dịch."));

    const ap = Object.entries(c.ten_splits.average_precision).sort((a, b) => b[1][0] - a[1][0]);
    $("#cmp-bars").replaceChildren(...ap.map(([name, [mean, sd]]) => h("div", { class: `brow${name === "RandomForest" ? " me" : ""}` },
      h("span", null, MODEL_NAMES[name] || name),
      h("div", { class: "track" }, h("div", { class: "fill", style: `width:${(mean * 100).toFixed(1)}%` })),
      h("span", { class: "v" }, `${dec(mean)} ± ${dec(sd)}`))),
    h("p", { class: "note" }, "Random Forest ngang hồi quy logistic và SVM, hơn có ý nghĩa KNN và cây quyết định (kiểm định t hiệu chỉnh, Holm). Nhóm chọn RF vì ổn định nhất trên cả ba bộ dữ liệu."));

    const k = S.policy?.k;
    $("#k-bars").replaceChildren(...c.top_k_policy.rows.map((row) => {
      const line = (cls, v) => h("div", { class: "line" }, h("div", { class: "track" }, h("div", { class: `fill ${cls}`, style: `width:${(v * 100).toFixed(1)}%` })), h("span", { class: "v" }, dec(v, 2)));
      return h("div", { class: `krow${row.k === k ? " me" : ""}` },
        h("div", { class: "kl" }, `Top ${pct(row.k, 0)}`, h("small", null, row.k === k ? "đang dùng" : `lift ${dec(row.lift, 2)}`)),
        h("div", { class: "two" }, line("prec", row.precision), line("rec", row.recall)));
    }));

    const p = S.policy;
    const rules = p.fallback
      ? [["high", `p ≥ ${pct(p.high_cutoff, PCT_DIGITS)}`], ["low", `p < ${pct(p.high_cutoff, PCT_DIGITS)}`]]
      : [["high", `p ≥ ${pct(p.high_cutoff, PCT_DIGITS)}`], ["medium", `${pct(p.medium_cutoff, PCT_DIGITS)} ≤ p < ${pct(p.high_cutoff, PCT_DIGITS)}`], ["low", `p < ${pct(p.medium_cutoff, PCT_DIGITS)}`]];
    $("#policy-legend").replaceChildren(...rules.map(([tier, rule]) => h("div", { class: "t" }, badge(tier), h("span", { class: "rule" }, rule), h("span", { class: "act" }, p.tiers[tier].action))));
    $("#policy-note").textContent = p.fallback
      ? (p.note || "Đang dùng chính sách dự phòng một ngưỡng.")
      : `Ngân sách k = ${pct(p.k, 0)}: hai mốc cắt là phân vị ${pct(1 - p.k, 0)} và ${pct(1 - 2 * p.k, 0)} của xác suất trên tập validation, nên khoảng ${pct(p.k, 0)} khách rơi vào mức Cao. k là giả định về năng lực gọi của tổng đài, không chọn theo chi phí.`;

    const params = meta.rf_best_params || {};
    const facts = [
      ["Dữ liệu", `${c.data.name}: ${num(c.data.customers)} khách, ${pct(c.data.churn_rate)} rời mạng`],
      ["Chia dữ liệu", `${num(c.data.train)} huấn luyện · ${num(c.data.validation)} validation · ${num(c.data.test)} test (seed 42)`],
      ["Đầu vào", `${c.data.input_columns} cột hồ sơ và 6 đặc trưng tạo thêm; bỏ TotalCharges vì trùng thông tin`],
      ["Rừng ngẫu nhiên", `${params.classifier__n_estimators ?? "—"} cây, sâu tối đa ${params.classifier__max_depth ?? "—"}, max_features ${params.classifier__max_features ?? "—"}, lá tối thiểu ${params.classifier__min_samples_leaf ?? "—"}`],
      ["Hiệu chỉnh", "Platt (sigmoid), 5 fold, một rừng"],
      ["Môi trường", `scikit-learn ${meta.sklearn_version || "—"} · Python ${meta.python_version || "—"}`],
      ["Mã băm dữ liệu", meta.dataset_sha256 ? `${meta.dataset_sha256.slice(0, 16)}…` : "—"],
    ];
    $("#facts").replaceChildren(...facts.flatMap(([dt, dd]) => [h("dt", null, dt), h("dd", null, dd)]));
    $("#limits").replaceChildren(...(c.limitations || []).map((text) => h("li", null, text)));
  }

  $("#curl").textContent = $("#curl").textContent.replace("{origin}", API);
  $("#btn-copy").addEventListener("click", async (e) => {
    try {
      await navigator.clipboard.writeText($("#curl").textContent);
      e.target.textContent = "Đã chép";
    } catch {
      e.target.textContent = "Không chép được";
    }
    setTimeout(() => { e.target.textContent = "Sao chép"; }, 1600);
  });

  // ─── Start ─────────────────────────────────────────────────────────
  const sample = new URLSearchParams(location.search).get("sample");
  if (sample) {
    S.customerShown = true;
    if (location.hash !== "#khach-hang") history.replaceState(null, "", `${location.search}#khach-hang`);
    route();
    fillSample(sample).then(() => predict({ instant: true })).catch((e) => {
      document.body.dataset.state = "error";
      notice(e.message);
    });
  } else {
    route();
  }
}
