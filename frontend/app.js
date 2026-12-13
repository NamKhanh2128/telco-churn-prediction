"use strict";
/**
 * Cảnh báo rời mạng: web app of the churn API.
 *
 * Three screens (hash routes; the old #chien-dich and #khach-hang still work):
 *   #danh-sach  score a customer file (POST /batch, CSV or Excel). The customer field draws one
 *               dot per customer, ranked by risk; the call plan lights up the first N. The call
 *               list shows signs and the best offer; a drawer shows one customer and records the
 *               call outcome (kept in localStorage per file); Excel export of the call list.
 *   #kiem-tra   one customer: every change re-scores at once (POST /predict).
 *   #mo-hinh    what the model does, in business terms, with the technical card folded away.
 *
 * ?sample=high|low opens a sample customer on #kiem-tra (screenshots). Screenshot scripts can
 * wait for <body data-state="done">; data-tier holds high / medium / low.
 *
 * Values from the API and from uploaded files are always inserted as text (textContent);
 * the only markup inserted is the static icon paths below.
 */
{
  const API = window.location.origin;
  const PAGE_SIZE = 25;
  const PCT_DIGITS = 2; // cutoffs on the model screen, as in the tier reason of the API
  const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ─── Formatting (Vietnamese: 1.057 and 0,665) ─────────────────────
  const nf0 = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 0 });
  const num = (x) => nf0.format(Math.round(x));
  const dec = (x, d = 3) => Number(x).toFixed(d).replace(".", ",");
  const pct = (x, d = 0) => `${(x * 100).toFixed(d).replace(".", ",")}%`;
  const usd = (x) => `${x < 0 ? "−" : ""}${nf0.format(Math.abs(Math.round(x)))} USD`;
  const money = (x) => Number(x).toFixed(2).replace(".", ",");
  const capitalize = (text) => text.charAt(0).toUpperCase() + text.slice(1);

  // ─── Icons (static markup) ─────────────────────────────────────────
  const PATHS = {
    clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    file: '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
    card: '<rect x="2.5" y="5" width="19" height="14" rx="2"/><path d="M2.5 10h19"/>',
    wifi: '<path d="M5 12.6a10 10 0 0 1 14 0M2 9a15 15 0 0 1 20 0M8.5 16.1a5 5 0 0 1 7 0M12 20h.01"/>',
    shield: '<path d="M12 21s7.5-3.6 7.5-9.5V5.2L12 2.5 4.5 5.2v6.3C4.5 17.4 12 21 12 21z"/>',
    calendar: '<rect x="3" y="4.5" width="18" height="16.5" rx="2"/><path d="M16 2.5v4M8 2.5v4M3 10h18"/>',
    dollar: '<path d="M12 2v20M17 5.5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/>',
    tv: '<rect x="2.5" y="7" width="19" height="13.5" rx="2"/><path d="m16.5 2.5-4.5 4.5-4.5-4.5"/>',
    phone: '<path d="M22 16.9v3a2 2 0 0 1-2.2 2 19.8 19.8 0 0 1-8.6-3.1 19.5 19.5 0 0 1-6-6A19.8 19.8 0 0 1 2.1 4.2 2 2 0 0 1 4.1 2h3a2 2 0 0 1 2 1.7c.1.9.4 1.8.7 2.7a2 2 0 0 1-.5 2.1L8 9.8a16 16 0 0 0 6 6l1.3-1.3a2 2 0 0 1 2.1-.4c.9.3 1.8.6 2.7.7a2 2 0 0 1 1.7 2z"/>',
    users: '<circle cx="9" cy="7" r="4"/><path d="M2 21v-1.5A4.5 4.5 0 0 1 6.5 15h5a4.5 4.5 0 0 1 4.5 4.5V21M16 3.1a4 4 0 0 1 0 7.8M22 21v-1.5a4.5 4.5 0 0 0-3.5-4.4"/>',
    gift: '<rect x="3" y="8" width="18" height="4" rx="1"/><path d="M12 8v13M19 12v7a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2v-7M7.5 8a2.5 2.5 0 0 1 0-5C11 3 12 8 12 8s1-5 4.5-5a2.5 2.5 0 0 1 0 5"/>',
    chat: '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    trend: '<path d="m22 7-8.5 8.5-5-5L2 17M16 7h6v6"/>',
    check: '<path d="M20 6 9 17l-5-5"/>',
    later: '<path d="M3 12a9 9 0 1 0 3-6.7L3 8M3 3v5h5M12 7v5l3 2"/>',
    phoneoff: '<path d="M10.7 13.3a16 16 0 0 0 3.4 2.6l1.3-1.3a2 2 0 0 1 2.1-.4c.9.3 1.8.6 2.7.7a2 2 0 0 1 1.7 2v3a2 2 0 0 1-2.2 2 19.8 19.8 0 0 1-8.6-3.1 19.4 19.4 0 0 1-3.3-2.7M5.2 13.4A19.8 19.8 0 0 1 2.1 4.2 2 2 0 0 1 4.1 2h3a2 2 0 0 1 2 1.7c.1.9.4 1.8.7 2.7a2 2 0 0 1-.5 2.1L8 9.8M22 2 2 22"/>',
    userx: '<circle cx="9" cy="7" r="4"/><path d="M2 21v-1.5A4.5 4.5 0 0 1 6.5 15h5a4.5 4.5 0 0 1 4.5 4.5V21M17 8l5 5M22 8l-5 5"/>',
    download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M7 10l5 5 5-5M12 15V3"/>',
    upload: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12"/>',
  };
  const TIER_PATHS = {
    high: '<path d="M12 3 2 20h20L12 3z" fill="currentColor"/><path d="M12 9.5v4.5M12 16.6v.4" stroke="#fff" stroke-width="2.2" stroke-linecap="round"/>',
    medium: '<circle cx="12" cy="12" r="10" fill="currentColor"/><path d="M12 7v5.5l3.5 2" stroke="#fff" stroke-width="2.2" fill="none" stroke-linecap="round"/>',
    low: '<circle cx="12" cy="12" r="10" fill="currentColor"/><path d="m7.5 12.5 3 3 6-6.5" stroke="#fff" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>',
  };
  const SVGNS = "http://www.w3.org/2000/svg";
  function icon(name) {
    const node = document.createElementNS(SVGNS, "svg");
    node.setAttribute("viewBox", "0 0 24 24");
    node.setAttribute("aria-hidden", "true");
    if (TIER_PATHS[name]) node.innerHTML = TIER_PATHS[name];
    else { node.setAttribute("class", "i"); node.innerHTML = PATHS[name]; }
    return node;
  }

  const TIERS = ["high", "medium", "low"];
  const TIER_COLOR = { high: "#dc3c3d", medium: "#fbb315", low: "#0aac23" };
  const DEFAULT_TIERS = { high: "Cao", medium: "Trung bình", low: "Thấp" };
  const CONTRACT_VI = { "Month-to-month": "Theo tháng", "One year": "1 năm", "Two year": "2 năm" };
  const PAYMENT_VI = {
    "Electronic check": "Séc điện tử", "Mailed check": "Séc gửi bưu điện",
    "Bank transfer (automatic)": "Chuyển khoản tự động", "Credit card (automatic)": "Thẻ tín dụng tự động",
  };
  const INTERNET_VI = { "Fiber optic": "Cáp quang", DSL: "DSL", No: "Không dùng" };
  const ADDON_VI = {
    OnlineSecurity: "bảo mật trực tuyến", OnlineBackup: "sao lưu trực tuyến", DeviceProtection: "bảo hành thiết bị",
    TechSupport: "hỗ trợ kỹ thuật", StreamingTV: "truyền hình", StreamingMovies: "phim",
  };
  const ADDONS = Object.keys(ADDON_VI);
  const OFFER_SHORT = {
    contract_one_year: "Hợp đồng 1 năm", contract_two_year: "Hợp đồng 2 năm", tech_support: "Tặng hỗ trợ kỹ thuật",
    online_security: "Tặng bảo mật trực tuyến", auto_payment: "Thanh toán tự động",
  };
  const OUTCOMES = [
    { id: "kept", label: "Đồng ý ở lại", icon: "check" },
    { id: "later", label: "Hẹn gọi lại", icon: "later" },
    { id: "noanswer", label: "Không nghe máy", icon: "phoneoff" },
    { id: "lost", label: "Vẫn muốn rời", icon: "userx" },
  ];
  const OUTCOME = Object.fromEntries(OUTCOMES.map((o) => [o.id, o]));
  const MODEL_NAMES = {
    RandomForest: "Random Forest (đang dùng)", LogReg: "Hồi quy logistic", SVM_Linear: "SVM tuyến tính",
    SVM_RBF: "SVM nhân RBF", KNN: "KNN", DecisionTree: "Cây quyết định",
  };
  const FALLBACK_SCENARIOS = [
    { id: "conservative", label: "Thận trọng", offer_cost: 50, miss_cost: 179.21 },
    { id: "moderate", label: "Trung bình", offer_cost: 30, miss_cost: 268.82 },
    { id: "optimistic", label: "Lạc quan", offer_cost: 20, miss_cost: 896.06 },
  ];
  const STORE = "cbrm.calls.v1";

  const S = {
    policy: null, card: null, cardShown: false, scenarios: FALLBACK_SCENARIOS,
    rows: [], cum: new Float64Array(1), totalP: 0, totalRev: 0, tierCount: { high: 0, medium: 0, low: 0 },
    budgetN: 0, offer: 30, miss: 268.82, filter: "call", query: "", sort: "risk", page: 0,
    batchLoaded: false, sampleCsv: null, details: new Map(), dataKey: "", calls: {},
    drawer: { rows: [], index: -1, token: 0, opener: null, detail: null },
    checkShown: false,
  };

  // ─── DOM helpers ───────────────────────────────────────────────────
  const $ = (sel) => document.querySelector(sel);
  function h(tag, props, ...kids) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value == null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const kid of kids.flat()) if (kid != null && kid !== false) node.append(kid instanceof Node ? kid : String(kid));
    return node;
  }
  function sv(tag, attrs, text) {
    const node = document.createElementNS(SVGNS, tag);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
    if (text != null) node.textContent = text;
    return node;
  }
  const tierLabel = (tier) => S.policy?.tiers?.[tier]?.label || DEFAULT_TIERS[tier];
  const tierPill = (tier, text) => h("span", { class: `tier ${tier}` }, icon(tier), text ?? tierLabel(tier));
  const initials = (id) => (String(id).replace(/[^A-Za-zÀ-ỹ]/g, "").slice(0, 2) || String(id).slice(-2)).toUpperCase();

  // Number that rolls from what it shows now to its new value.
  function countTo(el, to, fmt) {
    cancelAnimationFrame(el._raf);
    const from = el._cur ?? to;
    if (REDUCED || from === to || !Number.isFinite(from)) { el._cur = to; el.textContent = fmt(to); return; }
    const t0 = performance.now();
    const step = (t) => {
      const k = Math.min(1, (t - t0) / 650);
      el._cur = from + (to - from) * (1 - (1 - k) ** 3);
      el.textContent = fmt(el._cur);
      if (k < 1) el._raf = requestAnimationFrame(step);
    };
    el._raf = requestAnimationFrame(step);
  }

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
  function toast(message, name = "check") {
    const node = h("div", { class: "toast", role: "status" }, icon(name), message);
    $("#toasts").append(node);
    setTimeout(() => { node.classList.add("out"); setTimeout(() => node.remove(), 260); }, 2600);
  }
  function download(bytes, name, type) {
    const link = h("a", { href: URL.createObjectURL(new Blob([bytes], { type })), download: name });
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }
  const XLSX_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
  const today = () => {
    const d = new Date();
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  };

  const tip = $("#tip");
  function showTip(event, lines) {
    tip.replaceChildren(...lines.map((line, i) => h("div", null, i === 0 ? h("b", null, line) : line)));
    tip.hidden = false;
    tip.style.left = `${Math.min(event.clientX + 14, window.innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${Math.min(event.clientY + 16, window.innerHeight - tip.offsetHeight - 8)}px`;
  }
  const hideTip = () => { tip.hidden = true; };

  // ─── Plain-language descriptions of a customer ─────────────────────
  // Signs: profile traits that go with churn in the IBM data (report, chương 3), shown in the
  // list and the export. The drawer shows the model's own reasons for the customer.
  function signs(c) {
    const out = [];
    if (c.tenure <= 12) out.push({ icon: "clock", short: c.tenure === 0 ? "Khách mới" : `Mới ${c.tenure} tháng`, text: c.tenure === 0 ? "Khách mới trong tháng" : `Mới dùng ${c.tenure} tháng` });
    if (c.Contract === "Month-to-month") out.push({ icon: "file", short: "Theo tháng", text: "Hợp đồng theo tháng" });
    if (c.PaymentMethod === "Electronic check") out.push({ icon: "card", short: "Séc điện tử", text: "Trả bằng séc điện tử" });
    if (c.InternetService === "Fiber optic") out.push({ icon: "wifi", short: "Cáp quang", text: "Dùng cáp quang" });
    if (c.InternetService !== "No" && c.TechSupport === "No" && c.OnlineSecurity === "No") out.push({ icon: "shield", short: "Chưa có hỗ trợ", text: "Chưa có bảo mật, hỗ trợ kỹ thuật" });
    return out;
  }

  function factorText(feature, raw, c) {
    const n = Number(raw);
    const yes = raw === "Yes" || raw === "1";
    switch (feature) {
      case "tenure": return n === 0 ? "Khách mới trong tháng" : `Đã dùng ${num(n)} tháng`;
      case "MonthlyCharges": return `Cước ${money(n)} USD/tháng`;
      case "charges_per_tenure": return `Cước ${money(c.MonthlyCharges)} USD/tháng so với ${num(c.tenure)} tháng sử dụng`;
      case "Contract": return `Hợp đồng ${(CONTRACT_VI[raw] || raw).toLowerCase()}`;
      case "PaymentMethod": return `Thanh toán bằng ${(PAYMENT_VI[raw] || raw).toLowerCase()}`;
      case "InternetService": return raw === "No" ? "Không dùng Internet" : `Dùng Internet ${(INTERNET_VI[raw] || raw).toLowerCase()}`;
      case "PaperlessBilling": return yes ? "Dùng hóa đơn điện tử" : "Không dùng hóa đơn điện tử";
      case "PhoneService": return yes ? "Có điện thoại cố định" : "Không dùng điện thoại cố định";
      case "MultipleLines": return raw === "No phone service" ? "Không dùng điện thoại cố định" : yes ? "Nhiều đường dây điện thoại" : "Một đường dây điện thoại";
      case "gender": return raw === "Female" ? "Giới tính nữ" : "Giới tính nam";
      case "SeniorCitizen": return yes ? "Từ 65 tuổi trở lên" : "Dưới 65 tuổi";
      case "Partner": return yes ? "Có vợ/chồng" : "Không có vợ/chồng";
      case "Dependents": return yes ? "Có người phụ thuộc" : "Không có người phụ thuộc";
      case "total_additional_services": return `Dùng ${num(n)}/6 dịch vụ cộng thêm`;
      case "streaming_services": return `Dùng ${num(n)}/2 dịch vụ giải trí`;
      case "security_support_services": return `Dùng ${num(n)}/2 gói bảo mật và hỗ trợ`;
      case "is_high_risk_contract": return n === 1 ? "Hợp đồng theo tháng và trả bằng séc điện tử" : "Không phải hợp đồng tháng trả bằng séc điện tử";
      case "has_bundle": return n === 1 ? "Dùng cả Internet và điện thoại" : "Không dùng cả Internet và điện thoại";
      default:
        if (ADDON_VI[feature]) {
          if (raw === "No internet service") return "Không dùng Internet";
          return `${yes ? "Có" : "Chưa có"} ${ADDON_VI[feature]}`;
        }
        return `${feature}: ${raw}`;
    }
  }

  function facts(c) {
    const addons = ADDONS.filter((a) => c[a] === "Yes").map((a) => ADDON_VI[a]);
    const person = [c.gender === "Female" ? "Nữ" : "Nam", Number(c.SeniorCitizen) === 1 ? "từ 65 tuổi" : null,
      c.Partner === "Yes" ? "có vợ/chồng" : null, c.Dependents === "Yes" ? "có người phụ thuộc" : null].filter(Boolean);
    return [
      ["calendar", "Đã dùng dịch vụ", c.tenure === 0 ? "Dưới 1 tháng" : `${num(c.tenure)} tháng`],
      ["file", "Hợp đồng", CONTRACT_VI[c.Contract] || c.Contract],
      ["dollar", "Cước tháng", `${money(c.MonthlyCharges)} USD`],
      ["card", "Thanh toán", `${PAYMENT_VI[c.PaymentMethod] || c.PaymentMethod}${c.PaperlessBilling === "Yes" ? ", hóa đơn điện tử" : ""}`],
      ["wifi", "Internet", INTERNET_VI[c.InternetService] || c.InternetService],
      ["tv", "Dịch vụ cộng thêm", c.InternetService === "No" ? "Không có" : addons.length ? capitalize(addons.join(", ")) : "Chưa dùng"],
      ["phone", "Điện thoại cố định", c.PhoneService === "Yes" ? (c.MultipleLines === "Yes" ? "Nhiều đường dây" : "Một đường dây") : "Không dùng"],
      ["users", "Khách hàng", person.join(", ")],
    ];
  }

  function callScript(c, best) {
    const points = [];
    if (best) points.push(`Đề xuất ${best.label.toLowerCase()}: nguy cơ ước tính còn ${pct(best.churn_probability)}.`);
    if (c.tenure <= 12) points.push("Hỏi trải nghiệm trong những tháng đầu sử dụng.");
    if (c.InternetService === "Fiber optic") points.push("Hỏi về chất lượng, tốc độ đường truyền cáp quang.");
    if (c.PaymentMethod === "Electronic check") points.push("Hướng dẫn chuyển sang thanh toán tự động nếu khách thấy bất tiện.");
    if (points.length < 2) points.push("Hỏi mức hài lòng với gói cước hiện tại.");
    return points.slice(0, 4);
  }

  // ─── Routing ───────────────────────────────────────────────────────
  const ROUTES = { "danh-sach": "list", "chien-dich": "list", "kiem-tra": "check", "khach-hang": "check", "mo-hinh": "model" };
  function route() {
    const view = ROUTES[location.hash.slice(1)] || "list";
    for (const name of ["list", "check", "model"]) $(`#view-${name}`).hidden = name !== view;
    document.querySelectorAll(".side-nav a").forEach((a) => {
      if (a.dataset.tab === view) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    document.body.dataset.view = view;
    hideTip();
    if (view === "list") {
      if (!S.batchLoaded) loadDemo();
      else requestAnimationFrame(() => { layoutField(); placePill(); drawNet(); });
    }
    if (view === "check" && !S.checkShown) {
      S.checkShown = true;
      fillSample("high").catch((e) => notice(e.message));
    }
    if (view === "model") showModelCard();
  }
  window.addEventListener("hashchange", () => { route(); window.scrollTo(0, 0); });

  // ─── Health and model card ─────────────────────────────────────────
  const ready = (async () => {
    try {
      const health = await getJson("/health");
      S.policy = health.policy;
      if (!health.model_loaded) notice("Máy chủ chưa nạp được mô hình nên chưa chấm điểm được. Báo cho bộ phận kỹ thuật (models/README.md).");
    } catch (e) {
      notice(e.message);
    }
    try {
      S.card = await getJson("/model-info");
      if (S.card.cost_scenarios?.rows?.length) S.scenarios = S.card.cost_scenarios.rows;
    } catch { /* the card only feeds the model screen and the cost presets */ }
    const preset = S.scenarios.find((s) => s.id === (S.policy?.scenario || "moderate")) || S.scenarios[0];
    S.offer = preset.offer_cost;
    S.miss = preset.miss_cost;
    renderScenarios();
  })();

  // ─── Call outcomes (localStorage, per file) ────────────────────────
  function loadCalls() {
    try { return JSON.parse(localStorage.getItem(STORE) || "{}")[S.dataKey] || {}; } catch { return {}; }
  }
  function saveCalls() {
    try {
      const all = JSON.parse(localStorage.getItem(STORE) || "{}");
      all[S.dataKey] = S.calls;
      localStorage.setItem(STORE, JSON.stringify(all));
    } catch { /* private mode: outcomes last for this visit only */ }
  }
  function setOutcome(row, id) {
    const same = S.calls[row.customer_id] === id;
    if (same) delete S.calls[row.customer_id];
    else S.calls[row.customer_id] = id;
    saveCalls();
    renderProgress();
    renderList();
    renderOutcomeButtons(row);
    if (same) return;
    const next = S.drawer.index + 1 < S.drawer.rows.length;
    toast(`${row.customer_id}: ${OUTCOME[id].label}${next ? ". Chuyển sang khách tiếp theo" : ""}`, OUTCOME[id].icon);
    if (next) setTimeout(() => { if (drawer.open) showDrawerRow(S.drawer.index + 1); }, 550);
  }
  function renderProgress() {
    const inCall = S.rows.filter((r) => r.rank <= S.budgetN);
    const counts = Object.fromEntries(OUTCOMES.map((o) => [o.id, 0]));
    for (const r of inCall) { const o = S.calls[r.customer_id]; if (o) counts[o] += 1; }
    const done = Object.values(counts).reduce((a, b) => a + b, 0);
    countTo($("#progress-done"), done, num);
    $("#progress-total").textContent = ` / ${num(inCall.length)} khách`;
    $("#progress-ring").setAttribute("stroke-dasharray", `${inCall.length ? (done / inCall.length) * 100 : 0} 100`);
    $("#progress-list").replaceChildren(...OUTCOMES.map((o) => h("li", null, icon(o.icon), o.label, h("b", null, num(counts[o.id])))));
    $("#progress-reset").hidden = !Object.keys(S.calls).length;
    const left = inCall.length - done;
    $("#nav-n").textContent = S.rows.length ? num(left) : "";
    $("#nav-n").title = `${num(left)} khách trong danh sách chưa có kết quả`;
  }
  $("#progress-reset").addEventListener("click", () => {
    if (!window.confirm("Xóa toàn bộ kết quả cuộc gọi đã ghi cho file này?")) return;
    S.calls = {};
    saveCalls();
    renderProgress();
    renderList();
    toast("Đã xóa kết quả cuộc gọi", "later");
  });

  // ─── List: scoring a file ──────────────────────────────────────────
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

  async function sampleCsv() {
    if (S.sampleCsv) return S.sampleCsv;
    const response = await fetch("/static/data/khach_hang_mau.csv");
    if (!response.ok) throw new Error("Không tải được dữ liệu mẫu.");
    S.sampleCsv = await response.text();
    return S.sampleCsv;
  }
  async function loadDemo() {
    S.batchLoaded = true;
    try {
      await scoreFile(new TextEncoder().encode(await sampleCsv()), { demo: true, name: "dữ liệu mẫu", type: "text/csv" });
    } catch (e) {
      $("#file-info").textContent = "Chưa có dữ liệu. Tải file khách hàng lên để bắt đầu.";
      notice(e.message);
    }
  }
  async function uploadFile(file) {
    const isXlsx = /\.xlsx$/i.test(file.name);
    if (/\.xls$/i.test(file.name)) {
      notice(`"${file.name}" là file Excel đời cũ (.xls). Mở file trong Excel rồi lưu lại dưới dạng .xlsx.`);
      return;
    }
    if (!isXlsx && !/\.csv$/i.test(file.name) && file.type !== "text/csv") {
      notice(`"${file.name}" không phải file Excel (.xlsx) hay CSV.`);
      return;
    }
    let content;
    try {
      content = await file.arrayBuffer();
    } catch {
      notice(`Không đọc được "${file.name}". Nếu file đang mở trong Excel, hãy đóng file rồi thử lại.`);
      return;
    }
    await scoreFile(content, { demo: false, name: file.name, type: isXlsx ? XLSX_TYPE : "text/csv" });
  }
  async function scoreFile(body, { demo, name, type }) {
    await ready;
    const busy = [$("#btn-demo"), $("#btn-export")];
    busy.forEach((b) => { b.disabled = true; });
    $("#btn-upload").setAttribute("aria-disabled", "true");
    $("#scan").hidden = false;
    $("#file-info").textContent = `Đang chấm điểm ${name}…`;
    try {
      const result = await getJson("/batch", { method: "POST", headers: { "Content-Type": type }, body });
      notice("");
      applyBatch(result, demo, name);
      if (!demo) toast(`Đã chấm điểm ${num(result.n_scored)} khách trong ${name}`, "upload");
    } catch (e) {
      $("#file-info").textContent = S.rows.length ? "Không chấm được file mới; đang giữ kết quả trước đó." : "Chưa có dữ liệu. Tải file khách hàng lên để bắt đầu.";
      notice(`Không chấm điểm được ${name}: ${e.message}`);
    } finally {
      $("#scan").hidden = true;
      busy.forEach((b) => { b.disabled = false; });
      $("#btn-upload").removeAttribute("aria-disabled");
    }
  }

  function applyBatch(body, demo, name) {
    if (body.policy) S.policy = body.policy;
    const rows = body.rows.map((r) => ({ ...r, p: r.churn_probability, signs: signs(r.customer) }));
    rows.sort((a, b) => b.p - a.p);
    rows.forEach((r, i) => { r.rank = i + 1; });
    S.rows = rows;
    S.details.clear();
    S.cum = new Float64Array(rows.length + 1);
    S.totalRev = 0;
    S.tierCount = { high: 0, medium: 0, low: 0 };
    rows.forEach((r, i) => {
      S.cum[i + 1] = S.cum[i] + r.p;
      S.totalRev += r.p * r.customer.MonthlyCharges;
      S.tierCount[r.tier] += 1;
    });
    S.totalP = S.cum[rows.length];
    S.dataKey = `${demo ? "demo" : name}:${rows.length}`;
    S.calls = loadCalls();

    const time = new Date().toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" });
    const parts = [demo ? `Dữ liệu mẫu: ${num(rows.length)} khách IBM Telco` : `${name}: ${num(body.n_scored)} khách`, `chấm điểm lúc ${time}`];
    if (body.ignored_columns?.length) parts.push(`bỏ qua cột ${body.ignored_columns.join(", ")}`);
    $("#file-info").textContent = parts.join(" · ");
    renderBatchErrors(body);
    renderHeadline();
    renderLegend();

    S.filter = "call";
    S.query = "";
    S.sort = "risk";
    S.page = 0;
    $("#search").value = "";
    field.shown = 0;
    layoutField();
    setBudget(Math.round(rows.length * (S.policy?.k || 0.2)));
  }

  function renderBatchErrors(body) {
    const box = $("#batch-errors");
    if (!body.n_errors) {
      box.hidden = true;
      return;
    }
    const more = body.n_errors > body.errors.length ? h("li", null, `… và ${num(body.n_errors - body.errors.length)} dòng khác.`) : null;
    box.replaceChildren(h("details", null,
      h("summary", null, `${num(body.n_errors)} dòng không chấm được và đã bị bỏ qua (bấm để xem)`),
      h("ul", null, body.errors.map((e) => h("li", null, `Dòng ${e.row}${e.customer_id ? ` (${e.customer_id})` : ""}: ${e.message}`)), more)));
    box.hidden = false;
  }

  function renderHeadline() {
    const n = h("b"), churn = h("b", { class: "hl" }), rev = h("b");
    $("#headline").replaceChildren("Trong ", n, " khách, khoảng ", churn, " người có thể rời mạng, kéo theo ", rev, " cước mỗi tháng.");
    countTo(n, S.rows.length, num);
    countTo(churn, S.totalP, num);
    countTo(rev, S.totalRev, usd);
  }
  function renderLegend() {
    $("#legend").replaceChildren(
      ...TIERS.filter((t) => S.tierCount[t]).map((t) => h("span", null, h("i", { class: t }), `Nguy cơ ${tierLabel(t).toLowerCase()}`, h("b", null, num(S.tierCount[t])))),
      h("span", { class: "hint" }, "Mỗi chấm là một khách. Chấm đậm: trong danh sách gọi. Bấm để xem khách."));
  }

  // ─── Customer field (canvas, one dot per customer) ─────────────────
  const canvas = $("#field");
  const ctx = canvas.getContext("2d");
  const field = { W: 0, H: 0, cell: 0, cols: 1, ox: 0, shown: 0, target: 0, raf: 0, hover: -1, box: "" };
  const fieldWrap = canvas.parentElement;
  // Dots as large as fit in the space beside the plan (3 to 16 px a cell; up to 30 for small files).
  function layoutField() {
    const n = S.rows.length;
    fieldWrap.style.minHeight = "";
    const W = fieldWrap.clientWidth;
    const room = Math.min(440, fieldWrap.clientHeight);
    if (!W || !n) return;
    let cell = Math.max(3, Math.min(n < 300 ? 30 : 16, Math.floor(Math.sqrt((W * room) / n))));
    while (cell > 3 && Math.ceil(n / Math.floor(W / cell)) * cell > room) cell -= 1;
    const cols = Math.max(1, Math.floor(W / cell));
    const H = Math.ceil(n / cols) * cell;
    if (H > fieldWrap.clientHeight) fieldWrap.style.minHeight = `${H}px`;
    field.box = `${W}x${fieldWrap.clientHeight}`;
    const dpr = window.devicePixelRatio || 1;
    canvas.style.height = `${H}px`;
    canvas.style.top = `${Math.max(0, Math.floor((Math.min(fieldWrap.clientHeight, 440) - H) / 2))}px`;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    Object.assign(field, { W, H, cell, cols, ox: (W - cols * cell) / 2 });
    drawField();
  }
  function drawField() {
    const { W, H, cell, cols, ox } = field;
    const n = S.rows.length;
    if (!W || !n) return;
    ctx.clearRect(0, 0, W, H);
    const r = cell * (cell >= 7 ? 0.36 : 0.42);
    const shown = field.shown;
    for (const tier of TIERS) {
      for (const lit of [false, true]) {
        ctx.beginPath();
        for (let i = 0; i < n; i += 1) {
          if (S.rows[i].tier !== tier || (i < shown) !== lit) continue;
          const x = ox + (i % cols) * cell + cell / 2;
          const y = Math.floor(i / cols) * cell + cell / 2;
          if (cell < 5) ctx.rect(x - r, y - r, r * 2, r * 2);
          else { ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, Math.PI * 2); }
        }
        ctx.globalAlpha = lit ? 1 : 0.2;
        ctx.fillStyle = TIER_COLOR[tier];
        ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
    if (field.hover >= 0 && field.hover < n) {
      const i = field.hover;
      ctx.beginPath();
      ctx.arc(ox + (i % cols) * cell + cell / 2, Math.floor(i / cols) * cell + cell / 2, Math.max(r + 2.5, 4), 0, Math.PI * 2);
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#15171c";
      ctx.stroke();
    }
  }
  function sweepField() {
    field.target = S.budgetN;
    if (REDUCED) { field.shown = field.target; drawField(); return; }
    if (field.raf) return;
    const step = () => {
      const diff = field.target - field.shown;
      field.shown = Math.abs(diff) < 0.6 ? field.target : field.shown + diff * 0.16;
      drawField();
      field.raf = field.shown === field.target ? 0 : requestAnimationFrame(step);
    };
    field.raf = requestAnimationFrame(step);
  }
  function fieldIndex(event) {
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left - field.ox;
    const y = event.clientY - rect.top;
    if (x < 0 || y < 0) return -1;
    const col = Math.floor(x / field.cell);
    const i = Math.floor(y / field.cell) * field.cols + col;
    return col < field.cols && i < S.rows.length ? i : -1;
  }
  canvas.addEventListener("pointermove", (event) => {
    const i = fieldIndex(event);
    if (i !== field.hover) { field.hover = i; drawField(); }
    if (i < 0) { hideTip(); return; }
    const r = S.rows[i];
    showTip(event, [r.customer_id, `Nguy cơ ${tierLabel(r.tier).toLowerCase()}: ${pct(r.p)} · hạng ${num(r.rank)}`,
      r.rank <= S.budgetN ? "Trong danh sách gọi" : "Ngoài danh sách gọi"]);
  });
  canvas.addEventListener("pointerleave", () => { field.hover = -1; drawField(); hideTip(); });
  canvas.addEventListener("click", (event) => {
    const i = fieldIndex(event);
    if (i >= 0) { hideTip(); openDrawer(S.rows, i); }
  });
  new ResizeObserver(() => { if (`${fieldWrap.clientWidth}x${fieldWrap.clientHeight}` !== field.box) layoutField(); }).observe(fieldWrap);

  // ─── Call plan ─────────────────────────────────────────────────────
  const planInput = $("#plan-n");
  const planRange = $("#plan-range");
  planInput.addEventListener("change", () => setBudget(parseInt(planInput.value, 10) || 0));
  planRange.addEventListener("input", () => setBudget(Number(planRange.value)));
  $("#plan-chips").addEventListener("click", (e) => {
    const button = e.target.closest("button");
    if (!button || !S.rows.length) return;
    const share = button.dataset.share;
    setBudget(share === "best" ? bestBudget().n : Math.round(Number(share) * S.rows.length));
  });
  $("#cost-offer").addEventListener("input", (e) => { S.offer = Math.max(0, Number(e.target.value) || 0); costChanged(); });
  $("#cost-miss").addEventListener("input", (e) => { S.miss = Math.max(0, Number(e.target.value) || 0); costChanged(); });

  function renderScenarios() {
    $("#scenario-seg").replaceChildren(...S.scenarios.map((s) => h("button", {
      type: "button", "data-id": s.id,
      onclick: () => { S.offer = s.offer_cost; S.miss = s.miss_cost; costChanged(); },
    }, s.label)));
    costChanged();
  }
  function costChanged() {
    const offer = $("#cost-offer");
    const miss = $("#cost-miss");
    if (document.activeElement !== offer) offer.value = S.offer;
    if (document.activeElement !== miss) miss.value = S.miss;
    const match = S.scenarios.find((s) => s.offer_cost === S.offer && s.miss_cost === S.miss);
    for (const b of $("#scenario-seg").children) b.setAttribute("aria-pressed", String(b.dataset.id === match?.id));
    $("#costs-name").textContent = match ? match.label : "Tự nhập";
    if (S.rows.length) { renderOutcome(); drawNet(); renderChips(); }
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
    if (document.activeElement !== planInput) planInput.value = S.budgetN;
    planInput.max = total;
    planRange.max = total;
    planRange.value = S.budgetN;
    planRange.style.setProperty("--fill", `${total ? (S.budgetN / total) * 100 : 0}%`);
    $("#plan-share").textContent = total ? `${pct(S.budgetN / total)} số khách, gọi người có nguy cơ cao nhất trước` : "";
    if (S.filter === "call") S.page = 0;
    sweepField();
    renderChips();
    renderOutcome();
    drawNet();
    renderFilters();
    renderList();
    renderProgress();
  }
  function renderChips() {
    const best = bestBudget().n;
    for (const button of $("#plan-chips").children) {
      const share = button.dataset.share;
      const n = share === "best" ? best : Math.round(Number(share) * S.rows.length);
      button.setAttribute("aria-pressed", String(S.rows.length > 0 && n === S.budgetN));
    }
  }
  function renderOutcome() {
    const n = S.budgetN;
    const caught = S.cum[n];
    const net = netOf(n);
    const best = bestBudget();
    countTo($("#out-caught"), caught, (v) => `${num(v)} khách`);
    $("#out-caught-s").textContent = `trong ${num(S.totalP)} khách sắp rời (${pct(S.totalP ? caught / S.totalP : 0)})`;
    countTo($("#out-prec"), n ? caught / n : 0, (v) => (n ? pct(v) : "—"));
    const netEl = $("#out-net");
    countTo(netEl, net, usd);
    netEl.classList.toggle("neg", net < 0);
    const box = $("#out-best");
    if (best.n === n) box.replaceChildren(`Mức có lợi nhất với giả định chi phí này. Chi phí ưu đãi ${usd(n * S.offer)}.`);
    else box.replaceChildren(`Chi phí ưu đãi ${usd(n * S.offer)}. Cao nhất khi gọi ${num(best.n)} khách (${usd(best.net)}). `,
      h("button", { type: "button", class: "link", onclick: () => setBudget(best.n) }, "Chọn"));
  }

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
    const L = 40, R = 6, T = 8, B = 20;
    const stride = Math.max(1, Math.ceil(n / 300));
    const pts = [];
    for (let i = 0; i <= n; i += stride) pts.push([i, netOf(i)]);
    if (pts[pts.length - 1][0] !== n) pts.push([n, netOf(n)]);
    const best = bestBudget();
    const values = pts.map((p) => p[1]).concat(best.net, 0);
    let lo = Math.min(...values);
    let hi = Math.max(...values);
    if (hi - lo < 1) hi = lo + 1;
    const step = niceStep(hi - lo, 3);
    lo = Math.floor(lo / step) * step;
    hi = Math.ceil(hi / step) * step;
    const x = (i) => L + (i / n) * (W - L - R);
    const y = (v) => T + ((hi - v) / (hi - lo)) * (H - T - B);
    for (let v = lo; v <= hi + step / 2; v += step) {
      svg.append(sv("line", { class: v === 0 ? "zero" : "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }));
      svg.append(sv("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end" }, Math.abs(v) >= 10000 ? `${num(v / 1000)}K` : num(v)));
    }
    for (const share of [0, 0.5, 1]) {
      svg.append(sv("text", { x: x(share * n), y: H - 4, "text-anchor": share === 0 ? "start" : share === 1 ? "end" : "middle" }, `${num(share * n)} khách`));
    }
    const d = pts.map(([i, v], k) => `${k ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
    svg.append(sv("path", { class: "area", d: `${d}L${x(n)},${y(0)}L${x(0)},${y(0)}Z` }));
    svg.append(sv("path", { class: "line", d }));
    const nowX = x(S.budgetN);
    svg.append(sv("line", { class: "now", x1: nowX, x2: nowX, y1: T, y2: H - B }));
    if (best.n > 0) svg.append(sv("circle", { class: "best", cx: x(best.n), cy: y(best.net), r: 5 }));
    svg.append(sv("circle", { class: "now-dot", cx: nowX, cy: y(netOf(S.budgetN)), r: 5 }));
    const cross = sv("line", { class: "cross", y1: T, y2: H - B, visibility: "hidden" });
    svg.append(cross);
    const hit = sv("rect", { class: "hit", x: L, y: T, width: W - L - R, height: H - T - B });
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
      showTip(event, [`Gọi ${num(i)} khách`, `Lợi ích ròng ${usd(netOf(i))}`]);
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
    hit.addEventListener("click", (event) => setBudget(at(event)));
    svg.append(hit);
    box.replaceChildren(svg);
  }
  new ResizeObserver(() => drawNet()).observe($("#chart-net"));

  // ─── List ──────────────────────────────────────────────────────────
  $("#search").addEventListener("input", (e) => { S.query = e.target.value.trim().toLowerCase(); S.page = 0; renderList(true); });
  document.querySelectorAll(".list .sort").forEach((button) => button.addEventListener("click", () => {
    S.sort = button.dataset.sort;
    S.page = 0;
    renderList(true);
  }));

  function renderFilters() {
    const filters = [
      ["call", "Cần gọi", S.budgetN],
      ...TIERS.filter((t) => S.tierCount[t] > 0).map((t) => [t, tierLabel(t), S.tierCount[t]]),
      ["all", "Tất cả", S.rows.length],
    ];
    const box = $("#filters");
    const pill = box.querySelector(".tabs-pill");
    box.replaceChildren(pill, ...filters.map(([id, label, count]) => h("button", {
      type: "button", "aria-pressed": String(S.filter === id), "data-id": id,
      onclick: () => { S.filter = id; S.page = 0; renderFilters(); renderList(true); },
    }, label, h("span", { class: "n" }, num(count)))));
    placePill();
  }
  function placePill() {
    const box = $("#filters");
    const active = box.querySelector("button[aria-pressed=true]");
    const pill = box.querySelector(".tabs-pill");
    if (!active || !active.offsetWidth) return;
    pill.style.left = `${active.offsetLeft}px`;
    pill.style.top = `${active.offsetTop}px`;
    pill.style.width = `${active.offsetWidth}px`;
  }
  new ResizeObserver(() => placePill()).observe($("#filters"));

  function visibleRows() {
    const rows = S.rows.filter((r) => {
      if (S.filter === "call" && r.rank > S.budgetN) return false;
      if (TIERS.includes(S.filter) && r.tier !== S.filter) return false;
      return !S.query || r.customer_id.toLowerCase().includes(S.query);
    });
    if (S.sort === "charge") rows.sort((a, b) => b.customer.MonthlyCharges - a.customer.MonthlyCharges || a.rank - b.rank);
    return rows;
  }

  function outcomeCell(r) {
    const o = OUTCOME[S.calls[r.customer_id]];
    return o ? h("span", { class: `outcome ${o.id}` }, icon(o.icon), o.label)
      : h("span", { class: "outcome none" }, r.rank <= S.budgetN ? "Chưa gọi" : "—");
  }

  function renderList(animate = false) {
    document.querySelectorAll(".list .sort").forEach((button) => {
      button.parentElement.setAttribute("aria-sort", button.dataset.sort === S.sort ? "descending" : "none");
    });
    const rows = visibleRows();
    const pages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
    S.page = Math.min(S.page, pages - 1);
    const start = S.page * PAGE_SIZE;
    const slice = rows.slice(start, start + PAGE_SIZE);
    const body = $("#list-body");
    if (!slice.length) {
      const empty = !S.rows.length ? "Chưa có dữ liệu."
        : S.filter === "call" && S.budgetN === 0 ? "Chưa chọn gọi khách nào. Kéo thanh “Tổng đài gọi được” để chọn."
          : "Không có khách nào khớp bộ lọc.";
      body.replaceChildren(h("tr", { class: "empty-row" }, h("td", { colspan: 7 }, empty)));
    } else {
      body.replaceChildren(...slice.map((r, i) => {
        const open = () => openDrawer(rows, start + i);
        return h("tr", {
          tabindex: 0, "data-row": r.row, class: animate && !REDUCED ? "rise" : null,
          style: animate ? `animation-delay:${Math.min(i, 12) * 18}ms` : null,
          onclick: open, onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } },
        },
        h("td", { class: "rank" }, num(r.rank)),
        h("td", { class: "c-who" }, h("div", { class: "who" }, h("span", { class: `avatar ${r.tier}`, "aria-hidden": "true" }, initials(r.customer_id)),
          h("span", { class: "cid" }, r.customer_id), S.filter !== "call" && r.rank <= S.budgetN ? h("span", { class: "call-mark" }, "Gọi") : null)),
        h("td", { class: "c-risk" }, h("div", { class: "risk" }, tierPill(r.tier), h("b", null, pct(r.p)),
          h("span", { class: "bar", "aria-hidden": "true" }, h("i", { class: r.tier, style: `width:${(r.p * 100).toFixed(1)}%` })))),
        h("td", { class: "c-signs" }, r.signs.length
          ? h("div", { class: "signs" }, r.signs.slice(0, 3).map((s) => h("span", { class: "sign", title: s.text }, icon(s.icon), s.short)))
          : h("span", { class: "muted" }, "—")),
        h("td", { class: "c-offer offer-cell", title: r.offer ? `${r.offer.label}: nguy cơ ước tính còn ${pct(r.offer.churn_probability)}` : null }, r.offer
          ? [OFFER_SHORT[r.offer.code] || r.offer.label, h("small", null, `còn ${pct(r.offer.churn_probability)}`)]
          : h("span", { class: "muted" }, "—")),
        h("td", { class: "num c-charge" }, `${money(r.customer.MonthlyCharges)} USD`),
        h("td", { class: "c-out" }, outcomeCell(r)));
      }));
    }
    $("#pager").replaceChildren(
      h("span", null, rows.length ? `${num(start + 1)}–${num(Math.min(rows.length, start + PAGE_SIZE))} trong ${num(rows.length)} khách` : ""),
      h("div", { class: "pbtns" },
        h("button", { type: "button", class: "btn", disabled: S.page === 0, onclick: () => { S.page -= 1; renderList(true); } }, "‹ Trước"),
        h("button", { type: "button", class: "btn", disabled: S.page >= pages - 1, onclick: () => { S.page += 1; renderList(true); } }, "Sau ›")));
    markOpenRow();
  }

  $("#btn-export").addEventListener("click", () => {
    const rows = S.rows.filter((r) => r.rank <= S.budgetN);
    if (!rows.length) {
      notice("Danh sách gọi đang trống: chọn số khách sẽ gọi trước khi xuất.");
      return;
    }
    const columns = [
      { title: "Hạng", format: "int", width: 7 },
      { title: "Mã khách hàng", width: 15 },
      { title: "Nguy cơ rời mạng", format: "percent", width: 11 },
      { title: "Mức nguy cơ", width: 12 },
      { title: "Dấu hiệu", width: 58 },
      { title: "Ưu đãi nên thử", width: 30 },
      { title: "Nguy cơ sau ưu đãi", format: "percent", width: 12 },
      { title: "Hợp đồng", width: 12 },
      { title: "Số tháng đã dùng", format: "int", width: 10 },
      { title: "Cước tháng (USD)", format: "money", width: 12 },
      { title: "Thanh toán", width: 22 },
      { title: "Internet", width: 12 },
      { title: "Kết quả cuộc gọi", width: 18 },
      { title: "Ghi chú", width: 32 },
    ];
    const data = rows.map((r) => {
      const c = r.customer;
      return [r.rank, r.customer_id, r.p, tierLabel(r.tier), r.signs.map((s) => s.text).join("; "), r.offer?.label ?? "",
        r.offer?.churn_probability ?? "", CONTRACT_VI[c.Contract] || c.Contract, c.tenure, c.MonthlyCharges,
        PAYMENT_VI[c.PaymentMethod] || c.PaymentMethod, INTERNET_VI[c.InternetService] || c.InternetService,
        OUTCOME[S.calls[r.customer_id]]?.label ?? "", ""];
    });
    download(window.makeXlsx({ sheet: "Danh sách gọi", columns, rows: data }), `danh_sach_goi_${today()}.xlsx`, XLSX_TYPE);
    toast(`Đã xuất ${num(rows.length)} khách ra Excel`, "download");
  });

  // Drag and drop a file anywhere on the list screen.
  const drop = $("#drop");
  let dragDepth = 0;
  const isFileDrag = (e) => document.body.dataset.view === "list" && [...(e.dataTransfer?.types || [])].includes("Files");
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

  // File guide and the Excel template (header and 20 customers of the sample file).
  const guide = $("#guide");
  $("#btn-guide").addEventListener("click", () => guide.showModal());
  guide.addEventListener("click", (e) => { if (e.target === guide || e.target.closest("[data-close]")) guide.close(); });
  $("#btn-template").addEventListener("click", async () => {
    try {
      const lines = (await sampleCsv()).trim().split(/\r?\n/);
      const header = lines[0].split(",");
      const formats = { tenure: "int", SeniorCitizen: "int", MonthlyCharges: "money", TotalCharges: "money" };
      const columns = header.map((title) => ({ title, format: formats[title] || "text", width: title === "PaymentMethod" ? 24 : 15 }));
      const rows = lines.slice(1, 21).map((line) => line.split(","));
      download(window.makeXlsx({ sheet: "Khách hàng", columns, rows }), "mau_file_khach_hang.xlsx", XLSX_TYPE);
      toast("Đã tải file mẫu", "download");
    } catch (e) {
      notice(e.message);
    }
  });

  // ─── Customer detail (drawer and check screen) ─────────────────────
  // One instance per place, updated in place so the gauge and bars move between values.
  function createDetail() {
    const fill = sv("circle", { class: "g-fill", cx: 56, cy: 56, r: 47, pathLength: 100, "stroke-dasharray": "0 100" });
    const value = h("b");
    const pill = h("span");
    const decision = h("div", { class: "decision" });
    const note = h("p", { class: "sub" });
    const factsBox = h("div", { class: "facts" });
    const whyTitle = h("h3");
    const whyBox = h("div");
    const offersBox = h("div");
    const scriptTitle = h("h3");
    const scriptBox = h("div");
    const root = h("div", { class: "detail" },
      h("div", { class: "gauge-row" },
        h("div", { class: "gauge" }, (() => {
          const svg = sv("svg", { viewBox: "0 0 112 112", "aria-hidden": "true" });
          svg.append(sv("circle", { class: "g-track", cx: 56, cy: 56, r: 47 }), fill);
          return svg;
        })(), h("div", { class: "gauge-v" }, value, h("small", null, "nguy cơ", h("br"), "rời mạng"))),
        h("div", { class: "gauge-side" }, pill, decision, note)),
      h("section", { class: "d-sec" }, h("h3", null, "Thông tin khách hàng"), factsBox),
      h("section", { class: "d-sec" }, whyTitle, whyBox),
      h("section", { class: "d-sec" }, h("h3", null, "Ưu đãi nên thử"), offersBox),
      h("section", { class: "d-sec" }, scriptTitle, scriptBox));
    const skeleton = () => h("div", { class: "skeleton" }, h("i"), h("i"), h("i"));

    return {
      root,
      risk(p, tier, decisionText, noteText) {
        fill.setAttribute("class", `g-fill ${tier}`);
        requestAnimationFrame(() => fill.setAttribute("stroke-dasharray", `${(p * 100).toFixed(2)} 100`));
        countTo(value, p, (v) => pct(v));
        pill.replaceChildren(tierPill(tier, `Nguy cơ ${tierLabel(tier).toLowerCase()}`));
        decision.textContent = decisionText;
        note.textContent = noteText || "";
        whyTitle.textContent = `Vì sao nguy cơ ${tierLabel(tier).toLowerCase()}`;
      },
      profile(c) {
        factsBox.replaceChildren(...facts(c).map(([name, label, text]) => h("div", { class: "fact" }, icon(name), h("div", null, h("span", null, label), h("b", null, text)))));
      },
      info(info, c, tier, calling) {
        if (!info) {
          whyBox.replaceChildren(skeleton());
          offersBox.replaceChildren(skeleton());
          scriptTitle.textContent = calling ? "Gợi ý khi gọi" : "Việc cần làm";
          scriptBox.replaceChildren(skeleton());
          return;
        }
        // Reasons: SHAP contributions as bars around a centre line, largest first.
        if (!info.explanation.length) whyBox.replaceChildren(h("p", { class: "muted" }, "Chưa có giải thích cho khách này."));
        else {
          const max = Math.max(...info.explanation.map((f) => Math.abs(f.contribution))) || 1;
          const bars = [];
          whyBox.replaceChildren(h("div", { class: "why" },
            h("div", { class: "why-key", "aria-hidden": "true" }, h("span", null, "← giảm"), h("span", null, "tăng →")),
            info.explanation.map((f) => {
              const up = f.contribution > 0;
              const bar = h("i", { class: up ? "up" : "down" });
              bars.push([bar, (Math.abs(f.contribution) / max) * 50]);
              return h("div", { class: "why-row", title: `${up ? "Làm tăng" : "Làm giảm"} nguy cơ` },
                h("span", null, factorText(f.feature, f.value, c)),
                h("div", { class: "why-bar", role: "img", "aria-label": up ? "làm tăng nguy cơ" : "làm giảm nguy cơ" }, bar));
            })),
          h("p", { class: "fine" }, "Yếu tố ảnh hưởng nhiều nhất tới điểm của khách này theo mô hình; là mối liên hệ học từ dữ liệu, không phải nguyên nhân chắc chắn."));
          requestAnimationFrame(() => requestAnimationFrame(() => bars.forEach(([bar, w]) => { bar.style.width = `${w.toFixed(1)}%`; })));
        }
        // Offers: current risk (faint) against the risk if accepted (ink).
        let best = null;
        if (!info.offers.length) offersBox.replaceChildren(h("p", { class: "muted" }, "Khách đã có hợp đồng 2 năm, thanh toán tự động và các gói hỗ trợ: không còn ưu đãi nào trong danh mục để thử."));
        else {
          best = info.offers[0].change <= -0.01 ? info.offers[0] : null;
          const p = info.offers[0].churn_probability - info.offers[0].change;
          const bars = [];
          offersBox.replaceChildren(h("div", { class: "offers" }, info.offers.map((o) => {
            const now = h("span", { class: "now" });
            bars.push([now, o.churn_probability]);
            const diff = Math.round(o.change * 100);
            return h("div", { class: `offer${o === best ? " best" : ""}` },
              h("div", { class: "offer-top" }, h("span", null, o.label), o === best ? h("span", { class: "badge" }, "Nên đề xuất") : null),
              h("div", { class: "offer-bar", "aria-hidden": "true" }, h("span", { class: "was", style: `width:${(p * 100).toFixed(1)}%` }), now),
              h("div", { class: "offer-nums" }, h("span", null, `Hiện tại ${pct(p)} → còn `, h("b", null, pct(o.churn_probability))),
                h("span", null, `${diff > 0 ? "+" : "−"}${Math.abs(diff)} điểm`)));
          })), h("p", { class: "fine" }, "Mô hình ước tính nguy cơ nếu khách nhận ưu đãi; chưa phải kết quả đo thực tế."));
          requestAnimationFrame(() => requestAnimationFrame(() => bars.forEach(([bar, v]) => { bar.style.width = `${(v * 100).toFixed(1)}%`; })));
        }
        scriptTitle.textContent = calling ? "Gợi ý khi gọi" : "Việc cần làm";
        if (calling) {
          scriptBox.replaceChildren(h("ul", { class: "script" }, callScript(c, best).map((text) => h("li", null, h("label", null, h("input", { type: "checkbox" }), h("span", null, text))))));
        } else {
          scriptBox.replaceChildren(h("p", null, tier === "low" ? "Không cần gọi trong đợt này; tiếp tục chăm sóc như bình thường."
            : tier === "medium" ? "Theo dõi: xem lại ở lần chấm điểm sau, hoặc gọi nếu tổng đài còn năng lực."
              : "Tăng số khách tổng đài gọi được để đưa khách này vào danh sách."));
        }
      },
    };
  }

  async function explainCustomer(c) {
    const r = await getJson("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(c) });
    return { explanation: r.explanation || [], offers: r.offers || [] };
  }

  // ─── Drawer ────────────────────────────────────────────────────────
  const drawer = $("#drawer");
  function closeDrawer() {
    if (!drawer.open || drawer.classList.contains("closing")) return;
    if (REDUCED) { drawer.close(); return; }
    drawer.classList.add("closing");
    drawer.addEventListener("animationend", () => { drawer.classList.remove("closing"); drawer.close(); }, { once: true });
  }
  $("#drawer-close").addEventListener("click", closeDrawer);
  drawer.addEventListener("cancel", (e) => { e.preventDefault(); closeDrawer(); });
  drawer.addEventListener("click", (e) => { if (e.target === drawer) closeDrawer(); });
  drawer.addEventListener("close", () => {
    S.drawer.index = -1;
    markOpenRow();
    const opener = S.drawer.opener;
    if (opener?.isConnected && opener !== document.body) opener.focus();
  });
  $("#drawer-prev").addEventListener("click", () => showDrawerRow(S.drawer.index - 1));
  $("#drawer-next").addEventListener("click", () => showDrawerRow(S.drawer.index + 1));
  drawer.addEventListener("keydown", (e) => {
    if (e.target.closest("input, select, textarea") || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === "ArrowDown" || e.key === "j") { e.preventDefault(); showDrawerRow(S.drawer.index + 1); }
    if (e.key === "ArrowUp" || e.key === "k") { e.preventDefault(); showDrawerRow(S.drawer.index - 1); }
    const o = OUTCOMES[Number(e.key) - 1];
    if (o && S.drawer.rows[S.drawer.index]) { e.preventDefault(); setOutcome(S.drawer.rows[S.drawer.index], o.id); }
  });

  function openDrawer(rows, index) {
    hideTip();
    S.drawer.rows = rows;
    S.drawer.opener = document.activeElement;
    if (!S.drawer.detail) {
      S.drawer.detail = createDetail();
      $("#drawer-body").replaceChildren(S.drawer.detail.root);
    }
    if (!drawer.open) drawer.showModal();
    showDrawerRow(index);
    $("#drawer-close").focus();
  }
  function markOpenRow() {
    const r = S.drawer.rows[S.drawer.index];
    document.querySelectorAll("#list-body tr").forEach((tr) => tr.classList.toggle("open", drawer.open && r != null && tr.dataset.row === String(r.row)));
  }
  function renderOutcomeButtons(r) {
    $("#outcomes").replaceChildren(...OUTCOMES.map((o, i) => h("button", {
      type: "button", class: o.id, "aria-pressed": String(S.calls[r.customer_id] === o.id),
      title: `${o.label} (phím ${i + 1})`, onclick: () => setOutcome(r, o.id),
    }, icon(o.icon), o.label)));
  }

  async function showDrawerRow(index) {
    const rows = S.drawer.rows;
    if (index < 0 || index >= rows.length) return;
    S.drawer.index = index;
    const r = rows[index];
    const token = ++S.drawer.token;
    const inCall = r.rank <= S.budgetN;
    const avatar = $("#drawer-avatar");
    avatar.className = `avatar ${r.tier}`;
    avatar.textContent = initials(r.customer_id);
    $("#drawer-title").textContent = r.customer_id;
    $("#drawer-sub").textContent = `Hạng ${num(r.rank)} / ${num(S.rows.length)} theo nguy cơ · cước ${money(r.customer.MonthlyCharges)} USD/tháng`;
    $("#drawer-pos").textContent = `${num(index + 1)} / ${num(rows.length)}`;
    $("#drawer-prev").disabled = index === 0;
    $("#drawer-next").disabled = index === rows.length - 1;
    markOpenRow();
    renderOutcomeButtons(r);
    const detail = S.drawer.detail;
    const decision = inCall ? "Gọi trong đợt này"
      : r.tier === "high" ? "Nguy cơ cao, ngoài số khách đã chọn gọi"
        : r.tier === "medium" ? "Theo dõi, chưa cần gọi đợt này" : "Không cần gọi";
    detail.risk(r.p, r.tier, decision, inCall ? `Trong ${num(S.budgetN)} khách có nguy cơ cao nhất` : `Ngoài ${num(S.budgetN)} khách đang chọn gọi`);
    detail.profile(r.customer);
    $("#drawer-body").scrollTop = 0;
    const cached = S.details.get(r.row);
    detail.info(cached || null, r.customer, r.tier, inCall);
    if (cached) return;
    try {
      const info = await explainCustomer(r.customer);
      S.details.set(r.row, info);
      if (token === S.drawer.token) detail.info(info, r.customer, r.tier, inCall);
    } catch (e) {
      if (token === S.drawer.token) notice(`Không tải được phân tích của ${r.customer_id}: ${e.message}`);
    }
  }

  // ─── Check one customer: live scoring ──────────────────────────────
  const form = $("#predict-form");
  const C = {};
  const check = { detail: null, quick: 0, full: 0, token: 0, last: 0, applied: 0 };
  form.addEventListener("submit", (e) => e.preventDefault());

  const tenureRange = $("#tenure");
  const tenureNum = $("#tenure-n");
  const chargeRange = $("#MonthlyCharges");
  const chargeNum = $("#charge-n");
  const fillOf = (range) => range.style.setProperty("--fill", `${((range.value - range.min) / (range.max - range.min)) * 100}%`);
  tenureRange.addEventListener("input", () => { C.tenure = Number(tenureRange.value); syncControls(); changed(); });
  tenureNum.addEventListener("input", () => { const v = Math.max(0, Math.min(1200, parseInt(tenureNum.value, 10) || 0)); C.tenure = v; syncControls(tenureNum); changed(); });
  chargeRange.addEventListener("input", () => { C.MonthlyCharges = Number(chargeRange.value); syncControls(); changed(); });
  chargeNum.addEventListener("input", () => { const v = Math.max(0, Math.min(10000, Number(chargeNum.value) || 0)); C.MonthlyCharges = v; syncControls(chargeNum); changed(); });
  $("#PaymentMethod").addEventListener("change", (e) => { C.PaymentMethod = e.target.value; changed(); });

  form.querySelectorAll(".seg[data-name]").forEach((seg) => seg.addEventListener("click", (e) => {
    const button = e.target.closest("button");
    if (!button) return;
    const value = button.dataset.value;
    switch (seg.dataset.name) {
      case "phone":
        C.PhoneService = value === "none" ? "No" : "Yes";
        C.MultipleLines = value === "none" ? "No phone service" : value === "many" ? "Yes" : "No";
        break;
      case "InternetService":
        C.InternetService = value;
        for (const a of ADDONS) {
          if (value === "No") C[a] = "No internet service";
          else if (C[a] === "No internet service") C[a] = "No";
        }
        break;
      default: C[seg.dataset.name] = value;
    }
    syncControls();
    changed();
  }));
  $("#addons").addEventListener("click", (e) => {
    const button = e.target.closest("button");
    if (!button || C.InternetService === "No") return;
    C[button.dataset.name] = C[button.dataset.name] === "Yes" ? "No" : "Yes";
    syncControls();
    changed();
  });
  form.querySelectorAll(".switch input").forEach((input) => input.addEventListener("change", () => {
    const name = input.dataset.name;
    C[name] = name === "SeniorCitizen" ? (input.checked ? 1 : 0) : input.checked ? "Yes" : "No";
    changed();
  }));
  document.querySelectorAll("[data-sample]").forEach((button) => button.addEventListener("click", () => {
    fillSample(button.dataset.sample).catch((e) => notice(e.message));
  }));

  function syncControls(typing) {
    tenureRange.value = Math.min(72, C.tenure);
    if (typing !== tenureNum) tenureNum.value = C.tenure;
    chargeRange.value = Math.max(18, Math.min(120, C.MonthlyCharges));
    if (typing !== chargeNum) chargeNum.value = Number(C.MonthlyCharges).toFixed(2);
    fillOf(tenureRange);
    fillOf(chargeRange);
    $("#PaymentMethod").value = C.PaymentMethod;
    const phone = C.PhoneService === "No" ? "none" : C.MultipleLines === "Yes" ? "many" : "one";
    form.querySelectorAll(".seg[data-name]").forEach((seg) => {
      const current = seg.dataset.name === "phone" ? phone : C[seg.dataset.name];
      for (const b of seg.children) b.setAttribute("aria-checked", String(b.dataset.value === current));
    });
    const noInternet = C.InternetService === "No";
    $("#addons").classList.toggle("disabled", noInternet);
    for (const b of $("#addons").children) b.setAttribute("aria-pressed", String(C[b.dataset.name] === "Yes"));
    form.querySelectorAll(".switch input").forEach((input) => {
      const v = C[input.dataset.name];
      input.checked = v === "Yes" || v === 1;
    });
  }

  let samplesPromise = null;
  async function fillSample(name) {
    samplesPromise ||= getJson("/samples").catch((e) => { samplesPromise = null; throw e; });
    const sample = (await samplesPromise)[name];
    if (!sample) throw new Error(`Không có khách mẫu "${name}". Dùng ?sample=high hoặc ?sample=low.`);
    for (const key of Object.keys(C)) delete C[key];
    Object.assign(C, sample);
    delete C.TotalCharges; // accepted by the API, not used by the model
    syncControls();
    clearTimeout(check.quick);
    clearTimeout(check.full);
    await scoreCheck(true);
  }

  // Quick score while a control moves (no explanation), full score when it settles.
  function changed() {
    $("#live").hidden = false;
    check.detail?.root.classList.add("stale"); // reasons and offers wait for the full answer
    const now = performance.now();
    clearTimeout(check.quick);
    check.quick = setTimeout(() => { check.last = performance.now(); scoreCheck(false); }, Math.max(0, 140 - (now - check.last)));
    clearTimeout(check.full);
    check.full = setTimeout(() => scoreCheck(true), 450);
  }

  async function scoreCheck(full) {
    await ready;
    const token = ++check.token;
    const data = { ...C };
    if (full) document.body.dataset.state = "loading";
    try {
      const r = await getJson(`/predict${full ? "" : "?explain=false"}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
      if (r.policy) S.policy = r.policy;
      if (!check.detail) {
        check.detail = createDetail();
        $("#check-result").append(check.detail.root);
      }
      // Any answer newer than the one shown moves the gauge, even if a later request is pending.
      if (token < check.applied) return;
      check.applied = token;
      check.detail.risk(r.churn_probability, r.tier, S.policy?.tiers?.[r.tier]?.action || "", r.tier === "high"
        ? `Thuộc nhóm ${pct(S.policy?.k ?? 0.2)} khách có nguy cơ cao nhất` : "");
      check.detail.profile(data);
      if (!full || token !== check.token) return;
      notice("");
      check.detail.root.classList.remove("stale");
      check.detail.info({ explanation: r.explanation || [], offers: r.offers || [] }, data, r.tier, r.tier === "high");
      $("#live").hidden = true;
      document.body.dataset.tier = r.tier;
      document.body.dataset.state = "done";
    } catch (e) {
      if (token !== check.token) return;
      $("#live").hidden = true;
      document.body.dataset.state = "error";
      notice(e.message);
    }
  }

  // ─── Model screen ──────────────────────────────────────────────────
  async function showModelCard() {
    if (S.cardShown) return;
    await ready;
    const c = S.card;
    if (!c || !c.test_metrics) {
      $("#model-lede").textContent = "Chưa tải được thông tin mô hình.";
      return;
    }
    S.cardShown = true;
    const m = c.test_metrics;
    const meta = c.metadata || {};
    const p = S.policy;
    $("#model-lede").textContent = "Mô hình chấm điểm nguy cơ rời mạng của từng khách, từ 0 đến 100%, dựa trên hợp đồng, "
      + `dịch vụ, cước và thông tin khách. Học từ ${num(c.data.train)} khách của bộ dữ liệu mẫu IBM Telco (bản ${c.release}).`;
    $("#m-test").textContent = num(c.data.test);
    $("#m-base").textContent = pct(m.baseline_average_precision, 1);

    const deployed = c.top_k_policy.rows.find((row) => row.k === p?.k) || c.top_k_policy.rows[0];
    const bigs = [
      [deployed.precision, (v) => pct(v), `khách được gọi thực sự đang định rời mạng, khi gọi ${pct(deployed.k)} số khách`],
      [deployed.recall, (v) => pct(v), `số khách sắp rời được tìm ra chỉ với ${pct(deployed.k)} số cuộc gọi`],
      [deployed.lift, (v) => `${dec(v, 1)} lần`, "hiệu quả hơn gọi ngẫu nhiên với cùng số cuộc gọi"],
    ];
    $("#model-hero").replaceChildren(...bigs.map(([v, fmt, text]) => {
      const b = h("b");
      countTo(b, 0, fmt);
      requestAnimationFrame(() => countTo(b, v, fmt));
      return h("div", { class: "card big-fact" }, b, h("span", null, text));
    }));

    const mini = (v) => h("div", { class: "mini" }, h("span", { class: "bar", "aria-hidden": "true" }, h("i", { style: `width:${(v * 100).toFixed(1)}%` })), pct(v));
    $("#k-table tbody").replaceChildren(...c.top_k_policy.rows.map((row) => h("tr", { class: row.k === p?.k ? "me" : null },
      h("td", null, `${pct(row.k)} số khách${row.k === p?.k ? " (đang dùng)" : ""}`),
      h("td", null, mini(row.precision)),
      h("td", null, mini(row.recall)),
      h("td", { class: "num" }, `gấp ${dec(row.lift, 1)} lần`))));

    const rules = p.fallback
      ? [["high", `từ ${pct(p.high_cutoff, PCT_DIGITS)}`], ["low", `dưới ${pct(p.high_cutoff, PCT_DIGITS)}`]]
      : [["high", `từ ${pct(p.high_cutoff, PCT_DIGITS)}`], ["medium", `từ ${pct(p.medium_cutoff, PCT_DIGITS)} đến dưới ${pct(p.high_cutoff, PCT_DIGITS)}`], ["low", `dưới ${pct(p.medium_cutoff, PCT_DIGITS)}`]];
    $("#tiers").replaceChildren(...rules.map(([tier, rule]) => h("div", { class: "tier-row" }, tierPill(tier), h("span", null, `Xác suất ${rule}`), h("span", { class: "act" }, p.tiers[tier].action))));
    $("#policy-note").textContent = p.fallback
      ? (p.note || "Đang dùng chính sách dự phòng một ngưỡng.")
      : `Mốc cắt được chọn để khoảng ${pct(p.k)} khách rơi vào mức Cao, theo năng lực gọi giả định của tổng đài. Ở màn hình Danh sách cần gọi có thể đổi số khách sẽ gọi.`;
    $("#limits").replaceChildren(...(c.limitations || []).map((text) => h("li", null, text)));

    $("#metrics-table tbody").replaceChildren(...[
      ["AP (Average Precision)", dec(m.average_precision), `chọn ngẫu nhiên: ${dec(m.baseline_average_precision)}`],
      ["ROC-AUC", dec(m.roc_auc), "khả năng xếp khách rời lên trước khách ở lại"],
      ["Sai số hiệu chỉnh (ECE)", dec(m.ece), `trước hiệu chỉnh: ${dec(m.ece_before_calibration)}`],
      ["Brier", dec(m.brier), `trước hiệu chỉnh: ${dec(m.brier_before_calibration)}`],
    ].map(([k, v, note]) => h("tr", null, h("th", { scope: "row" }, k), h("td", { class: "num" }, v), h("td", { class: "muted" }, note))));
    const ap = Object.entries(c.ten_splits.average_precision).sort((a, b) => b[1][0] - a[1][0]);
    $("#cmp-table tbody").replaceChildren(...ap.map(([name, [mean, sd]]) => h("tr", { class: name === "RandomForest" ? "me" : null },
      h("td", null, MODEL_NAMES[name] || name), h("td", { class: "num" }, `${dec(mean)} ± ${dec(sd)}`))));
    const params = meta.rf_best_params || {};
    const factsList = [
      ["Dữ liệu", `${c.data.name}: ${num(c.data.customers)} khách, ${pct(c.data.churn_rate, 1)} rời mạng`],
      ["Chia dữ liệu", `${num(c.data.train)} huấn luyện · ${num(c.data.validation)} validation · ${num(c.data.test)} kiểm tra (seed 42)`],
      ["Đầu vào", `${c.data.input_columns} cột hồ sơ và 6 đặc trưng tạo thêm; bỏ TotalCharges vì trùng thông tin`],
      ["Rừng ngẫu nhiên", `${params.classifier__n_estimators ?? "—"} cây, sâu tối đa ${params.classifier__max_depth ?? "—"}, max_features ${params.classifier__max_features ?? "—"}, lá tối thiểu ${params.classifier__min_samples_leaf ?? "—"}`],
      ["Hiệu chỉnh xác suất", "Platt (sigmoid), 5 fold, một rừng"],
      ["Môi trường", `scikit-learn ${meta.sklearn_version || "—"} · Python ${meta.python_version || "—"}`],
    ];
    $("#facts").replaceChildren(...factsList.flatMap(([dt, dd]) => [h("dt", null, dt), h("dd", null, dd)]));
  }
  $("#curl").textContent = $("#curl").textContent.replace("{origin}", API);

  // ─── Start ─────────────────────────────────────────────────────────
  const sample = new URLSearchParams(location.search).get("sample");
  if (sample) {
    S.checkShown = true;
    if (location.hash !== "#kiem-tra") history.replaceState(null, "", `${location.search}#kiem-tra`);
    route();
    fillSample(sample).catch((e) => {
      document.body.dataset.state = "error";
      notice(e.message);
    });
  } else {
    route();
  }
}
