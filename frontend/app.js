"use strict";
/**
 * Cảnh báo rời mạng: web app of the churn API, on the Tabler 1.7.5 theme (frontend/vendor/tabler).
 *
 * Three screens (hash routes; the old #chien-dich and #khach-hang still work):
 *   #danh-sach  score a customer file (POST /batch, CSV or Excel). Stat cards, the call plan with
 *               the share of churners reached, the call progress; below, the call list and the
 *               selected customer side by side: what to offer, what to say, why, and the call
 *               outcome with a note (kept in localStorage per file, with undo). Excel export.
 *   #kiem-tra   one customer: every change re-scores at once (POST /predict).
 *   #mo-hinh    what the model does, in business terms, with the technical card folded away.
 *
 * ?sample=high|low opens a sample customer on #kiem-tra (screenshots). Screenshot scripts can
 * wait for <body data-state="done">; data-tier holds high / medium / low.
 *
 * Values from the API and from uploaded files are always inserted as text (textContent).
 */
{
  const API = window.location.origin;
  const PAGE = 50;
  const PCT_DIGITS = 2; // cutoffs on the model screen, as in the tier reason of the API
  const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const narrow = window.matchMedia("(max-width: 991.98px)");

  // ─── Formatting (Vietnamese: 1.057 and 0,665) ─────────────────────
  const nf0 = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 0 });
  const num = (x) => nf0.format(Math.round(x));
  const dec = (x, d = 3) => Number(x).toFixed(d).replace(".", ",");
  const pct = (x, d = 0) => `${(x * 100).toFixed(d).replace(".", ",")}%`;
  const usd = (x) => `${x < 0 ? "−" : ""}${nf0.format(Math.abs(Math.round(x)))} USD`;
  const money = (x) => Number(x).toFixed(2).replace(".", ",");
  const capitalize = (text) => text.charAt(0).toUpperCase() + text.slice(1);

  const TIER_COLOR = { high: "red", medium: "yellow", low: "green" };
  const DEFAULT_TIERS = { high: "Cao", medium: "Trung bình", low: "Thấp" };
  const DEFAULT_ACTIONS = { high: "Nên liên hệ", medium: "Theo dõi", low: "Không cần liên hệ" };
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
    { id: "kept", label: "Đồng ý ở lại", done: true, color: "green" },
    { id: "later", label: "Hẹn gọi lại", done: false, color: "azure" },
    { id: "noanswer", label: "Không nghe máy", done: false, color: "secondary" },
    { id: "lost", label: "Vẫn muốn rời", done: true, color: "red" },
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
  const CALLS_KEY = "cbrm.calls.v2"; // { file key: { customer id: { o: outcome, note } } }
  const PREFS_KEY = "cbrm.prefs.v1"; // { budgets: { file key: n }, offer, miss }

  const S = {
    policy: null, card: null, cardShown: false, scenarios: FALLBACK_SCENARIOS,
    rows: [], cum: new Float64Array(1), totalP: 0, totalRev: 0,
    budgetN: 0, offer: 30, miss: 268.82, filter: "list", query: "", limit: PAGE, visible: [],
    loaded: false, sampleCsv: null, details: new Map(), dataKey: "", calls: {}, cur: null, checkShown: false,
  };

  // ─── DOM helpers ───────────────────────────────────────────────────
  const $ = (sel) => document.querySelector(sel);
  const SVGNS = "http://www.w3.org/2000/svg";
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
  function icon(name, cls = "") {
    const node = sv("svg", { class: `icon ${cls}`.trim(), "aria-hidden": "true" });
    node.append(sv("use", { href: `#i-${name}` }));
    return node;
  }
  const tierLabel = (tier) => S.policy?.tiers?.[tier]?.label || DEFAULT_TIERS[tier];
  const tierAction = (tier) => S.policy?.tiers?.[tier]?.action || DEFAULT_ACTIONS[tier];
  const status = (tier, text) => h("span", { class: `status status-${TIER_COLOR[tier]}` },
    h("span", { class: "status-dot" }), text ?? `Nguy cơ ${tierLabel(tier).toLowerCase()}`);
  const bar = (value, color, cls = "progress-sm") => h("div", { class: `progress ${cls}` },
    h("div", { class: `progress-bar bg-${color}`, style: `width:${(Math.max(0, Math.min(1, value)) * 100).toFixed(1)}%`, role: "presentation" }));
  const initials = (id) => (String(id).replace(/[^A-Za-z]/g, "").slice(0, 2) || String(id).slice(-2)).toUpperCase();

  // Number that rolls briefly from what it shows to its new value.
  function countTo(el, to, fmt) {
    cancelAnimationFrame(el._raf);
    const from = el._cur ?? to;
    if (REDUCED || from === to || !Number.isFinite(from)) { el._cur = to; el.textContent = fmt(to); return; }
    const t0 = performance.now();
    const step = (t) => {
      const k = Math.min(1, (t - t0) / 420);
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
  let toastTimer = 0;
  let toastUndo = null;
  const toastBox = $("#toast");
  function toast(message, undo) {
    $("#toast-msg").textContent = message;
    toastUndo = undo || null;
    $("#toast-undo").hidden = !undo;
    toastBox.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastBox.classList.remove("show"), undo ? 6000 : 3000);
  }
  $("#toast-undo").addEventListener("click", () => {
    toastBox.classList.remove("show");
    const undo = toastUndo;
    toastUndo = null;
    undo?.();
  });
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
  const modalOpen = () => Boolean(document.querySelector(".modal.show"));

  function loadJson(key) {
    try { return JSON.parse(localStorage.getItem(key) || "{}") || {}; } catch { return {}; }
  }
  function saveJson(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* private mode: this visit only */ }
  }
  const allCalls = loadJson(CALLS_KEY);
  const prefs = loadJson(PREFS_KEY);
  prefs.budgets ||= {};

  // ─── Plain-language descriptions of a customer ─────────────────────
  // Signs: profile traits that go with churn in the IBM data (report, chương 3), shown under each
  // customer in the list and in the export. The pane shows the model's own reasons.
  function signs(c) {
    const out = [];
    if (c.tenure <= 12) out.push(c.tenure === 0 ? "khách mới trong tháng" : `mới dùng ${c.tenure} tháng`);
    if (c.Contract === "Month-to-month") out.push("hợp đồng theo tháng");
    if (c.PaymentMethod === "Electronic check") out.push("trả bằng séc điện tử");
    if (c.InternetService === "Fiber optic") out.push("dùng cáp quang");
    if (c.InternetService !== "No" && c.TechSupport === "No" && c.OnlineSecurity === "No") out.push("chưa có bảo mật, hỗ trợ kỹ thuật");
    return out;
  }
  function listLine(c, s) {
    if (s.length) return capitalize(s.slice(0, 2).join(" · "));
    return `Hợp đồng ${(CONTRACT_VI[c.Contract] || c.Contract).toLowerCase()} · đã dùng ${num(c.tenure)} tháng`;
  }
  function factsOf(c) {
    const addons = ADDONS.filter((a) => c[a] === "Yes").map((a) => ADDON_VI[a]);
    const person = [c.gender === "Female" ? "Nữ" : "Nam", Number(c.SeniorCitizen) === 1 ? "từ 65 tuổi" : null,
      c.Partner === "Yes" ? "có vợ/chồng" : null, c.Dependents === "Yes" ? "có người phụ thuộc" : null].filter(Boolean);
    return [
      ["Đã dùng dịch vụ", c.tenure === 0 ? "Dưới 1 tháng" : `${num(c.tenure)} tháng`],
      ["Hợp đồng", CONTRACT_VI[c.Contract] || c.Contract],
      ["Cước tháng", `${money(c.MonthlyCharges)} USD`],
      ["Thanh toán", `${PAYMENT_VI[c.PaymentMethod] || c.PaymentMethod}${c.PaperlessBilling === "Yes" ? ", hóa đơn điện tử" : ""}`],
      ["Internet", INTERNET_VI[c.InternetService] || c.InternetService],
      ["Dịch vụ cộng thêm", c.InternetService === "No" ? "Không có" : addons.length ? capitalize(addons.join(", ")) : "Chưa dùng"],
      ["Điện thoại cố định", c.PhoneService === "Yes" ? (c.MultipleLines === "Yes" ? "Nhiều đường dây" : "Một đường dây") : "Không dùng"],
      ["Khách hàng", capitalize(person.join(", "))],
    ];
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

  function callScript(c, best) {
    const points = [];
    if (best) points.push(`Đề xuất ${best.label.toLowerCase()}.`);
    if (c.tenure <= 12) points.push("Hỏi trải nghiệm trong những tháng đầu sử dụng.");
    if (c.InternetService === "Fiber optic") points.push("Hỏi về chất lượng, tốc độ đường truyền cáp quang.");
    if (c.PaymentMethod === "Electronic check") points.push("Hướng dẫn chuyển sang thanh toán tự động nếu khách thấy bất tiện.");
    if (points.length < 2) points.push("Hỏi mức hài lòng với gói cước hiện tại.");
    return points.slice(0, 4);
  }

  // ─── Shared customer blocks (pane and check screen) ────────────────
  function riskBar(el, p, tier) {
    if (!el._fill) {
      el._fill = h("i");
      el.append(el._fill);
    }
    if (S.policy && !el._ticks) {
      el._ticks = true;
      const ticks = S.policy.fallback ? [["high", S.policy.high_cutoff]] : [["medium", S.policy.medium_cutoff], ["high", S.policy.high_cutoff]];
      for (const [t, at] of ticks) el.append(h("span", { class: "tick", style: `left:${(at * 100).toFixed(2)}%` }, h("span", null, `Mức ${tierLabel(t).toLowerCase()}`)));
    }
    el._fill.className = `bg-${TIER_COLOR[tier]}`;
    el._fill.style.width = `${(p * 100).toFixed(1)}%`;
  }

  // offers: every offer from /predict (null while it loads); known: the best offer of the batch row
  // (undefined on the check screen). Returns the offer to propose, if any.
  function renderOffers(el, p, tier, offers, known) {
    const best = offers ? (offers[0] && offers[0].change <= -0.01 ? offers[0] : null) : known;
    const parts = [];
    if (best) {
      const drop = Math.round((p - best.churn_probability) * 100);
      parts.push(h("div", { class: "border rounded-3 p-3 offer-best" },
        h("div", { class: "d-flex align-items-start gap-2 mb-1" }, h("strong", null, best.label), h("span", { class: "badge bg-green-lt ms-auto text-nowrap" }, `−${drop} điểm`)),
        h("div", { class: "text-secondary small mb-2" }, `Nguy cơ ước tính giảm từ ${pct(p)} xuống ${pct(best.churn_probability)} nếu khách đồng ý.`),
        h("div", { class: "ba mb-1" }, h("span", null, "Hiện tại"), bar(p, TIER_COLOR[tier]), h("span", { class: "num" }, pct(p))),
        h("div", { class: "ba" }, h("span", null, "Nếu đồng ý"), bar(best.churn_probability, "green"), h("span", { class: "num" }, pct(best.churn_probability)))));
    } else if (best === null) {
      parts.push(h("div", { class: "text-secondary" }, offers && !offers.length
        ? "Khách đã có hợp đồng 2 năm, thanh toán tự động và các gói hỗ trợ: danh mục không còn ưu đãi nào để thử."
        : "Không ưu đãi nào trong danh mục làm giảm rõ nguy cơ của khách này."));
    }
    if (offers) {
      const others = offers.filter((o) => o !== best);
      if (others.length) {
        parts.push(h("div", { class: "subheader mt-3 mb-1" }, "Ưu đãi khác"), h("div", null, others.map((o) => h("div", { class: "offer-other" },
          h("span", null, o.label), h("span", { class: "text-secondary text-nowrap num" }, `còn ${pct(o.churn_probability)}`)))));
      }
      parts.push(h("div", { class: "text-secondary small mt-2" }, "Ước tính của mô hình nếu khách nhận ưu đãi, chưa phải kết quả đo thực tế."));
    } else {
      parts.push(h("div", { class: "text-secondary small mt-2" }, h("span", { class: "spinner-border spinner-border-sm me-2" }), best === undefined ? "Đang tính các ưu đãi…" : "Đang tính các ưu đãi khác…"));
    }
    el.replaceChildren(...parts);
    return best;
  }

  function renderWhy(el, explanation, c) {
    if (!explanation) {
      el.replaceChildren(h("div", { class: "placeholder-glow" }, [8, 6, 7, 5].map((w) => h("span", { class: `placeholder col-${w} d-block mb-2` }))));
      return;
    }
    if (!explanation.length) { el.replaceChildren(h("div", { class: "text-secondary" }, "Chưa có giải thích cho khách này.")); return; }
    const max = Math.max(...explanation.map((f) => Math.abs(f.contribution))) || 1;
    // Several model inputs can read the same ("Không dùng Internet"): show each sentence once.
    const seen = new Set();
    const factors = explanation.map((f) => ({ ...f, text: factorText(f.feature, f.value, c) }))
      .filter((f) => !seen.has(f.text) && seen.add(f.text));
    const group = (title, list, color) => (list.length ? h("div", { class: "why-group" }, h("div", { class: "subheader mb-1" }, title), list.map((f) => h("div", { class: "why-row" },
      h("span", null, f.text), bar(Math.abs(f.contribution) / max, color)))) : null);
    el.replaceChildren(...[
      group("Làm tăng nguy cơ", factors.filter((f) => f.contribution > 0), "red"),
      group("Làm giảm nguy cơ", factors.filter((f) => f.contribution <= 0), "green"),
      h("div", { class: "text-secondary small mt-2" }, "Yếu tố ảnh hưởng nhiều nhất tới điểm của khách theo mô hình; là mối liên hệ học từ dữ liệu, không phải nguyên nhân chắc chắn."),
    ].filter(Boolean));
  }

  function renderScript(el, c, best) {
    el.replaceChildren(...callScript(c, best).map((text) => h("label", { class: "form-check" },
      h("input", { class: "form-check-input", type: "checkbox" }), h("span", { class: "form-check-label" }, text))));
  }
  function renderFacts(el, c) {
    el.replaceChildren(...factsOf(c).map(([k, v]) => h("div", { class: "datagrid-item" }, h("div", { class: "datagrid-title" }, k), h("div", { class: "datagrid-content" }, v))));
  }

  async function explainCustomer(c) {
    const r = await getJson("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(c) });
    return { explanation: r.explanation || [], offers: r.offers || [] };
  }
  // One request per customer, shared by the pane and the prefetch of the next customer.
  function detailsOf(r) {
    if (!S.details.has(r.row)) {
      S.details.set(r.row, explainCustomer(r.customer).catch((e) => { S.details.delete(r.row); throw e; }));
    }
    return S.details.get(r.row);
  }

  // ─── Routing ───────────────────────────────────────────────────────
  const ROUTES = { "danh-sach": "list", "chien-dich": "list", "kiem-tra": "check", "khach-hang": "check", "mo-hinh": "model" };
  function route() {
    const view = ROUTES[location.hash.slice(1)] || "list";
    for (const name of ["list", "check", "model"]) $(`#view-${name}`).hidden = name !== view;
    document.querySelectorAll(".navbar-nav .nav-item[data-tab]").forEach((li) => {
      const on = li.dataset.tab === view;
      const link = li.querySelector(".nav-link");
      li.classList.toggle("active", on);
      link.classList.toggle("active", on);
      if (on) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    });
    const menu = $("#navbar-menu");
    if (menu.classList.contains("show")) window.tabler?.Collapse?.getOrCreateInstance(menu).hide();
    document.body.dataset.view = view;
    $("#c-mini").hidden = true;
    hideTip();
    if (view !== "list") closePane();
    if (view === "list") {
      if (!S.loaded) loadDemo();
      else requestAnimationFrame(drawGain);
    }
    if (view === "check" && !S.checkShown) {
      S.checkShown = true;
      fillSample("high").catch((e) => notice(e.message));
    }
    if (view === "model") showModel();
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
    S.offer = Number.isFinite(prefs.offer) ? prefs.offer : preset.offer_cost;
    S.miss = Number.isFinite(prefs.miss) ? prefs.miss : preset.miss_cost;
    renderScenarios();
  })();

  // ─── Loading a file ────────────────────────────────────────────────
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
    S.loaded = true;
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
    if (location.hash && ROUTES[location.hash.slice(1)] !== "list") location.hash = "#danh-sach";
    await scoreFile(content, { demo: false, name: file.name, type: isXlsx ? XLSX_TYPE : "text/csv" });
  }
  async function scoreFile(body, { demo, name, type }) {
    S.loaded = true; // an upload from another screen must not also load the sample
    await ready;
    const upload = $("#btn-upload");
    upload.classList.add("btn-loading");
    upload.setAttribute("aria-disabled", "true");
    $("#btn-export").disabled = true;
    $("#btn-demo").disabled = true;
    $("#file-info").textContent = `Đang chấm điểm ${name}…`;
    try {
      const result = await getJson("/batch", { method: "POST", headers: { "Content-Type": type }, body });
      notice("");
      applyBatch(result, demo, name);
      if (!demo) toast(`Đã chấm điểm ${num(result.n_scored)} khách trong ${name}`);
    } catch (e) {
      $("#file-info").textContent = S.rows.length ? "Không chấm được file mới; đang giữ kết quả trước đó." : "Chưa có dữ liệu. Tải file khách hàng lên để bắt đầu.";
      notice(`Không chấm điểm được ${name}: ${e.message}`);
    } finally {
      upload.classList.remove("btn-loading");
      upload.removeAttribute("aria-disabled");
      $("#btn-export").disabled = false;
      $("#btn-demo").disabled = false;
    }
  }

  function applyBatch(body, demo, name) {
    if (body.policy) S.policy = body.policy;
    const rows = body.rows.map((r) => {
      const s = signs(r.customer);
      return { ...r, p: r.churn_probability, signs: s, line: listLine(r.customer, s) };
    });
    rows.sort((a, b) => b.p - a.p);
    rows.forEach((r, i) => { r.rank = i + 1; });
    S.rows = rows;
    S.details.clear();
    S.cum = new Float64Array(rows.length + 1);
    S.totalRev = 0;
    rows.forEach((r, i) => {
      S.cum[i + 1] = S.cum[i] + r.p;
      S.totalRev += r.p * r.customer.MonthlyCharges;
    });
    S.totalP = S.cum[rows.length];
    S.dataKey = `${demo ? "demo" : name}:${rows.length}`;
    S.calls = allCalls[S.dataKey] || {};

    const time = new Date().toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" });
    const parts = [demo ? `Dữ liệu mẫu IBM Telco · ${num(rows.length)} khách` : `${name} · ${num(body.n_scored)} khách`, `chấm điểm lúc ${time}`];
    if (body.ignored_columns?.length) parts.push(`bỏ qua cột ${body.ignored_columns.join(", ")}`);
    $("#file-info").textContent = parts.join(" · ");
    $("#btn-demo").hidden = demo;
    renderBatchErrors(body);

    S.filter = "list";
    S.query = "";
    S.limit = PAGE;
    S.cur = null;
    $("#search").value = "";
    const saved = prefs.budgets[S.dataKey];
    setBudget(Number.isFinite(saved) ? saved : Math.round(rows.length * (S.policy?.k || 0.2)), false);
    if (rows.length && !narrow.matches) select(S.visible[0] || rows[0]);
    else showEmptyPane();
  }

  function renderBatchErrors(body) {
    const box = $("#batch-errors");
    if (!body.n_errors) {
      box.hidden = true;
      return;
    }
    const more = body.n_errors > body.errors.length ? h("li", null, `… và ${num(body.n_errors - body.errors.length)} dòng khác.`) : null;
    box.replaceChildren(h("details", null,
      h("summary", { class: "fw-medium" }, `${num(body.n_errors)} dòng không chấm được và đã bị bỏ qua (bấm để xem)`),
      h("ul", { class: "mt-2 mb-0" }, body.errors.map((e) => h("li", null, `Dòng ${e.row}${e.customer_id ? ` (${e.customer_id})` : ""}: ${e.message}`)), more)));
    box.hidden = false;
  }

  // ─── Call plan ─────────────────────────────────────────────────────
  const planInput = $("#plan-n");
  const planRange = $("#plan-range");
  planInput.addEventListener("change", () => setBudget(parseInt(planInput.value, 10) || 0));
  planRange.addEventListener("input", () => setBudget(Number(planRange.value)));
  $("#plan-minus").addEventListener("click", () => setBudget(S.budgetN - 10));
  $("#plan-plus").addEventListener("click", () => setBudget(S.budgetN + 10));
  $("#plan-presets").addEventListener("change", (e) => {
    if (!S.rows.length) return;
    const share = e.target.value;
    setBudget(share === "best" ? bestBudget().n : Math.round(Number(share) * S.rows.length));
  });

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

  function setBudget(n, save = true) {
    const total = S.rows.length;
    S.budgetN = Math.max(0, Math.min(total, Math.round(n)));
    if (document.activeElement !== planInput) planInput.value = S.budgetN;
    planInput.max = total;
    planRange.max = total;
    planRange.value = S.budgetN;
    if (save && S.dataKey) {
      prefs.budgets[S.dataKey] = S.budgetN;
      saveJson(PREFS_KEY, prefs);
    }
    renderSummary();
    renderFilters();
    renderList();
    renderProgress();
    if (S.cur) renderPanePos();
  }

  function renderSummary() {
    const n = S.budgetN;
    const N = S.rows.length;
    const caught = S.cum[n];
    const share = S.totalP ? caught / S.totalP : 0;
    countTo($("#st-n"), N, (v) => `${num(v)} khách`);
    $("#st-n-s").textContent = N ? `khoảng ${num(S.totalP)} người có thể rời mạng` : "khách trong file";
    countTo($("#st-rev"), S.totalRev, usd);
    countTo($("#st-hit"), n ? caught / n : 0, (v) => (n ? `${pct(v)} gọi trúng` : "—"));
    $("#st-hit-s").textContent = n ? `trong ${num(n)} khách được gọi` : "chưa chọn gọi khách nào";
    const net = netOf(n);
    const netEl = $("#st-net");
    countTo(netEl, net, usd);
    netEl.classList.toggle("neg", net < 0);
    const scenario = S.scenarios.find((x) => x.offer_cost === S.offer && x.miss_cost === S.miss);
    $("#st-net-s").textContent = `lợi ích ước tính, giả định ${scenario ? scenario.label.toLowerCase() : "tự nhập"}`;
    $("#nav-n").textContent = n ? num(n) : "";

    const head = $("#headline");
    if (!N) head.textContent = "Chưa có khách nào được chấm điểm.";
    else if (!n) head.textContent = "Chọn số khách tổng đài gọi được trong đợt này.";
    else head.replaceChildren("Gọi ", h("b", null, `${num(n)} khách`), " đầu danh sách để gặp khoảng ", h("b", null, `${num(caught)} trong ${num(S.totalP)}`),
      " người sắp rời mạng, tức ", h("b", { class: "text-primary" }, pct(share)), " số khách sắp rời.");
    $("#plan-share").textContent = N ? `Bằng ${pct(n / N)} số khách trong file; người có nguy cơ cao nhất được gọi trước.` : "";
    const best = bestBudget().n;
    $("#preset-best").textContent = N ? `Có lợi nhất (${num(best)})` : "Có lợi nhất";
    for (const input of $("#plan-presets").querySelectorAll("input")) {
      const target = input.value === "best" ? best : Math.round(Number(input.value) * N);
      input.checked = N > 0 && target === n;
    }
    drawGain();
  }

  // Share of the expected churners reached by calling the first i customers (cumulative gains),
  // against calling at random (the diagonal).
  function drawGain() {
    const box = $("#chart-gain");
    const W = box.clientWidth;
    const H = box.clientHeight;
    const n = S.rows.length;
    if (!W || !n || !S.totalP) return;
    const svg = sv("svg", { viewBox: `0 0 ${W} ${H}` });
    const L = 38, R = 10, T = 10, B = 22;
    const x = (i) => L + (i / n) * (W - L - R);
    const y = (v) => T + (1 - v) * (H - T - B);
    const gain = (i) => S.cum[i] / S.totalP;
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      svg.append(sv("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }));
      svg.append(sv("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end" }, pct(v)));
    }
    for (const s of [0, 0.5, 1]) svg.append(sv("text", { x: x(s * n), y: H - 4, "text-anchor": s === 0 ? "start" : s === 1 ? "end" : "middle" }, `${num(s * n)} khách`));
    const stride = Math.max(1, Math.ceil(n / 300));
    const pts = [];
    for (let i = 0; i <= n; i += stride) pts.push(i);
    if (pts[pts.length - 1] !== n) pts.push(n);
    const d = pts.map((i, k) => `${k ? "L" : "M"}${x(i).toFixed(1)},${y(gain(i)).toFixed(1)}`).join("");
    svg.append(sv("path", { class: "area", d: `${d}L${x(n)},${y(0)}L${x(0)},${y(0)}Z` }));
    svg.append(sv("line", { class: "rand", x1: x(0), y1: y(0), x2: x(n), y2: y(1) }));
    svg.append(sv("path", { class: "line", d }));
    const b = S.budgetN;
    // Direct label of the model curve, above it and clear of the budget marker.
    const i1 = [0.4, 0.62, 0.25].map((s) => Math.round(n * s)).find((i) => x(b) < x(i) - 100 || x(b) > x(i) + 6) ?? Math.round(n * 0.4);
    svg.append(sv("text", { class: "lab model", x: x(i1) - 4, y: y(gain(i1)) - 10, "text-anchor": "end" }, "Theo danh sách"));
    svg.append(sv("text", { class: "lab", x: x(n * 0.62) + 8, y: y(0.62) + 18 }, "Gọi ngẫu nhiên"));
    const right = x(b) > W * 0.78;
    svg.append(sv("line", { class: "now", x1: x(b), x2: x(b), y1: T, y2: H - B }));
    svg.append(sv("circle", { class: "now-dot", cx: x(b), cy: y(gain(b)), r: 5 }));
    svg.append(sv("text", { class: "now-lab", x: x(b) + (right ? -9 : 9), y: y(gain(b)) + 18, "text-anchor": right ? "end" : "start" }, pct(gain(b))));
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
      showTip(event, [`Gọi ${num(i)} khách (${pct(i / n)} số khách)`, `Theo mô hình: gặp ${pct(gain(i))} số khách sắp rời`, `Gọi ngẫu nhiên: khoảng ${pct(i / n)}`, "Bấm để chọn mức này"]);
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
    hit.addEventListener("click", (event) => setBudget(at(event)));
    svg.append(hit);
    box.replaceChildren(svg);
  }
  new ResizeObserver(() => drawGain()).observe($("#chart-gain"));

  // ─── Cost assumptions dialog ───────────────────────────────────────
  const costs = $("#costs");
  costs.addEventListener("shown.bs.modal", () => costChanged());
  $("#cost-offer").addEventListener("input", (e) => { S.offer = Math.max(0, Number(e.target.value) || 0); costChanged(true); });
  $("#cost-miss").addEventListener("input", (e) => { S.miss = Math.max(0, Number(e.target.value) || 0); costChanged(true); });
  $("#scenario-seg").addEventListener("change", (e) => {
    const s = S.scenarios.find((x) => x.id === e.target.value);
    if (!s) return;
    S.offer = s.offer_cost;
    S.miss = s.miss_cost;
    costChanged(true);
  });
  function renderScenarios() {
    $("#scenario-seg").replaceChildren(...S.scenarios.map((s) => h("label", { class: "form-selectgroup-item" },
      h("input", { type: "radio", name: "scenario", value: s.id, class: "form-selectgroup-input" }),
      h("span", { class: "form-selectgroup-label" }, s.label))));
    costChanged();
  }
  function costChanged(save = false) {
    const offer = $("#cost-offer");
    const miss = $("#cost-miss");
    if (document.activeElement !== offer) offer.value = S.offer;
    if (document.activeElement !== miss) miss.value = S.miss;
    const match = S.scenarios.find((s) => s.offer_cost === S.offer && s.miss_cost === S.miss);
    for (const input of $("#scenario-seg").querySelectorAll("input")) input.checked = input.value === match?.id;
    if (save) {
      prefs.offer = S.offer;
      prefs.miss = S.miss;
      saveJson(PREFS_KEY, prefs);
    }
    if (!S.rows.length) return;
    renderSummary();
    if (costs.classList.contains("show")) drawNet();
    const best = bestBudget();
    const line = $("#best-line");
    if (best.n === S.budgetN) line.textContent = `Số khách đang chọn (${num(S.budgetN)}) cho lợi ích cao nhất: ${usd(best.net)}.`;
    else line.replaceChildren(`Lợi ích cao nhất khi gọi ${num(best.n)} khách: ${usd(best.net)}. `,
      h("button", { type: "button", class: "btn btn-sm btn-outline-success ms-1", onclick: () => { setBudget(best.n); costChanged(); } }, `Chọn ${num(best.n)} khách`));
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
    const L = 56, R = 8, T = 14, B = 22;
    const stride = Math.max(1, Math.ceil(n / 300));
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
      svg.append(sv("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, Math.abs(v) >= 10000 ? `${num(v / 1000)} nghìn` : num(v)));
    }
    for (const share of [0, 0.5, 1]) {
      svg.append(sv("text", { x: x(share * n), y: H - 4, "text-anchor": share === 0 ? "start" : share === 1 ? "end" : "middle" }, `${num(share * n)} khách`));
    }
    const d = pts.map(([i, v], k) => `${k ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
    svg.append(sv("path", { class: "area", d: `${d}L${x(n)},${y(0)}L${x(0)},${y(0)}Z` }));
    svg.append(sv("path", { class: "line", d }));
    const nowX = x(S.budgetN);
    svg.append(sv("line", { class: "now", x1: nowX, x2: nowX, y1: T, y2: H - B }));
    if (best.n > 0) {
      svg.append(sv("circle", { class: "best", cx: x(best.n), cy: y(best.net), r: 6 }));
      const right = x(best.n) > W * 0.7;
      svg.append(sv("text", { class: "best-l", x: x(best.n) + (right ? -10 : 10), y: y(best.net) - 10, "text-anchor": right ? "end" : "start" }, "Có lợi nhất"));
    }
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
      showTip(event, [`Gọi ${num(i)} khách`, `Lợi ích ước tính ${usd(netOf(i))}`, "Bấm để chọn mức này"]);
    });
    hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); hideTip(); });
    hit.addEventListener("click", (event) => { setBudget(at(event)); costChanged(); });
    svg.append(hit);
    box.replaceChildren(svg);
  }
  new ResizeObserver(() => { if (costs.classList.contains("show")) drawNet(); }).observe($("#chart-net"));

  // ─── Call list ─────────────────────────────────────────────────────
  const outcomeOf = (r) => S.calls[r.customer_id]?.o;
  $("#search").addEventListener("input", (e) => { S.query = e.target.value.trim().toLowerCase(); S.limit = PAGE; renderList(); });
  $("#more").addEventListener("click", () => { S.limit += PAGE; renderList(); });

  function renderFilters() {
    let todo = 0;
    let later = 0;
    for (const r of S.rows) {
      const o = outcomeOf(r);
      if (r.rank <= S.budgetN && !OUTCOME[o]?.done) todo += 1;
      if (o === "later") later += 1;
    }
    const filters = [["list", "Danh sách gọi", S.budgetN], ["todo", "Còn phải gọi", todo]];
    if (later || S.filter === "later") filters.push(["later", "Hẹn gọi lại", later]);
    filters.push(["all", "Tất cả", S.rows.length]);
    $("#filters").replaceChildren(...filters.map(([id, label, count]) => h("li", { class: "nav-item" }, h("button", {
      type: "button", class: `nav-link${S.filter === id ? " active" : ""}`, "data-filter": id, "aria-pressed": String(S.filter === id),
      onclick: () => { S.filter = id; S.limit = PAGE; renderFilters(); renderList(); },
    }, label, h("span", { class: `badge ${S.filter === id ? "bg-primary text-white" : "bg-secondary-lt"}` }, num(count))))));
  }

  function visibleRows() {
    return S.rows.filter((r) => {
      const o = outcomeOf(r);
      if (S.filter === "list" && r.rank > S.budgetN) return false;
      if (S.filter === "todo" && (r.rank > S.budgetN || OUTCOME[o]?.done)) return false;
      if (S.filter === "later" && o !== "later") return false;
      return !S.query || r.customer_id.toLowerCase().includes(S.query);
    });
  }

  function outcomeCell(r) {
    const entry = S.calls[r.customer_id];
    const o = OUTCOME[entry?.o];
    return [o ? h("span", { class: `badge bg-${o.color}-lt` }, o.label)
      : h("span", { class: "text-secondary" }, r.rank <= S.budgetN ? "Chưa gọi" : "Ngoài danh sách"),
    entry?.note ? h("div", { class: "text-secondary small o-note", title: entry.note }, entry.note) : null];
  }

  function rowEl(r) {
    const pick = () => select(r, { open: true });
    return h("tr", {
      tabindex: 0, "data-id": r.customer_id, class: S.cur === r ? "sel" : null, onclick: pick,
      onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } },
    },
    h("td", { class: "c-rank" }, num(r.rank)),
    h("td", { class: "c-who" }, h("div", { class: "d-flex align-items-center" },
      h("span", { class: `avatar avatar-sm me-2 flex-shrink-0 bg-${TIER_COLOR[r.tier]}-lt`, "aria-hidden": "true" }, initials(r.customer_id)),
      h("div", { class: "flex-fill", style: "min-width:0" }, h("div", { class: "fw-medium num" }, r.customer_id), h("div", { class: "text-secondary small who-line" }, r.line)))),
    h("td", { class: "c-risk" }, h("div", { class: "d-flex align-items-center gap-2" }, h("span", { class: "fw-bold num" }, pct(r.p)), status(r.tier, tierLabel(r.tier))),
      bar(r.p, TIER_COLOR[r.tier])),
    h("td", { class: "c-offer" }, r.offer
      ? [h("div", null, OFFER_SHORT[r.offer.code] || r.offer.label), h("div", { class: "text-secondary small" }, `nguy cơ còn ${pct(r.offer.churn_probability)}`)]
      : h("span", { class: "text-secondary" }, "—")),
    h("td", { class: "c-out" }, outcomeCell(r)));
  }

  function renderList() {
    const rows = S.visible = visibleRows();
    const slice = rows.slice(0, S.limit);
    const body = $("#list-body");
    if (!slice.length) {
      const empty = !S.rows.length ? "Chưa có dữ liệu."
        : S.query ? `Không có khách nào có mã chứa “${S.query}”.`
          : S.filter === "todo" && S.budgetN ? "Đã gọi xong cả danh sách. Xuất Excel để báo cáo kết quả."
            : S.budgetN === 0 && S.filter !== "all" ? "Chưa chọn gọi khách nào. Nhập số khách tổng đài gọi được ở phần Kế hoạch gọi."
              : "Không có khách nào.";
      body.replaceChildren(h("tr", { class: "empty-row" }, h("td", { colspan: 5 }, empty)));
    } else {
      body.replaceChildren(...slice.map(rowEl));
    }
    const left = rows.length - slice.length;
    $("#list-count").textContent = rows.length ? `Hiển thị ${num(slice.length)} trong ${num(rows.length)} khách` : "";
    const more = $("#more");
    more.hidden = left <= 0;
    more.textContent = `Xem thêm ${num(Math.min(PAGE, left))} khách`;
  }

  function renderProgress() {
    const counts = Object.fromEntries(OUTCOMES.map((o) => [o.id, 0]));
    let done = 0;
    for (let i = 0; i < S.budgetN; i += 1) {
      const o = outcomeOf(S.rows[i]);
      if (o) { counts[o] += 1; done += 1; }
    }
    const total = S.budgetN;
    countTo($("#progress-done"), done, num);
    $("#progress-total").textContent = `/ ${num(total)} khách đã có kết quả`;
    $("#progress-pct").textContent = total ? pct(done / total) : "";
    $("#progress-bar").replaceChildren(...OUTCOMES.filter((o) => counts[o.id]).map((o) => h("div", {
      class: `progress-bar bg-${o.color}`, style: `width:${((counts[o.id] / total) * 100).toFixed(2)}%`, title: `${o.label}: ${num(counts[o.id])}`,
    })));
    $("#progress-list").replaceChildren(...OUTCOMES.map((o) => h("div", { class: "row-o" },
      h("span", { class: `status-dot status-${o.color}` }), o.label, h("b", null, num(counts[o.id])))));
    $("#progress-reset").hidden = !Object.keys(S.calls).length;
  }
  $("#progress-reset").addEventListener("click", () => {
    if (!window.confirm("Xóa toàn bộ kết quả và ghi chú cuộc gọi đã ghi cho file này?")) return;
    const before = S.calls;
    S.calls = {};
    saveCalls();
    refreshCalls();
    toast("Đã xóa kết quả cuộc gọi", () => { S.calls = before; saveCalls(); refreshCalls(); });
  });
  function saveCalls() {
    if (Object.keys(S.calls).length) allCalls[S.dataKey] = S.calls;
    else delete allCalls[S.dataKey];
    saveJson(CALLS_KEY, allCalls);
  }
  function refreshCalls() {
    renderFilters();
    renderList();
    renderProgress();
    if (S.cur) renderOutcomeButtons(S.cur);
  }

  $("#btn-export").addEventListener("click", () => {
    const rows = S.rows.slice(0, S.budgetN);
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
      { title: "Ghi chú", width: 40 },
    ];
    const data = rows.map((r) => {
      const c = r.customer;
      const entry = S.calls[r.customer_id];
      return [r.rank, r.customer_id, r.p, tierLabel(r.tier), r.signs.map(capitalize).join("; "), r.offer?.label ?? "",
        r.offer?.churn_probability ?? "", CONTRACT_VI[c.Contract] || c.Contract, c.tenure, c.MonthlyCharges,
        PAYMENT_VI[c.PaymentMethod] || c.PaymentMethod, INTERNET_VI[c.InternetService] || c.InternetService,
        OUTCOME[entry?.o]?.label ?? "", entry?.note ?? ""];
    });
    download(window.makeXlsx({ sheet: "Danh sách gọi", columns, rows: data }), `danh_sach_goi_${today()}.xlsx`, XLSX_TYPE);
    toast(`Đã xuất ${num(rows.length)} khách ra Excel`);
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

  // The Excel template (header and 20 customers of the sample file), from the file guide.
  $("#btn-template").addEventListener("click", async () => {
    try {
      const lines = (await sampleCsv()).trim().split(/\r?\n/);
      const header = lines[0].split(",");
      const formats = { tenure: "int", SeniorCitizen: "int", MonthlyCharges: "money", TotalCharges: "money" };
      const columns = header.map((title) => ({ title, format: formats[title] || "text", width: title === "PaymentMethod" ? 24 : 15 }));
      const rows = lines.slice(1, 21).map((line) => line.split(","));
      download(window.makeXlsx({ sheet: "Khách hàng", columns, rows }), "mau_file_khach_hang.xlsx", XLSX_TYPE);
      toast("Đã tải file mẫu");
    } catch (e) {
      notice(e.message);
    }
  });

  // ─── Selected customer pane ────────────────────────────────────────
  const pane = $("#pane");
  const noteInput = $("#pane-note");
  let noteTimer = 0;

  function showEmptyPane() {
    $("#pane-empty").hidden = false;
    $("#pane-in").hidden = true;
  }
  function openPane() {
    if (!narrow.matches) return;
    pane.classList.add("open");
    document.body.classList.add("lock");
    $("#pane-close").focus({ preventScroll: true });
  }
  function closePane() {
    if (!pane.classList.contains("open")) return;
    pane.classList.remove("open");
    document.body.classList.remove("lock");
    document.querySelector(`#list-body tr[data-id="${CSS.escape(S.cur?.customer_id || "")}"]`)?.focus();
  }
  $("#pane-close").addEventListener("click", closePane);
  narrow.addEventListener("change", () => {
    if (!narrow.matches) { pane.classList.remove("open"); document.body.classList.remove("lock"); }
  });

  function saveNote(r) {
    clearTimeout(noteTimer);
    if (!r) return;
    const text = noteInput.value.trim();
    const entry = S.calls[r.customer_id] || {};
    if ((entry.note || "") === text) return;
    if (text) entry.note = text; else delete entry.note;
    if (entry.o || entry.note) S.calls[r.customer_id] = entry; else delete S.calls[r.customer_id];
    saveCalls();
  }
  noteInput.addEventListener("input", () => {
    const r = S.cur;
    clearTimeout(noteTimer);
    noteTimer = setTimeout(() => saveNote(r), 400);
  });
  noteInput.addEventListener("change", () => { saveNote(S.cur); renderList(); });

  function select(r, { open = false, scroll = false } = {}) {
    if (S.cur && S.cur !== r) saveNote(S.cur);
    S.cur = r;
    document.querySelectorAll("#list-body tr").forEach((tr) => tr.classList.toggle("sel", tr.dataset.id === r.customer_id));
    if (scroll) document.querySelector(`#list-body tr[data-id="${CSS.escape(r.customer_id)}"]`)?.scrollIntoView({ block: "nearest" });
    renderPane(r);
    if (open) openPane();
  }

  function renderPanePos() {
    const r = S.cur;
    const i = S.visible.indexOf(r);
    $("#pane-pos").textContent = `Hạng ${num(r.rank)} / ${num(S.rows.length)} · ${r.rank <= S.budgetN ? "trong danh sách gọi" : "ngoài danh sách gọi"}`;
    $("#pane-prev").disabled = i <= 0;
    $("#pane-next").disabled = i < 0 || i >= S.visible.length - 1;
  }
  function renderOutcomeButtons(r) {
    const o = outcomeOf(r);
    for (const b of $("#outcomes").children) {
      const on = b.dataset.o === o;
      b.classList.toggle("active", on);
      b.setAttribute("aria-pressed", String(on));
    }
  }

  async function renderPane(r) {
    $("#pane-empty").hidden = true;
    const inner = $("#pane-in");
    inner.hidden = false;
    inner.classList.remove("swap");
    void inner.offsetWidth;
    inner.classList.add("swap");
    $("#pane-scroll").scrollTop = 0;
    const avatar = $("#pane-avatar");
    avatar.className = `avatar me-3 bg-${TIER_COLOR[r.tier]}-lt`;
    avatar.textContent = initials(r.customer_id);
    $("#pane-id").textContent = r.customer_id;
    renderPanePos();
    const pEl = $("#pane-p");
    pEl.className = `risk-big ${r.tier}`;
    countTo(pEl, r.p, (v) => pct(v));
    $("#pane-tier").replaceChildren(status(r.tier));
    $("#pane-action").textContent = `${tierAction(r.tier)} · cước ${money(r.customer.MonthlyCharges)} USD/tháng`;
    riskBar($("#pane-bar"), r.p, r.tier);
    noteInput.value = S.calls[r.customer_id]?.note || "";
    renderOutcomeButtons(r);
    renderFacts($("#pane-facts"), r.customer);
    $("#pane-why-h").textContent = `Vì sao nguy cơ ${tierLabel(r.tier).toLowerCase()}`;

    const fill = (info) => {
      const best = renderOffers($("#pane-offer"), r.p, r.tier, info?.offers ?? null, r.offer ?? null);
      renderScript($("#pane-script"), r.customer, best);
      renderWhy($("#pane-why"), info?.explanation ?? null, r.customer);
    };
    fill(null);
    try {
      const info = await detailsOf(r);
      if (S.cur === r) fill(info);
      const next = S.visible[S.visible.indexOf(r) + 1];
      if (next) detailsOf(next).catch(() => {});
    } catch (e) {
      if (S.cur === r) $("#pane-why").replaceChildren(h("div", { class: "text-secondary" }, `Không tải được lý do: ${e.message}`));
    }
  }

  function move(step) {
    const vis = S.visible;
    const target = vis[vis.indexOf(S.cur) + step];
    if (!target) return;
    if (vis.indexOf(target) >= S.limit) { S.limit += PAGE; renderList(); }
    select(target, { scroll: true });
  }
  $("#pane-prev").addEventListener("click", () => move(-1));
  $("#pane-next").addEventListener("click", () => move(1));

  function record(r, id) {
    saveNote(r);
    const before = S.calls[r.customer_id] ? { ...S.calls[r.customer_id] } : null;
    const entry = S.calls[r.customer_id] || {};
    const same = entry.o === id;
    if (same) delete entry.o; else entry.o = id;
    if (entry.o || entry.note) S.calls[r.customer_id] = entry; else delete S.calls[r.customer_id];
    saveCalls();
    const vis = S.visible;
    const next = same ? null : vis[vis.indexOf(r) + 1];
    refreshCalls();
    const undo = () => {
      if (before) S.calls[r.customer_id] = before; else delete S.calls[r.customer_id];
      saveCalls();
      refreshCalls();
      select(r, { scroll: true });
    };
    if (same) {
      toast(`${r.customer_id}: đã bỏ kết quả`, undo);
      return;
    }
    toast(`${r.customer_id}: ${OUTCOME[id].label}`, undo);
    if (next) select(next, { scroll: true });
    else renderPanePos();
  }
  $("#outcomes").addEventListener("click", (e) => {
    const button = e.target.closest("button");
    if (button && S.cur) record(S.cur, button.dataset.o);
  });

  document.addEventListener("keydown", (e) => {
    if (document.body.dataset.view !== "list" || !S.cur || modalOpen()) return;
    if (e.key === "Escape") { closePane(); return; }
    if (e.target.closest?.("input, select, textarea") || e.ctrlKey || e.metaKey || e.altKey) return;
    if (narrow.matches && !pane.classList.contains("open")) return;
    if (e.key === "ArrowDown" || e.key === "j") { e.preventDefault(); move(1); }
    else if (e.key === "ArrowUp" || e.key === "k") { e.preventDefault(); move(-1); }
    else if (OUTCOMES[Number(e.key) - 1]) { e.preventDefault(); record(S.cur, OUTCOMES[Number(e.key) - 1].id); }
  });

  // ─── Check one customer: live scoring ──────────────────────────────
  const form = $("#predict-form");
  const C = {};
  const check = { quick: 0, full: 0, token: 0, last: 0, applied: 0 };
  form.addEventListener("submit", (e) => e.preventDefault());

  const tenureRange = $("#tenure");
  const tenureNum = $("#tenure-n");
  const chargeRange = $("#MonthlyCharges");
  const chargeNum = $("#charge-n");
  tenureRange.addEventListener("input", () => { C.tenure = Number(tenureRange.value); syncControls(); changed(); });
  tenureNum.addEventListener("input", () => { C.tenure = Math.max(0, Math.min(1200, parseInt(tenureNum.value, 10) || 0)); syncControls(tenureNum); changed(); });
  chargeRange.addEventListener("input", () => { C.MonthlyCharges = Number(chargeRange.value); syncControls(); changed(); });
  chargeNum.addEventListener("input", () => { C.MonthlyCharges = Math.max(0, Math.min(10000, Number(chargeNum.value) || 0)); syncControls(chargeNum); changed(); });
  $("#PaymentMethod").addEventListener("change", (e) => { C.PaymentMethod = e.target.value; changed(); });

  form.querySelectorAll(".form-selectgroup[data-name]").forEach((group) => group.addEventListener("change", (e) => {
    const value = e.target.value;
    switch (group.dataset.name) {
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
      default: C[group.dataset.name] = value;
    }
    syncControls();
    changed();
  }));
  $("#addons").addEventListener("change", (e) => {
    if (C.InternetService === "No") return;
    C[e.target.value] = e.target.checked ? "Yes" : "No";
    changed();
  });
  form.querySelectorAll(".form-switch input").forEach((input) => input.addEventListener("change", () => {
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
    $("#PaymentMethod").value = C.PaymentMethod;
    const phone = C.PhoneService === "No" ? "none" : C.MultipleLines === "Yes" ? "many" : "one";
    form.querySelectorAll(".form-selectgroup[data-name]").forEach((group) => {
      const current = group.dataset.name === "phone" ? phone : C[group.dataset.name];
      for (const input of group.querySelectorAll("input")) input.checked = input.value === current;
    });
    const noInternet = C.InternetService === "No";
    $("#addons").classList.toggle("disabled", noInternet);
    for (const input of $("#addons").querySelectorAll("input")) {
      input.checked = C[input.value] === "Yes";
      input.disabled = noInternet;
    }
    form.querySelectorAll(".form-switch input").forEach((input) => {
      const v = C[input.dataset.name];
      input.checked = v === "Yes" || Number(v) === 1;
    });
  }

  // Phones: the result sits below the form, so a small bar keeps the score in sight while editing.
  const mini = $("#c-mini");
  let resultInView = true;
  const syncMini = () => { mini.hidden = resultInView || document.body.dataset.view !== "check" || $("#c-p").textContent === "—"; };
  new IntersectionObserver(([entry]) => { resultInView = entry.isIntersecting; syncMini(); }).observe($("#check-result"));
  mini.addEventListener("click", () => $("#check-result").scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" }));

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
    $("#c-more").classList.add("stale");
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
      // Any answer newer than the one shown moves the number, even if a later request is pending.
      if (token < check.applied) return;
      check.applied = token;
      const pEl = $("#c-p");
      pEl.className = `risk-big ${r.tier}`;
      countTo(pEl, r.churn_probability, (v) => pct(v));
      $("#c-badge").replaceChildren(status(r.tier));
      const miniP = $("#c-mini-p");
      miniP.className = r.tier;
      miniP.textContent = pct(r.churn_probability);
      $("#c-mini-t").replaceChildren(status(r.tier, tierLabel(r.tier)));
      syncMini();
      riskBar($("#c-bar"), r.churn_probability, r.tier);
      $("#c-tier").textContent = `${tierAction(r.tier)}.${r.tier === "high" ? ` Khách thuộc nhóm ${pct(S.policy?.k ?? 0.2)} có nguy cơ cao nhất.` : ""}`;
      if (!full || token !== check.token) return;
      notice("");
      $("#c-more").classList.remove("stale");
      renderOffers($("#c-offer"), r.churn_probability, r.tier, r.offers || [], undefined);
      $("#c-why-h").textContent = `Vì sao nguy cơ ${tierLabel(r.tier).toLowerCase()}`;
      renderWhy($("#c-why"), r.explanation || [], data);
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
  async function showModel() {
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
    const rows = c.top_k_policy.rows;
    const dep = rows.find((row) => row.k === p?.k) || rows[0];
    $("#model-title").textContent = `Gọi ${pct(dep.k)} khách có nguy cơ cao nhất là gặp được ${pct(dep.recall)} số khách sắp rời mạng`;
    $("#model-lede").textContent = `Đo trên ${num(c.data.test)} khách mà mô hình chưa thấy khi học (tỉ lệ rời mạng thực tế ${pct(m.baseline_average_precision, 1)}). `
      + `Mô hình học từ ${num(c.data.train)} khách của bộ dữ liệu mẫu IBM Telco (bản ${c.release}).`;

    const stat = (label, value, color, ratio, text) => h("div", { class: "col-sm-4" }, h("div", { class: "card" }, h("div", { class: "card-body" },
      h("div", { class: "subheader" }, label), h("div", { class: "h1 mb-2" }, value),
      ratio == null ? null : bar(ratio, color, "progress-sm mb-2"), h("div", { class: "text-secondary" }, text))));
    $("#model-stats").replaceChildren(
      stat("Tỉ lệ gọi trúng", pct(dep.precision), "green", dep.precision, `số khách được gọi thực sự đang định rời mạng, khi gọi ${pct(dep.k)} số khách`),
      stat("Tìm ra khách sắp rời", pct(dep.recall), "primary", dep.recall, `số khách sắp rời nằm trong ${pct(dep.k)} khách có nguy cơ cao nhất`),
      stat("So với gọi ngẫu nhiên", `gấp ${dec(dep.lift, 1)} lần`, null, null, "số khách sắp rời gặp được, với cùng số cuộc gọi"));

    $("#k-note").textContent = "Đo trên tập kiểm tra: gọi nhóm khách có nguy cơ cao nhất theo mô hình thì trúng và tìm ra bao nhiêu.";
    const cell = (v, color) => h("div", { class: "d-flex align-items-center gap-2" }, h("span", { class: "num fw-medium", style: "width:2.75rem" }, pct(v)), bar(v, color, "progress-sm flex-fill"));
    $("#k-body").replaceChildren(...rows.map((row) => h("tr", { class: row === dep ? "table-active" : null },
      h("td", null, `Gọi ${pct(row.k)} số khách`, row === dep ? h("span", { class: "badge bg-primary-lt ms-2" }, "Đang dùng") : null),
      h("td", { style: "min-width:12rem" }, cell(row.precision, "green")),
      h("td", { style: "min-width:12rem" }, cell(row.recall, "primary")),
      h("td", { class: "text-end num" }, `gấp ${dec(row.lift, 1)} lần`))));

    const rules = p.fallback
      ? [["high", `từ ${pct(p.high_cutoff, PCT_DIGITS)}`], ["low", `dưới ${pct(p.high_cutoff, PCT_DIGITS)}`]]
      : [["high", `từ ${pct(p.high_cutoff, PCT_DIGITS)}`], ["medium", `từ ${pct(p.medium_cutoff, PCT_DIGITS)} đến dưới ${pct(p.high_cutoff, PCT_DIGITS)}`], ["low", `dưới ${pct(p.medium_cutoff, PCT_DIGITS)}`]];
    $("#tiers").replaceChildren(...rules.map(([tier, rule]) => h("div", { class: "list-group-item" }, h("div", { class: "row align-items-center g-2" },
      h("div", { class: "col-12 col-sm-auto tier-c" }, status(tier, tierLabel(tier))),
      h("div", { class: "col" }, `Nguy cơ ${rule}`),
      h("div", { class: "col-auto fw-medium" }, tierAction(tier))))));
    $("#policy-note").textContent = p.fallback
      ? (p.note || "Đang dùng chính sách dự phòng một ngưỡng.")
      : `Mốc cắt được chọn để khoảng ${pct(p.k)} khách rơi vào mức Cao, theo năng lực gọi giả định của tổng đài. Ở màn hình Danh sách gọi có thể đổi số khách sẽ gọi.`;
    $("#limits").replaceChildren(...(c.limitations || []).map((text) => h("div", { class: "list-group-item d-flex gap-2" },
      icon("alert-triangle", "text-yellow flex-shrink-0 mt-1"), h("span", null, text))));

    $("#metrics-table tbody").replaceChildren(...[
      ["AP (Average Precision)", dec(m.average_precision), `chọn ngẫu nhiên: ${dec(m.baseline_average_precision)}`],
      ["ROC-AUC", dec(m.roc_auc), "khả năng xếp khách rời lên trước khách ở lại"],
      ["Sai số hiệu chỉnh (ECE)", dec(m.ece), `trước hiệu chỉnh: ${dec(m.ece_before_calibration)}`],
      ["Brier", dec(m.brier), `trước hiệu chỉnh: ${dec(m.brier_before_calibration)}`],
    ].map(([k, v, note]) => h("tr", null, h("th", { scope: "row", class: "fw-medium" }, k), h("td", { class: "text-end num fw-bold" }, v), h("td", { class: "text-secondary" }, note))));
    const ap = Object.entries(c.ten_splits.average_precision).sort((a, b) => b[1][0] - a[1][0]);
    $("#cmp-table tbody").replaceChildren(...ap.map(([name, [mean, sd]]) => h("tr", { class: name === "RandomForest" ? "table-active fw-medium" : null },
      h("td", null, MODEL_NAMES[name] || name), h("td", { class: "text-end num" }, `${dec(mean)} ± ${dec(sd)}`))));
    const params = meta.rf_best_params || {};
    const factsList = [
      ["Dữ liệu", `${c.data.name}: ${num(c.data.customers)} khách, ${pct(c.data.churn_rate, 1)} rời mạng`],
      ["Chia dữ liệu", `${num(c.data.train)} huấn luyện · ${num(c.data.validation)} validation · ${num(c.data.test)} kiểm tra (seed 42)`],
      ["Đầu vào", `${c.data.input_columns} cột hồ sơ và 6 đặc trưng tạo thêm; bỏ TotalCharges vì trùng thông tin`],
      ["Rừng ngẫu nhiên", `${params.classifier__n_estimators ?? "—"} cây, sâu tối đa ${params.classifier__max_depth ?? "—"}, max_features ${params.classifier__max_features ?? "—"}, lá tối thiểu ${params.classifier__min_samples_leaf ?? "—"}`],
      ["Hiệu chỉnh xác suất", "Platt (sigmoid), 5 fold, một rừng"],
      ["Môi trường", `scikit-learn ${meta.sklearn_version || "—"} · Python ${meta.python_version || "—"}`],
    ];
    $("#facts").replaceChildren(...factsList.map(([k, v]) => h("div", { class: "datagrid-item" }, h("div", { class: "datagrid-title" }, k), h("div", { class: "datagrid-content" }, v))));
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
