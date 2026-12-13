"use strict";
/**
 * Cảnh báo rời mạng: web app of the churn API.
 *
 * Three screens (hash routes; the old #chien-dich and #khach-hang still work):
 *   #danh-sach  score a customer file (POST /batch, CSV or Excel), plan how many to call,
 *               the call list with signs and the best offer, customer detail drawer, Excel export
 *   #kiem-tra   one customer from a form (POST /predict): risk, reasons, offers
 *   #mo-hinh    what the model does, in business terms, with the technical card folded away
 *
 * ?sample=high|low opens a sample customer on #kiem-tra and checks it on load (screenshots).
 * Screenshot scripts can wait for <body data-state="done">; data-tier holds high / medium / low.
 *
 * Values from the API and from uploaded files are always inserted as text (textContent),
 * never as markup.
 */
{
  const API = window.location.origin;
  const PAGE_SIZE = 25;
  const PCT_DIGITS = 2; // cutoffs on the model screen, as in the tier reason of the API

  // ─── Formatting (Vietnamese: 1.057 and 0,665) ─────────────────────
  const nf0 = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 0 });
  const num = (x) => nf0.format(Math.round(x));
  const dec = (x, d = 3) => Number(x).toFixed(d).replace(".", ",");
  const pct = (x, d = 0) => `${(x * 100).toFixed(d).replace(".", ",")}%`;
  const usd = (x) => `${x < 0 ? "−" : ""}${nf0.format(Math.abs(Math.round(x)))} USD`;
  const money = (x) => Number(x).toFixed(2).replace(".", ",");

  const TIERS = ["high", "medium", "low"];
  const DEFAULT_TIERS = { high: "Cao", medium: "Trung bình", low: "Thấp" };
  const CONTRACT_VI = { "Month-to-month": "Theo tháng", "One year": "1 năm", "Two year": "2 năm" };
  const PAYMENT_VI = {
    "Electronic check": "Séc điện tử", "Mailed check": "Séc gửi bưu điện",
    "Bank transfer (automatic)": "Chuyển khoản tự động", "Credit card (automatic)": "Thẻ tín dụng tự động",
  };
  const INTERNET_VI = { "Fiber optic": "Cáp quang", DSL: "DSL", No: "Không dùng" };
  const ADDON_VI = {
    OnlineSecurity: "bảo mật trực tuyến", OnlineBackup: "sao lưu trực tuyến", DeviceProtection: "bảo hành thiết bị",
    TechSupport: "hỗ trợ kỹ thuật", StreamingTV: "truyền hình", StreamingMovies: "gói phim",
  };
  const ADDONS = Object.keys(ADDON_VI);
  const OFFER_SHORT = {
    contract_one_year: "Hợp đồng 1 năm", contract_two_year: "Hợp đồng 2 năm", tech_support: "Tặng hỗ trợ kỹ thuật",
    online_security: "Tặng bảo mật trực tuyến", auto_payment: "Thanh toán tự động",
  };
  const capitalize = (text) => text.charAt(0).toUpperCase() + text.slice(1);
  const INT_FIELDS = ["tenure", "SeniorCitizen"];
  const FLOAT_FIELDS = ["MonthlyCharges"];
  const MODEL_NAMES = {
    RandomForest: "Random Forest (đang dùng)", LogReg: "Hồi quy logistic", SVM_Linear: "SVM tuyến tính",
    SVM_RBF: "SVM nhân RBF", KNN: "KNN", DecisionTree: "Cây quyết định",
  };
  const FALLBACK_SCENARIOS = [
    { id: "conservative", label: "Thận trọng", offer_cost: 50, miss_cost: 179.21 },
    { id: "moderate", label: "Trung bình", offer_cost: 30, miss_cost: 268.82 },
    { id: "optimistic", label: "Lạc quan", offer_cost: 20, miss_cost: 896.06 },
  ];

  const S = {
    policy: null, card: null, cardShown: false, scenarios: FALLBACK_SCENARIOS,
    rows: [], cum: new Float64Array(1), totalP: 0, totalRev: 0, tierCount: { high: 0, medium: 0, low: 0 },
    budgetN: 0, offer: 30, miss: 268.82, filter: "call", query: "", sort: "risk", page: 0,
    batchLoaded: false, sampleCsv: null, details: new Map(),
    drawer: { rows: [], index: -1, token: 0, opener: null },
    checkShown: false, checkToken: 0,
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
  const SVGNS = "http://www.w3.org/2000/svg";
  function sv(tag, attrs, text) {
    const node = document.createElementNS(SVGNS, tag);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
    if (text != null) node.textContent = text;
    return node;
  }
  const tierLabel = (tier) => S.policy?.tiers?.[tier]?.label || DEFAULT_TIERS[tier];
  const tag = (tier, text) => h("span", { class: `tag ${tier}` }, text ?? tierLabel(tier));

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
    tip.replaceChildren(...lines.map((line, i) => h("div", i === 0 ? { style: "font-weight:600" } : null, line)));
    tip.hidden = false;
    tip.style.left = `${Math.min(event.clientX + 14, window.innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${Math.min(event.clientY + 14, window.innerHeight - tip.offsetHeight - 8)}px`;
  }
  const hideTip = () => { tip.hidden = true; };

  // ─── Plain-language descriptions of a customer ─────────────────────
  // Signs: profile traits that go with churn in the IBM data (report, chương 3), shown in the
  // list and the export. The drawer shows the model's own reasons for the customer.
  function signs(c) {
    const out = [];
    if (c.tenure <= 12) out.push(c.tenure === 0 ? "Khách mới trong tháng" : `Mới dùng ${c.tenure} tháng`);
    if (c.Contract === "Month-to-month") out.push("Hợp đồng theo tháng");
    if (c.PaymentMethod === "Electronic check") out.push("Séc điện tử");
    if (c.InternetService === "Fiber optic") out.push("Dùng cáp quang");
    if (c.InternetService !== "No" && c.TechSupport === "No" && c.OnlineSecurity === "No") out.push("Chưa có bảo mật, hỗ trợ");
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

  function profile(c) {
    const addons = ADDONS.filter((a) => c[a] === "Yes").map((a) => ADDON_VI[a]);
    const phone = c.PhoneService === "Yes" ? (c.MultipleLines === "Yes" ? "Có, nhiều đường dây" : "Có, một đường dây") : "Không";
    const person = [c.gender === "Female" ? "Nữ" : "Nam", c.SeniorCitizen === 1 ? "từ 65 tuổi" : null,
      c.Partner === "Yes" ? "có vợ/chồng" : "không có vợ/chồng", c.Dependents === "Yes" ? "có người phụ thuộc" : null].filter(Boolean);
    return [
      ["Đã dùng dịch vụ", c.tenure === 0 ? "Dưới 1 tháng" : `${num(c.tenure)} tháng`],
      ["Hợp đồng", CONTRACT_VI[c.Contract] || c.Contract],
      ["Cước tháng", `${money(c.MonthlyCharges)} USD`],
      ["Thanh toán", `${PAYMENT_VI[c.PaymentMethod] || c.PaymentMethod}${c.PaperlessBilling === "Yes" ? ", hóa đơn điện tử" : ""}`],
      ["Internet", INTERNET_VI[c.InternetService] || c.InternetService],
      ["Dịch vụ cộng thêm", c.InternetService === "No" ? "—" : addons.length ? capitalize(addons.join(", ")) : "Chưa dùng dịch vụ nào"],
      ["Điện thoại cố định", phone],
      ["Khách hàng", person.join(", ")],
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
    document.querySelectorAll(".nav a").forEach((a) => {
      if (a.dataset.tab === view) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    document.body.dataset.view = view;
    hideTip();
    if (view === "list" && !S.batchLoaded) loadDemo();
    if (view === "check" && !S.checkShown) {
      S.checkShown = true;
      fillSample("high").then(() => check()).catch((e) => notice(e.message));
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
    renderScenarioOptions();
  })();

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
    $("#file-info").textContent = `Đang chấm điểm ${name}…`;
    try {
      const result = await getJson("/batch", { method: "POST", headers: { "Content-Type": type }, body });
      notice("");
      applyBatch(result, demo, name);
    } catch (e) {
      $("#file-info").textContent = S.rows.length ? "Không chấm được file mới; đang giữ kết quả trước đó." : "Chưa có dữ liệu. Tải file khách hàng lên để bắt đầu.";
      notice(`Không chấm điểm được ${name}: ${e.message}`);
    } finally {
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

    const time = new Date().toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" });
    const parts = [demo ? `Dữ liệu mẫu: ${num(rows.length)} khách IBM Telco` : `${name}: ${num(body.n_scored)} khách`, `chấm điểm lúc ${time}`];
    if (body.ignored_columns?.length) parts.push(`bỏ qua cột ${body.ignored_columns.join(", ")}`);
    $("#file-info").textContent = parts.join(" · ");
    renderBatchErrors(body);

    S.filter = "call";
    S.query = "";
    S.sort = "risk";
    S.page = 0;
    $("#search").value = "";
    renderStats();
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

  function renderStats() {
    const n = S.rows.length;
    $("#st-n").textContent = num(n);
    $("#st-n-s").textContent = "khách trong file";
    $("#st-high").textContent = num(S.tierCount.high);
    $("#st-high-s").textContent = `${pct(S.tierCount.high / n)} số khách`;
    $("#st-churn").textContent = `khoảng ${num(S.totalP)}`;
    $("#st-churn-s").textContent = `${pct(S.totalP / n)} số khách, theo mô hình`;
    $("#st-rev").textContent = num(S.totalRev);
  }

  // ─── List: call plan ───────────────────────────────────────────────
  const planInput = $("#plan-n");
  planInput.addEventListener("change", () => setBudget(parseInt(planInput.value, 10) || 0));
  $("#plan-chips").addEventListener("click", (e) => {
    const button = e.target.closest("button");
    if (!button || !S.rows.length) return;
    const share = button.dataset.share;
    setBudget(share === "best" ? bestBudget().n : Math.round(Number(share) * S.rows.length));
  });
  $("#scenario").addEventListener("change", (e) => {
    const s = S.scenarios.find((x) => x.id === e.target.value);
    if (s) { S.offer = s.offer_cost; S.miss = s.miss_cost; }
    costChanged();
  });
  $("#cost-offer").addEventListener("input", (e) => { S.offer = Math.max(0, Number(e.target.value) || 0); costChanged(); });
  $("#cost-miss").addEventListener("input", (e) => { S.miss = Math.max(0, Number(e.target.value) || 0); costChanged(); });

  function renderScenarioOptions() {
    $("#scenario").replaceChildren(
      ...S.scenarios.map((s) => h("option", { value: s.id }, s.label)),
      h("option", { value: "custom" }, "Tự nhập"));
    costChanged();
  }
  function costChanged() {
    const offer = $("#cost-offer");
    const miss = $("#cost-miss");
    if (document.activeElement !== offer) offer.value = S.offer;
    if (document.activeElement !== miss) miss.value = S.miss;
    const match = S.scenarios.find((s) => s.offer_cost === S.offer && s.miss_cost === S.miss);
    $("#scenario").value = match ? match.id : "custom";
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
    planInput.max = total;
    planInput.value = S.budgetN;
    $("#plan-share").textContent = total
      ? `Bằng ${pct(S.budgetN / total)} số khách. Danh sách lấy những khách có nguy cơ cao nhất trước.`
      : "";
    if (S.filter === "call") S.page = 0;
    renderChips();
    renderOutcome();
    drawNet();
    renderFilters();
    renderList();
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
    $("#out-caught").textContent = `${num(caught)} / ${num(S.totalP)}`;
    $("#out-prec").textContent = n ? pct(caught / n) : "—";
    $("#out-cost").textContent = usd(n * S.offer);
    const netEl = $("#out-net");
    netEl.textContent = usd(net);
    netEl.classList.toggle("neg", net < 0);
    const box = $("#out-best");
    if (best.n === n) box.replaceChildren("Đang ở mức có lợi nhất với giả định chi phí này.");
    else box.replaceChildren(`Có lợi nhất khi gọi ${num(best.n)} khách (${usd(best.net)}). `,
      h("button", { type: "button", class: "link", onclick: () => setBudget(best.n) }, "Chọn mức này"));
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
    const L = 46, R = 8, T = 10, B = 20;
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
      svg.append(sv("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end" }, v >= 1000 || v <= -1000 ? `${num(v / 1000)}k` : num(v)));
    }
    for (const share of [0, 0.5, 1]) {
      svg.append(sv("text", { x: x(share * n), y: H - 4, "text-anchor": share === 0 ? "start" : share === 1 ? "end" : "middle" }, `${num(share * n)} khách`));
    }
    const d = pts.map(([i, v], k) => `${k ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
    svg.append(sv("path", { class: "area", d: `${d}L${x(n)},${y(0)}L${x(0)},${y(0)}Z` }));
    svg.append(sv("path", { class: "line", d }));
    const nowX = x(S.budgetN);
    svg.append(sv("line", { class: "now", x1: nowX, x2: nowX, y1: T, y2: H - B }));
    svg.append(sv("circle", { class: "now-dot", cx: nowX, cy: y(netOf(S.budgetN)), r: 4 }));
    if (best.n > 0) svg.append(sv("circle", { class: "best", cx: x(best.n), cy: y(best.net), r: 4 }));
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

  // ─── List: table ───────────────────────────────────────────────────
  $("#search").addEventListener("input", (e) => { S.query = e.target.value.trim().toLowerCase(); S.page = 0; renderList(); });
  document.querySelectorAll(".list .sort").forEach((button) => button.addEventListener("click", () => {
    S.sort = button.dataset.sort;
    S.page = 0;
    renderList();
  }));

  function renderFilters() {
    const filters = [
      ["call", "Cần gọi", S.budgetN],
      ...TIERS.filter((t) => S.tierCount[t] > 0).map((t) => [t, tierLabel(t), S.tierCount[t]]),
      ["all", "Tất cả", S.rows.length],
    ];
    $("#filters").replaceChildren(...filters.map(([id, label, count]) => h("button", {
      type: "button", "aria-pressed": String(S.filter === id),
      onclick: () => { S.filter = id; S.page = 0; renderFilters(); renderList(); },
    }, label, h("span", { class: "n" }, num(count)))));
  }

  function visibleRows() {
    const rows = S.rows.filter((r) => {
      if (S.filter === "call" && r.rank > S.budgetN) return false;
      if (TIERS.includes(S.filter) && r.tier !== S.filter) return false;
      return !S.query || r.customer_id.toLowerCase().includes(S.query);
    });
    if (S.sort === "charge") rows.sort((a, b) => b.customer.MonthlyCharges - a.customer.MonthlyCharges || a.rank - b.rank);
    return rows;
  }

  function renderList() {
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
        : S.filter === "call" && S.budgetN === 0 ? "Chưa chọn gọi khách nào: nhập số khách ở Kế hoạch gọi."
          : "Không có khách nào khớp bộ lọc.";
      body.replaceChildren(h("tr", { class: "empty-row" }, h("td", { colspan: 6 }, empty)));
    } else {
      body.replaceChildren(...slice.map((r, i) => {
        const c = r.customer;
        const open = () => openDrawer(rows, start + i);
        return h("tr", {
          tabindex: 0, "data-row": r.row, onclick: open,
          onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } },
        },
        h("td", { class: "rank" }, num(r.rank)),
        h("td", { class: "cid" }, r.customer_id, S.filter !== "call" && r.rank <= S.budgetN ? h("span", { class: "tag call call-mark" }, "Gọi") : null),
        h("td", { class: "c-risk" }, h("span", { class: "risk" }, tag(r.tier), h("b", null, pct(r.p)))),
        h("td", { class: "signs" }, r.signs.slice(0, 3).join(" · ") || "—"),
        h("td", { class: "offer-cell", title: r.offer ? `${r.offer.label}: nguy cơ ước tính còn ${pct(r.offer.churn_probability)}` : null }, r.offer
          ? [OFFER_SHORT[r.offer.code] || r.offer.label, h("small", null, ` còn ${pct(r.offer.churn_probability)}`)]
          : h("span", { class: "muted" }, "—")),
        h("td", { class: "num c-charge" }, `${money(c.MonthlyCharges)} USD`));
      }));
    }
    $("#pager").replaceChildren(
      h("span", null, rows.length ? `${num(start + 1)}–${num(Math.min(rows.length, start + PAGE_SIZE))} trong ${num(rows.length)} khách` : ""),
      h("div", { class: "pbtns" },
        h("button", { type: "button", disabled: S.page === 0, onclick: () => { S.page -= 1; renderList(); } }, "‹ Trước"),
        h("button", { type: "button", disabled: S.page >= pages - 1, onclick: () => { S.page += 1; renderList(); } }, "Sau ›")));
    markOpenRow();
  }

  $("#btn-export").addEventListener("click", () => {
    const rows = S.rows.filter((r) => r.rank <= S.budgetN);
    if (!rows.length) {
      notice("Danh sách gọi đang trống: nhập số khách sẽ gọi trước khi xuất.");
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
      { title: "Kết quả cuộc gọi", width: 22 },
      { title: "Ghi chú", width: 32 },
    ];
    const data = rows.map((r) => {
      const c = r.customer;
      return [r.rank, r.customer_id, r.p, tierLabel(r.tier), r.signs.join("; "), r.offer?.label ?? "",
        r.offer?.churn_probability ?? "", CONTRACT_VI[c.Contract] || c.Contract, c.tenure, c.MonthlyCharges,
        PAYMENT_VI[c.PaymentMethod] || c.PaymentMethod, INTERNET_VI[c.InternetService] || c.InternetService, "", ""];
    });
    download(window.makeXlsx({ sheet: "Danh sách gọi", columns, rows: data }), `danh_sach_goi_${today()}.xlsx`, XLSX_TYPE);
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
    } catch (e) {
      notice(e.message);
    }
  });

  // ─── Customer detail ───────────────────────────────────────────────
  // ctx: { inCall, rank, total } when opened from the list; null on the check screen.
  function renderDetail(c, p, tierCode, info, ctx) {
    const policy = S.policy;
    const label = tierLabel(tierCode).toLowerCase();
    let decision;
    if (ctx) {
      decision = ctx.inCall ? "Gọi trong đợt này"
        : tierCode === "high" ? "Nguy cơ cao nhưng ngoài số khách đã chọn gọi"
          : tierCode === "medium" ? "Theo dõi, chưa cần gọi đợt này" : "Không cần gọi";
    } else {
      decision = policy?.tiers?.[tierCode]?.action || "";
    }
    const node = h("div", { class: "detail" });

    const med = policy?.medium_cutoff ?? 0.25;
    const high = policy?.high_cutoff ?? 0.5;
    node.append(h("div", { class: "d-sec" },
      h("div", { class: "d-top" },
        h("div", { class: `d-pct ${tierCode}` }, pct(p)),
        h("div", { class: "d-top-r" },
          h("div", null, tag(tierCode, `Nguy cơ ${label}`), ctx?.inCall ? [" ", h("span", { class: "tag call" }, "Trong danh sách gọi")] : null),
          h("div", { class: "d-decision" }, decision))),
      h("div", { class: "meter", "aria-hidden": "true" },
        h("span", { class: "low", style: `width:${med * 100}%` }),
        h("span", { class: "medium", style: `width:${(high - med) * 100}%` }),
        h("span", { class: "high", style: `width:${(1 - high) * 100}%` }),
        h("i", { style: `left:${p * 100}%` })),
      h("div", { class: "meter-ticks", "aria-hidden": "true" }, h("span", null, "0%"), h("span", null, "Xác suất rời mạng"), h("span", null, "100%"))));

    node.append(h("section", { class: "d-sec" }, h("h3", null, "Thông tin khách hàng"),
      h("dl", { class: "kv" }, profile(c).flatMap(([k, v]) => [h("dt", null, k), h("dd", null, v)]))));

    const why = h("section", { class: "d-sec" }, h("h3", null, `Vì sao nguy cơ ${label}`));
    if (!info) why.append(h("p", { class: "loading" }, "Đang phân tích…"));
    else if (!info.explanation.length) why.append(h("p", { class: "muted" }, "Chưa có giải thích cho khách này."));
    else {
      const strength = { high: "mạnh", medium: "", low: "nhẹ" };
      why.append(h("ul", { class: "factors" }, info.explanation.map((f) => {
        const up = f.contribution > 0;
        return h("li", { class: up ? "up" : "down" },
          h("span", { class: "arrow", "aria-hidden": "true" }, up ? "↑" : "↓"),
          h("span", null, factorText(f.feature, f.value, c)),
          h("span", { class: "eff" }, `${up ? "tăng" : "giảm"} nguy cơ${strength[f.impact] ? ` ${strength[f.impact]}` : ""}`));
      })), h("p", { class: "fine" }, "Các yếu tố ảnh hưởng nhiều nhất tới điểm của khách này theo mô hình; là mối liên hệ học từ dữ liệu, không phải nguyên nhân chắc chắn."));
    }
    node.append(why);

    const offers = h("section", { class: "d-sec" }, h("h3", null, "Ưu đãi nên thử"));
    let best = null;
    if (!info) offers.append(h("p", { class: "loading" }, "Đang tính…"));
    else if (!info.offers.length) offers.append(h("p", { class: "muted" }, "Khách đã có hợp đồng 2 năm, thanh toán tự động và các gói hỗ trợ: không còn ưu đãi nào trong danh mục để thử."));
    else {
      best = info.offers[0].change <= -0.01 ? info.offers[0] : null;
      offers.append(h("div", { class: "table-wrap" }, h("table", { class: "table offers" },
        h("thead", null, h("tr", null, h("th", null, "Ưu đãi"), h("th", { class: "num" }, "Nguy cơ sau ưu đãi"), h("th", { class: "num" }, "Thay đổi"))),
        h("tbody", null, info.offers.map((o) => {
          const diff = o.change * 100;
          return h("tr", { class: o === best ? "best" : null },
            h("td", null, o.label),
            h("td", { class: "num" }, pct(o.churn_probability)),
            h("td", { class: "num" }, h("span", { class: `delta${diff > 0 ? " up" : ""}` }, `${diff > 0 ? "+" : "−"}${Math.abs(diff).toFixed(0)} điểm`)));
        })))),
      h("p", { class: "fine" }, "Mô hình ước tính nguy cơ nếu khách nhận ưu đãi; chưa phải kết quả đo thực tế."));
    }
    node.append(offers);

    const calling = ctx ? ctx.inCall : tierCode === "high";
    const script = h("section", { class: "d-sec" }, h("h3", null, calling ? "Gợi ý khi gọi" : "Việc cần làm"));
    if (calling) script.append(info ? h("ol", { class: "script" }, callScript(c, best).map((t) => h("li", null, t))) : h("p", { class: "loading" }, "Đang tính…"));
    else script.append(h("p", null, tierCode === "low" ? "Không cần gọi trong đợt này; tiếp tục chăm sóc như bình thường."
      : tierCode === "medium" ? "Theo dõi: xem lại ở lần chấm điểm sau, hoặc gọi nếu tổng đài còn năng lực."
        : "Tăng số khách sẽ gọi trong Kế hoạch gọi để đưa khách này vào danh sách."));
    node.append(script);
    return node;
  }

  async function explainCustomer(c) {
    const r = await getJson("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(c) });
    return { explanation: r.explanation || [], offers: r.offers || [] };
  }

  // ─── Drawer ────────────────────────────────────────────────────────
  const drawer = $("#drawer");
  $("#drawer-close").addEventListener("click", () => drawer.close());
  drawer.addEventListener("click", (e) => { if (e.target === drawer) drawer.close(); });
  drawer.addEventListener("close", () => {
    S.drawer.index = -1;
    markOpenRow();
    const opener = S.drawer.opener;
    if (opener?.isConnected) opener.focus();
  });
  $("#drawer-prev").addEventListener("click", () => showDrawerRow(S.drawer.index - 1));
  $("#drawer-next").addEventListener("click", () => showDrawerRow(S.drawer.index + 1));
  drawer.addEventListener("keydown", (e) => {
    if (e.target.closest("input, select, textarea")) return;
    if (e.key === "ArrowDown" || e.key === "j") { e.preventDefault(); showDrawerRow(S.drawer.index + 1); }
    if (e.key === "ArrowUp" || e.key === "k") { e.preventDefault(); showDrawerRow(S.drawer.index - 1); }
  });

  function openDrawer(rows, index) {
    S.drawer.rows = rows;
    S.drawer.opener = document.activeElement;
    if (!drawer.open) drawer.showModal();
    showDrawerRow(index);
    $("#drawer-close").focus();
  }
  function markOpenRow() {
    const r = S.drawer.rows[S.drawer.index];
    document.querySelectorAll("#list-body tr").forEach((tr) => tr.classList.toggle("open", drawer.open && r && tr.dataset.row === String(r.row)));
  }

  async function showDrawerRow(index) {
    const rows = S.drawer.rows;
    if (index < 0 || index >= rows.length) return;
    S.drawer.index = index;
    const r = rows[index];
    const token = ++S.drawer.token;
    $("#drawer-title").textContent = `Khách ${r.customer_id}`;
    $("#drawer-sub").textContent = `Hạng ${num(r.rank)} / ${num(S.rows.length)} theo nguy cơ · cước ${money(r.customer.MonthlyCharges)} USD/tháng`;
    $("#drawer-pos").textContent = `${num(index + 1)} / ${num(rows.length)}`;
    $("#drawer-prev").disabled = index === 0;
    $("#drawer-next").disabled = index === rows.length - 1;
    markOpenRow();
    const ctx = { inCall: r.rank <= S.budgetN };
    const body = $("#drawer-body");
    const cached = S.details.get(r.row);
    body.replaceChildren(renderDetail(r.customer, r.p, r.tier, cached, ctx));
    body.scrollTop = 0;
    if (cached) return;
    try {
      const info = await explainCustomer(r.customer);
      S.details.set(r.row, info);
      if (token === S.drawer.token) body.replaceChildren(renderDetail(r.customer, r.p, r.tier, info, ctx));
    } catch (e) {
      if (token === S.drawer.token) body.querySelectorAll(".loading").forEach((p) => { p.textContent = `Không tải được: ${e.message}`; });
    }
  }

  // ─── Check one customer ────────────────────────────────────────────
  const form = $("#predict-form");
  const F = form.elements;
  form.addEventListener("submit", (e) => { e.preventDefault(); check(); });
  form.addEventListener("change", (e) => {
    if (e.target.name === "InternetService" || e.target.name === "PhoneService") syncServices();
    markStale();
  });
  form.addEventListener("input", markStale);
  document.querySelectorAll("[data-sample]").forEach((button) => {
    button.addEventListener("click", async () => {
      try {
        await fillSample(button.dataset.sample);
        await check();
      } catch (e) {
        notice(e.message);
      }
    });
  });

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
    F.InternetService.value = sample.InternetService;
    F.PhoneService.value = sample.PhoneService;
    syncServices();
    for (const [key, value] of Object.entries(sample)) {
      const field = F.namedItem(key);
      if (field) field.value = String(value); // TotalCharges: accepted by the API, not used by the model
    }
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
    const box = $("#check-result");
    if (!box.querySelector(".detail") || box.classList.contains("stale")) return;
    box.classList.add("stale");
    box.prepend(h("p", { class: "stale-note" }, "Hồ sơ đã thay đổi. Bấm Kiểm tra để cập nhật."));
  }

  async function check() {
    await ready;
    const token = ++S.checkToken;
    const data = collectForm();
    const button = $("#btn-predict");
    button.disabled = true;
    button.querySelector(".btn-text").hidden = true;
    button.querySelector(".btn-loading").hidden = false;
    document.body.dataset.state = "loading";
    try {
      const r = await getJson("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
      if (token !== S.checkToken) return;
      if (r.policy) S.policy = r.policy;
      notice("");
      const box = $("#check-result");
      box.classList.remove("stale");
      box.replaceChildren(renderDetail(data, r.churn_probability, r.tier, { explanation: r.explanation || [], offers: r.offers || [] }, null));
      document.body.dataset.tier = r.tier;
      document.body.dataset.state = "done";
      if (window.innerWidth < 1100) {
        const top = box.getBoundingClientRect().top;
        if (top < 0 || top > window.innerHeight * 0.6) box.scrollIntoView({ block: "start" });
      }
    } catch (e) {
      if (token !== S.checkToken) return;
      document.body.dataset.state = "error";
      notice(e.message);
    } finally {
      button.disabled = false;
      button.querySelector(".btn-text").hidden = false;
      button.querySelector(".btn-loading").hidden = true;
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
      + `dịch vụ, cước và thông tin khách. Mô hình học từ ${num(c.data.train)} khách của bộ dữ liệu mẫu IBM Telco (bản ${c.release}).`;
    $("#m-test").textContent = num(c.data.test);
    $("#m-base").textContent = pct(m.baseline_average_precision, 1);

    $("#k-table tbody").replaceChildren(...c.top_k_policy.rows.map((row) => h("tr", { class: row.k === p?.k ? "me" : null },
      h("td", null, `${pct(row.k)} số khách${row.k === p?.k ? " (đang dùng)" : ""}`),
      h("td", { class: "num" }, pct(row.precision)),
      h("td", { class: "num" }, pct(row.recall)),
      h("td", { class: "num" }, `gấp ${dec(row.lift, 1)} lần`))));

    const rules = p.fallback
      ? [["high", `từ ${pct(p.high_cutoff, PCT_DIGITS)}`], ["low", `dưới ${pct(p.high_cutoff, PCT_DIGITS)}`]]
      : [["high", `từ ${pct(p.high_cutoff, PCT_DIGITS)}`], ["medium", `từ ${pct(p.medium_cutoff, PCT_DIGITS)} đến dưới ${pct(p.high_cutoff, PCT_DIGITS)}`], ["low", `dưới ${pct(p.medium_cutoff, PCT_DIGITS)}`]];
    $("#tier-table tbody").replaceChildren(...rules.map(([tier, rule]) => h("tr", null, h("td", null, tag(tier)), h("td", null, rule), h("td", null, p.tiers[tier].action))));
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
    const facts = [
      ["Dữ liệu", `${c.data.name}: ${num(c.data.customers)} khách, ${pct(c.data.churn_rate, 1)} rời mạng`],
      ["Chia dữ liệu", `${num(c.data.train)} huấn luyện · ${num(c.data.validation)} validation · ${num(c.data.test)} kiểm tra (seed 42)`],
      ["Đầu vào", `${c.data.input_columns} cột hồ sơ và 6 đặc trưng tạo thêm; bỏ TotalCharges vì trùng thông tin`],
      ["Rừng ngẫu nhiên", `${params.classifier__n_estimators ?? "—"} cây, sâu tối đa ${params.classifier__max_depth ?? "—"}, max_features ${params.classifier__max_features ?? "—"}, lá tối thiểu ${params.classifier__min_samples_leaf ?? "—"}`],
      ["Hiệu chỉnh xác suất", "Platt (sigmoid), 5 fold, một rừng"],
      ["Môi trường", `scikit-learn ${meta.sklearn_version || "—"} · Python ${meta.python_version || "—"}`],
    ];
    $("#facts").replaceChildren(...facts.flatMap(([dt, dd]) => [h("dt", null, dt), h("dd", null, dd)]));
  }
  $("#curl").textContent = $("#curl").textContent.replace("{origin}", API);

  // ─── Start ─────────────────────────────────────────────────────────
  const sample = new URLSearchParams(location.search).get("sample");
  if (sample) {
    S.checkShown = true;
    if (location.hash !== "#kiem-tra") history.replaceState(null, "", `${location.search}#kiem-tra`);
    route();
    fillSample(sample).then(() => check()).catch((e) => {
      document.body.dataset.state = "error";
      notice(e.message);
    });
  } else {
    route();
  }
}
