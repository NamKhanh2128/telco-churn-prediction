# -*- coding: utf-8 -*-
"""Draw the three diagrams of the report (Hình 1.1, Hình 4.1, Hình 6.1).

Usage:
    python docs/report/draw_diagrams.py [<output_root>]

output_root defaults to the repository root (the folder two levels above this file).

Writes, under <output_root>/figures/diagrams/:
    h1_1_quy_trinh.png   overall workflow (chapter 1)
    h4_1_pipeline.png    leak-free preprocessing pipeline, fit vs transform (section 4.1)
    h6_1_kien_truc.png   architecture of the demo system (chapter 6)

Every figure is checked before it is saved: no text may leave its box, cross a
box border, overlap another text, or be crossed by an arrow; no arrow may cross
a box it does not start or end at; sibling boxes may not overlap. The checks
use conservative glyph metrics (stacked Vietnamese diacritics on capitals reach
about 1.01 em above the baseline, more than matplotlib's own bbox reports).

Content sources (read before drawing): src/preprocessing.py, src/train.py,
src/compare_datasets.py, src/config.py, api/main.py, api/predict.py,
api/schemas.py, frontend/app.js, Dockerfile, docker-compose.yml,
models/policy.json, models/metadata.json, reports/results_snapshot.md.
"""

import sys
import unicodedata
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

DPI = 200
SANS = "Segoe UI"
MONO = "Consolas"
INK = "#191919"
INK2 = "#555555"
ARROW = "#3f3f3f"
LEADING = 1.30          # line slot height, in em of the largest font of the line
ASC = 1.03              # baseline offset from the slot top, in em (room for stacked diacritics)
RADIUS = 0.055          # corner radius of boxes, inches

# Light tint (fill) and border of each role. Hues from the validated reference
# palette of the dataviz skill; at most three hues per figure plus neutral gray.
PAL = {
    "blue":   {"edge": "#2f6fc0", "fill": "#ebf2fc", "band": "#f5f9fe", "strong": "#2a64ad"},
    "orange": {"edge": "#dd6420", "fill": "#fdf0e7", "band": "#fef8f4", "strong": "#c4521a"},
    "aqua":   {"edge": "#0a9e80", "fill": "#e4f6f1", "band": "#f3fbf9", "strong": "#087f67"},
    "violet": {"edge": "#6a4ce2", "fill": "#efebfc", "band": "#f8f6fe", "strong": "#5a3fd0"},
    "gray":   {"edge": "#8c8c8c", "fill": "#f3f3f3", "band": "#fafafa", "strong": "#6b6b6b"},
    "white":  {"edge": "#8c8c8c", "fill": "#ffffff", "band": "#ffffff", "strong": "#6b6b6b"},
    # Risk tiers: same hues as the demo (frontend/style.css --risk-high/medium/low).
    "high":   {"edge": "#ef4444", "fill": "#fdecec", "band": "#fdecec", "strong": "#dc2626"},
    "medium": {"edge": "#f59e0b", "fill": "#fef4e2", "band": "#fef4e2", "strong": "#b45309"},
    "low":    {"edge": "#22c55e", "fill": "#e8f8ee", "band": "#e8f8ee", "strong": "#15803d"},
}

STYLE = {
    "title":    dict(family=SANS, size=8.6, weight="semibold", color=INK),
    "body":     dict(family=SANS, size=7.8, weight="normal", color=INK),
    "bold":     dict(family=SANS, size=7.8, weight="bold", color=INK),
    "code":     dict(family=MONO, size=7.4, weight="normal", color=INK),
    "codet":    dict(family=MONO, size=8.2, weight="bold", color=INK),
    "small":    dict(family=SANS, size=7.1, weight="normal", color=INK2),
    "smallb":   dict(family=SANS, size=7.1, weight="semibold", color=INK),
    "smallcode": dict(family=MONO, size=6.9, weight="normal", color=INK2),
    "label":    dict(family=SANS, size=7.0, weight="normal", style="italic", color=INK2),
    "labelcode": dict(family=MONO, size=6.8, weight="normal", color=INK2),
    "num":      dict(family=SANS, size=7.6, weight="bold", color="#ffffff"),
    "legend":   dict(family=SANS, size=7.4, weight="normal", color=INK),
    "chip":     dict(family=SANS, size=7.0, weight="semibold", color=INK),
    "boundary": dict(family=SANS, size=7.8, weight="semibold", color=INK),
}


# ─── Rich text lines ─────────────────────────────────────────
# A line is a str (default style) or a list of segments; a segment is a str,
# (text, style) or (text, style, {"x": offset}) where offset (inches) is a tab
# stop measured from the left of the text block.

def norm_line(line, default="body"):
    if isinstance(line, str):
        return [(line, default, {})]
    segs = []
    for seg in line:
        if isinstance(seg, str):
            segs.append((seg, default, {}))
        elif len(seg) == 2:
            segs.append((seg[0], seg[1], {}))
        else:
            segs.append((seg[0], seg[1], dict(seg[2])))
    return segs


def line_size(line, default="body"):
    return max(STYLE[s[1]]["size"] for s in norm_line(line, default))


def lines_height(lines, default="body"):
    return sum(LEADING * line_size(line, default) / 72 for line in lines)


def _has_capital_with_mark(text):
    for ch in text:
        decomposed = unicodedata.normalize("NFD", ch)
        if len(decomposed) > 1 and decomposed[0].isupper():
            return True
    return False


class Canvas:
    """A figure whose data coordinates are inches (origin bottom-left)."""

    def __init__(self, width, height):
        self.W, self.H = width, height
        self.fig = plt.figure(figsize=(width, height), dpi=DPI)
        self.fig.patch.set_facecolor("white")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")
        self.renderer = self.fig.canvas.get_renderer()
        self.texts = []     # dicts: artist, line, owner, size, baseline
        self.boxes = []     # dicts: name, bbox, kind ("box" | "container" | "chip"), owner
        self.arrows = []    # dicts: verts (N x 2), start, end (box names or None)
        self._line = 0
        self._adv_cache = {}

    # ── text ──
    def _text(self, text, style, x=0.0, y=0.0, ha="left", zorder=6):
        st = STYLE[style]
        return self.ax.text(
            x, y, text, ha=ha, va="baseline", zorder=zorder,
            fontfamily=st["family"], fontsize=st["size"],
            fontweight=st.get("weight", "normal"), fontstyle=st.get("style", "normal"),
            color=st.get("color", INK),
        )

    def advance(self, text, style):
        """Advance width (inches) of text, spaces included."""
        key = (text, style)
        if key not in self._adv_cache:
            a = self._text("|" + text + "|", style)
            b = self._text("||", style)
            wa = a.get_window_extent(renderer=self.renderer).width
            wb = b.get_window_extent(renderer=self.renderer).width
            a.remove()
            b.remove()
            self._adv_cache[key] = (wa - wb) / DPI
        return self._adv_cache[key]

    def line_width(self, line, default="body"):
        cursor = 0.0
        for text, style, opts in norm_line(line, default):
            if "x" in opts:
                cursor = opts["x"]
            cursor += self.advance(text, style)
        return cursor

    def block(self, lines, x, y_top, width=None, align="left", default="body", owner=None):
        """Draw lines from y_top downwards; return the height used."""
        y = y_top
        for line in lines:
            segs = norm_line(line, default)
            size = line_size(line, default)
            baseline = y - ASC * size / 72
            total = self.line_width(line, default)
            if align == "center":
                x0 = x + (width - total) / 2
            elif align == "right":
                x0 = x + width - total
            else:
                x0 = x
            cursor = 0.0
            for text, style, opts in segs:
                if "x" in opts:
                    cursor = opts["x"]
                if text.strip():
                    art = self._text(text, style, x0 + cursor, baseline)
                    self.texts.append(dict(artist=art, line=self._line, owner=owner,
                                           size=STYLE[style]["size"], baseline=baseline,
                                           text=text))
                cursor += self.advance(text, style)
            self._line += 1
            y -= LEADING * size / 72
        return y_top - y

    def label(self, lines, x, y_top, width, align="center", default="label"):
        """Free text (not inside a box), e.g. an arrow label."""
        return self.block(lines, x, y_top, width=width, align=align, default=default, owner=None)

    def text_mid(self, text, style, x, y_mid, owner=None):
        """One text whose visual middle (about 0.34 em above the baseline) sits at y_mid."""
        size = STYLE[style]["size"]
        baseline = y_mid - 0.34 * size / 72
        art = self._text(text, style, x, baseline)
        self.texts.append(dict(artist=art, line=self._line, owner=owner, size=size,
                               baseline=baseline, text=text))
        self._line += 1
        return art

    # ── boxes ──
    def rect(self, x, y_top, w, h, color="white", dashed=False, lw=0.9, kind="box",
             name=None, fill=None, edge=None, zorder=2, radius=RADIUS, owner=None):
        pal = PAL[color]
        patch = FancyBboxPatch(
            (x, y_top - h), w, h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=fill if fill is not None else pal["fill"],
            edgecolor=edge if edge is not None else pal["edge"],
            linewidth=lw, linestyle=(0, (3.2, 2.0)) if dashed else "-",
            zorder=zorder,
        )
        self.ax.add_patch(patch)
        rec = dict(name=name or f"box{len(self.boxes)}", bbox=(x, y_top - h, x + w, y_top),
                   kind=kind, owner=owner)
        self.boxes.append(rec)
        return rec

    def box(self, x, y_top, w, h, color, title=None, lines=(), align="left", valign="center",
            pad=(0.085, 0.065), dashed=False, name=None, badge=None, title_gap=0.025,
            lw=0.9, fill=None, edge=None, title_align=None, zorder=2):
        """Box with an optional title line and body lines."""
        name = name or (title if isinstance(title, str) else None) or f"box{len(self.boxes)}"
        rec = self.rect(x, y_top, w, h, color=color, dashed=dashed, lw=lw, name=name,
                        fill=fill, edge=edge, zorder=zorder)
        px, py = pad
        content = []
        if title is not None:
            content.append(title)
        content.extend(lines)
        need = self.content_height(title, lines, title_gap)
        if valign == "center":
            # centre the visual extent (cap height of the first line .. descender of the last)
            first = line_size(content[0], "title" if title is not None else "body")
            last = line_size(content[-1], "body")
            vis_top_off = (ASC - 0.76) * first / 72
            vis_bottom_off = (LEADING - ASC - 0.20) * last / 72
            vis_h = need - vis_top_off - vis_bottom_off
            y = y_top - (h - vis_h) / 2 + vis_top_off
        else:
            y = y_top - py
        inner_x, inner_w = x + px, w - 2 * px
        if title is not None:
            t_align = title_align or align
            tx, tw = inner_x, inner_w
            if badge is not None:
                size = line_size(title, "title")
                r = 0.074
                cy = y - ASC * size / 72 + 0.36 * size / 72
                cx = inner_x + r
                pal = PAL[color]
                self.ax.add_patch(Circle((cx, cy), r, facecolor=pal["strong"], edgecolor="none",
                                         zorder=zorder + 1))
                num = self._text(str(badge), "num", cx, cy - 0.36 * STYLE["num"]["size"] / 72,
                                 ha="center", zorder=zorder + 2)
                self.texts.append(dict(artist=num, line=self._line, owner=name,
                                       size=STYLE["num"]["size"],
                                       baseline=cy - 0.36 * STYLE["num"]["size"] / 72, text=str(badge)))
                self._line += 1
                tx, tw = inner_x + 2 * r + 0.06, inner_w - 2 * r - 0.06
            y -= self.block([title], tx, y, width=tw, align=t_align, default="title", owner=name)
            y -= title_gap
        if lines:
            self.block(list(lines), inner_x, y, width=inner_w, align=align, default="body", owner=name)
        return rec

    @staticmethod
    def content_height(title, lines, title_gap=0.025):
        h = 0.0
        if title is not None:
            h += lines_height([title], "title") + title_gap
        h += lines_height(list(lines), "body")
        return h

    def box_height(self, title, lines, pad_y=0.065, title_gap=0.025):
        return self.content_height(title, lines, title_gap) + 2 * pad_y - 0.02

    # ── arrows ──
    def arrow(self, points, start=None, end=None, style="solid", lw=1.0, color=ARROW,
              head=True, both=False, zorder=4):
        pts = np.asarray(points, dtype=float)
        codes = [MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 1)
        head_spec = "-|>,head_length=0.55,head_width=0.26"
        if both:
            head_spec = "<|-|>,head_length=0.55,head_width=0.26"
        if style == "solid":
            patch = FancyArrowPatch(path=MPath(pts, codes), arrowstyle=head_spec if head else "-",
                                    mutation_scale=9, linewidth=lw, color=color,
                                    shrinkA=0, shrinkB=0, zorder=zorder, joinstyle="miter",
                                    capstyle="butt")
            self.ax.add_patch(patch)
        else:
            # dotted shaft + solid head on the last 0.07 in
            dash = (0, (1.2, 1.6)) if style == "dotted" else (0, (3.5, 2.2))
            last = pts[-1]
            prev = pts[-2]
            vec = last - prev
            seg_len = np.hypot(*vec)
            cut = last - vec / seg_len * min(0.07, seg_len * 0.5)
            shaft = np.vstack([pts[:-1], cut])
            self.ax.add_line(Line2D(shaft[:, 0], shaft[:, 1], linewidth=lw, color=color,
                                    linestyle=dash, zorder=zorder, solid_capstyle="butt"))
            if head:
                self.ax.add_patch(FancyArrowPatch(cut, last, arrowstyle=head_spec,
                                                  mutation_scale=9, linewidth=lw, color=color,
                                                  shrinkA=0, shrinkB=0, zorder=zorder))
        self.arrows.append(dict(verts=pts, start=start, end=end))

    # ── checks ──
    def _text_box(self, rec):
        bb = rec["artist"].get_window_extent(renderer=self.renderer)
        size = rec["size"] / 72
        top_em = 1.02 if _has_capital_with_mark(rec["text"]) else 0.90
        return (bb.x0 / DPI, rec["baseline"] - 0.22 * size, bb.x1 / DPI, rec["baseline"] + top_em * size)

    def check(self, figname):
        problems = []
        eps = 0.004
        tboxes = [(t, self._text_box(t)) for t in self.texts]
        box_by_name = {b["name"]: b for b in self.boxes}

        def inside(inner, outer, margin=0.0):
            return (inner[0] >= outer[0] + margin - eps and inner[1] >= outer[1] + margin - eps and
                    inner[2] <= outer[2] - margin + eps and inner[3] <= outer[3] - margin + eps)

        def disjoint(a, b, margin=0.0):
            return (a[2] <= b[0] - margin + eps or b[2] <= a[0] - margin + eps or
                    a[3] <= b[1] - margin + eps or b[3] <= a[1] - margin + eps)

        # 1. figure bounds
        for t, tb in tboxes:
            if not inside(tb, (0, 0, self.W, self.H), 0.02):
                problems.append(f"text outside figure: {t['text']!r} {np.round(tb, 3)}")
        for b in self.boxes:
            if not inside(b["bbox"], (0, 0, self.W, self.H), 0.01):
                problems.append(f"box outside figure: {b['name']}")
        # 2. text inside its own box (chips are small pills: thinner margin)
        for t, tb in tboxes:
            if t["owner"] is not None:
                own = box_by_name[t["owner"]]
                margin = 0.006 if own["kind"] == "chip" else 0.025
                if not inside(tb, own["bbox"], margin):
                    problems.append(f"text overflows box {t['owner']!r}: {t['text']!r} "
                                    f"text={np.round(tb, 3)} box={np.round(own['bbox'], 3)}")
        # 3. no text crosses any border (fully inside or fully outside every other box)
        for t, tb in tboxes:
            for b in self.boxes:
                if b["name"] == t["owner"]:
                    continue
                if not (inside(tb, b["bbox"], 0.02) or disjoint(tb, b["bbox"], 0.02)):
                    problems.append(f"text crosses border of {b['name']!r}: {t['text']!r}")
        # 4. texts do not overlap each other (segments of one line excepted)
        for (t1, b1), (t2, b2) in combinations(tboxes, 2):
            if t1["line"] == t2["line"]:
                continue
            if not disjoint(b1, b2, 0.0):
                problems.append(f"texts overlap: {t1['text']!r} / {t2['text']!r}")
        # 5. sibling boxes (kind 'box') do not overlap; chips sit inside their owner
        plain = [b for b in self.boxes if b["kind"] == "box"]
        for b1, b2 in combinations(plain, 2):
            if not disjoint(b1["bbox"], b2["bbox"], 0.03):
                problems.append(f"boxes overlap or touch: {b1['name']!r} / {b2['name']!r}")
        # 6. arrows: not through texts, not through boxes they do not connect
        for a in self.arrows:
            pts = a["verts"]
            samples = []
            for p, q in zip(pts[:-1], pts[1:]):
                n = max(2, int(np.hypot(*(q - p)) / 0.01))
                for s in np.linspace(0, 1, n):
                    samples.append(p + s * (q - p))
            samples = np.array(samples)
            ends = [pts[0], pts[-1]]
            keep = np.array([min(np.hypot(*(s - e)) for e in ends) > 0.03 for s in samples])
            inner = samples[keep]
            for t, tb in tboxes:
                if len(inner) and np.any((inner[:, 0] > tb[0] - 0.012) & (inner[:, 0] < tb[2] + 0.012) &
                                         (inner[:, 1] > tb[1] - 0.012) & (inner[:, 1] < tb[3] + 0.012)):
                    problems.append(f"arrow {a['start']}->{a['end']} crosses text {t['text']!r}")
            for b in self.boxes:
                if b["kind"] != "box" or b["name"] in (a["start"], a["end"]):
                    continue
                x0, y0, x1, y1 = b["bbox"]
                if len(inner) and np.any((inner[:, 0] > x0 + eps) & (inner[:, 0] < x1 - eps) &
                                         (inner[:, 1] > y0 + eps) & (inner[:, 1] < y1 - eps)):
                    problems.append(f"arrow {a['start']}->{a['end']} crosses box {b['name']!r}")
            for name in (a["start"], a["end"]):
                if name is not None and name not in box_by_name:
                    problems.append(f"arrow refers to unknown box {name!r}")
        print(f"[{figname}] {len(self.texts)} texts, {len(self.boxes)} boxes, "
              f"{len(self.arrows)} arrows: {len(problems)} problem(s)")
        for p in problems:
            print("   -", p)
        return problems

    def save(self, path):
        """PNG, 200 dpi, flattened to RGB on white (no alpha channel)."""
        from PIL import Image

        path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(path, dpi=DPI, facecolor="white")
        plt.close(self.fig)
        with Image.open(path) as im:
            rgba = im.convert("RGBA")
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        flat.paste(rgba, mask=rgba.getchannel("A"))
        flat.save(path, dpi=(DPI, DPI), optimize=True)


def legend_row(cv, items, y_top, x_left=None, gap=0.30, swatch=(0.24, 0.13)):
    """One centred row of legend items: (kind, color, text) with kind box|dashed|dotted."""
    widths = []
    for kind, color, text in items:
        widths.append(swatch[0] + 0.07 + cv.line_width([(text, "legend")]))
    total = sum(widths) + gap * (len(items) - 1)
    x = (cv.W - total) / 2 if x_left is None else x_left
    size = STYLE["legend"]["size"]
    row_h = LEADING * size / 72
    for (kind, color, text), w in zip(items, widths):
        cy = y_top - ASC * size / 72 + 0.33 * size / 72
        if kind in ("box", "dashed"):
            pal = PAL[color]
            cv.ax.add_patch(FancyBboxPatch(
                (x, cy - swatch[1] / 2), swatch[0], swatch[1],
                boxstyle="round,pad=0,rounding_size=0.025", facecolor=pal["fill"],
                edgecolor=pal["edge"], linewidth=0.9,
                linestyle=(0, (3.0, 1.8)) if kind == "dashed" else "-", zorder=3))
        elif kind == "dotted":
            cv.ax.add_line(Line2D([x, x + swatch[0] - 0.06], [cy, cy], color=ARROW, linewidth=1.0,
                                  linestyle=(0, (1.2, 1.6))))
            cv.ax.add_patch(FancyArrowPatch((x + swatch[0] - 0.07, cy), (x + swatch[0], cy),
                                            arrowstyle="-|>,head_length=0.55,head_width=0.26",
                                            mutation_scale=9, color=ARROW, linewidth=1.0,
                                            shrinkA=0, shrinkB=0))
        cv.block([[(text, "legend")]], x + swatch[0] + 0.07, y_top, default="legend", owner=None)
        x += w + gap
    return row_h


# ═══ Hình 1.1 — overall workflow ═══════════════════════════════

def figure_workflow(out_path):
    W = 7.2
    M = 0.10
    gap_x = 0.36            # horizontal gap between boxes (arrows)
    gap_y = 0.34            # vertical gap between rows (wrap connectors)
    box_w = (W - 2 * M - 2 * gap_x) / 3
    xs = [M + i * (box_w + gap_x) for i in range(3)]

    rows = [
        ("blue", [
            ("Ba bộ dữ liệu", [
                ["IBM Telco: ", ("bộ dữ liệu chính", "bold")],
                "Iranian (UCI 563), Orange:",
                "đối chiếu độc lập (benchmark)",
            ]),
            ("Kiểm tra dữ liệu và EDA", [
                "Mã băm SHA-256 của từng file",
                "Dòng trùng lặp, giá trị thiếu",
                ["Biến dư thừa: bỏ ", ("TotalCharges", "code"), " (IBM)"],
            ]),
            ("Chia dữ liệu 70/15/15", [
                "Train / validation / test,",
                "phân tầng theo nhãn, seed 42",
                ["Iranian: ", ("chia theo nhóm", "bold")],
            ]),
        ]),
        ("orange", [
            ("Pipeline tiền xử lý", [
                "Tạo đặc trưng (IBM), điền giá trị",
                "thiếu, mã hóa one-hot, chuẩn hóa",
                ["Chỉ ", ("fit", "bold"), " trên tập train"],
            ]),
            # seven models as in 05-1-so-sanh-mo-hinh.md (Dummy is fitted, never tuned)
            ("Huấn luyện 7 mô hình", [
                [("RF", "bold"), ": phương pháp chính"],
                "So sánh: DT, KNN, SVM tuyến tính,",
                "SVM RBF; cơ sở: LogReg, Dummy",
                "Tinh chỉnh: 5-fold CV trên train, theo AP",
            ]),
            ("Đánh giá và so sánh", [
                "Tập test: Accuracy, Precision, Recall,",
                "F1, ROC-AUC, AP, Brier, ECE",
                "10 lần chia; kiểm định thống kê",
                "có hiệu chỉnh Holm",
            ]),
        ]),
        ("aqua", [
            ("Hiệu chỉnh xác suất", [
                "RF + Platt (sigmoid), 5-fold CV",
                "trên tập train",
                "Chọn biến thể trên validation",
            ]),
            ("Chính sách liên hệ (IBM)", [
                "Top-k, k = 20%: ba mức rủi ro",
                "Ngưỡng theo chi phí: để so sánh",
                "Chọn trên validation, báo cáo",
                "trên test",
            ]),
            ("Hệ thống demo (IBM)", [
                "API FastAPI + giao diện web",
                "Đóng gói Docker",
                "Dự kiến: Hugging Face Spaces",
            ]),
        ]),
    ]

    probe = Canvas(1, 1)
    row_h = [max(probe.box_height(t, ls) for t, ls in steps) for _, steps in rows]
    plt.close(probe.fig)
    legend_h = 0.20
    H = M + sum(row_h) + gap_y * (len(rows) - 1) + 0.24 + legend_h + M
    cv = Canvas(W, H)

    y_top = H - M
    tops = []
    n = 0
    for (color, steps), h in zip(rows, row_h):
        tops.append(y_top)
        for i, (title, lines) in enumerate(steps):
            n += 1
            cv.box(xs[i], y_top, box_w, h, color, title=title, lines=lines, badge=n,
                   name=f"s{n}", valign="top")
        y_top -= h + gap_y

    # arrows inside a row
    for r, h in enumerate(row_h):
        cy = tops[r] - h / 2
        for i in range(2):
            a = 3 * r + i + 1
            cv.arrow([(xs[i] + box_w, cy), (xs[i + 1], cy)], start=f"s{a}", end=f"s{a + 1}")
    # wrap connectors: bottom of the last box of a row -> top of the first box of the next row
    for r in range(len(rows) - 1):
        bottom = tops[r] - row_h[r]
        mid = bottom - gap_y / 2
        x_from = xs[2] + box_w / 2
        x_to = xs[0] + box_w / 2
        cv.arrow([(x_from, bottom), (x_from, mid), (x_to, mid), (x_to, tops[r + 1])],
                 start=f"s{3 * r + 3}", end=f"s{3 * r + 4}")

    # step ranges in the labels: the grouping stays readable in a black-and-white print
    legend_row(cv, [
        ("box", "blue", "Dữ liệu (bước 1–3)"),
        ("box", "orange", "Mô hình và đánh giá (bước 4–6)"),
        ("box", "aqua", "Quyết định và demo (bước 7–9)"),
    ], y_top=M + legend_h)
    problems = cv.check("h1_1")
    cv.save(out_path)
    return problems


# ═══ Hình 4.1 — leak-free pipeline: fit on train, transform elsewhere ══

def figure_pipeline(out_path):
    W = 7.2
    M = 0.10
    Lx, Lw = M, 3.08                    # train column
    Rx = 4.58
    Rw = W - M - Rx                     # validation + test column
    mid_x0, mid_x1 = Lx + Lw, Rx

    top_D = ("Dữ liệu thô", [
        "IBM Telco (bộ chính), Iranian,",
        "Orange; mỗi bộ chạy riêng",
    ])
    top_S = ("Chia dữ liệu trước mọi bước học", [
        ["Train / validation / test = ", ("70% / 15% / 15%", "bold"),
         ", phân tầng theo nhãn, seed 42"],
        "IBM: 4.929 / 1.057 / 1.057 dòng",
        ["Iranian: ", ("chia theo nhóm", "bold"),
         " (các dòng trùng vector đặc trưng nằm cùng một tập)"],
    ])
    # Same five numbered steps as the list under Hình 4.1 in docs/report/04-1-tien-xu-ly.md.
    steps = [
        dict(title="1. Tạo đặc trưng (chỉ IBM)",
             lines=[[("TelcoFeatureEngineer", "code"), ": 6 đặc trưng mới,"],
                    "tính trên từng dòng; bước fit không học gì"],
             param=["cùng phép tính,", "không có tham số"],
             right="Tạo cùng 6 đặc trưng"),
        dict(title="2. Nhánh số",
             lines=[[('SimpleImputer(strategy="median")', "code")],
                    ["→ ", ("StandardScaler", "code"), " (chỉ LogReg, KNN, SVM)"]],
             param=["trung vị; trung bình,", "độ lệch chuẩn"],
             right="Điền, chuẩn hóa bằng tham số của train"),
        dict(title="3. Nhánh phân loại",
             lines=[[('SimpleImputer(strategy="most_frequent")', "code")],
                    [('→ OneHotEncoder(drop="first",', "code")],
                    [('                handle_unknown="ignore")', "code")]],
             param=["giá trị phổ biến nhất;", "danh sách giá trị"],
             right="Điền, mã hóa bằng tham số của train"),
        # imblearn's Pipeline resamples only inside fit(); nothing is carried over
        dict(title="4. SMOTE (chỉ trong ablation A2)",
             lines=["Chỉ chạy khi fit: sinh mẫu tổng hợp cho lớp",
                    "rời mạng từ tập train"],
             param=None,
             right="Bỏ qua: không sinh mẫu"),
        dict(title="5. Mô hình",
             lines=[["Tinh chỉnh: ", ("RandomizedSearchCV", "code"), ", 5-fold CV trên train,"],
                    "tiêu chí AP, tối đa 30 tổ hợp tham số",
                    "Hiệu chỉnh Platt (sigmoid), 5-fold CV trên train:",
                    "LogReg, SVM và RF triển khai"],
             param=["mô hình đã fit", "và hiệu chỉnh"],
             right=[("predict_proba", "code"), " → xác suất rời mạng"]),
    ]
    note = ("Tinh chỉnh cũng không rò rỉ", [
        "Trong mỗi fold CV, cả pipeline 1–5 được fit lại",
        "trên 4 phần của tập train và chấm điểm trên phần",
        "còn lại. Iranian: các fold cũng chia theo nhóm.",
    ])
    val = ("Validation: chọn cấu hình", [
        "Ngưỡng theo chi phí, hai mốc",
        "cắt top-k, biến thể hiệu chỉnh",
    ])
    test = ("Test: báo cáo một lần", [
        "Accuracy, Precision, Recall, F1,",
        "ROC-AUC, AP, Brier, ECE",
    ])

    probe = Canvas(1, 1)
    hD = probe.box_height(*top_D)
    hS = probe.box_height(*top_S)
    h_top = max(hD, hS)
    step_h = [max(probe.box_height(s["title"], s["lines"]), 0.40) for s in steps]
    h_bottom = max(probe.box_height(*note), probe.box_height(*val), probe.box_height(*test))

    def content_w(title, lines):
        return max([probe.line_width(title, "title")] + [probe.line_width(l, "body") for l in lines])

    pad_x = 0.085
    Vw = content_w(*val) + 2 * pad_x + 0.04
    Tw = content_w(*test) + 2 * pad_x + 0.04
    Nw = content_w(*note) + 2 * pad_x + 0.04
    plt.close(probe.fig)
    gap_vt = 0.52
    Tx = W - M - Tw
    Vx = Tx - gap_vt - Vw
    Nw = max(Nw, min(Lw, Vx - 0.30 - Lx))
    assert Lx + Nw <= Vx - 0.25, (Lx + Nw, Vx)

    header_h = 0.25
    g_top = 0.28          # top boxes -> column headers
    g_head = 0.15         # header -> first step
    g_step = 0.18         # between steps
    g_bottom = 0.38       # last step -> bottom boxes
    legend_h = 0.20
    H = (M + h_top + g_top + header_h + g_head + sum(step_h) + g_step * (len(steps) - 1)
         + g_bottom + h_bottom + 0.20 + legend_h + M)
    cv = Canvas(W, H)

    # top row
    y = H - M
    Dw = 1.78
    Sx = Lx + Dw + 0.40
    cv.box(Lx, y, Dw, h_top, "gray", title=top_D[0], lines=top_D[1], name="raw")
    cv.box(Sx, y, W - M - Sx, h_top, "gray", title=top_S[0], lines=top_S[1], name="split")
    cv.arrow([(Lx + Dw, y - h_top / 2), (Sx, y - h_top / 2)], start="raw", end="split")
    y -= h_top + g_top

    # column headers
    cv.box(Lx, y, Lw, header_h, "orange", title=None,
           lines=[[("Tập train", "bold"), " (70%): ", ("fit", "bold"), " rồi transform"]],
           align="center", name="head_train")
    cv.box(Rx, y, Rw, header_h, "gray",
           lines=[[("Validation", "bold"), " và ", ("test", "bold"), " (15% + 15%): chỉ transform"]],
           align="center", name="head_eval", dashed=True, fill="#ffffff")
    split_bottom = H - M - h_top
    x_split_train = Sx + 0.45
    cv.arrow([(x_split_train, split_bottom), (x_split_train, y)], start="split", end="head_train")
    cv.arrow([(Rx + Rw / 2, split_bottom), (Rx + Rw / 2, y)], start="split", end="head_eval")
    y_header_bottom = y - header_h
    y = y_header_bottom - g_head

    # steps
    centers = []
    for k, (s, h) in enumerate(zip(steps, step_h)):
        cv.box(Lx, y, Lw, h, "orange", title=s["title"], lines=s["lines"], name=f"L{k}",
               valign="center")
        cv.box(Rx, y, Rw, h, "white", lines=[s["right"]], align="center", name=f"R{k}",
               dashed=True)
        cy = y - h / 2
        centers.append((y, h))
        if s["param"] is not None:      # SMOTE passes nothing on: no dotted arrow
            ay = cy - 0.10
            cv.arrow([(mid_x0, ay), (mid_x1, ay)], start=f"L{k}", end=f"R{k}", style="dotted")
            lab_h = lines_height(s["param"], "label")
            cv.label(s["param"], mid_x0 + 0.06, ay + 0.035 + lab_h, mid_x1 - mid_x0 - 0.12)
        if k == 0:
            cv.arrow([(Lx + Lw / 2, y_header_bottom), (Lx + Lw / 2, y)], start="head_train", end="L0")
            cv.arrow([(Rx + Rw / 2, y_header_bottom), (Rx + Rw / 2, y)], start="head_eval", end="R0")
        else:
            prev_top, prev_h = centers[k - 1]
            cv.arrow([(Lx + Lw / 2, prev_top - prev_h), (Lx + Lw / 2, y)], start=f"L{k - 1}", end=f"L{k}")
            cv.arrow([(Rx + Rw / 2, prev_top - prev_h), (Rx + Rw / 2, y)], start=f"R{k - 1}", end=f"R{k}")
        y -= h + g_step
    last_top, last_h = centers[-1]
    y_last_bottom = last_top - last_h

    # bottom row: note under the train column; validation and test boxes under the right part
    yb = y_last_bottom - g_bottom
    cv.box(Lx, yb, Nw, h_bottom, "gray", title=note[0], lines=note[1], name="note",
           valign="center")
    cv.box(Vx, yb, Vw, h_bottom, "aqua", title=val[0], lines=val[1], name="val")
    cv.box(Tx, yb, Tw, h_bottom, "violet", title=test[0], lines=test[1], name="test")
    xv = max(Rx + 0.12, Vx + Vw - 0.32)
    xt = Tx + 0.32
    cv.arrow([(xv, y_last_bottom), (xv, yb)], start=f"R{len(steps) - 1}", end="val")
    cv.arrow([(xt, y_last_bottom), (xt, yb)], start=f"R{len(steps) - 1}", end="test")
    lab_w = 1.00
    lab_y = y_last_bottom - (g_bottom - lines_height(["a"], "label")) / 2
    cv.label(["tập validation"], xv + 0.06, lab_y, lab_w, align="left")
    cv.label(["tập test"], xt + 0.06, lab_y, lab_w, align="left")
    ycv = yb - h_bottom / 2 - 0.06
    cv.arrow([(Vx + Vw, ycv), (Tx, ycv)], start="val", end="test")
    cv.label(["ngưỡng,", "mốc cắt"], Vx + Vw + 0.02,
             ycv + 0.03 + lines_height(["a", "a"], "label"), Tx - Vx - Vw - 0.04)

    legend_row(cv, [
        ("box", "orange", "Fit trên tập train"),
        ("dashed", "white", "Chỉ transform: dùng tham số học từ train"),
        ("dotted", None, "Tham số chuyển sang"),
    ], y_top=M + legend_h)
    problems = cv.check("h4_1")
    cv.save(out_path)
    return problems


# ═══ Hình 6.1 — architecture of the demo system ══════════════════

def figure_architecture(out_path):
    W = 7.2
    M = 0.10
    Bx, Bw = M, 1.80                      # browser column
    HFx = Bx + Bw + 0.80                  # Hugging Face boundary
    HFx1 = W - M
    Cx, Cx1 = HFx + 0.13, HFx1 - 0.13     # Docker container
    Ix, Ix1 = Cx + 0.13, Cx1 - 0.13       # inner boxes
    Iw = Ix1 - Ix
    tab = 1.02                            # tab stop of the endpoint / file tables

    api_title = [("FastAPI", "bold"), " (", ("uvicorn", "code"), ") · ", ("api/main.py", "code")]
    api_lines = [
        [("GET /", "code"), ("trả giao diện web (", "body", {"x": tab}), ("frontend/", "code"), ")"],
        [("GET /health", "code"), ("trạng thái mô hình, chính sách đang dùng", "body", {"x": tab})],
        [("GET /samples", "code"), ("khách mẫu (rủi ro cao, rủi ro thấp)", "body", {"x": tab})],
        [("POST /predict", "code"), ("dự đoán cho một khách", "body", {"x": tab})],
        [("api/schemas.py", "code"), (": kiểm tra dữ liệu vào và ra (Pydantic)", "body")],
    ]
    pred_title = [("api/predict.py", "code"), " · logic dự đoán"]
    pred_lines = [
        "Nạp mô hình, metadata và chính sách một lần khi khởi động",
        [("predict_proba", "code"), " → xác suất → so với hai mốc cắt → mức rủi ro"],
        "Kèm hành động, lý do, các yếu tố chính, khuyến nghị",
    ]
    models_title = [("models/", "code"), " · mô hình và chính sách"]
    models_lines = [
        [("rf_best.joblib", "code"), ("RF đã tinh chỉnh + hiệu chỉnh Platt (sigmoid)", "body", {"x": tab})],
        [("metadata.json", "code"), ("cột đầu vào, tầm quan trọng đặc trưng", "body", {"x": tab})],
        [("policy.json", "code"), ("top-k (k = 20%): mốc cắt 0,5352 và 0,2458", "body", {"x": tab})],
        [("config.json", "code"), ("ngưỡng dự phòng, chỉ dùng khi thiếu ", "body", {"x": tab}),
         ("policy.json", "code")],
    ]

    probe = Canvas(1, 1)
    h_api = probe.box_height(api_title, api_lines)
    h_pred = probe.box_height(pred_title, pred_lines)
    h_models = probe.box_height(models_title, models_lines)
    plt.close(probe.fig)

    hf_label_h = 0.27
    c_label_h = 0.27
    g_api_pred = 0.40
    g_pred_models = 0.36
    c_pad = 0.12
    hf_pad = 0.12
    H_hf = hf_label_h + c_label_h + h_api + g_api_pred + h_pred + g_pred_models + h_models + c_pad + hf_pad
    H = M + H_hf + M
    cv = Canvas(W, H)

    hf_top = H - M
    hf_bottom = hf_top - H_hf
    # Hugging Face Spaces boundary
    cv.rect(HFx, hf_top, HFx1 - HFx, H_hf, color="white", dashed=True, kind="container",
            name="hf", edge="#7a7a7a", lw=1.0)
    cv.block([[("Hugging Face Spaces", "boundary"), (" (Docker) · nền tảng triển khai dự kiến", "body")]],
             HFx + 0.13, hf_top - 0.06, default="body", owner="hf")
    # Docker container
    c_top = hf_top - hf_label_h
    c_h = H_hf - hf_label_h - hf_pad
    cv.rect(Cx, c_top, Cx1 - Cx, c_h, color="gray", kind="container", name="docker",
            fill="#f7f8fa", edge="#5f6b7a", lw=1.1)
    cv.block([[("Docker container", "boundary"), (" · ", "body"), ("Dockerfile", "code"),
               (" (", "body"), ("python:3.13-slim", "code"), (")", "body")]],
             Cx + 0.12, c_top - 0.06, default="body", owner="docker")
    y = c_top - c_label_h
    api_top = y
    cv.box(Ix, y, Iw, h_api, "blue", title=api_title, lines=api_lines, name="api", valign="top",
           fill="#ffffff")
    y -= h_api + g_api_pred
    pred_top = y
    cv.box(Ix, y, Iw, h_pred, "blue", title=pred_title, lines=pred_lines, name="predict",
           valign="top", fill="#ffffff")
    y -= h_pred + g_pred_models
    models_top = y
    cv.box(Ix, y, Iw, h_models, "gray", title=models_title, lines=models_lines, name="models",
           valign="top")

    # arrows inside the container
    api_bottom = api_top - h_api
    pred_bottom = pred_top - h_pred
    xa1 = Ix + 1.05
    xa2 = Ix + 2.65
    cv.arrow([(xa1, api_bottom), (xa1, pred_top)], start="api", end="predict")
    cv.arrow([(xa2, pred_top), (xa2, api_bottom)], start="predict", end="api")
    lh = lines_height(["a"], "label")
    cv.label([["gọi ", ("predict_churn()", "labelcode")]], xa1 + 0.06,
             api_bottom - (g_api_pred - lh) / 2, 1.3, align="left")
    cv.label(["kết quả dự đoán"], xa2 + 0.06,
             api_bottom - (g_api_pred - lh) / 2, 1.2, align="left")
    xm = Ix + 1.05
    cv.arrow([(xm, models_top), (xm, pred_bottom)], start="models", end="predict")
    cv.label([["nạp khi khởi động (", ("joblib", "labelcode"), ", JSON)"]], xm + 0.06,
             pred_bottom - (g_pred_models - lh) / 2, 2.4, align="left")

    # browser column (as in frontend/index.html: a form card and a result card). Its top sits
    # just above the FastAPI box so that the three arrows to the API are straight.
    head = [[("Trình duyệt", "boundary"), (" (", "small"), ("frontend/", "smallcode"), (")", "small")],
            [("index.html", "smallcode"), (", ", "small"), ("app.js", "smallcode"), (", ", "small"),
             ("style.css", "smallcode")]]
    head_h = lines_height(head, "small")
    b_top = api_top + 0.22
    form_lines = [[("Biểu mẫu", "bold"), ": nhập thông tin"], "khách hoặc chọn khách mẫu"]
    form_top = b_top - 0.06 - head_h - 0.08
    form_h = cv.box_height(None, form_lines) + 0.02
    res_x, res_w = Bx + 0.10, Bw - 0.20
    res_top = form_top - form_h - 0.10
    tiers = [
        ("high", "Cao", "Nên liên hệ", "p ≥ 0,5352"),
        ("medium", "Trung bình", "Theo dõi", "0,2458 ≤ p < 0,5352"),
        ("low", "Thấp", "Không cần liên hệ", "p < 0,2458"),
    ]
    chip_h = 0.165
    rule_h = lines_height(["a"], "small")
    res_h = (0.07 + lines_height(["a"], "title") + lines_height(["a"], "body") + 0.05
             + len(tiers) * (chip_h + 0.015 + rule_h + 0.05)
             + lines_height(["a", "a"], "body") + 0.05)
    b_bottom = res_top - res_h - 0.10
    cv.rect(Bx, b_top, Bw, b_top - b_bottom, color="white", kind="container", name="browser",
            edge="#2f6fc0", lw=1.1, fill="#f7faff")
    cv.block(head, Bx + 0.10, b_top - 0.06, default="small", owner="browser")
    cv.box(Bx + 0.10, form_top, Bw - 0.20, form_h, "blue", lines=form_lines,
           name="form", fill="#ffffff", valign="center")
    cv.rect(res_x, res_top, res_w, res_h, color="blue", name="result", fill="#ffffff")
    yy = res_top - 0.07
    yy -= cv.block([[("Kết quả", "title")]], res_x + 0.08, yy, owner="result")
    yy -= cv.block(["Xác suất rời mạng"], res_x + 0.08, yy, owner="result")
    yy -= 0.05
    for code, tier, action, rule in tiers:
        chip_w = cv.line_width([(tier, "chip")]) + 0.12
        chip_x = res_x + 0.08
        cv.rect(chip_x, yy, chip_w, chip_h, color=code, kind="chip", name=f"chip_{code}",
                radius=0.05, lw=0.9, owner="result", zorder=3)
        mid = yy - chip_h / 2
        cv.text_mid(tier, "chip", chip_x + 0.06, mid, owner=f"chip_{code}")
        cv.text_mid(action, "body", chip_x + chip_w + 0.07, mid, owner="result")
        yy -= chip_h + 0.015
        yy -= cv.block([[(rule, "small")]], chip_x + 0.06, yy, owner="result")
        yy -= 0.05
    cv.block(["Lý do xếp mức, các yếu", "tố chính, khuyến nghị"], res_x + 0.08, yy, owner="result")

    # browser <-> API
    y_page = api_top - 0.10
    y_req = form_top - form_h / 2
    y_res = ((res_top - 0.06) + (api_bottom + 0.06)) / 2
    assert form_top < y_page < api_top, "page arrow must leave the API box above the form"
    assert api_bottom + 0.05 < y_req < api_top - 0.05, "POST arrow must hit the API box"
    assert api_bottom + 0.05 < y_res < res_top - 0.05, "JSON arrow must hit both boxes"
    gx0, gx1 = Bx + Bw, Ix
    cv.arrow([(gx1, y_page), (gx0, y_page)], start="api", end="browser")
    cv.arrow([(Bx + 0.10 + Bw - 0.20, y_req), (gx1, y_req)], start="form", end="api")
    cv.arrow([(gx1, y_res), (res_x + res_w, y_res)], start="api", end="result")
    lab_x = gx0 + 0.04
    lab_w = HFx - gx0 - 0.08
    cv.label(["trang web"], lab_x, y_page + 0.03 + lh, lab_w)
    cv.label([[("POST /predict", "labelcode")]], lab_x, y_req + 0.03 + lh, lab_w)
    cv.label(["JSON kết quả"], lab_x, y_res + 0.03 + lh, lab_w)

    # local run (backup when there is no network): under the browser, bottom-aligned with the
    # Hugging Face boundary
    local_title = "Chạy cục bộ (dự phòng)"
    local_lines = [   # uvicorn listens on port 8000 by default; docker-compose.yml maps 8000:8000
        [("docker compose up --build", "smallcode")],
        [("hoặc ", "small"), ("uvicorn api.main:app", "smallcode")],
        [("→ ", "small"), ("http://localhost:8000", "smallcode")],
    ]
    local_h = (0.065 + lines_height([local_title], "title") + 0.025
               + lines_height(local_lines, "small") + 0.05)
    local_top = hf_bottom + local_h
    assert local_top < b_bottom - 0.15, (local_top, b_bottom)
    cv.box(Bx, local_top, Bw, local_h, "gray", title=local_title, lines=local_lines,
           name="local", valign="top")
    problems = cv.check("h6_1")
    cv.save(out_path)
    return problems


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    out = root / "figures" / "diagrams"
    problems = []
    problems += figure_workflow(out / "h1_1_quy_trinh.png")
    problems += figure_pipeline(out / "h4_1_pipeline.png")
    problems += figure_architecture(out / "h6_1_kien_truc.png")
    print("TOTAL PROBLEMS:", len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
