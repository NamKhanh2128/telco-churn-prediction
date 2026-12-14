"""Vẽ lại Hình 5.1 cho bản báo cáo 25 trang, cỡ chữ đọc được khi in rộng bằng khổ chữ (16 cm).

    python docs/report/plot_report_25.py
    # -> figures/rf/importance_methods_ibm_compact.png

Hình gốc của src/rf_analysis.py rộng 17 inch nên chữ trục chỉ còn khoảng 3 pt khi thu vào trang A4. Bản này vẽ từ
results/rf_analysis/ibm_importance.csv (không chạy lại mô hình), đúng kích thước in 6,3 inch và dùng chung trục
đặc trưng cho ba cách đo để đọc được thứ hạng theo hàng ngang: mỗi hàng là một đặc trưng thuộc top 10 của ít nhất
một cách đo; thanh xanh là đặc trưng nằm trong top 10 của cách đo đó, thanh xám là ngoài top 10.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results" / "rf_analysis" / "ibm_importance.csv"
OUT = ROOT / "figures" / "rf" / "importance_methods_ibm_compact.png"

TOP = 10
ACCENT = "#257de0"
MUTED = "#c2c2c2"
TEXT = "#191919"
TEXT_2 = "#666666"
PANELS = [
    ("mdi", "MDI (train)"),
    ("permutation", "Hoán vị: mức giảm AP (test)"),
    ("shap", "Trung bình |SHAP| (test)"),
]


def main() -> None:
    table = pd.read_csv(SRC, index_col="feature")
    keep = set()
    for column, _ in PANELS:
        keep |= set(table[column].dropna().sort_values(ascending=False).head(TOP).index)
    rows = table.loc[[f for f in table.index if f in keep]]  # CSV đã xếp theo SHAP giảm dần
    rows = rows.iloc[::-1]  # barh vẽ từ dưới lên

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT})
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.6), sharey=True)
    y = range(len(rows))
    for ax, (column, title) in zip(axes, PANELS):
        values = rows[column]
        top = set(table[column].dropna().sort_values(ascending=False).head(TOP).index)
        colors = [ACCENT if f in top else MUTED for f in rows.index]
        ax.barh(list(y), values.fillna(0).values, height=0.62, color=colors)
        for i, (feature, v) in enumerate(values.items()):
            if pd.isna(v):
                ax.text(0.002, i, "không áp dụng", va="center", ha="left", fontsize=6.5, color=TEXT_2,
                        style="italic", transform=ax.get_yaxis_transform())
        ax.set_title(title, fontsize=8.5, color=TEXT, pad=4)
        ax.tick_params(axis="x", labelsize=7, length=2)
        # Dấu thập phân là dấu phẩy, như trong phần chữ của báo cáo.
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(0, values.max() * 1.08)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_linewidth(0.6)
        ax.spines["bottom"].set_linewidth(0.6)
    axes[0].set_yticks(list(y))
    axes[0].set_yticklabels(rows.index, fontsize=7.5)
    fig.tight_layout(w_pad=0.8)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"đã ghi {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
