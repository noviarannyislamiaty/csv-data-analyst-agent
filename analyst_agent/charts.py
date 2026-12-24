"""Static PNG charts (matplotlib, Agg backend). One axis, thin marks, recessive grid."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

SERIES = ["#257de0", "#f47230"]   # validated categorical slots 1-2 (light surface)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MONEY = {"revenue", "profit", "cost", "unit_price"}


def _fmt(metric: str | None, agg: str | None):
    money = metric in MONEY and agg not in ("count", "nunique")

    def f(v, _pos=None):
        a = abs(v)
        if a >= 1e6:
            s = f"{v / 1e6:.1f}M"
        elif a >= 1e3:
            s = f"{v / 1e3:.0f}k"
        else:
            s = f"{v:.0f}" if a >= 10 or v == 0 else f"{v:.2f}"
        return ("$" + s) if money else s
    return f


def _style(ax, title: str):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=12)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_bar(res, title: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = res.table
    labels = t[res.label_columns].astype(str).agg(" | ".join, axis=1).tolist() if res.label_columns else t.iloc[:, 0].astype(str).tolist()
    fmt = _fmt(res.metric, res.agg)
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    if res.kind == "comparison" and res.label_columns:
        la, lb = res.extra["label_a"], res.extra["label_b"]
        x = range(len(t))
        w = 0.38
        ax.bar([i - w / 2 - 0.01 for i in x], t[la], width=w, color=SERIES[0], label=la)
        ax.bar([i + w / 2 + 0.01 for i in x], t[lb], width=w, color=SERIES[1], label=lb)
        ax.set_xticks(list(x), labels)
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    else:
        vals = t[res.value_column].tolist()
        bars = ax.bar(labels, vals, color=SERIES[0], width=0.6)
        for b, v in zip(bars, vals):
            ax.annotate(fmt(v), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
                        fontsize=8, color=TEXT, xytext=(0, 2), textcoords="offset points")
    ax.yaxis.set_major_formatter(FuncFormatter(fmt))
    if len(labels) > 5:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _style(ax, title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_line(res, title: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = res.table
    fmt = _fmt(res.metric, res.agg)
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=120)
    x = t["period"].astype(str).tolist()
    y = t[res.value_column].tolist()
    ax.plot(x, y, color=SERIES[0], linewidth=2, marker="o", markersize=4)
    if y:
        i_max = max(range(len(y)), key=y.__getitem__)
        ax.annotate(f"peak {fmt(y[i_max])} ({x[i_max]})", (x[i_max], y[i_max]), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt))
    step = max(1, len(x) // 12)
    ax.set_xticks(range(0, len(x), step), [x[i] for i in range(0, len(x), step)])
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_ylim(bottom=0)
    _style(ax, title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
