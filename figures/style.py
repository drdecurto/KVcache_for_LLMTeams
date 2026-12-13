"""Shared plot style for the paper (s47): one colour per method across all figures, sizes at print scale.

Figures are drawn at their printed width (MDPI full width with extralength, about 17.5 cm = 6.9 in),
so the font sizes below are the sizes on paper (6.5-8 pt).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FULLW = 6.9   # inches, printed width of a full-width figure
# method colours (paper colour key, report.md); greys for references
C = {"hybrid": "#2a78d6", "kvzip": "#eb6834", "coord": "#1baf7a", "snapkv": "#eda100",
     "full": "#6b6b6b", "block": "#3b3b3b", "ref": "#8a8984"}
MK = {"hybrid": "o", "kvzip": "s", "coord": "^", "snapkv": "D"}
NAME = {"hybrid": "hybrid team retention", "kvzip": "KVzip per agent", "coord": "coordination + re-encode",
        "snapkv": "SnapKV per agent"}
LS = {"8B": "-", "14B": (0, (4, 2))}
INK, MUTED, GRID = "#1a1a19", "#5f5e58", "#e6e5e0"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.4, "lines.markersize": 3.8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def title(ax, s):
    ax.set_title(s, loc="left", color=INK, fontsize=8, fontweight="bold", pad=4)


def grid(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def method_legend(fig, keys, models=("8B", "14B"), y=1.0, extra=()):
    """One legend for the whole figure: colours = methods, line style = model size."""
    h = [Line2D([], [], color=C[k], marker=MK.get(k), lw=1.4, label=NAME[k]) for k in keys]
    if models:
        h += [Line2D([], [], color=MUTED, ls=LS[m], lw=1.2, label=f"Qwen3-{m}") for m in models]
    h += list(extra)
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, y), ncol=len(h), frameon=False,
               handlelength=2.6, columnspacing=1.2, borderaxespad=0)


def save(fig, out, name):
    import os
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
