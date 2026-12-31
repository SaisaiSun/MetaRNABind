"""LOTO charts extracted from plot_loco_results.py."""
import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import matplotlib.gridspec as gridspec

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM COLORMAP — Morandi warm palette (dusty rose / muted mauve)
# ─────────────────────────────────────────────────────────────────────────────
from matplotlib.colors import LinearSegmentedColormap

# High-contrast gradient: very light pink → deep rose
MORANDI_WARM = LinearSegmentedColormap.from_list(
    "morandi_warm",
    ["#FFF8F8", "#F8D8D8", "#F0B8B8", "#C06060", "#803838", "#602828"]
)

# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT DIR
# ─────────────────────────────────────────────────────────────────────────────
OUT_DIR = "runs/figures/loto"
os.makedirs(OUT_DIR, exist_ok=True)
import json
with open("reference/rna_type/rna_type_plot_values.json", encoding="utf-8") as stream:
    LOCO_BEST = json.load(stream)

CATEGORIES = [c["category"] for c in LOCO_BEST]
COMBOS = ["3→3", "3→5", "3→10", "5→3", "5→5", "5→10", "10→3", "10→5", "10→10"]
COMBO_ORDERS = [(3,3),(3,5),(3,10),(5,3),(5,5),(5,10),(10,3),(10,5),(10,10)]

# ─────────────────────────────────────────────────────────────────────────────
# STYLE — palette from reference image
# ─────────────────────────────────────────────────────────────────────────────
# Reference palette (saved figure has white bg + 4 qualitative colors):
#   鲑红 (salmon/red)    #F0978F   RGB(240, 151, 143)
#   青绿 (teal/green)    #6EBEA0   RGB(110, 190, 160)
#   金黄 (mustard/gold)  #E7C465   RGB(231, 196, 101)
#   紫粉 (lilac/pink)    #D2A0C8   RGB(210, 160, 200)
# Auxiliary: 灰蓝 #8DA2AC, 草绿 #238048, 暖红 #AE2012
# ─────────────────────────────────────────────────────────────────────────────
BG_COLOR     = "#FFFBF2"   # 米白背景
TEXT_COLOR   = "#343A40"   # 主文字
SUBTLE_COLOR = "#6B7280"   # 次要文字
GRID_COLOR   = "#D9D5CC"   # 网格/边框
PANEL_BG     = "#FFFBF2"

PALETTE = {
    "red":   "#F0978F",
    "green": "#6EBEA0",
    "gold":  "#E7C465",
    "lilac": "#D2A0C8",
    "slate": "#8DA2AC",
    "deep_green": "#238048",
    "deep_red":   "#AE2012",
}

# Per-category consistent colors (uses reference palette)
CAT_COLORS = {
    "Repeats":    "#F0978F",   # 鲑红
    "Riboswitch": "#6EBEA0",   # 青绿
    "Aptamers":   "#E7C465",   # 金黄
    "miRNA":      "#D2A0C8",   # 紫粉
    "Ribosomal":  "#8DA2AC",   # 灰蓝
    "Viral_RNA":  "#AE2012",  # 深红
}
CAT_LIST = ["miRNA", "Aptamers", "Riboswitch", "Ribosomal", "Repeats", "Viral_RNA"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.facecolor": BG_COLOR,
    "axes.facecolor": PANEL_BG,
    "savefig.facecolor": BG_COLOR,
    "text.color": TEXT_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "axes.edgecolor": TEXT_COLOR,
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.labelcolor": TEXT_COLOR,
})


def savefig(fig, name):
    path_png = os.path.join(OUT_DIR, f"{name}.png")
    path_svg = os.path.join(OUT_DIR, f"{name}.svg")
    fig.savefig(path_png, dpi=150, bbox_inches="tight")
    fig.savefig(path_svg, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {name}.png + {name}.svg")
    return path_png, path_svg

def chart3e_loco_metrics_by_metric():
    cats = [c["category"] for c in LOCO_BEST]
    n_cats = len(cats)

    # Gather per-metric values for each category
    pcc     = [c["bestPCC"]      for c in LOCO_BEST]
    ci      = [c["bestCI"]       for c in LOCO_BEST]
    mse_inv = [1 - min(c["bestMSE"], 5) / 5 for c in LOCO_BEST]
    sp      = [c["bestSpearman"] for c in LOCO_BEST]

    # One color per RNA category (reusing distinct hues)
    cat_colors = [
        "#F0978F",  # Repeats
        "#6EBEA0",  # Riboswitch
        "#E7C465",  # Aptamers
        "#D2A0C8",  # miRNA
        "#9CC0E0",  # Ribosomal
        "#F5B28A",  # Viral_RNA
    ]

    metrics = ["PCC", "CI", "1-MSE/5", "Spearman"]
    metric_vals = [pcc, ci, mse_inv, sp]
    x = np.arange(len(metrics))
    w = 0.13

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for i, (cat, color) in enumerate(zip(cats, cat_colors)):
        offsets = x + (i - n_cats / 2 + 0.5) * w
        vals = [mv[i] for mv in metric_vals]
        ax.bar(offsets, vals, width=w, label=cat, color=color, edgecolor="none", alpha=0.88)

    # Annotate top value for each metric group (overall best)
    for mi, mname in enumerate(metrics):
        best_val = max(metric_vals[mi])
        best_idx = metric_vals[mi].index(best_val)
        ax.text(x[mi], best_val + 0.015, f"{best_val:.3f}",
                ha="center", va="bottom", fontsize=8, color=cat_colors[best_idx],
                fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Chart 3e — LOCO: Per-Metric Comparison across RNA Categories\n"
                 "(X-axis = metrics, colors = RNA categories)",
                 fontsize=13, fontweight="bold", pad=14)
    ax.set_ylim(0, 1.08)
    ax.axhline(0.7, color="#8DA2AC", lw=0.8, ls="--", alpha=0.6)
    ax.text(3.6, 0.705, "0.7 baseline", color="#8DA2AC", fontsize=9, va="bottom")
    ax.legend(loc="upper right", ncol=3, fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return savefig(fig, "03e_loco_metrics_by_metric")

def chart4c_loco_heatmap():
    cats = [c["category"] for c in LOCO_BEST]
    # SCC = Spearman rank correlation coefficient (bestSpearman)
    metrics = ["PCC", "SCC", "CI", "1-MSE/5"]

    matrix = np.array([
        [c["bestPCC"], c["bestSpearman"], c["bestCI"],
         1 - min(c["bestMSE"], 5) / 5]
        for c in LOCO_BEST
    ])

    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(matrix, cmap=MORANDI_WARM, aspect="auto", vmin=0.5, vmax=1)

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats, fontsize=11)
    ax.set_title("Chart 4c — LOCO: 4-Metric Heatmap\nper RNA Category (Viral_RNA supp=40)", fontsize=14, fontweight="bold", pad=14)

    for ri in range(len(cats)):
        for ci in range(len(metrics)):
            v = matrix[ri, ci]
            ax.text(ci, ri, f"{v:.3f}", ha="center", va="center",
                    fontsize=10, color="black", fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, aspect=25, pad=0.02)
    cbar.set_label("Score (higher = better)", fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    fig.tight_layout()
    return savefig(fig, "04c_loco_heatmap")


if __name__ == "__main__":
    chart3e_loco_metrics_by_metric()
    chart4c_loco_heatmap()
