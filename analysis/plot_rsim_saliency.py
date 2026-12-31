"""Saliency panels from plot_figs_1256.py with Table S8 group sizes."""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

IMG_DIR = 'runs/figures/saliency'
os.makedirs(IMG_DIR, exist_ok=True)
DPI = 180

plt.rcParams['font.family'] = 'DejaVu Sans'

# ── Data ─────────────────────────────────────────────────────────────────────
# Fig 1/2/5: per-molecule metrics from the saliency extraction
df_m = pd.read_csv('reference/saliency/rsim_saliency_vectors.csv')
for old, new in [('elem_saliency_mean', 'elem_mean')]:
    if new not in df_m.columns and old in df_m.columns:
        df_m[new] = df_m[old]
if 'struct_mean' not in df_m.columns:          # backward compatibility
    df_m['struct_mean'] = df_m['grad_mean'] - df_m['elem_mean']
# Ordered groups reconstructed using the counts reported in the supplement.
df_m = df_m.sort_values('true_pKd', kind='stable').reset_index(drop=True)
df_m['pKd_quartile'] = np.repeat(['Q1 (Low)', 'Q2', 'Q3', 'Q4 (High)'], [22, 22, 22, 23])

PAL = {'Q1 (Low)': '#5B9BD5', 'Q2': '#A8D08D', 'Q3': '#FFC000', 'Q4 (High)': '#C5504B'}
QORDER = ['Q1 (Low)', 'Q2', 'Q3', 'Q4 (High)']
CMAP = LinearSegmentedColormap.from_list('custom', ['#5B9BD5', '#C5504B'])

# The three panels shown in Fig 1 and Fig 2
METRICS = [
    ('grad_mean',   'Atom Importance (grad_mean)'),
    ('elem_mean',   'Element Saliency Mean\n(elem_mean, 44-dim one-hot)'),
    ('struct_mean', 'Structural Saliency Mean\n(struct_mean, 34-dim)'),
]


def add_regression(ax, x, y, color):
    """Add regression line with 95% CI shading and a PCC/SCC annotation box."""
    valid = ~(np.isnan(x) | np.isnan(y))
    xv, yv = x[valid], y[valid]
    slope, intercept, r, p, se = stats.linregress(xv, yv)
    rho, p_rho = stats.spearmanr(xv, yv)
    x_line = np.linspace(xv.min(), xv.max(), 200)
    y_line = slope * x_line + intercept
    ci = 1.96 * se * np.sqrt(1 / len(xv) + (x_line - xv.mean()) ** 2 / ((xv - xv.mean()) ** 2).sum())
    ax.fill_between(x_line, y_line - ci, y_line + ci, color=color, alpha=0.15)
    ax.plot(x_line, y_line, color=color, linewidth=2)
    ax.text(0.05, 0.92,
            f'PCC = {r:.3f} / SCC = {rho:.3f}\n'
            f'p(PCC) = {p:.1e}  |  p(SCC) = {p_rho:.1e}',
            transform=ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#cccccc', alpha=0.9))


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Grouped Box Plot
# ═══════════════════════════════════════════════════════════════════════════════
def fig1():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=DPI)
    fig.patch.set_facecolor('#F8F9FA')
    fig.suptitle('Figure 1 — Metric Distribution by pKd Quartile',
                 fontsize=13, fontweight='bold', color='#1a1a2e', y=1.01)

    for ax, (col, title) in zip(axes, METRICS):
        bp = ax.boxplot(
            [df_m[df_m['pKd_quartile'] == q][col].dropna().values for q in QORDER],
            patch_artist=True, showfliers=True,
            medianprops=dict(color='black', linewidth=1.8),
            whiskerprops=dict(linewidth=1.2),
            capprops=dict(linewidth=1.2),
            flierprops=dict(marker='o', markersize=4, alpha=0.5))
        for patch, q in zip(bp['boxes'], QORDER):
            patch.set_facecolor(PAL[q])
            patch.set_alpha(0.75)
        ax.set_xticks(range(1, 5))
        ax.set_xticklabels(['Q1\n(Low)', 'Q2', 'Q3', 'Q4\n(High)'], fontsize=9)
        ax.set_title(title, fontsize=11, fontweight='bold', pad=8)
        ax.set_xlabel('pKd Quartile', fontsize=9)
        ax.set_ylabel(col, fontsize=9)
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        ax.set_facecolor('#FAFBFC')

    handles = [mpatches.Patch(color=PAL[q], alpha=0.75, label=q) for q in QORDER]
    fig.legend(handles=handles, loc='upper center', ncol=4, fontsize=9,
               framealpha=0.8, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout()
    for ext in ['png', 'svg']:
        out = f'{IMG_DIR}/fig1_boxplot_pKd_quartile.{ext}'
        plt.savefig(out, dpi=DPI, bbox_inches='tight',
                    facecolor=fig.get_facecolor(), format=ext)
    plt.close()
    print('✅  Fig1 saved: fig1_boxplot_pKd_quartile.png/svg')


# ═══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Scatter Plots (1×3, color = true_pKd)
# ═══════════════════════════════════════════════════════════════════════════════
def fig2():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=DPI)
    fig.patch.set_facecolor('#F8F9FA')
    fig.suptitle('Figure 2 — Key Correlations: Scatter with Regression',
                 fontsize=13, fontweight='bold', color='#1a1a2e', y=1.01)

    line_colors = ['#2E75B6', '#70AD47', '#C5504B']
    for ax, (col, title), lc in zip(axes, METRICS, line_colors):
        sc = ax.scatter(df_m[col], df_m['true_pKd'], c=df_m['true_pKd'], cmap=CMAP,
                        s=55, alpha=0.75, edgecolors='white', linewidths=0.5)
        add_regression(ax, df_m[col].values, df_m['true_pKd'].values, lc)
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylabel('true_pKd', fontsize=10)
        ax.set_title(f'{col} → true_pKd', fontsize=11, fontweight='bold', pad=8)
        ax.grid(linestyle='--', alpha=0.4)
        ax.set_facecolor('#FAFBFC')
        cbar = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cbar.set_label('true_pKd', fontsize=8)

    plt.tight_layout()
    for ext in ['png', 'svg']:
        out = f'{IMG_DIR}/fig2_scatter_key_corr.{ext}'
        plt.savefig(out, dpi=DPI, bbox_inches='tight',
                    facecolor=fig.get_facecolor(), format=ext)
    plt.close()
    print('✅  Fig2 saved: fig2_scatter_key_corr.png/svg')

if __name__ == '__main__':
    fig1()
    fig2()
