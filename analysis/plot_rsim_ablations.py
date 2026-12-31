"""
Ablation study visualization — extended set
Generates 6 alternative chart types for MAML ablation (3.4) and modality ablation (3.5):
  1. Stepped / Incremental Bar Chart
  2. Parallel Coordinates Plot
  3. Annotated Heatmap (raw values)
  4. Coxcomb / Nightingale Rose Chart
  5. Waterfall Chart
  6. Lollipop / Dot Plot
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from pandas.plotting import parallel_coordinates

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = 'runs/figures/ablation'
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'font.size':         11,
    'axes.titlesize':    13,
    'axes.labelsize':    11,
    'figure.facecolor':  'white',
    'axes.facecolor':    '#F8F9FA',
    'axes.grid':         True,
    'grid.alpha':        0.4,
    'grid.linestyle':    '--',
})

# ── Data ──────────────────────────────────────────────────────────────────
# Values from MetaRNABind-ABL.xlsx (MAML-ABL_RSIM, Input-ABL_RSIM).
maml_df = pd.DataFrame({
    'Variant':  ['ABL-1\n(Joint supervised)', 'ABL-2\n(Vanilla meta-learning)', 'MAML\n(Full framework)'],
    'MSE':      [1.331766, 1.213235, 0.936087],
    'PCC':      [0.786350, 0.807419, 0.813786],
    'CI':       [0.795213, 0.813582, 0.860246],
    'R²':       [0.479898, 0.526189, 0.634425],
    'Spearman': [0.681406, 0.715162, 0.754000],
})
mod_df = pd.DataFrame({
    'Variant':  ['Molecule-only', 'RNA-only', 'RNA + Molecule\n(default)'],
    'MSE':      [1.244338, 1.212523, 0.936087],
    'PCC':      [0.733482, 0.756499, 0.813786],
    'CI':       [0.700766, 0.753496, 0.860246],
    'R²':       [0.514042, 0.526467, 0.634425],
    'Spearman': [0.692425, 0.658110, 0.754000],
})
metrics = ['MSE', 'PCC', 'CI', 'R²', 'Spearman']
metric_labels = ['MSE (↓)', 'PCC (↑)', 'CI (↑)', 'R² (↑)', 'Spearman (↑)']
lower_better = {'MSE': True, 'PCC': False, 'CI': False, 'R²': False, 'Spearman': False}

# Nature color palette
COL_ABL_1 = '#D25A50'
COL_ABL_2 = '#F08C50'
COL_FULL  = '#2E7D8C'
COL_MOL   = '#5078B4'
COL_RNA   = '#96B4C8'
COL_BOTH  = '#2E7D8C'


# ══════════════════════════════════════════════════════════════════════════
# 1. STEPPED / INCREMENTAL BAR CHART
# ══════════════════════════════════════════════════════════════════════════
def fig1_stepped_bar():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax_idx, (df, colors, title) in enumerate([
        (maml_df, [COL_ABL_1, COL_ABL_2, COL_FULL], '3.4 — MAML Variants (cumulative)'),
        (mod_df,  [COL_MOL, COL_RNA, COL_BOTH],    '3.5 — Modality Variants'),
    ]):
        ax = axes[ax_idx]
        x = np.arange(len(metrics))
        w = 0.26
        for k, (_, row) in enumerate(df.iterrows()):
            vals = [row[m] for m in metrics]
            ax.bar(x + (k - 1) * w, vals, w, label=row['Variant'].replace('\n', ' '),
                   color=colors[k], edgecolor='white', lw=0.6)

        # Annotate incremental gains (only for MAML ablation)
        if df is maml_df:
            for i, m in enumerate(metrics):
                d12 = maml_df.iloc[1][m] - maml_df.iloc[0][m]
                d2f = maml_df.iloc[2][m] - maml_df.iloc[1][m]
                ax.annotate(f'+{d12:+.3f}', xy=(i - 0.04, max(maml_df.iloc[0][m], maml_df.iloc[1][m]) + 0.04),
                            ha='center', fontsize=8, color=COL_ABL_2, fontweight='bold')
                ax.annotate(f'+{d2f:+.3f}', xy=(i + 0.04, max(maml_df.iloc[1][m], maml_df.iloc[2][m]) + 0.04),
                            ha='center', fontsize=8, color=COL_FULL, fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, fontweight='bold')
        ax.set_title(title, fontweight='bold')
        ax.legend(loc='upper right', fontsize=9, framealpha=0.95)
        ax.grid(axis='y', linestyle='--', alpha=0.4)

    fig.suptitle('Fig A1 — Stepped Bar: Incremental Contribution of Each Component',
                 fontweight='bold', fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/figA1_stepped_bar.png', dpi=150, bbox_inches='tight')
    fig.savefig(f'{OUT_DIR}/figA1_stepped_bar.pdf', bbox_inches='tight')
    plt.close()
    print('  Saved figA1_stepped_bar')


# ══════════════════════════════════════════════════════════════════════════
# 2. PARALLEL COORDINATES PLOT
# ══════════════════════════════════════════════════════════════════════════
def fig2_parallel_coords():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax_idx, (df, colors, title) in enumerate([
        (maml_df, [COL_ABL_1, COL_ABL_2, COL_FULL], '3.4 — MAML Variants'),
        (mod_df,  [COL_MOL, COL_RNA, COL_BOTH],    '3.5 — Modality Variants'),
    ]):
        ax = axes[ax_idx]
        df_n = df.copy()
        # Normalize each metric to [0, 1] so all axes share scale
        for m in metrics:
            vmin, vmax = df[m].min(), df[m].max()
            df_n[m + '_n'] = (df[m] - vmin) / (vmax - vmin) if vmax > vmin else 0.5
        cols_n = [m + '_n' for m in metrics]
        df_plot = pd.concat([df_n[['Variant']].assign(**{m: df_n[m + '_n'] for m in metrics})], axis=1)
        parallel_coordinates(df_plot, 'Variant', color=colors, ax=ax, linewidth=2.5)
        for line, color in zip(ax.get_lines()[:len(df)], colors):
            line.set_color(color)
            line.set_linewidth(2.5)
            line.set_marker('o')
            line.set_markersize(8)
        ax.set_xticklabels(metric_labels, fontweight='bold')
        ax.set_ylim(-0.05, 1.10)
        ax.set_title(title, fontweight='bold')
        ax.set_ylabel('Normalized value (per-metric min-max)')
        ax.grid(linestyle='--', alpha=0.5)

    fig.suptitle('Fig A2 — Parallel Coordinates: Variant Shape Across 5 Metrics',
                 fontweight='bold', fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/figA2_parallel_coords.png', dpi=150, bbox_inches='tight')
    fig.savefig(f'{OUT_DIR}/figA2_parallel_coords.pdf', bbox_inches='tight')
    plt.close()
    print('  Saved figA2_parallel_coords')


# ══════════════════════════════════════════════════════════════════════════
# 3. ANNOTATED HEATMAP (raw values, two sections stacked)
# ══════════════════════════════════════════════════════════════════════════
def fig3_heatmap():
    rows = (
        [maml_df.iloc[k]['Variant'].replace('\n', ' ') for k in range(3)] +
        [mod_df.iloc[k]['Variant'].replace('\n', ' ') for k in range(3)]
    )
    section_labels = ['3.4 — MAML'] * 3 + ['3.5 — Modality'] * 3
    data = []
    for k in range(3):
        data.append([maml_df.iloc[k][m] for m in metrics])
    for k in range(3):
        data.append([mod_df.iloc[k][m] for m in metrics])

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(data, cmap='viridis', aspect='auto')
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metric_labels, fontweight='bold')
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)

    # Group separator lines
    ax.axhline(y=2.5, color='white', linewidth=2)

    # Annotate values
    for i in range(len(rows)):
        for j in range(len(metrics)):
            v = data[i][j]
            ax.text(j, i, f'{v:.3f}', ha='center', va='center',
                    fontsize=10, fontweight='bold', color='white')

    # Section labels on the right side
    for sec_idx, sec in enumerate(['3.4 — MAML', '3.5 — Modality']):
        mid_y = sec_idx * 3 + 1
        ax.text(len(metrics) - 0.5, mid_y, sec, ha='left', va='center',
                fontsize=9, fontweight='bold', color='gray',
                transform=ax.transData)

    # Best-variant marker (bold border)
    for k_row, df_src in enumerate([maml_df, mod_df]):
        for j, m in enumerate(metrics):
            arr = np.array([df_src.iloc[k][m] for k in range(3)])
            if lower_better[m]:
                best = int(np.argmin(arr))
            else:
                best = int(np.argmax(arr))
            rect_y = k_row * 3 + best
            ax.add_patch(plt.Rectangle((j - 0.5, rect_y - 0.5), 1, 1,
                                       fill=False, edgecolor='red', linewidth=2.5))

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Metric value', fontsize=10)
    ax.set_title('Fig A3 — Annotated Heatmap of Raw Values (red border = best per row)',
                 fontweight='bold', fontsize=13, pad=12)
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/figA3_heatmap_raw.png', dpi=150, bbox_inches='tight')
    fig.savefig(f'{OUT_DIR}/figA3_heatmap_raw.pdf', bbox_inches='tight')
    plt.close()
    print('  Saved figA3_heatmap_raw')


# ══════════════════════════════════════════════════════════════════════════
# 4. COXCOMB / NIGHTINGALE ROSE CHART
# ══════════════════════════════════════════════════════════════════════════
def fig4_coxcomb():
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), subplot_kw=dict(projection='polar'))
    for ax_idx, (df, colors, title) in enumerate([
        (maml_df, [COL_ABL_1, COL_ABL_2, COL_FULL], '3.4 — MAML Variants'),
        (mod_df,  [COL_MOL, COL_RNA, COL_BOTH],    '3.5 — Modality Variants'),
    ]):
        ax = axes[ax_idx]
        # Normalize each metric to [0, 1] (flip MSE direction so larger = better)
        norm_vals = np.zeros((len(df), len(metrics)))
        for j, m in enumerate(metrics):
            arr = np.array([df.iloc[k][m] for k in range(len(df))])
            vmin, vmax = arr.min(), arr.max()
            if lower_better[m]:
                norm_vals[:, j] = (vmax - arr) / (vmax - vmin) if vmax > vmin else np.full(len(df), 0.5)
            else:
                norm_vals[:, j] = (arr - vmin) / (vmax - vmin) if vmax > vmin else np.full(len(df), 0.5)

        # Each metric is a "petal sector" subdivided into len(df) wedges
        n_metrics = len(metrics)
        n_variants = len(df)
        width = (2 * np.pi / n_metrics) / n_variants  # wedge angular width

        for j in range(n_metrics):
            theta_start = j * 2 * np.pi / n_metrics
            for k in range(n_variants):
                theta = theta_start + k * width
                v = norm_vals[k, j]
                ax.bar(theta, v, width=width * 0.95, bottom=0,
                       color=colors[k], edgecolor='white', linewidth=1.2,
                       label=df.iloc[k]['Variant'].replace('\n', ' ') if j == 0 else None)

        # Metric labels at outer edge
        for j, m in enumerate(metrics):
            theta_mid = (j + 0.5) * 2 * np.pi / n_metrics
            ax.text(theta_mid, 1.18, metric_labels[j], ha='center', va='center',
                    fontsize=10, fontweight='bold')
        ax.set_ylim(0, 1.0)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['0.25', '0.50', '0.75', '1.00'], fontsize=7, color='gray')
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        ax.set_title(title, fontweight='bold', fontsize=12, pad=20)
        if ax_idx == 0:
            ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.10), fontsize=9)

    fig.suptitle('Fig A4 — Coxcomb Rose Chart: Each Petal = One Metric (normalized 0–1)',
                 fontweight='bold', fontsize=14, y=1.02)
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/figA4_coxcomb_rose.png', dpi=150, bbox_inches='tight')
    fig.savefig(f'{OUT_DIR}/figA4_coxcomb_rose.pdf', bbox_inches='tight')
    plt.close()
    print('  Saved figA4_coxcomb_rose')


# ══════════════════════════════════════════════════════════════════════════
# 5. WATERFALL CHART (MSE decomposition)
# ══════════════════════════════════════════════════════════════════════════
WATERFALL_METRICS = [
    ('MSE', 'MSE'),
    ('PCC', 'PCC'),
    ('Spearman', 'SCC'),
    ('CI', 'CI'),
    ('R²', 'R²'),
]


def _draw_waterfall(ax, values, stage_labels, colors, title, baseline_idx=2):
    """Waterfall in the given order. Non-baseline labels are percent vs baseline.

    The percent is computed from the 3-decimal levels printed on the bars, so
    the label matches those numbers.
    """
    values = [float(v) for v in values]
    shown = [round(v, 3) for v in values]
    deltas = [values[0], values[1] - values[0], values[2] - values[1]]
    starts = [0.0, values[0], values[1]]
    x = np.arange(3)
    for i in range(3):
        ax.bar(x[i], deltas[i], bottom=starts[i], width=0.68,
               color=colors[i], edgecolor='white', lw=0.6, zorder=3)
    for i in range(2):
        ax.plot([x[i] + 0.34, x[i + 1] - 0.34], [values[i], values[i]],
                color='#555555', ls='--', lw=0.8, zorder=2)
    top = max(values)
    ax.set_ylim(0, top * 1.62)
    base = shown[baseline_idx]
    # Two-line labels are about this tall in data units on these axes.
    text_h = top * 0.13
    occupied = []
    for i in range(3):
        if i == baseline_idx:
            label = f'{shown[i]:.3f}'
            n_lines = 1
        else:
            pct = (shown[i] - base) / base * 100.0
            label = f'{shown[i]:.3f}\n({pct:+.1f}%)'
            n_lines = 2
        block_h = text_h * (0.55 if n_lines == 1 else 1.0)
        landed = values[i]
        if landed >= starts[i]:
            y = landed + top * 0.03
            va = 'bottom'
            y_top, y_bot = y + block_h, y
        else:
            y = landed - top * 0.02
            va = 'top'
            y_top, y_bot = y, y - block_h
            for ot, ob in occupied:
                if y_top > ob and y_bot < ot:
                    shift = y_top - ob + top * 0.03
                    y -= shift
                    y_top -= shift
                    y_bot -= shift
        occupied.append((y_top, y_bot))
        ax.text(x[i], y, label, ha='center', va=va,
                fontsize=9.5, fontweight='bold', color=colors[i], linespacing=1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(stage_labels, fontsize=10.5)
    ax.set_title(title, fontweight='bold', fontsize=13)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.tick_params(axis='y', labelsize=10.5)


def fig5_waterfall():
    fig, axes = plt.subplots(2, 5, figsize=(17.4, 8.2))
    # Order is ABL-1, ABL-2, default and Molecule-only, RNA-only, default.
    # Percent labels on the first two bars use the default bar as baseline.
    groups = [
        (maml_df, [COL_ABL_1, COL_ABL_2, COL_FULL],
         ['ABL-1', 'ABL-2', 'MAML\n(default)'], 'Training strategy'),
        (mod_df, [COL_MOL, COL_RNA, COL_BOTH],
         ['Molecule-only', 'RNA-only', 'RNA+Mol\n(default)'], 'Input modality'),
    ]
    for row, (df, colors, stage_labels, row_name) in enumerate(groups):
        for col, (key, title) in enumerate(WATERFALL_METRICS):
            ax = axes[row, col]
            _draw_waterfall(ax, df[key].tolist(), stage_labels, colors, title)
            if col == 0:
                ax.set_ylabel(row_name, fontweight='bold', fontsize=12.5)
    fig.suptitle('Fig A5 — Waterfall: change relative to the default configuration',
                 fontweight='bold', fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/figA5_waterfall.png', dpi=150, bbox_inches='tight')
    fig.savefig(f'{OUT_DIR}/figA5_waterfall.pdf', bbox_inches='tight')
    fig.savefig(f'{OUT_DIR}/figA5_waterfall.svg', bbox_inches='tight')
    plt.close()
    print('  Saved figA5_waterfall')


# ══════════════════════════════════════════════════════════════════════════
# 6. LOLLIPOP / DOT PLOT
# ══════════════════════════════════════════════════════════════════════════
def fig6_lollipop():
    # Top to bottom. SCC is stored as Spearman.
    lollipop_metrics = ['MSE', 'PCC', 'Spearman', 'CI', 'R²']
    lollipop_labels = ['MSE', 'PCC', 'SCC', 'CI', 'R²']
    fig, axes = plt.subplots(2, 1, figsize=(11, 8))

    for row_idx, (df, colors, title) in enumerate([
        (maml_df, [COL_ABL_1, COL_ABL_2, COL_FULL], '3.4 — MAML Variants'),
        (mod_df,  [COL_MOL, COL_RNA, COL_BOTH],    '3.5 — Modality Variants'),
    ]):
        ax = axes[row_idx]
        y_base = np.arange(len(lollipop_metrics))
        offsets = [-0.25, 0, 0.25]
        for k, (_, row) in enumerate(df.iterrows()):
            y = y_base + offsets[k]
            x = [row[m] for m in lollipop_metrics]
            ax.hlines(y=y, xmin=0, xmax=x, color=colors[k], linewidth=1.5, alpha=0.7)
            ax.scatter(x, y, s=120, color=colors[k], edgecolor='white', linewidth=1.5,
                       label=row['Variant'].replace('\n', ' '), zorder=3)
            for xi, yi in zip(x, y):
                ax.text(xi + 0.01, yi, f'{xi:.3f}', va='center', fontsize=8,
                        fontweight='bold', color=colors[k])

        ax.set_yticks(y_base)
        ax.set_yticklabels(lollipop_labels, fontweight='bold')
        ax.set_xlabel('Metric value')
        ax.set_title(title, fontweight='bold')
        ax.legend(loc='lower right', fontsize=9, framealpha=0.95)
        ax.grid(axis='x', linestyle='--', alpha=0.4)
        ax.invert_yaxis()

    fig.suptitle('Fig A6 — Lollipop Plot: Variants Across 5 Metrics',
                 fontweight='bold', fontsize=14, y=1.00)
    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/figA6_lollipop.png', dpi=150, bbox_inches='tight')
    fig.savefig(f'{OUT_DIR}/figA6_lollipop.pdf', bbox_inches='tight')
    fig.savefig(f'{OUT_DIR}/figA6_lollipop.svg', bbox_inches='tight')
    plt.close()
    print('  Saved figA6_lollipop')


# ── Run all ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print('Generating 6 ablation visualization types...')
    fig1_stepped_bar()
    fig2_parallel_coords()
    fig3_heatmap()
    fig4_coxcomb()
    fig5_waterfall()
    fig6_lollipop()
    print('\nAll 6 figures saved.')
    print(f'Output directory: {OUT_DIR}')
