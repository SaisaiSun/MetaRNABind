"""TAR ROC panel from the screening analysis."""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from sklearn.metrics import roc_curve, auc, roc_auc_score
from scipy.stats import pearsonr, spearmanr
import os

# ── Config ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = 'reference/figure7'
DATA_PATH = os.path.join(SCRIPT_DIR, 'independent_screening.csv')
OUT_DIR = 'runs/figures/tar'
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family':      'DejaVu Sans',
    'font.size':        11,
    'axes.titlesize':  13,
    'axes.labelsize':  11,
    'figure.facecolor': 'white',
    'axes.facecolor':   '#F8F9FA',
    'axes.grid':        True,
    'grid.alpha':       0.4,
    'grid.linestyle':   '--',
})

# ── Load data ────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)

# Binary label: Active=1, Inact=0
df['y_true'] = (df['Label'] == 'Active').astype(int)

# For AUROC: use predicted pKd (higher pKd → higher probability of Active)
y_true  = df['y_true'].values
y_score = df['pred_pKd'].values   # NaN for some rows → mask them
valid   = ~np.isnan(y_score)
y_true, y_score = y_true[valid], y_score[valid]

# For Pearson / Spearman: use true_pKd vs pred_pKd
# Rows with NaN in pred_pKd are the "pre" rows (rank 1-10)
df_reg = df.dropna(subset=['pred_pKd', 'true_pKd'])
x = df_reg['true_pKd'].values
y = df_reg['pred_pKd'].values

pearson_r, pearson_p = pearsonr(x, y)
spearman_rho, spearman_p = spearmanr(x, y)
auroc = roc_auc_score(y_true, y_score)

# ROC curve points
fpr, tpr, thresholds = roc_curve(y_true, y_score)

print(f'  AUROC    = {auroc:.4f}')
print(f'  Pearson  = {pearson_r:.4f}  (p={pearson_p:.2e})')
print(f'  Spearman = {spearman_rho:.4f}  (p={spearman_p:.2e})')


# ── Color palette ─────────────────────────────────────────────────────────────
COLOR_PRIMARY = '#2E7D8C'   # teal  — MetaRNABind
COLOR_SECOND  = '#E07A5F'   # coral — baseline / reference
COLOR_GRID    = '#CBD5E1'
NATURE_RED    = '#D25A50'
NATURE_GREEN  = '#6EBEA0'

# FIG 2: ROC curve with AUROC
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(5.5, 5))

ax.plot(fpr, tpr, color=COLOR_PRIMARY, lw=2.5,
        label=f'MetaRNABind (AUROC = {auroc:.4f})')
ax.plot([0, 1], [0, 1], 'k--', lw=1.2, alpha=0.6, label='Random baseline')

# Fill area under curve
ax.fill_between(fpr, tpr, alpha=0.12, color=COLOR_PRIMARY)

ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.02, 1.02)
ax.set_xlabel('False Positive Rate', fontweight='bold')
ax.set_ylabel('True Positive Rate', fontweight='bold')
ax.set_title(f'ROC Curve\n(AUROC = {auroc:.4f})', fontweight='bold')
ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
plt.tight_layout()
fig.savefig(f'{OUT_DIR}/fig2_auroc_curve.png', dpi=150, bbox_inches='tight')
fig.savefig(f'{OUT_DIR}/fig2_auroc_curve.pdf', bbox_inches='tight')
fig.savefig(f'{OUT_DIR}/fig2_auroc_curve.svg', bbox_inches='tight')
plt.close()
print('  Saved fig2: ROC curve')
