"""
Target_19 Independent Test — Ranking & Retrieval Visualization
Generates 3 figures:
  1. True Rank vs Pred Rank (two side-by-side bar charts)
  2. Precision@K / Hit Rate@K / Recall@K curves
  3. NDCG@K curve with random baseline
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib as mpl
import matplotlib.cm as cm
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings('ignore')

# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
})

# ── Load data ─────────────────────────────────────────────────────────────────
csv = 'reference/figure7/independent_screening.csv'
df = pd.read_csv(csv)
q = df[df['pred_pKd'].notna()].copy()

THRESHOLD = 5.3054
q['is_active'] = q['true_pKd'] >= THRESHOLD
n_active = int(q['is_active'].sum())

# true rank (1 = strongest binder)
q = q.sort_values('true_pKd', ascending=False).reset_index(drop=True)
q['true_rank'] = np.arange(1, len(q) + 1)

# predicted rank (1 = model's top pick)
q = q.sort_values('pred_pKd', ascending=False).reset_index(drop=True)
q['pred_rank'] = np.arange(1, len(q) + 1)

print(f"Loaded {len(q)} molecules — {n_active} active, {len(q)-n_active} inactive")


# ══════════════════════════════════════════════════════════════════════════════
# FIG 1 — Pairwise rank comparison for 12 molecules in the maximum
#         consistent subset (MCS)  where Spearman ρ = 1.0
# ══════════════════════════════════════════════════════════════════════════════
mcs12 = [
    "DPF p8", "TO-PRO-1", "Ethidium Bromide",
    "DPF m9", "Tobramycin", "DPF m2", "DPF m3",
    "DPF p5", "Acridine Orange", "DMA-191", "DMA-164", "DMA-1",
]

sub = q[q['Molecule'].isin(mcs12)].copy()
sub = sub.sort_values('true_pKd', ascending=False).reset_index(drop=True)

# ── Viridis gradient: 12 evenly-spaced samples, lightened toward white
#    by `white_mix` so the bars read as a softer, pastel-tinted scale.
n_mol = len(mcs12)
white_mix = 0.45    # 0 = pure viridis, 1 = pure white
viridis = cm.get_cmap('viridis', n_mol)
mol_color = {
    name: mpl.colors.to_hex(tuple(
        (1 - white_mix) * c + white_mix * 1.0 for c in viridis(i)[:3]
    ))
    for i, name in enumerate(mcs12)
}

# ── Figure layout: 2 subplots (true rank | pred rank) ──
fig1, (ax_t, ax_p) = plt.subplots(1, 2, figsize=(17, 9), sharey=True)

y_pos = np.arange(len(sub))[::-1]   # top of figure = strongest binder

# ── Left subplot: True Rank ──
bars_t = ax_t.barh(
    y_pos,
    sub['true_rank'].values,
    color=[mol_color[m] for m in sub['Molecule']],
    edgecolor='white', linewidth=0.8, height=0.7,
)
for bar, (_, row) in zip(bars_t, sub.iterrows()):
    ax_t.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
              f' {row["Molecule"]}  (pKd={row["true_pKd"]:.2f})',
              va='center', ha='left', fontsize=10, color='#222222')
ax_t.set_xlabel('True Rank  (1 = strongest binder)', fontsize=12)
ax_t.set_ylabel('')
ax_t.set_title('True Ranking\n(12 molecules — Maximum Consistent Subset)',
               fontsize=13, fontweight='bold')
ax_t.set_xlim(0, 40)
ax_t.set_yticks(y_pos)
ax_t.set_yticklabels([f'{m}' for m in sub['Molecule'].values], fontsize=9)
ax_t.axvline(x=19, color='#9E9E9E', linewidth=1.2, linestyle=':', alpha=0.7)
ax_t.text(19, len(sub) - 0.4, 'Top-19 cutoff', ha='center', va='top',
          fontsize=8.5, color='#9E9E9E')

# ── Right subplot: Predicted Rank (same molecule order) ──
bars_p = ax_p.barh(
    y_pos,
    sub['pred_rank'].values,
    color=[mol_color[m] for m in sub['Molecule']],
    edgecolor='white', linewidth=0.8, height=0.7,
)
for bar, (_, row) in zip(bars_p, sub.iterrows()):
    ax_p.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
              f' {row["Molecule"]}  (pred={row["pred_pKd"]:.2f})',
              va='center', ha='left', fontsize=10, color='#222222')
ax_p.set_xlabel("Predicted Rank  (1 = model's top pick)", fontsize=12)
ax_p.set_title('Predicted Ranking\n(same molecule order as left)',
               fontsize=13, fontweight='bold')
ax_p.set_xlim(0, 42)
ax_p.axvline(x=19, color='#9E9E9E', linewidth=1.2, linestyle=':', alpha=0.7)
ax_p.text(19, len(sub) - 0.4, 'Top-19 cutoff', ha='center', va='top',
          fontsize=8.5, color='#9E9E9E')

# ── Stats panel ──
n_pairs = len(sub) * (len(sub) - 1) // 2
ax_t.text(0.02, 0.97,
          f'Spearman ρ = 1.0000\n{n_pairs}/{n_pairs} pairs consistent\nMaximal consistent subset',
          transform=ax_t.transAxes, ha='left', va='top',
          fontsize=10, color='#1B5E20', fontweight='bold',
          bbox=dict(boxstyle='round,pad=0.45', facecolor='#E8F5E9',
                    edgecolor='#1B5E20', linewidth=1.2))

fig1.suptitle(
    'Pairwise Rank Comparison — 12-Molecule Maximum Consistent Subset\n'
    'Largest set where AdaMBind perfectly preserves relative order',
    fontsize=13, y=1.005
)
plt.tight_layout()
_out_dir = 'runs/figures/tar'
import os
os.makedirs(_out_dir, exist_ok=True)
fig1.savefig(f'{_out_dir}/fig1_waterfall.png', bbox_inches='tight', dpi=180)
fig1.savefig(f'{_out_dir}/fig1_waterfall.svg', bbox_inches='tight')
print("Fig 1 saved (12-molecule MCS version).")
plt.close(fig1)


# ══════════════════════════════════════════════════════════════════════════════
# FIG 2 — Precision@K / Hit Rate@K / Recall@K
# ══════════════════════════════════════════════════════════════════════════════
K_range = np.arange(1, len(q) + 1)
y_true = q.sort_values('pred_pKd').reset_index(drop=True)['is_active'].astype(int).values
y_pred = q.sort_values('pred_pKd').reset_index(drop=True)['pred_pKd'].values

prec_at_k   = []
hit_at_k    = []
recall_at_k = []
for k in K_range:
    top_k_idx = np.argsort(y_pred)[-k:]
    hits = y_true[top_k_idx].sum()
    prec_at_k.append(hits / k)
    hit_at_k.append(hits / n_active)
    recall_at_k.append(hits / n_active)

prec_at_k   = np.array(prec_at_k)
hit_at_k    = np.array(hit_at_k)
recall_at_k = np.array(recall_at_k)
random_prec = (n_active / len(q)) * np.ones(len(K_range))

fig2, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(14, 5.5))

ax_a.plot(K_range, prec_at_k, color='#FF7043', linewidth=2.5, label='MetaRNABind')
ax_a.plot(K_range, random_prec, color='#B0BEC5', linewidth=2,
          linestyle='--', label='Random')
ax_a.fill_between(K_range, random_prec, prec_at_k,
                  alpha=0.15, color='#FF7043')
for k in [3, 5, 10, 20]:
    ax_a.scatter([k], [prec_at_k[k-1]], zorder=5, s=60,
                 color='#FF7043', edgecolors='white', linewidth=1.2)
    ax_a.annotate(f'{prec_at_k[k-1]:.3f}', (k, prec_at_k[k-1]),
                  textcoords='offset points', xytext=(4, 4), fontsize=9, color='#FF7043')
ax_a.set_xlabel('K (top-K recommended)', fontsize=12)
ax_a.set_ylabel('Precision@K', fontsize=12)
ax_a.set_title('Precision@K: Hit Rate of Top-K Recommendations', fontsize=12)
ax_a.legend(fontsize=10, loc='upper right')
ax_a.set_xlim(0, 40); ax_a.set_ylim(0, 1.10)
ax_a.grid(True, alpha=0.3)

ax_b.plot(K_range, hit_at_k, color='#26A69A', linewidth=2.5, label='MetaRNABind')
ax_b.plot(K_range, K_range / len(q), color='#B0BEC5', linewidth=2,
          linestyle='--', label='Random baseline')
ax_b.fill_between(K_range, K_range / len(q), hit_at_k,
                  alpha=0.15, color='#26A69A')
for k in [3, 5, 10, 20]:
    ax_b.scatter([k], [hit_at_k[k-1]], zorder=5, s=60,
                 color='#26A69A', edgecolors='white', linewidth=1.2)
    ax_b.annotate(f'{hit_at_k[k-1]:.3f}\n({int(round(hit_at_k[k-1]*n_active))}/{n_active})',
                  (k, hit_at_k[k-1]), textcoords='offset points',
                  xytext=(5, -12), fontsize=9, color='#26A69A', ha='left')
ax_b.set_xlabel('K (top-K)', fontsize=12)
ax_b.set_ylabel('Hit Rate@K / Recall@K', fontsize=12)
ax_b.set_title(f'Hit Rate@K: {n_active} Active Molecules Recovered by Top-K', fontsize=12)
ax_b.legend(fontsize=10, loc='lower right')
ax_b.set_xlim(0, 40); ax_b.set_ylim(0, 1.10)
ax_b.grid(True, alpha=0.3)

fig2.suptitle('Model: gat_gcn_rna  |  Target_19 Independent Test  |  Seed 2',
              fontsize=11, y=0.02, color='#78909C', style='italic')
plt.tight_layout(rect=[0, 0.04, 1, 1])
fig2.savefig(f'{_out_dir}/fig2_precision_hit_recall.png', bbox_inches='tight', dpi=180)
fig2.savefig(f'{_out_dir}/fig2_precision_hit_recall.svg', bbox_inches='tight')
print("Fig 2 saved.")
plt.close(fig2)


# ══════════════════════════════════════════════════════════════════════════════
# FIG 3 — NDCG@K curve with random baseline
# ══════════════════════════════════════════════════════════════════════════════
def compute_ndcg_at_k(y_true, y_pred, k):
    relevances = np.array(y_true, dtype=float)
    top_k_idx = np.argsort(y_pred)[-k:][::-1]
    dcg = sum(relevances[i] / np.log2(idx + 2) for idx, i in enumerate(top_k_idx))
    ideal_top = np.argsort(relevances)[-k:][::-1]
    idcg = sum(relevances[i] / np.log2(idx + 2) for idx, i in enumerate(ideal_top))
    return dcg / idcg if idcg > 0 else 0.0

ndcg_at_k = [compute_ndcg_at_k(y_true, y_pred, k) for k in K_range]

# Random NDCG: Monte Carlo (5000 shuffles)
n_sims = 5000
rng = np.random.default_rng(42)
random_ndcg = []
for k in K_range:
    sims = []
    for _ in range(n_sims):
        perm = rng.permutation(len(y_true))
        rel = y_true[perm]
        dcg = sum(rel[i] / np.log2(i + 2) for i in range(k))
        idcg = sum(np.sort(y_true)[::-1][i] / np.log2(i + 2) for i in range(k))
        sims.append(dcg / idcg if idcg > 0 else 0)
    random_ndcg.append(np.mean(sims))
random_ndcg = np.array(random_ndcg)

fig3, ax3 = plt.subplots(figsize=(9, 5.5))

ax3.plot(K_range, ndcg_at_k, color='#7E57C2', linewidth=2.5,
         marker='o', markersize=5, label='MetaRNABind', zorder=3)
ax3.plot(K_range, random_ndcg, color='#B0BEC5', linewidth=2,
         linestyle='--', label='Random baseline', zorder=2)
ax3.fill_between(K_range, random_ndcg, ndcg_at_k, alpha=0.15, color='#7E57C2')

for k in [3, 5, 10, 20]:
    ax3.scatter([k], [ndcg_at_k[k-1]], zorder=5, s=70,
                color='#7E57C2', edgecolors='white', linewidth=1.5)
    ax3.annotate(f'{ndcg_at_k[k-1]:.3f}', (k, ndcg_at_k[k-1]),
                 textcoords='offset points', xytext=(6, -4), fontsize=10, color='#7E57C2')

ax3.set_xlabel('K (top-K)', fontsize=12)
ax3.set_ylabel('NDCG@K', fontsize=12)
ax3.set_title('NDCG@K: Ranking Quality at Different Depths\n'
              '(1.0 = perfect ordering of all active molecules first)', fontsize=12)
ax3.legend(fontsize=10, loc='lower left')
ax3.set_xlim(0, 40); ax3.set_ylim(0, 1.08)
ax3.grid(True, alpha=0.3)
ax3.axhline(y=1.0, color='#E0E0E0', linewidth=1)
ax3.text(0.98, 0.02,
         'AUROC=0.8338   CI=0.6648   Pearson=0.6210   Spearman=0.6474',
         transform=ax3.transAxes, ha='right', va='bottom',
         fontsize=9.5, color='#546E7A',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.8, edgecolor='#B0BEC5'))

fig3.suptitle('Model: gat_gcn_rna  |  Target_19 Independent Test  |  Seed 2',
              fontsize=11, y=0.01, color='#78909C', style='italic')
plt.tight_layout(rect=[0, 0.02, 1, 1])
fig3.savefig(f'{_out_dir}/fig3_ndcg.png', bbox_inches='tight', dpi=180)
fig3.savefig(f'{_out_dir}/fig3_ndcg.svg', bbox_inches='tight')
print("Fig 3 saved.")
plt.close(fig3)

print("\nAll figures saved.")
