#!/usr/bin/env python3
"""
Path B — 整体评估可视化（无 bucket 分组）
=========================================
输入:  rsim_occlusion_samples.csv（由 compute_rsim_occlusion.py 生成）
输出:
    fig1_scatter.png/svg — 散点图 (pooled CAM vs delta_pkd) + per-pair r/ρ 分布
    fig2_auroc.png/svg   — AUROC 图：pooled ROC 曲线 + 随机基线
    fig3_hitrate.png/svg — Hit Rate 图：不同 K 阈值下命中率 + 随机基线
    README.md           — 三个指标的计算公式与含义
"""

import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_curve, auc
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.cm as cm
import matplotlib as mpl

OUT = Path("runs/figures/occlusion")
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv("reference/occlusion/rsim_occlusion_samples.csv")

# ── 合并所有 position-level 数据 ──────────────────────────────────────────────
cam_all = np.concatenate([np.array(ast.literal_eval(s)) for s in df["cam_str"]])
dlt_all = np.concatenate([np.array(ast.literal_eval(s)) for s in df["delta_str"]])

# per-pair Pearson r & Spearman ρ 向量
r_vals  = df["pearson_r"].dropna().values
rho_vals = df["spearman_rho"].dropna().values
n_pairs = len(df)

# 纵轴范围：正文图与 adapted 图共用同一常量，保证两图可直接叠放对比
# （数据范围 ΔpKd ∈ [-0.000684, 0.002254]；下限留出 ×150 放大后的 95% CI 带空间）
YLIM = (-0.0015, 0.0035)

print(f"Loaded {n_pairs} pairs, {len(cam_all)} pooled positions")

# ═══════════════════════════════════════════════════════════════════════════════
# Fig 1: 散点图（配色与 fig2_scatter_key_corr.png 一致）
# ═══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# ── 子图1: pooled scatter，colormap 与 fig2_scatter_key_corr 一致 ──────────────
ax = axes[0]
mask = ~(np.isnan(cam_all) | np.isnan(dlt_all))

# 自定义 colormap：蓝 → 红（低 → 高）
CMAP_SCATTER = LinearSegmentedColormap.from_list(
    'custom', ['#5B9BD5', '#C5504B'])

# 用 dlt_all（delta_pkd）映射散点颜色；归一化范围与左图纵轴一致，
# 使 colorbar 刻度与纵轴刻度对齐（负 ΔpKd = 遮挡后预测反而升高，落在蓝色端）
norm = mpl.colors.Normalize(vmin=YLIM[0], vmax=YLIM[1])
sm = cm.ScalarMappable(cmap=CMAP_SCATTER, norm=norm)
sm.set_array([])

sc = ax.scatter(
    cam_all[mask], dlt_all[mask],
    s=18,
    alpha=0.5,
    c=dlt_all[mask],
    cmap=CMAP_SCATTER,
    norm=norm,
    edgecolors="none",
    linewidths=0,
)

# 拟合线：#70AD47（与 fig2_scatter_key_corr 子图2 一致）+ 95% CI 阴影
xv = cam_all[mask]
yv = dlt_all[mask]
slope, intercept, r_val, p_val, se = stats.linregress(xv, yv)
xx = np.linspace(xv.min(), xv.max(), 300)
yy_line = slope * xx + intercept
# 95% CI: 1.96 * SE * sqrt(1/n + (x - xbar)^2 / sum((x - xbar)^2))
ci = 1.96 * se * np.sqrt(1 / len(xv) + (xx - xv.mean()) ** 2 / ((xv - xv.mean()) ** 2).sum())

# Y 轴数据尺度极小（ΔpKd ~ 0.001），直接画 CI 不可见（仅占 y 轴 0.5%）
# 按 CI_max 的 150 倍放大绘制，并在图注中说明
CI_SCALE = 150.0
ax.fill_between(xx, yy_line - ci * CI_SCALE, yy_line + ci * CI_SCALE,
                color='#70AD47', alpha=0.18,
                label=f'95% CI (×{CI_SCALE:.0f} for visibility)')
ax.plot(xx, yy_line, color='#70AD47', linewidth=2)

rho_pooled, p_rho = stats.spearmanr(cam_all[mask], dlt_all[mask])
r_pooled, p_r = stats.pearsonr(cam_all[mask], dlt_all[mask])

# colorbar
cbar = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
cbar.set_label(r'$\Delta pK_d$  (prediction drop after occlusion; same scale as the y-axis)',
               fontsize=11)

ax.set_xlabel("Normalized CAM importance", fontsize=13)
ax.set_ylabel(r"$\Delta pK_d$  (prediction drop after occlusion)", fontsize=13)
ax.set_title(
    f"Pooled positions  (n={len(cam_all):,})\n"
    f"Pearson  r = {r_pooled:+.3f}  (p = {p_r:.1e})\n"
    f"Spearman ρ = {rho_pooled:+.3f}  (p = {p_rho:.1e})",
    fontsize=12,
)
ax.tick_params(labelsize=11)
ax.set_ylim(*YLIM)   # 与 colorbar 使用同一范围
ax.legend(fontsize=11)
ax.grid(alpha=0.2)

# ── 子图2: per-pair r 柱状图，每个 bar 颜色按 bar 高度（count）映射到 [0, 7] ──
ax = axes[1]
bins = np.linspace(-0.3, 1.0, 45)
bin_centers = (bins[:-1] + bins[1:]) / 2
counts, _ = np.histogram(r_vals, bins=bins)

# 按 bar 高度映射颜色：count → [0, 7]
cmap_bar = CMAP_SCATTER
count_max = counts.max()
count_min = counts.min()
norm_bar = mpl.colors.Normalize(vmin=count_min, vmax=count_max)
sm_bar_inner = cm.ScalarMappable(cmap=cmap_bar, norm=norm_bar)
sm_bar_inner.set_array([])

for i in range(len(bins) - 1):
    left, right = bins[i], bins[i + 1]
    count = counts[i]
    if count == 0:
        continue
    # bar 颜色由其高度（count）映射到 colormap
    color = cmap_bar(norm_bar(count))
    ax.bar(left, count, width=(right - left), color=color,
           edgecolor='#333333', linewidth=0.8, align='edge')

ax.axvline(0, color="grey", linestyle="--", linewidth=1.5, alpha=0.6)
ax.axvline(np.median(r_vals), color='#70AD47', linestyle="-", linewidth=1.5,
           label=f'median = {np.median(r_vals):+.3f}')

ax.set_xlabel("Pearson r (per pair)", fontsize=13)
ax.set_ylabel("# pairs", fontsize=13)
ax.set_title(
    f"Per-pair Pearson r distribution  (n={n_pairs})\n"
    r"Wilcoxon p (r > 0) = " +
    f"{stats.wilcoxon(r_vals, alternative='greater').pvalue:.1e}",
    fontsize=12,
)
ax.tick_params(labelsize=11)
ax.legend(fontsize=11)
ax.grid(alpha=0.3, axis='y')

# colorbar for subplot 2: 显示 bar 高度（count）对应的蓝→红映射
cbar2 = fig.colorbar(sm_bar_inner, ax=ax, fraction=0.04, pad=0.02)
cbar2.set_label('# pairs (bar height → color)', fontsize=11)

fig.suptitle("Fig 1 — CAM vs Occlusion Sensitivity (Path B)", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "fig1_scatter.png", dpi=300, bbox_inches="tight")
fig.savefig(OUT / "fig1_scatter.svg", bbox_inches="tight")
plt.close()
print(f"Saved fig1_scatter.png / .svg")

# ═══════════════════════════════════════════════════════════════════════════════
# Fig 2: AUROC 图
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(6, 5))

# 对每对样本，取 top-20% delta_pkd 为 positive class，计算 pooled AUROC
TOP_FRAC = 0.20
y_all = np.zeros(len(cam_all), dtype=int)
delta_thresh = np.percentile(dlt_all, 100 * (1 - TOP_FRAC))
y_all[dlt_all >= delta_thresh] = 1

# 去除全 0/全 1 的样本（单对内无法算 AUROC 的情况）
valid_mask = ~(np.isnan(cam_all) | np.isnan(dlt_all))
cam_v, y_v = cam_all[valid_mask], y_all[valid_mask]
if y_v.sum() > 0 and y_v.sum() < len(y_v):
    fpr, tpr, thresholds = roc_curve(y_v, cam_v)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color="#5B9BD5", linewidth=2.5,
            label=f"MetaRNABind CAM  (AUC = {roc_auc:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.15, color="#5B9BD5")

# 随机基线
ax.plot([0, 1], [0, 1], color="#C5504B", linestyle="--", linewidth=1.5, label="Random  (AUC = 0.500)")

ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.set_xlabel("False Positive Rate  (1 - Specificity)", fontsize=11)
ax.set_ylabel("True Positive Rate  (Sensitivity)", fontsize=11)
ax.set_title(
    f"Fig 2 — AUROC: CAM ranks occlusion-sensitive positions\n"
    f"Positive class = top {int(TOP_FRAC*100)}% delta_pkd  "
    f"(n_pos = {int(y_v.sum())}, n_neg = {int((y_v==0).sum())})",
    fontsize=11,
)
ax.legend(fontsize=11, loc="lower right")
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig(OUT / "fig2_auroc.png", dpi=180, bbox_inches="tight")
fig.savefig(OUT / "fig2_auroc.svg", bbox_inches="tight")
plt.close()
print(f"Saved fig2_auroc.png / .svg  (AUC = {roc_auc:.4f})")

# ═══════════════════════════════════════════════════════════════════════════════
# Fig 3: Hit Rate 图
# ═══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(7, 5))

# 对每个 K_frac，计算每对样本的 hit rate，然后取均值
K_FRACS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
mean_hits, std_hits, med_hits = [], [], []
rand_hits = []  # 随机基线 = K_frac 本身

for kf in K_FRACS:
    hits = []
    for i, row in df.iterrows():
        cam = np.array(ast.literal_eval(row["cam_str"]))
        dlt = np.array(ast.literal_eval(row["delta_str"]))
        L = len(cam)
        k = max(1, int(L * kf))
        rank_cam = np.argsort(cam)[::-1]
        rank_dlt = np.argsort(dlt)[::-1]
        hit = len(set(rank_cam[:k]).intersection(rank_dlt[:k])) / k
        hits.append(hit)
    hits = np.array(hits)
    mean_hits.append(hits.mean())
    med_hits.append(np.median(hits))
    std_hits.append(hits.std(ddof=1) / np.sqrt(len(hits)))
    rand_hits.append(np.mean([max(1, int(L*kf))/L for L in df.L_actual]))  # random baseline

mean_hits  = np.array(mean_hits)
std_hits   = np.array(std_hits)
med_hits   = np.array(med_hits)
rand_hits  = np.array(rand_hits)

x = np.arange(len(K_FRACS))
width = 0.35

ax.bar(x - width/2, mean_hits, width, yerr=std_hits,
       color="#5B9BD5", alpha=0.75, edgecolor="white",
       label="MetaRNABind CAM  (mean ± SEM)", capsize=4)
ax.plot(x, rand_hits, color="#C5504B", linestyle="--", linewidth=1.8, marker="s",
        markersize=7, label="Random baseline  (K/L)")

ax.set_xticks(x)
ax.set_xticklabels([f"Top {int(kf*100)}%" for kf in K_FRACS])
ax.set_xlabel("Selection threshold  (top-K% positions by CAM)", fontsize=11)
ax.set_ylabel("Hit Rate  (fraction overlap with delta_pkd)", fontsize=11)
ax.set_title(
    f"Fig 3 — Hit Rate@K: CAM vs delta_pkd top-K overlap\n"
    f"(n={n_pairs} pairs, mean±SEM)",
    fontsize=11,
)
ax.legend(fontsize=10)
ax.set_ylim(0, max(mean_hits.max() * 1.25, 0.6))
ax.grid(axis="y", alpha=0.3)

# 标出提升倍数
for i, (mh, rh) in enumerate(zip(mean_hits, rand_hits)):
    if rh > 0:
        fold = mh / rh
        ax.text(i, mh + std_hits[i] + 0.015,
                f"×{fold:.1f}", ha="center", va="bottom", fontsize=9, color="#5B9BD5")

fig.tight_layout()
fig.savefig(OUT / "fig3_hitrate.png", dpi=180, bbox_inches="tight")
fig.savefig(OUT / "fig3_hitrate.svg", bbox_inches="tight")
plt.close()
print(f"Saved fig3_hitrate.png / .svg")

# ═══════════════════════════════════════════════════════════════════════════════
# 打印最终数字
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Path B — 整体评估指标摘要")
print("=" * 60)
print(f"  总样本数:                n = {n_pairs}")
print(f"  Pooled position 总数:   {len(cam_all):,}")
print(f"  Mean L_actual:         {df['L_actual'].mean():.1f}")
print()
print(f"  [散点图]  Pooled Spearman ρ = {rho_pooled:+.4f}  (p = {p_rho:.2e})")
print(f"  [散点图]  Per-pair Pearson r (median) = {np.median(r_vals):+.4f}")
print(f"  [散点图]  Per-pair Pearson r (mean)   = {np.mean(r_vals):+.4f}")
print(f"  [散点图]  Wilcoxon p(r > 0)            = {stats.wilcoxon(r_vals, alternative='greater').pvalue:.2e}")
print()
print(f"  [AUROC]   Pooled AUROC = {roc_auc:.4f}")
print(f"  [AUROC]   Random baseline = 0.5000")
print()
print(f"  [Hit Rate]")
for kf, mh, rh in zip(K_FRACS, mean_hits, rand_hits):
    print(f"    Top {int(kf*100):2d}% :  CAM = {mh:.3f}  |  Random = {rh:.3f}  |  ×{mh/rh:.2f}")
print("=" * 60)

# ═══════════════════════════════════════════════════════════════════════════════
# README.md
# ═══════════════════════════════════════════════════════════════════════════════
