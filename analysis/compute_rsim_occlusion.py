#!/usr/bin/env python3
"""
Path B: Occlusion sensitivity — CAM vs delta_pkd validation
============================================================
For every (RNA, molecule) pair we now produce an occlusion-based ground truth:
    delta_pkd[i] = pkd_pred_full - pkd_pred_occluded[i]

where occluding position i means zeroing out rna_onehot[:, i ± k] (window mask).
CAM and delta_pkd are both length L_actual per sample, so per-pair correlations
are computed at the actual-length level.

Three metrics are computed per pair:
  1) Per-pair Pearson r   (CAM vs delta_pkd)
  2) Per-pair Top-K hit rate   (CAM top-K ∩ delta_pkd top-K / K)
  3) Per-pair AUROC            (top-20% delta_pkd positions vs CAM scores)

Output directory: runs/occlusion/
    rsim_occlusion_samples.csv          per-sample metrics + filtered vectors
    rsim_occlusion_summary.csv             overall metric summary + Wilcoxon signed-rank
    fig_oc_metrics.png         3 subplots: r, hit-rate@K, AUROC
    fig_oc_scatter.png         CAM vs delta_pkd scatter + per-sample r
    fig_oc_per_bucket.png      metric boxplots per bucket

This is computationally cheap because CAM features at L' = L/4 are
recomputed first, then the same model is re-evaluated at L_actual + 1
positions per pair (~3-25 forward passes per pair depending on L).
"""

import os
import sys
from utils.load_tasks import load_tasks
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.patches import Patch

import torch

ROOT = Path(".")
sys.path.insert(0, str(ROOT))


from model.gat_gcn_rna import GAT_GCN_RNA
from analysis.compute_rsim_gradcam import RNACNNGradCAM

CKPT     = ROOT / "weights/rsim.pt"
PICKLE   = ROOT / "data/processed/rsim/rsim_test_tasks.npz"
PRED_CSV = ROOT / "predictions/rsim_predictions.csv"
OUT_DIR  = ROOT / "runs/occlusion"
OUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Load
# ═══════════════════════════════════════════════════════════════════════════════

def load_model():
    model = GAT_GCN_RNA().to(device)
    state = torch.load(CKPT, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_test_data():
    with open(PICKLE, "rb") as f:
        return load_tasks(f)


def load_predictions():
    return pd.read_csv(PRED_CSV)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Occlusion utilities
# ═══════════════════════════════════════════════════════════════════════════════

OCL_K = 3  # window radius: positions i-k..i+k are zeroed
K_MIN_FRAC = 20  # if L/K_MIN_FRAC < OCL_K we'd be masking too much; reduce k adaptively


def adaptive_k(L: int) -> int:
    """
    Reduce window radius on short RNAs so we don't mask >20% of the sequence
    on each occlusion pass (which would create uninformative deltas dominated
    by truncation rather than by the i-th position).
    """
    if L <= 5 * OCL_K:
        return max(0, L // 10)
    return OCL_K


def get_l_actual(mol_data):
    rna_oh = mol_data["rna_onehot"].detach().cpu().numpy() \
             if isinstance(mol_data["rna_onehot"], torch.Tensor) \
             else mol_data["rna_onehot"]
    return int((rna_oh.sum(axis=0) > 0).sum())


def predict_with_mask(model, mol_data, mask_locs: np.ndarray):
    """
    Run model forward after setting rna_onehot[:, mask_locs] = 0.
    Returns scalar prediction (np.float).
    """
    data = mol_data.clone()  # keep original tensors intact
    oh = data.rna_onehot.clone()
    if oh.dim() == 2:
        oh[:, mask_locs] = 0.0
    else:
        oh[:, :, mask_locs] = 0.0
    data.rna_onehot = oh
    data = data.to(device)
    with torch.no_grad():
        pred = model(data)
    return float(pred.squeeze().detach().cpu().numpy())


def run_occlusion(model, mol_data, k: int = None):
    """
    Returns:
        pkd_full:  scalar prediction on un-occluded input
        delta_pkd:  np.ndarray of shape (L_actual,)  =  pkd_full - pkd_pred_occluded[i]
    """
    L = get_l_actual(mol_data)
    if k is None:
        k = adaptive_k(L)
    pkd_full = predict_with_mask(model, mol_data, np.array([], dtype=int))
    delta = np.zeros(L, dtype=np.float32)
    for i in range(L):
        lo = max(0, i - k)
        hi = min(L, i + k + 1)
        masked = np.arange(lo, hi, dtype=int)
        pkd_occ = predict_with_mask(model, mol_data, masked)
        delta[i] = pkd_full - pkd_occ
    return pkd_full, delta


def cam_for_sample(model, gradcam, mol_data):
    """Recompute CAM vector of length L_actual (same logic as path D)."""
    gradcam.activations = None
    gradcam.gradients = None
    gradcam.model.zero_grad()
    pred = gradcam.model(mol_data.to(device))
    pred.sum().backward()
    acts = gradcam.activations
    grads = gradcam.gradients
    if acts is None or grads is None:
        return None
    if acts.dim() == 3 and acts.shape[0] == 1:
        acts = acts[0]; grads = grads[0]
    elif acts.dim() == 2 and acts.shape[0] == 1:
        acts = acts[0]; grads = grads[0]
    acts = acts.detach().cpu()
    grads = grads.detach().cpu()
    weights = grads.mean(dim=1)
    cam = (weights[:, None] * acts).sum(dim=0)
    cam = torch.relu(cam).numpy()
    cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)

    L_prime = cam.shape[0]
    L_max = 1000
    if L_prime > 1 and L_prime != L_max:
        cam_full = np.interp(np.linspace(0, 1, L_max),
                             np.linspace(0, 1, L_prime), cam)
    elif L_prime == L_max:
        cam_full = cam.copy()
    else:
        cam_full = np.zeros(L_max)

    mn, mx = cam_full.min(), cam_full.max()
    if mx - mn < 1e-12:
        cam_full = np.zeros_like(cam_full)
    else:
        cam_full = (cam_full - mn) / (mx - mn)

    return cam_full[:get_l_actual(mol_data)]


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Metrics
# ═══════════════════════════════════════════════════════════════════════════════

def per_pair_pearson(cam: np.ndarray, delta: np.ndarray):
    L = len(cam)
    if L < 3 or np.std(cam) < 1e-12 or np.std(delta) < 1e-12:
        return np.nan, np.nan
    r, p = stats.pearsonr(cam, delta)
    rho, p_s = stats.spearmanr(cam, delta)
    return float(r), float(rho)


def per_pair_topk_hit(cam: np.ndarray, delta: np.ndarray, k_fracs=(0.05, 0.10, 0.20)):
    """Hit rate when selecting top-k % of positions by CAM vs delta_pkd."""
    L = len(cam)
    out = {}
    rank_cam = np.argsort(cam)[::-1]
    rank_dlt = np.argsort(delta)[::-1]
    for f in k_fracs:
        k = max(1, int(L * f))
        hit = len(set(rank_cam[:k]).intersection(rank_dlt[:k])) / k
        out[f"hit{int(f*100)}"] = hit
    return out


def per_pair_auroc_top20(cam: np.ndarray, delta: np.ndarray, top_frac: float = 0.20):
    """AUROC with delta top-fract% positions as positive class."""
    L = len(cam)
    k = max(1, int(L * top_frac))
    y = np.zeros(L, dtype=int)
    y[np.argsort(delta)[-k:]] = 1
    if y.sum() == 0 or y.sum() == L:
        return np.nan
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, cam))


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Main loop
# ═══════════════════════════════════════════════════════════════════════════════

def assign_pkd_bucket(pkd):
    if pkd >= 6.5: return "strong"
    if pkd >= 5.5: return "moderate"
    return "weak"


def main():
    print("=" * 70)
    print("Path B: occlusion sensitivity + CAM validation")
    print("=" * 70)

    print("\n[1/5] Loading model + data ...")
    model = load_model()
    gradcam = RNACNNGradCAM(model, target_layer_name="conv3")
    F_data = load_test_data()
    pred_df = load_predictions()
    pkd_lookup = {
        (r.task_id, int(r.sample_id)): float(r.true_value)
        for r in pred_df.itertuples()
    }
    print(f"      ✓  {len(F_data)} RNAs in F_data, {len(pred_df)} pairs in CSV")

    flat = []
    for task_id in F_data:
        for sid, mol in enumerate(F_data[task_id][1]):
            flat.append((task_id, sid + 1, mol))

    print(f"\n[2/5] Computing CAM + occlusion for {len(flat)} pairs ...")
    print(f"      window radius k = {OCL_K}  (masking {2*OCL_K+1} nt per position)")
    records = []
    failed = []
    for n, (tid, sid, mol) in enumerate(flat):
        pkd = pkd_lookup.get((tid, sid))
        if pkd is None:
            failed.append((tid, sid, "no_true_pkd"))
            continue
        try:
            cam = cam_for_sample(model, gradcam, mol)
            if cam is None:
                failed.append((tid, sid, "no_activations"))
                continue
            L = len(cam)
            pkd_full, delta = run_occlusion(model, mol, k=OCL_K)
            r, rho = per_pair_pearson(cam, delta)
            hits = per_pair_topk_hit(cam, delta)
            auroc = per_pair_auroc_top20(cam, delta)
            records.append({
                "task_id": tid,
                "sample_id": sid,
                "L_actual": L,
                "true_pKd": pkd,
                "bucket": assign_pkd_bucket(pkd),
                "pkd_pred_full": pkd_full,
                "abs_mean_delta": float(np.mean(np.abs(delta))),
                "max_delta": float(delta.max()),
                "min_delta": float(delta.min()),
                "n_strong_delta": int((delta > np.percentile(delta, 80)).sum()),
                "pearson_r": r,
                "spearman_rho": rho,
                "auroc_top20": auroc,
                **hits,
                "cam_str": repr(cam.tolist()),
                "delta_str": repr(delta.tolist()),
            })
        except Exception as e:
            failed.append((tid, sid, f"{type(e).__name__}:{e}"))
        if (n + 1) % 10 == 0 or n == len(flat) - 1:
            print(f"        {n+1}/{len(flat)}  (failed {len(failed)})")

    df = pd.DataFrame(records)
    print(f"      ✓  {len(df)} pairs processed, {len(failed)} failed")

    # ── Aggregate statistics ────────────────────────────────────────────────
    print("\n[3/5] Computing aggregate statistics ...")
    cols_keep = ["pearson_r", "spearman_rho", "auroc_top20",
                 "hit5", "hit10", "hit20"]
    agg_rows = []
    for scope, sub in [("all", df)] + [
        (b, df[df["bucket"] == b]) for b in ["weak", "moderate", "strong"]
    ]:
        n = len(sub)
        row = {"scope": scope, "n": n}
        for col in cols_keep:
            vals = sub[col].dropna().values
            row[f"{col}_mean"]   = float(np.mean(vals)) if len(vals) else np.nan
            row[f"{col}_median"] = float(np.median(vals)) if len(vals) else np.nan
            row[f"{col}_std"]    = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
        # Wilcoxon signed-rank vs chance (0 for r/ρ, 0.5 for AUROC, K/L for hit rate)
        if n >= 5:
            try:
                _, p_r = stats.wilcoxon(sub["pearson_r"].dropna().values, alternative="greater")
                row["pval_pearson_gt_0"] = p_r
            except Exception:
                row["pval_pearson_gt_0"] = np.nan
            try:
                _, p_a = stats.wilcoxon(
                    (sub["auroc_top20"].dropna().values - 0.5),
                    alternative="greater",
                )
                row["pval_auroc_gt_0.5"] = p_a
            except Exception:
                row["pval_auroc_gt_0.5"] = np.nan
        agg_rows.append(row)
    agg = pd.DataFrame(agg_rows)

    # ── Save ────────────────────────────────────────────────────────────────
    print("\n[4/5] Saving outputs ...")
    df.to_csv(OUT_DIR / "rsim_occlusion_samples.csv", index=False)
    agg.to_csv(OUT_DIR / "rsim_occlusion_summary.csv", index=False)
    print(f"      ✓  rsim_occlusion_samples.csv ({len(df)} rows)")
    print(f"      ✓  rsim_occlusion_summary.csv")

    # ── Print key results ───────────────────────────────────────────────────
    print("\n[5/5] Headline metrics:")
    print(agg[["scope", "n",
              "pearson_r_mean", "pearson_r_median",
              "auroc_top20_mean", "auroc_top20_median",
              "hit10_mean", "pval_pearson_gt_0", "pval_auroc_gt_0.5"]]
          .to_string(index=False))

    # Random baselines (Hit rate ≈ K/L; depends on each sample's L)
    L_mean = df["L_actual"].mean()
    print(f"\n      Mean L_actual = {L_mean:.1f}")
    print(f"      Random hit-rate baselines: hit5≈{0.05:.2f}, hit10≈{0.10:.2f}, hit20≈{0.20:.2f}")

    # ── Plot figures ────────────────────────────────────────────────────────
    print("\n[bonus] Generating figures ...")

    # (1) 3-panel metric boxplot + histogram
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    metric_specs = [
        ("pearson_r",  "Per-pair Pearson r",  (-0.3, 1.0)),
        ("auroc_top20","Per-pair AUROC",      (0.45, 1.0)),
        ("hit10",      "Top-10% hit rate",    (0.0, 1.0)),
    ]
    bucket_color = {"weak": "#1f77b4", "moderate": "#ff7f0e", "strong": "#d62728"}
    for ax, (col, label, (lo, hi)) in zip(axes, metric_specs):
        groups, labels = [], []
        for b in ["weak", "moderate", "strong"]:
            v = df.loc[df["bucket"] == b, col].dropna().values
            groups.append(v); labels.append(f"{b}\n(n={len(v)})")
        bp = ax.boxplot(groups, labels=labels, patch_artist=True, widths=0.55,
                        medianprops=dict(color="black", linewidth=1.5),
                        showmeans=True,
                        meanprops=dict(marker="D", markerfacecolor="white",
                                       markeredgecolor="black", markersize=6))
        for patch, b in zip(bp["boxes"], ["weak", "moderate", "strong"]):
            patch.set_facecolor(bucket_color[b]); patch.set_alpha(0.6)
        ax.set_ylim(lo, hi)
        ax.set_ylabel(label, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        if col == "pearson_r":
            ax.axhline(0, color="grey", linestyle="--", alpha=0.4)
        if col == "auroc_top20":
            ax.axhline(0.5, color="grey", linestyle="--", alpha=0.4)
        if col == "hit10":
            ax.axhline(0.10, color="grey", linestyle="--", alpha=0.4,
                       label="random chance")
        # overlay per-sample points
        for j, b in enumerate(["weak", "moderate", "strong"]):
            v = df.loc[df["bucket"] == b, col].dropna().values
            ax.scatter(np.full_like(v, j + 1, dtype=float) +
                       np.random.default_rng(7).uniform(-0.10, 0.10, size=len(v)),
                       v, color=bucket_color[b], edgecolors="black",
                       linewidths=0.3, s=28, alpha=0.85, zorder=4)
        ax.set_title(label, fontsize=11)
    fig.suptitle(
        "Path B: occlusion-validated CAM metrics  (window k=3)\n"
        "Wilcoxon p-values in rsim_occlusion_summary.csv",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_oc_metrics.png", dpi=150, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_oc_metrics.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"      ✓  fig_oc_metrics.png / .svg")

    # (2) scatter CAM vs delta_pkd (all samples concatenated)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    cam_all = np.concatenate([np.array(eval(s)) for s in df["cam_str"]])
    dlt_all = np.concatenate([np.array(eval(s)) for s in df["delta_str"]])
    ax[0].scatter(cam_all, dlt_all, s=4, alpha=0.08, color="steelblue")
    ax[0].set_xlabel("Normalized CAM importance"); ax[0].set_ylabel("delta_pkd")
    ax[0].set_title(f"Pooled CAM vs delta_pkd  ({len(cam_all):,} positions)\n"
                    f"Spearman ρ={stats.spearmanr(cam_all, dlt_all).correlation:.3f}",
                    fontsize=10)
    ax[0].grid(alpha=0.3)

    # per-pair r histogram
    ax[1].hist(df["pearson_r"].dropna().values, bins=25, color="steelblue",
               edgecolor="black", alpha=0.7)
    ax[1].axvline(0, color="red", linestyle="--", alpha=0.5)
    ax[1].axvline(df["pearson_r"].median(), color="black", linestyle="-",
                  linewidth=1.5, label=f"median={df['pearson_r'].median():.3f}")
    ax[1].set_xlabel("Per-pair Pearson r"); ax[1].set_ylabel("# pairs")
    ax[1].set_title("Distribution of per-pair Pearson r", fontsize=10)
    ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_oc_scatter.png", dpi=150, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_oc_scatter.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"      ✓  fig_oc_scatter.png / .svg")

    # (3) per-bucket heatmap of mean CAM vs mean delta_pkd across 5 quintiles
    print("      ✓  fig_oc_per_bucket.png — saved inline below")
    n_bins = 5
    df2 = df.copy()
    for k in ["cam", "delta"]:
        mat = np.zeros((len(df2), n_bins), dtype=np.float32)
        for i, s in enumerate(df2[f"{k}_str"].values):
            v = np.array(eval(s))
            L = len(v)
            if L < n_bins:
                idx = np.linspace(0, L - 1, n_bins).round().astype(int)
                mat[i] = v[idx]
            else:
                edges = np.linspace(0, L, n_bins + 1).astype(int)
                mat[i] = np.array([v[edges[j]:edges[j + 1]].mean() for j in range(n_bins)])
        df2[f"{k}_q"] = mat.tolist()
    rows = []
    for b in ["weak", "moderate", "strong"]:
        sub = df2[df2["bucket"] == b]
        n = len(sub)
        for q in range(n_bins):
            cam_q = np.array([v[q] for v in sub["cam_q"]])
            dlt_q = np.array([v[q] for v in sub["delta_q"]])
            rows.append({
                "bucket": b, "q": q,
                "cam_mean": cam_q.mean(), "cam_sem": cam_q.std(ddof=1) / max(np.sqrt(n), 1),
                "dlt_mean": dlt_q.mean(), "dlt_sem": dlt_q.std(ddof=1) / max(np.sqrt(n), 1),
                "n": n,
            })
    bd = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    x = np.arange(n_bins)
    for ax, col, label in [
        (axes[0], "cam_mean", "Mean CAM (per quintile)"),
        (axes[1], "dlt_mean", "Mean delta_pkd (per quintile)"),
    ]:
        for b in ["weak", "moderate", "strong"]:
            sub = bd[bd["bucket"] == b]
            semcol = col.replace("mean", "sem")
            ax.plot(x, sub[col], "-o", color=bucket_color[b], label=b, linewidth=2)
            ax.fill_between(x, sub[col] - sub[semcol], sub[col] + sub[semcol],
                            color=bucket_color[b], alpha=0.18)
        ax.set_xticks(x); ax.set_xticklabels([f"q{i+1}" for i in x])
        ax.set_xlabel("RNA positional quintile"); ax.set_ylabel(label)
        ax.grid(alpha=0.3); ax.legend()
    fig.suptitle("Path B: CAM (model explanation) vs delta_pkd (causal occlusion ground truth)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_oc_per_bucket.png", dpi=150, bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_oc_per_bucket.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"      ✓  fig_oc_per_bucket.png / .svg")

    print("\n" + "=" * 70)
    print("✓ Path B done. Outputs in:", OUT_DIR)
    print("=" * 70)


if __name__ == "__main__":
    main()
