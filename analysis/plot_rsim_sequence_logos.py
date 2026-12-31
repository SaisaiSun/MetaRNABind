#!/usr/bin/env python3
"""
Path B — RNA sequence letter-size visualization
==============================================

For each RSIMA task we pick the query sample with the highest per-pair
Pearson r, then render the RNA sequence with letter heights proportional to
per-position CAM or ΔpKd.  CAM and ΔpKd for the SAME target are placed on
adjacent rows (CAM above, ΔpKd below) for direct comparison.

Inputs
------
- rsim_occlusion_samples.csv  : per-sample CAM & delta_pkd vectors + per-pair metrics
- rsim_test_tasks.npz : raw PyG Data, contains rna_onehot to recover sequence

Outputs (in same dir)
---------------------
- fig567_cam_delta_letter_size.png / .svg
- letter_size_viz_summary.csv : which sample was chosen per task

This script does NOT touch the model — it only reads the CSV and NPZ archive.
"""

from utils.load_tasks import load_tasks
from pathlib import Path

import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.textpath import TextPath
from matplotlib.patches import PathPatch
from matplotlib.font_manager import FontProperties

# ── Paths ────────────────────────────────────────────────────────────────────
OUT      = Path("runs/figures/occlusion")
OUT.mkdir(parents=True, exist_ok=True)
CSV_PATH = Path("reference/occlusion/rsim_occlusion_samples.csv")
PKL_PATH = Path("./data/processed/rsim/rsim_test_tasks.npz")

# ── Load ─────────────────────────────────────────────────────────────────────
df = pd.read_csv(CSV_PATH)
with open(PKL_PATH, "rb") as f:
    F_data = load_tasks(f)

# ── 1. Pick top-r sample per task ─────────────────────────────────────────────
top_per_task = (
    df.sort_values("pearson_r", ascending=False)
      .groupby("task_id", as_index=False)
      .first()
      .sort_values("task_id")
      .reset_index(drop=True)
)
print("Selected samples (top-r per task):")
print(top_per_task[["task_id", "sample_id", "L_actual", "pearson_r", "true_pKd", "bucket"]].to_string(index=False))

top_per_task.to_csv(OUT / "letter_size_viz_summary.csv", index=False)

# ── 2. Recover RNA sequences ─────────────────────────────────────────────────
CHANNEL_TO_BASE = {0: "A", 1: "U", 2: "G", 3: "C"}

# Flat UI palette
BASE_COLOR = {
    "A": "#A8D5BA",
    "U": "#F4A460",
    "G": "#87CEEB",
    "C": "#DDA0DD",
}


def recover_sequence(task: str, sample_id: int, L_actual: int) -> str:
    """Sample_id is 1-indexed; query list is 0-indexed."""
    q = F_data[task][1][sample_id - 1]
    oh = q.rna_onehot.numpy()
    idx = oh.argmax(axis=0)[:L_actual]
    return "".join(CHANNEL_TO_BASE[int(c)] for c in idx)


for _, row in top_per_task.iterrows():
    seq = recover_sequence(row["task_id"], int(row["sample_id"]), int(row["L_actual"]))
    assert len(seq) == int(row["L_actual"]), (
        f"{row['task_id']}/{row['sample_id']}: seq len {len(seq)} != L_actual {row['L_actual']}"
    )
    print(f"  {row['task_id']} (sid={row['sample_id']}): L={len(seq)}  "
          f"seq[:30]={seq[:30]}{'...' if len(seq) > 30 else ''}")

# ── 3. Plot parameters ────────────────────────────────────────────────────────
FP        = FontProperties(family="monospace", weight="bold")
W_LETTER  = 0.82    # fixed width of each letter patch (axes units); touching, no gap
H_MIN     = 0.02    # height when value == 0
H_MAX     = 0.55    # height when value == 1
LABEL_X   = -0.018

CAM_Y   = 0.63
DELTA_Y = 0.31


def letter_patch(x, y, char, height, color):
    """Render a single letter as a PathPatch with fixed width, variable height."""
    tp = TextPath((0, 0), char, size=1.0, prop=FP)
    xs, ys = tp.vertices[:, 0], tp.vertices[:, 1]
    w0, h0 = xs.max() - xs.min(), ys.max() - ys.min()

    # Scale to fixed width, then height independently
    sx = W_LETTER / w0
    sy = height / h0
    cx = (xs.max() + xs.min()) / 2
    cy = (ys.max() + ys.min()) / 2
    verts = np.vstack([xs, ys])
    verts[0] = verts[0] * sx + (x - cx * sx)
    verts[1] = verts[1] * sy + (y - cy * sy)

    from matplotlib.path import Path
    patch_path = Path(verts.T, tp.codes)
    return PathPatch(patch_path, facecolor=color, edgecolor="none")


def draw_one_row(ax, seq, scaled_values, *, y_center,
                 show_label=False, task_id="", sample_id=0, pearson_r=0.0):
    """Coloured nucleotide letters; height encodes scaled_values."""
    xs = np.arange(1, len(seq) + 1)
    heights = H_MIN + (H_MAX - H_MIN) * np.asarray(scaled_values, dtype=float)

    for x, base, h in zip(xs, seq, heights):
        patch = letter_patch(x, y_center, base, h, BASE_COLOR[base])
        ax.add_patch(patch)

    if show_label:
        ax.text(LABEL_X, y_center + 0.22,
                f"{task_id}",
                transform=ax.transAxes,
                ha="right", va="center",
                fontsize=9, fontweight="bold", color="#222")
        ax.text(LABEL_X, y_center + 0.04,
                f"CAM",
                transform=ax.transAxes,
                ha="right", va="center",
                fontsize=7, fontweight="bold", color="#444")
        ax.text(LABEL_X, y_center - 0.15,
                f"\u0394pKd = {pearson_r:+.2f}",
                transform=ax.transAxes,
                ha="right", va="center",
                fontsize=7, fontweight="bold", color="#444")


# ── 4. Build individual figures per task ─────────────────────────────────────
saved = []

for _, row in top_per_task.iterrows():
    task_id  = row["task_id"]
    sample_id = int(row["sample_id"])
    seq = recover_sequence(task_id, sample_id, int(row["L_actual"]))
    L   = len(seq)

    fig_w = max(5.0, L * 0.22)
    fig, ax = plt.subplots(figsize=(fig_w, 1.45))
    ax.set_yticks([])
    ax.set_xticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.patch.set_visible(False)

    ax.set_xlim(-0.5, L + 0.5)
    ax.set_ylim(DELTA_Y - H_MAX / 2 - 0.06, CAM_Y + H_MAX / 2 + 0.06)

    # ── CAM row ─────────────────────────────────────────────────────────────
    cam_v   = np.array(ast.literal_eval(row["cam_str"]), dtype=float)
    vmax_c  = float(np.percentile(cam_v, 99)) if cam_v.max() > 0 else 1.0
    scaled_c = np.clip(Normalize(vmin=float(cam_v.min()), vmax=vmax_c)(cam_v), 0, 1)
    draw_one_row(
        ax, seq, scaled_c,
        y_center=CAM_Y,
        show_label=True,
        task_id=task_id, sample_id=sample_id, pearson_r=row["pearson_r"],
    )

    # ── ΔpKd row ─────────────────────────────────────────────────────────────
    delta_v  = np.array(ast.literal_eval(row["delta_str"]), dtype=float)
    vmax_d   = float(np.percentile(delta_v, 99)) if delta_v.max() > 0 else 1.0
    scaled_d  = np.clip(Normalize(vmin=float(delta_v.min()), vmax=vmax_d)(delta_v), 0, 1)
    draw_one_row(ax, seq, scaled_d, y_center=DELTA_Y)

    # Row separator line
    ax.axhline((CAM_Y + DELTA_Y) / 2, xmin=0.0, xmax=1.0,
               color="#bbb", linewidth=0.4, zorder=0)

    fig.subplots_adjust(left=0.05, right=0.98, top=0.92, bottom=0.08)

    fname_base = f"letter_size_{task_id}_sid{sample_id}"
    fig.savefig(OUT / f"{fname_base}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / f"{fname_base}.svg", bbox_inches="tight")
    plt.close(fig)
    saved.append(fname_base)
    print(f"  {task_id} (sid={sample_id}): L={L}  → {fname_base}.png/.svg")
