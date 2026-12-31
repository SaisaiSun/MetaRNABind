#!/usr/bin/env python3
"""Generate importance stats for test set (step5 checkpoint) with MAML adaptation."""
import sys, os, random
import numpy as np
import warnings; warnings.filterwarnings('ignore')
import torch
import torch.nn as nn
import pandas as pd
from utils.load_tasks import load_tasks
import json

sys.path.insert(0, '.')
from model.gat_gcn_rna import GAT_GCN_RNA
from torch_geometric.loader import DataLoader

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── Config ───────────────────────────────────────────────────────────────────
CKPT_PATH = 'weights/rsim.pt'
DATA_DIR   = './data/processed/rsim'
SPLIT      = 'rsim_test_tasks'
SAVE_DIR   = 'runs/saliency'
os.makedirs(SAVE_DIR, exist_ok=True)

# Atom feature blocks (total 78 dims)
N_FEATURES = 78
ELEM_DIM   = 44   # cols 0..43 : element symbol one-hot
# cols 44..77 are structural: degree(11) + #H(11) + implicit valence(11) + aromatic(1)

with open('reference/rsim/rsim_metrics.json') as f:
    m = json.load(f)
REG_LR     = m['reg_lr']
META_LR    = m['meta_lr']
UPDATE_STEP = m['test_step']

print(f"reg_lr={REG_LR}, meta_lr={META_LR}, test_step={UPDATE_STEP}")

def set_seed(seed=168):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
set_seed()

# ── Load checkpoint ──────────────────────────────────────────────────────────
print("Loading checkpoint...")
ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=True)
net = GAT_GCN_RNA().to(device)
net.load_state_dict(ckpt, strict=True)
net.eval()
print("Checkpoint loaded.")

# ── Load data ────────────────────────────────────────────────────────────────
print(f"Loading {SPLIT}...")
with open(os.path.join(DATA_DIR, f'{SPLIT}.npz'), 'rb') as f:
    F_data = load_tasks(f)
print(f"Tasks: {len(F_data)}")

# ── MAML adaptation per task ──────────────────────────────────────────────────
def maml_adapt(net, support_data, query_data, reg_lr, n_steps, device):
    """Inner-loop fine-tuning, returns adapted model."""
    net_local = GAT_GCN_RNA().to(device)
    sd = net.state_dict()
    filtered = {k: v for k, v in sd.items() if k in net_local.state_dict()}
    net_local.load_state_dict(filtered, strict=True)
    opt = torch.optim.Adam(net_local.parameters(), lr=reg_lr)
    loss_fn = nn.MSELoss()

    s_loader = DataLoader(support_data, batch_size=2, shuffle=True)
    for _ in range(n_steps):
        net_local.train()
        for batch in s_loader:
            batch = batch.to(device)
            opt.zero_grad()
            out = net_local(batch)
            loss = loss_fn(out, batch.y.view(-1, 1).float().to(device))
            loss.backward()
            opt.step()
    return net_local

# ── Attention extractor ──────────────────────────────────────────────────────
class GATAttentionExtractor:
    def __init__(self, model):
        self.model = model
        self.attn_weights = None

    def extract(self, data, n_edges):
        alpha = self.model._alpha
        if alpha is None:
            self.attn_weights = None
            return
        alpha_mean = alpha.mean(dim=1).cpu().numpy()  # (E_selfloop,)
        n_nodes = data.x.shape[0]
        if len(alpha_mean) >= n_edges + n_nodes:
            alpha_mean = alpha_mean[:n_edges]
        elif len(alpha_mean) > n_edges:
            alpha_mean = alpha_mean[:n_edges]
        self.attn_weights = alpha_mean
        self.model._alpha = None

    def reset(self):
        self.attn_weights = None

# ── Gradient Saliency ────────────────────────────────────────────────────────
class GradientSaliency:
    def __init__(self, model):
        self.model = model

    def compute(self, data):
        self.model.zero_grad()
        data = data.to(next(self.model.parameters()).device)
        data.x.requires_grad_(True)
        out = self.model(data)
        scalar = out[0, 0]
        scalar.backward(retain_graph=True)
        grad = data.x.grad
        atom_saliency = grad.abs()
        node_imp = atom_saliency.max(dim=1)[0].detach().cpu().numpy()
        feat_imp = atom_saliency.detach().cpu().numpy()
        return node_imp, feat_imp

# ── Extract importance for all test molecules ─────────────────────────────────
gat_ext = GATAttentionExtractor(net)
grad_sal = GradientSaliency(net)

rows = []
for task_id, fdata in F_data.items():
    support, query = fdata[0], fdata[1]
    print(f"  Processing {task_id}: {len(support)} sup + {len(query)} qry ...", flush=True)

    # MAML adaptation
    net_adapted = maml_adapt(net, support, query, REG_LR, UPDATE_STEP, device)
    net_adapted.eval()

    # Update extractors with adapted model
    gat_ext.model = net_adapted
    grad_sal.model = net_adapted

    for mol_idx, data in enumerate(support + query):
        data = data.to(device)
        n_atoms = data.x.shape[0]
        n_edges = data.edge_index.shape[1]
        true_pKd = data.y.item() if hasattr(data.y, 'item') else float(data.y[0])
        set_type = 'support' if mol_idx < len(support) else 'query'

        # Attention
        gat_ext.reset()
        with torch.no_grad():
            pred = net_adapted(data).item()
        gat_ext.extract(data, n_edges)
        attn_np = gat_ext.attn_weights

        # Gradient saliency
        node_imp, feat_imp = grad_sal.compute(data)

        # Bond importance (attention aggregation per node)
        if attn_np is not None and len(attn_np) >= n_edges:
            ei = data.edge_index.cpu().numpy()
            bond_imp_norm = attn_np[:n_edges].copy()
            bond_imp_norm /= (bond_imp_norm.max() + 1e-9)
            node_bond_imp = np.zeros(n_atoms)
            deg = np.bincount(ei[0], minlength=n_atoms)
            deg = np.maximum(deg, 1)
            for e in range(n_edges):
                node_bond_imp[ei[0, e]] += bond_imp_norm[e]
                node_bond_imp[ei[1, e]] += bond_imp_norm[e]
            node_bond_imp /= (2.0 * deg)
            node_bond_imp /= (node_bond_imp.max() + 1e-9)
        else:
            node_bond_imp = None

        # ── Element vs. structural saliency blocks ───────────────────────
        # Atom feature layout (78 dims total):
        #   cols  0..43  element symbol one-hot          (44 dims)  -> ELEMENT block
        #   cols 44..54  degree one-hot                  (11 dims)
        #   cols 55..65  total num H one-hot             (11 dims)
        #   cols 66..76  implicit valence one-hot        (11 dims)
        #   col  77      is-aromatic flag                ( 1 dim)
        #   cols 44..77  -> STRUCTURAL block (34 dims)
        elem_saliency   = feat_imp[:, :ELEM_DIM].max(axis=1)
        struct_saliency = feat_imp[:, ELEM_DIM:].max(axis=1)

        row = {
            'task_id': task_id,
            'mol_idx': mol_idx,
            'set_type': set_type,
            'n_atoms': n_atoms,
            'n_edges': n_edges,
            'true_pKd': true_pKd,
            'pred_pKd': pred,
            'error': pred - true_pKd,
            'abs_error': abs(pred - true_pKd),
            # GAT attention
            'attn_mean': float(attn_np.mean()) if attn_np is not None else np.nan,
            'attn_std': float(attn_np.std()) if attn_np is not None else np.nan,
            'attn_entropy': float(-(attn_np * np.log(attn_np + 1e-9)).sum() / n_edges) if attn_np is not None else np.nan,
            'attn_max': float(attn_np.max()) if attn_np is not None else np.nan,
            # Gradient saliency
            'grad_mean': float(node_imp.mean()),
            'grad_std': float(node_imp.std()),
            'grad_max': float(node_imp.max()),
            'grad_sum': float(node_imp.sum()),
            'grad_norm_mean': float(node_imp.mean() / (node_imp.max() + 1e-9)),
            # Bond importance
            'bond_imp_mean': float(node_bond_imp.mean()) if node_bond_imp is not None else np.nan,
            'bond_imp_max': float(node_bond_imp.max()) if node_bond_imp is not None else np.nan,
            # Element-group saliency (44-dim element one-hot block) + structural block
            'elem_saliency_mean': float(elem_saliency.mean()),
            'elem_saliency_norm_mean': float(elem_saliency.mean() / (elem_saliency.max() + 1e-9)),
            'elem_mean': float(elem_saliency.mean()),
            # Direct structural saliency: max over cols 44..77
            'struct_mean': float(struct_saliency.mean()),
            # Relative share of structural saliency, ~[0, 1]
            'struct_share': float(struct_saliency.mean() / (elem_saliency.mean() + struct_saliency.mean() + 1e-12)),
            # Legacy "gap" definition (grad_mean - elem_mean), kept for comparison only
            'struct_excess': float(node_imp.mean() - elem_saliency.mean()),
            # Store arrays for atom-level
            '_node_imp': node_imp,
            '_elem_saliency': elem_saliency,
            '_struct_saliency': struct_saliency,
        }
        rows.append(row)

df = pd.DataFrame(rows)
print(f"\nTotal rows: {len(df)}")
print(f"Columns: {[c for c in df.columns if not c.startswith('_')]}")

# Save
out = os.path.join(SAVE_DIR, 'rsim_saliency_vectors.csv')
df.to_csv(out, index=False)
print(f"Saved: {out}")

# Also save just the summary stats
stats_cols = ['task_id','mol_idx','set_type','n_atoms','n_edges','true_pKd','pred_pKd',
              'error','abs_error','attn_mean','attn_std','attn_entropy','attn_max',
              'grad_mean','grad_std','grad_max','grad_sum','grad_norm_mean',
              'bond_imp_mean','bond_imp_max','elem_saliency_mean','elem_saliency_norm_mean',
              'elem_mean','struct_mean','struct_share','struct_excess']
df[stats_cols].to_csv(os.path.join(SAVE_DIR, 'rsim_saliency_stats.csv'), index=False)
print(f"Saved: rsim_saliency_stats.csv")

print(f"\nAbs error summary:")
print(df['abs_error'].describe())
