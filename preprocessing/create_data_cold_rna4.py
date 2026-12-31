#!/usr/bin/env python3
"""
AdaMBind-RNA: 为新划分准备数据
  Train: cold_rna{1,2,3,5} 中 support >= 4 的 tasks
  Val/Test: cold_rna{4} 中 support >= 4 的 tasks
"""
import sys, os
import numpy as np
import pandas as pd
import random
import pickle
import torch
import warnings
warnings.filterwarnings('ignore')

from rdkit import Chem
import networkx as nx

ROOT   = '.'
DATA_R = './data/raw/blind_test'
OUT_R  = os.path.join(ROOT, 'runs', 'preprocessing', 'cold_rna4')
os.makedirs(OUT_R, exist_ok=True)

RNA_VOC   = "AUGC"
RNA_DICT  = {v: (i + 1) for i, v in enumerate(RNA_VOC)}
RNA_DICT['T'] = 2
MAX_RNA_LEN = 1000

def rna_onehot(rna_seq):
    x = np.zeros((MAX_RNA_LEN, 5), dtype=np.float32)
    for i, ch in enumerate(rna_seq.upper()[:MAX_RNA_LEN]):
        x[i, RNA_DICT.get(ch, 0)] = 1.0
    return x[:, 1:].T.astype(np.float32)

def rna_seq_encode(rna_seq):
    x = np.zeros(MAX_RNA_LEN, dtype=np.float32)
    for i, ch in enumerate(rna_seq.upper()[:MAX_RNA_LEN]):
        x[i] = RNA_DICT.get(ch, 0)
    return x

def atom_features(atom):
    return np.array(
        one_of_k_encoding_unk(atom.GetSymbol(), [
            'C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na',
            'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb',
            'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H',
            'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr',
            'Cr', 'Pt', 'Hg', 'Pb', 'Unknown'
        ]) +
        one_of_k_encoding(atom.GetDegree(), [0,1,2,3,4,5,6,7,8,9,10]) +
        one_of_k_encoding_unk(atom.GetTotalNumHs(), [0,1,2,3,4,5,6,7,8,9,10]) +
        one_of_k_encoding_unk(atom.GetImplicitValence(), [0,1,2,3,4,5,6,7,8,9,10]) +
        [atom.GetIsAromatic()]
    )

def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception(f"input {x} not in allowable set")
    return list(map(lambda s: x == s, allowable_set))

def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))

def smile_to_graph(smile):
    try:
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            return None
        c_size = mol.GetNumAtoms()
        features = []
        for atom in mol.GetAtoms():
            feature = atom_features(atom)
            feat_sum = sum(feature)
            features.append(feature / feat_sum if feat_sum > 0 else feature)
        edges = []
        for bond in mol.GetBonds():
            edges.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
        g = nx.Graph(edges).to_directed()
        edge_index = [[e1, e2] for e1, e2 in g.edges]
        return c_size, features, edge_index
    except Exception:
        return None

from torch_geometric import data as DATA

def build_pyg_data(smiles, rna_seq, pKd):
    g = smile_to_graph(smiles)
    if g is None:
        return None
    c_size, features, edge_index = g
    enc_seq    = rna_seq_encode(rna_seq)
    onehot_seq = rna_onehot(rna_seq)
    data = DATA.Data(
        x=torch.Tensor(features),
        edge_index=torch.LongTensor(edge_index).transpose(1, 0),
        y=torch.FloatTensor([float(pKd)]),
        batch=torch.zeros(c_size, dtype=torch.long),
    )
    data.target     = torch.LongTensor(enc_seq)
    data.rna_onehot  = torch.from_numpy(onehot_seq).float()
    data.__setitem__('c_size', torch.LongTensor([c_size]))
    return data

SPLIT_SEED = 42

# ── Load all 5 CSVs ────────────────────────────────────────────────
all_dfs = {}
for i in range(1, 6):
    path = os.path.join(DATA_R, f'cold_rna{i}.csv')
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    print(f"cold_rna{i}: {len(df)} rows, {df['Target_RNA_ID'].nunique()} RNA targets")
    all_dfs[i] = df

# ── Build tasks for each split ─────────────────────────────────────
def build_tasks_from_df(df, split_name, split_seed=42):
    F_data = {}
    skipped = 0
    for rna_id, grp in df.groupby('Target_RNA_ID'):
        grp = grp.copy().sample(frac=1.0, random_state=split_seed).reset_index(drop=True)
        n = len(grp)
        half = n // 2
        if half < 4:       # n < 8 → support < 4 after 50/50 split
            skipped += 1
            continue

        support_df = grp.iloc[:half]
        query_df   = grp.iloc[half:]

        rna_seq = str(grp['Target_RNA_sequence'].iloc[0])

        support_data, query_data = [], []
        sup_fail = que_fail = 0
        for _, r in support_df.iterrows():
            data = build_pyg_data(r['SMILES'], rna_seq, r['pKd'])
            if data is not None:
                support_data.append(data)
            else:
                sup_fail += 1
        for _, r in query_df.iterrows():
            data = build_pyg_data(r['SMILES'], rna_seq, r['pKd'])
            if data is not None:
                query_data.append(data)
            else:
                que_fail += 1

        if sup_fail or que_fail:
            print(f"  ! [{split_name}] {rna_id}: SMILES parse failed — {sup_fail} support, {que_fail} query dropped")

        if len(support_data) < 4 or not query_data:
            skipped += 1
            continue

        F_data[rna_id] = (support_data, query_data)

    print(f"  [{split_name}] {len(F_data)} tasks built, {skipped} skipped")
    return F_data

# Build from each cold_rna
print("\n[Build per-cold datasets]")
F_per = {}
for i in range(1, 6):
    F_per[i] = build_tasks_from_df(all_dfs[i], f'cold{i}', SPLIT_SEED)

# ── Determine train / val-test tasks ───────────────────────────────
# Val/Test: tasks that appear in cold_rna4 AND have support >= 4 in cold_rna4
val_test_task_ids = set(F_per[4].keys())
print(f"\ncold_rna4 tasks with support >= 4: {len(val_test_task_ids)}")

# Train: all other tasks from cold_rna{1,2,3,5} with support >= 4
# (excluding any that overlap with val_test tasks)
train_task_ids = set()
for i in [1, 2, 3, 5]:
    train_task_ids.update(F_per[i].keys())
train_task_ids -= val_test_task_ids
print(f"Train tasks (cold 1,2,3,5 excluding cold4): {len(train_task_ids)}")

# ── Build F_data for combined pickle ────────────────────────────────
F_data_all = {}
for tid in val_test_task_ids:
    F_data_all[tid] = F_per[4][tid]
for tid in train_task_ids:
    # Use the first available split that has this task
    for i in [1, 2, 3, 5]:
        if tid in F_per[i]:
            F_data_all[tid] = F_per[i][tid]
            break

print(f"\nTotal tasks in pickle: {len(F_data_all)}")

# ── Save PyG pickle ────────────────────────────────────────────────
pkl_path = os.path.join(OUT_R, 'cold_rna4_tasks.pkl')
with open(pkl_path, 'wb') as f:
    pickle.dump(F_data_all, f)
print(f"Saved: {pkl_path}")

# ── Save task lists ─────────────────────────────────────────────────
def save_task_list(task_ids, path):
    with open(path, 'w') as f:
        f.write('\n'.join(sorted(task_ids)))
    print(f"Saved: {path} ({len(task_ids)} tasks)")

save_task_list(sorted(train_task_ids), os.path.join(OUT_R, 'cold_rna4_train_tasks.txt'))
save_task_list(sorted(val_test_task_ids), os.path.join(OUT_R, 'cold_rna4_test_tasks.txt'))

# ── Task detail CSV ─────────────────────────────────────────────────
rows = []
for task_id, (sup, que) in F_data_all.items():
    split = 'val_test' if task_id in val_test_task_ids else 'train'
    for data in sup:
        rows.append({'target_rna_id': task_id, 'split': split,
                     'set_type': 'support', 'pKd': data.y.item(),
                     'n_support': len(sup), 'n_query': len(que)})
    for data in que:
        rows.append({'target_rna_id': task_id, 'split': split,
                     'set_type': 'query', 'pKd': data.y.item(),
                     'n_support': len(sup), 'n_query': len(que)})

detail_df = pd.DataFrame(rows)
detail_df.to_csv(os.path.join(OUT_R, 'cold_rna4_samples.csv'), index=False)
print(f"Saved: {OUT_R}/cold_rna4_samples.csv")

# ── Per-task support stats ──────────────────────────────────────────
print(f"\n{'='*60}")
print("Dataset Statistics (cold1235→train, cold4→val_test):")
n_train_tasks = len(train_task_ids)
n_val_test_tasks = len(val_test_task_ids)
n_train_sup = sum(len(F_data_all[t][0]) for t in train_task_ids)
n_train_que = sum(len(F_data_all[t][1]) for t in train_task_ids)
n_vt_sup    = sum(len(F_data_all[t][0]) for t in val_test_task_ids)
n_vt_que    = sum(len(F_data_all[t][1]) for t in val_test_task_ids)
print(f"  Train:  {n_train_tasks} tasks | {n_train_sup} support + {n_train_que} query")
print(f"  Val/Test: {n_val_test_tasks} tasks | {n_vt_sup} support + {n_vt_que} query")
print(f"{'='*60}")

# Support distribution
print("\nTrain task support distribution:")
sup_counts = sorted([len(F_data_all[t][0]) for t in train_task_ids])
print(f"  min={min(sup_counts)}, max={max(sup_counts)}, "
      f"mean={np.mean(sup_counts):.1f}, median={np.median(sup_counts):.0f}")

print("\nVal/Test task support distribution:")
vt_sup_counts = sorted([len(F_data_all[t][0]) for t in val_test_task_ids])
print(f"  min={min(vt_sup_counts)}, max={max(vt_sup_counts)}, "
      f"mean={np.mean(vt_sup_counts):.1f}, median={np.median(vt_sup_counts):.0f}")

print("\nDone!")
