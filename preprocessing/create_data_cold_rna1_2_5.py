#!/usr/bin/env python3
"""Build the shared RNA task pool used by cold_rna1, cold_rna2 and cold_rna5.

This preprocessing run uses RNA folds 2, 3 and 4 for training, fold 1 for
validation and fold 5 for testing. The packaged training commands use the
individual fold lists in data/processed/cold_rna/.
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
OUT_R  = os.path.join(ROOT, 'runs', 'preprocessing', 'cold_rna1_2_5')
os.makedirs(OUT_R, exist_ok=True)

# ── RNA one-hot ─────────────────────────────────────────────────────
RNA_VOC   = "AUGC"
RNA_DICT  = {v: (i + 1) for i, v in enumerate(RNA_VOC)}
RNA_DICT['T'] = 2
MAX_RNA_LEN = 1000

def rna_onehot(rna_seq):
    x = np.zeros((MAX_RNA_LEN, 5), dtype=np.float32)
    for i, ch in enumerate(rna_seq.upper()[:MAX_RNA_LEN]):
        x[i, RNA_DICT.get(ch, 0)] = 1.0
    return x[:, 1:].T.astype(np.float32)   # (4, MAX_RNA_LEN)

def rna_seq_encode(rna_seq):
    x = np.zeros(MAX_RNA_LEN, dtype=np.float32)
    for i, ch in enumerate(rna_seq.upper()[:MAX_RNA_LEN]):
        x[i] = RNA_DICT.get(ch, 0)
    return x

# ── Molecule graph ─────────────────────────────────────────────────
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

# ── PyG Data builder ──────────────────────────────────────────────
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

# ── Build tasks from a single combined DataFrame ──────────────────
def build_tasks_from_df(df, split_name, split_seed=42):
    """返回 dict: task_id → (support_data_list, query_data_list)"""
    F_data = {}
    skipped = 0
    for rna_id, grp in df.groupby('Target_RNA_ID'):
        grp = grp.copy().sample(frac=1.0, random_state=split_seed).reset_index(drop=True)
        n = len(grp)
        half = n // 2
        if n < 4:   # 至少需要 4 个样本（support 2 + query 2）
            skipped += 1
            continue

        support_df = grp.iloc[:half]
        query_df   = grp.iloc[half:]

        rna_seq = str(support_df['Target_RNA_sequence'].iloc[0])

        support_data, query_data = [], []
        for _, r in support_df.iterrows():
            data = build_pyg_data(r['SMILES'], rna_seq, r['pKd'])
            if data is not None:
                support_data.append(data)
        for _, r in query_df.iterrows():
            data = build_pyg_data(r['SMILES'], rna_seq, r['pKd'])
            if data is not None:
                query_data.append(data)

        if not support_data or not query_data:
            skipped += 1
            continue

        F_data[rna_id] = (support_data, query_data)

    print(f"  [{split_name}] {len(F_data)} tasks built, {skipped} skipped")
    return F_data

# ── Main ───────────────────────────────────────────────────────────
print("=" * 60)
print("AdaMBind-RNA: 转换 cold_rna 数据集 (3/1/1 Split)")
print("  Train: cold_rna2 + 3 + 4")
print("  Val:   cold_rna1")
print("  Test:  cold_rna5")
print("=" * 60)

SPLIT_SEED = 42   # support/query 划分种子（固定，与 blind 对齐）

# 加载所有 5 个 CSV
all_dfs = {}
for i in range(1, 6):
    path = os.path.join(DATA_R, f'cold_rna{i}.csv')
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    print(f"\ncold_rna{i}: {len(df)} rows, {df['Target_RNA_ID'].nunique()} RNA targets")
    all_dfs[i] = df

# ── Build train tasks (cold_rna2+3+4) ─────────────────────────────
print("\n[Step 1] Build Train Tasks (cold_rna2+3+4)...")
train_df = pd.concat([all_dfs[2], all_dfs[3], all_dfs[4]], ignore_index=True)
F_data_train = build_tasks_from_df(train_df, 'train', SPLIT_SEED)

# ── Build val tasks (cold_rna1) ───────────────────────────────────
print("\n[Step 2] Build Val Tasks (cold_rna1)...")
F_data_val = build_tasks_from_df(all_dfs[1], 'val', SPLIT_SEED)

# ── Build test tasks (cold_rna5) ─────────────────────────────────
print("\n[Step 3] Build Test Tasks (cold_rna5)...")
F_data_test = build_tasks_from_df(all_dfs[5], 'test', SPLIT_SEED)

# ── Merge and save PyG pickle ──────────────────────────────────────
print("\n[Step 4] Save PyG pickle ...")
F_data_all = {}
F_data_all.update(F_data_train)
F_data_all.update(F_data_val)
F_data_all.update(F_data_test)
print(f"  Total tasks: {len(F_data_all)}")

pkl_path = os.path.join(OUT_R, 'cold_rna1_2_5_tasks.pkl')
with open(pkl_path, 'wb') as f:
    pickle.dump(F_data_all, f)
print(f"  Saved: {pkl_path}")

# ── Save task lists ───────────────────────────────────────────────
def save_task_list(task_ids, path):
    with open(path, 'w') as f:
        f.write('\n'.join(sorted(task_ids)))
    print(f"  Saved: {path} ({len(task_ids)} tasks)")

train_list_path = os.path.join(OUT_R, 'cold_rna5_train_tasks.txt')
val_list_path   = os.path.join(OUT_R, 'cold_rna5_val_tasks.txt')
test_list_path  = os.path.join(OUT_R, 'cold_rna5_test_tasks.txt')

save_task_list(list(F_data_train.keys()), train_list_path)
save_task_list(list(F_data_val.keys()),   val_list_path)
save_task_list(list(F_data_test.keys()),  test_list_path)

# ── Save task detail CSV ───────────────────────────────────────────
print("\n[Step 5] Save task detail CSV ...")
rows = []
for task_id, (sup, que) in list(F_data_train.items()) + list(F_data_val.items()) + list(F_data_test.items()):
    split = 'train' if task_id in F_data_train else ('val' if task_id in F_data_val else 'test')
    for data in sup:
        rows.append({'target_rna_id': task_id, 'split': split,
                     'set_type': 'support', 'pKd': data.y.item(),
                     'n_support': len(sup), 'n_query': len(que)})
    for data in que:
        rows.append({'target_rna_id': task_id, 'split': split,
                     'set_type': 'query', 'pKd': data.y.item(),
                     'n_support': len(sup), 'n_query': len(que)})

detail_df = pd.DataFrame(rows)
detail_path = os.path.join(OUT_R, 'cold_rna1_2_5_samples.csv')
detail_df.to_csv(detail_path, index=False)
print(f"  Saved: {detail_path}")

# ── Statistics ────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("Dataset Statistics:")
for name, fd in [('Train', F_data_train), ('Val', F_data_val), ('Test', F_data_test)]:
    n_tasks = len(fd)
    n_sup = sum(len(fd[t][0]) for t in fd)
    n_que = sum(len(fd[t][1]) for t in fd)
    print(f"  {name}: {n_tasks} tasks | {n_sup} support + {n_que} query samples")
print(f"{'='*60}")
print("\nDone!")
