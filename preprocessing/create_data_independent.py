"""Independent 10-support split extracted from create_data_rna_noTarget19_indtest_v2.py."""
import sys, os, pickle, json, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import random
from rdkit import Chem
import networkx as nx
import torch
from torch_geometric import data as DATA

# ============================================================
# 配置
# ============================================================
ROOT = '.'
IND_DATA_PATH = 'data/raw/independent.csv'
OUT_DIR = 'runs/preprocessing/independent'
os.makedirs(OUT_DIR, exist_ok=True)

SUPPORT_SIZE  = 10          # ← 改动1：从 5 改为 10
RANDOM_SEED   = 168

# ============================================================
# 1. 分子图特征
# ============================================================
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
        raise Exception(f"input {x} not in allowable set {allowable_set}")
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
    except:
        return None

# ============================================================
# 2. RNA 序列编码
# ============================================================
RNA_VOC     = "AUGC"
RNA_DICT    = {v: (i + 1) for i, v in enumerate(RNA_VOC)}
RNA_DICT['T'] = 2
MAX_RNA_LEN = 1000

def rna_seq_encode(rna_seq):
    x = np.zeros(MAX_RNA_LEN, dtype=np.float32)
    for i, ch in enumerate(rna_seq.upper()[:MAX_RNA_LEN]):
        x[i] = RNA_DICT.get(ch, 0)
    return x

def rna_onehot(rna_seq):
    x = np.zeros((MAX_RNA_LEN, 5), dtype=np.float32)
    for i, ch in enumerate(rna_seq.upper()[:MAX_RNA_LEN]):
        x[i, RNA_DICT.get(ch, 0)] = 1.0
    return x[:, 1:].T.astype(np.float32)

# ============================================================
# 3. PyG Data 构建
# ============================================================
def make_pyG_data(smi, rna_seq_str, pKd_val, smile_graph):
    c_size, features, edge_index = smile_graph[smi]
    enc_seq    = rna_seq_encode(rna_seq_str)
    onehot_seq = rna_onehot(rna_seq_str)
    GCNData = DATA.Data(
        x=torch.Tensor(features),
        edge_index=torch.LongTensor(edge_index).transpose(1, 0),
        y=torch.FloatTensor([float(pKd_val)]),
        batch=torch.zeros(c_size, dtype=torch.long),
    )
    GCNData.target    = torch.LongTensor(enc_seq)
    GCNData.rna_onehot = torch.from_numpy(onehot_seq).float()
    GCNData.__setitem__('c_size', torch.LongTensor([c_size]))
    return GCNData

# ============================================================
# 4. 分层采样函数（核心改进）
# ============================================================
def stratified_sample(df, n_bins, seed=168):
    """
    按 pKd 分位数进行分层采样。

    1. 将样本按 pKd 从小到大排序，分为 n_bins 个等频区间（分位段）。
    2. 从每个分位段中随机抽取 1 个样本，组成 support 集。
    3. 剩余样本作为 query 集。

    参数:
        df:       DataFrame，必须包含 'pKd' 列
        n_bins:   分成多少个分位段（即 support 集大小）
        seed:     随机种子

    返回:
        support_df, query_df
    """
    rng = random.Random(seed)

    # 按 pKd 升序排列
    df_sorted = df.sort_values('pKd').reset_index(drop=True)

    # 计算每个 bin 的人数（尽量均匀，可能有余数）
    n_total = len(df_sorted)
    bin_size = n_total / n_bins

    support_indices = []
    used_indices = set()

    for b in range(n_bins):
        # 计算当前 bin 的 pKd 范围（用于日志输出）
        start_idx = int(b * bin_size)
        end_idx   = int((b + 1) * bin_size)
        if b == n_bins - 1:
            end_idx = n_total  # 最后一个 bin 包含剩余所有

        # 从当前 bin 范围中随机选一个尚未被选中的样本
        candidates = [i for i in range(start_idx, end_idx) if i not in used_indices]
        if not candidates:
            # fallback：如果当前 bin 已无候选，扩大范围
            candidates = [i for i in range(n_total) if i not in used_indices]

        chosen = rng.choice(candidates)
        support_indices.append(chosen)
        used_indices.add(chosen)

    support_df = df_sorted.loc[support_indices].reset_index(drop=True)
    query_df   = df_sorted.drop(index=support_indices).reset_index(drop=True)

    return support_df, query_df


def print_distribution_comparison(support_df, query_df, label_name='pKd'):
    """打印 support 和 query 的 label 分布对比"""
    print(f"\n  Support ({len(support_df)} 个)  |  Query ({len(query_df)} 个)")
    print(f"  {'pKd min':>10} | {'pKd max':>10} | {'pKd mean':>10} | {'pKd median':>12}")
    print(f"  {support_df[label_name].min():>10.4f} | {support_df[label_name].max():>10.4f} | "
          f"{support_df[label_name].mean():>10.4f} | {support_df[label_name].median():>12.4f}")
    print(f"  {query_df[label_name].min():>10.4f} | {query_df[label_name].max():>10.4f} | "
          f"{query_df[label_name].mean():>10.4f} | {query_df[label_name].median():>12.4f}")

df_ind = pd.read_csv(IND_DATA_PATH)
df_ind.columns = [c.strip() for c in df_ind.columns]
print(f"\n  独立测试集: {len(df_ind)} 条")

df_ind['pKd'] = -df_ind['lnKD'] / 2.302585
print(f"  pKd range: [{df_ind['pKd'].min():.4f}, {df_ind['pKd'].max():.4f}]")

HIV1_TAR_SEQ   = "GGCAGAUCUGAGCCUGGGAGCUCUCUGCC"
HIV1_TAR_NAME  = "HIV-1 TAR RNA (Independent Test Set, k=10 stratified)"
df_ind['Target_RNA_ID']       = 'Target_19_independent'
df_ind['Target_RNA_name']     = HIV1_TAR_NAME
df_ind['Target_RNA_sequence'] = HIV1_TAR_SEQ
df_ind['Source']              = 'Independent'
df_ind['set_type']            = 'test_independent'
df_ind['Molecule_ID']         = df_ind['Name'].str.replace(r'[^a-zA-Z0-9]', '_', regex=True)
print(f"  HIV-1 TAR: {HIV1_TAR_SEQ}")

# ============================================================
# 6. SMILES 有效性检查 & 分子图构建
# ============================================================
print("\n[2] 分子图构建...")
all_smiles = df_ind['SMILES'].dropna().unique()
smile_graph = {}
failed = []
for i, smi in enumerate(all_smiles):
    if (i + 1) % 500 == 0:
        print(f"  {i+1}/{len(all_smiles)}...")
    result = smile_to_graph(smi)
    if result is not None:
        smile_graph[smi] = result
    else:
        failed.append(smi)

print(f"  成功: {len(smile_graph)}, 失败: {len(failed)}")
n_before = len(df_ind)
df_ind = df_ind[df_ind['SMILES'].isin(smile_graph.keys())]
df_ind = df_ind[df_ind['pKd'].notna()].reset_index(drop=True)
print(f"  独立测试集过滤: {n_before} → {len(df_ind)}")

# ============================================================
# 7. Support / Query 划分（分层采样）
# ============================================================
print(f"\n[3] Support / Query 划分 (SUPPORT_SIZE = {SUPPORT_SIZE})...")

# ---- 改动2: 独立测试集使用分层采样 ----
ind_task_id = 'Target_19_independent'
ind_rna_seq = HIV1_TAR_SEQ

print(f"\n  独立测试集分层采样 (n_bins = {SUPPORT_SIZE}):")
ind_support_df, ind_query_df = stratified_sample(df_ind, n_bins=SUPPORT_SIZE, seed=RANDOM_SEED)

print_distribution_comparison(ind_support_df, ind_query_df)

# 打印 support 集各样本的 pKd 详情
print(f"\n  Support 集 ({len(ind_support_df)} 个):")
print(f"  {'Rank':>5} | {'Molecule':<30} | {'pKd':>8}")
print(f"  {'-'*50}")
for rank, (_, row) in enumerate(ind_support_df.sort_values('pKd').iterrows(), 1):
    print(f"  {rank:>5} | {row['Name']:<30} | {row['pKd']:>8.4f}")

ind_support_list = [(row['SMILES'], ind_rna_seq, row['pKd'])
                    for _, row in ind_support_df.iterrows()]
ind_query_list   = [(row['SMILES'], ind_rna_seq, row['pKd'])
                    for _, row in ind_query_df.iterrows()]
F_data_independent = {ind_task_id: [ind_support_list, ind_query_list]}
print(f"\n  独立测试 task: {ind_task_id}")
print(f"  support = {len(ind_support_list)}, query = {len(ind_query_list)}")

# ============================================================
# 8. 构建 PyG Data
# ============================================================
print("\n[4] 构建 PyG Data...")

def convert_to_pyG(F_data, smile_graph):
    out = {}
    for task_id, (support, query) in F_data.items():
        support_pyG = [make_pyG_data(s, r, y, smile_graph) for s, r, y in support]
        query_pyG   = [make_pyG_data(s, r, y, smile_graph) for s, r, y in query]
        out[task_id] = [support_pyG, query_pyG]
    return out

F_data_test_pyG  = convert_to_pyG(F_data_independent, smile_graph)
if len(ind_support_list) != 10 or len(ind_query_list) != 38:
    raise ValueError("Expected 10 support and 38 query examples for TAR")

# ============================================================
# 9. 保存
# ============================================================
print("\n[5] 保存数据...")

smile_graph_path = os.path.join(OUT_DIR, 'independent_graphs.pkl')
with open(smile_graph_path, 'wb') as f:
    pickle.dump(smile_graph, f)
print(f"  分子图: {smile_graph_path} ({len(smile_graph)} 个)")
with open(os.path.join(OUT_DIR, 'independent_test_10shot.pkl'), 'wb') as stream:
    pickle.dump(F_data_test_pyG, stream)

# 独立测试集 CSV
ind_csv_rows = []
for _, row in ind_support_df.iterrows():
    ind_csv_rows.append({
        'target_rna_id':    ind_task_id,
        'target_rna_name':  HIV1_TAR_NAME,
        'target_rna_seq':   HIV1_TAR_SEQ,
        'molecule_id':      row.get('Molecule_ID', ''),
        'molecule_name':    row.get('Name', ''),
        'SMILES':           row['SMILES'],
        'pKd':              row['pKd'],
        'lnKD':             row.get('lnKD', ''),
        'set_type':         'support',
        'split':            'test_independent',
    })
for _, row in ind_query_df.iterrows():
    ind_csv_rows.append({
        'target_rna_id':    ind_task_id,
        'target_rna_name':  HIV1_TAR_NAME,
        'target_rna_seq':   HIV1_TAR_SEQ,
        'molecule_id':      row.get('Molecule_ID', ''),
        'molecule_name':    row.get('Name', ''),
        'SMILES':           row['SMILES'],
        'pKd':              row['pKd'],
        'lnKD':             row.get('lnKD', ''),
        'set_type':         'query',
        'split':            'test_independent',
    })
ind_csv_path = os.path.join(OUT_DIR, 'independent_test_10shot.csv')
pd.DataFrame(ind_csv_rows).to_csv(ind_csv_path, index=False)
print(f"  独立测试集 CSV: {ind_csv_path} ({len(ind_csv_rows)} 条)")
