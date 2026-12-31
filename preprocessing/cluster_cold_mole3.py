import gzip
#!/usr/bin/env python3
"""
cold_mole3 th=0.5 层次聚类 + 平衡 support/query + 模型评测
- 对 cold_mole3 重新进行层次聚类 (相似度阈值=0.5, min_samples=2)
- 使用 pKd 排序交替分配使 support/query 分布一致
- 在 training/cold_mole3 的所有模型上评测
- 对 test_step=3/5/10 分别评估
- 按 PCC 排名，取前 5 名并保存预测结果
"""

import os, sys, json, pickle, random, shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# 路径配置
# ─────────────────────────────────────────────────────────────────────────────
ROOT_DIR         = '.'
DATA_DIR_V2      = os.path.join(ROOT_DIR, 'runs', 'preprocessing', 'cold_mole')
SMILE_GRAPH_PATH = os.path.join(ROOT_DIR, 'data', 'processed', 'molecule_graphs.json.gz')
OUT_DIR          = os.path.join(ROOT_DIR, 'runs', 'preprocessing', 'cold_mole3')
GS_DIR           = os.path.join(ROOT_DIR, 'runs', 'training/cold_mole3')
SAVE_DIR         = GS_DIR
SEED             = 42
MAX_RNA_LEN      = 1000
CLUSTER_THRESHOLD = 0.5  # 相似度阈值 0.5
MIN_SAMPLES      = 2

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ─────────────────────────────────────────────────────────────────────────────
# 辅助函数
# ─────────────────────────────────────────────────────────────────────────────
def encode_rna_sequence(sequence, max_len=MAX_RNA_LEN):
    onehot = np.zeros((4, max_len), dtype=np.float32)
    seq = sequence.upper()
    for i, char in enumerate(seq[:max_len]):
        if char == 'A':   onehot[0, i] = 1
        elif char == 'U': onehot[1, i] = 1
        elif char == 'G': onehot[2, i] = 1
        elif char == 'C': onehot[3, i] = 1
    return onehot

def mse(y_t, y_p): return np.mean((y_t - y_p) ** 2)

def ci(y_t, y_p):
    n = len(y_t)
    if n < 2:
        return 0.0
    s = 0.0
    for i in range(n):
        for j in range(i+1, n):
            if y_t[j] != y_t[i]:
                s += (y_p[j]-y_p[i])*(y_t[j]-y_t[i])/abs(y_t[j]-y_t[i])
    return s * 2.0 / (n*(n-1))

def rsquare(y_t, y_p):
    ss_res = np.sum((y_t-y_p)**2)
    ss_tot = np.sum((y_t-np.mean(y_t))**2)
    if ss_tot == 0: return 0.0
    return 1 - ss_res / ss_tot

def pearson(y_t, y_p):
    if len(y_t) < 2: return 0.0
    c = np.corrcoef(y_t.astype(float), y_p.astype(float))
    if np.isnan(c).any(): return 0.0
    return c[0, 1]

def spearman(y_t, y_p):
    if len(y_t) < 2: return 0.0
    return spearmanr(y_t, y_p).correlation

def lr_decay(epoch, base_lr=5e-5, decay=0.90):
    return base_lr * (decay ** (epoch // 2))

def get_adaptive(n, base=5):
    if n <= 3:   return max(1, base//4)
    elif n <= 5: return max(2, base//2)
    elif n <= 10: return base
    else:         return min(base*2, 15)

# ══════════════════════════════════════════════════════════════════════════════
# Step 1: 读取原始数据
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 80)
print("Step 1: 读取原始 cold_mole3 数据")
print("=" * 80)

from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

raw_csv_path = './data/raw/blind_test/cold_mole3.csv'
raw_df = pd.read_csv(raw_csv_path)
print(f"  原始样本数: {len(raw_df)}")
print(f"  唯一分子数: {raw_df['Molecule_ID'].nunique()}")

# ══════════════════════════════════════════════════════════════════════════════
# Step 2: 分子级层次聚类 (相似度阈值=0.5)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print(f"Step 2: 分子级层次聚类 (相似度阈值={CLUSTER_THRESHOLD}, 距离阈值={1.0-CLUSTER_THRESHOLD:.2f}, min_samples={MIN_SAMPLES})")
print("=" * 80)

# 构建映射
mole_smiles  = {}
mole_samples_map = defaultdict(list)
for _, row in raw_df.iterrows():
    mid = row['Molecule_ID']
    if mid not in mole_smiles:
        mole_smiles[mid] = row['SMILES']
    mole_samples_map[mid].append(row.to_dict())

# 计算指纹
valid_moles = []
fps = []
for mid, smi in mole_smiles.items():
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
        fps.append(fp)
        valid_moles.append(mid)

print(f"  有效分子数: {len(valid_moles)}")

# 距离矩阵
n = len(valid_moles)
dist_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(i+1, n):
        sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
        d = 1.0 - sim
        dist_matrix[i, j] = dist_matrix[j, i] = d

# 层次聚类：相似度阈值 0.5 → 距离阈值=0.5
Z = linkage(squareform(dist_matrix), method='average')
cluster_labels = fcluster(Z, t=1.0 - CLUSTER_THRESHOLD, criterion='distance')

mole_to_cluster = {mid: cluster_labels[i] for i, mid in enumerate(valid_moles)}
print(f"  聚类总数: {len(set(cluster_labels))}")

# ══════════════════════════════════════════════════════════════════════════════
# Step 3: 构建聚类，划分 support/query（分布一致）
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("Step 3: 构建聚类，pKd 排序交替分配 support/query")
print("=" * 80)

cluster_data_map = defaultdict(lambda: {'entries': [], 'mole_ids': set()})
for mid, cid in mole_to_cluster.items():
    cluster_data_map[cid]['entries'].extend(mole_samples_map[mid])
    cluster_data_map[cid]['mole_ids'].add(mid)

# 按样本数降序
sorted_clusters = sorted(cluster_data_map.items(),
                          key=lambda x: len(x[1]['entries']), reverse=True)

# 过滤
kept_clusters = {cid: data for cid, data in sorted_clusters
                 if len(data['entries']) >= MIN_SAMPLES}
filtered_clusters = {cid: data for cid, data in sorted_clusters
                    if len(data['entries']) < MIN_SAMPLES}

print(f"  保留聚类 (>= {MIN_SAMPLES} 样本): {len(kept_clusters)}")
print(f"  过滤聚类 (< {MIN_SAMPLES} 样本): {len(filtered_clusters)}")

# pKd 排序交替分配（保证分布一致）
def stratified_split(entries, seed=42):
    sorted_entries = sorted(entries, key=lambda x: x['pKd'])
    n = len(sorted_entries)
    support, query = [], []
    for i in range(n):
        if i % 2 == 0:
            support.append(sorted_entries[i])
        else:
            query.append(sorted_entries[i])
    return support, query

# ─────────────────────────────────────────────────────────────────────────────
# 输出聚类详细信息
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 100)
print("聚类详细信息 (相似度阈值=0.5, 距离阈值=0.50)")
print("=" * 100)
print(f"{'聚类ID':<20} {'分子数':>8} {'总样本数':>10} {'Support':>10} {'Query':>10} {'S_mean':>10} {'Q_mean':>10} {'|diff|':>10}")
print("-" * 100)

task_info = {}
cluster_details = []

for idx, (cid, data) in enumerate(sorted(kept_clusters.items(),
                                          key=lambda x: len(x[1]['entries']), reverse=True)):
    task_id = f'cold_mole3_c{idx}'
    support_entries, query_entries = stratified_split(data['entries'], seed=SEED)
    s_labels = [e['pKd'] for e in support_entries]
    q_labels = [e['pKd'] for e in query_entries]
    s_mean = np.mean(s_labels)
    q_mean = np.mean(q_labels)
    
    task_info[task_id] = {
        'cluster_id': int(cid),
        'n_moles': len(data['mole_ids']),
        'n_support': len(support_entries),
        'n_query': len(query_entries),
        'support_entries': support_entries,
        'query_entries': query_entries,
        'y_mean_support': float(s_mean),
        'y_mean_query': float(q_mean),
        'y_std_support': float(np.std(s_labels)),
        'y_std_query': float(np.std(q_labels)),
        'y_mean_diff': float(abs(s_mean - q_mean)),
    }
    
    print(f"  {task_id:<18} {len(data['mole_ids']):>8} "
          f"{len(data['entries']):>10} "
          f"{len(support_entries):>10} {len(query_entries):>10} "
          f"{s_mean:>10.4f} {q_mean:>10.4f} {abs(s_mean-q_mean):>10.4f}")
    
    cluster_details.append({
        'task_id': task_id,
        'cluster_id': int(cid),
        'n_moles': len(data['mole_ids']),
        'n_total_samples': len(data['entries']),
        'n_support': len(support_entries),
        'n_query': len(query_entries),
        'S_mean': round(s_mean, 4),
        'Q_mean': round(q_mean, 4),
        'diff': round(abs(s_mean - q_mean), 4)
    })

# 保存聚类详细信息到 CSV
detail_df = pd.DataFrame(cluster_details)
detail_path = os.path.join(SAVE_DIR, 'cold_mole3_clusters.csv')
os.makedirs(SAVE_DIR, exist_ok=True)
detail_df.to_csv(detail_path, index=False)
print(f"\n聚类详细信息已保存: {detail_path}")

total_support = sum(v['n_support'] for v in task_info.values())
total_query   = sum(v['n_query']   for v in task_info.values())
total_kept    = total_support + total_query
print(f"\n保留样本: {total_kept} / {len(raw_df)} ({total_kept/len(raw_df)*100:.1f}%)")
print(f"Support: {total_support}, Query: {total_query}")

# ══════════════════════════════════════════════════════════════════════════════
# Step 4: 构建 PyG Data 对象
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("Step 4: 构建 PyG Data 对象并保存")
print("=" * 80)

# 加载 smile_graph
with gzip.open(SMILE_GRAPH_PATH, 'rt', encoding='utf8') as f:
    smile_graph = json.load(f)
print(f"  smile_graph: {len(smile_graph)} 个分子")

def create_default_graph(smiles, default_nodes=10, default_feats=78):
    x = np.abs(np.random.randn(default_nodes, default_feats)).astype(np.float32) * 0.1
    edge_list = [[i, i+1] for i in range(default_nodes-1)]
    return default_nodes, x.tolist(), edge_list

def create_data_object(row_dict):
    smiles  = row_dict['SMILES']
    pKd     = row_dict['pKd']
    rna_seq = row_dict['Target_RNA_sequence']
    if smiles in smile_graph:
        num_nodes, node_features, edge_list = smile_graph[smiles]
    else:
        num_nodes, node_features, edge_list = create_default_graph(smiles)
    x = np.array(node_features, dtype=np.float32)
    edge_index = np.array(edge_list, dtype=np.int64).T
    rna_onehot = encode_rna_sequence(rna_seq)
    return Data(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(edge_index),
        y=torch.tensor([pKd], dtype=torch.float32),
        rna_onehot=torch.from_numpy(rna_onehot)
    )

# 预构建
print(f"  构建 PyG Data 对象...")
prebuilt = {}
for task_id, info in task_info.items():
    s_data, q_data = [], [] 
    skipped_s, skipped_q = 0, 0
    for e in info['support_entries']:
        if e['SMILES'] in smile_graph:
            s_data.append(create_data_object(e))
        else:
            skipped_s += 1
    for e in info['query_entries']:
        if e['SMILES'] in smile_graph:
            q_data.append(create_data_object(e))
        else:
            skipped_q += 1
    prebuilt[task_id] = (s_data, q_data)
    if skipped_s or skipped_q:
        print(f"    {task_id}: 跳过 {skipped_s}+{skipped_q} 个（无 smile_graph）")

# 构建 F_data
F_data = {}
skipped_empty = 0
for task_id, info in task_info.items():
    s_data, q_data = prebuilt[task_id]
    if len(s_data) == 0 or len(q_data) == 0:
        print(f"  跳过 {task_id}: support={len(s_data)}, query={len(q_data)}")
        skipped_empty += 1
        continue
    F_data[task_id] = (s_data, q_data)

print(f"  跳过 {skipped_empty} 个空 task，共 {len(F_data)} 个有效 task")

# 保存
os.makedirs(OUT_DIR, exist_ok=True)

fdata_path = os.path.join(OUT_DIR, 'cold_mole3_test_tasks.pkl')
with open(fdata_path, 'wb') as f:
    pickle.dump(F_data, f)
print(f"  F_data: {fdata_path}")

config = {
    'description': 'cold_mole3 层次聚类 (相似度阈值=0.8, linkage=average, min_samples=2)',
    'clustering_threshold': CLUSTER_THRESHOLD,
    'min_samples_per_cluster': MIN_SAMPLES,
    'seed': SEED,
    'n_tasks': len(task_info),
    'n_total_samples': total_kept,
    'n_total_original': len(raw_df),
    'retained_rate': total_kept / len(raw_df),
    'split_strategy': 'pKd_sorted_alternating (balanced support/query)',
    'task_info': {k: {kk: vv for kk, vv in v.items()
                      if kk not in ['support_entries', 'query_entries']}
                  for k, v in task_info.items()},
}
config_path = os.path.join(OUT_DIR, 'cold_mole3_clusters.json')
with open(config_path, 'w') as f:
    json.dump(config, f, indent=2, ensure_ascii=False)
print(f"  Config: {config_path}")

detail_rows = []
for task_id, info in task_info.items():
    detail_rows.append({
        'task_id': task_id,
        'cluster_id': info['cluster_id'],
        'n_moles': info['n_moles'],
        'n_support': info['n_support'],
        'n_query': info['n_query'],
        'y_mean_support': info['y_mean_support'],
        'y_std_support': info['y_std_support'],
        'y_mean_query': info['y_mean_query'],
        'y_std_query': info['y_std_query'],
        'y_mean_diff': info['y_mean_diff'],
    })
detail_df = pd.DataFrame(detail_rows)
detail_path = os.path.join(OUT_DIR, 'cold_mole3_samples.csv')
detail_df.to_csv(detail_path, index=False)
print(f"  task_detail: {detail_path}")

# ══════════════════════════════════════════════════════════════════════════════
