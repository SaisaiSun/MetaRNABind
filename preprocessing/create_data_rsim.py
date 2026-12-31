#!/usr/bin/env python3
"""
AdaMBind-RNA: R-SIM 数据预处理脚本
===================================
从 RSAPred 公开的 5 个子数据集（Aptamers, Riboswitch, Ribosomal, Viral RNA, miRNA, Repeats）
构建符合 AdaMBind 格式的 RNA-小分子亲和力数据集。

数据字段：SMILES + Target_RNA_sequence + pKd
每个 RNA 靶标 = 1 个 Task（与 AdaMBind 每个蛋白质 = 1 个 Task 对应）
"""

import pandas as pd
import numpy as np
import os
import sys
import json
import random
import warnings
warnings.filterwarnings('ignore')

from rdkit import Chem
import networkx as nx

# ============================================================
# 1. SMILES → 分子图  (完全复用 AdaMBind 的逻辑)
# ============================================================
unconvert = []

def atom_features(atom):
    return np.array(
        one_of_k_encoding_unk(atom.GetSymbol(), [
            'C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na',
            'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb',
            'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H',
            'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr',
            'Cr', 'Pt', 'Hg', 'Pb', 'Unknown'
        ]) +
        one_of_k_encoding(atom.GetDegree(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
        one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
        one_of_k_encoding_unk(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) +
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
    """将 SMILES 转换为分子图 (node features + edge index)"""
    try:
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            raise ValueError("Molecule is None")
        c_size = mol.GetNumAtoms()

        features = []
        for atom in mol.GetAtoms():
            feature = atom_features(atom)
            # L2 归一化
            feat_sum = sum(feature)
            features.append(feature / feat_sum if feat_sum > 0 else feature)

        edges = []
        for bond in mol.GetBonds():
            edges.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])

        g = nx.Graph(edges).to_directed()
        edge_index = []
        for e1, e2 in g.edges:
            edge_index.append([e1, e2])

        return c_size, features, edge_index
    except Exception as e:
        unconvert.append(smile)
        return None

# ============================================================
# 2. RNA 序列编码  (替换 AdaMBind 的蛋白质编码)
# ============================================================
# 核苷酸字典：A=1, U=2, G=3, C=4, 其他=0（与 AdaMBind seq_dict 对应）
RNA_VOC = "AUGC"
RNA_DICT = {v: (i + 1) for i, v in enumerate(RNA_VOC)}
RNA_DICT['T'] = 2     # 兼容输入中可能出现的 T
RNA_DICT_LEN = len(RNA_DICT)  # 4
MAX_RNA_LEN = 1000    # 与 AdaMBind MAX_SEQ_LEN 保持一致

def rna_seq_encode(rna_seq):
    """将 RNA 序列 (AUGC) 编码为整数序列，不足补0"""
    x = np.zeros(MAX_RNA_LEN, dtype=np.float32)
    rna_upper = rna_seq.upper()
    for i, ch in enumerate(rna_upper[:MAX_RNA_LEN]):
        x[i] = RNA_DICT.get(ch, 0)
    return x

def rna_onehot(rna_seq):
    """将 RNA 序列编码为 one-hot 矩阵 (MAX_RNA_LEN x 5)"""
    x = np.zeros((MAX_RNA_LEN, 5), dtype=np.float32)  # 0=padding, 1-4=AUGC
    rna_upper = rna_seq.upper()
    for i, ch in enumerate(rna_upper[:MAX_RNA_LEN]):
        idx = RNA_DICT.get(ch, 0)
        x[i, idx] = 1.0
    return x

# ============================================================
# 3. 数据合并与清洗
# ============================================================
def load_and_merge_datasets(raw_dir):
    """加载 rsim.csv 统一数据集"""
    fname = 'rsim.csv'
    fpath = os.path.join(raw_dir, fname)
    if os.path.exists(fpath):
        df = pd.read_csv(fpath, sep='\t')
        df['Source'] = 'RSIMA'   # 统一标记来源
        print(f"  [RSIMA] 加载: {len(df)} 条记录")
    else:
        raise FileNotFoundError(f"数据文件不存在: {fpath}")
    print(f"\n总计: {len(df)} 条记录")
    return df

def clean_data(df):
    """数据清洗：去重、过滤、标准化"""
    # 去重（相同 SMILES + RNA_sequence）
    before = len(df)
    df = df.drop_duplicates(subset=['SMILES', 'Target_RNA_sequence'], keep='first')
    after = len(df)
    print(f"去重: {before} → {after} (删除了 {before - after} 条)")

    # 过滤 SMILES 无效
    valid_smiles = []
    for smi in df['SMILES'].unique():
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            valid_smiles.append(smi)
    before = len(df)
    df = df[df['SMILES'].isin(valid_smiles)]
    after = len(df)
    print(f"SMILES 过滤: {before} → {after} (删除了 {before - after} 条)")

    # 过滤 pKd 无效值
    before = len(df)
    df = df[pd.to_numeric(df['pKd'], errors='coerce').notna()]
    df['pKd'] = pd.to_numeric(df['pKd'], errors='coerce')
    after = len(df)
    print(f"pKd 过滤: {before} → {after}")

    # 过滤 RNA 序列为空
    before = len(df)
    df = df[df['Target_RNA_sequence'].notna() & (df['Target_RNA_sequence'].str.strip() != '')]
    after = len(df)
    print(f"RNA 序列过滤: {before} → {after}")

    # 重置索引
    df = df.reset_index(drop=True)
    return df

def filter_tasks(df, min_interactions=5):
    """过滤掉交互数过少的 RNA 靶标"""
    rna_counts = df.groupby('Target_RNA_ID').size()
    valid_rnas = rna_counts[rna_counts >= min_interactions].index
    before = len(df)
    df = df[df['Target_RNA_ID'].isin(valid_rnas)]
    after = len(df)
    valid_count = len(valid_rnas)
    print(f"\nTask 过滤 (≥{min_interactions} interactions): {before} → {after}")
    print(f"有效 RNA 靶标数 (Task 数): {valid_count}")
    return df, valid_rnas, valid_count

# ============================================================
# 4. 数据统计
# ============================================================
def print_statistics(df, valid_rnas):
    """打印数据集统计信息"""
    print("\n" + "=" * 60)
    print("数据集统计")
    print("=" * 60)
    print(f"  总交互对数:         {len(df)}")
    print(f"  唯一 RNA 靶标数:   {len(df['Target_RNA_ID'].unique())}")
    print(f"  唯一小分子数:       {len(df['SMILES'].unique())}")
    print(f"  唯一小分子 ID 数:   {len(df['Molecule_ID'].unique())}")
    print(f"  pKd 范围:          [{df['pKd'].min():.2f}, {df['pKd'].max():.2f}]")
    print(f"  pKd 均值:          {df['pKd'].mean():.2f}")
    print(f"  pKd 标准差:         {df['pKd'].std():.2f}")

    # 每个 RNA 的交互数分布
    counts = df.groupby('Target_RNA_ID').size()
    print(f"\n  每 RNA 交互数分布:")
    print(f"    最小: {counts.min()}, 最大: {counts.max()}")
    print(f"    均值: {counts.mean():.1f}, 中位数: {counts.median():.1f}")

    # 来源分布
    print(f"\n  来源分布:")
    print(df['Source'].value_counts().to_string().replace('\n', '\n    '))

    return counts

# ============================================================
# 5. 分子图构建
# ============================================================
def build_smile_graphs(smiles_list, verbose=True):
    """批量构建 SMILES → 分子图"""
    smile_graph = {}
    total = len(smiles_list)
    failed = []
    for i, smi in enumerate(smiles_list):
        if verbose and (i + 1) % 500 == 0:
            print(f"    分子图构建: {i+1}/{total} ({100*(i+1)//total}%)")
        result = smile_to_graph(smi)
        if result is not None:
            smile_graph[smi] = result
        else:
            failed.append(smi)
    if verbose:
        print(f"    成功: {len(smile_graph)}, 失败: {len(failed)}")
    return smile_graph, failed

# ============================================================
# 6. Random Task Split
# ============================================================
def random_task_split(df, seed=168, train_ratio=0.8, val_ratio=0.1):
    """按 RNA 靶标 (Task) 随机划分为 train/val/test"""
    random.seed(seed)
    np.random.seed(seed)

    all_tasks = list(df['Target_RNA_ID'].unique())
    random.shuffle(all_tasks)

    total = len(all_tasks)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)

    train_tasks = all_tasks[:train_size]
    val_tasks = all_tasks[train_size:train_size + val_size]
    test_tasks = all_tasks[train_size + val_size:]

    print(f"\nRandom Task Split (seed={seed}):")
    print(f"  Train: {len(train_tasks)} tasks ({100*len(train_tasks)/total:.0f}%)")
    print(f"  Val:   {len(val_tasks)} tasks ({100*len(val_tasks)/total:.0f}%)")
    print(f"  Test:  {len(test_tasks)} tasks ({100*len(test_tasks)/total:.0f}%)")

    return train_tasks, val_tasks, test_tasks

# ============================================================
# 7. Support / Query 划分 (Task 内部)
# ============================================================
def split_task_support_query(df, task_id, nums=5, seed=168):
    """将某个 Task 的数据划分为 Support 和 Query"""
    random.seed(seed + hash(task_id) % 10000)
    task_data = df[df['Target_RNA_ID'] == task_id].sample(frac=1.0, random_state=seed)
    # 如果任务数据少于 nums+1，过滤掉
    if len(task_data) <= nums:
        return None, None
    support = task_data.iloc[:nums]
    query = task_data.iloc[nums:]
    return support, query

# ============================================================
# 8. 构建 F_data (与 AdaMBind DataSplit.train_datasplit 格式一致)
# ============================================================
def build_F_data(df, tasks, nums=5, seed=168):
    """
    构建 F_data：{task_id: [support_data_list, query_data_list]}
    
    与 AdaMBind 的 train_datasplit 逻辑完全一致：
    - F_data[task_id][0] = support set 的 PyG Data 对象列表
    - F_data[task_id][1] = query set 的 PyG Data 对象列表
    - Trainer.train() 中通过 DataLoader(F_data[i][0]) 加载数据
      DataLoader 接收的是 PyG Data 对象列表，内部批量处理
    
    注意：这里先存储 (smiles, rna_seq, pKd) 三元组，
          后续在 build_pyG_F_data() 中转换为 PyG Data 对象
    
    Args:
        df: 重新索引后的 DataFrame (index = 0, 1, 2, ...)
        tasks: 所有任务的 RNA ID 列表
        nums: Support set 大小
        seed: 随机种子
    
    Returns:
        F_data: {task_id: [[(smi, rna_seq, pKd), ...], [(smi, rna_seq, pKd), ...]]}
    """
    F_data = {}
    skipped = 0
    for task_id in tasks:
        task_df = df[df['Target_RNA_ID'] == task_id]
        if len(task_df) <= nums:
            skipped += 1
            continue

        # 固定随机种子，保证 Support/Query 划分可复现
        random.seed(seed + hash(task_id) % 10000)
        task_sample = task_df.sample(frac=1.0, random_state=seed)
        
        support_data = task_sample.iloc[:nums]
        query_data = task_sample.iloc[nums:]

        support_list = []
        for _, row in support_data.iterrows():
            support_list.append((row['SMILES'], row['Target_RNA_sequence'], row['pKd']))

        query_list = []
        for _, row in query_data.iterrows():
            query_list.append((row['SMILES'], row['Target_RNA_sequence'], row['pKd']))

        F_data[task_id] = [support_list, query_list]

    if skipped > 0:
        print(f"  [Note] 跳过 {skipped} 个任务（数据量不足以划分 support/query）")
    
    return F_data


def build_pyG_F_data(F_data, smile_graph, rna_encoder_fn=None):
    """
    将 F_data 中的 (smiles, rna_seq, pKd) 三元组转换为 PyG Data 对象列表
    
    与 AdaMBind 的逻辑完全一致：
    DataLoader(F_data[i][0]) 中 F_data[i][0] 是 PyG Data 对象列表
    
    Args:
        F_data: {task_id: [[(smi, rna_seq, pKd), ...], [(smi, rna_seq, pKd), ...]]}
        smile_graph: SMILES → 分子图字典
        rna_encoder_fn: 可选的 RNA 编码函数（默认用 rna_seq_encode）
    
    Returns:
        F_data_pyG: {task_id: [support_pyG_Data_list, query_pyG_Data_list]}
    """
    from torch_geometric import data as DATA
    import torch

    def make_pyG_data(smi, rna_seq_str, pKd):
        """将 (smiles, rna_seq_str, pKd) 转换为 PyG Data 对象"""
        c_size, features, edge_index = smile_graph[smi]
        enc_seq = rna_seq_encode(rna_seq_str)
        GCNData = DATA.Data(
            x=torch.Tensor(features),
            edge_index=torch.LongTensor(edge_index).transpose(1, 0),
            y=torch.FloatTensor([float(pKd)])
        )
        GCNData.target = torch.LongTensor(enc_seq)
        GCNData.__setitem__('c_size', torch.LongTensor([c_size]))
        return GCNData

    F_data_pyG = {}
    for task_id, (support, query) in F_data.items():
        support_pyG = [make_pyG_data(s, r, y) for s, r, y in support]
        query_pyG = [make_pyG_data(s, r, y) for s, r, y in query]
        F_data_pyG[task_id] = [support_pyG, query_pyG]
    
    return F_data_pyG

# ============================================================
# 9. 保存为 CSV（与 AdaMBind 格式兼容）
# ============================================================
def save_to_csv(df, output_path):
    """保存为主 CSV 文件"""
    out_df = df[['SMILES', 'Target_RNA_sequence', 'pKd', 'Target_RNA_ID',
                 'Molecule_ID', 'Molecule_name', 'Target_RNA_name', 'Source']].copy()
    out_df.columns = ['compound_iso_smiles', 'target_sequence', 'affinity',
                      'target_rna_id', 'molecule_id', 'molecule_name',
                      'target_rna_name', 'source']
    out_df.to_csv(output_path, index=False)
    print(f"  CSV 已保存: {output_path}")

def save_splits(F_data, csv_df, train_tasks, val_tasks, test_tasks, output_dir):
    """
    保存 train/val/test 任务划分文件
    
    AdaMBind train.py 读取 {dataset}_1.txt, {dataset}_2.txt, {dataset}_3.txt
    每行是一个 task_id（即 RNA Target_RNA_ID）
    """
    for split_name, split_tasks in [('train', train_tasks),
                                     ('val', val_tasks),
                                     ('test', test_tasks)]:
        valid_tasks = [t for t in split_tasks if t in F_data]
        split_file = os.path.join(output_dir, f'rsim_{split_name}_tasks.txt')
        with open(split_file, 'w') as f:
            for task in valid_tasks:
                f.write(f"{task}\n")
        print(f"  {split_name} split 已保存: {len(valid_tasks)} tasks ({split_file})")

    # 保存任务列表（JSON，包含所有信息）
    task_info = {}
    for task in train_tasks + val_tasks + test_tasks:
        if task in F_data:
            support_data, query_data = F_data[task]
            # csv_df 使用原始列名（Target_RNA_ID, SMILES 等）
            task_df = csv_df[csv_df['Target_RNA_ID'] == task]
            task_info[task] = {
                'split': 'train' if task in train_tasks else ('val' if task in val_tasks else 'test'),
                'n_support': len(support_data),
                'n_query': len(query_data),
                'n_total': len(task_df),
                'rna_name': str(task_df.iloc[0]['Target_RNA_name']),
                'source': str(task_df.iloc[0]['Source']),
                'pdK_mean': float(task_df['pKd'].mean()),
                'pdK_std': float(task_df['pKd'].std()) if len(task_df) > 1 else 0.0,
            }

    task_info_path = os.path.join(output_dir, 'rsim_task_info.json')
    with open(task_info_path, 'w') as f:
        json.dump(task_info, f, indent=2)
    print(f"  任务信息已保存: {task_info_path}")
    
    return task_info

# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print("AdaMBind-RNA 数据预处理")
    print("=" * 60)

    # ---------- 配置 ----------
    ROOT = '.'
    RAW_DIR = os.path.join(ROOT, 'data', 'raw')
    OUT_DIR = os.path.join(ROOT, 'runs', 'preprocessing', 'rsim')
    os.makedirs(OUT_DIR, exist_ok=True)

    MIN_INTERACTIONS = 5   # 每个 Task 最少交互数
    SUPPORT_SIZE = 5       # Support set 大小（实验1：K=5）
    RANDOM_SEED = 168      # 与 AdaMBind 原始 seed 一致

    # ---------- Step 1: 加载数据 ----------
    print("\n[Step 1] 加载 RSAPred 子数据集...")
    df = load_and_merge_datasets(RAW_DIR)

    # ---------- Step 2: 数据清洗 ----------
    print("\n[Step 2] 数据清洗...")
    df = clean_data(df)

    # ---------- Step 3: Task 过滤 ----------
    print("\n[Step 3] Task 过滤...")
    df, valid_rnas, n_tasks = filter_tasks(df, min_interactions=MIN_INTERACTIONS)

    # ---------- Step 4: 统计 ----------
    counts = print_statistics(df, valid_rnas)

    # ---------- Step 5: 构建分子图 ----------
    print("\n[Step 5] 构建 SMILES → 分子图...")
    unique_smiles = df['SMILES'].unique()
    smile_graph, failed_smiles = build_smile_graphs(unique_smiles)

    # 过滤掉无法构建分子图的 SMILES 对应的行
    if failed_smiles:
        print(f"  过滤掉 {len(failed_smiles)} 个无法解析的 SMILES...")
        df = df[~df['SMILES'].isin(failed_smiles)]
        df = df.reset_index(drop=True)

    # ---------- Step 6: Random Task Split ----------
    print("\n[Step 6] Random Task Split (8:1:1)...")
    train_tasks, val_tasks, test_tasks = random_task_split(
        df, seed=RANDOM_SEED, train_ratio=0.8, val_ratio=0.1
    )

    # ---------- Step 7: 构建 F_data ----------
    print(f"\n[Step 7] 构建 F_data (Support size = {SUPPORT_SIZE})...")
    F_data = build_F_data(df, train_tasks + val_tasks + test_tasks,
                          nums=SUPPORT_SIZE, seed=RANDOM_SEED)

    print(f"  有效 Task 数: {len(F_data)}")

    # ---------- Step 8: 构建 PyG Data 对象并保存 ----------
    print("\n[Step 8] 构建 PyG Data 对象并保存...")

    # 将 (smiles, rna_seq, pKd) 三元组 → PyG Data 对象
    # 与 AdaMBind 的 train_datasplit 逻辑完全一致
    from torch_geometric import data as DATA
    import torch

    def make_pyG_data(smi, rna_seq_str, pKd):
        """将 (smiles, rna_seq_str, pKd) 转换为 PyG Data 对象"""
        c_size, features, edge_index = smile_graph[smi]
        enc_seq = rna_seq_encode(rna_seq_str)
        onehot_seq = rna_onehot(rna_seq_str)                          # (MAX_RNA_LEN, 5)
        onehot_seq = onehot_seq[:, 1:].T.astype(np.float32)          # → (4, MAX_RNA_LEN): drop pad channel
        # 存为 numpy 数组（不是 torch.Tensor），PyG collate 会忽略它
        GCNData = DATA.Data(
            x=torch.Tensor(features),
            edge_index=torch.LongTensor(edge_index).transpose(1, 0),
            y=torch.FloatTensor([float(pKd)]),
            batch=torch.zeros(c_size, dtype=torch.long),
        )
        GCNData.target = torch.LongTensor(enc_seq)
        GCNData.rna_onehot = onehot_seq
        GCNData.__setitem__('c_size', torch.LongTensor([c_size]))
        return GCNData

    # 转换所有 F_data 中的数据
    print("  转换 F_data 中的 PyG Data 对象...")
    F_data_pyG = {}
    total_converted = 0
    for task_id, (support, query) in F_data.items():
        support_pyG = [make_pyG_data(s, r, y) for s, r, y in support]
        query_pyG = [make_pyG_data(s, r, y) for s, r, y in query]
        F_data_pyG[task_id] = [support_pyG, query_pyG]
        total_converted += len(support_pyG) + len(query_pyG)
    print(f"  转换完成: {total_converted} 个 PyG Data 对象")

    # 重新索引 df（放在 Step 8 开头）
    df = df.reset_index(drop=True)

    # 保存 CSV（用于参考/后续分析）—— 必须在 save_splits 之前
    csv_path = os.path.join(OUT_DIR, 'rsim_cleaned.csv')
    save_to_csv(df, csv_path)
    task_info = save_splits(F_data_pyG, df, train_tasks, val_tasks, test_tasks, OUT_DIR)

    # 保存 smile_graph (pickle)
    import pickle
    smile_graph_path = os.path.join(OUT_DIR, 'molecule_graphs.pkl')
    with open(smile_graph_path, 'wb') as f:
        pickle.dump(smile_graph, f)
    print(f"  分子图已保存: {smile_graph_path}")

    # 保存 F_data（包含 PyG Data 对象，用于 Trainer）
    F_data_path = os.path.join(OUT_DIR, 'rsim_tasks.pkl')
    with open(F_data_path, 'wb') as f:
        pickle.dump(F_data_pyG, f)
    print(f"  F_data (PyG Data) 已保存: {F_data_path}")

    # 保存辅助信息
    aux_info = {
        'n_tasks': len(F_data_pyG),
        'n_interactions': total_converted,
        'n_smiles': len(smile_graph),
        'support_size': SUPPORT_SIZE,
        'seed': RANDOM_SEED,
        'n_train_tasks': len([t for t in train_tasks if t in F_data_pyG]),
        'n_val_tasks': len([t for t in val_tasks if t in F_data_pyG]),
        'n_test_tasks': len([t for t in test_tasks if t in F_data_pyG]),
    }
    aux_path = os.path.join(OUT_DIR, 'rsim_dataset.json')
    with open(aux_path, 'w') as f:
        json.dump(aux_info, f, indent=2)
    print(f"  数据集信息已保存: {aux_path}")

    # ---------- 完成 ----------
    print("\n" + "=" * 60)
    print("数据预处理完成!")
    print(f"  输出目录: {OUT_DIR}")
    print(f"  任务数: {len(F_data_pyG)}")
    print(f"  总交互对数: {total_converted}")
    print(f"  唯一小分子数: {len(smile_graph)}")
    print(f"  Random split seed: {RANDOM_SEED}")
    print("=" * 60)

    # ---------- 打印 Task 分布摘要 ----------
    print("\n各 Split 的 Task 分布:")
    for split_name, split_tasks in [('Train', train_tasks),
                                     ('Val', val_tasks),
                                     ('Test', test_tasks)]:
        valid = [t for t in split_tasks if t in F_data_pyG]
        total_int = sum(
            len(F_data_pyG[t][0]) + len(F_data_pyG[t][1]) for t in valid
        )
        print(f"  {split_name:5s}: {len(valid):3d} tasks, {total_int:5d} interactions")

    # ---------- 打印每个 Task 的详情 ----------
    print("\nTask 详情 (JSON 可查看，或见下方摘要):")
    print(f"  {'Split':8s}  {'RNA靶标ID':<30s}  {'来源':10s}  {'Support':8s}  {'Query':8s}  {'pKd均值':8s}")
    print(f"  {'-'*80}")
    for task_id in sorted(task_info.keys(), key=lambda x: (task_info[x]['split'] != 'train', x)):
        tinfo = task_info[task_id]
        print(f"  {tinfo['split']:8s}  {task_id:<30s}  {tinfo['source'][:10]:10s}  "
              f"{tinfo['n_support']:8d}  {tinfo['n_query']:8d}  {tinfo['pdK_mean']:8.2f}")

if __name__ == '__main__':
    main()
