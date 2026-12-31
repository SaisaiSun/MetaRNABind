"""Rebuild training tasks using the archived tables with split labels."""
import gzip
import json
import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

# 数据路径
FEWSHOT_DIR = 'data/processed/cold_mole'
OUT_DIR = 'runs/preprocessing/cold_mole'
SMILE_GRAPH_PATH = 'data/processed/molecule_graphs.json.gz'

# RNA编码参数
MAX_RNA_LEN = 1000

os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 80)
print("创建 AdaMBind-RNA cold_mole 数据格式 (含RNA序列)")
print("=" * 80)

def encode_rna_sequence(sequence, max_len=MAX_RNA_LEN):
    """
    将RNA序列转换为one-hot编码
    A=1, U=2, G=3, C=4, padding=0
    返回: (4, max_len) 的numpy数组
    """
    onehot = np.zeros((4, max_len), dtype=np.float32)
    seq = sequence.upper()
    for i, char in enumerate(seq[:max_len]):
        if char == 'A':
            onehot[0, i] = 1
        elif char == 'U':
            onehot[1, i] = 1
        elif char == 'G':
            onehot[2, i] = 1
        elif char == 'C':
            onehot[3, i] = 1
    return onehot

# 加载smile_graph
print("\n[1] 加载 SMILES 图数据...")
with gzip.open(SMILE_GRAPH_PATH, 'rt', encoding='utf-8') as f:
    smile_graph = json.load(f)
print(f"  已加载 {len(smile_graph)} 个 SMILES 图")

# 读取所有cold_mole数据
print("\n[2] 读取 few-shot 数据...")
datasets = {}
for i in range(1, 6):
    original = pd.read_csv(f'{FEWSHOT_DIR}/cold_mole{i}_tasks.csv')
    support_df = original[original['split'] == 'support'].copy()
    query_df = original[original['split'] == 'query'].copy()
    
    # 合并support和query
    support_df['split'] = 'support'
    query_df['split'] = 'query'
    all_df = pd.concat([support_df, query_df], ignore_index=True)
    
    datasets[i] = all_df
    clusters = all_df['Cluster_ID'].unique()
    print(f"  cold_mole{i}: {len(support_df)} support, {len(query_df)} query, {len(clusters)} clusters")

def create_default_graph(smiles, default_nodes=10, default_feats=78):
    """为缺失的SMILES创建默认图结构"""
    x = np.random.randn(default_nodes, default_feats).astype(np.float32)
    x = np.abs(x) * 0.1  # 小正值
    edge_list = []
    for i in range(default_nodes - 1):
        edge_list.append([i, i + 1])
    return default_nodes, x.tolist(), edge_list

# 创建F_data字典
print("\n[3] 构建 F_data 格式 (含RNA序列)...")
F_data = {}

# 训练集：cold_mole 1-4
train_tasks = []
for mole_id in range(1, 5):
    df = datasets[mole_id]
    clusters = sorted(df['Cluster_ID'].unique())
    for cluster_id in clusters:
        cluster_df = df[df['Cluster_ID'] == cluster_id]
        support_df = cluster_df[cluster_df['split'] == 'support']
        query_df = cluster_df[cluster_df['split'] == 'query']
        
        task_id = f"cold_mole{mole_id}_c{cluster_id}"
        
        support_data = []
        for _, row in support_df.iterrows():
            smiles = row['SMILES']
            pKd = row['pKd']
            rna_seq = row['Target_RNA_sequence']
            
            if smiles in smile_graph:
                num_nodes, node_features, edge_list = smile_graph[smiles]
            else:
                num_nodes, node_features, edge_list = create_default_graph(smiles)
            
            x = np.array(node_features, dtype=np.float32)
            edge_index = np.array(edge_list, dtype=np.int64).T
            rna_onehot = encode_rna_sequence(rna_seq)
            
            data = Data(
                x=torch.from_numpy(x),
                edge_index=torch.from_numpy(edge_index),
                y=torch.tensor([pKd], dtype=torch.float32),
                rna_onehot=torch.from_numpy(rna_onehot)
            )
            support_data.append(data)
        
        query_data = []
        for _, row in query_df.iterrows():
            smiles = row['SMILES']
            pKd = row['pKd']
            rna_seq = row['Target_RNA_sequence']
            
            if smiles in smile_graph:
                num_nodes, node_features, edge_list = smile_graph[smiles]
            else:
                num_nodes, node_features, edge_list = create_default_graph(smiles)
            
            x = np.array(node_features, dtype=np.float32)
            edge_index = np.array(edge_list, dtype=np.int64).T
            rna_onehot = encode_rna_sequence(rna_seq)
            
            data = Data(
                x=torch.from_numpy(x),
                edge_index=torch.from_numpy(edge_index),
                y=torch.tensor([pKd], dtype=torch.float32),
                rna_onehot=torch.from_numpy(rna_onehot)
            )
            query_data.append(data)
        
        if len(support_data) > 0 and len(query_data) > 0:
            F_data[task_id] = (support_data, query_data)
            train_tasks.append(task_id)

# 测试/验证集：cold_mole 5
test_tasks = []
for cluster_id in sorted(datasets[5]['Cluster_ID'].unique()):
    cluster_df = datasets[5][datasets[5]['Cluster_ID'] == cluster_id]
    support_df = cluster_df[cluster_df['split'] == 'support']
    query_df = cluster_df[cluster_df['split'] == 'query']
    
    task_id = f"cold_mole5_c{cluster_id}"
    
    support_data = []
    for _, row in support_df.iterrows():
        smiles = row['SMILES']
        pKd = row['pKd']
        rna_seq = row['Target_RNA_sequence']
        
        if smiles in smile_graph:
            num_nodes, node_features, edge_list = smile_graph[smiles]
        else:
            num_nodes, node_features, edge_list = create_default_graph(smiles)
        
        x = np.array(node_features, dtype=np.float32)
        edge_index = np.array(edge_list, dtype=np.int64).T
        rna_onehot = encode_rna_sequence(rna_seq)
        
        data = Data(
            x=torch.from_numpy(x),
            edge_index=torch.from_numpy(edge_index),
            y=torch.tensor([pKd], dtype=torch.float32),
            rna_onehot=torch.from_numpy(rna_onehot)
        )
        support_data.append(data)
    
    query_data = []
    for _, row in query_df.iterrows():
        smiles = row['SMILES']
        pKd = row['pKd']
        rna_seq = row['Target_RNA_sequence']
        
        if smiles in smile_graph:
            num_nodes, node_features, edge_list = smile_graph[smiles]
        else:
            num_nodes, node_features, edge_list = create_default_graph(smiles)
        
        x = np.array(node_features, dtype=np.float32)
        edge_index = np.array(edge_list, dtype=np.int64).T
        rna_onehot = encode_rna_sequence(rna_seq)
        
        data = Data(
            x=torch.from_numpy(x),
            edge_index=torch.from_numpy(edge_index),
            y=torch.tensor([pKd], dtype=torch.float32),
            rna_onehot=torch.from_numpy(rna_onehot)
        )
        query_data.append(data)
    
    if len(support_data) > 0 and len(query_data) > 0:
        F_data[task_id] = (support_data, query_data)
        test_tasks.append(task_id)

# 保存F_data
print(f"\n[4] 保存 F_data...")
print(f"  训练集 tasks: {len(train_tasks)}")
print(f"  测试集 tasks: {len(test_tasks)}")
print(f"  总计 F_data entries: {len(F_data)}")

with open(f'{OUT_DIR}/cold_mole_tasks.pkl', 'wb') as f:
    pickle.dump(F_data, f)
print(f"  已保存到 {OUT_DIR}/cold_mole_tasks.pkl")

# 保存task列表
print(f"\n[5] 保存 task 列表...")
with open(f'{OUT_DIR}/cold_mole5_train_tasks.txt', 'w') as f:
    for t in sorted(train_tasks):
        f.write(t + '\n')
print(f"  训练集: {OUT_DIR}/cold_mole5_train_tasks.txt ({len(train_tasks)} tasks)")

with open(f'{OUT_DIR}/cold_mole5_test_tasks.txt', 'w') as f:
    for t in sorted(test_tasks):
        f.write(t + '\n')
print(f"  测试集: {OUT_DIR}/cold_mole5_test_tasks.txt ({len(test_tasks)} tasks)")

# 创建cold_mole_samples.csv
print(f"\n[6] 创建 cold_mole_samples.csv...")
task_details = []
for task_id, (support_data, query_data) in F_data.items():
    task_details.append({
        'task_id': task_id,
        'split': 'train' if task_id.startswith('cold_mole[1-4]') else 'val_test',
        'n_support': len(support_data),
        'n_query': len(query_data),
        'y_mean_support': np.mean([d.y.item() for d in support_data]),
        'y_std_support': np.std([d.y.item() for d in support_data])
    })

# 修正split标记
for td in task_details:
    if td['task_id'].startswith('cold_mole5'):
        td['split'] = 'val_test'
    else:
        td['split'] = 'train'

task_detail_df = pd.DataFrame(task_details)
task_detail_df.to_csv(f'{OUT_DIR}/cold_mole_samples.csv', index=False)
print(f"  已保存到 {OUT_DIR}/cold_mole_samples.csv")

print("\n" + "=" * 80)
print("数据预处理完成! (含RNA序列)")
print("=" * 80)
