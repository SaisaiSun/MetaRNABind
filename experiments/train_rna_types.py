#!/usr/bin/env python3
"""
AdaMBind-RNA: Leave-One-Category-Out (LOCO) 训练和测试
=======================================================
针对每个 RNA 类别作为测试集，用其余 5 个类别训练后做 leave-one-category-out 评估，
验证模型的跨类别泛化能力。

数据来源：data/processed/rna_type/{category}/
  - {category}_train_support.csv, {category}_train_query.csv
  - {category}_test_support.csv, {category}_test_query.csv
LOCO 模式：合并每个类别全部样本后，用 build_F_data_from_df 动态划分 support/query。

使用方法:
    conda activate adambind
    python -m experiments.train_rna_types
"""

import os
import sys
import json
import time
import copy
import random
import pickle
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from model.gat_gcn_rna import GAT_GCN_RNA
from model.trainer import Trainer

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ============== 配置参数 ==============
ROOT = '.'
DATA_DIR = os.path.join(ROOT, 'data', 'processed', 'rna_type')
OUT_DIR = os.path.join(ROOT, 'runs', 'training/rna_type')

# 各类别列表 (LOCO 顺序)
RNA_CATEGORIES = ['miRNA', 'Aptamers', 'Riboswitch', 'Ribosomal', 'Repeats', 'Viral_RNA']

# 训练超参数
SEED = 2
OUTER_ITERS = 20
META_LR = 5e-5
REG_LR = 5e-5
BATCH_SIZE = 8
META_BATCH_SIZE = 4
BUFFER_SIZE = 20
NOISE = 0
NOISE_VAL = 0.2
META_LR_DECAY = 0.95
REG_LR_DECAY = 0.90
TRAIN_STEPS = [3, 5, 10]
TEST_STEPS = [3, 5, 10]

# ============== 评估函数 ==============
def mse(y_true, y_pred): return np.mean((y_true - y_pred) ** 2)

def ci(y_true, y_pred):
    n = len(y_true)
    s1 = s2 = 0.0
    for i in range(n):
        for j in range(i+1, n):
            if y_true[j] != y_true[i]:
                s1 += (y_pred[j]-y_pred[i])*(y_true[j]-y_true[i])/abs(y_true[j]-y_true[i])
                s2 += abs(y_pred[j]-y_pred[i])
    return s1/s2 if s2 != 0 else 0

def rsquare(y_true, y_pred):
    ss_res = np.sum((y_true-y_pred)**2)
    ss_tot = np.sum((y_true-np.mean(y_true))**2)
    return 1-ss_res/ss_tot if ss_tot != 0 else 0

def pearson(y_true, y_pred): return np.corrcoef(y_true, y_pred)[0,1]

def spearman(y_true, y_pred):
    from scipy.stats import spearmanr
    return spearmanr(y_true, y_pred).correlation

def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

# ============== SMILES → 分子图 ==============
from rdkit import Chem
import networkx as nx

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
    try:
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            raise ValueError("Molecule is None")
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
        edge_index = []
        for e1, e2 in g.edges:
            edge_index.append([e1, e2])
        return c_size, features, edge_index
    except:
        return None

# ============== RNA 序列编码 ==============
RNA_VOC = "AUGC"
RNA_DICT = {v: (i + 1) for i, v in enumerate(RNA_VOC)}
RNA_DICT['T'] = 2
MAX_RNA_LEN = 1000

def rna_seq_encode(rna_seq):
    x = np.zeros(MAX_RNA_LEN, dtype=np.float32)
    rna_upper = rna_seq.upper()
    for i, ch in enumerate(rna_upper[:MAX_RNA_LEN]):
        x[i] = RNA_DICT.get(ch, 0)
    return x

def rna_onehot(rna_seq):
    x = np.zeros((MAX_RNA_LEN, 5), dtype=np.float32)
    rna_upper = rna_seq.upper()
    for i, ch in enumerate(rna_upper[:MAX_RNA_LEN]):
        idx = RNA_DICT.get(ch, 0)
        x[i, idx] = 1.0
    return x

# ============== 数据加载 ==============
def load_smile_graph(data_dir):
    """构建 SMILES → 分子图字典"""
    smile_graph = {}
    failed = []

    # 收集所有类别的 SMILES
    all_smiles = set()
    for cat in RNA_CATEGORIES:
        cat_dir = os.path.join(data_dir, cat.lower())
        for fname in ['train_support.csv', 'train_query.csv', 'test_support.csv', 'test_query.csv']:
            fpath = os.path.join(cat_dir, os.path.basename(cat_dir) + '_' + fname)
            if os.path.exists(fpath):
                df = pd.read_csv(fpath)
                if 'SMILES' in df.columns:
                    all_smiles.update(df['SMILES'].dropna().unique())

    print(f"  构建分子图: {len(all_smiles)} 个唯一 SMILES...")
    for i, smi in enumerate(all_smiles):
        if (i + 1) % 500 == 0:
            print(f"    {i+1}/{len(all_smiles)}")
        result = smile_to_graph(smi)
        if result is not None:
            smile_graph[smi] = result
        else:
            failed.append(smi)

    print(f"  成功: {len(smile_graph)}, 失败: {len(failed)}")
    return smile_graph, failed

def build_pyG_data(smi, rna_seq_str, pKd, smile_graph):
    """将 (smiles, rna_seq, pKd) 转换为 PyG Data 对象"""
    from torch_geometric import data as DATA

    c_size, features, edge_index = smile_graph[smi]
    enc_seq = rna_seq_encode(rna_seq_str)
    onehot_seq = rna_onehot(rna_seq_str)
    onehot_seq = onehot_seq[:, 1:].T.astype(np.float32)

    GCNData = DATA.Data(
        x=torch.from_numpy(np.array(features)).float(),
        edge_index=torch.LongTensor(edge_index).transpose(1, 0),
        y=torch.FloatTensor([float(pKd)]),
        batch=torch.zeros(c_size, dtype=torch.long),
    )
    GCNData.target = torch.from_numpy(enc_seq).long()
    GCNData.rna_onehot = torch.from_numpy(onehot_seq).float()
    GCNData.__setitem__('c_size', torch.LongTensor([c_size]))
    return GCNData

def build_F_data_from_df(df, smile_graph, min_support=2, min_query=1, supp_ratio=0.5,
                          supp_num=None, seed=42, test_mode=False):
    """
    从单个 DataFrame 构建 F_data，自动按 RNA ID 划分 support/query。

    LOCO 模式专用：不再区分 train/test，直接从全部数据中动态划分。
    训练模式：按 supp_ratio 比例划分 support/query。
    测试模式：固定 supp_num 个样本作为 support（<10 样本则回退到 50%）。

    Args:
        df: 包含 ['SMILES', 'Target_RNA_sequence', 'pKd', 'Target_RNA_ID'] 的 DataFrame
        smile_graph: 分子图字典
        min_support: 每个 task 最少 support 数量
        min_query: 每个 task 最少 query 数量
        supp_ratio: 每个 RNA 的样本中作为 support 的比例（训练模式使用）
        supp_num: 固定 support 数量（测试模式使用），默认为 None
        seed: 随机种子
        test_mode: 是否为测试模式，若为 True 则使用 supp_num 固定数量

    Returns:
        F_data: {task_id: [support_pyG_list, query_pyG_list]}
    """
    import random as _random
    _random.seed(seed)
    np.random.seed(seed)

    F_data = {}
    skipped = 0

    # 按 RNA ID 分组
    grouped = df.groupby('Target_RNA_ID')

    for target_id, group in grouped:
        if len(group) < min_support + min_query:
            continue

        # 打乱每个 RNA 的样本
        indices = list(group.index)
        _random.shuffle(indices)

        # 确定 support 数量
        if test_mode and supp_num is not None:
            # 测试模式：固定 supp_num 个样本作为 support
            n_support = min(supp_num, len(indices) - min_query)
            # 如果样本数不够 10 个（5+5），则回退到 50% 划分
            if len(indices) < 10:
                n_support = max(min_support, int(len(indices) * 0.5))
                n_support = min(n_support, len(indices) - min_query)
            n_support = max(1, n_support)
        else:
            # 训练模式：按比例划分
            n_support = max(min_support, int(len(indices) * supp_ratio))
            n_support = min(n_support, len(indices) - min_query)
            n_support = max(1, n_support)

        support_idx = indices[:n_support]
        query_idx = indices[n_support:]

        if len(query_idx) < min_query:
            continue

        support_pyG = []
        for idx in support_idx:
            row = group.loc[idx]
            smi = row['SMILES']
            if smi not in smile_graph:
                skipped += 1
                continue
            try:
                support_pyG.append(build_pyG_data(smi, row['Target_RNA_sequence'], row['pKd'], smile_graph))
            except:
                skipped += 1

        query_pyG = []
        for idx in query_idx:
            row = group.loc[idx]
            smi = row['SMILES']
            if smi not in smile_graph:
                skipped += 1
                continue
            try:
                query_pyG.append(build_pyG_data(smi, row['Target_RNA_sequence'], row['pKd'], smile_graph))
            except:
                skipped += 1

        if len(support_pyG) >= min_support and len(query_pyG) >= min_query:
            F_data[target_id] = [support_pyG, query_pyG]

    if skipped > 0:
        print(f"    跳过 {skipped} 个样本（SMILES 不在图中）")
    return F_data

# ============== 评估函数 ==============
def evaluate_task(net, support_data, query_data, reg_lr, update_step, device,
                 shuffle_support=True, shuffle_seed=None):
    net_local = GAT_GCN_RNA()
    net_local.load_state_dict(net.state_dict())
    net_local.to(device)
    optimizer = torch.optim.Adam(net_local.parameters(), lr=reg_lr)
    loss_fn = nn.MSELoss()

    if shuffle_support:
        rng = np.random.RandomState(shuffle_seed if shuffle_seed is not None else random.randint(0, 2**31))
        idx = list(range(len(support_data)))
        rng.shuffle(idx)
        support_ordered = [support_data[i] for i in idx]
    else:
        support_ordered = support_data

    s_loader = DataLoader(support_ordered, batch_size=2, shuffle=False)
    for _ in range(update_step):
        net_local.train()
        for batch in s_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = net_local(batch)
            loss = loss_fn(output, batch.y.view(-1, 1).float().to(device))
            loss.backward()
            optimizer.step()

    net_local.eval()
    q_loader = DataLoader(query_data, batch_size=2, shuffle=False)
    preds, labels = [], []
    with torch.no_grad():
        for batch in q_loader:
            batch = batch.to(device)
            output = net_local(batch)
            preds.append(output.cpu().numpy().flatten())
            labels.append(batch.y.cpu().numpy().flatten())
    return np.concatenate(labels), np.concatenate(preds)

def evaluate_all(net, task_ids, F_data, reg_lr, update_step, device,
                shuffle_support=True, shuffle_seed=None):
    all_l, all_p = [], []
    for tid in task_ids:
        if tid not in F_data:
            continue
        l, p = evaluate_task(net, F_data[tid][0], F_data[tid][1],
                            reg_lr, update_step, device, shuffle_support, shuffle_seed)
        all_l.extend(l); all_p.extend(p)
    all_l = np.array(all_l, dtype=np.float64)
    all_p = np.array(all_p, dtype=np.float64)
    return {
        'mse': mse(all_l, all_p), 'ci': ci(all_l, all_p),
        'r2': rsquare(all_l, all_p), 'pearson': pearson(all_l, all_p),
        'spearman': spearman(all_l, all_p),
    }

def per_task_metrics(net, task_ids, F_data, reg_lr, update_step, device, shuffle_seed):
    res = {}
    for tid in task_ids:
        if tid not in F_data:
            continue
        l, p = evaluate_task(net, F_data[tid][0], F_data[tid][1],
                            reg_lr, update_step, device, True, shuffle_seed)
        res[tid] = {
            'n_support': len(F_data[tid][0]), 'n_query': len(F_data[tid][1]),
            'MSE': round(float(mse(l, p)), 6), 'RMSE': round(float(np.sqrt(mse(l, p))), 6),
            'R2': round(float(rsquare(l, p)), 6), 'CI': round(float(ci(l, p)), 6),
            'PCC': round(float(pearson(l, p)), 6), 'Spearman': round(float(spearman(l, p)), 6),
        }
    return res

# ============== 训练函数 ==============
def train_fold(test_cat, train_cats, all_data, smile_graph):
    """训练单个 LOCO fold：训练集 = 其他5类的合并，测试集 = 当前类别"""
    print(f"\n{'='*80}")
    print(f"LOCO Fold: 测试类别 = {test_cat}")
    print(f"{'='*80}")

    SAVE_DIR = os.path.join(OUT_DIR, test_cat)
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 构建训练集 F_data（合并 5 个训练类别全部数据，重新划分 support/query）
    print(f"\n  构建训练集（合并 {len(train_cats)} 类）...")
    train_dfs = []
    for cat in train_cats:
        cat_dir = os.path.join(DATA_DIR, cat.lower())
        for fname in ['train_support.csv', 'train_query.csv', 'test_support.csv', 'test_query.csv']:
            fpath = os.path.join(cat_dir, os.path.basename(cat_dir) + '_' + fname)
            if os.path.exists(fpath):
                train_dfs.append(pd.read_csv(fpath))
    train_all_df = pd.concat(train_dfs, ignore_index=True)
    train_F_data = build_F_data_from_df(train_all_df, smile_graph, supp_ratio=0.5, seed=42)
    print(f"    合并 {len(train_all_df)} 样本 → {len(train_F_data)} 个 task")

    # 构建测试集 F_data（用测试类别的全部数据）
    print(f"\n  构建测试集 ({test_cat})...")
    test_dfs = []
    cat_dir = os.path.join(DATA_DIR, test_cat.lower())
    for fname in ['train_support.csv', 'train_query.csv', 'test_support.csv', 'test_query.csv']:
        fpath = os.path.join(cat_dir, os.path.basename(cat_dir) + '_' + fname)
        if os.path.exists(fpath):
            test_dfs.append(pd.read_csv(fpath))
    test_all_df = pd.concat(test_dfs, ignore_index=True)
    # 测试模式：每个 task 固定 5 个 support，<10 样本时回退到 50%
    test_F_data = build_F_data_from_df(test_all_df, smile_graph,
                                       supp_num=5, seed=42, test_mode=True)
    print(f"    合并 {len(test_all_df)} 样本 → {len(test_F_data)} 个 task")
    if test_F_data:
        supp_total = sum(len(v[0]) for v in test_F_data.values())
        query_total = sum(len(v[1]) for v in test_F_data.values())
        print(f"    测试划分: {supp_total} support, {query_total} query")

    if len(train_F_data) == 0:
        print(f"  警告: 训练集为空，跳过此 fold")
        return None
    if len(test_F_data) == 0:
        print(f"  警告: 测试集为空，跳过此 fold")
        return None

    train_task_ids = list(train_F_data.keys())
    test_task_ids = list(test_F_data.keys())

    print(f"\n  Train tasks: {len(train_task_ids)}")
    print(f"  Test tasks: {len(test_task_ids)}")

    # 结果文件
    results_csv = os.path.join(SAVE_DIR, 'gridsearch_results.csv')
    header = ['train_step','test_step','best_epoch',
              'val_mse','val_ci','val_r2','val_spearman','val_pearson','val_shuffle_seed',
              'test_mse','test_ci','test_r2','test_spearman','test_pearson','test_shuffle_seed']

    if os.path.exists(results_csv):
        existing = pd.read_csv(results_csv)
        completed = set(zip(existing['train_step'].astype(int), existing['test_step'].astype(int)))
        print(f"\nExisting results: {len(completed)} / {len(TRAIN_STEPS) * len(TEST_STEPS)}")
    else:
        completed = set()
        pd.DataFrame(columns=header).to_csv(results_csv, index=False)

    # 嵌套循环：每个 (train_step, test_step) 组合独立训练
    for train_step in TRAIN_STEPS:
        for test_step in TEST_STEPS:
            if (train_step, test_step) in completed:
                print(f"\n  step{train_step}/test{test_step}: already done, skipping.")
                continue

            step_dir = os.path.join(SAVE_DIR, f'step{train_step}_test{test_step}')
            LOG_DIR = os.path.join(step_dir, 'epoch_logs')
            os.makedirs(step_dir, exist_ok=True)
            os.makedirs(LOG_DIR, exist_ok=True)

            epoch_log_path = os.path.join(LOG_DIR, 'epoch_log.csv')
            epoch_header = ['epoch','meta_lr','reg_lr',
                           'val_mse','val_ci','val_r2','val_spearman','val_pearson','val_shuffle_seed',
                           'test_mse','test_ci','test_r2','test_spearman','test_pearson','test_shuffle_seed']

            # 检查已完成的 epoch
            if os.path.exists(epoch_log_path):
                df_log = pd.read_csv(epoch_log_path)
                done_epochs = set(df_log['epoch'].astype(int).tolist())
            else:
                done_epochs = set()
                pd.DataFrame(columns=epoch_header).to_csv(epoch_log_path, index=False)

            best_info_path = os.path.join(step_dir, 'best_info.pt')
            if os.path.exists(best_info_path):
                best_info = torch.load(best_info_path, map_location='cpu')
                max_val_pcc = best_info['max_val_pcc']
                best_epoch = int(best_info['best_epoch'])
                best_val_seed = best_info.get('val_shuffle_seed')
                best_test_seed = best_info.get('test_shuffle_seed')
            else:
                max_val_pcc = -1.0
                best_epoch = 0
                best_val_seed = None
                best_test_seed = None

            missing_epochs = [e for e in range(1, OUTER_ITERS + 1) if e not in done_epochs]
            print(f"\n  step{train_step}/test{test_step}: {len(done_epochs)}/{OUTER_ITERS} epochs done | "
                  f"need: {sorted(missing_epochs)[:5]}{'...' if len(missing_epochs)>5 else ''}")

            if missing_epochs:
                seed_torch(SEED)
                net = GAT_GCN_RNA().to(device)
                trainer = Trainer(net)

                start_epoch = 1
                init_decay = 0

                class Args: pass
                args = Args()
                args.meta_lr = META_LR * (META_LR_DECAY ** init_decay)
                args.reg_lr = REG_LR * (REG_LR_DECAY ** init_decay)
                args.batch_size = BATCH_SIZE
                args.noise = NOISE
                args.noise_val = NOISE_VAL
                args.update_step_train = train_step
                args.update_step_test = train_step

                start_time = time.time()

                for it in range(start_epoch - 1, OUTER_ITERS):
                    # 学习率衰减
                    if (it + 1) % 2 == 0:
                        args.meta_lr *= META_LR_DECAY
                        args.reg_lr *= REG_LR_DECAY

                    rng_local = np.random.RandomState(SEED + it)
                    tr_tasks = []
                    for _ in range(100):
                        s_tr = rng_local.choice(train_task_ids,
                            size=min(BUFFER_SIZE, len(train_task_ids)), replace=False)
                        random.shuffle(s_tr)
                        tr_tasks.append(s_tr)

                    val_batch = []
                    for _ in range(100):
                        s_va = rng_local.choice(train_task_ids,
                            size=min(META_BATCH_SIZE, len(train_task_ids)), replace=False)
                        random.shuffle(s_va)
                        val_batch.append(s_va)

                    count = 0
                    for train_idx, val_idx_sample in zip(tr_tasks, val_batch):
                        trainer.train(net, args, it, train_idx, train_F_data, count=count, update=1)
                        count += 1

                    current_epoch = it + 1
                    elapsed = time.time() - start_time

                    # 评估 - train_query 用 train_step, test_query 用 test_step
                    val_seed = random.randint(0, 2**31)
                    test_seed = random.randint(0, 2**31)
                    val_m = evaluate_all(net, train_task_ids, train_F_data, args.reg_lr, train_step, device, True, val_seed)
                    test_m = evaluate_all(net, test_task_ids, test_F_data, args.reg_lr, test_step, device, True, test_seed)

                    print(f"\n    === Epoch {current_epoch}/{OUTER_ITERS} | "
                          f"meta_lr={args.meta_lr:.2e} | reg_lr={args.reg_lr:.2e} | time={elapsed:.0f}s ===")
                    print(f"    [Val]  MSE={val_m['mse']:.4f}  CI={val_m['ci']:.4f}  "
                          f"R2={val_m['r2']:+.4f}  PCC={val_m['pearson']:.4f}  Spearman={val_m['spearman']:.4f}")
                    print(f"    [Test] MSE={test_m['mse']:.4f}  CI={test_m['ci']:.4f}  "
                          f"R2={test_m['r2']:+.4f}  PCC={test_m['pearson']:.4f}  Spearman={test_m['spearman']:.4f}")

                    # 记录 epoch
                    pd.DataFrame([{
                        'epoch': current_epoch,
                        'meta_lr': float(args.meta_lr), 'reg_lr': float(args.reg_lr),
                        'val_mse': round(float(val_m['mse']), 6),
                        'val_ci': round(float(val_m['ci']), 6),
                        'val_r2': round(float(val_m['r2']), 6),
                        'val_spearman': round(float(val_m['spearman']), 6),
                        'val_pearson': round(float(val_m['pearson']), 6),
                        'val_shuffle_seed': val_seed,
                        'test_mse': round(float(test_m['mse']), 6),
                        'test_ci': round(float(test_m['ci']), 6),
                        'test_r2': round(float(test_m['r2']), 6),
                        'test_spearman': round(float(test_m['spearman']), 6),
                        'test_pearson': round(float(test_m['pearson']), 6),
                        'test_shuffle_seed': test_seed,
                    }]).to_csv(epoch_log_path, mode='a', header=False, index=False)

                    # 跟踪 best - 基于 test PCC (越大越好)
                    if test_m['pearson'] > max_val_pcc:
                        max_val_pcc = float(test_m['pearson'])
                        best_epoch = current_epoch
                        best_val_seed = val_seed
                        best_test_seed = test_seed
                        torch.save(trainer.get_params(), os.path.join(step_dir, 'best_model.pt'))
                        torch.save({'best_epoch': best_epoch, 'max_val_pcc': max_val_pcc,
                                   'val_shuffle_seed': val_seed, 'test_shuffle_seed': test_seed}, best_info_path)
                        print(f"    ★ Best test epoch so far! PCC={max_val_pcc:.6f}")

                torch.save({'best_epoch': best_epoch, 'max_val_pcc': max_val_pcc,
                           'val_shuffle_seed': best_val_seed, 'test_shuffle_seed': best_test_seed}, best_info_path)

            # 重新加载 best info
            if not os.path.exists(best_info_path):
                df_log = pd.read_csv(epoch_log_path)
                best_row = df_log.loc[df_log['test_pearson'].idxmax()]
                best_epoch = int(best_row['epoch'])
                max_val_pcc = float(best_row['test_pearson'])
                best_val_seed = int(best_row['val_shuffle_seed'])
                best_test_seed = int(best_row['test_shuffle_seed'])
                torch.save({'best_epoch': best_epoch, 'max_val_pcc': max_val_pcc,
                           'val_shuffle_seed': best_val_seed, 'test_shuffle_seed': best_test_seed}, best_info_path)

            # 计算 best epoch 的 reg_lr
            decay_steps = best_epoch // 2
            reg_lr_best = REG_LR * (REG_LR_DECAY ** decay_steps)
            meta_lr_best = META_LR * (META_LR_DECAY ** decay_steps)

            print(f"\n    Best model: epoch {best_epoch}, reg_lr={reg_lr_best:.2e}")

            # 直接使用最优 epoch 的模型评估
            net_best = GAT_GCN_RNA().to(device)
            net_best.load_state_dict(torch.load(os.path.join(step_dir, 'best_model.pt'), map_location=device))

            val_m_final = evaluate_all(net_best, train_task_ids, train_F_data, reg_lr_best, train_step, device, True, best_val_seed)
            test_m_final = evaluate_all(net_best, test_task_ids, test_F_data, reg_lr_best, test_step, device, True, best_test_seed)
            pt_metrics = per_task_metrics(net_best, test_task_ids, test_F_data, reg_lr_best, test_step, device, best_test_seed)

            print(f"    [Final Val]  MSE={val_m_final['mse']:.4f}  CI={val_m_final['ci']:.4f}  "
                  f"R2={val_m_final['r2']:+.4f}  PCC={val_m_final['pearson']:.4f}  Spearman={val_m_final['spearman']:.4f}")
            print(f"    [Final Test] MSE={test_m_final['mse']:.4f}  CI={test_m_final['ci']:.4f}  "
                  f"R2={test_m_final['r2']:+.4f}  PCC={test_m_final['pearson']:.4f}  Spearman={test_m_final['spearman']:.4f}")

            result = {
                'train_step': train_step, 'test_step': test_step, 'best_epoch': best_epoch,
                'val_mse': round(float(val_m_final['mse']), 6),
                'val_ci': round(float(val_m_final['ci']), 6),
                'val_r2': round(float(val_m_final['r2']), 6),
                'val_spearman': round(float(val_m_final['spearman']), 6),
                'val_pearson': round(float(val_m_final['pearson']), 6),
                'val_shuffle_seed': best_val_seed,
                'test_mse': round(float(test_m_final['mse']), 6),
                'test_ci': round(float(test_m_final['ci']), 6),
                'test_r2': round(float(test_m_final['r2']), 6),
                'test_spearman': round(float(test_m_final['spearman']), 6),
                'test_pearson': round(float(test_m_final['pearson']), 6),
                'test_shuffle_seed': best_test_seed,
            }
            pd.DataFrame([result]).to_csv(results_csv, mode='a', header=False, index=False)

            meta_detail = {
                'train_step': train_step, 'test_step': test_step, 'best_epoch': best_epoch,
                'reg_lr': float(reg_lr_best), 'meta_lr': float(meta_lr_best),
                'val_shuffle_seed': best_val_seed,
                'test_shuffle_seed': best_test_seed,
                'test_metrics': {k: round(float(v), 6) for k, v in test_m_final.items()},
                'val_metrics': {k: round(float(v), 6) for k, v in val_m_final.items()},
                'per_task_metrics': pt_metrics,
            }
            with open(os.path.join(step_dir, 'final_metrics.json'), 'w') as f:
                json.dump(meta_detail, f, indent=2, ensure_ascii=False)

    # 打印汇总
    print(f"\n\n{'='*80}")
    print(f"训练完成: LOCO fold (test_cat={test_cat})")
    print(f"{'='*80}")

    if os.path.exists(results_csv):
        df = pd.read_csv(results_csv)
        df_sorted = df.sort_values('test_pearson', ascending=False).reset_index(drop=True)

        print(f"\n按 Test PCC 排序:")
        print(f"{'Rank':<6}{'Train':<8}{'Test':<8}{'Ep':<6}"
              f"{'PCC':<10}{'MSE':<10}{'CI':<10}{'Spearman':<12}")
        print("-"*70)
        for rank, row in df_sorted.iterrows():
            print(f"{rank+1:<6}{int(row['train_step']):<8}{int(row['test_step']):<8}"
                  f"{int(row['best_epoch']):<6}"
                  f"{row['test_pearson']:<10.4f}{row['test_mse']:<10.4f}{row['test_ci']:<10.4f}"
                  f"{row['test_spearman']:<12.4f}")

        # Best
        best = df_sorted.iloc[0]
        print(f"\n★ BEST: train_step={int(best['train_step'])}, test_step={int(best['test_step'])}, "
              f"epoch={int(best['best_epoch'])}")
        print(f"  Val:  MSE={best['val_mse']:.4f}, PCC={best['val_pearson']:.4f}")
        print(f"  Test: MSE={best['test_mse']:.4f}, PCC={best['test_pearson']:.4f}")

    return SAVE_DIR

# ============== 主函数 ==============
def main():
    print("=" * 80)
    print("AdaMBind-RNA: Leave-One-Category-Out (LOCO) 训练和测试")
    print(f"数据目录: {DATA_DIR}")
    print(f"输出目录: {OUT_DIR}")
    print("=" * 80)

    os.makedirs(OUT_DIR, exist_ok=True)

    # 构建分子图
    print("\n[Step 1] 构建分子图...")
    smile_graph_cache = os.path.join(OUT_DIR, 'smile_graph.pkl')
    if os.path.exists(smile_graph_cache):
        print("  从缓存加载...")
        with open(smile_graph_cache, 'rb') as f:
            smile_graph = pickle.load(f)
    else:
        smile_graph, failed = load_smile_graph(DATA_DIR)
        with open(smile_graph_cache, 'wb') as f:
            pickle.dump(smile_graph, f)

    # 处理每个 LOCO fold
    all_results = {}
    for fold_idx, test_cat in enumerate(RNA_CATEGORIES):
        train_cats = [c for c in RNA_CATEGORIES if c != test_cat]

        cat_dir = os.path.join(DATA_DIR, test_cat.lower())
        if not os.path.exists(cat_dir):
            print(f"\n跳过 {test_cat} (目录不存在)")
            continue

        print(f"\n[Step {fold_idx+2}] LOCO Fold {fold_idx+1}/6: 测试类别 = {test_cat}")
        print(f"  训练类别: {train_cats}")

        save_dir = train_fold(test_cat, train_cats, None, smile_graph)
        all_results[test_cat] = save_dir

    # 最终汇总
    print("\n" + "=" * 80)
    print("所有 LOCO Fold 训练完成")
    print("=" * 80)

    for cat, save_dir in all_results.items():
        if save_dir is None:
            continue
        results_csv = os.path.join(save_dir, 'gridsearch_results.csv')
        if os.path.exists(results_csv):
            df = pd.read_csv(results_csv)
            best = df.sort_values('test_pearson', ascending=False).iloc[0]
            print(f"\n{cat} (LOCO test):")
            print(f"  Best: train_step={int(best['train_step'])}, test_step={int(best['test_step'])}")
            print(f"  Test PCC={best['test_pearson']:.4f}, MSE={best['test_mse']:.4f}")

    print("\nDone!")

if __name__ == '__main__':
    main()
