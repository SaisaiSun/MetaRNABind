#!/usr/bin/env python3
"""获取rsima测试集的详细预测结果"""
import os, random, json
from utils.load_tasks import load_tasks
import numpy as np
import torch
import torch.nn as nn

from model.gat_gcn_rna import GAT_GCN_RNA

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

ROOT = '.'
DATA_DIR = os.path.join(ROOT, 'data', 'processed', 'rsim')
MODEL_DIR = os.path.join(ROOT, 'runs', 'rsim')
os.makedirs(MODEL_DIR, exist_ok=True)

# 配置
TRAIN_STEP = 5
TEST_STEP = 5
BEST_EPOCH = 14
REG_LR = 2.3914845000000007e-05
TEST_SHUFFLE_SEED = 812603705
torch.manual_seed(int(os.environ.get("METARNABIND_SEED", "2")))  # Release default for dropout

# 加载F_data
print("[1] Loading data...")
with open(os.path.join(DATA_DIR, 'rsim_tasks.npz'), 'rb') as f:
    F_data = load_tasks(f)

# 加载测试任务
test_task_ids = [t.strip() for t in open(os.path.join(DATA_DIR, 'rsim_test_tasks.txt'))]
test_task_ids = [t for t in test_task_ids if t in F_data]
print(f"  Test tasks: {test_task_ids}")

# 加载模型
print("[2] Loading model...")
net = GAT_GCN_RNA().to(device)
net.load_state_dict(torch.load(os.environ.get('METARNABIND_CHECKPOINT', 'weights/rsim.pt'), map_location=device))
net.eval()

def evaluate_task(net, support_data, query_data, reg_lr, update_step, device, shuffle_seed):
    from torch_geometric.loader import DataLoader
    net_local = GAT_GCN_RNA()
    net_local.load_state_dict(net.state_dict())
    net_local.to(device)
    optimizer = torch.optim.Adam(net_local.parameters(), lr=reg_lr)
    loss_fn = nn.MSELoss()

    rng = np.random.RandomState(shuffle_seed)
    idx = list(range(len(support_data)))
    rng.shuffle(idx)
    support_ordered = [support_data[i] for i in idx]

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

# 获取每个任务的详细预测
print("[3] Getting predictions...")
all_results = {}
all_labels, all_preds = [], []

for tid in test_task_ids:
    labels, preds = evaluate_task(net, F_data[tid][0], F_data[tid][1], 
                                 REG_LR, TEST_STEP, device, TEST_SHUFFLE_SEED)
    all_results[tid] = {
        'task_name': tid,
        'n_support': len(F_data[tid][0]),
        'n_query': len(F_data[tid][1]),
        'labels': labels.tolist(),
        'predictions': preds.tolist()
    }
    all_labels.extend(labels)
    all_preds.extend(preds)

all_labels = np.array(all_labels)
all_preds = np.array(all_preds)

# 计算总体指标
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
def pearson(y_true, y_pred): return np.corrcoef(y_true, y_pred)[0,1]

overall_mse = mse(all_labels, all_preds)
overall_ci = ci(all_labels, all_preds)
overall_pcc = pearson(all_labels, all_preds)

print("\n" + "="*80)
print("总体指标")
print("="*80)
print(f"MSE: {overall_mse:.6f}")
print(f"CI:  {overall_ci:.6f}")
print(f"PCC: {overall_pcc:.6f}")

print("\n" + "="*80)
print("详细预测结果（按任务分组）")
print("="*80)

for tid in test_task_ids:
    r = all_results[tid]
    task_labels = np.array(r['labels'])
    task_preds = np.array(r['predictions'])
    task_pcc = pearson(task_labels, task_preds) if len(task_labels) > 1 else 0
    
    print(f"\n任务: {tid} (n_support={r['n_support']}, n_query={r['n_query']}, PCC={task_pcc:.4f})")
    print("-" * 50)
    print(f"{'样本':<6}{'真实值':<12}{'预测值':<12}{'误差':<12}")
    print("-" * 50)
    for i in range(len(r['labels'])):
        error = r['predictions'][i] - r['labels'][i]
        print(f"{i+1:<6}{r['labels'][i]:<12.4f}{r['predictions'][i]:<12.4f}{error:<12.4f}")

# 保存详细结果到CSV
import pandas as pd
rows = []
for tid in test_task_ids:
    r = all_results[tid]
    for i in range(len(r['labels'])):
        rows.append({
            'task_id': tid,
            'sample_id': i + 1,
            'true_value': r['labels'][i],
            'predicted_value': r['predictions'][i],
            'error': r['predictions'][i] - r['labels'][i]
        })

df = pd.DataFrame(rows)
csv_path = os.path.join(MODEL_DIR, 'rsim_predictions.csv')
df.to_csv(csv_path, index=False)
print(f"\n详细结果已保存至: {csv_path}")

# 打印汇总CSV
print("\n" + "="*80)
print("汇总CSV预览")
print("="*80)
print(df.to_string(index=False))
