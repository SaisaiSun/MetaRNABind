#!/usr/bin/env python3
"""
使用 train_cold_rna4 训练的最佳模型，对 cold_rna4 进行详细测试评估。
保存每个 task 的预测结果。
"""
import os, json, random
import numpy as np
import torch
from utils.load_tasks import load_tasks
import pandas as pd
import torch.nn as nn
from torch_geometric.loader import DataLoader

from model.gat_gcn_rna import GAT_GCN_RNA

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# 配置
ROOT = '.'
DATA_DIR = os.path.join(ROOT, 'data', 'processed', 'cold_rna')
SAVE_DIR = os.path.join(ROOT, 'runs', 'cold_rna4')
os.makedirs(SAVE_DIR, exist_ok=True)
CKPT = 'weights/cold_rna4.pt'

# 用户指定的最佳参数
BEST_EPOCH = 3
REG_LR = 4.5e-05
META_LR = 4.75e-05
TEST_STEP = 10
VAL_SHUFFLE_SEED = 860976294
TEST_SHUFFLE_SEED = 98400092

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

def evaluate_task(net, support_data, query_data, reg_lr, update_step, device,
                 shuffle_support=True, shuffle_seed=None):
    """在单个 task 上做 support fine-tune 后在 query 上预测，返回 labels 和 predictions"""
    net_local = GAT_GCN_RNA()
    net_local.load_state_dict(net.state_dict())
    net_local.to(device)
    optimizer = torch.optim.Adam(net_local.parameters(), lr=reg_lr)
    loss_fn   = nn.MSELoss()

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
            loss   = loss_fn(output, batch.y.view(-1, 1).float().to(device))
            loss.backward()
            optimizer.step()

    net_local.eval()
    q_loader = DataLoader(query_data, batch_size=2, shuffle=False)
    preds, labels = [], []
    with torch.no_grad():
        for batch in q_loader:
            batch  = batch.to(device)
            output = net_local(batch)
            preds.append(output.cpu().numpy().flatten())
            labels.append(batch.y.cpu().numpy().flatten())
    return np.concatenate(labels), np.concatenate(preds)

# ── 加载数据 ──────────────────────────────────────────────────────
print("[1] Loading data...")
with open(os.path.join(DATA_DIR, 'cold_rna4_tasks.npz'), 'rb') as f:
    F_data = load_tasks(f)

# cold_rna4 作为测试集
test_task_ids = [t.strip() for t in open(os.path.join(DATA_DIR, 'cold_rna4_test_tasks.txt'))]
test_task_ids = [t for t in test_task_ids if t in F_data]
print(f"  Test tasks (cold_rna4): {len(test_task_ids)}")

# ── 加载最佳模型 ─────────────────────────────────────────────────
print(f"\n[2] Loading best model...")
net_best = GAT_GCN_RNA().to(device)
net_best.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))
print(f"  Model loaded: {CKPT}")

# ── 评估每个 task 并保存详细预测结果 ──────────────────────────────────
print(f"\n[3] Evaluating with test_step={TEST_STEP}, reg_lr={REG_LR}, test_shuffle_seed={TEST_SHUFFLE_SEED}...")

all_predictions = []
all_task_metrics = {}

for tid in test_task_ids:
    labels, preds = evaluate_task(
        net_best, F_data[tid][0], F_data[tid][1],
        REG_LR, TEST_STEP, device, True, TEST_SHUFFLE_SEED
    )
    
    # 保存详细预测
    for i, (lbl, prd) in enumerate(zip(labels, preds)):
        all_predictions.append({
            'target_rna_id': tid,
            'sample_idx': i,
            'true_pKd': round(float(lbl), 4),
            'pred_pKd': round(float(prd), 4),
            'error': round(float(prd - lbl), 4),
            'abs_error': round(float(abs(prd - lbl)), 4)
        })
    
    # 计算每个 task 的指标
    task_mse = mse(labels, preds)
    task_ci = ci(labels, preds)
    task_r2 = rsquare(labels, preds)
    task_pearson = pearson(labels, preds)
    task_spearman = spearman(labels, preds)
    
    all_task_metrics[tid] = {
        'n_support': len(F_data[tid][0]),
        'n_query': len(F_data[tid][1]),
        'MSE': round(float(task_mse), 6),
        'RMSE': round(float(np.sqrt(task_mse)), 6),
        'R2': round(float(task_r2), 6),
        'CI': round(float(task_ci), 6),
        'PCC': round(float(task_pearson), 6),
        'Spearman': round(float(task_spearman), 6)
    }
    print(f"  {tid}: n_sup={len(F_data[tid][0])}, n_que={len(F_data[tid][1])}, "
          f"MSE={task_mse:.4f}, CI={task_ci:.4f}, R2={task_r2:.4f}")

# ── 计算总体指标 ─────────────────────────────────────────────────
all_labels = np.array([p['true_pKd'] for p in all_predictions])
all_preds = np.array([p['pred_pKd'] for p in all_predictions])

overall_metrics = {
    'mse': round(float(mse(all_labels, all_preds)), 6),
    'ci': round(float(ci(all_labels, all_preds)), 6),
    'r2': round(float(rsquare(all_labels, all_preds)), 6),
    'pearson': round(float(pearson(all_labels, all_preds)), 6),
    'spearman': round(float(spearman(all_labels, all_preds)), 6)
}

print(f"\n{'='*60}")
print("Overall Test Metrics (cold_rna4):")
print(f"  MSE:     {overall_metrics['mse']:.6f}")
print(f"  CI:      {overall_metrics['ci']:.6f}")
print(f"  R²:      {overall_metrics['r2']:.6f}")
print(f"  Pearson: {overall_metrics['pearson']:.6f}")
print(f"  Spearman:{overall_metrics['spearman']:.6f}")
print(f"{'='*60}")

# ── 保存预测结果 ─────────────────────────────────────────────────
pred_df = pd.DataFrame(all_predictions)

# 保存 CSV 格式
csv_path = os.path.join(SAVE_DIR, 'cold_rna4_predictions.csv')
pred_df.to_csv(csv_path, index=False)
print(f"\n[4] Saved predictions to: {csv_path}")

# 保存 JSON 格式
json_path = os.path.join(SAVE_DIR, 'cold_rna4_predictions.json')
json_data = {
    'config': {
        'train_step': 10,
        'test_step': TEST_STEP,
        'best_epoch': BEST_EPOCH,
        'reg_lr': REG_LR,
        'meta_lr': META_LR,
        'test_shuffle_seed': TEST_SHUFFLE_SEED,
        'val_shuffle_seed': VAL_SHUFFLE_SEED
    },
    'overall_metrics': overall_metrics,
    'per_task_metrics': all_task_metrics,
    'predictions': all_predictions
}
with open(json_path, 'w') as f:
    json.dump(json_data, f, indent=2, ensure_ascii=False)
print(f"     Saved detailed results to: {json_path}")

# 保存 task 汇总
task_summary = []
for tid in test_task_ids:
    m = all_task_metrics[tid]
    task_summary.append({
        'target_rna_id': tid,
        'n_support': m['n_support'],
        'n_query': m['n_query'],
        'MSE': m['MSE'],
        'RMSE': m['RMSE'],
        'R2': m['R2'],
        'CI': m['CI'],
        'PCC': m['PCC'],
        'Spearman': m['Spearman']
    })
summary_df = pd.DataFrame(task_summary)
summary_path = os.path.join(SAVE_DIR, 'cold_rna4_summary.csv')
summary_df.to_csv(summary_path, index=False)
print(f"     Saved task summary to: {summary_path}")

print(f"\n{'='*60}")
print(f"Done! All results saved to: {SAVE_DIR}")
print(f"{'='*60}")
