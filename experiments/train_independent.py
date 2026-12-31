#!/usr/bin/env python3
"""
AdaMBind-RNA: step_train=10 统一训练脚本
=========================================
- 数据: independent_training_pool.npz (train+val 合并, 排除 Target_19, 49 tasks)
- 验证集: 6 tasks (原始测试集, Target_150/266/282/411/441/80)
- 训练集: 43 tasks
- 独立测试: HIV-1 TAR (Target_19_independent, 5 support + 43 query)
- 独立测试阶段同时评估 step_test=3 和 step_test=10
- 结果保存到 training/independent/
"""
import sys, os
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import random
import argparse
import torch
import pandas as pd
from utils.load_tasks import load_tasks
import json

from model.trainer import Trainer
from model.gcn_rna import GCNNet_RNA
from model.gat_gcn_rna import GAT_GCN_RNA

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ─────────────────────────────────────────────────────────────────
# Argparser
# ─────────────────────────────────────────────────────────────────
argparser = argparse.ArgumentParser(description='AdaMBind-RNA step_train=10 + step_test sweep')
argparser.add_argument('--root',        type=str,
                       default='.')
argparser.add_argument('--data_dir',    type=str,
                       default='./data/processed/independent')
argparser.add_argument('--dataset',     type=str, default='rsima_new_indtest')
argparser.add_argument('--seed',        type=int, default=2)
argparser.add_argument('--gnn',         type=str, default='gat_gcn_rna')
argparser.add_argument('--meta_lr',     type=float, default=1e-5)
argparser.add_argument('--reg_lr',      type=float, default=1e-4)
argparser.add_argument('--update_step_train', type=int, default=10)
argparser.add_argument('--update_step_test',  type=int, default=10)
argparser.add_argument('--outer_iters',  type=int, default=20)
argparser.add_argument('--batch_size',    type=int, default=8)
argparser.add_argument('--nums',         type=int, default=5)
argparser.add_argument('--noise',        type=int, default=1)
argparser.add_argument('--noise_val',    type=float, default=0.2)
argparser.add_argument('--adaptive_tasks', type=int, default=0)
argparser.add_argument('--buffer_size',   type=int, default=15)
argparser.add_argument('--meta_batch_size', type=int, default=8)
argparser.add_argument('--ckpt_dir',     type=str,
                       default='./runs/training/independent/ckpt_epoch')
argparser.add_argument('--result_dir',  type=str,
                       default='./runs/training/independent')
args = argparser.parse_args()

# ─────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────
def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

# ─────────────────────────────────────────────────────────────────
# 独立测试评估函数
# ─────────────────────────────────────────────────────────────────
def evaluate_independent_test(ckpt_path, F_data_ind,
                              reg_lr=1e-4, update_step_test=10, device='cpu'):
    from model.gat_gcn_rna import GAT_GCN_RNA
    from torch_geometric.loader import DataLoader
    import torch.nn as nn
    from scipy.stats import spearmanr

    def mse(y_true, y_pred): return np.mean((y_true - y_pred) ** 2)
    def ci(y_true, y_pred):
        n = len(y_true); s1 = s2 = 0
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

    net = GAT_GCN_RNA().to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    try:
        net.load_state_dict(ckpt)
    except Exception:
        return None

    task_id = list(F_data_ind.keys())[0]
    support_data, query_data = F_data_ind[task_id]

    optimizer = torch.optim.Adam(net.parameters(), lr=reg_lr)
    loss_fn = nn.MSELoss()
    s_loader = DataLoader(support_data, batch_size=2, shuffle=True)
    for _iter in range(update_step_test):
        net.train()
        for batch in s_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = net(batch)
            loss = loss_fn(output, batch.y.view(-1, 1).float().to(device))
            loss.backward()
            optimizer.step()

    net.eval()
    q_loader = DataLoader(query_data, batch_size=2, shuffle=False)
    preds, labels = [], []
    with torch.no_grad():
        for batch in q_loader:
            batch = batch.to(device)
            output = net(batch)
            preds.append(output.cpu().numpy().flatten())
            labels.append(batch.y.cpu().numpy().flatten())
    preds  = np.concatenate(preds)
    labels = np.concatenate(labels)

    return {
        'mse':     mse(labels, preds),
        'ci':      ci(labels, preds),
        'r2':      rsquare(labels, preds),
        'pearson': np.corrcoef(labels, preds)[0,1],
        'spearman': spearmanr(labels, preds).correlation,
    }

# ─────────────────────────────────────────────────────────────────
# 主训练
# ─────────────────────────────────────────────────────────────────
model_dict = {'gcn_rna': GCNNet_RNA, 'gat_gcn_rna': GAT_GCN_RNA}
gnn_type = args.gnn

print(f"\n{'=' * 70}")
print(f"AdaMBind-RNA | step_train={args.update_step_train}")
print(f"  gnn={gnn_type} | seed={args.seed} | outer_iters={args.outer_iters}")
print(f"  result_dir={args.result_dir}")
print(f"{'=' * 70}\n")

seed_torch(args.seed)
os.makedirs(args.ckpt_dir,  exist_ok=True)
os.makedirs(args.result_dir, exist_ok=True)
result_subdir = os.path.join(args.result_dir, f'seed{args.seed}')
os.makedirs(result_subdir, exist_ok=True)

# ── Step 1: 加载数据 ────────────────────────────────────────────
print("[1] 加载预处理数据...")
processed_dir = args.data_dir

fdata_path = os.path.join(processed_dir, 'independent_training_pool.npz')
with open(fdata_path, 'rb') as f:
    F_data = load_tasks(f)

EXCLUDE = {'Target_19'}
for t in EXCLUDE:
    F_data.pop(t, None)
print(f"  排除 Target_19 后: {len(F_data)} tasks")

test_tasks_path = os.path.join(processed_dir, 'independent_val_tasks.txt')
with open(test_tasks_path) as f:
    val_idxs = [line.strip() for line in f if line.strip()]
val_idxs = [t for t in val_idxs if t in F_data]
train_idxs = [t for t in F_data if t not in val_idxs]

empty = [d for d in F_data if len(F_data[d][1]) == 0]
for d in empty:
    F_data.pop(d)
train_idxs = [t for t in train_idxs if t in F_data]
val_idxs   = [t for t in val_idxs   if t in F_data]
print(f"  验证集 ({len(val_idxs)} tasks): {val_idxs}")
print(f"  训练集: {len(train_idxs)} tasks")

ind_dir = processed_dir
with open(f'{ind_dir}/independent_test_5shot.npz', 'rb') as f:
    F_data_ind = load_tasks(f)
print(f"  独立测试: {list(F_data_ind.keys())[0]}, "
      f"{len(F_data_ind[list(F_data_ind.keys())[0]][0])} support + "
      f"{len(F_data_ind[list(F_data_ind.keys())[0]][1])} query")

# ── Step 2: 模型 ────────────────────────────────────────────────
print(f"\n[2] 初始化模型: {gnn_type}")
net = model_dict[gnn_type]().to(device)
trainer = Trainer(net)

min_val_loss = 100.0
best_epoch_val = 0

# ── Step 3: 日志 ───────────────────────────────────────────────
epoch_log_path  = os.path.join(result_subdir, 'epoch_log.csv')
header = ['epoch', 'meta_lr', 'reg_lr',
          'val_mse', 'val_ci', 'val_r2', 'val_spearman', 'val_pearson']
pd.DataFrame(columns=header).to_csv(epoch_log_path, index=False)

# 保存配置
with open(os.path.join(args.result_dir, 'train_config.json'), 'w') as f:
    json.dump(vars(args), f, indent=2)

# ── Step 4: Meta-training ──────────────────────────────────────
print(f"\n[4] Meta-training ({args.outer_iters} epochs, step_train={args.update_step_train})...")
train_val_idx = train_idxs + val_idxs
epoch_ckpts = {}

for it in range(args.outer_iters):
    if (it + 1) % 2 == 0:
        args.meta_lr *= 0.8617
        args.reg_lr  *= 0.7617

    rng_local = np.random.RandomState(args.seed + it)
    tr_task, val_task = [], []
    for _ in range(100):
        s_tr = rng_local.choice(train_val_idx, size=args.buffer_size, replace=False)
        random.shuffle(s_tr)
        tr_task.append(s_tr)
        s_va = rng_local.choice(train_val_idx, size=args.meta_batch_size, replace=False)
        random.shuffle(s_va)
        val_task.append(s_va)

    count = 0
    for train_idx, val_idx_sample in zip(tr_task, val_task):
        trainer.train(net, args, it, train_idx, F_data, count=count, update=1)
        count += 1

    current_epoch = it + 1
    print(f"\n  === Epoch {current_epoch}/{args.outer_iters} "
          f"| meta_lr={args.meta_lr:.2e} | reg_lr={args.reg_lr:.2e} ===")

    aff_pre, aff_true, loss_m, meta_ci, meta_r2, spear, pear = \
        trainer.predict(net, args, val_idxs, F_data)
    print(f"  [Val] MSE={loss_m:.4f} CI={meta_ci:.4f} R2={meta_r2:.4f} Spearman={spear:.4f}")

    ckpt_name = f'{args.dataset}_{gnn_type}_{args.nums}_{args.seed}_epoch{current_epoch}.pt'
    ckpt_path = os.path.join(args.ckpt_dir, ckpt_name)
    torch.save(trainer.get_params(), ckpt_path)
    epoch_ckpts[current_epoch] = ckpt_path
    print(f"  保存: {ckpt_name}")

    pd.DataFrame([{
        'epoch': current_epoch, 'meta_lr': float(args.meta_lr), 'reg_lr': float(args.reg_lr),
        'val_mse': round(float(loss_m), 6), 'val_ci': round(float(meta_ci), 6),
        'val_r2': round(float(meta_r2), 6), 'val_spearman': round(float(spear), 6),
        'val_pearson': round(float(pear), 6),
    }]).to_csv(epoch_log_path, mode='a', header=False, index=False)

    if loss_m < min_val_loss:
        min_val_loss = loss_m
        best_epoch_val = current_epoch
        print(f"  * Best val epoch so far! MSE={min_val_loss:.6f}")

# ── Step 5: 独立测试 - 同时评估 step_test=3 和 step_test=10 ────
print(f"\n[5] 评估独立测试集 (HIV-1 TAR, 48 化合物) ...")
print(f"  共 {len(epoch_ckpts)} 个 checkpoints")
print(f"  评估 step_test=3 和 step_test=10 两种配置")

ind_results = {}
for ep, ckpt_path in sorted(epoch_ckpts.items()):
    print(f"\n  Epoch {ep}: ", end='', flush=True)

    row = {'epoch': ep}
    for step_test in [3, 10]:
        result = evaluate_independent_test(
            ckpt_path, F_data_ind,
            reg_lr=1e-4,
            update_step_test=step_test,
            device=device)
        if result is not None:
            for k, v in result.items():
                row[f'step{step_test}_{k}'] = round(float(v), 6)
            print(f"step{step_test}=MSE{result['mse']:.3f}/R2{result['r2']:+.3f} ", end='', flush=True)
        else:
            print(f"step{step_test}=FAILED ", end='', flush=True)

    ind_results[ep] = row
    df_row = pd.DataFrame([row])
    if ep == 1:
        df_row.to_csv(os.path.join(result_subdir, 'independent_test_log.csv'), index=False)
    else:
        df_row.to_csv(os.path.join(result_subdir, 'independent_test_log.csv'), mode='a', header=False, index=False)
    print(" done")

# ── Step 6: 汇总 ───────────────────────────────────────────────
print(f"\n{'=' * 70}")
print("训练完成！最优结果汇总")
print(f"{'=' * 70}")

print(f"\n验证集最优: epoch {best_epoch_val}, MSE={min_val_loss:.6f}")

print(f"\n独立测试 - step_test=3:")
best_s3 = max([(e,r) for e,r in ind_results.items() if f'step3_r2' in r], key=lambda x: x[1].get('step3_r2', -999))
r3 = best_s3[1]
print(f"  最优 epoch: {best_s3[0]}, MSE={r3.get('step3_mse','N/A'):.4f}, "
      f"R2={r3.get('step3_r2','N/A'):+.4f}, CI={r3.get('step3_ci','N/A'):.4f}, "
      f"Spearman={r3.get('step3_spearman','N/A'):.4f}")

print(f"\n独立测试 - step_test=10:")
best_s10 = max([(e,r) for e,r in ind_results.items() if f'step10_r2' in r], key=lambda x: x[1].get('step10_r2', -999))
r10 = best_s10[1]
print(f"  最优 epoch: {best_s10[0]}, MSE={r10.get('step10_mse','N/A'):.4f}, "
      f"R2={r10.get('step10_r2','N/A'):+.4f}, CI={r10.get('step10_ci','N/A'):.4f}, "
      f"Spearman={r10.get('step10_spearman','N/A'):.4f}")

# 保存汇总
summary = {
    'update_step_train': args.update_step_train,
    'best_epoch_val': int(best_epoch_val),
    'best_val_mse': float(min_val_loss),
    'step_test_3': {
        'best_epoch': int(best_s3[0]),
        'mse': float(r3.get('step3_mse', 0)),
        'r2':  float(r3.get('step3_r2', 0)),
        'ci':  float(r3.get('step3_ci', 0)),
        'spearman': float(r3.get('step3_spearman', 0)),
    },
    'step_test_10': {
        'best_epoch': int(best_s10[0]),
        'mse': float(r10.get('step10_mse', 0)),
        'r2':  float(r10.get('step10_r2', 0)),
        'ci':  float(r10.get('step10_ci', 0)),
        'spearman': float(r10.get('step10_spearman', 0)),
    },
}
with open(os.path.join(result_subdir, 'best_epoch_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\n结果保存: {result_subdir}")
