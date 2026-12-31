#!/usr/bin/env python3
"""
AdaMBind-RNA Ablation-2: Supervised Pre-train
==============================================
评估 MAML 的"学会学习"能力 vs 简单的"监督预训练+微调"范式。
做法：把 MAML 的 meta-learning 循环替换为标准监督学习——
      把所有训练任务的数据混在一起，当作一个大的有监督任务来预训练模型；
      然后同样在测试任务的 support 集上微调，再评查询集。

数据集：R-SIM (train→val→test), 与 train_rsim_molecule_only.py 完全一致

修正：统一 train_step × test_step grid，与 ABL-1/ABL-3 保持一致
"""
import sys, os, json, time, copy, random
import numpy as np
import warnings; warnings.filterwarnings('ignore')
import torch
import pandas as pd
from utils.load_tasks import load_tasks
import torch.nn as nn

from model.gat_gcn_rna import GAT_GCN_RNA

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

ROOT      = '.'
DATA_DIR  = os.path.join(ROOT, 'data', 'processed', 'rsim')
BASE_SAVE = os.path.join(ROOT, 'runs', 'training/rsim_supervised')
os.makedirs(BASE_SAVE, exist_ok=True)


# ─────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────
def mse(y_true, y_pred): return np.mean((y_true - y_pred) ** 2)

def ci(y_true, y_pred):
    n = len(y_true); s1 = s2 = 0.0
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


# ─────────────────────────────────────────────────────────────────
# 评估函数
# ─────────────────────────────────────────────────────────────────
def evaluate_task(net, support_data, query_data, reg_lr, update_step, device,
                  shuffle_support=True, shuffle_seed=None):
    from torch_geometric.loader import DataLoader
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


def evaluate_all(net, task_ids, F_data, reg_lr, update_step, device,
                 shuffle_support=True, shuffle_seed=None):
    all_l, all_p = [], []
    for tid in task_ids:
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
        l, p = evaluate_task(net, F_data[tid][0], F_data[tid][1],
                             reg_lr, update_step, device, True, shuffle_seed)
        res[tid] = {
            'n_support': len(F_data[tid][0]), 'n_query': len(F_data[tid][1]),
            'MSE': round(float(mse(l, p)), 6),
            'RMSE': round(float(np.sqrt(mse(l, p))), 6),
            'R2': round(float(rsquare(l, p)), 6),
            'CI': round(float(ci(l, p)), 6),
            'PCC': round(float(pearson(l, p)), 6),
            'Spearman': round(float(spearman(l, p)), 6),
        }
    return res


# ─────────────────────────────────────────────────────────────────
# 超参数（与 MAML 训练脚本保持一致）
# ─────────────────────────────────────────────────────────────────
SEED            = 2
SUP_LR          = 5e-5          # supervised pre-train learning rate
REG_LR          = 5e-5          # fine-tune learning rate (same as inner-loop lr in MAML)
BATCH_SIZE      = 8             # pre-train batch size
TRAIN_STEPS     = [3, 5, 10]    # grid: 监督学习训练 epochs 数
TEST_STEPS      = [3, 5, 10]    # grid: 评估时的 fine-tune 步数
LR_DECAY        = 0.95          # learning rate decay per 2 epochs


# ─────────────────────────────────────────────────────────────────
# 加载数据
# ─────────────────────────────────────────────────────────────────
print("[1] Loading data...")
with open(os.path.join(DATA_DIR, 'rsim_tasks.npz'), 'rb') as f:
    F_data = load_tasks(f)

train_task_ids = [t.strip() for t in open(os.path.join(DATA_DIR, 'rsim_train_tasks.txt'))]
val_task_ids   = [t.strip() for t in open(os.path.join(DATA_DIR, 'rsim_val_tasks.txt'))]
test_task_ids  = [t.strip() for t in open(os.path.join(DATA_DIR, 'rsim_test_tasks.txt'))]

train_task_ids = [t for t in train_task_ids if t in F_data]
val_task_ids   = [t for t in val_task_ids   if t in F_data]
test_task_ids  = [t for t in test_task_ids  if t in F_data]

print(f"  Train: {len(train_task_ids)} tasks")
print(f"  Val:   {len(val_task_ids)} tasks")
print(f"  Test:  {len(test_task_ids)} tasks")


# ─────────────────────────────────────────────────────────────────
# Supervised Pre-train 实验（train_step × test_step grid）
# ─────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print(f"ABL-2: Supervised Pre-train | 替换 MAML 为标准监督学习")
print(f"  在所有 train tasks 上做联合监督学习 N epochs → 用 best model 在各 test_step 评估")
print(f"  seed={SEED}")
print(f"{'='*70}")

results_csv = os.path.join(BASE_SAVE, 'gridsearch_results.csv')
header = ['train_step','test_step','best_sup_epoch',
          'val_mse','val_ci','val_r2','val_spearman','val_pearson','val_shuffle_seed',
          'test_mse','test_ci','test_r2','test_spearman','test_pearson','test_shuffle_seed']

if os.path.exists(results_csv):
    existing = pd.read_csv(results_csv)
    completed = set(zip(existing['train_step'].astype(int), existing['test_step'].astype(int)))
    print(f"\nExisting results: {len(completed)} / {len(TRAIN_STEPS) * len(TEST_STEPS)}")
else:
    completed = set()
    pd.DataFrame(columns=header).to_csv(results_csv, index=False)

from torch_geometric.loader import DataLoader as PyGLoader

# 收集所有 train 数据
all_train_data = []
for tid in train_task_ids:
    all_train_data.extend(F_data[tid][0])
    all_train_data.extend(F_data[tid][1])
print(f"  Total train samples: {len(all_train_data)}")

for train_step in TRAIN_STEPS:
    SAVE_DIR = os.path.join(BASE_SAVE, f'step{train_step}')
    LOG_DIR  = os.path.join(SAVE_DIR, 'epoch_logs')
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    # 检查该 train_step 是否已完成所有 test_step 评估
    done_tests = {t: os.path.exists(os.path.join(SAVE_DIR, f'final_metrics_teststep{t}.json'))
                  for t in TEST_STEPS}
    if all(done_tests.values()):
        print(f"\nstep{train_step}: ALL test_step evaluations done, skipping.")
        continue

    print(f"\n{'='*60}")
    print(f"train_step={train_step}")
    print(f"{'='*60}")

    # ── Step 1: 联合监督学习 train_step epochs ─────────────────────
    seed_torch(SEED)
    net = GAT_GCN_RNA().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=SUP_LR)
    loss_fn   = nn.MSELoss()

    rng_train = np.random.RandomState(SEED)
    rng_train.shuffle(all_train_data)
    train_loader = PyGLoader(all_train_data, batch_size=BATCH_SIZE, shuffle=True)

    best_val_mse = float('inf')
    best_epoch   = 0
    best_state    = None

    epoch_log_path = os.path.join(LOG_DIR, 'sup_epoch_log.csv')
    log_header = ['epoch','sup_lr','train_loss',
                  'val_mse','val_ci','val_r2','val_spearman','val_pearson','val_shuffle_seed',
                  'test_mse','test_ci','test_r2','test_spearman','test_pearson','test_shuffle_seed']
    if not os.path.exists(epoch_log_path):
        pd.DataFrame(columns=log_header).to_csv(epoch_log_path, index=False)

    print(f"  Supervised pre-training for {train_step} epochs...")
    current_lr = SUP_LR

    for ep in range(1, train_step + 1):
        if ep > 1:
            current_lr *= LR_DECAY
            for pg in optimizer.param_groups:
                pg['lr'] = current_lr

        net.train()
        epoch_loss = 0.0
        count = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            output = net(batch)
            loss = loss_fn(output, batch.y.view(-1, 1).float().to(device))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            count += 1
        avg_loss = epoch_loss / max(count, 1)

        # 每 epoch 末在 val 上评一次（固定用 test_step=5 作为选择依据）
        val_seed = random.randint(0, 2**31)
        val_m = evaluate_all(net, val_task_ids, F_data, REG_LR, 5, device, True, val_seed)

        test_seed = random.randint(0, 2**31)
        test_m = evaluate_all(net, test_task_ids, F_data, REG_LR, 5, device, True, test_seed)

        marker = ""
        if val_m['mse'] < best_val_mse:
            best_val_mse = val_m['mse']
            best_epoch = ep
            best_state = copy.deepcopy(net.state_dict())
            marker = " ★"

        print(f"  SupEp {ep:2d}/{train_step} | lr={current_lr:.2e} | "
              f"loss={avg_loss:.4f} | Val MSE={val_m['mse']:.4f} R2={val_m['r2']:+.4f}{marker}")

        pd.DataFrame([{
            'epoch': ep, 'sup_lr': float(current_lr), 'train_loss': round(avg_loss, 6),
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

    # 保存最优模型
    torch.save(best_state, os.path.join(SAVE_DIR, 'best_sup_model.pt'))

    # ── Step 2: 用最优模型，在所有 test_step 上做最终评估 ───────────
    net_best = GAT_GCN_RNA().to(device)
    net_best.load_state_dict(best_state)

    for test_step in TEST_STEPS:
        if done_tests[test_step]:
            print(f"\n  test_step={test_step}: already done, skipping.")
            continue

        print(f"\n  --- Evaluating with test_step={test_step} (best epoch={best_epoch}) ---")
        val_seed_final = random.randint(0, 2**31)
        val_m_final = evaluate_all(net_best, val_task_ids, F_data, REG_LR, test_step, device, True, val_seed_final)

        test_seed_final = random.randint(0, 2**31)
        test_m_final = evaluate_all(net_best, test_task_ids, F_data, REG_LR, test_step, device, True, test_seed_final)

        pt_metrics = per_task_metrics(net_best, test_task_ids, F_data, REG_LR, test_step, device, test_seed_final)

        print(f"  [Val]  MSE={val_m_final['mse']:.4f}  CI={val_m_final['ci']:.4f}  "
              f"R2={val_m_final['r2']:+.4f}  PCC={val_m_final['pearson']:.4f}  Spearman={val_m_final['spearman']:.4f}")
        print(f"  [Test] MSE={test_m_final['mse']:.4f}  CI={test_m_final['ci']:.4f}  "
              f"R2={test_m_final['r2']:+.4f}  PCC={test_m_final['pearson']:.4f}  Spearman={test_m_final['spearman']:.4f}")

        result = {
            'train_step': train_step,
            'test_step': test_step,
            'best_sup_epoch': best_epoch,
            'val_mse': round(float(val_m_final['mse']), 6),
            'val_ci': round(float(val_m_final['ci']), 6),
            'val_r2': round(float(val_m_final['r2']), 6),
            'val_spearman': round(float(val_m_final['spearman']), 6),
            'val_pearson': round(float(val_m_final['pearson']), 6),
            'val_shuffle_seed': val_seed_final,
            'test_mse': round(float(test_m_final['mse']), 6),
            'test_ci': round(float(test_m_final['ci']), 6),
            'test_r2': round(float(test_m_final['r2']), 6),
            'test_spearman': round(float(test_m_final['spearman']), 6),
            'test_pearson': round(float(test_m_final['pearson']), 6),
            'test_shuffle_seed': test_seed_final,
        }
        pd.DataFrame([result]).to_csv(results_csv, mode='a', header=False, index=False)

        meta_detail = {
            'train_step': train_step,
            'test_step': test_step,
            'best_sup_epoch': best_epoch,
            'sup_lr': float(SUP_LR),
            'reg_lr': float(REG_LR),
            'val_shuffle_seed': val_seed_final,
            'test_shuffle_seed': test_seed_final,
            'test_metrics': {k: round(float(v), 6) for k, v in test_m_final.items()},
            'val_metrics': {k: round(float(v), 6) for k, v in val_m_final.items()},
            'per_task_metrics': pt_metrics,
            'ablation': 'Ablation-2: Supervised Pre-train (replace MAML with standard supervised learning)',
            'method': 'Joint supervised training on all train tasks → fine-tune on val/test support → evaluate',
        }
        with open(os.path.join(SAVE_DIR, f'final_metrics_teststep{test_step}.json'), 'w') as f:
            json.dump(meta_detail, f, indent=2, ensure_ascii=False)


# ── final summary ────────────────────────────────────────────────────
print(f"\n\n{'='*80}")
print("ABL-2 SUMMARY: Supervised Pre-train (R-SIM)")
print(f"{'='*80}")

if os.path.exists(results_csv):
    df = pd.read_csv(results_csv)
    df['key'] = list(zip(df['train_step'], df['test_step']))
    df = df.drop_duplicates(subset='key', keep='last')
    df = df.drop(columns='key')

    print(f"\nResults (sorted by Test PCC):")
    print(f"{'Train':<8}{'Test':<8}{'SupEp':<8}{'MSE':<10}{'CI':<10}{'PCC':<10}{'Spearman':<12}")
    print("-"*66)
    for _, row in df.sort_values('test_pearson', ascending=False).iterrows():
        print(f"{int(row['train_step']):<8}{int(row['test_step']):<8}{int(row['best_sup_epoch']):<8}"
              f"{row['test_mse']:<10.4f}{row['test_ci']:<10.4f}{row['test_pearson']:<10.4f}{row['test_spearman']:<12.4f}")

    # PCC matrix
    print(f"\nPCC Matrix (train_step × test_step):")
    m_pcc = df.drop_duplicates(subset=['train_step','test_step']).pivot(
        index='train_step', columns='test_step', values='test_pearson')
    print(m_pcc.to_string())

    # MSE matrix
    print(f"\nMSE Matrix (train_step × test_step):")
    m_mse = df.drop_duplicates(subset=['train_step','test_step']).pivot(
        index='train_step', columns='test_step', values='test_mse')
    print(m_mse.to_string())

    print(f"\nResults saved to: {results_csv}")
print("Done!")
