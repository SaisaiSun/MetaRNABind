#!/usr/bin/env python3
"""RNA-blind fold 5. Reconstructed from the 3-split trainer and filtered run
configuration (35 training, 8 validation and 8 test tasks, 20 epochs).
"""
import sys, os, json, time
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import random
import torch
import pandas as pd
from utils.load_tasks import load_tasks
from model.trainer import Trainer
from model.gat_gcn_rna import GAT_GCN_RNA

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ─────────────────────────────────────────────────────────────────
# 路径配置
# ─────────────────────────────────────────────────────────────────
ROOT       = '.'
DATA_DIR   = os.path.join(ROOT, 'data', 'processed', 'cold_rna')
SAVE_DIR   = os.path.join(ROOT, 'runs', 'training/cold_rna5')
CKPT_DIR   = os.path.join(SAVE_DIR, 'ckpt_epoch')
LOG_DIR    = os.path.join(SAVE_DIR, 'epoch_logs')
os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(CKPT_DIR,  exist_ok=True)
os.makedirs(LOG_DIR,    exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# 超参数
# ─────────────────────────────────────────────────────────────────
SEED            = 2            # 全局随机种子
OUTER_ITERS     = 20          # meta-epochs
UPDATE_STEP_TRAIN = 3         # inner-loop 微调步数（原来10→改为3，防止过拟合）
UPDATE_STEP_TEST  = 5         # 测试时微调步数（原来10→改为5）
META_LR         = 5e-5        # 原来1e-5，提高5倍防止参数锁死
REG_LR          = 5e-5         # 原来1e-4，降低2倍减少单个task过拟合
BATCH_SIZE      = 8            # 每个 epoch 采样的 task 数
META_BATCH_SIZE = 4            # meta-validation 采样的 task 数
BUFFER_SIZE     = 20           # 从中采样 meta-batch 的 task 池大小
NOISE           = 0
NOISE_VAL       = 0.2
GNNS            = 'gat_gcn_rna'
NUMS            = 5
EARLY_STOP_PATIENCE = OUTER_ITERS + 1  # Match the archived full training schedule.
META_LR_DECAY   = 0.95         # meta_lr 衰减率（原来0.86→改为0.95，更平缓）
REG_LR_DECAY    = 0.90         # reg_lr 衰减率（原来0.76→改为0.90，更平缓）

def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

seed_torch(SEED)

# ─────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────
def mse(y_true, y_pred):   return np.mean((y_true - y_pred) ** 2)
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
def pearson(y_true, y_pred): return np.corrcoef(y_true, y_pred)[0,1]
def spearman(y_true, y_pred):
    from scipy.stats import spearmanr
    return spearmanr(y_true, y_pred).correlation

# ─────────────────────────────────────────────────────────────────
# 评估函数（支持 fine-tune 后在 query 上预测）
# ─────────────────────────────────────────────────────────────────
def evaluate_task(net, support_data, query_data, reg_lr, update_step, device,
                  shuffle_support=True, shuffle_seed=None):
    """在单个 task 上做 support fine-tune 后在 query 上预测"""
    from torch_geometric.loader import DataLoader
    import torch.nn as nn

    net_local = GAT_GCN_RNA()
    net_local.load_state_dict(net.state_dict())
    net_local.to(device)

    optimizer = torch.optim.Adam(net_local.parameters(), lr=reg_lr)
    loss_fn   = nn.MSELoss()

    if shuffle_support:
        rng = np.random.RandomState(shuffle_seed if shuffle_seed is not None else random.randint(0, 2**31))
        support_idx = list(range(len(support_data)))
        rng.shuffle(support_idx)
        support_ordered = [support_data[i] for i in support_idx]
    else:
        support_ordered = support_data

    s_loader = DataLoader(support_data, batch_size=2, shuffle=shuffle_support)
    for _iter in range(update_step):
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
    preds  = np.concatenate(preds)
    labels = np.concatenate(labels)
    return labels, preds

def evaluate_tasks(net, task_ids, F_data, reg_lr, update_step, device,
                   shuffle_support=True, shuffle_seed=None):
    """对多个 tasks 评估，返回聚合指标"""
    all_labels, all_preds = [], []
    for tid in task_ids:
        labels, preds = evaluate_task(
            net, F_data[tid][0], F_data[tid][1],
            reg_lr, update_step, device,
            shuffle_support=shuffle_support, shuffle_seed=shuffle_seed)
        all_labels.extend(labels)
        all_preds.extend(preds)
    all_labels = np.array(all_labels, dtype=np.float64)
    all_preds  = np.array(all_preds,  dtype=np.float64)
    return {
        'mse':     mse(all_labels, all_preds),
        'ci':      ci(all_labels, all_preds),
        'r2':      rsquare(all_labels, all_preds),
        'pearson': pearson(all_labels, all_preds),
        'spearman': spearman(all_labels, all_preds),
    }

def collect_task_predictions(net, task_ids, F_data, reg_lr, update_step, device,
                             shuffle_support=True, shuffle_seed=None):
    """收集每个 task 的详细预测结果"""
    all_rows = []
    for tid in task_ids:
        labels, preds = evaluate_task(
            net, F_data[tid][0], F_data[tid][1],
            reg_lr, update_step, device,
            shuffle_support=shuffle_support, shuffle_seed=shuffle_seed)
        for i, (lbl, prd) in enumerate(zip(labels, preds)):
            all_rows.append({
                'target_rna_id': tid,
                'sample_idx': i,
                'true_pKd': round(float(lbl), 4),
                'pred_pKd': round(float(prd), 4),
                'error':    round(float(prd) - float(lbl), 4),
            })
    return all_rows

# ─────────────────────────────────────────────────────────────────
# 主训练
# ─────────────────────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print(f"AdaMBind-RNA MAML | cold_rna 3/1/1 split")
print(f"  gnn={GNNS} | seed={SEED} | outer_iters={OUTER_ITERS}")
print(f"  update_step_train={UPDATE_STEP_TRAIN} | update_step_test={UPDATE_STEP_TEST}")
print(f"  save_dir={SAVE_DIR}")
print(f"{'=' * 70}\n")

# ── 加载数据 ───────────────────────────────────────────────────
print("[1] 加载预处理数据...")
with open(os.path.join(DATA_DIR, 'cold_rna1_2_5_tasks.npz'), 'rb') as f:
    F_data = load_tasks(f)

train_task_ids = [t.strip() for t in open(os.path.join(DATA_DIR, 'cold_rna5_train_tasks.txt'))]
val_task_ids   = [t.strip() for t in open(os.path.join(DATA_DIR, 'cold_rna5_val_tasks.txt'))]
test_task_ids  = [t.strip() for t in open(os.path.join(DATA_DIR, 'cold_rna5_test_tasks.txt'))]
train_task_ids = [t for t in train_task_ids if t in F_data]
val_task_ids   = [t for t in val_task_ids   if t in F_data]
test_task_ids  = [t for t in test_task_ids  if t in F_data]

print(f"  总 tasks: {len(F_data)}")
print(f"  训练集 ({len(train_task_ids)} tasks)")
print(f"  验证集 ({len(val_task_ids)} tasks)")
print(f"  测试集 ({len(test_task_ids)} tasks)")

# ── 模型 & Trainer ─────────────────────────────────────────────
print(f"\n[2] 初始化模型: {GNNS}")
net     = GAT_GCN_RNA().to(device)
trainer = Trainer(net)

# 构造 args 对象（兼容 Trainer）
class Args:
    pass
args = Args()
args.meta_lr           = META_LR
args.reg_lr            = REG_LR
args.update_step_train = UPDATE_STEP_TRAIN
args.update_step_test  = UPDATE_STEP_TEST
args.batch_size        = BATCH_SIZE
args.noise            = NOISE
args.noise_val         = NOISE_VAL

# ── 训练 ───────────────────────────────────────────────────────
print(f"\n[3] Meta-training ({OUTER_ITERS} epochs)...")

# epoch 日志
epoch_log_path = os.path.join(LOG_DIR, 'epoch_log.csv')
header = ['epoch', 'meta_lr', 'reg_lr',
          'val_mse','val_ci','val_r2','val_spearman','val_pearson',
          'val_shuffle_seed',
          'test_mse','test_ci','test_r2','test_spearman','test_pearson',
          'test_shuffle_seed']
pd.DataFrame(columns=header).to_csv(epoch_log_path, index=False)

# 保存训练配置
config = {
    'seed': SEED, 'outer_iters': OUTER_ITERS,
    'update_step_train': UPDATE_STEP_TRAIN,
    'update_step_test': UPDATE_STEP_TEST,
    'meta_lr': META_LR, 'reg_lr': REG_LR,
    'batch_size': BATCH_SIZE,
    'meta_batch_size': META_BATCH_SIZE,
    'buffer_size': BUFFER_SIZE,
    'noise': NOISE, 'noise_val': NOISE_VAL,
    'n_train_tasks': len(train_task_ids),
    'n_val_tasks': len(val_task_ids),
    'n_test_tasks': len(test_task_ids),
    'train_task_ids': train_task_ids,
    'val_task_ids': val_task_ids,
    'test_task_ids': test_task_ids,
}
with open(os.path.join(SAVE_DIR, 'train_config.json'), 'w') as f:
    json.dump(config, f, indent=2, ensure_ascii=False)

min_val_loss = 100.0
best_epoch   = 0
patience_counter = 0
epoch_ckpts  = {}
start_time   = time.time()

for it in range(OUTER_ITERS):
    # 每 2 个 epoch 学习率衰减（更平缓）
    if (it + 1) % 2 == 0:
        args.meta_lr *= META_LR_DECAY    # 0.95
        args.reg_lr  *= REG_LR_DECAY     # 0.90

    # ── 采样 meta-batch（从训练 tasks 中）──────────────────
    rng_local = np.random.RandomState(SEED + it)

    # meta-training batch
    tr_tasks = []
    for _ in range(100):
        s_tr = rng_local.choice(train_task_ids, size=BUFFER_SIZE, replace=False)
        random.shuffle(s_tr)
        tr_tasks.append(s_tr)

    # meta-validation batch（从训练 tasks 中采样，与 val/test 不同）
    val_batch = []
    va_tasks_pool = [t for t in train_task_ids if t not in val_task_ids and t not in test_task_ids]
    if len(va_tasks_pool) < META_BATCH_SIZE:
        va_tasks_pool = train_task_ids
    for _ in range(100):
        s_va = rng_local.choice(va_tasks_pool, size=META_BATCH_SIZE, replace=False)
        random.shuffle(s_va)
        val_batch.append(s_va)

    # ── MAML training ──────────────────────────────────────
    count = 0
    for train_idx, val_idx_sample in zip(tr_tasks, val_batch):
        trainer.train(net, args, it, train_idx, F_data, count=count, update=1)
        count += 1

    current_epoch = it + 1
    elapsed = time.time() - start_time

    print(f"\n  === Epoch {current_epoch}/{OUTER_ITERS} | "
          f"meta_lr={args.meta_lr:.2e} | reg_lr={args.reg_lr:.2e} | "
          f"time={elapsed:.0f}s ===")

    # ── 验证集评估（shuffle seed 随机）─────────────────────
    current_val_shuffle_seed = random.randint(0, 2**31)
    val_metrics = evaluate_tasks(
        net, val_task_ids, F_data,
        reg_lr=args.reg_lr, update_step=UPDATE_STEP_TEST,
        device=device, shuffle_support=True,
        shuffle_seed=current_val_shuffle_seed)

    # ── 测试集评估（shuffle seed 随机）─────────────────────
    current_test_shuffle_seed = random.randint(0, 2**31)
    test_metrics = evaluate_tasks(
        net, test_task_ids, F_data,
        reg_lr=args.reg_lr, update_step=UPDATE_STEP_TEST,
        device=device, shuffle_support=True,
        shuffle_seed=current_test_shuffle_seed)

    print(f"  [Val]  MSE={val_metrics['mse']:.4f}  CI={val_metrics['ci']:.4f}  "
          f"R2={val_metrics['r2']:+.4f}  Spearman={val_metrics['spearman']:.4f}  "
          f"(shuffle_seed={current_val_shuffle_seed})")
    print(f"  [Test] MSE={test_metrics['mse']:.4f}  CI={test_metrics['ci']:.4f}  "
          f"R2={test_metrics['r2']:+.4f}  Spearman={test_metrics['spearman']:.4f}  "
          f"(shuffle_seed={current_test_shuffle_seed})")

    # ── 保存 checkpoint ─────────────────────────────────────
    ckpt_name = f'cold_rna_{GNNS}_{NUMS}_{SEED}_epoch{current_epoch}.pt'
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
    torch.save(trainer.get_params(), ckpt_path)
    epoch_ckpts[current_epoch] = ckpt_path

    # ── 记录 epoch 日志 ─────────────────────────────────────
    row = {
        'epoch': current_epoch,
        'meta_lr': float(args.meta_lr),
        'reg_lr':  float(args.reg_lr),
        'val_mse':  round(float(val_metrics['mse']), 6),
        'val_ci':   round(float(val_metrics['ci']), 6),
        'val_r2':   round(float(val_metrics['r2']), 6),
        'val_spearman': round(float(val_metrics['spearman']), 6),
        'val_pearson':  round(float(val_metrics['pearson']), 6),
        'val_shuffle_seed': current_val_shuffle_seed,
        'test_mse':  round(float(test_metrics['mse']), 6),
        'test_ci':   round(float(test_metrics['ci']), 6),
        'test_r2':   round(float(test_metrics['r2']), 6),
        'test_spearman': round(float(test_metrics['spearman']), 6),
        'test_pearson':  round(float(test_metrics['pearson']), 6),
        'test_shuffle_seed': current_test_shuffle_seed,
    }
    pd.DataFrame([row]).to_csv(epoch_log_path, mode='a', header=False, index=False)

    # ── 保存最优模型 & 早停 ──────────────────────────────────
    if val_metrics['mse'] < min_val_loss:
        min_val_loss = val_metrics['mse']
        best_epoch   = current_epoch
        patience_counter = 0
        torch.save(trainer.get_params(), os.path.join(SAVE_DIR, 'best_model.pt'))
        print(f"  ★ Best val epoch! MSE={min_val_loss:.6f}")
    else:
        patience_counter += 1
        print(f"  No improvement ({patience_counter}/{EARLY_STOP_PATIENCE})")
        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\n*** Early stopping at epoch {current_epoch}, best was epoch {best_epoch} ***")
            break

# ── 最终汇总 ───────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print(f"训练完成！最优验证 epoch: {best_epoch}, MSE={min_val_loss:.6f}")
print(f"{'=' * 70}")

# ════════════════════════════════════════════════════════════════
# 在最佳模型上重新评估（分别保存验证集和测试集预测）
# ════════════════════════════════════════════════════════════════
print(f"\n[4] 在最佳模型 (epoch {best_epoch}) 上评估...")
net_best = GAT_GCN_RNA().to(device)
net_best.load_state_dict(torch.load(os.path.join(SAVE_DIR, 'best_model.pt'), map_location=device))

# ── 验证集评估 + 预测 ────────────────────────────────────────
final_val_shuffle_seed = random.randint(0, 2**31)
print(f"  验证集 shuffle_seed = {final_val_shuffle_seed}")

final_val_metrics = evaluate_tasks(
    net_best, val_task_ids, F_data,
    reg_lr=REG_LR, update_step=UPDATE_STEP_TEST,
    device=device, shuffle_support=True,
    shuffle_seed=final_val_shuffle_seed)

val_pred_rows = collect_task_predictions(
    net_best, val_task_ids, F_data,
    reg_lr=REG_LR, update_step=UPDATE_STEP_TEST,
    device=device, shuffle_support=True,
    shuffle_seed=final_val_shuffle_seed)

df_val_preds = pd.DataFrame(val_pred_rows)
df_val_preds.to_csv(os.path.join(SAVE_DIR, 'val_predictions.csv'), index=False)
print(f"  验证集预测已保存: val_predictions.csv")

# ── 测试集评估 + 预测 ────────────────────────────────────────
final_test_shuffle_seed = random.randint(0, 2**31)
print(f"  测试集 shuffle_seed = {final_test_shuffle_seed}")

final_test_metrics = evaluate_tasks(
    net_best, test_task_ids, F_data,
    reg_lr=REG_LR, update_step=UPDATE_STEP_TEST,
    device=device, shuffle_support=True,
    shuffle_seed=final_test_shuffle_seed)

test_pred_rows = collect_task_predictions(
    net_best, test_task_ids, F_data,
    reg_lr=REG_LR, update_step=UPDATE_STEP_TEST,
    device=device, shuffle_support=True,
    shuffle_seed=final_test_shuffle_seed)

df_test_preds = pd.DataFrame(test_pred_rows)
df_test_preds.to_csv(os.path.join(SAVE_DIR, 'test_predictions.csv'), index=False)
print(f"  测试集预测已保存: test_predictions.csv")

# ── 打印最终结果 ───────────────────────────────────────────────
print(f"\n{'=' * 70}")
print(f"验证集最终结果 (shuffle_seed={final_val_shuffle_seed}):")
print(f"  MSE:      {final_val_metrics['mse']:.4f}")
print(f"  RMSE:     {np.sqrt(final_val_metrics['mse']):.4f}")
print(f"  R²:       {final_val_metrics['r2']:+.4f}")
print(f"  CI:       {final_val_metrics['ci']:.4f}")
print(f"  PCC:      {final_val_metrics['pearson']:.4f}")
print(f"  Spearman: {final_val_metrics['spearman']:.4f}")

print(f"\n测试集最终结果 (shuffle_seed={final_test_shuffle_seed}):")
print(f"  MSE:      {final_test_metrics['mse']:.4f}")
print(f"  RMSE:     {np.sqrt(final_test_metrics['mse']):.4f}")
print(f"  R²:       {final_test_metrics['r2']:+.4f}")
print(f"  CI:       {final_test_metrics['ci']:.4f}")
print(f"  PCC:      {final_test_metrics['pearson']:.4f}")
print(f"  Spearman: {final_test_metrics['spearman']:.4f}")
print(f"{'=' * 70}")

# ── 保存元信息 ─────────────────────────────────────────────────
final_meta = {
    'best_epoch':          best_epoch,
    'best_val_mse':        float(min_val_loss),
    'final_val_shuffle_seed':   final_val_shuffle_seed,
    'final_test_shuffle_seed':  final_test_shuffle_seed,
    'val_metrics': {
        'MSE':      round(float(final_val_metrics['mse']), 6),
        'RMSE':     round(float(np.sqrt(final_val_metrics['mse'])), 6),
        'R2':       round(float(final_val_metrics['r2']), 6),
        'CI':       round(float(final_val_metrics['ci']), 6),
        'PCC':      round(float(final_val_metrics['pearson']), 6),
        'Spearman': round(float(final_val_metrics['spearman']), 6),
    },
    'test_metrics': {
        'MSE':      round(float(final_test_metrics['mse']), 6),
        'RMSE':     round(float(np.sqrt(final_test_metrics['mse'])), 6),
        'R2':       round(float(final_test_metrics['r2']), 6),
        'CI':       round(float(final_test_metrics['ci']), 6),
        'PCC':      round(float(final_test_metrics['pearson']), 6),
        'Spearman': round(float(final_test_metrics['spearman']), 6),
    },
}
with open(os.path.join(SAVE_DIR, 'final_metrics.json'), 'w') as f:
    json.dump(final_meta, f, indent=2)

print(f"\n所有结果已保存到: {SAVE_DIR}")
print(f"{'=' * 70}")
