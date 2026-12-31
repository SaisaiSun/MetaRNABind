#!/usr/bin/env python3
"""
AdaMBind-RNA Grid Search for cold_mole data:
  Train: cold_mole1,2,4,5
  Val/Test: cold_mole3
  使用 GAT_GCN_RNA 模型
  20 epochs, no early stopping
  Grid search: train_step × test_step
  test_shuffle_seed 不固定
  评估时同步保存预测结果
"""
import sys, os, json, time, copy, random
import numpy as np
import warnings; warnings.filterwarnings('ignore')
import torch
import pandas as pd
from utils.load_tasks import load_tasks
import torch.nn as nn

from model.trainer import Trainer
from model.gat_gcn_rna import GAT_GCN_RNA

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

ROOT      = '.'
DATA_DIR  = os.path.join(ROOT, 'data', 'processed', 'cold_mole')
BASE_SAVE = os.path.join(ROOT, 'runs', 'training/cold_mole3')
os.makedirs(BASE_SAVE, exist_ok=True)

# Hyperparameters
SEED            = 2
OUTER_ITERS     = 20
META_LR         = 5e-5
REG_LR          = 5e-5
BATCH_SIZE      = 8
META_BATCH_SIZE = 4
BUFFER_SIZE     = 20
NOISE           = 0
NOISE_VAL       = 0.2
META_LR_DECAY   = 0.95
REG_LR_DECAY    = 0.90
TRAIN_STEPS     = [3, 5, 10]
TEST_STEPS      = [3, 5, 10]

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

def evaluate_all_with_predictions(net, task_ids, F_data, reg_lr, update_step, device,
                                  shuffle_support=True, shuffle_seed=None):
    """评估并同步返回每个task的labels和predictions"""
    all_l, all_p = [], []
    per_task = {}
    for tid in task_ids:
        l, p = evaluate_task(net, F_data[tid][0], F_data[tid][1],
                             reg_lr, update_step, device, shuffle_support, shuffle_seed)
        all_l.extend(l); all_p.extend(p)
        per_task[tid] = {'labels': l.tolist(), 'predictions': p.tolist()}
    all_l = np.array(all_l, dtype=np.float64)
    all_p = np.array(all_p, dtype=np.float64)
    return {
        'mse': mse(all_l, all_p), 'ci': ci(all_l, all_p),
        'r2': rsquare(all_l, all_p), 'pearson': pearson(all_l, all_p),
        'spearman': spearman(all_l, all_p),
    }, per_task

def per_task_metrics(net, task_ids, F_data, reg_lr, update_step, device, shuffle_seed):
    res = {}
    for tid in task_ids:
        l, p = evaluate_task(net, F_data[tid][0], F_data[tid][1],
                             reg_lr, update_step, device, True, shuffle_seed)
        res[tid] = {
            'n_support': len(F_data[tid][0]), 'n_query': len(F_data[tid][1]),
            'MSE': round(float(mse(l, p)), 6), 'RMSE': round(float(np.sqrt(mse(l, p))), 6),
            'R2': round(float(rsquare(l, p)), 6), 'CI': round(float(ci(l, p)), 6),
            'PCC': round(float(pearson(l, p)), 6), 'Spearman': round(float(spearman(l, p)), 6),
        }
    return res

# ── load data ──────────────────────────────────────────────────────
print("[1] Loading data...")
with open(os.path.join(DATA_DIR, 'cold_mole_tasks.npz'), 'rb') as f:
    F_data = load_tasks(f)

all_tasks = list(F_data.keys())

# 训练集：cold_mole1,2,4,5
train_task_ids = [t for t in all_tasks if any(t.startswith(f'cold_mole{i}_') for i in [1, 2, 4, 5])]
# 验证集和测试集：cold_mole3
val_task_ids   = [t for t in all_tasks if t.startswith('cold_mole3_')]
test_task_ids  = val_task_ids  # val和test相同

print(f"  Train (cold_mole1,2,4,5): {len(train_task_ids)} tasks")
print(f"  Val/Test (cold_mole3): {len(val_task_ids)} tasks")

# 打印数据集统计
print("\n数据集统计:")
print("-" * 70)
for mole_id in range(1, 6):
    mole_tasks = [t for t in all_tasks if t.startswith(f'cold_mole{mole_id}_')]
    if mole_tasks:
        total_support = sum(len(F_data[t][0]) for t in mole_tasks)
        total_query = sum(len(F_data[t][1]) for t in mole_tasks)
        print(f"  cold_mole{mole_id}: {len(mole_tasks)} tasks, {total_support} support, {total_query} query")

# Validation pool
va_pool = train_task_ids
print(f"  Val pool: {len(va_pool)} tasks")

# ── results tracking ─────────────────────────────────────────────────
results_csv = os.path.join(BASE_SAVE, 'gridsearch_results.csv')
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

for train_step in TRAIN_STEPS:
    SAVE_DIR = os.path.join(BASE_SAVE, f'step{train_step}')
    CKPT_DIR = os.path.join(SAVE_DIR, 'ckpt_epoch')
    LOG_DIR  = os.path.join(SAVE_DIR, 'epoch_logs')
    PRED_DIR = os.path.join(SAVE_DIR, 'predictions')
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR,  exist_ok=True)
    os.makedirs(LOG_DIR,  exist_ok=True)
    os.makedirs(PRED_DIR,  exist_ok=True)

    epoch_log_path = os.path.join(LOG_DIR, 'epoch_log.csv')
    epoch_header = ['epoch','meta_lr','reg_lr',
                    'val_mse','val_ci','val_r2','val_spearman','val_pearson','val_shuffle_seed',
                    'test_mse','test_ci','test_r2','test_spearman','test_pearson','test_shuffle_seed']

    step_done_tests = {t: os.path.exists(os.path.join(SAVE_DIR, f'final_metrics_teststep{t}.json'))
                       for t in TEST_STEPS}
    if all(step_done_tests.values()):
        print(f"\n{'='*70}")
        print(f"step{train_step}: ALL test_step evaluations done, skipping.")
        print(f"{'='*70}")
        continue

    if os.path.exists(epoch_log_path):
        df_log = pd.read_csv(epoch_log_path)
        done_epochs = set(df_log['epoch'].astype(int).tolist())
    else:
        done_epochs = set()
        pd.DataFrame(columns=epoch_header).to_csv(epoch_log_path, index=False)

    best_info_path = os.path.join(SAVE_DIR, 'best_info.pt')
    if os.path.exists(best_info_path):
        best_info = torch.load(best_info_path, map_location='cpu')
        min_val_loss = best_info['min_val_loss']
        best_epoch   = int(best_info['best_epoch'])
    else:
        min_val_loss = 100.0
        best_epoch   = 0

    missing_epochs = [e for e in range(1, OUTER_ITERS + 1) if e not in done_epochs]
    print(f"\n{'='*70}")
    print(f"TRAIN STEP = {train_step} | {len(done_epochs)}/{OUTER_ITERS} epochs done | "
          f"need: {sorted(missing_epochs)[:5]}{'...' if len(missing_epochs)>5 else ''}")
    print(f"{'='*70}")

    if missing_epochs:
        seed_torch(SEED)
        net     = GAT_GCN_RNA().to(device)
        trainer = Trainer(net)

        if done_epochs:
            last_ep = max(done_epochs)
            ckpt_path = os.path.join(CKPT_DIR, f'ckpt_epoch{last_ep}.pt')
            saved_params = torch.load(ckpt_path, map_location=device)
            net.load_state_dict(saved_params)
            trainer.init_params = copy.deepcopy(saved_params)
            print(f"  Resumed from epoch {last_ep}")

        start_epoch = max(done_epochs) + 1 if done_epochs else 1
        init_decay  = (start_epoch - 1) // 2

        class Args: pass
        args = Args()
        args.meta_lr = META_LR * (META_LR_DECAY ** init_decay)
        args.reg_lr  = REG_LR  * (REG_LR_DECAY  ** init_decay)
        args.batch_size = BATCH_SIZE
        args.noise      = NOISE
        args.noise_val  = NOISE_VAL
        args.update_step_train = train_step
        args.update_step_test  = train_step

        start_time = time.time()

        for it in range(start_epoch - 1, OUTER_ITERS):
            if (it + 1) % 2 == 0:
                args.meta_lr *= META_LR_DECAY
                args.reg_lr  *= REG_LR_DECAY

            rng_local = np.random.RandomState(SEED + it)
            tr_tasks = []
            for _ in range(100):
                s_tr = rng_local.choice(train_task_ids,
                    size=min(BUFFER_SIZE, len(train_task_ids)), replace=False)
                random.shuffle(s_tr)
                tr_tasks.append(s_tr)

            val_batch = []
            for _ in range(100):
                s_va = rng_local.choice(va_pool, size=min(META_BATCH_SIZE, len(va_pool)), replace=False)
                random.shuffle(s_va)
                val_batch.append(s_va)

            count = 0
            for train_idx, val_idx_sample in zip(tr_tasks, val_batch):
                trainer.train(net, args, it, train_idx, F_data, count=count, update=1)
                count += 1

            current_epoch = it + 1
            elapsed = time.time() - start_time

            val_seed  = random.randint(0, 2**31)
            test_seed = random.randint(0, 2**31)
            val_m  = evaluate_all(net, val_task_ids,  F_data, args.reg_lr, train_step, device, True, val_seed)
            test_m = evaluate_all(net, test_task_ids, F_data, args.reg_lr, train_step, device, True, test_seed)

            print(f"\n  === Epoch {current_epoch}/{OUTER_ITERS} | "
                  f"meta_lr={args.meta_lr:.2e} | reg_lr={args.reg_lr:.2e} | time={elapsed:.0f}s ===")
            print(f"  [Val]  MSE={val_m['mse']:.4f}  CI={val_m['ci']:.4f}  "
                  f"R2={val_m['r2']:+.4f}  PCC={val_m['pearson']:.4f}  Spearman={val_m['spearman']:.4f}")
            print(f"  [Test] MSE={test_m['mse']:.4f}  CI={test_m['ci']:.4f}  "
                  f"R2={test_m['r2']:+.4f}  PCC={test_m['pearson']:.4f}  Spearman={test_m['spearman']:.4f}")

            ckpt_path = os.path.join(CKPT_DIR, f'ckpt_epoch{current_epoch}.pt')
            torch.save(trainer.get_params(), ckpt_path)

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

            if val_m['mse'] < min_val_loss:
                min_val_loss = float(val_m['mse'])
                best_epoch   = current_epoch
                torch.save(trainer.get_params(), os.path.join(SAVE_DIR, 'best_model.pt'))
                torch.save({'best_epoch': best_epoch, 'min_val_loss': min_val_loss,
                            'val_shuffle_seed': val_seed, 'test_shuffle_seed': test_seed}, best_info_path)
                print(f"  ★ Best val epoch so far! MSE={min_val_loss:.6f}")

        torch.save({'best_epoch': best_epoch, 'min_val_loss': min_val_loss}, best_info_path)

    # ── Reload best info ─────────────────────────────────────────────
    if not os.path.exists(best_info_path):
        df_log = pd.read_csv(epoch_log_path)
        best_row = df_log.loc[df_log['val_mse'].idxmin()]
        best_epoch   = int(best_row['epoch'])
        min_val_loss = float(best_row['val_mse'])
        val_seed_final = int(best_row['val_shuffle_seed'])
        test_seed_final = int(best_row['test_shuffle_seed'])
        torch.save({'best_epoch': best_epoch, 'min_val_loss': min_val_loss,
                    'val_shuffle_seed': val_seed_final, 'test_shuffle_seed': test_seed_final}, best_info_path)
    else:
        best_info = torch.load(best_info_path, map_location='cpu')
        best_epoch = int(best_info['best_epoch'])
        min_val_loss = float(best_info['min_val_loss'])
        val_seed_final = int(best_info.get('val_shuffle_seed', random.randint(0, 2**31)))
        test_seed_final = int(best_info.get('test_shuffle_seed', random.randint(0, 2**31)))

    net_best = GAT_GCN_RNA().to(device)
    net_best.load_state_dict(torch.load(os.path.join(SAVE_DIR, 'best_model.pt'), map_location=device))

    decay_steps   = best_epoch // 2
    reg_lr_best   = REG_LR  * (REG_LR_DECAY  ** decay_steps)
    meta_lr_best  = META_LR * (META_LR_DECAY ** decay_steps)

    print(f"\n  Best model: epoch {best_epoch}, reg_lr={reg_lr_best:.2e}")

    # ── Evaluate with all test_steps ─────────────────────────────────
    for test_step in TEST_STEPS:
        if (train_step, test_step) in completed:
            print(f"  step{train_step}/test{test_step}: already done, skipping.")
            continue
        print(f"\n  --- Evaluating best model (epoch {best_epoch}) with test_step={test_step} ---")

        test_seed_run = random.randint(0, 2**31)
        val_seed_run  = random.randint(0, 2**31)

        val_m_final,  val_ptask  = evaluate_all_with_predictions(net_best, val_task_ids,  F_data, reg_lr_best, test_step, device, True, val_seed_run)
        test_m_final, test_ptask = evaluate_all_with_predictions(net_best, test_task_ids, F_data, reg_lr_best, test_step, device, True, test_seed_run)
        pt_metrics = per_task_metrics(net_best, test_task_ids, F_data, reg_lr_best, test_step, device, test_seed_run)

        print(f"  [Val]  MSE={val_m_final['mse']:.4f}  CI={val_m_final['ci']:.4f}  "
              f"R2={val_m_final['r2']:+.4f}  PCC={val_m_final['pearson']:.4f}  Spearman={val_m_final['spearman']:.4f}")
        print(f"  [Test] MSE={test_m_final['mse']:.4f}  CI={test_m_final['ci']:.4f}  "
              f"R2={test_m_final['r2']:+.4f}  PCC={test_m_final['pearson']:.4f}  Spearman={test_m_final['spearman']:.4f}")

        result = {
            'train_step': train_step, 'test_step': test_step, 'best_epoch': best_epoch,
            'val_mse': round(float(val_m_final['mse']), 6),
            'val_ci': round(float(val_m_final['ci']), 6),
            'val_r2': round(float(val_m_final['r2']), 6),
            'val_spearman': round(float(val_m_final['spearman']), 6),
            'val_pearson': round(float(val_m_final['pearson']), 6),
            'val_shuffle_seed': val_seed_run,
            'test_mse': round(float(test_m_final['mse']), 6),
            'test_ci': round(float(test_m_final['ci']), 6),
            'test_r2': round(float(test_m_final['r2']), 6),
            'test_spearman': round(float(test_m_final['spearman']), 6),
            'test_pearson': round(float(test_m_final['pearson']), 6),
            'test_shuffle_seed': test_seed_run,
        }
        pd.DataFrame([result]).to_csv(results_csv, mode='a', header=False, index=False)

        # 同步保存预测结果
        # JSON: 每个task的labels和predictions
        pred_json = {
            'train_step': train_step, 'test_step': test_step, 'best_epoch': best_epoch,
            'test_shuffle_seed': test_seed_run,
            'val_shuffle_seed': val_seed_run,
            'aggregate_metrics': {
                'val': {k: round(float(v), 6) for k, v in val_m_final.items()},
                'test': {k: round(float(v), 6) for k, v in test_m_final.items()},
            },
            'per_task': {}
        }
        for tid in test_task_ids:
            pred_json['per_task'][tid] = {
                'labels': test_ptask[tid]['labels'],
                'predictions': test_ptask[tid]['predictions'],
                'metrics': pt_metrics[tid],
            }
        pred_json_path = os.path.join(PRED_DIR, f'predictions_train{train_step}_test{test_step}_seed{test_seed_run}.json')
        with open(pred_json_path, 'w') as f:
            json.dump(pred_json, f, indent=2, ensure_ascii=False)

        # CSV: 扁平化格式
        csv_rows = []
        for tid in test_task_ids:
            for i, (lbl, prd) in enumerate(zip(test_ptask[tid]['labels'], test_ptask[tid]['predictions'])):
                csv_rows.append({
                    'task_id': tid,
                    'sample_idx': i,
                    'true_pKd': lbl,
                    'pred_pKd': prd,
                    'error': prd - lbl,
                })
        pred_df = pd.DataFrame(csv_rows)
        pred_csv_path = os.path.join(PRED_DIR, f'predictions_train{train_step}_test{test_step}_seed{test_seed_run}.csv')
        pred_df.to_csv(pred_csv_path, index=False)

        print(f"  Predictions saved: {pred_json_path}")
        print(f"                   {pred_csv_path}")

        meta_detail = {
            'train_step': train_step, 'test_step': test_step, 'best_epoch': best_epoch,
            'reg_lr': float(reg_lr_best), 'meta_lr': float(meta_lr_best),
            'val_shuffle_seed': val_seed_run,
            'test_shuffle_seed': test_seed_run,
            'test_metrics': {k: round(float(v), 6) for k, v in test_m_final.items()},
            'val_metrics':  {k: round(float(v), 6) for k, v in val_m_final.items()},
            'per_task_metrics': pt_metrics,
        }
        with open(os.path.join(SAVE_DIR, f'final_metrics_teststep{test_step}.json'), 'w') as f:
            json.dump(meta_detail, f, indent=2, ensure_ascii=False)

# ── final summary ────────────────────────────────────────────────────
print(f"\n\n{'='*80}")
print("GRID SEARCH SUMMARY (cold_mole1,2,4,5→train, cold_mole3→val_test)")
print(f"{'='*80}")

if os.path.exists(results_csv):
    df = pd.read_csv(results_csv)

    df_sorted_pcc = df.sort_values('test_pearson', ascending=False).reset_index(drop=True)

    print(f"\nRanking by TEST PCC (highest first):")
    print(f"{'Rank':<6}{'Train':<8}{'Test':<8}{'Ep':<6}"
          f"{'PCC':<10}{'MSE':<10}{'CI':<10}{'Spearman':<12}")
    print("-"*70)
    for rank, row in df_sorted_pcc.iterrows():
        print(f"{rank+1:<6}{int(row['train_step']):<8}{int(row['test_step']):<8}"
              f"{int(row['best_epoch']):<6}"
              f"{row['test_pearson']:<10.4f}{row['test_mse']:<10.4f}{row['test_ci']:<10.4f}"
              f"{row['test_spearman']:<12.4f}")

    df_sorted_mse = df.sort_values('test_mse').reset_index(drop=True)

    print(f"\nRanking by TEST MSE (lowest first):")
    print(f"{'Rank':<6}{'Train':<8}{'Test':<8}{'Ep':<6}"
          f"{'PCC':<10}{'MSE':<10}{'CI':<10}{'Spearman':<12}")
    print("-"*70)
    for rank, row in df_sorted_mse.iterrows():
        print(f"{rank+1:<6}{int(row['train_step']):<8}{int(row['test_step']):<8}"
              f"{int(row['best_epoch']):<6}"
              f"{row['test_pearson']:<10.4f}{row['test_mse']:<10.4f}{row['test_ci']:<10.4f}"
              f"{row['test_spearman']:<12.4f}")

    best_pcc = df_sorted_pcc.iloc[0]
    print(f"\n{'='*70}")
    print(f"★ BEST (by Test PCC): train_step={int(best_pcc['train_step'])}, test_step={int(best_pcc['test_step'])}, "
          f"epoch={int(best_pcc['best_epoch'])}")
    print(f"  Val  MSE={best_pcc['val_mse']:.4f}  CI={best_pcc['val_ci']:.4f}  "
          f"PCC={best_pcc['val_pearson']:.4f}  Spearman={best_pcc['val_spearman']:.4f}")
    print(f"  Test MSE={best_pcc['test_mse']:.4f}  CI={best_pcc['test_ci']:.4f}  "
          f"PCC={best_pcc['test_pearson']:.4f}  Spearman={best_pcc['test_spearman']:.4f}")
    print(f"  Val shuffle seed:  {int(best_pcc['val_shuffle_seed'])}")
    print(f"  Test shuffle seed: {int(best_pcc['test_shuffle_seed'])}")

    print(f"\nPCC Matrix (train_step × test_step):")
    m_pcc = df.pivot(index='train_step', columns='test_step', values='test_pearson')
    print(m_pcc.to_string())

    print(f"\nMSE Matrix (train_step × test_step):")
    m_mse = df.pivot(index='train_step', columns='test_step', values='test_mse')
    print(m_mse.to_string())

    df.to_csv(results_csv, index=False)

print(f"\nResults: {results_csv}")
print("Done!")
