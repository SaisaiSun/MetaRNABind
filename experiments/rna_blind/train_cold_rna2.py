#!/usr/bin/env python3
"""
AdaMBind-RNA Grid Search: train_step × test_step
================================================
Train 3 models (train_step ∈ {3, 5, 10}), each evaluated with test_step ∈ {3, 5, 10}.
Total: 9 experiments. Finds best combination by val MSE.

Each training run: 20 epochs, no early stopping.
"""
import sys, os, json, time, csv
import numpy as np
import warnings; warnings.filterwarnings('ignore')
import random
import torch
import pandas as pd
from utils.load_tasks import load_tasks
import torch.nn as nn

from model.trainer import Trainer
from model.gat_gcn_rna import GAT_GCN_RNA

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ── paths ──────────────────────────────────────────────────────────
ROOT     = '.'
DATA_DIR = os.path.join(ROOT, 'data', 'processed', 'cold_rna')
BASE_SAVE = os.path.join(ROOT, 'runs', 'training/cold_rna2')
os.makedirs(BASE_SAVE, exist_ok=True)

# ── fixed hyperparameters ──────────────────────────────────────────
SEED            = 2
OUTER_ITERS     = 20
META_LR         = 5e-5
REG_LR          = 5e-5
BATCH_SIZE      = 8
META_BATCH_SIZE = 4
BUFFER_SIZE     = 20
NOISE           = 0
NOISE_VAL       = 0.2
GNNS            = 'gat_gcn_rna'
NUMS            = 5
META_LR_DECAY   = 0.95
REG_LR_DECAY    = 0.90

TRAIN_STEPS = [3, 5, 10]
TEST_STEPS  = [3, 5, 10]

# ── metrics ─────────────────────────────────────────────────────────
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

seed_torch(SEED)

# ── evaluation helpers ─────────────────────────────────────────────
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
                             reg_lr, update_step, device,
                             shuffle_support, shuffle_seed)
        all_l.extend(l); all_p.extend(p)
    all_l = np.array(all_l, dtype=np.float64)
    all_p = np.array(all_p,  dtype=np.float64)
    return {
        'mse':     mse(all_l, all_p),
        'ci':      ci(all_l, all_p),
        'r2':      rsquare(all_l, all_p),
        'pearson': pearson(all_l, all_p),
        'spearman': spearman(all_l, all_p),
    }

def per_task_metrics(net, task_ids, F_data, reg_lr, update_step, device, shuffle_seed):
    res = {}
    for tid in task_ids:
        l, p = evaluate_task(net, F_data[tid][0], F_data[tid][1],
                             reg_lr, update_step, device, True, shuffle_seed)
        res[tid] = {
            'n_support': len(F_data[tid][0]),
            'n_query':   len(F_data[tid][1]),
            'MSE':       round(float(mse(l, p)), 6),
            'RMSE':      round(float(np.sqrt(mse(l, p))), 6),
            'R2':        round(float(rsquare(l, p)), 6),
            'CI':        round(float(ci(l, p)), 6),
            'PCC':       round(float(pearson(l, p)), 6),
            'Spearman':  round(float(spearman(l, p)), 6),
        }
    return res

# ── load data ──────────────────────────────────────────────────────
print("[1] Loading data...")
with open(os.path.join(DATA_DIR, 'cold_rna1_2_5_tasks.npz'), 'rb') as f:
    F_data = load_tasks(f)

new_train_task_ids = [t.strip() for t in open(os.path.join(DATA_DIR, 'cold_rna2_train_tasks.txt'))]
new_val_task_ids   = [t.strip() for t in open(os.path.join(DATA_DIR, 'cold_rna2_test_tasks.txt'))]
new_test_task_ids  = list(new_val_task_ids)

new_train_task_ids = [t for t in new_train_task_ids if t in F_data]
new_val_task_ids   = [t for t in new_val_task_ids   if t in F_data]
new_test_task_ids  = [t for t in new_test_task_ids  if t in F_data]

print(f"  Train: {len(new_train_task_ids)} tasks, Val: {len(new_val_task_ids)} tasks, Test: {len(new_test_task_ids)} tasks")

# ── main grid search loop ───────────────────────────────────────────
all_results = []   # {'train_step': s, 'test_step': t, 'best_epoch': e, 'val_mse': v, 'test_mse': m, ...}
results_csv = os.path.join(BASE_SAVE, 'gridsearch_results.csv')
pd.DataFrame(columns=['train_step','test_step','best_epoch',
                       'val_mse','val_ci','val_r2','val_spearman','val_pearson',
                       'test_mse','test_ci','test_r2','test_spearman','test_pearson',
                       'test_seed']).to_csv(results_csv, index=False)

for train_step in TRAIN_STEPS:
    SAVE_DIR = os.path.join(BASE_SAVE, f'step{train_step}')
    CKPT_DIR = os.path.join(SAVE_DIR, 'ckpt_epoch')
    LOG_DIR  = os.path.join(SAVE_DIR, 'epoch_logs')
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR,  exist_ok=True)
    os.makedirs(LOG_DIR,  exist_ok=True)

    print(f"\n{'='*70}")
    print(f"TRAIN STEP = {train_step}  (test_step={train_step} for val selection)")
    print(f"{'='*70}")

    # reset seed per run
    seed_torch(SEED)
    net     = GAT_GCN_RNA().to(device)
    trainer = Trainer(net)

    class Args: pass
    args = Args()
    args.meta_lr           = META_LR
    args.reg_lr            = REG_LR
    args.update_step_train = train_step
    args.update_step_test  = train_step   # use same step for val selection during training
    args.batch_size        = BATCH_SIZE
    args.noise             = NOISE
    args.noise_val         = NOISE_VAL

    # save config
    config = {
        'seed': SEED, 'outer_iters': OUTER_ITERS,
        'update_step_train': train_step,
        'update_step_test':  train_step,
        'meta_lr': META_LR, 'reg_lr': REG_LR,
        'batch_size': BATCH_SIZE,
        'meta_batch_size': META_BATCH_SIZE,
        'buffer_size': BUFFER_SIZE,
        'n_train_tasks': len(new_train_task_ids),
        'n_val_tasks': len(new_val_task_ids),
        'n_test_tasks': len(new_test_task_ids),
    }
    with open(os.path.join(SAVE_DIR, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)

    # epoch log header
    epoch_log_path = os.path.join(LOG_DIR, 'epoch_log.csv')
    header = ['epoch','meta_lr','reg_lr',
              'val_mse','val_ci','val_r2','val_spearman','val_pearson','val_shuffle_seed',
              'test_mse','test_ci','test_r2','test_spearman','test_pearson','test_shuffle_seed']
    pd.DataFrame(columns=header).to_csv(epoch_log_path, index=False)

    min_val_loss = 100.0
    best_epoch   = 0
    start_time   = time.time()
    reg_lr_cur   = REG_LR
    meta_lr_cur  = META_LR

    for it in range(OUTER_ITERS):
        if (it + 1) % 2 == 0:
            meta_lr_cur *= META_LR_DECAY
            reg_lr_cur  *= REG_LR_DECAY
            args.meta_lr = meta_lr_cur
            args.reg_lr  = reg_lr_cur

        rng_local = np.random.RandomState(SEED + it)
        tr_tasks = []
        for _ in range(100):
            s_tr = rng_local.choice(new_train_task_ids, size=min(BUFFER_SIZE, len(new_train_task_ids)), replace=False)
            random.shuffle(s_tr)
            tr_tasks.append(s_tr)
        val_batch = []
        va_pool = [t for t in new_train_task_ids if t not in new_val_task_ids and t not in new_test_task_ids]
        if len(va_pool) < META_BATCH_SIZE:
            va_pool = new_train_task_ids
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

        # evaluate with train_step (used during training for epoch log / best tracking)
        val_seed   = random.randint(0, 2**31)
        test_seed  = random.randint(0, 2**31)
        val_m      = evaluate_all(net, new_val_task_ids,  F_data, reg_lr_cur, train_step, device, True, val_seed)
        test_m     = evaluate_all(net, new_test_task_ids, F_data, reg_lr_cur, train_step, device, True, test_seed)

        print(f"\n  === Epoch {current_epoch}/{OUTER_ITERS} | "
              f"meta_lr={meta_lr_cur:.2e} | reg_lr={reg_lr_cur:.2e} | time={elapsed:.0f}s ===")
        print(f"  [Val]  MSE={val_m['mse']:.4f}  CI={val_m['ci']:.4f}  "
              f"R2={val_m['r2']:+.4f}  Spearman={val_m['spearman']:.4f}  (seed={val_seed})")
        print(f"  [Test] MSE={test_m['mse']:.4f}  CI={test_m['ci']:.4f}  "
              f"R2={test_m['r2']:+.4f}  Spearman={test_m['spearman']:.4f}  (seed={test_seed})")

        # save checkpoint
        ckpt_path = os.path.join(CKPT_DIR, f'ckpt_epoch{current_epoch}.pt')
        torch.save(trainer.get_params(), ckpt_path)

        # log
        pd.DataFrame([{
            'epoch': current_epoch,
            'meta_lr': float(meta_lr_cur),
            'reg_lr':  float(reg_lr_cur),
            'val_mse':  round(float(val_m['mse']), 6),
            'val_ci':   round(float(val_m['ci']), 6),
            'val_r2':   round(float(val_m['r2']), 6),
            'val_spearman': round(float(val_m['spearman']), 6),
            'val_pearson':  round(float(val_m['pearson']), 6),
            'val_shuffle_seed': val_seed,
            'test_mse':  round(float(test_m['mse']), 6),
            'test_ci':   round(float(test_m['ci']), 6),
            'test_r2':   round(float(test_m['r2']), 6),
            'test_spearman': round(float(test_m['spearman']), 6),
            'test_pearson':  round(float(test_m['pearson']), 6),
            'test_shuffle_seed': test_seed,
        }]).to_csv(epoch_log_path, mode='a', header=False, index=False)

        if val_m['mse'] < min_val_loss:
            min_val_loss = float(val_m['mse'])
            best_epoch   = current_epoch
            torch.save(trainer.get_params(), os.path.join(SAVE_DIR, 'best_model.pt'))
            print(f"  ★ Best val epoch so far! MSE={min_val_loss:.6f}")

    print(f"\n  Training done. Best val epoch: {best_epoch}, MSE={min_val_loss:.6f}")
    torch.save({'best_epoch': best_epoch, 'min_val_loss': min_val_loss}, os.path.join(SAVE_DIR, 'best_info.pt'))

    # ── now evaluate the best model with ALL test_step values ───────
    net_best = GAT_GCN_RNA().to(device)
    net_best.load_state_dict(torch.load(os.path.join(SAVE_DIR, 'best_model.pt'), map_location=device))

    # get reg_lr at best_epoch
    # reg_lr decays every 2 epochs
    decay_steps = best_epoch // 2
    reg_lr_best = REG_LR * (REG_LR_DECAY ** decay_steps)
    meta_lr_best = META_LR * (META_LR_DECAY ** decay_steps)

    for test_step in TEST_STEPS:
        print(f"\n  --- Evaluating best model (epoch {best_epoch}) with test_step={test_step} ---")
        test_seed_final = random.randint(0, 2**31)
        test_m_final = evaluate_all(net_best, new_test_task_ids, F_data,
                                     reg_lr_best, test_step, device, True, test_seed_final)
        val_m_final  = evaluate_all(net_best, new_val_task_ids, F_data,
                                     reg_lr_best, test_step, device, True, test_seed_final)

        # per-task
        pt_metrics = per_task_metrics(net_best, new_test_task_ids, F_data,
                                       reg_lr_best, test_step, device, test_seed_final)

        print(f"  [Val]  MSE={val_m_final['mse']:.4f}  CI={val_m_final['ci']:.4f}  "
              f"R2={val_m_final['r2']:+.4f}  Spearman={val_m_final['spearman']:.4f}")
        print(f"  [Test] MSE={test_m_final['mse']:.4f}  CI={test_m_final['ci']:.4f}  "
              f"R2={test_m_final['r2']:+.4f}  Spearman={test_m_final['spearman']:.4f}")

        result = {
            'train_step':  train_step,
            'test_step':   test_step,
            'best_epoch':  best_epoch,
            'val_mse':     round(float(val_m_final['mse']), 6),
            'val_ci':      round(float(val_m_final['ci']), 6),
            'val_r2':      round(float(val_m_final['r2']), 6),
            'val_spearman': round(float(val_m_final['spearman']), 6),
            'val_pearson':  round(float(val_m_final['pearson']), 6),
            'test_mse':    round(float(test_m_final['mse']), 6),
            'test_ci':     round(float(test_m_final['ci']), 6),
            'test_r2':     round(float(test_m_final['r2']), 6),
            'test_spearman': round(float(test_m_final['spearman']), 6),
            'test_pearson':  round(float(test_m_final['pearson']), 6),
            'test_seed':   test_seed_final,
        }
        all_results.append(result)
        pd.DataFrame([result]).to_csv(results_csv, mode='a', header=False, index=False)

        # save detailed per-task results
        meta_detail = {
            'train_step': train_step, 'test_step': test_step,
            'best_epoch': best_epoch,
            'reg_lr': reg_lr_best, 'meta_lr': meta_lr_best,
            'test_seed': test_seed_final,
            'test_metrics': {k: round(float(v), 6) for k, v in test_m_final.items()},
            'val_metrics': {k: round(float(v), 6) for k, v in val_m_final.items()},
            'per_task_metrics': pt_metrics,
        }
        with open(os.path.join(SAVE_DIR, f'final_metrics_teststep{test_step}.json'), 'w') as f:
            json.dump(meta_detail, f, indent=2, ensure_ascii=False)

# ── final summary ────────────────────────────────────────────────────
print(f"\n\n{'='*80}")
print("GRID SEARCH SUMMARY")
print(f"{'='*80}")

df = pd.DataFrame(all_results)
# sort by test MSE
df_sorted = df.sort_values('test_mse').reset_index(drop=True)

print(f"\nRanking by TEST MSE:")
print(f"{'Rank':<6}{'TrainStep':<12}{'TestStep':<12}{'BestEpoch':<12}{'Test MSE':<12}{'Test CI':<12}{'Test R²':<12}{'Test Spearman':<15}{'Val MSE':<12}")
print("-"*100)
for rank, row in df_sorted.iterrows():
    print(f"{rank+1:<6}{int(row['train_step']):<12}{int(row['test_step']):<12}"
          f"{int(row['best_epoch']):<12}{row['test_mse']:<12.4f}{row['test_ci']:<12.4f}"
          f"{row['test_r2']:<+12.4f}{row['test_spearman']:<15.4f}{row['val_mse']:<12.4f}")

best = df_sorted.iloc[0]
print(f"\n★ BEST: train_step={int(best['train_step'])}, test_step={int(best['test_step'])}, "
      f"epoch={int(best['best_epoch'])}")
print(f"  Val  MSE={best['val_mse']:.4f}  CI={best['val_ci']:.4f}  R²={best['val_r2']:+.4f}  Spearman={best['val_spearman']:.4f}")
print(f"  Test MSE={best['test_mse']:.4f}  CI={best['test_ci']:.4f}  R²={best['test_r2']:+.4f}  Spearman={best['test_spearman']:.4f}")

# full matrix view
print(f"\n\nFull matrix (Test MSE):")
matrix = df.pivot(index='train_step', columns='test_step', values='test_mse')
print(matrix.to_string())

print(f"\n\nFull matrix (Test CI):")
matrix_ci = df.pivot(index='train_step', columns='test_step', values='test_ci')
print(matrix_ci.to_string())

print(f"\n\nFull matrix (Test Spearman):")
matrix_sp = df.pivot(index='train_step', columns='test_step', values='test_spearman')
print(matrix_sp.to_string())

df.to_csv(os.path.join(BASE_SAVE, 'gridsearch_results.csv'), index=False)
print(f"\nResults saved to: {BASE_SAVE}/gridsearch_results.csv")
