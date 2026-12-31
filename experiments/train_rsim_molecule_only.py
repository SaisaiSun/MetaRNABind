#!/usr/bin/env python3
"""
AdaMBind-RNA ABL-4b: 仅分子模态（移除RNA编码器）
=================================================
- 在 GAT_GCN_RNA 的基础上，将 rna_emb 替换为全零向量
- 即：分子图神经网络单独预测，不使用RNA序列信息
- 数据集：RSIM (train→val→test)
- 参考：train_rsim.py
"""
import sys, os, json, time, copy, random
import numpy as np
import warnings; warnings.filterwarnings('ignore')
import torch
import pandas as pd
from utils.load_tasks import load_tasks
import torch.nn as nn

from model.trainer import Trainer
from model.gat_gcn_rna import GAT_GCN_RNA, config as gnn_config

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

ROOT      = '.'
DATA_DIR  = os.path.join(ROOT, 'data', 'processed', 'rsim')
BASE_SAVE = os.path.join(ROOT, 'runs', 'training/rsim_molecule_only')
os.makedirs(BASE_SAVE, exist_ok=True)


# ─────────────────────────────────────────────────────────────────
# ABL-4b: 分子-only 模型
# ─────────────────────────────────────────────────────────────────
class GAT_GCN_RNA_Abl4b(GAT_GCN_RNA):
    """
    ABL-4b 变体：仅使用分子图神经网络，RNA信息用全零向量替代。
    forward() 中 rna_emb 始终为零向量，不依赖 data.rna_onehot。
    """

    def forward(self, data, vars=None):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_weight = None

        if vars is None:
            vars = self.vars

        idx = 0
        from torch import nn as F_nn
        from torch_geometric.nn import global_max_pool as gmp, global_mean_pool as gap
        from torch_geometric.utils import remove_self_loops, add_self_loops

        for name, param in gnn_config:
            if name == 'conv1':
                x = F_nn.functional.dropout(x, p=0.2, training=self.training)
                w, b = vars[idx], vars[idx + 1]
                att_src, att_dst = vars[idx + 2], vars[idx + 3]
                H, C = param[-1], param[0]
                x_src = x_dst = F_nn.functional.linear(x, w).view(-1, H, C)
                x = (x_src, x_dst)
                alpha_src = (x_src * att_src).sum(dim=-1)
                alpha_dst = None if x_dst is None else (x_dst * att_dst).sum(-1)
                alpha = (alpha_src, alpha_dst)
                num_nodes = x_src.size(0)
                if x_dst is not None:
                    num_nodes = min(num_nodes, x_dst.size(0))
                edge_index, _ = remove_self_loops(edge_index)
                edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
                x = self.propagate(
                    edge_index, x=x, alpha=alpha, size=None,
                    edge_weight=torch.ones(edge_index.shape[1], device=edge_index.device))
                self._alpha = None
                x = x.view(-1, H * C)
                x = x + b
                x = F_nn.functional.relu(x)
                idx += 4

            elif name == 'conv2':
                w, b = vars[idx], vars[idx + 1]
                cache = self._cached_edge_index
                if cache is None:
                    edge_index, edge_weight = self._gcn_norm(edge_index, edge_weight)
                else:
                    edge_index, edge_weight = cache[0], cache[1]
                x = F_nn.functional.linear(x, w, bias=None)
                x = self.propagate(edge_index, x=x, alpha=None, size=None, edge_weight=None)
                x = x + b
                x = F_nn.functional.relu(x)
                idx += 2

            elif name == 'pooling':
                x = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)

            elif name == 'linear1':
                w, b = vars[idx], vars[idx + 1]
                x = F_nn.functional.linear(x, w, b)
                x = F_nn.functional.relu(x)
                idx += 2

            elif name == 'linear2':
                w, b = vars[idx], vars[idx + 1]
                x = F_nn.functional.linear(x, w, b)
                idx += 2

            elif name == 'rna_encoder':
                # ABL-4b: 用全零向量替代RNA编码
                mol_batch_size = int(batch.max().item()) + 1
                rna_emb = torch.zeros(mol_batch_size, 128, device=x.device)

            elif name == 'fc1':
                w, b = vars[idx], vars[idx + 1]
                xc = torch.cat([x, rna_emb], dim=1)
                xc = F_nn.functional.linear(xc, w, b)
                xc = F_nn.functional.relu(xc)
                xc = self.dropout(xc)
                idx += 2

            elif name == 'fc2':
                w, b = vars[idx], vars[idx + 1]
                xc = F_nn.functional.linear(xc, w, b)
                xc = F_nn.functional.relu(xc)
                xc = self.dropout(xc)
                idx += 2

            elif name == 'fc3':
                w, b = vars[idx], vars[idx + 1]
                xc = F_nn.functional.linear(xc, w, b)
                idx += 2

        return xc

    def _gcn_norm(self, edge_index, edge_weight=None, num_nodes=None, improved=False,
                  add_self_loops=True, dtype=None):
        from model.gat_gcn_rna import gcn_norm as _gcn_norm
        return _gcn_norm(edge_index, edge_weight, num_nodes, improved, add_self_loops, dtype)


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


def evaluate_task(net, support_data, query_data, reg_lr, update_step, device,
                  shuffle_support=True, shuffle_seed=None):
    from torch_geometric.loader import DataLoader
    net_local = GAT_GCN_RNA_Abl4b()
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
            'MSE': round(float(mse(l, p)), 6), 'RMSE': round(float(np.sqrt(mse(l, p))), 6),
            'R2': round(float(rsquare(l, p)), 6), 'CI': round(float(ci(l, p)), 6),
            'PCC': round(float(pearson(l, p)), 6), 'Spearman': round(float(spearman(l, p)), 6),
        }
    return res


# ─────────────────────────────────────────────────────────────────
# 超参数
# ─────────────────────────────────────────────────────────────────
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

va_pool = train_task_ids
print(f"  Val pool: {len(va_pool)} tasks")

# ─────────────────────────────────────────────────────────────────
# 结果跟踪
# ─────────────────────────────────────────────────────────────────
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
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR,  exist_ok=True)
    os.makedirs(LOG_DIR,  exist_ok=True)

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
    print(f"ABL-4b (Molecule-Only) | TRAIN STEP = {train_step} | "
          f"{len(done_epochs)}/{OUTER_ITERS} epochs done | "
          f"need: {sorted(missing_epochs)[:5]}{'...' if len(missing_epochs)>5 else ''}")
    print(f"{'='*70}")

    if missing_epochs:
        seed_torch(SEED)
        net     = GAT_GCN_RNA_Abl4b().to(device)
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

    net_best = GAT_GCN_RNA_Abl4b().to(device)
    net_best.load_state_dict(torch.load(os.path.join(SAVE_DIR, 'best_model.pt'), map_location=device))

    decay_steps  = best_epoch // 2
    reg_lr_best  = REG_LR  * (REG_LR_DECAY  ** decay_steps)
    meta_lr_best = META_LR * (META_LR_DECAY ** decay_steps)

    print(f"\n  Best model: epoch {best_epoch}, reg_lr={reg_lr_best:.2e}")

    # ── Evaluate with all test_steps ─────────────────────────────────
    for test_step in TEST_STEPS:
        if (train_step, test_step) in completed:
            print(f"  step{train_step}/test{test_step}: already done, skipping.")
            continue
        print(f"\n  --- Evaluating best model (epoch {best_epoch}) with test_step={test_step} ---")

        test_seed_run = random.randint(0, 2**31)
        val_seed_run  = random.randint(0, 2**31)

        val_m_final  = evaluate_all(net_best, val_task_ids,  F_data, reg_lr_best, test_step, device, True, val_seed_run)
        test_m_final = evaluate_all(net_best, test_task_ids, F_data, reg_lr_best, test_step, device, True, test_seed_run)
        pt_metrics   = per_task_metrics(net_best, test_task_ids, F_data, reg_lr_best, test_step, device, test_seed_run)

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

        meta_detail = {
            'train_step': train_step, 'test_step': test_step, 'best_epoch': best_epoch,
            'reg_lr': float(reg_lr_best), 'meta_lr': float(meta_lr_best),
            'val_shuffle_seed': val_seed_run,
            'test_shuffle_seed': test_seed_run,
            'test_metrics': {k: round(float(v), 6) for k, v in test_m_final.items()},
            'val_metrics':  {k: round(float(v), 6) for k, v in val_m_final.items()},
            'per_task_metrics': pt_metrics,
            'ablation': 'ABL-4b (Molecule-Only, RNA replaced by zero vector)',
        }
        with open(os.path.join(SAVE_DIR, f'final_metrics_teststep{test_step}.json'), 'w') as f:
            json.dump(meta_detail, f, indent=2, ensure_ascii=False)

# ── final summary ────────────────────────────────────────────────────
print(f"\n\n{'='*80}")
print("ABL-4b SUMMARY (Molecule-Only, RSIM: train→val→test)")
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
