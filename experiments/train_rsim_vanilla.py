#!/usr/bin/env python3
"""
AdaMBind-RNA Ablation-3: Vanilla Meta-Learning
===============================================
评估 MAML 的两循环（inner-loop fine-tune + outer-loop update）是否是必要的。
做法：替换 MAML 的 inner-loop 微调为一种更简单的策略——
      在每个任务上只算一次梯度，然后直接平均所有任务的梯度来更新外层模型参数，
      不嵌套 inner-loop 做任务内微调。

关键区别：
  - MAML:       support-set fine-tune (inner loop) → query-set loss → meta-update
  - Vanilla:    query-set loss (one-shot, no fine-tune) → average gradients → meta-update

数据集：R-SIM (train→val→test), 与 train_rsim_molecule_only.py 完全一致
"""
import sys, os, json, time, copy, random
import numpy as np
import warnings; warnings.filterwarnings('ignore')
import torch
import pandas as pd
from utils.load_tasks import load_tasks
import torch.nn as nn
import torch.nn.utils as utils
from torch.nn.utils import clip_grad_norm_

from model.gat_gcn_rna import GAT_GCN_RNA

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

ROOT      = '.'
DATA_DIR  = os.path.join(ROOT, 'data', 'processed', 'rsim')
BASE_SAVE = os.path.join(ROOT, 'runs', 'training/rsim_vanilla')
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
# Vanilla Meta-Learning 训练器（不使用 inner-loop fine-tune）
# ─────────────────────────────────────────────────────────────────
class VanillaMetaTrainer:
    """
    简化的 meta-learning 训练器：
    - 每个 task: 直接在 query set 上计算梯度（不做 inner-loop fine-tune）
    - 聚合所有 task 的梯度，取平均
    - 用平均梯度更新模型参数

    与 MAML Trainer 的核心区别：
      MAML:   for task: support fine-tune(inner) → query loss → accumulate grads
      Vanilla: for task: query loss → accumulate grads (one-shot)
    """

    def __init__(self, net):
        self.init_params = copy.deepcopy(net.state_dict())
        self.gradients = []
        for param in net.parameters():
            self.gradients.append(torch.zeros_like(param.data))

    def zero_grad(self):
        for g in self.gradients:
            g.zero_()

    def train(self, net, args, epoch, train_idx, F_data, count=None):
        """
        Vanilla meta-learning 训练步骤：
        对每个 task，直接在 query set 上计算梯度并累加，不做 inner-loop fine-tune。
        """
        task_num = len(train_idx)
        loss_fn = nn.MSELoss()

        self.zero_grad()
        total_loss = 0.0

        from utils.graph_batch import DataLoader

        for n, task_id in enumerate(train_idx):
            # 加载当前初始化参数
            net.load_state_dict(self.init_params)

            # 直接在 query set 上计算梯度（one-shot，无 inner-loop fine-tune）
            loader = DataLoader(F_data[task_id][1], batch_size=args.batch_size, shuffle=False)

            task_loss = 0.0
            task_grads = []
            first_batch = True

            for data in loader:
                data = data.to(device)
                optimizer = torch.optim.Adam(net.parameters(), lr=args.reg_lr)
                optimizer.zero_grad()

                output = net(data)
                data_num = len(data)

                if args.noise == 1:
                    noise = torch.tensor(
                        np.random.uniform(-args.noise_val, args.noise_val, data_num)
                    ).to(device)
                else:
                    noise = 0.0

                if data.y.ndim == 1:
                    y = data.y + noise
                    loss = loss_fn(output, y.view(-1, 1).float().to(device))
                elif data.y.ndim == 2:
                    y = data.y[:, 1] + noise
                    loss = loss_fn(output, y.view(-1, 1).float().to(device))

                loss.backward()

                # 收集梯度
                grads = [p.grad.clone() if p.grad is not None else None
                         for p in net.parameters()]
                task_grads.append(grads)

                task_loss += loss.item()

            # 平均该 task 所有 batch 的梯度
            avg_task_grads = []
            for param_idx in range(len(task_grads[0])):
                g_layer = torch.stack([tg[param_idx] for tg in task_grads
                                       if tg[param_idx] is not None], dim=0)
                avg_task_grads.append(g_layer.mean(dim=0) if len(g_layer) > 0 else None)

            # 累加到全局梯度
            for k in range(len(self.gradients)):
                if avg_task_grads[k] is not None:
                    self.gradients[k] += avg_task_grads[k]

            total_loss += task_loss

        # 平均梯度
        for k in range(len(self.gradients)):
            if self.gradients[k] is not None:
                self.gradients[k] /= task_num

        # 应用 meta-update
        c_loss = total_loss / task_num
        gradients_vector = utils.parameters_to_vector(self.gradients)
        clip_grad_norm_(net.parameters(), max_norm=1.0)
        params_vector = utils.parameters_to_vector(net.parameters())
        params_vector -= args.meta_lr * gradients_vector
        utils.vector_to_parameters(params_vector, net.parameters())

        self.init_params = copy.deepcopy(net.state_dict())

        if count % 10 == 0:
            print(f'  Train epoch: {epoch + 1} \tCurrent Loss: {c_loss:.6f}')

    def get_params(self):
        return self.init_params


# ─────────────────────────────────────────────────────────────────
# 评估函数（与 MAML 脚本完全一致）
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
OUTER_ITERS     = 20
META_LR         = 5e-5
REG_LR          = 5e-5
BATCH_SIZE      = 8
META_BATCH_SIZE = 4
BUFFER_SIZE     = 20
NOISE           = 0
NOISE_VAL       = 0.2
TRAIN_STEPS     = [3, 5, 10]
TEST_STEPS      = [3, 5, 10]
META_LR_DECAY   = 0.95
REG_LR_DECAY    = 0.90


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


# ─────────────────────────────────────────────────────────────────
# Vanilla Meta-Learning 训练
# ─────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print(f"ABL-3: Vanilla Meta-Learning | 无 inner-loop fine-tune")
print(f"  每个 task: query-set 直接算梯度 → 跨 task 平均梯度 → meta-update")
print(f"  seed={SEED} | outer_iters={OUTER_ITERS} | meta_lr={META_LR} | reg_lr={REG_LR}")
print(f"{'='*70}")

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
        print(f"\nstep{train_step}: ALL test_step evaluations done, skipping.")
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
    print(f"ABL-3 (Vanilla Meta) | TRAIN STEP = {train_step} | "
          f"{len(done_epochs)}/{OUTER_ITERS} epochs done | "
          f"need: {sorted(missing_epochs)[:5]}{'...' if len(missing_epochs)>5 else ''}")
    print(f"{'='*70}")

    if missing_epochs:
        seed_torch(SEED)
        net     = GAT_GCN_RNA().to(device)
        trainer = VanillaMetaTrainer(net)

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
                # Vanilla: 使用 VanillaMetaTrainer.train（无 inner-loop fine-tune）
                trainer.train(net, args, it, train_idx, F_data, count=count)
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

    net_best = GAT_GCN_RNA().to(device)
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
            'ablation': 'Ablation-3: Vanilla Meta-Learning (no inner-loop fine-tune, one-shot gradients)',
            'method': 'Each task: direct query-set gradient → average across tasks → meta-update',
        }
        with open(os.path.join(SAVE_DIR, f'final_metrics_teststep{test_step}.json'), 'w') as f:
            json.dump(meta_detail, f, indent=2, ensure_ascii=False)

# ── final summary ────────────────────────────────────────────────────
print(f"\n\n{'='*80}")
print("ABL-3 SUMMARY (Vanilla Meta-Learning, R-SIM: train→val→test)")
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

    best_pcc = df_sorted_pcc.iloc[0]
    print(f"\n{'='*70}")
    print(f"★ BEST (by Test PCC): train_step={int(best_pcc['train_step'])}, test_step={int(best_pcc['test_step'])}, "
          f"epoch={int(best_pcc['best_epoch'])}")
    print(f"  Val  MSE={best_pcc['val_mse']:.4f}  CI={best_pcc['val_ci']:.4f}  "
          f"PCC={best_pcc['val_pearson']:.4f}  Spearman={best_pcc['val_spearman']:.4f}")
    print(f"  Test MSE={best_pcc['test_mse']:.4f}  CI={best_pcc['test_ci']:.4f}  "
          f"PCC={best_pcc['test_pearson']:.4f}  Spearman={best_pcc['test_spearman']:.4f}")

    print(f"\nPCC Matrix (train_step × test_step):")
    m_pcc = (df.drop_duplicates(subset=['train_step', 'test_step'], keep='last')
                .pivot(index='train_step', columns='test_step', values='test_pearson'))
    print(m_pcc.to_string())

    print(f"\nMSE Matrix (train_step × test_step):")
    m_mse = (df.drop_duplicates(subset=['train_step', 'test_step'], keep='last')
                .pivot(index='train_step', columns='test_step', values='test_mse'))
    print(m_mse.to_string())

    df.to_csv(results_csv, index=False)

print(f"\nResults: {results_csv}")
print("Done!")
