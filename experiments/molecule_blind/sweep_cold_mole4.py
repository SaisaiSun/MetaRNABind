"""Historical sweep after training. Importing the matching preprocessing
module executes the original clustering stage and provides its globals.
This sweep ranks candidates on test PCC. See docs/predictions.md.
"""
from preprocessing.cluster_cold_mole4 import *  # noqa: F403

if not os.path.isdir(GS_DIR):
    raise FileNotFoundError("Run experiments.molecule_blind.train_cold_mole4 before this sweep.")

from model.gat_gcn_rna import GAT_GCN_RNA

WEIGHT_DECAY = 0

def evaluate_task(net, s_data, q_data, reg_lr, step, seed, use_adaptive=True):
    net_local = GAT_GCN_RNA()
    net_local.load_state_dict(net.state_dict())
    net_local.to(device)
    opt = torch.optim.Adam(net_local.parameters(), lr=reg_lr, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()

    rng = np.random.RandomState(seed)
    idx = list(range(len(s_data)))
    rng.shuffle(idx)
    s_ordered = [s_data[i] for i in idx]

    s_loader = DataLoader(s_ordered, batch_size=2, shuffle=False)
    actual_steps = get_adaptive(len(s_data), step) if use_adaptive else step

    for _ in range(actual_steps):
        net_local.train()
        for batch in s_loader:
            batch = batch.to(device)
            opt.zero_grad()
            loss_fn(net_local(batch), batch.y.view(-1, 1).float().to(device)).backward()
            opt.step()

    net_local.eval()
    q_loader = DataLoader(q_data, batch_size=2, shuffle=False)
    preds, labels = [], []
    with torch.no_grad():
        for batch in q_loader:
            batch = batch.to(device)
            out = net_local(batch)
            preds.append(out.cpu().numpy().flatten())
            labels.append(batch.y.cpu().numpy().flatten())
    return np.concatenate(labels), np.concatenate(preds)


all_results = []
TEST_STEPS = [3, 5, 10]

for train_step in [3, 5, 10]:
    step_dir = os.path.join(GS_DIR, f'step{train_step}')
    best_info_path = os.path.join(step_dir, 'best_info.pt')
    ckpt_dir = os.path.join(step_dir, 'ckpt_epoch')

    if not os.path.exists(best_info_path):
        print(f"\n  [step{train_step}] 无 best_info.pt，跳过")
        continue

    best_info = torch.load(best_info_path, map_location='cpu')
    best_epoch = int(best_info['best_epoch'])
    print(f"\n  [step{train_step}] best_epoch={best_epoch}")

    # 收集所有 checkpoint
    ckpts = []
    if os.path.exists(ckpt_dir):
        for f in sorted(os.listdir(ckpt_dir)):
            if f.startswith('ckpt_epoch') and f.endswith('.pt'):
                ep = int(f.replace('ckpt_epoch', '').replace('.pt', ''))
                ckpts.append((ep, os.path.join(ckpt_dir, f)))
    best_model_path = os.path.join(step_dir, 'best_model.pt')
    if os.path.exists(best_model_path):
        ckpts.append((-1, best_model_path))
    ckpts.sort(key=lambda x: x[0])
    print(f"  [step{train_step}] 共 {len(ckpts)} 个模型 checkpoint")

    for ep, ckpt_path in ckpts:
        name = 'best_model' if ep == -1 else f'epoch_{ep}'
        ep_for_lr = best_epoch if ep == -1 else ep
        reg_lr = lr_decay(ep_for_lr)

        net = GAT_GCN_RNA().to(device)
        net.load_state_dict(torch.load(ckpt_path, map_location=device))
        net.eval()

        for test_step in TEST_STEPS:
            all_labels, all_preds = [], []
            per_task = {}
            per_task_metrics = {}

            for task_id in sorted(F_data.keys()):
                s_data, q_data = F_data[task_id]
                # 每个task使用随机shuffle seed
                random_shuffle_seed = random.randint(0, 2**31)
                l, p = evaluate_task(net, s_data, q_data, reg_lr, test_step, random_shuffle_seed)
                all_labels.extend(l)
                all_preds.extend(p)
                per_task[task_id] = {'true': l.tolist(), 'pred': p.tolist()}

                pcc = pearson(l, p) if len(l) >= 2 else 0.0
                mse_val = mse(l, p)
                ci_val  = ci(l, p) if len(l) >= 2 else 0.0
                r2_val  = rsquare(l, p)
                sp_val  = spearman(l, p)
                per_task_metrics[task_id] = {
                    'n_support': len(s_data), 'n_query': len(q_data),
                    'MSE': float(mse_val), 'RMSE': float(np.sqrt(mse_val)),
                    'PCC': float(pcc), 'CI': float(ci_val), 'R2': float(r2_val),
                    'Spearman': float(sp_val),
                }

            all_labels = np.array(all_labels, dtype=np.float64)
            all_preds   = np.array(all_preds,   dtype=np.float64)
            n_all = len(all_labels)

            m = {
                'train_step':       train_step,
                'model':            name,
                'epoch':            best_epoch if ep == -1 else ep,
                'test_step':        test_step,
                'reg_lr':           float(reg_lr),
                'seed':             SEED,
                'n_tasks':          len(F_data),
                'MSE':              float(mse(all_labels, all_preds)),
                'CI':               float(ci(all_labels, all_preds)) if n_all >= 2 else 0.0,
                'R2':               float(rsquare(all_labels, all_preds)),
                'PCC':              float(pearson(all_labels, all_preds)) if n_all >= 2 else 0.0,
                'Spearman':         float(spearman(all_labels, all_preds)) if n_all >= 2 else 0.0,
                'per_task':         per_task,
                'per_task_metrics': per_task_metrics,
            }
            all_results.append(m)

            print(f"    {name:<12} train={train_step} test={test_step}  "
                  f"MSE={m['MSE']:.4f}  CI={m['CI']:.4f}  "
                  f"R2={m['R2']:+.4f}  PCC={m['PCC']:.4f}  Spearman={m['Spearman']:.4f}")

# ══════════════════════════════════════════════════════════════════════════════
# Step 6: 按 PCC 排名并保存
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 80)
print("Step 6: 按 PCC 排名并保存结果")
print("=" * 80)

all_results.sort(key=lambda x: x['PCC'], reverse=True)

print(f"\n{'Rank':<6} {'Train':>6} {'Test':>6} {'Model':<12} {'MSE':>8} {'CI':>8} "
      f"{'R2':>8} {'PCC':>8} {'Spearman':>10}")
print("-" * 75)
for i, r in enumerate(all_results, 1):
    print(f"{i:<6} {r['train_step']:>6} {r['test_step']:>6} "
          f"{r['model']:<12} "
          f"{r['MSE']:>8.4f} {r['CI']:>8.4f} {r['R2']:>+8.4f} "
          f"{r['PCC']:>8.4f} {r['Spearman']:>10.4f}")

# 保存完整排名
ranking_path = os.path.join(SAVE_DIR, 'cold_mole4_rankings.json')
def make_serializable(obj):
    if hasattr(obj, 'tolist'): return obj.tolist()
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.integer): return int(obj)
    return obj

def deep_serialize(obj):
    if isinstance(obj, dict):
        return {k: deep_serialize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deep_serialize(v) for v in obj]
    return make_serializable(obj)

with open(ranking_path, 'w') as f:
    json.dump(deep_serialize(all_results), f, indent=2)
print(f"\n完整排名已保存: {ranking_path}")

# 保存 top-5 预测结果
os.makedirs(os.path.join(SAVE_DIR, 'cold_mole4_top_predictions'), exist_ok=True)
print(f"\n保存 Top-{min(5, len(all_results))} 预测结果:")
for i, r in enumerate(all_results[:5], 1):
    top_path = os.path.join(SAVE_DIR, 'cold_mole4_top_predictions',
                             f'top{i}_{r["model"]}_train{r["train_step"]}_test{r["test_step"]}.json')
    top_data = {
        'rank':     i,
        'train_step': r['train_step'],
        'test_step':  r['test_step'],
        'model':      r['model'],
        'epoch':      r['epoch'],
        'reg_lr':      r['reg_lr'],
        'seed':        r['seed'],
        'n_tasks':     r['n_tasks'],
        'clustering_config': {
            'threshold':    CLUSTER_THRESHOLD,
            'linkage':      'average',
            'min_samples':  MIN_SAMPLES,
            'total_retained': total_kept,
            'total_original': len(raw_df),
            'split_strategy': 'pKd_sorted_alternating (balanced)',
        },
        'overall_metrics': {
            'MSE':     r['MSE'],
            'CI':      r['CI'],
            'R2':      r['R2'],
            'PCC':     r['PCC'],
            'Spearman': r['Spearman'],
        },
        'per_task':          r['per_task'],
        'per_task_metrics':   r['per_task_metrics'],
    }
    with open(top_path, 'w') as f:
        json.dump(deep_serialize(top_data), f, indent=2)
    print(f"  Top-{i}: {top_path}")

# 额外：保存 top-5 的 CSV 汇总
csv_rows = []
for i, r in enumerate(all_results[:5], 1):
    csv_rows.append({
        'Rank': i,
        'Train_Step': r['train_step'],
        'Test_Step': r['test_step'],
        'Model': r['model'],
        'Epoch': r['epoch'],
        'Reg_LR': r['reg_lr'],
        'N_Tasks': r['n_tasks'],
        'MSE': round(r['MSE'], 4),
        'CI': round(r['CI'], 4),
        'R2': round(r['R2'], 4),
        'PCC': round(r['PCC'], 4),
        'Spearman': round(r['Spearman'], 4),
    })
csv_df = pd.DataFrame(csv_rows)
csv_path = os.path.join(SAVE_DIR, 'cold_mole4_top5_summary.csv')
csv_df.to_csv(csv_path, index=False)
print(f"  Top-5 汇总CSV: {csv_path}")

print(f"\n{'='*80}")
print("完成!")
print(f"{'='*80}")
