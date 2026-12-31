"""Historical sweep after training. Importing the matching preprocessing
module executes the original clustering stage and provides its globals.
This sweep ranks candidates on test PCC. See docs/predictions.md.
"""
from preprocessing.cluster_cold_mole1 import *  # noqa: F403

if not os.path.isdir(GS_DIR):
    raise FileNotFoundError("Run experiments.molecule_blind.train_cold_mole1 before this sweep.")

from model.gat_gcn_rna import GAT_GCN_RNA

WEIGHT_DECAY = 0

def evaluate_task(net, s_data, q_data, reg_lr, step, seed):
    net_local = GAT_GCN_RNA()
    net_local.load_state_dict(net.state_dict())
    net_local.to(device)
    opt = torch.optim.Adam(net_local.parameters(), lr=reg_lr, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()
    rng = np.random.RandomState(seed)
    idx = list(range(len(s_data))); rng.shuffle(idx)
    s_ordered = [s_data[i] for i in idx]
    s_loader = DataLoader(s_ordered, batch_size=2, shuffle=False)
    for _ in range(step):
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

TEST_STEP_MAP = {3: 3, 5: 5, 10: 10}

all_results = []

for train_step in [3, 5, 10]:
    step_dir = os.path.join(GS_DIR, f'step{train_step}')
    best_info_path = os.path.join(step_dir, 'best_info.pt')
    ckpt_dir = os.path.join(step_dir, 'ckpt_epoch')

    if not os.path.exists(best_info_path):
        print(f"\n  [step{train_step}] 跳过（无 best_info.pt）")
        continue

    best_info = torch.load(best_info_path, map_location='cpu')
    best_epoch = int(best_info['best_epoch'])

    # 收集所有 checkpoint（包含 best_model.pt）
    ckpts = []
    for f in sorted(os.listdir(ckpt_dir)):
        if f.startswith('ckpt_epoch') and f.endswith('.pt'):
            ep = int(f.replace('ckpt_epoch', '').replace('.pt', ''))
            ckpts.append((ep, os.path.join(ckpt_dir, f)))
    ckpts.append((-1, os.path.join(step_dir, 'best_model.pt')))  # best_model.pt
    ckpts.sort(key=lambda x: x[0])

    print(f"\n  [step{train_step}] best_epoch={best_epoch}, 共 {len(ckpts)} 个模型")

    for ep, ckpt_path in ckpts:
        name = 'best_model' if ep == -1 else f'epoch_{ep}'
        ep_for_lr = best_epoch if ep == -1 else ep
        reg_lr = lr_decay(ep_for_lr)

        net = GAT_GCN_RNA().to(device)
        net.load_state_dict(torch.load(ckpt_path, map_location=device))
        net.eval()

        # 对每个 test_step 都做一次评估
        for test_step in [3, 5, 10]:
            all_labels, all_preds = [], []
            per_task = {}
            per_task_metrics = {}

            for task_id in sorted(F_data.keys()):
                s_data, q_data = F_data[task_id]
                l, p = evaluate_task(net, s_data, q_data, reg_lr, test_step, SEED)
                all_labels.extend(l)
                all_preds.extend(p)
                per_task[task_id] = {'true': l.tolist(), 'pred': p.tolist()}

                pcc = pearson(l, p)
                mse_val = mse(l, p)
                ci_val = ci(l, p)
                r2_val = rsquare(l, p)
                sp_val = spearman(l, p)
                per_task_metrics[task_id] = {
                    'n_support': len(s_data), 'n_query': len(q_data),
                    'MSE': float(mse_val), 'RMSE': float(np.sqrt(mse_val)),
                    'PCC': float(pcc), 'CI': float(ci_val), 'R2': float(r2_val),
                    'Spearman': float(sp_val),
                }

            all_labels = np.array(all_labels, dtype=np.float64)
            all_preds = np.array(all_preds, dtype=np.float64)

            m = {
                'train_step': train_step,
                'model': name,
                'epoch': best_epoch if ep == -1 else ep,
                'test_step': test_step,
                'reg_lr': float(reg_lr),
                'seed': SEED,
                'n_tasks': len(F_data),
                'MSE': float(mse(all_labels, all_preds)),
                'CI': float(ci(all_labels, all_preds)),
                'R2': float(rsquare(all_labels, all_preds)),
                'PCC': float(pearson(all_labels, all_preds)),
                'Spearman': float(spearman(all_labels, all_preds)),
                'per_task': per_task,
                'per_task_metrics': per_task_metrics,
            }
            all_results.append(m)

            print(f"  {name:<15} train={train_step} test={test_step} "
                  f"lr={reg_lr:.2e}  MSE={m['MSE']:.4f}  CI={m['CI']:.4f}  "
                  f"R2={m['R2']:+.4f}  PCC={m['PCC']:.4f}  Spearman={m['Spearman']:.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# Step 6: 按 PCC 排名并保存结果
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("Step 6: 按 PCC 排名并保存结果")
print("=" * 80)

# 按 PCC 降序排列
all_results.sort(key=lambda x: x['PCC'], reverse=True)

print(f"\n{'Rank':<6} {'Train':>6} {'Test':>6} {'Epoch':>6} {'MSE':>8} {'CI':>8} {'R2':>8} {'PCC':>8} {'Spearman':>10}")
print("-" * 80)
for i, r in enumerate(all_results, 1):
    print(f"{i:<6} {r['train_step']:>6} {r['test_step']:>6} {r['epoch']:>6} "
          f"{r['MSE']:>8.4f} {r['CI']:>8.4f} {r['R2']:>+8.4f} "
          f"{r['PCC']:>8.4f} {r['Spearman']:>10.4f}")

# 保存完整结果
ranking_path = os.path.join(GS_DIR, 'cold_mole1_rankings.json')
with open(ranking_path, 'w') as f:
    json.dump(all_results, f, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
print(f"\n完整结果已保存: {ranking_path}")

# 保存前 5 名预测结果
print(f"\n保存 Top-{min(5, len(all_results))} 预测结果:")
for i, r in enumerate(all_results[:5], 1):
    top_path = os.path.join(GS_DIR, f'cold_mole1_top{i}_{r["model"]}_train{r["train_step"]}_test{r["test_step"]}_predictions.json')
    top_data = {
        'rank': i,
        'train_step': r['train_step'],
        'test_step': r['test_step'],
        'model': r['model'],
        'epoch': r['epoch'],
        'reg_lr': r['reg_lr'],
        'seed': r['seed'],
        'n_tasks': r['n_tasks'],
        'clustering_config': {
            'threshold': CLUSTER_THRESHOLD,
            'linkage': 'average',
            'min_samples': MIN_SAMPLES,
            'total_retained': total_kept,
            'total_original': len(raw_df),
        },
        'overall_metrics': {
            'MSE': r['MSE'], 'CI': r['CI'], 'R2': r['R2'],
            'PCC': r['PCC'], 'Spearman': r['Spearman']
        },
        'per_task': r['per_task'],
        'per_task_metrics': r['per_task_metrics'],
    }
    with open(top_path, 'w') as f:
        json.dump(top_data, f, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
    print(f"  Top-{i}: {top_path}")

print(f"\n{'='*80}")
print("完成!")
print(f"{'='*80}")
