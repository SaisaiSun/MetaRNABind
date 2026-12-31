"""Independent evaluation on the archived stratified 10/38 split."""
from utils.load_tasks import load_tasks
import sys, os, argparse, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils as utils
from torch_geometric import data as DATA
from torch_geometric.loader import DataLoader

# ── 分子图特征（与 create_data_rsim.py 一致）───────────────────
def atom_features(atom):
    return np.array(
        one_of_k_encoding_unk(atom.GetSymbol(), [
            'C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na',
            'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb',
            'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H',
            'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr',
            'Cr', 'Pt', 'Hg', 'Pb', 'Unknown'
        ]) +
        one_of_k_encoding(atom.GetDegree(), [0,1,2,3,4,5,6,7,8,9,10]) +
        one_of_k_encoding_unk(atom.GetTotalNumHs(), [0,1,2,3,4,5,6,7,8,9,10]) +
        one_of_k_encoding_unk(atom.GetImplicitValence(), [0,1,2,3,4,5,6,7,8,9,10]) +
        [atom.GetIsAromatic()]
    )

def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception(f"input {x} not in allowable set {allowable_set}")
    return list(map(lambda s: x == s, allowable_set))

def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))

def smile_to_graph(smile):
    from rdkit import Chem
    import networkx as nx
    try:
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            return None
        c_size = mol.GetNumAtoms()
        features = []
        for atom in mol.GetAtoms():
            feature = atom_features(atom)
            feat_sum = sum(feature)
            features.append(feature / feat_sum if feat_sum > 0 else feature)
        edges = []
        for bond in mol.GetBonds():
            edges.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
        g = nx.Graph(edges).to_directed()
        edge_index = [[e1, e2] for e1, e2 in g.edges]
        return c_size, features, edge_index
    except:
        return None

# ── RNA 序列编码（与 create_data_rsim.py 一致）────────────────
RNA_VOC     = "AUGC"
RNA_DICT    = {v: (i + 1) for i, v in enumerate(RNA_VOC)}
RNA_DICT['T'] = 2
MAX_RNA_LEN = 1000

def rna_onehot(rna_seq):
    x = np.zeros((MAX_RNA_LEN, 5), dtype=np.float32)
    for i, ch in enumerate(rna_seq.upper()[:MAX_RNA_LEN]):
        x[i, RNA_DICT.get(ch, 0)] = 1.0
    return x[:, 1:].T.astype(np.float32)

def rna_seq_encode(rna_seq):
    x = np.zeros(MAX_RNA_LEN, dtype=np.float32)
    for i, ch in enumerate(rna_seq.upper()[:MAX_RNA_LEN]):
        x[i] = RNA_DICT.get(ch, 0)
    return x

def make_pyG_data(smi, rna_seq_str, pKd_val, smile_graph):
    c_size, features, edge_index = smile_graph[smi]
    enc_seq = rna_seq_encode(rna_seq_str)
    onehot_seq = rna_onehot(rna_seq_str)
    GCNData = DATA.Data(
        x=torch.Tensor(features),
        edge_index=torch.LongTensor(edge_index).transpose(1, 0),
        y=torch.FloatTensor([float(pKd_val)]),
        batch=torch.zeros(c_size, dtype=torch.long),
    )
    GCNData.target    = torch.LongTensor(enc_seq)
    GCNData.rna_onehot = torch.from_numpy(onehot_seq).float()
    GCNData.__setitem__('c_size', torch.LongTensor([c_size]))
    return GCNData

# ── 回归指标 ────────────────────────────────────────────────
def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def ci(y_true, y_pred):
    n = len(y_true)
    sum1 = sum2 = 0
    for i in range(n):
        for j in range(i + 1, n):
            if y_true[j] != y_true[i]:
                sum1 += (y_pred[j] - y_pred[i]) * (y_true[j] - y_true[i]) / abs(y_true[j] - y_true[i])
                sum2 += abs(y_pred[j] - y_pred[i])
    return sum1 / sum2 if sum2 != 0 else 0

def rsquare(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else 0

def pearson(y_true, y_pred):
    return np.corrcoef(y_true, y_pred)[0, 1]

def spearman(y_true, y_pred):
    from scipy.stats import spearmanr
    return spearmanr(y_true, y_pred).correlation

# ── 排名指标 ────────────────────────────────────────────────
def compute_auroc(y_true, y_pred, threshold):
    """二分类 AUROC（按阈值划分活性/非活性）"""
    labels = (np.array(y_true) >= threshold).astype(int)
    preds  = np.array(y_pred)
    if len(np.unique(labels)) < 2:
        return 0.5
    from sklearn.metrics import roc_auc_score
    try:
        return roc_auc_score(labels, preds)
    except:
        return 0.5

def compute_hit_rate(y_true, y_pred, k, threshold):
    """Hit Rate@K: top-K 预测中包含多少真实活性"""
    labels = np.array(y_true)
    preds  = np.array(y_pred)
    active_mask = labels >= threshold
    if not np.any(active_mask):
        return 0.0
    top_k_idx = np.argsort(preds)[-k:]
    hits = np.sum(active_mask[top_k_idx])
    return hits / np.sum(active_mask)


def compute_precision(y_true, y_pred, k, threshold):
    """Precision@K: top-K 预测中有多少比例是真实活性"""
    labels = np.array(y_true)
    preds  = np.array(y_pred)
    relevances = (labels >= threshold).astype(float)
    top_k_idx = np.argsort(preds)[-k:]
    hits = np.sum(relevances[top_k_idx])
    return hits / k

def compute_ndcg(y_true, y_pred, k, threshold):
    """NDCG@K（使用二值相关性：rel_i = 0 或 1）"""
    labels = np.array(y_true)
    preds  = np.array(y_pred)
    relevances = (labels >= threshold).astype(float)
    top_k_idx = np.argsort(preds)[-k:][::-1]

    dcg  = sum((relevances[i] / np.log2(idx + 2)) for idx, i in enumerate(top_k_idx))
    ideal_top = np.argsort(relevances)[-k:][::-1]
    idcg = sum((relevances[i] / np.log2(idx + 2)) for idx, i in enumerate(ideal_top))

    return dcg / idcg if idcg > 0 else 0.0

# ── MAML Fine-tune + Predict ────────────────────────────────
class TestTrainer:
    def __init__(self, net, reg_lr, update_step_test, batch_size=2, device='cpu'):
        self.net = net
        self.reg_lr = reg_lr
        self.update_step_test = update_step_test
        self.batch_size = batch_size
        self.device = device
        self.init_params = None

    def fine_tune_predict(self, support_data, query_data):
        self.net.load_state_dict(self.init_params)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.reg_lr)
        loss_fn = nn.MSELoss()

        # ── A. Pre fine-tune: support 预测（meta-initialized 参数）────
        self.net.eval()
        s_loader_pre = DataLoader(support_data, batch_size=self.batch_size, shuffle=False)
        s_preds_pre = []
        with torch.no_grad():
            for batch in s_loader_pre:
                batch = batch.to(self.device)
                o = self.net(batch)
                s_preds_pre.extend(o.cpu().numpy().flatten())

        # Inner loop: fine-tune on support set
        support_loader = DataLoader(support_data, batch_size=self.batch_size, shuffle=True)
        for _iter in range(self.update_step_test):
            self.net.train()
            for batch in support_loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                output = self.net(batch)
                if batch.y.ndim == 2:
                    y = batch.y[:, 1]
                else:
                    y = batch.y
                loss = loss_fn(output, y.view(-1, 1).float().to(self.device))
                loss.backward()
                optimizer.step()

        # ── B. Post fine-tune: support 预测（fine-tune 后参数）────────
        self.net.eval()
        s_loader_post = DataLoader(support_data, batch_size=self.batch_size, shuffle=False)
        s_preds_post = []
        with torch.no_grad():
            for batch in s_loader_post:
                batch = batch.to(self.device)
                o = self.net(batch)
                s_preds_post.extend(o.cpu().numpy().flatten())

        # ── C. Query 预测（fine-tune 后参数）───────────────────────
        query_loader = DataLoader(query_data, batch_size=self.batch_size, shuffle=False)
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in query_loader:
                batch = batch.to(self.device)
                output = self.net(batch)
                all_preds.append(output.cpu().numpy().flatten())
                if batch.y.ndim == 2:
                    all_labels.append(batch.y[:, 0].cpu().numpy().flatten())
                else:
                    all_labels.append(batch.y.cpu().numpy().flatten())

        q_preds  = np.concatenate(all_preds)
        q_labels = np.concatenate(all_labels)

        return q_preds, q_labels, np.array(s_preds_pre), np.array(s_preds_post)

# ── 主函数 ────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str,
                        default='weights/independent.pt',
                        help='Path to trained checkpoint')
    parser.add_argument('--data_dir', type=str,
                        default='./data/processed/independent',
                        help='Path to processed/independent directory')
    parser.add_argument('--gnn', type=str, default='gat_gcn_rna')
    parser.add_argument('--nums', type=int, default=5,
                        help='nums used when training the checkpoint')
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--reg_lr', type=float, default=1e-4)
    parser.add_argument('--update_step_test', type=int, default=10,
                        help='inner MAML steps at test time')
    parser.add_argument('--output_dir', type=str,
                        default='runs/independent')
    parser.add_argument('--result_prefix', type=str, default='independent')
    args = parser.parse_args()
    torch.manual_seed(args.seed)  # Release default for dropout and support shuffles

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ── Step 1: 加载独立测试 F_data ───────────────────────────
    print("\n[1] 加载独立测试数据...")
    fdata_ind_path = os.path.join(args.data_dir, 'independent_test_10shot.npz')
    if not os.path.exists(fdata_ind_path):
        raise FileNotFoundError(f"Independent F_data not found: {fdata_ind_path}")
    with open(fdata_ind_path, 'rb') as f:
        F_data_ind = load_tasks(f)

    task_id = list(F_data_ind.keys())[0]
    support_data, query_data = F_data_ind[task_id]
    print(f"  Task: {task_id}")
    print(f"  Support: {len(support_data)} 个 PyG Data")
    print(f"  Query:   {len(query_data)} 个 PyG Data")

    # 获取 RNA 序列
    rna_seq = None
    for d in support_data + query_data:
        enc_seq = d.target.numpy()
        break
    idx_to_nuc = {1: 'A', 2: 'U', 3: 'G', 4: 'C'}
    chars = []
    for v in enc_seq:
        v = int(v)
        if v in idx_to_nuc:
            chars.append(idx_to_nuc[v])
        elif v == 0:
            break
    rna_seq = ''.join(chars)
    print(f"  RNA sequence: {rna_seq}")

    # ── Step 2: 加载模型 ─────────────────────────────────────
    print("\n[2] 加载模型...")
    if args.gnn == 'gat_gcn_rna':
        from model.gat_gcn_rna import GAT_GCN_RNA as GNNModel
    else:
        from model.gcn_rna import GCNNet_RNA as GNNModel

    net = GNNModel().to(device)

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=True)

    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        net.load_state_dict(checkpoint['state_dict'])
        print("  加载为 state_dict")
    elif isinstance(checkpoint, dict) and all(k.startswith('vars.') or k.startswith('meta_') for k in checkpoint.keys()):
        print(f"  检测为参数向量 OrderedDict (vars.* 格式)")
        params_vec = torch.zeros(sum(p.numel() for p in net.parameters()))
        pos = 0
        for k in sorted(checkpoint.keys(), key=lambda x: int(x.split('.')[1])):
            v = checkpoint[k]
            numel = v.numel()
            params_vec[pos:pos+numel] = v.flatten()
            pos += numel
        utils.vector_to_parameters(params_vec, net.parameters())
        print(f"  参数向量恢复完成")
    else:
        try:
            net.load_state_dict(checkpoint)
            print("  加载为 state_dict")
        except Exception as e:
            print(f"  加载失败: {e}")
            raise

    print(f"  Checkpoint: {args.ckpt}")

    # ── Step 3: Fine-tune + 预测 ─────────────────────────────
    print("\n[3] MAML Fine-tune + 预测...")
    trainer = TestTrainer(net, args.reg_lr, args.update_step_test, device=device)
    trainer.init_params = net.state_dict()

    print(f"  Fine-tune: {len(support_data)} support, {args.update_step_test} inner steps, lr={args.reg_lr}")
    q_preds, q_labels, s_preds_pre, s_preds_post = trainer.fine_tune_predict(support_data, query_data)

    # ── Step 4: 加载详细 CSV ─────────────────────────────────
    ind_csv_path = os.path.join(args.data_dir, 'independent_test_10shot.csv')
    df_ind = pd.read_csv(ind_csv_path) if os.path.exists(ind_csv_path) else None

    # 构建 DataFrame（保持 CSV 原顺序：support 前 10 行，query 后 38 行）
    threshold = np.median(q_labels)   # 用 query labels 计算阈值

    # ── Support 详细表 ───────────────────────────────────────
    s_df = df_ind[df_ind['set_type'] == 'support'].copy().reset_index(drop=True)
    assert len(s_df) == len(s_preds_pre) == len(s_preds_post), \
        f"Support 数量不匹配: CSV={len(s_df)} pre={len(s_preds_pre)} post={len(s_preds_post)}"
    s_df['pred_pre']  = s_preds_pre
    s_df['pred_post'] = s_preds_post
    s_df['err_pre']   = s_df['pred_pre']  - s_df['pKd']
    s_df['err_post']  = s_df['pred_post'] - s_df['pKd']
    s_df['delta_err'] = s_df['err_post'] - s_df['err_pre']   # 误差变化：负值 = 改善
    s_df['Label']     = s_df['pKd'].apply(lambda x: 'Active' if x >= threshold else 'Inact')
    # support 按 true_pKd 降序排列
    s_df = s_df.sort_values('pKd', ascending=False).reset_index(drop=True)
    s_df.insert(0, 'Rank', range(1, len(s_df) + 1))

    # ── Query 详细表 ────────────────────────────────────────
    q_df = df_ind[df_ind['set_type'] == 'query'].copy().reset_index(drop=True)
    assert len(q_df) == len(q_preds), f"Query 数量不匹配: CSV={len(q_df)} preds={len(q_preds)}"
    q_df['pred']   = q_preds
    q_df['error']  = q_df['pred'] - q_df['pKd']
    q_df['Label']  = q_df['pKd'].apply(lambda x: 'Active' if x >= threshold else 'Inact')
    # query 按预测 pKd 降序排列（模型给出的排名）
    q_df = q_df.sort_values('pred', ascending=False).reset_index(drop=True)
    q_df.insert(0, 'Rank', range(1, len(q_df) + 1))

    # ── Step 5: 计算 Query 回归指标 ─────────────────────────
    print("\n[4] 计算 Query Set 评价指标...")
    mse_val   = mse(q_labels, q_preds)
    r2_val    = rsquare(q_labels, q_preds)
    pear_val  = pearson(q_labels, q_preds)
    spear_val = spearman(q_labels, q_preds)
    ci_val    = ci(q_labels, q_preds)

    n_active_q = int(np.sum(q_labels >= threshold))

    # ── Step 6: 计算 Query 排名指标 ─────────────────────────
    auroc = compute_auroc(q_labels, q_preds, threshold)
    hit_rates = {}
    precisions = {}
    ndcgs     = {}
    for k in [3, 5, 10, 20]:
        hit_rates[k] = compute_hit_rate(q_labels, q_preds, k, threshold)
        precisions[k] = compute_precision(q_labels, q_preds, k, threshold)
        ndcgs[k]     = compute_ndcg(q_labels, q_preds, k, threshold)

    # ── Step 7: 计算 Support Pre/Post 对比指标 ───────────────
    print("\n[5] 计算 Support Set Pre/Post Fine-tune 对比...")
    s_true = s_df['pKd'].values
    s_pre  = s_df['pred_pre'].values
    s_post = s_df['pred_post'].values

    s_mae_pre  = np.mean(np.abs(s_pre  - s_true))
    s_mae_post = np.mean(np.abs(s_post - s_true))
    s_rmse_pre  = np.sqrt(np.mean((s_pre  - s_true)**2))
    s_rmse_post = np.sqrt(np.mean((s_post - s_true)**2))
    s_r2_pre    = rsquare(s_true, s_pre)
    s_r2_post   = rsquare(s_true, s_post)
    s_pear_pre  = pearson(s_true, s_pre)
    s_pear_post = pearson(s_true, s_post)
    s_spear_pre = spearman(s_true, s_pre)
    s_spear_post= spearman(s_true, s_post)
    s_ci_pre    = ci(s_true, s_pre)
    s_ci_post   = ci(s_true, s_post)

    # 按 active/inactive 分组
    s_active_mask = s_true >= threshold
    for tag, mask in [('Active', s_active_mask), ('Inactive', ~s_active_mask)]:
        if mask.sum() == 0:
            continue
        pre_b  = np.mean(s_pre[mask]  - s_true[mask])
        post_b = np.mean(s_post[mask] - s_true[mask])
        pre_mae  = np.mean(np.abs(s_pre[mask]  - s_true[mask]))
        post_mae = np.mean(np.abs(s_post[mask] - s_true[mask]))
        print(f"  Support [{tag}] n={mask.sum()}:  "
              f"Pre bias={pre_b:+.3f} MAE={pre_mae:.3f}  |  "
              f"Post bias={post_b:+.3f} MAE={post_mae:.3f}")

    # ── Step 8: 打印结果 ────────────────────────────────────
    print(f"\n{'=' * 68}")
    print(f"Independent Test Results (K=10 Stratified)")
    print(f"  Model: {args.gnn}")
    print(f"  Checkpoint: {os.path.basename(args.ckpt)}")
    print(f"  Support: {len(support_data)}, Query: {len(query_data)}")
    print(f"  update_step_test: {args.update_step_test}, reg_lr: {args.reg_lr}")
    print(f"  RNA: {rna_seq}")
    print(f"  阈值(query median): {threshold:.4f}")
    print(f"  活性样本(Query): {n_active_q}, 非活性: {len(q_labels) - n_active_q}")
    print(f"{'=' * 68}")

    print(f"\n{'─' * 68}")
    print(f"  QUERY SET（Fine-tune 后）")
    print(f"{'─' * 68}")
    print(f"  MSE:      {mse_val:.6f}")
    print(f"  CI:       {ci_val:.4f}")
    print(f"  R²:       {r2_val:.4f}")
    print(f"  Pearson:  {pear_val:.4f}")
    print(f"  Spearman: {spear_val:.4f}")
    print(f"{'─' * 68}")
    print(f"  AUROC:    {auroc:.4f}")
    print(f"  Hit@3:    {hit_rates[3]:.4f}  ({hit_rates[3]*100:.1f}%)")
    print(f"  Hit@5:    {hit_rates[5]:.4f}  ({hit_rates[5]*100:.1f}%)")
    print(f"  Hit@10:   {hit_rates[10]:.4f} ({hit_rates[10]*100:.1f}%)")
    print(f"  Hit@20:   {hit_rates[20]:.4f} ({hit_rates[20]*100:.1f}%)")
    print(f"  Pre@3:    {precisions[3]:.4f}  ({precisions[3]*100:.1f}%)")
    print(f"  Pre@5:    {precisions[5]:.4f}  ({precisions[5]*100:.1f}%)")
    print(f"  Pre@10:   {precisions[10]:.4f} ({precisions[10]*100:.1f}%)")
    print(f"  Pre@20:   {precisions[20]:.4f} ({precisions[20]*100:.1f}%)")
    print(f"  NDCG@3:   {ndcgs[3]:.4f}")
    print(f"  NDCG@5:   {ndcgs[5]:.4f}")
    print(f"  NDCG@10:  {ndcgs[10]:.4f}")
    print(f"  NDCG@20:  {ndcgs[20]:.4f}")

    print(f"\n{'─' * 68}")
    print(f"  SUPPORT SET Pre / Post Fine-tune 对比")
    print(f"{'─' * 68}")
    print(f"  {'指标':<12} {'Pre (Meta-init)':>16} {'Post (Fine-tuned)':>18} {'变化':>10}")
    print(f"  {'─'*12} {'─'*16} {'─'*18} {'─'*10}")
    rows = [
        ("MAE",    s_mae_pre,  s_mae_post,  "↓" if s_mae_post < s_mae_pre else "↑"),
        ("RMSE",   s_rmse_pre, s_rmse_post, "↓" if s_rmse_post < s_rmse_pre else "↑"),
        ("R²",     s_r2_pre,   s_r2_post,   "↑" if s_r2_post > s_r2_pre   else "↓"),
        ("Pearson",s_pear_pre, s_pear_post, "↑" if s_pear_post > s_pear_pre else "↓"),
        ("Spearman",s_spear_pre,s_spear_post,"↑" if s_spear_post > s_spear_pre else "↓"),
        ("CI",     s_ci_pre,   s_ci_post,   "↑" if s_ci_post > s_ci_pre   else "↓"),
    ]
    for label, pre, post, arrow in rows:
        print(f"  {label:<12} {pre:>16.4f} {post:>18.4f} {arrow} {abs(post-pre):.4f}")
    print(f"\n  Pre  bias (mean error): {np.mean(s_pre - s_true):+.4f}")
    print(f"  Post bias (mean error): {np.mean(s_post - s_true):+.4f}")
    print(f"  误差改善: {(s_mae_pre - s_mae_post):.4f}  (MAE 从 {s_mae_pre:.4f} → {s_mae_post:.4f})")
    print(f"{'=' * 68}")

    # ── Step 9: 保存 Summary ─────────────────────────────────
    out_path = os.path.join(args.output_dir, f'{args.result_prefix}_summary.txt')
    with open(out_path, 'w') as f:
        f.write(f"Model: {args.gnn}\n")
        f.write(f"Checkpoint: {args.ckpt}\n")
        f.write(f"Task: {task_id}\n")
        f.write(f"RNA sequence: {rna_seq}\n")
        f.write(f"Support size: {len(support_data)}, Query size: {len(query_data)}\n")
        f.write(f"reg_lr: {args.reg_lr}, update_step_test: {args.update_step_test}\n")
        f.write(f"threshold: {threshold:.4f}\n")
        f.write(f"---\n")
        f.write(f"QUERY METRICS (post fine-tune)\n")
        f.write(f"MSE: {mse_val}\n")
        f.write(f"CI: {ci_val}\n")
        f.write(f"R2: {r2_val}\n")
        f.write(f"Pearson: {pear_val}\n")
        f.write(f"Spearman: {spear_val}\n")
        f.write(f"AUROC: {auroc}\n")
        for k in [3, 5, 10, 20]:
            f.write(f"HitRate@{k}: {hit_rates[k]}\n")
            f.write(f"Precision@{k}: {precisions[k]}\n")
            f.write(f"NDCG@{k}: {ndcgs[k]}\n")
        f.write(f"---\n")
        f.write(f"SUPPORT PRE/POST COMPARISON\n")
        f.write(f"Support MAE  (pre): {s_mae_pre:.4f}\n")
        f.write(f"Support MAE  (post): {s_mae_post:.4f}\n")
        f.write(f"Support RMSE (pre): {s_rmse_pre:.4f}\n")
        f.write(f"Support RMSE (post): {s_rmse_post:.4f}\n")
        f.write(f"Support R2   (pre): {s_r2_pre:.4f}\n")
        f.write(f"Support R2   (post): {s_r2_post:.4f}\n")
        f.write(f"Support Pearson (pre): {s_pear_pre:.4f}\n")
        f.write(f"Support Pearson (post): {s_pear_post:.4f}\n")
        f.write(f"Support Spearman (pre): {s_spear_pre:.4f}\n")
        f.write(f"Support Spearman (post): {s_spear_post:.4f}\n")
        f.write(f"Support CI (pre): {s_ci_pre:.4f}\n")
        f.write(f"Support CI (post): {s_ci_post:.4f}\n")

    # ── Step 10: 保存详细 CSV ────────────────────────────────
    # Support: 包含 pre/post 两套预测
    s_out = s_df[['Rank', 'molecule_name', 'SMILES', 'pKd',
                   'pred_pre', 'pred_post', 'err_pre', 'err_post', 'delta_err', 'Label']].copy()
    s_out.columns = ['Rank', 'Molecule', 'SMILES', 'true_pKd',
                     'pred_pKd_pre', 'pred_pKd_post', 'error_pre', 'error_post',
                     'delta_error', 'Label']

    # Query
    q_out = q_df[['Rank', 'molecule_name', 'SMILES', 'pKd', 'pred', 'error', 'Label']].copy()
    q_out.columns = ['Rank', 'Molecule', 'SMILES', 'true_pKd', 'pred_pKd', 'error', 'Label']

    detail_df = pd.concat([s_out, q_out], ignore_index=True)
    detail_path = os.path.join(args.output_dir, f'{args.result_prefix}_predictions.csv')
    detail_df.to_csv(detail_path, index=False)

    # 也单独保存 support 对比 CSV
    s_csv_path = os.path.join(args.output_dir, f'{args.result_prefix}_support_comparison.csv')
    s_out.to_csv(s_csv_path, index=False)

    print(f"\n结果已保存:")
    print(f"  {out_path}")
    print(f"  {detail_path}")
    print(f"  {s_csv_path}")

    return (mse_val, ci_val, r2_val, pear_val, spear_val, auroc,
            hit_rates, precisions, ndcgs,
            s_mae_pre, s_mae_post, s_rmse_pre, s_rmse_post,
            s_r2_pre, s_r2_post, s_pear_pre, s_pear_post, s_spear_pre, s_spear_post,
            s_ci_pre, s_ci_post)


if __name__ == '__main__':
    main()
