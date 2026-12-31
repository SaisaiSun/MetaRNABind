"""Original support adaptation implementations used by the fold replay."""
import random
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from model.gat_gcn_rna import GAT_GCN_RNA

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
WEIGHT_DECAY = 0


def rna_task(net, support_data, query_data, reg_lr, update_step, device,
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


def rna_task5(net, support_data, query_data, reg_lr, update_step, device,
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


def get_adaptive(n, base=5):
    if n <= 3:   return max(1, base//4)
    elif n <= 5: return max(2, base//2)
    elif n <= 10: return base
    else:         return min(base*2, 15)


def molecule_task(net, s_data, q_data, reg_lr, step, seed, use_adaptive=True):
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
