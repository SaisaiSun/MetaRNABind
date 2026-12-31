#!/usr/bin/env python3
"""
AdaMBind-RNA: GCN-based Drug GNN + RNA_Encoder_CNN 融合模型
================================================================
改造自 AdaMBind-main/model/gcn.py (GCNNet)

改动点：
  - protein_encoder (Embedding + Conv1D) → 替换为 RNA_Encoder_CNN
  - 输入字段：data.target (整数编码序列) → data.rna_onehot (one-hot, shape: 4×1000)
  - RNA 输出维度 128，与原始 protein_emb 维度一致，fusion 层无需调整
"""

import torch
import math
from torch import nn
from torch.nn import functional as F
import numpy as np
from torch_geometric.nn import global_max_pool as gmp
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.typing import Adj, OptTensor, PairTensor
from torch import Tensor
try:
    from torch_scatter import scatter_add
except ImportError:
    # Only the one-dimensional degree sum uses scatter_add in this model.
    def scatter_add(src, index, dim, dim_size):
        return src.new_zeros(dim_size).scatter_add_(dim, index, src)
from torch_geometric.utils import add_remaining_self_loops
from torch_geometric.utils.num_nodes import maybe_num_nodes

from model.rna_encoder import RNA_Encoder_CNN


# ─────────────────────────────────────────────────────────────────
# Drug GNN 配置（与原始 GCNNet 完全一致）
# ─────────────────────────────────────────────────────────────────
config = [
    ('conv1',  [78, 78]),
    ('conv2',  [78 * 2, 78]),
    ('conv3',  [78 * 4, 78 * 2]),
    ('gmp',    [True]),
    ('relu',   [True]),
    ('linear1', [1024, 78 * 4]),
    ('linear2', [128, 1024]),
    ('dropout', [0.]),
    # RNA encoder（新增）
    ('rna_encoder', [True]),
    # Fusion 层（与原始 linear3 → fc1 → fc2 → fc3 一致，维度不变）
    ('fc1',   [1024, 2 * 128]),   # concat [gmp, rna_emb] = [128, 128] = 256
    ('fc2',   [512, 1024]),
    ('fc3',   [1, 512]),
]


def gcn_norm(edge_index, edge_weight=None, num_nodes=None, improved=False,
             add_self_loops=True, dtype=None):
    fill_value = 2. if improved else 1.
    num_nodes = maybe_num_nodes(edge_index, num_nodes)

    if edge_weight is None:
        edge_weight = torch.ones((edge_index.size(1), ), dtype=dtype,
                                  device=edge_index.device)

    if add_self_loops:
        edge_index, tmp_edge_weight = add_remaining_self_loops(
            edge_index, edge_weight, fill_value, num_nodes)
        assert tmp_edge_weight is not None
        edge_weight = tmp_edge_weight

    row, col = edge_index[0], edge_index[1]
    deg = scatter_add(edge_weight, col, dim=0, dim_size=num_nodes)
    deg_inv_sqrt = deg.pow_(-0.5)
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)
    return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]


class GCNNet_RNA(MessagePassing):
    """
    GCN-based Drug GNN + RNA_Encoder_CNN 融合模型。

    与原始 GCNNet 的区别：
      - data.target (整数编码序列) → data.rna_onehot (one-hot)
      - protein encoder → RNA_Encoder_CNN
      - 输出：pKd 预测值（回归任务）
    """

    def __init__(self):
        super().__init__()

        self.vars = nn.ParameterList()
        self.dropout = nn.Dropout(0.)

        # ── Drug GCN layers（与原始完全一致）─────────────────────
        for name, param in config:
            if name == 'conv1':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))

            elif name == 'conv2':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))

            elif name == 'conv3':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))

            elif name == 'linear1':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))

            elif name == 'linear2':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))

            # ── RNA Encoder（替换 protein encoder）───────────────
            elif name == 'rna_encoder':
                self.rna_encoder = RNA_Encoder_CNN(
                    in_channels=4,
                    hidden_dims=[64, 128, 256],
                    out_dim=128,
                    max_rna_len=1000,
                )

            elif name == 'fc1':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))

            elif name == 'fc2':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))

            elif name == 'fc3':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))

            elif name in ['gmp', 'relu']:
                continue

        self._cached_edge_index = None

    def forward(self, data, vars=None):
        # ── Drug graph ─────────────────────────────────────────
        x, edge_index = data.x, data.edge_index
        batch = data.batch          # 始终由 DataLoader / collate 设置
        batch_size = int(batch.max()) + 1  # 图级别 batch size
        edge_weight = None

        if vars is None:
            vars = self.vars

        idx = 0
        for name, param in config:
            if name in ['conv1', 'conv2', 'conv3']:
                w, b = vars[idx], vars[idx + 1]
                cache = self._cached_edge_index
                if cache is None:
                    edge_index, edge_weight = gcn_norm(edge_index, edge_weight)
                else:
                    edge_index, edge_weight = cache[0], cache[1]
                x = F.linear(x, w, bias=None)
                x = self.propagate(edge_index, x=x, edge_weight=edge_weight, size=None)
                x = x + b
                x = F.relu(x)
                idx += 2

            elif name == 'gmp':
                x = gmp(x, batch)

            elif name == 'linear1':
                w, b = vars[idx], vars[idx + 1]
                x = F.linear(x, w, b)
                x = F.relu(x)
                x = self.dropout(x)
                idx += 2

            elif name == 'linear2':
                w, b = vars[idx], vars[idx + 1]
                x = F.linear(x, w, b)
                x = F.relu(x)
                x = self.dropout(x)
                idx += 2

            # ── RNA Encoder（替换 protein encoder）────────────
            elif name == 'rna_encoder':
                # data.rna_onehot:
                #   单样本(numpy): (4, MAX_LEN) → 转 torch → unsqueeze → (1, 4, MAX_LEN)
                #   批处理(torch): (batch*4, MAX_LEN) → view → (batch, 4, MAX_LEN)
                raw = data.rna_onehot
                if isinstance(raw, np.ndarray):
                    raw = torch.from_numpy(raw).float().to(x.device)
                    rna_onehot_reshaped = raw.unsqueeze(0)          # (1, 4, MAX_LEN)
                else:
                    if raw.is_cuda:
                        actual_batch = raw.shape[0] // 4
                    else:
                        actual_batch = raw.shape[0] // 4
                    rna_onehot_reshaped = raw.view(actual_batch, 4, -1)  # (batch, 4, MAX_LEN)
                rna_emb = self.rna_encoder(rna_onehot_reshaped)   # (batch, 128)
                idx += 0  # rna_encoder 不是 vars 元素，不占 idx

            elif name == 'fc1':
                w, b = vars[idx], vars[idx + 1]
                # x: GCN GMP 输出 (batch, 128)  rna_emb: (batch, 128)
                xc = torch.cat([x, rna_emb], dim=1)  # (batch, 256)
                xc = F.linear(xc, w, b)
                xc = F.relu(xc)
                xc = self.dropout(xc)
                idx += 2

            elif name == 'fc2':
                w, b = vars[idx], vars[idx + 1]
                xc = F.linear(xc, w, b)
                xc = F.relu(xc)
                xc = self.dropout(xc)
                idx += 2

            elif name == 'fc3':
                w, b = vars[idx], vars[idx + 1]
                xc = F.linear(xc, w, b)
                idx += 2

        return xc

    def message(self, x_j: Tensor, edge_weight: OptTensor) -> Tensor:
        return x_j if edge_weight is None else edge_weight.view(-1, 1) * x_j

    def named_parameters(self, prefix='', recurse=True):
        param_names = [
            'conv1.weight', 'conv1.bias',
            'conv2.weight', 'conv2.bias',
            'conv3.weight', 'conv3.bias',
            'linear1.weight', 'linear1.bias',
            'linear2.weight', 'linear2.bias',
            'rna_encoder.conv1.weight', 'rna_encoder.conv1.bias',
            'rna_encoder.conv2.weight', 'rna_encoder.conv2.bias',
            'rna_encoder.conv3.weight', 'rna_encoder.conv3.bias',
            'rna_encoder.fc.weight', 'rna_encoder.fc.bias',
            'fc1.weight', 'fc1.bias',
            'fc2.weight', 'fc2.bias',
            'fc3.weight', 'fc3.bias',
        ]
        params = dict(super().named_parameters(prefix, recurse))
        return [(k, v) for k, v in params.items()]

    def __repr__(self):
        return 'GCNNet_RNA()'
