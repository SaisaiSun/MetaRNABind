#!/usr/bin/env python3
"""
AdaMBind-RNA: GAT+GCN-based Drug GNN + RNA_Encoder_CNN 融合模型
================================================================
改造自 AdaMBind-main/model/gat_gcn.py (GAT_GCN)

改动点：
  - protein_encoder (Embedding + Conv1D) → 替换为 RNA_Encoder_CNN
  - 输入字段：data.target (整数编码序列) → data.rna_onehot (one-hot, shape: 4×1000)
  - 输出维度不变：fusion 层 concat 后 [256] → FC(1024) → FC(512) → FC(1)
"""

import torch
import numpy as np
from torch import nn
import math
from typing import Union, Tuple, Optional
from torch_geometric.typing import (OptPairTensor, Adj, Size, NoneType, OptTensor)
from torch.nn import functional as F
from torch_geometric.nn import global_max_pool as gmp
from torch_geometric.nn import global_mean_pool as gap
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.typing import Adj, OptTensor, PairTensor
from torch_geometric.utils import remove_self_loops, add_self_loops, softmax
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
# Drug GNN 配置（与原始 GAT_GCN 完全一致，protein 部分替换为 RNA）
# ─────────────────────────────────────────────────────────────────
config = [
    ('conv1',   [78, 78, 10]),   # GAT layer: 10 heads, output 780-dim
    ('conv2',   [780, 780]),      # GCN layer
    ('pooling', [True]),          # concat [gmp, gap] = [780, 780] = 1560 → linear1 reshape
    ('linear1', [1500, 780 * 2]), # reshape 1560 → 1500
    ('linear2', [128, 1500]),     # → 128

    # RNA encoder（替换 protein encoder）
    ('rna_encoder', [True]),      # 输出 128-dim

    # Fusion 层（与原始 linear3 → fc1 → fc2 → fc3 一致）
    ('fc1',   [1024, 2 * 128]),  # concat [gcn_out, rna_emb] = [128, 128] = 256
    ('fc2',   [512, 1024]),
    ('fc3',   [1, 512]),          # output: pKd prediction

    ('relu',   [True]),
    ('dropout', [0.]),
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


class GAT_GCN_RNA(MessagePassing):
    """
    GAT + GCN Drug GNN + RNA_Encoder_CNN 融合模型。

    与原始 GAT_GCN 的区别：
      - data.target (整数编码序列) → data.rna_onehot (one-hot)
      - protein encoder → RNA_Encoder_CNN
      - 输出：pKd 预测值（回归任务）
    """

    def __init__(self, **kwargs):
        kwargs.setdefault('aggr', 'add')
        super().__init__(node_dim=0, **kwargs)

        self.vars = nn.ParameterList()
        self.dropout = nn.Dropout(0.)

        for i, (name, param) in enumerate(config):
            if name == 'conv1':
                w = nn.Parameter(torch.ones(param[0] * param[2], param[1]))
                att_src = nn.Parameter(torch.ones(1, param[2], param[0]))
                att_dst = nn.Parameter(torch.ones(1, param[2], param[0]))
                torch.nn.init.kaiming_normal_(w)
                torch.nn.init.kaiming_normal_(att_src)
                torch.nn.init.kaiming_normal_(att_dst)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0] * param[2])))
                self.vars.append(att_src)
                self.vars.append(att_dst)  # 0~3

            elif name == 'conv2':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))  # 4,5

            elif name == 'linear1':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))  # 6,7

            elif name == 'linear2':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))  # 8,9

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
                self.vars.append(nn.Parameter(torch.zeros(param[0])))  # 10,11

            elif name == 'fc2':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))  # 12,13

            elif name == 'fc3':
                w = nn.Parameter(torch.ones(*param))
                torch.nn.init.kaiming_normal_(w)
                self.vars.append(w)
                self.vars.append(nn.Parameter(torch.zeros(param[0])))  # 14,15

            elif name == 'dropout':
                self.dropout = nn.Dropout(*param)

            elif name in ['pooling', 'relu']:
                continue

        self._alpha = None
        self._cached_edge_index = None
        self._cached_adj_t = None

    def forward(self, data, vars=None):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        edge_weight = None

        if vars is None:
            vars = self.vars

        idx = 0
        for name, param in config:
            if name == 'conv1':
                x = F.dropout(x, p=0.2, training=self.training)

                w, b = vars[idx], vars[idx + 1]
                att_src, att_dst = vars[idx + 2], vars[idx + 3]
                H, C = param[-1], param[0]

                x_src = x_dst = F.linear(x, w).view(-1, H, C)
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
                    edge_weight=torch.ones(edge_index.shape[1],
                                           device=edge_index.device))

                alpha = self._alpha
                assert alpha is not None
                self._alpha = None

                x = x.view(-1, H * C)
                x = x + b
                x = F.relu(x)
                idx += 4  # 0~3

            elif name == 'conv2':
                w, b = vars[idx], vars[idx + 1]
                cache = self._cached_edge_index
                if cache is None:
                    edge_index, edge_weight = gcn_norm(edge_index, edge_weight)
                else:
                    edge_index, edge_weight = cache[0], cache[1]
                x = F.linear(x, w, bias=None)
                x = self.propagate(edge_index, x=x, alpha=None, size=None,
                                   edge_weight=None)
                x = x + b
                x = F.relu(x)
                idx += 2  # 4,5

            elif name == 'pooling':
                x = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)

            elif name == 'linear1':
                w, b = vars[idx], vars[idx + 1]
                x = F.linear(x, w, b)
                x = F.relu(x)
                idx += 2  # 6,7

            elif name == 'linear2':
                w, b = vars[idx], vars[idx + 1]
                x = F.linear(x, w, b)
                idx += 2  # 8,9

            # ── RNA Encoder（替换 protein encoder）────────────
            elif name == 'rna_encoder':
                raw = data.rna_onehot
                if raw is None:
                    rna_emb = torch.zeros(x.shape[0], 128, device=x.device)
                else:
                    if not isinstance(raw, torch.Tensor):
                        raw = torch.from_numpy(np.array(raw)).float()
                    if raw.device != x.device:
                        raw = raw.to(x.device)
                    # Determine batch size: if raw.shape[0] % 4 == 0, it's batched; else single sample
                    if raw.dim() == 2 and raw.shape[0] % 4 == 0:
                        rna_onehot_reshaped = raw.view(-1, 4, raw.shape[1])  # (batch, 4, MAX_LEN)
                    elif raw.dim() == 2:
                        rna_onehot_reshaped = raw.unsqueeze(0)  # (1, 4, MAX_LEN)
                    else:
                        rna_onehot_reshaped = raw
                    rna_emb = self.rna_encoder(rna_onehot_reshaped)  # (batch, 128)
                    # Ensure batch dims match
                    if rna_emb.shape[0] != x.shape[0]:
                        rna_emb = rna_emb.expand(x.shape[0], -1)
                # rna_encoder 不是 vars 元素，不占 idx

            elif name == 'fc1':
                w, b = vars[idx], vars[idx + 1]
                # x: GAT/GCN 输出 (batch, 128), rna_emb: (batch, 128)
                xc = torch.cat([x, rna_emb], dim=1)  # (batch, 256)
                xc = F.linear(xc, w, b)
                xc = F.relu(xc)
                xc = self.dropout(xc)
                idx += 2  # 10,11

            elif name == 'fc2':
                w, b = vars[idx], vars[idx + 1]
                xc = F.linear(xc, w, b)
                xc = F.relu(xc)
                xc = self.dropout(xc)
                idx += 2  # 12,13

            elif name == 'fc3':
                w, b = vars[idx], vars[idx + 1]
                xc = F.linear(xc, w, b)
                idx += 2  # 14,15

        return xc

    def message(self, x_j: Tensor, alpha_j: Tensor, alpha_i: OptTensor,
                index: Tensor, ptr: OptTensor,
                size_i: Optional[int], edge_weight=OptTensor) -> Tensor:
        if alpha_j is None:
            return x_j if edge_weight is None else edge_weight.view(-1, 1) * x_j
        else:
            alpha = alpha_j if alpha_i is None else alpha_j + alpha_i
            alpha = F.leaky_relu(alpha, 0.2)
            alpha = softmax(alpha, index, ptr, size_i)
            self._alpha = alpha
            alpha = F.dropout(alpha, p=0., training=self.training)
            return x_j * alpha.unsqueeze(-1)

    def __repr__(self):
        return f'{self.__class__.__name__}(in_channels=78, out_channels=128, heads=10)'
