#!/usr/bin/env python3
"""
AdaMBind-RNA: 自定义 PyG DataLoader
===================================
彻底绕过 PyG Batch.from_data_list，手动组织 Batch 对象。

关键：所有 tensor 强制克隆到 CPU 再 concat，彻底避免 GPU/CPU 混合。

适配GAT_GCN_RNA：不需要c_size和target字段
"""
import torch
from torch.utils.data import DataLoader as TorchDataLoader
import numpy as np


def _cpu_tensor(v):
    """将任意值转为 CPU torch.Tensor（如果已经是 tensor 则 clone）"""
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().clone()
    return v


def _rna_collate_fn(data_list):
    """
    完全手动 collate_fn：绕过 PyG Batch.from_data_list。
    支持有/无 c_size 和 target 字段的情况。

    手动处理：
    - 所有 tensor 强制 clone → CPU（即使已是 GPU tensor）
    - x: concat dim=0
    - edge_index: concat dim=1（带节点偏移）
    - y, batch: concat dim=0
    - rna_onehot（numpy）: torch.from_numpy → concat dim=0
    """
    if not data_list:
        return None

    n_graphs = len(data_list)

    # ── 收集并克隆所有字段到 CPU ────────────────────────────────
    x_list, ei_list, ea_list = [], [], []
    y_list, batch_list = [], []
    rna_list = []
    node_offsets = [0]
    offset = 0
    has_c_size = False
    has_target = False

    for i, d in enumerate(data_list):
        # node-level
        x_list.append(_cpu_tensor(d['x']))
        ei = _cpu_tensor(d['edge_index']).clone()
        ei[0] += offset
        ei[1] += offset
        ei_list.append(ei)
        if 'edge_attr' in d:
            ea_list.append(_cpu_tensor(d['edge_attr']))

        # scalar
        y_list.append(_cpu_tensor(d['y']))
        batch_list.append(torch.full((d['x'].shape[0],), i, dtype=torch.long))

        offset += d['x'].shape[0]
        node_offsets.append(offset)

        # rna_onehot
        rn = d.get('rna_onehot', None)
        if rn is not None:
            if isinstance(rn, np.ndarray):
                rna_list.append(torch.from_numpy(rn).float())
            else:
                rna_list.append(_cpu_tensor(rn).float())

        # 检查可选字段
        if 'c_size' in d:
            has_c_size = True
        if 'target' in d:
            has_target = True

    # ── concat ───────────────────────────────────────────────
    x = torch.cat(x_list, dim=0)
    edge_index = torch.cat(ei_list, dim=1)
    batch_vec = torch.cat(batch_list, dim=0)
    y = torch.cat(y_list, dim=0)
    edge_attr = torch.cat(ea_list, dim=0) if ea_list else None
    ptr = torch.tensor(node_offsets, dtype=torch.long)
    
    # rna_onehot: 形状是 (batch, 4, MAX_LEN)，需要concat batch维度
    if rna_list:
        # 每个rna是(4, MAX_LEN)，concat后是(batch*4, MAX_LEN)
        tensors = []
        for rn in rna_list:
            if isinstance(rn, np.ndarray):
                tensors.append(torch.from_numpy(rn).float())
            elif isinstance(rn, torch.Tensor):
                tensors.append(rn.float())
            else:
                tensors.append(torch.tensor(rn, dtype=torch.float32))
        if len(tensors) == 1:
            rna_onehot = tensors[0]
        else:
            rna_onehot = torch.cat(tensors, dim=0)
    else:
        rna_onehot = None

    # ── 构造 Batch ───────────────────────────────────────────
    from torch_geometric.data import Batch
    batch_obj = Batch(
        x=x, edge_index=edge_index, y=y,
        batch=batch_vec, ptr=ptr, edge_attr=edge_attr,
    )
    batch_obj['rna_onehot'] = rna_onehot

    # 可选字段
    if has_c_size:
        cs_list = [_cpu_tensor(d['c_size']) for d in data_list]
        batch_obj['c_size'] = torch.cat(cs_list, dim=0)
    
    if has_target:
        tgt_list = [_cpu_tensor(d['target']) for d in data_list]
        batch_obj['target'] = torch.cat(tgt_list, dim=0)

    return batch_obj


class DataLoaderBatch:
    """
    包装 Batch，拦截 .to(device) 调用以确保 rna_onehot 正确迁移。
    """
    __slots__ = ('_batch', '_device')

    def __init__(self, batch, device):
        self._batch = batch
        self._device = device

    def to(self, device, **kwargs):
        # 基础字段移至 GPU（标准 PyG 行为）
        b = self._batch.to(device, **kwargs)
        # rna_onehot（numpy → torch → GPU）
        if hasattr(b, 'rna_onehot'):
            rn = b.rna_onehot
            if rn is not None:
                if isinstance(rn, np.ndarray):
                    b['rna_onehot'] = torch.from_numpy(rn).float().to(device, **kwargs)
                elif isinstance(rn, torch.Tensor) and rn.device != device:
                    b['rna_onehot'] = rn.to(device, **kwargs)
        self._device = device
        self._batch = b
        return b

    def __getattr__(self, name):
        return getattr(self._batch, name)


class DataLoader(TorchDataLoader):
    """强制使用 _rna_collate_fn"""

    def __init__(self, dataset, batch_size=1, shuffle=None, sampler=None,
                 batch_sampler=None, num_workers=0, collate_fn=None,
                 pin_memory=False, drop_last=False, timeout=0,
                 worker_init_fn=None, multiprocessing_context=None,
                 generator=None, prefetch_factor=None,
                 persistent_workers=False,
                 device=None):
        super().__init__(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            collate_fn=_rna_collate_fn,
            pin_memory=False,
            drop_last=drop_last,
            timeout=timeout,
            worker_init_fn=None,
            multiprocessing_context=multiprocessing_context,
            generator=generator,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
        )
        self._dl_device = device

    def __iter__(self):
        for batch in super().__iter__():
            yield DataLoaderBatch(batch, self._dl_device)
