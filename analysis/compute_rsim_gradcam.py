#!/usr/bin/env python3
"""
AdaMBind-RNA 可解释性实验 5c: CNN Grad-CAM 分析
================================================
参考 SMRTnet (Nature Biotechnology 2025) 的 Grad-CAM on CNN 思路，
对 AdaMBind-RNA 的 RNA_Encoder_CNN 进行层级梯度分析。

SMRTnet 的做法：
  - 在 CNN + ResNet 层做 backward，取最后一层卷积的梯度
  - 对梯度做 Global Average Pooling → α_k 系数
  - CAM = Σ_k α_k · A_k（relu 激活后）
  - 上采样到原始序列长度 → per-nucleotide importance

AdaMBind-RNA 的适配：
  - target_layer = 'conv3'（最后一层卷积，256 通道，输出 shape: (batch, 256, L'))
  - conv3 后接 GAP → FC → 128 维 RNA embedding
  - 对 conv3 输出做 Grad-CAM，可以定位"哪些卷积核激活的区域对最终 pKd 贡献最大"
  - 由于 one-hot 序列没有结构通道，结果反映的是 k-mer 序列模式重要性（与 SMRTnet 的结构响应不同）

Imported by analysis.compute_rsim_occlusion.
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = '.'
RESULT_DIR = f'{ROOT}/runs/occlusion'
os.makedirs(RESULT_DIR, exist_ok=True)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


# ═══════════════════════════════════════════════════════════════════════════════
# 一、Grad-CAM 核心类
# ═══════════════════════════════════════════════════════════════════════════════

class RNACNNGradCAM:
    """
    对 RNA_Encoder_CNN 做 Grad-CAM 分析。

    适配 AdaMBind-RNA 的 RNA_Encoder_CNN 架构：
      Conv1D(4→64,  k=3) → ReLU → MaxPool(2)   → (batch, 64,  L/2)
      Conv1D(64→128, k=3) → ReLU → MaxPool(2)  → (batch, 128, L/4)
      Conv1D(128→256, k=3) → ReLU              → (batch, 256, L/4)  ← Grad-CAM 目标层
      GAP → FC(256→128) → ReLU

    使用 register_forward_hook / register_full_backward_hook 捕获：
      - forward activations:  shape (batch, 256, L')
      - backward gradients:   shape (batch, 256, L')

    Grad-CAM formula（参考 SMRTnet / 原版 Grad-CAM）:
      α_k = GlobalAvgPool(∂y/∂A_k)           # 每个卷积核的重要性系数
      CAM = Σ_k α_k · A_k  (然后 ReLU)         # 加权激活图
      CAM_upsampled = bilinear_interpolate(CAM, target_length=L)  # 上采样到原始长度
    """

    def __init__(self, model, target_layer_name='conv3'):
        """
        参数:
            model: GAT_GCN_RNA 实例（包含 .rna_encoder = RNA_Encoder_CNN）
            target_layer_name: 做 Grad-CAM 的层名（'conv1', 'conv2', 或 'conv3'）
        """
        self.model = model
        self.rna_encoder = model.rna_encoder
        self.target_layer_name = target_layer_name
        self.target_layer = getattr(self.rna_encoder, target_layer_name)

        self.activations: torch.Tensor = None
        self.gradients: torch.Tensor = None

        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        """注册 forward hook（捕获激活值）和 backward hook（捕获梯度）"""

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        fwd_h = self.target_layer.register_forward_hook(forward_hook)
        bwd_h = self.target_layer.register_full_backward_hook(backward_hook)
        self._hooks.extend([fwd_h, bwd_h])

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def generate(self, data, target_score=None, interpolate_to=None):
        """
        生成 Grad-CAM 热图。

        参数:
            data: PyG Data 对象（包含 .rna_onehot，shape (4, MAX_LEN) 或 (batch, 4, MAX_LEN)）
            target_score: 可选，强制指定一个目标分数用于 backward。
                          如果为 None，则用模型当前输出。
            interpolate_to: 可选，上采样到的目标序列长度（默认 = 原始 RNA 长度）

        返回:
            cam: numpy array, shape (L_upsampled,) 或 (L',)，per-nucleotide importance
            raw_cam: numpy array, shape (L',)，上采样前的 CAM 值（未归一化）
        """
        self.model.eval()
        self.model.zero_grad()
        self.rna_encoder.zero_grad()

        # ── 处理 rna_onehot 形状 ────────────────────────────────────────────
        rna_onehot = data.rna_onehot
        if not isinstance(rna_onehot, torch.Tensor):
            rna_onehot = torch.from_numpy(np.array(rna_onehot)).float()

        if rna_onehot.dim() == 1:
            # flattened: (4*L,)
            L_total = rna_onehot.shape[0]
            L_actual = L_total // 4
            rna_onehot = rna_onehot.view(4, L_actual)
        elif rna_onehot.dim() == 2:
            if rna_onehot.shape[0] == 1:
                rna_onehot = rna_onehot.squeeze(0)
            elif rna_onehot.shape[0] % 4 == 0 and rna_onehot.shape[0] > 4:
                # (batch, 4, L) → 取第一个
                rna_onehot = rna_onehot[0]

        # 保存原始长度
        L_input = rna_onehot.shape[-1]  # 应该是 MAX_LEN (1000)

        # ── Forward ────────────────────────────────────────────────────────
        rna_tensor = rna_onehot.detach().requires_grad_(True).to(device)
        rna_tensor = rna_tensor.unsqueeze(0)  # (1, 4, L)

        # 临时替换 data.rna_onehot，让 rna_encoder 能找到
        orig_onehot = data.rna_onehot
        data.rna_onehot = rna_tensor

        output = self.model(data)

        # ── Backward ───────────────────────────────────────────────────────
        if target_score is None:
            target_score = output[0, 0]
        else:
            if isinstance(target_score, float):
                target_score = torch.tensor(target_score,
                                            dtype=torch.float32,
                                            device=device)
        target_score.backward(retain_graph=True)

        # ── 提取激活和梯度 ──────────────────────────────────────────────────
        # activations: (1, 256, L')
        # gradients:   (1, 256, L')
        activations = self.activations
        gradients = self.gradients

        if activations is None or gradients is None:
            self.model.zero_grad()
            self.rna_encoder.zero_grad()
            data.rna_onehot = orig_onehot
            return np.zeros(L_input), np.zeros(L_input)

        activations = activations[0].cpu()   # (256, L')
        gradients   = gradients[0].cpu()   # (256, L')

        # ── α_k = Global Average Pooling of gradients ───────────────────────
        alpha = gradients.mean(dim=-1, keepdim=True)   # (256, 1)

        # ── CAM = Σ_k α_k · A_k ───────────────────────────────────────────
        cam = (alpha * activations).sum(dim=0)          # (L',)
        cam = F.relu(cam)

        cam_np = cam.cpu().numpy()
        L_prime = cam_np.shape[0]

        # ── 上采样到原始输入长度 ────────────────────────────────────────────
        if interpolate_to is None:
            interpolate_to = L_input

        cam_upsampled = self._interpolate_1d(
            cam_np.reshape(1, -1),
            target_length=interpolate_to
        ).squeeze()

        # 归一化到 [0, 1]
        if cam_upsampled.max() > 1e-9:
            cam_upsampled = cam_upsampled / cam_upsampled.max()

        # 恢复原始状态
        self.model.zero_grad()
        self.rna_encoder.zero_grad()
        data.rna_onehot = orig_onehot

        return cam_upsampled, cam_np

    def _interpolate_1d(self, cam, target_length):
        """使用 PyTorch 的 interpolate 做 1D 双线性插值上采样"""
        cam_tensor = torch.from_numpy(cam).float().unsqueeze(0).unsqueeze(0)  # (1,1,L')
        upsampled = F.interpolate(
            cam_tensor,
            size=target_length,
            mode='linear',
            align_corners=False
        )
        return upsampled.squeeze().numpy()

    def __repr__(self):
        return (f"RNACNNGradCAM("
                f"model={self.model.__class__.__name__}, "
                f"target_layer={self.target_layer_name}, "
                f"target_channels={self.target_layer.out_channels})")


class RNACNNGradCAMNoPad(RNACNNGradCAM):
    """
    RNACNNGradCAM 的 no-padding 版本。

    与 RNACNNGradCAM 的区别：
      - 自动从 rna_type_info 获取原始序列长度（而非用 MAX_LEN=1000）
      - 避免 padding 区域（长度 1000 - L_actual）稀释 Grad-CAM 信号
      - Grad-CAM 上采样目标长度 = 原始序列实际长度

    用于分析时有原始 RNA 序列信息的情况。
    """

    def __init__(self, model, rna_type_info=None, target_layer_name='conv3'):
        super().__init__(model, target_layer_name)
        self.rna_type_info = rna_type_info or {}

    def generate_nopad(self, data, rna_seq, target_score=None):
        """
        生成 Grad-CAM 热图，插值到原始序列长度（无 padding）。

        参数:
            data: PyG Data 对象
            rna_seq: str，原始 RNA 序列（不含 padding）
            target_score: 可选，强制指定目标分数

        返回:
            cam: numpy array, shape (L_actual,)，per-nucleotide importance（已上采样）
            raw_cam: numpy array, shape (L',)，卷积输出长度
        """
        L_actual = len(rna_seq)
        return self.generate(data, target_score=target_score, interpolate_to=L_actual)

    def generate_nopad_from_data(self, data, target_score=None):
        """
        从 PyG Data 的 rna_onehot 自动推断长度，生成 Grad-CAM。

        自动推断逻辑（与 RNACNNKMerAnalyzerNoPad 一致）：
          - 检测 one-hot 列和 = 0 的位置 → padding 起始
          - 用 task_id 查找 rna_type_info 获取真实序列长度
        """
        rna_onehot = data.rna_onehot
        if not isinstance(rna_onehot, torch.Tensor):
            rna_onehot = torch.from_numpy(np.array(rna_onehot)).float()

        # 推断实际长度
        if rna_onehot.dim() == 2 and rna_onehot.shape[0] == 4:
            col_sums = rna_onehot.sum(dim=0).cpu().numpy()
            nonzero = np.where(col_sums > 0)[0]
            L_actual = int(nonzero[-1]) + 1 if len(nonzero) > 0 else rna_onehot.shape[1]
        else:
            L_actual = rna_onehot.shape[-1]

        return self.generate(data, target_score=target_score, interpolate_to=L_actual)


# ═══════════════════════════════════════════════════════════════════════════════
# 二、可视化函数
# ═══════════════════════════════════════════════════════════════════════════════
