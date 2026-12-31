#!/usr/bin/env python3
"""
AdaMBind-RNA: RNA 编码器层
====================
方案 A：CNN-based RNA Encoder (RNA_Encoder_CNN)

输入：one-hot 核苷酸序列  (batch, 4, MAX_RNA_LEN=1000)
      A=1, U=2, G=3, C=4，padding=0

架构：
  Conv1D(4, 64,  kernel=3, padding=1) → ReLU → MaxPool(2)
  Conv1D(64, 128, kernel=3, padding=1) → ReLU → MaxPool(2)
  Conv1D(128, 256, kernel=3, padding=1) → ReLU
  Global Average Pooling → FC(256, 128) → ReLU

输出：h_rna ∈ ℝ^(batch, 128)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RNA_Encoder_CNN(nn.Module):
    """
    CNN-based RNA 编码器。
    将 one-hot 核苷酸序列编码为固定维度向量 h_rna。

    Input shape:  (batch, 4, MAX_RNA_LEN=1000)
                  padding=0,  A=1, U=2, G=3, C=4
    Output shape: (batch, 128)
    """

    def __init__(
        self,
        in_channels: int = 4,
        hidden_dims: list = None,
        out_dim: int = 128,
        max_rna_len: int = 1000,
    ):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [64, 128, 256]

        c1, c2, c3 = hidden_dims

        self.conv1 = nn.Conv1d(in_channels,  c1, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool1d(2)

        self.conv2 = nn.Conv1d(c1, c2, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool1d(2)

        self.conv3 = nn.Conv1d(c2, c3, kernel_size=3, padding=1)

        self.out_dim    = out_dim
        self.max_rna_len = max_rna_len

        with torch.no_grad():
            dummy = torch.zeros(1, 4, max_rna_len)
            dummy_out = self._forward_conv(dummy)
            # After GAP: (1, 256, 1) → squeeze → (1, 256)
            self._gap_out_dim = dummy_out.size(1)  # 256

        self.fc = nn.Linear(self._gap_out_dim, out_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def _forward_conv(self, x: torch.Tensor) -> torch.Tensor:
        """
        依次经过 3 层 Conv1D 和 2 层 MaxPool1d。
        输入: (batch, 4, L)   L = max_rna_len
        输出: (batch, 256, L // 4)
        """
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        return x

    def forward(self, rna_onehot: torch.Tensor) -> torch.Tensor:
        """
        参数:
            rna_onehot: (batch, 4, MAX_RNA_LEN=1000)  one-hot 编码的 RNA 序列
                       padding=0（位置 0 为占位），A=1, U=2, G=3, C=4

        返回:
            h_rna: (batch, 128)  RNA 序列的固定维嵌入
        """
        x = self._forward_conv(rna_onehot)
        x = F.adaptive_avg_pool1d(x, 1)
        x = x.squeeze(-1)          # (batch, 256)
        h_rna = F.relu(self.fc(x))  # (batch, 128)
        return h_rna

    def __repr__(self):
        return (
            f"RNA_Encoder_CNN(in_channels=4, hidden_dims=[64, 128, 256], "
            f"out_dim={self.out_dim}, max_rna_len={self.max_rna_len})"
        )
