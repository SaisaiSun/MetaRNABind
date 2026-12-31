#!/usr/bin/env python3
"""
AdaMBind-RNA: Meta-Learning 训练器
====================================
改造自 AdaMBind-main/model/Trainer.py

回归任务特性：
  - 损失函数：MSE（与分类不同，无 cross-entropy 分支）
  - Label Noise：ŷ = y + ε, ε ~ U(-σ, σ)
  - 评价指标：MSE, R², Pearson, Spearman, CI
  - data.y 始终为 1D（pKd 标量），不涉及 2D label 情况
"""
import torch
from torch import optim
from torch.nn import functional as F
import torch.nn as nn
import torch.nn.utils as utils
from torch.nn.utils import clip_grad_norm_
import copy
import numpy as np
from utils.graph_batch import DataLoader
from utils.metrics import mse, rsquare, pearson, spearman, ci


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


class Trainer:
    """
    MAML-style Meta-Learning 训练器。

    主要流程（与原始一致）：
      1. 对每个 task：用 support set 做 inner-loop fine-tune
      2. 在 query set 上计算 meta-loss
      3. 聚合所有 task 的梯度，更新 meta-weights
      4. 支持 adaptive task scheduling（ATS）
    """

    def __init__(self, net):
        self.init_params = copy.deepcopy(net.state_dict())
        self.gradients = []
        for param in net.parameters():
            grad = torch.zeros_like(param.data)
            self.gradients.append(grad)

    def zero_grad(self):
        for i in range(len(self.gradients)):
            self.gradients[i].zero_()

    # ──────────────────────────────────────────────────────────────
    # 训练（inner loop fine-tune + meta-update）
    # ──────────────────────────────────────────────────────────────
    def train(self, net, args, epoch, train_idx, F_data, count=None, update=1, fast_weights=None):
        print(f'Train model on {len(train_idx)} training tasks...')
        task_num = len(train_idx)
        self.loss_qt = [0] * task_num
        self.loss_r  = [0] * task_num

        # ── 支持 fast_weights 初始化 ──────────────────────────
        if fast_weights is not None:
            self.init_params = fast_weights

        optimizer = torch.optim.Adam(net.parameters(), lr=args.reg_lr)
        loss_fn  = nn.MSELoss()

        self.grads1 = []
        self.grads2 = []

        for n, i in enumerate(train_idx):
            net.load_state_dict(self.init_params)
            params_vector = utils.parameters_to_vector(net.parameters())
            loss_t = 0.

            total_preds   = torch.Tensor()
            total_labels  = torch.Tensor()

            loader = DataLoader(F_data[i][0], batch_size=args.batch_size, shuffle=True)

            # ── Inner loop: fine-tune on support set ─────────────
            for _iter in range(args.update_step_train):
                for batch_idx, data in enumerate(loader):
                    data = data.to(device)
                    optimizer.zero_grad()
                    output = net(data)
                    data_num = len(data)

                    if args.noise == 1:
                        noise = torch.tensor(
                            np.random.uniform(-args.noise_val, args.noise_val, data_num)
                        ).to(device)

                    if data.y.ndim == 1:
                        y = data.y + noise if args.noise == 1 else data.y
                        loss = loss_fn(output, y.view(-1, 1).float().to(device))
                    elif data.y.ndim == 2:
                        y = data.y[:, 1] + noise if args.noise == 1 else data.y[:, 1]
                        loss = loss_fn(output, y.view(-1, 1).float().to(device))

                    loss.backward()
                    optimizer.step()

            # ── Record grads after fine-tune ─────────────────────
            grads = []
            for param in net.parameters():
                grads.append(param.grad)
            self.grads1.append(grads)

            # ── Query set evaluation ──────────────────────────────
            loader = DataLoader(F_data[i][1], batch_size=args.batch_size, shuffle=False)
            for data in loader:
                data = data.to(device)
                output = net(data)
                data_num = len(data)

                if args.noise == 1:
                    noise = torch.tensor(
                        np.random.uniform(-args.noise_val, args.noise_val, data_num)
                    ).to(device)

                if data.y.ndim == 1:
                    total_preds  = torch.cat((total_preds,  output.cpu().detach()), 0)
                    total_labels = torch.cat((total_labels, data.y.view(-1, 1).cpu()), 0)
                elif data.y.ndim == 2:
                    total_preds  = torch.cat((total_preds,  output.cpu().detach()), 0)
                    total_labels = torch.cat((total_labels, data.y[:, 1].view(-1, 1).cpu()), 0)

            total_labels_np = total_labels.numpy().flatten()
            total_preds_np  = total_preds.numpy().flatten()
            loss_t = torch.tensor(mse(total_labels_np, total_preds_np))
            self.loss_qt[n] = loss_t

            grads, r_loss = self._single(net, loader, optimizer, args)
            self.grads2.append(grads)
            self.loss_r[n] = r_loss

            for k in range(len(self.gradients)):
                if grads[k] is not None:
                    self.gradients[k] += grads[k]

        # ── Average gradients ──────────────────────────────────────
        for k in range(len(self.gradients)):
            if self.gradients[k] is not None:
                self.gradients[k] = self.gradients[k] / task_num

        c_loss = sum(self.loss_qt) / task_num
        gradients_vector = utils.parameters_to_vector(self.gradients)
        clip_grad_norm_(net.parameters(), max_norm=1.0)
        params_vector -= args.meta_lr * gradients_vector
        utils.vector_to_parameters(params_vector, net.parameters())

        if update == 1:
            self.init_params = copy.deepcopy(net.state_dict())
            if count % 10 == 0:
                print(f'Train epoch: {epoch + 1} \tCurrent Loss: {c_loss.cpu().detach():.6f}')
        else:
            fast_weights = net.state_dict()
            return fast_weights

    # ──────────────────────────────────────────────────────────────
    # 预测（验证/测试）
    # ──────────────────────────────────────────────────────────────
    def predict(self, net, args, val_idx, F_data, fast_weights=None, ct=True):
        print(f'Make prediction on {len(val_idx)} validation tasks...')
        task_num = len(val_idx)
        loss_fn  = nn.MSELoss()
        optimizer = torch.optim.Adam(net.parameters(), lr=args.reg_lr)

        if fast_weights is not None:
            self.init_params = fast_weights

        preds, labels = [], []

        for n, i in enumerate(val_idx):
            net.load_state_dict(self.init_params)
            total_preds   = torch.Tensor()
            total_labels  = torch.Tensor()

            # ── Fine-tune on support set ──────────────────────────
            loader = DataLoader(F_data[i][0], batch_size=2, shuffle=True)
            for _iter in range(args.update_step_test):
                for batch_idx, data in enumerate(loader):
                    data = data.to(device)
                    optimizer.zero_grad()
                    output = net(data)
                    if data.y.ndim == 1:
                        loss = loss_fn(output, data.y.view(-1, 1).float().to(device))
                    elif data.y.ndim == 2:
                        loss = loss_fn(output, data.y[:, 1].view(-1, 1).float().to(device))
                    loss.backward()
                    optimizer.step()

            # ── Predict on query set ─────────────────────────────
            loader = DataLoader(F_data[i][1], batch_size=2, shuffle=False)
            with torch.no_grad():
                for data in loader:
                    data = data.to(device)
                    output = net(data)
                    total_preds  = torch.cat((total_preds,  output.cpu()), 0)
                    if data.y.ndim == 1:
                        total_labels = torch.cat((total_labels, data.y.view(-1, 1).cpu()), 0)
                    elif data.y.ndim == 2:
                        total_labels = torch.cat((total_labels, data.y[:, 0].view(-1, 1).cpu()), 0)

                total_labels_list = total_labels.numpy().flatten().tolist()
                total_preds_list  = total_preds.numpy().flatten().tolist()

            labels += total_labels_list
            preds  += total_preds_list
            print(f'Task {n + 1} is done')

        labels_np = np.array(labels)
        preds_np   = np.array(preds)

        if ct:
            val_loss  = mse(labels_np, preds_np)
            val_ci    = ci(labels_np, preds_np)
            val_r2    = rsquare(labels_np, preds_np)
            val_spear = spearman(labels_np, preds_np)
            val_pear  = pearson(labels_np, preds_np)

            return preds_np, labels_np, val_loss, val_ci, val_r2, val_spear, val_pear
        else:
            return preds_np, labels_np

    # ──────────────────────────────────────────────────────────────
    # Inner loop single task (support → query)
    # ──────────────────────────────────────────────────────────────
    def _single(self, net, loader, optimizer, args):
        loss_fn = nn.MSELoss()
        total_preds   = torch.Tensor()
        total_labels  = torch.Tensor()

        for data in loader:
            data = data.to(device)
            optimizer.zero_grad()
            output = net(data)
            data_num = len(data)

            if args.noise == 1:
                noise = torch.tensor(
                    np.random.uniform(-args.noise_val, args.noise_val, data_num)
                ).to(device)

            if data.y.ndim == 1:
                y = data.y + noise if args.noise == 1 else data.y
                loss = loss_fn(output, y.view(-1, 1).float().to(device))
            elif data.y.ndim == 2:
                y = data.y[:, 1] + noise if args.noise == 1 else data.y[:, 1]
                loss = loss_fn(output, y.view(-1, 1).float().to(device))

            loss.backward()
            optimizer.step()

            total_preds  = torch.cat((total_preds,  output.cpu().detach()), 0)
            if data.y.ndim == 1:
                total_labels = torch.cat((total_labels, data.y.view(-1, 1).cpu()), 0)
            elif data.y.ndim == 2:
                total_labels = torch.cat((total_labels, data.y[:, 1].view(-1, 1).cpu()), 0)

        total_labels_np = total_labels.numpy().flatten()
        total_preds_np  = total_preds.numpy().flatten()
        loss_r = torch.tensor(mse(total_labels_np, total_preds_np))

        grads = []
        for param in net.parameters():
            grads.append(param.grad)

        return grads, loss_r

    # ──────────────────────────────────────────────────────────────
    # Getters
    # ──────────────────────────────────────────────────────────────
    def get_rloss(self):
        return self.loss_r

    def get_params(self):
        return self.init_params

    def get_grads(self):
        return self.grads1, self.grads2
