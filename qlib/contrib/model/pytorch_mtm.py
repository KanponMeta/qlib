# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
MultiTimeframeMomentum (MTM) — Multi-scale temporal feature extraction with
cross-scale attention fusion for stock return prediction.

Architecture:
  1. Multi-Scale Feature Extractors: parallel 1D convolutions at different
     kernel sizes (short=3, mid=10, long=20) capture momentum at different
     time horizons.
  2. Cross-Scale Attention: attention mechanism lets each scale attend to
     information from other scales, enabling adaptive momentum fusion.
  3. Temporal Aggregation: GRU processes the fused multi-scale features
     over time.
  4. Prediction Head: final hidden state -> return prediction.
"""

from __future__ import division
from __future__ import print_function

import numpy as np
import pandas as pd
from typing import Text, Union
import copy
import math
from ...utils import get_or_create_path
from ...log import get_module_logger

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from ...model.base import Model
from ...data.dataset import DatasetH
from ...data.dataset.handler import DataHandlerLP


class MTMModel(Model):
    def __init__(
        self,
        d_feat: int = 20,
        d_model: int = 64,
        n_scales: int = 3,
        scale_kernels: list = None,
        nhead: int = 4,
        gru_layers: int = 1,
        dropout: float = 0.1,
        batch_size: int = 2048,
        n_epochs: int = 100,
        lr: float = 0.001,
        metric: str = "",
        early_stop: int = 5,
        loss: str = "mse",
        optimizer: str = "adam",
        reg: float = 1e-3,
        n_jobs: int = 10,
        GPU: int = 0,
        seed: int = None,
        **kwargs,
    ):
        self.d_feat = d_feat
        self.d_model = d_model
        self.n_scales = n_scales
        self.scale_kernels = scale_kernels or [3, 10, 20]
        self.nhead = nhead
        self.gru_layers = gru_layers
        self.dropout = dropout
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.metric = metric
        self.batch_size = batch_size
        self.early_stop = early_stop
        self.optimizer = optimizer.lower()
        self.loss = loss
        self.n_jobs = n_jobs
        self.device = torch.device("cuda:%d" % GPU if torch.cuda.is_available() and GPU >= 0 else "cpu")
        self.seed = seed
        self.logger = get_module_logger("MTMModel")
        self.logger.info(
            "MTM: d_model=%d, scales=%s, heads=%d, device=%s",
            d_model, self.scale_kernels, nhead, self.device,
        )

        if self.seed is not None:
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)

        self.model = MTMNet(d_feat, d_model, self.scale_kernels, nhead, gru_layers, dropout)
        if self.optimizer == "adam":
            self.train_optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.reg)
        elif self.optimizer == "gd":
            self.train_optimizer = optim.SGD(self.model.parameters(), lr=self.lr, weight_decay=self.reg)
        else:
            raise NotImplementedError("optimizer {} is not supported!".format(optimizer))

        self.fitted = False
        self.model.to(self.device)

    @property
    def use_gpu(self):
        return self.device != torch.device("cpu")

    def mse(self, pred, label):
        loss = (pred.float() - label.float()) ** 2
        return torch.mean(loss)

    def loss_fn(self, pred, label):
        mask = ~torch.isnan(label)
        if self.loss == "mse":
            return self.mse(pred[mask], label[mask])
        raise ValueError("unknown loss `%s`" % self.loss)

    def metric_fn(self, pred, label):
        mask = torch.isfinite(label)
        if self.metric in ("", "loss"):
            return -self.loss_fn(pred[mask], label[mask])
        raise ValueError("unknown metric `%s`" % self.metric)

    def train_epoch(self, x_train, y_train):
        x_train_values = x_train.values
        y_train_values = np.squeeze(y_train.values)
        self.model.train()

        indices = np.arange(len(x_train_values))
        np.random.shuffle(indices)

        for i in range(len(indices))[:: self.batch_size]:
            if len(indices) - i < self.batch_size:
                break
            feature = torch.from_numpy(x_train_values[indices[i : i + self.batch_size]]).float().to(self.device)
            label = torch.from_numpy(y_train_values[indices[i : i + self.batch_size]]).float().to(self.device)

            pred = self.model(feature)
            loss = self.loss_fn(pred, label)

            self.train_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(self.model.parameters(), 3.0)
            self.train_optimizer.step()

    def test_epoch(self, data_x, data_y):
        x_values = data_x.values
        y_values = np.squeeze(data_y.values)
        self.model.eval()
        scores = []
        losses = []
        indices = np.arange(len(x_values))

        for i in range(len(indices))[:: self.batch_size]:
            if len(indices) - i < self.batch_size:
                break
            feature = torch.from_numpy(x_values[indices[i : i + self.batch_size]]).float().to(self.device)
            label = torch.from_numpy(y_values[indices[i : i + self.batch_size]]).float().to(self.device)

            with torch.no_grad():
                pred = self.model(feature)
                loss = self.loss_fn(pred, label)
                losses.append(loss.item())
                score = self.metric_fn(pred, label)
                scores.append(score.item())

        return np.mean(losses), np.mean(scores)

    def fit(self, dataset: DatasetH, evals_result=dict(), save_path=None):
        df_train, df_valid, df_test = dataset.prepare(
            ["train", "valid", "test"],
            col_set=["feature", "label"],
            data_key=DataHandlerLP.DK_L,
        )
        if df_train.empty or df_valid.empty:
            raise ValueError("Empty data from dataset, please check your dataset config.")

        x_train, y_train = df_train["feature"], df_train["label"]
        x_valid, y_valid = df_valid["feature"], df_valid["label"]

        save_path = get_or_create_path(save_path)
        stop_steps = 0
        best_score = -np.inf
        best_epoch = 0
        evals_result["train"] = []
        evals_result["valid"] = []

        self.logger.info("training...")
        self.fitted = True

        for step in range(self.n_epochs):
            self.logger.info("Epoch%d:", step)
            self.train_epoch(x_train, y_train)
            train_loss, train_score = self.test_epoch(x_train, y_train)
            val_loss, val_score = self.test_epoch(x_valid, y_valid)
            self.logger.info("train %.6f, valid %.6f" % (train_score, val_score))
            evals_result["train"].append(train_score)
            evals_result["valid"].append(val_score)

            if val_score > best_score:
                best_score = val_score
                stop_steps = 0
                best_epoch = step
                best_param = copy.deepcopy(self.model.state_dict())
            else:
                stop_steps += 1
                if stop_steps >= self.early_stop:
                    self.logger.info("early stop")
                    break

        self.logger.info("best score: %.6lf @ %d" % (best_score, best_epoch))
        self.model.load_state_dict(best_param)
        torch.save(best_param, save_path)

        if self.use_gpu:
            torch.cuda.empty_cache()

    def predict(self, dataset: DatasetH, segment: Union[Text, slice] = "test"):
        if not self.fitted:
            raise ValueError("model is not fitted yet!")

        x_test = dataset.prepare(segment, col_set="feature", data_key=DataHandlerLP.DK_I)
        index = x_test.index
        self.model.eval()
        x_values = x_test.values
        sample_num = x_values.shape[0]
        preds = []

        for begin in range(sample_num)[:: self.batch_size]:
            if sample_num - begin < self.batch_size:
                end = sample_num
            else:
                end = begin + self.batch_size

            x_batch = torch.from_numpy(x_values[begin:end]).float().to(self.device)
            with torch.no_grad():
                pred = self.model(x_batch).detach().cpu().numpy()
            preds.append(pred)

        return pd.Series(np.concatenate(preds), index=index)


class MultiScaleConv(nn.Module):
    """Parallel 1D convolutions at different kernel sizes for multi-scale feature extraction."""

    def __init__(self, d_feat, d_model, kernels):
        super().__init__()
        self.convs = nn.ModuleList()
        for k in kernels:
            self.convs.append(
                nn.Sequential(
                    nn.Conv1d(d_feat, d_model, kernel_size=k, padding=k // 2),
                    nn.BatchNorm1d(d_model),
                    nn.GELU(),
                )
            )

    def forward(self, x):
        # x: [N, T, F] -> conv expects [N, F, T]
        x_t = x.transpose(1, 2)
        outputs = []
        for conv in self.convs:
            out = conv(x_t)  # [N, d_model, T']
            # Trim to match shortest output
            outputs.append(out)

        min_t = min(o.shape[2] for o in outputs)
        outputs = [o[:, :, :min_t] for o in outputs]
        return outputs  # list of [N, d_model, T_min]


class CrossScaleAttention(nn.Module):
    """Attention across different time scales for adaptive momentum fusion."""

    def __init__(self, d_model, nhead, n_scales, dropout=0.1):
        super().__init__()
        self.n_scales = n_scales
        self.scale_queries = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_scales)])
        self.scale_keys = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_scales)])
        self.scale_values = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_scales)])
        self.attn_proj = nn.Linear(d_model * n_scales, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model

    def forward(self, scale_features):
        # scale_features: list of [N, T, d_model], one per scale
        N, T, D = scale_features[0].shape

        # Each scale attends to all other scales
        fused = []
        for i in range(self.n_scales):
            q = self.scale_queries[i](scale_features[i])  # [N, T, D]

            attended_values = []
            for j in range(self.n_scales):
                k = self.scale_keys[j](scale_features[j])  # [N, T, D]
                v = self.scale_values[j](scale_features[j])  # [N, T, D]

                # Scaled dot-product attention per time step
                attn_weights = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(D)  # [N, T, T]
                attn_weights = F.softmax(attn_weights, dim=-1)
                attn_weights = self.dropout(attn_weights)
                attended = torch.bmm(attn_weights, v)  # [N, T, D]
                attended_values.append(attended)

            # Concatenate attention from all scales and project
            concat = torch.cat(attended_values, dim=-1)  # [N, T, D*n_scales]
            fused.append(self.attn_proj(concat))  # [N, T, D]

        # Average across scales
        out = torch.stack(fused, dim=0).mean(dim=0)  # [N, T, D]
        return self.norm(out + scale_features[0])


class MTMNet(nn.Module):
    """Multi-Timeframe Momentum network: multi-scale conv -> cross-scale attention -> GRU -> prediction."""

    def __init__(self, d_feat=20, d_model=64, scale_kernels=None, nhead=4, gru_layers=1, dropout=0.1):
        super().__init__()
        self.d_feat = d_feat
        scale_kernels = scale_kernels or [3, 10, 20]
        n_scales = len(scale_kernels)

        self.multi_scale = MultiScaleConv(d_feat, d_model, scale_kernels)
        self.cross_attn = CrossScaleAttention(d_model, nhead, n_scales, dropout)
        self.temporal_gru = nn.GRU(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0,
        )
        self.predictor = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, src):
        # src: [N, F*T] -> [N, T, F]
        src = src.reshape(len(src), self.d_feat, -1).permute(0, 2, 1)

        # Multi-scale feature extraction
        scale_outputs = self.multi_scale(src)  # list of [N, d_model, T']

        # Transpose to [N, T', d_model] for attention
        scale_features = [o.transpose(1, 2) for o in scale_outputs]

        # Cross-scale attention fusion
        fused = self.cross_attn(scale_features)  # [N, T', d_model]

        # Temporal aggregation
        gru_out, _ = self.temporal_gru(fused)  # [N, T', d_model]

        # Predict from last time step
        pred = self.predictor(gru_out[:, -1, :])  # [N, 1]
        return pred.squeeze(-1)
