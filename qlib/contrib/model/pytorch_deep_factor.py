# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Deep Factor Model — Autoencoder-based latent factor extraction for stock return prediction.

Architecture:
  1. GRU Encoder: encodes time-series features into hidden states
  2. Factor Layer: bottleneck projection to K latent factors
  3. Predictor: factor loadings -> return prediction
  4. Optional reconstruction head for regularization

The model learns to extract a compact factor representation from raw features
and uses these factors to predict future returns.
"""

from __future__ import division
from __future__ import print_function

import numpy as np
import pandas as pd
from typing import Text, Union
import copy
from ...utils import get_or_create_path
from ...log import get_module_logger

import torch
import torch.nn as nn
import torch.optim as optim

from ...model.base import Model
from ...data.dataset import DatasetH
from ...data.dataset.handler import DataHandlerLP


class DeepFactorModel(Model):
    def __init__(
        self,
        d_feat: int = 20,
        hidden_size: int = 64,
        num_factor: int = 10,
        num_layers: int = 2,
        dropout: float = 0.1,
        batch_size: int = 2048,
        n_epochs: int = 100,
        lr: float = 0.001,
        metric: str = "",
        early_stop: int = 5,
        loss: str = "mse",
        optimizer: str = "adam",
        reg: float = 1e-3,
        recon_weight: float = 0.1,
        n_jobs: int = 10,
        GPU: int = 0,
        seed: int = None,
        **kwargs,
    ):
        self.d_feat = d_feat
        self.hidden_size = hidden_size
        self.num_factor = num_factor
        self.num_layers = num_layers
        self.dropout = dropout
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.recon_weight = recon_weight
        self.metric = metric
        self.batch_size = batch_size
        self.early_stop = early_stop
        self.optimizer = optimizer.lower()
        self.loss = loss
        self.n_jobs = n_jobs
        self.device = torch.device("cuda:%d" % GPU if torch.cuda.is_available() and GPU >= 0 else "cpu")
        self.seed = seed
        self.logger = get_module_logger("DeepFactorModel")
        self.logger.info(
            "DeepFactor: hidden=%d, factors=%d, layers=%d, recon_w=%.3f, device=%s",
            hidden_size, num_factor, num_layers, recon_weight, self.device,
        )

        if self.seed is not None:
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)

        self.model = DeepFactorNet(d_feat, hidden_size, num_factor, num_layers, dropout)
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

    def loss_fn(self, pred, label, recon_loss=None):
        mask = ~torch.isnan(label)
        if self.loss == "mse":
            pred_loss = self.mse(pred[mask], label[mask])
        else:
            raise ValueError("unknown loss `%s`" % self.loss)

        if recon_loss is not None:
            return pred_loss + self.recon_weight * recon_loss
        return pred_loss

    def metric_fn(self, pred, label):
        mask = torch.isfinite(label)
        if self.metric in ("", "loss"):
            return -self.mse(pred[mask], label[mask])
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

            pred, factors, recon = self.model(feature)
            recon_loss = self.mse(recon, feature) if self.recon_weight > 0 else None
            loss = self.loss_fn(pred, label, recon_loss)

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
                pred, _, recon = self.model(feature)
                recon_loss = self.mse(recon, feature) if self.recon_weight > 0 else None
                loss = self.loss_fn(pred, label, recon_loss)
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
                pred, _, _ = self.model(x_batch)
                preds.append(pred.detach().cpu().numpy())

        return pd.Series(np.concatenate(preds), index=index)


class DeepFactorNet(nn.Module):
    """GRU Encoder -> Factor Bottleneck -> Predictor + Reconstruction."""

    def __init__(self, d_feat=6, hidden_size=64, num_factor=10, num_layers=2, dropout=0.1):
        super().__init__()
        self.d_feat = d_feat

        self.encoder = nn.GRU(
            input_size=d_feat,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.factor_layer = nn.Sequential(
            nn.Linear(hidden_size, num_factor),
            nn.Tanh(),
        )
        self.predictor = nn.Linear(num_factor, 1)
        self.decoder = nn.Sequential(
            nn.Linear(num_factor, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, d_feat),
        )

    def forward(self, src):
        # src: [N, F*T] -> [N, T, F]
        src = src.reshape(len(src), self.d_feat, -1).permute(0, 2, 1)
        # If input is tabular (T=1), treat each feature group as a time step
        if src.shape[1] == 1:
            src = src.squeeze(1).unsqueeze(1)

        output, _ = self.encoder(src)
        hidden = output[:, -1, :]  # last time step

        factors = self.factor_layer(hidden)  # [N, num_factor]
        pred = self.predictor(factors).squeeze(-1)  # [N]

        # reconstruct input dimension for regularization
        recon = self.decoder(factors)  # [N, d_feat]
        # pad to match original flat input
        orig_flat_dim = src.shape[1] * src.shape[2]
        if recon.shape[1] < orig_flat_dim:
            recon = recon.repeat(1, (orig_flat_dim // recon.shape[1]) + 1)[:, :orig_flat_dim]
        else:
            recon = recon[:, :orig_flat_dim]
        orig_input = src.reshape(len(src), -1)
        recon = recon[:, :orig_input.shape[1]]

        return pred, factors, recon
