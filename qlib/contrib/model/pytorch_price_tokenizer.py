# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
PriceTokenizer — Discretize price/volume changes into tokens and predict with Transformer.

Inspired by the "Order as Token" / "Price Tokenizer" paradigm (2025-2026 frontier).
Each trading day's features are mapped to discrete tokens via learned or fixed
binning, then a Transformer encoder processes the token sequence to predict returns.

Architecture:
  1. Feature Discretizer: continuous features -> soft token embeddings via
     learned Gaussian mixture bins
  2. Token Embedding + Positional Encoding
  3. Transformer Encoder (multi-head self-attention over time)
  4. Prediction Head: CLS token or last-step representation -> return prediction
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

from ...model.base import Model
from ...data.dataset import DatasetH
from ...data.dataset.handler import DataHandlerLP


class PriceTokenizerModel(Model):
    def __init__(
        self,
        d_feat: int = 6,
        n_bins: int = 32,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
        batch_size: int = 2048,
        n_epochs: int = 100,
        lr: float = 0.0005,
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
        self.n_bins = n_bins
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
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
        self.logger = get_module_logger("PriceTokenizerModel")
        self.logger.info(
            "PriceTokenizer: bins=%d, d_model=%d, heads=%d, layers=%d, device=%s",
            n_bins, d_model, nhead, num_layers, self.device,
        )

        if self.seed is not None:
            np.random.seed(self.seed)
            torch.manual_seed(self.seed)

        self.model = PriceTokenizerNet(d_feat, n_bins, d_model, nhead, num_layers, dropout, self.device)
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


class SoftBinning(nn.Module):
    """Learned soft discretization: maps continuous features to soft token distributions.

    Each feature value is mapped to a weighted combination of n_bins embeddings
    using learned bin centers and widths (Gaussian kernel weighting).
    """

    def __init__(self, d_feat, n_bins, d_model):
        super().__init__()
        self.d_feat = d_feat
        self.n_bins = n_bins
        self.bin_centers = nn.Parameter(torch.linspace(-3, 3, n_bins).unsqueeze(0).repeat(d_feat, 1))
        self.bin_widths = nn.Parameter(torch.ones(d_feat, n_bins) * 0.5)
        self.bin_embeddings = nn.Embedding(n_bins, d_model)
        self.feat_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        # x: [N, F] per time step
        # Compute soft assignment weights: [N, F, n_bins]
        diff = x.unsqueeze(-1) - self.bin_centers.unsqueeze(0)  # [N, F, n_bins]
        weights = torch.softmax(-diff.pow(2) / (2 * self.bin_widths.unsqueeze(0).pow(2) + 1e-8), dim=-1)

        # Weighted combination of bin embeddings: [N, F, d_model]
        emb = self.bin_embeddings.weight  # [n_bins, d_model]
        token_emb = torch.einsum("nfb,bd->nfd", weights, emb)  # [N, F, d_model]

        # Aggregate across features per time step
        return self.feat_proj(token_emb.mean(dim=1))  # [N, d_model]


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.size(0), :]


class PriceTokenizerNet(nn.Module):
    """Price Tokenizer: soft-discretize features -> Transformer -> prediction."""

    def __init__(self, d_feat=6, n_bins=32, d_model=64, nhead=4, num_layers=3, dropout=0.1, device=None):
        super().__init__()
        self.d_feat = d_feat
        self.device = device

        self.tokenizer = SoftBinning(d_feat, n_bins, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=False)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(self, src):
        # src: [N, F*T] -> [N, T, F]
        src = src.reshape(len(src), self.d_feat, -1).permute(0, 2, 1)
        T = src.shape[1]

        # Tokenize each time step
        tokens = []
        for t in range(T):
            tok = self.tokenizer(src[:, t, :])  # [N, d_model]
            tokens.append(tok)
        tokens = torch.stack(tokens, dim=0)  # [T, N, d_model]

        tokens = self.pos_encoder(tokens)
        output = self.transformer_encoder(tokens)  # [T, N, d_model]

        pred = self.decoder(output[-1])  # last time step -> [N, 1]
        return pred.squeeze(-1)
