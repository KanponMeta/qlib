import numpy as np
import pandas as pd
from typing import Text, Union

from .double_ensemble import DEnsembleModel
from ...data.dataset import DatasetH
from ...data.dataset.handler import DataHandlerLP
from ...log import get_module_logger


class DEnsembleNoticeModel(DEnsembleModel):
    """
    Double Ensemble Notice Model

    在 DoubleEnsemble 基础上引入“尾部样本权重放大”，聚焦少数极端上涨样本。
    """

    def __init__(
        self,
        base_model="gbm",
        loss="mse",
        num_models=6,
        enable_sr=True,
        enable_fs=True,
        alpha1=1.0,
        alpha2=1.0,
        bins_sr=10,
        bins_fs=5,
        decay=None,
        sample_ratios=None,
        sub_weights=None,
        epochs=100,
        early_stopping_rounds=None,
        tail_quantile=0.95,
        tail_weight=3.0,
        tail_mode="upper",
        **kwargs,
    ):
        super().__init__(
            base_model=base_model,
            loss=loss,
            num_models=num_models,
            enable_sr=enable_sr,
            enable_fs=enable_fs,
            alpha1=alpha1,
            alpha2=alpha2,
            bins_sr=bins_sr,
            bins_fs=bins_fs,
            decay=decay,
            sample_ratios=sample_ratios,
            sub_weights=sub_weights,
            epochs=epochs,
            early_stopping_rounds=early_stopping_rounds,
            **kwargs,
        )
        if not 0.0 < tail_quantile < 1.0:
            raise ValueError("tail_quantile should be within (0, 1).")
        if tail_weight <= 0:
            raise ValueError("tail_weight should be positive.")
        self.tail_quantile = tail_quantile
        self.tail_weight = tail_weight
        self.tail_mode = tail_mode
        self._current_labels = None
        self.logger = get_module_logger("DEnsembleNoticeModel")
        self.logger.info("Double Ensemble Notice Model...")

    def fit(self, dataset: DatasetH):
        df_train, df_valid = dataset.prepare(
            ["train", "valid"], col_set=["feature", "label"], data_key=DataHandlerLP.DK_L
        )
        if df_train.empty or df_valid.empty:
            raise ValueError("Empty data from dataset, please check your dataset config.")
        x_train, y_train = df_train["feature"], df_train["label"]
        # initialize the sample weights
        N, F = x_train.shape
        weights = pd.Series(np.ones(N, dtype=float), index=x_train.index)
        # keep labels for tail-aware reweighting
        labels = y_train.values.squeeze()
        self._current_labels = pd.Series(labels, index=x_train.index)
        # initialize the features
        features = x_train.columns
        pred_sub = pd.DataFrame(np.zeros((N, self.num_models), dtype=float), index=x_train.index)
        # train sub-models
        for k in range(self.num_models):
            self.sub_features.append(features)
            self.logger.info("Training sub-model: ({}/{})".format(k + 1, self.num_models))
            model_k = self.train_submodel(df_train, df_valid, weights, features)
            self.ensemble.append(model_k)
            # no further sample re-weight and feature selection needed for the last sub-model
            if k + 1 == self.num_models:
                break

            self.logger.info("Retrieving loss curve and loss values...")
            loss_curve = self.retrieve_loss_curve(model_k, df_train, features)
            pred_k = self.predict_sub(model_k, df_train, features)
            pred_sub.iloc[:, k] = pred_k
            pred_ensemble = (pred_sub.iloc[:, : k + 1] * self.sub_weights[0 : k + 1]).sum(axis=1) / np.sum(
                self.sub_weights[0 : k + 1]
            )
            loss_values = pd.Series(
                self.get_loss(y_train.values.squeeze(), pred_ensemble.values), index=x_train.index
            )

            if self.enable_sr:
                self.logger.info("Sample re-weighting...")
                weights = self.sample_reweight(loss_curve, loss_values, k + 1)

            if self.enable_fs:
                self.logger.info("Feature selection...")
                features = self.feature_selection(df_train, loss_values)

    def sample_reweight(self, loss_curve, loss_values, k_th):
        weights = super().sample_reweight(loss_curve, loss_values, k_th)
        labels = self._current_labels
        if labels is None or labels.empty:
            return weights
        weights = pd.Series(weights.values, index=labels.index)
        tail_mask = self._build_tail_mask(labels)
        if tail_mask.any():
            weights.loc[tail_mask] = weights.loc[tail_mask] * self.tail_weight
        return weights

    def _build_tail_mask(self, labels: pd.Series) -> pd.Series:
        label_series = labels.astype(float).replace([np.inf, -np.inf], np.nan)
        if self.tail_mode == "upper":
            threshold = label_series.quantile(self.tail_quantile)
            mask = label_series >= threshold
        elif self.tail_mode == "positive_upper":
            positive = label_series[label_series > 0]
            if positive.empty:
                return pd.Series(False, index=label_series.index)
            threshold = positive.quantile(self.tail_quantile)
            mask = label_series >= threshold
        elif self.tail_mode == "abs_upper":
            abs_series = label_series.abs()
            threshold = abs_series.quantile(self.tail_quantile)
            mask = abs_series >= threshold
        else:
            raise ValueError("Unsupported tail_mode: {}".format(self.tail_mode))
        return mask.fillna(False)
