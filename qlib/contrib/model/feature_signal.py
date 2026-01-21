#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
FeatureSignalModel

This model turns a formulaic feature into a trading signal without training.
It is useful for rule/indicator-based strategies where the signal is already
computed in the DataHandler.
"""

from typing import Optional, Text, Union

import pandas as pd

from qlib.log import get_module_logger
from qlib.data.dataset import DatasetH
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset.weight import Reweighter
from qlib.model.base import Model


class FeatureSignalModel(Model):
    """
    A no-op model that outputs one feature column as the prediction signal.

    Parameters
    ----------
    feature_col : int or str
        Which feature column to use when multiple features exist.
        Defaults to the first column (0).
    fillna : Optional[float]
        Value to fill missing data before returning the signal.
    """

    def __init__(self, feature_col: Union[int, str] = 0, fillna: Optional[float] = None):
        self.feature_col = feature_col
        self.fillna = fillna
        self.logger = get_module_logger(self.__class__.__name__)

    def fit(self, dataset: DatasetH, reweighter: Reweighter = None):
        # No training required for feature-based signals.
        return self

    def predict(self, dataset: DatasetH, segment: Union[Text, slice] = "test"):
        df = dataset.prepare(segment, col_set="feature", data_key=DataHandlerLP.DK_I)

        if isinstance(df, pd.Series):
            signal = df
        else:
            if df.shape[1] == 0:
                raise ValueError("FeatureSignalModel received empty feature columns.")
            col = self.feature_col
            if isinstance(col, int):
                if df.shape[1] > 1:
                    self.logger.warning(
                        "Multiple feature columns detected; using column index %s (%s).",
                        col,
                        df.columns[col],
                    )
                col = df.columns[col]
            if col not in df.columns:
                raise ValueError(f"Feature column '{col}' not found in dataset features.")
            signal = df[col]

        if self.fillna is not None:
            signal = signal.fillna(self.fillna)
        return signal
