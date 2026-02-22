#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
Generic signal-threshold strategy for rule/indicator-based trading.

Applicable to trend-following (MA crossover, MACD, Donchian breakout) and
mean-reversion (RSI, Bollinger) strategies alike — the signal semantics are
determined by the upstream feature expression, not by this class.
"""

import numpy as np
import pandas as pd

from qlib.backtest.decision import TradeDecisionWO
from qlib.contrib.strategy.signal_strategy import WeightStrategyBase


class SignalThresholdStrategy(WeightStrategyBase):
    """
    Long-only strategy that buys stocks whose signal exceeds *min_signal*,
    ranked by signal strength, up to *topk* positions.

    Parameters
    ----------
    topk : int
        Maximum number of stocks to hold simultaneously.
    min_signal : float
        Minimum signal value required to enter a position.
    equal_weight : bool
        If True, allocate equal weight to each selected stock;
        otherwise weight proportionally to signal magnitude.
    rebalance_n : int
        Rebalance every *rebalance_n* trading steps (1 = every step).
    """

    def __init__(
        self,
        *,
        topk: int,
        min_signal: float = 0.0,
        equal_weight: bool = True,
        rebalance_n: int = 1,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.topk = topk
        self.min_signal = min_signal
        self.equal_weight = equal_weight
        self.rebalance_n = rebalance_n

    def generate_target_weight_position(self, score, current, trade_start_time, trade_end_time):
        if isinstance(score, pd.DataFrame):
            score = score.iloc[:, 0]
        if score is None:
            return None

        score = score.replace([np.inf, -np.inf], np.nan).dropna()
        if score.empty:
            return {} if current.get_stock_list() else None

        score = score[score > self.min_signal]
        if score.empty:
            return {} if current.get_stock_list() else None

        selected = score.sort_values(ascending=False).iloc[: self.topk]
        if selected.empty:
            return {} if current.get_stock_list() else None

        if self.equal_weight:
            weight = 1.0 / len(selected)
            return {stock: weight for stock in selected.index}

        total = selected.sum()
        if total <= 0:
            return {} if current.get_stock_list() else None
        return {stock: val / total for stock, val in selected.items()}

    def generate_trade_decision(self, execute_result=None):
        trade_step = self.trade_calendar.get_trade_step()
        if self.rebalance_n > 1 and trade_step % self.rebalance_n != 0:
            return TradeDecisionWO([], self)
        return super().generate_trade_decision(execute_result=execute_result)
