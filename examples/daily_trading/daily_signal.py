# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

"""
每日交易信号生成脚本 - 将 Qlib 预测应用于实际手动交易

本脚本提供完整的工作流：
  1. 初始化 Qlib 并加载数据
  2. 训练模型（或加载已有模型）
  3. 生成预测信号
  4. 基于信号生成目标持仓与调仓建议
  5. 通过回测验证信号质量
  6. 导出每日交易计划（CSV）

使用方式:
    # 首次运行：训练模型并生成信号
    python daily_signal.py train_and_signal

    # 日常运行：加载已有模型，生成最新信号
    python daily_signal.py generate_signal --experiment_name=daily_trading --recorder_id=<rid>

    # 仅回测验证
    python daily_signal.py backtest_only --experiment_name=daily_trading --recorder_id=<rid>

    # 查看历史实验
    python daily_signal.py list_experiments
"""

import os
import sys
import fire
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

import qlib
from qlib.constant import REG_CN
from qlib.utils import init_instance_by_config, flatten_dict
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord, PortAnaRecord, SigAnaRecord
from qlib.data import D
from qlib.log import get_module_logger

logger = get_module_logger("DailySignal")


# ============================================================
# 默认配置
# ============================================================

DEFAULT_PROVIDER_URI = "~/.qlib/qlib_data/cn_data"
DEFAULT_BENCHMARK = "SH000300"  # 沪深300

# 模型配置（LightGBM）
DEFAULT_MODEL_CONFIG = {
    "class": "LGBModel",
    "module_path": "qlib.contrib.model.gbdt",
    "kwargs": {
        "loss": "mse",
        "colsample_bytree": 0.8879,
        "learning_rate": 0.0421,
        "subsample": 0.8789,
        "lambda_l1": 205.6999,
        "lambda_l2": 580.9768,
        "max_depth": 8,
        "num_leaves": 210,
        "num_threads": 20,
    },
}


def _get_dataset_config(
    instruments="csi300",
    start_time="2018-01-01",
    end_time=None,
    train_end="2023-12-31",
    valid_start="2024-01-01",
    valid_end="2024-06-30",
    test_start="2024-07-01",
):
    """
    构建数据集配置。

    Parameters
    ----------
    instruments : str
        股票池，如 "csi300", "csi500", "csi100"
    start_time : str
        数据起始时间
    end_time : str or None
        数据结束时间，None 表示使用今天
    train_end : str
        训练集结束时间
    valid_start : str
        验证集起始时间
    valid_end : str
        验证集结束时间
    test_start : str
        测试集（也是实际交易信号）起始时间
    """
    if end_time is None:
        end_time = datetime.now().strftime("%Y-%m-%d")

    return {
        "class": "DatasetH",
        "module_path": "qlib.data.dataset",
        "kwargs": {
            "handler": {
                "class": "Alpha158",
                "module_path": "qlib.contrib.data.handler",
                "kwargs": {
                    "start_time": start_time,
                    "end_time": end_time,
                    "fit_start_time": start_time,
                    "fit_end_time": train_end,
                    "instruments": instruments,
                },
            },
            "segments": {
                "train": (start_time, train_end),
                "valid": (valid_start, valid_end),
                "test": (test_start, end_time),
            },
        },
    }


def _get_port_analysis_config(model, dataset, benchmark=DEFAULT_BENCHMARK, topk=30, n_drop=3, account=1000000):
    """构建组合分析（回测）配置。"""
    return {
        "executor": {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {
                "time_per_step": "day",
                "generate_portfolio_metrics": True,
            },
        },
        "strategy": {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy.signal_strategy",
            "kwargs": {
                "signal": (model, dataset),
                "topk": topk,
                "n_drop": n_drop,
            },
        },
        "backtest": {
            "start_time": None,  # 将在运行时设置
            "end_time": None,
            "account": account,
            "benchmark": benchmark,
            "exchange_kwargs": {
                "freq": "day",
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
            },
        },
    }


# ============================================================
# 信号分析工具
# ============================================================


def _print_separator(title="", char="=", width=60):
    if title:
        padding = (width - len(title) - 2) // 2
        print(f"\n{char * padding} {title} {char * padding}")
    else:
        print(f"\n{char * width}")


def _analyze_signal(pred_score, topk=30, output_dir=None):
    """
    分析预测信号，输出交易建议。

    Parameters
    ----------
    pred_score : pd.Series or pd.DataFrame
        模型预测得分，MultiIndex (instrument, datetime)
    topk : int
        推荐持有的股票数量
    output_dir : str or None
        输出目录，None 表示当前目录

    Returns
    -------
    dict
        包含 latest_signal, buy_list, sell_list 等信息
    """
    if isinstance(pred_score, pd.DataFrame):
        pred_score = pred_score.iloc[:, 0]

    if output_dir is None:
        output_dir = "."
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 获取最新日期的信号
    latest_date = pred_score.index.get_level_values("datetime").max()
    today_signal = pred_score.xs(latest_date, level="datetime").sort_values(ascending=False)

    _print_separator(f"交易信号 - {latest_date.strftime('%Y-%m-%d')}")

    # 买入推荐（得分最高的 topk 只）
    buy_list = today_signal.head(topk)
    print(f"\n持仓推荐 Top {topk}（得分从高到低）：")
    print("-" * 45)
    for i, (stock, score) in enumerate(buy_list.items(), 1):
        print(f"  {i:3d}. {stock:<12s} 得分: {score:+.6f}")

    # 潜在卖出（得分最低的）
    sell_list = today_signal.tail(10)
    print(f"\n回避推荐 Bottom 10（得分最低）：")
    print("-" * 45)
    for i, (stock, score) in enumerate(sell_list.items(), 1):
        print(f"  {i:3d}. {stock:<12s} 得分: {score:+.6f}")

    # 信号统计
    _print_separator("信号统计")
    print(f"  总标的数:      {len(today_signal)}")
    print(f"  平均得分:      {today_signal.mean():+.6f}")
    print(f"  得分标准差:    {today_signal.std():.6f}")
    print(f"  最高得分:      {today_signal.max():+.6f} ({today_signal.idxmax()})")
    print(f"  最低得分:      {today_signal.min():+.6f} ({today_signal.idxmin()})")

    # 导出 CSV
    signal_file = output_dir / f"signal_{latest_date.strftime('%Y%m%d')}.csv"
    today_signal_df = today_signal.reset_index()
    today_signal_df.columns = ["instrument", "score"]
    today_signal_df["rank"] = range(1, len(today_signal_df) + 1)
    today_signal_df["recommendation"] = today_signal_df["rank"].apply(
        lambda x: "BUY" if x <= topk else ("AVOID" if x > len(today_signal_df) - 10 else "HOLD")
    )
    today_signal_df.to_csv(signal_file, index=False, encoding="utf-8-sig")
    print(f"\n信号已导出: {signal_file}")

    # 导出全量预测历史
    full_signal_file = output_dir / "prediction_history.csv"
    pred_df = pred_score.reset_index()
    pred_df.columns = ["instrument", "datetime", "score"]
    pred_df.to_csv(full_signal_file, index=False, encoding="utf-8-sig")
    print(f"历史预测已导出: {full_signal_file}")

    return {
        "latest_date": latest_date,
        "today_signal": today_signal,
        "buy_list": buy_list,
        "sell_list": sell_list,
    }


def _generate_trading_plan(pred_score, current_positions=None, topk=30, n_drop=3, output_dir=None):
    """
    基于信号和当前持仓生成调仓计划。

    Parameters
    ----------
    pred_score : pd.Series
        预测信号
    current_positions : list or None
        当前持仓股票代码列表（如 ["SH600000", "SZ000001"]）
    topk : int
        目标持仓数量
    n_drop : int
        每次最大调仓数量
    output_dir : str or None
        输出目录
    """
    if isinstance(pred_score, pd.DataFrame):
        pred_score = pred_score.iloc[:, 0]

    if output_dir is None:
        output_dir = "."
    output_dir = Path(output_dir)

    latest_date = pred_score.index.get_level_values("datetime").max()
    today_signal = pred_score.xs(latest_date, level="datetime").sort_values(ascending=False)

    target_stocks = set(today_signal.head(topk).index)

    if current_positions is None:
        current_positions = set()
    else:
        current_positions = set(current_positions)

    # 计算调仓
    to_buy = target_stocks - current_positions
    to_sell = current_positions - target_stocks

    # 限制每次调仓数量
    if len(to_sell) > n_drop:
        # 优先卖出得分最低的
        sell_scores = {s: today_signal.get(s, float("-inf")) for s in to_sell}
        to_sell = set(sorted(sell_scores, key=sell_scores.get)[:n_drop])
        to_buy = set(list(to_buy)[:n_drop])  # 买入数量匹配卖出

    _print_separator(f"调仓计划 - {latest_date.strftime('%Y-%m-%d')}")
    print(f"\n目标持仓数: {topk} | 当前持仓数: {len(current_positions)} | 每次最大调仓: {n_drop}")

    if to_sell:
        print(f"\n卖出 ({len(to_sell)} 只):")
        for stock in sorted(to_sell):
            score = today_signal.get(stock, float("nan"))
            print(f"  SELL  {stock:<12s} 得分: {score:+.6f}")

    if to_buy:
        print(f"\n买入 ({len(to_buy)} 只):")
        for stock in sorted(to_buy, key=lambda s: today_signal.get(s, 0), reverse=True):
            score = today_signal.get(stock, float("nan"))
            print(f"  BUY   {stock:<12s} 得分: {score:+.6f}")

    hold = current_positions - to_sell
    if hold:
        print(f"\n继续持有 ({len(hold)} 只):")
        for stock in sorted(hold, key=lambda s: today_signal.get(s, 0), reverse=True):
            score = today_signal.get(stock, float("nan"))
            print(f"  HOLD  {stock:<12s} 得分: {score:+.6f}")

    # 导出调仓计划
    plan_file = output_dir / f"trading_plan_{latest_date.strftime('%Y%m%d')}.csv"
    plan_rows = []
    for stock in to_sell:
        plan_rows.append({"instrument": stock, "action": "SELL", "score": today_signal.get(stock, float("nan"))})
    for stock in to_buy:
        plan_rows.append({"instrument": stock, "action": "BUY", "score": today_signal.get(stock, float("nan"))})
    for stock in hold:
        plan_rows.append({"instrument": stock, "action": "HOLD", "score": today_signal.get(stock, float("nan"))})

    if plan_rows:
        plan_df = pd.DataFrame(plan_rows).sort_values("score", ascending=False)
        plan_df.to_csv(plan_file, index=False, encoding="utf-8-sig")
        print(f"\n调仓计划已导出: {plan_file}")

    return {"to_buy": to_buy, "to_sell": to_sell, "hold": hold}


# ============================================================
# 主命令
# ============================================================


class DailyTrading:
    """每日交易信号生成工具。"""

    def __init__(
        self,
        provider_uri=DEFAULT_PROVIDER_URI,
        region="cn",
        output_dir="./output",
    ):
        """
        初始化。

        Parameters
        ----------
        provider_uri : str
            Qlib 数据目录
        region : str
            市场区域，"cn" 或 "us"
        output_dir : str
            输出目录
        """
        self.provider_uri = provider_uri
        self.region = region
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        region_map = {"cn": REG_CN}
        qlib.init(provider_uri=provider_uri, region=region_map.get(region, region))
        logger.info(f"Qlib 初始化完成: provider_uri={provider_uri}, region={region}")

    def train_and_signal(
        self,
        experiment_name="daily_trading",
        instruments="csi300",
        start_time="2018-01-01",
        end_time=None,
        train_end="2023-12-31",
        valid_start="2024-01-01",
        valid_end="2024-06-30",
        test_start="2024-07-01",
        topk=30,
        n_drop=3,
        account=1000000,
        benchmark=DEFAULT_BENCHMARK,
        run_backtest=True,
    ):
        """
        训练模型并生成交易信号（首次使用或定期重训练时运行）。

        Parameters
        ----------
        experiment_name : str
            实验名称
        instruments : str
            股票池，如 "csi300", "csi500"
        start_time : str
            数据起始时间
        end_time : str or None
            数据截止时间，None 使用今天
        train_end : str
            训练集截止时间
        valid_start / valid_end : str
            验证集时间段
        test_start : str
            测试集（信号生成）起始时间
        topk : int
            目标持仓股票数
        n_drop : int
            每次最大换仓数
        account : int
            回测初始资金
        benchmark : str
            基准指数
        run_backtest : bool
            是否运行回测
        """
        if end_time is None:
            end_time = datetime.now().strftime("%Y-%m-%d")

        _print_separator("步骤 1: 配置数据集与模型")
        dataset_config = _get_dataset_config(
            instruments=instruments,
            start_time=start_time,
            end_time=end_time,
            train_end=train_end,
            valid_start=valid_start,
            valid_end=valid_end,
            test_start=test_start,
        )

        model = init_instance_by_config(DEFAULT_MODEL_CONFIG)
        dataset = init_instance_by_config(dataset_config)

        print(f"  股票池:     {instruments}")
        print(f"  训练区间:   {start_time} ~ {train_end}")
        print(f"  验证区间:   {valid_start} ~ {valid_end}")
        print(f"  测试/信号:  {test_start} ~ {end_time}")

        _print_separator("步骤 2: 训练模型")
        task_config = {"model": DEFAULT_MODEL_CONFIG, "dataset": dataset_config}

        with R.start(experiment_name=experiment_name):
            R.log_params(**flatten_dict(task_config))
            model.fit(dataset)
            R.save_objects(**{"params.pkl": model})
            logger.info("模型训练完成并已保存")

            recorder = R.get_recorder()
            recorder_id = recorder.id

            # 保存预测信号
            _print_separator("步骤 3: 生成预测信号")
            sr = SignalRecord(model, dataset, recorder)
            sr.generate()

            # 信号分析
            sar = SigAnaRecord(recorder)
            sar.generate()

            # 加载预测结果
            pred_score = recorder.load_object("pred.pkl")
            result = _analyze_signal(pred_score, topk=topk, output_dir=self.output_dir)

            # 生成调仓计划（首次无持仓）
            _generate_trading_plan(pred_score, current_positions=None, topk=topk, n_drop=n_drop, output_dir=self.output_dir)

            # 回测验证
            if run_backtest:
                _print_separator("步骤 4: 回测验证")
                port_analysis_config = _get_port_analysis_config(
                    model, dataset, benchmark=benchmark, topk=topk, n_drop=n_drop, account=account
                )
                port_analysis_config["backtest"]["start_time"] = test_start
                port_analysis_config["backtest"]["end_time"] = end_time

                par = PortAnaRecord(recorder, port_analysis_config, "day")
                par.generate()

                # 输出回测摘要
                report = recorder.load_object("portfolio_analysis/report_normal_1day.pkl")
                self._print_backtest_summary(report, benchmark)

        _print_separator("完成")
        print(f"  实验名称:   {experiment_name}")
        print(f"  Recorder ID: {recorder_id}")
        print(f"  输出目录:   {self.output_dir.resolve()}")
        print(f"\n后续每日运行:")
        print(f"  python daily_signal.py generate_signal \\")
        print(f"      --experiment_name={experiment_name} \\")
        print(f"      --recorder_id={recorder_id}")

    def generate_signal(
        self,
        experiment_name="daily_trading",
        recorder_id=None,
        instruments="csi300",
        test_start="2024-07-01",
        end_time=None,
        topk=30,
        n_drop=3,
        current_positions=None,
    ):
        """
        加载已训练的模型，生成最新交易信号（每日运行）。

        Parameters
        ----------
        experiment_name : str
            实验名称
        recorder_id : str or None
            Recorder ID，None 则使用最新的
        instruments : str
            股票池
        test_start : str
            信号生成的起始日期
        end_time : str or None
            截止日期，None 使用今天
        topk : int
            目标持仓股票数
        n_drop : int
            每次最大换仓数
        current_positions : str or None
            当前持仓，逗号分隔的股票代码（如 "SH600000,SZ000001"）
        """
        if end_time is None:
            end_time = datetime.now().strftime("%Y-%m-%d")

        _print_separator("加载模型")

        # 获取 recorder
        if recorder_id:
            recorder = R.get_recorder(recorder_id=recorder_id, experiment_name=experiment_name)
        else:
            exp = R.get_exp(experiment_name=experiment_name)
            recorders = exp.list_recorders(rtype=exp.RT_L)
            if not recorders:
                logger.error(f"实验 '{experiment_name}' 中没有找到 recorder，请先运行 train_and_signal")
                return
            recorder_id = list(recorders.keys())[-1]
            recorder = recorders[recorder_id]
            logger.info(f"使用最新的 Recorder: {recorder_id}")

        model = recorder.load_object("params.pkl")
        print(f"  模型已加载: {experiment_name}/{recorder_id}")

        _print_separator("构建最新数据集")
        dataset_config = _get_dataset_config(
            instruments=instruments,
            end_time=end_time,
            test_start=test_start,
        )
        dataset = init_instance_by_config(dataset_config)
        print(f"  信号区间: {test_start} ~ {end_time}")

        _print_separator("生成预测信号")
        pred_score = model.predict(dataset, segment="test")

        # 分析信号
        result = _analyze_signal(pred_score, topk=topk, output_dir=self.output_dir)

        # 解析当前持仓
        pos_list = None
        if current_positions:
            pos_list = [p.strip() for p in current_positions.split(",") if p.strip()]
            print(f"\n当前持仓 ({len(pos_list)} 只): {pos_list}")

        # 生成调仓计划
        _generate_trading_plan(pred_score, current_positions=pos_list, topk=topk, n_drop=n_drop, output_dir=self.output_dir)

    def backtest_only(
        self,
        experiment_name="daily_trading",
        recorder_id=None,
        instruments="csi300",
        test_start="2024-07-01",
        end_time=None,
        topk=30,
        n_drop=3,
        account=1000000,
        benchmark=DEFAULT_BENCHMARK,
    ):
        """
        仅运行回测，评估模型表现。

        Parameters
        ----------
        experiment_name : str
            实验名称
        recorder_id : str or None
            Recorder ID
        """
        if end_time is None:
            end_time = datetime.now().strftime("%Y-%m-%d")

        _print_separator("加载模型")
        if recorder_id:
            recorder = R.get_recorder(recorder_id=recorder_id, experiment_name=experiment_name)
        else:
            exp = R.get_exp(experiment_name=experiment_name)
            recorders = exp.list_recorders(rtype=exp.RT_L)
            recorder_id = list(recorders.keys())[-1]
            recorder = recorders[recorder_id]

        model = recorder.load_object("params.pkl")
        print(f"  模型已加载: {experiment_name}/{recorder_id}")

        dataset_config = _get_dataset_config(
            instruments=instruments,
            end_time=end_time,
            test_start=test_start,
        )
        dataset = init_instance_by_config(dataset_config)

        _print_separator("运行回测")
        from qlib.contrib.evaluate import backtest_daily, risk_analysis

        strategy_config = {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy.signal_strategy",
            "kwargs": {
                "signal": (model, dataset),
                "topk": topk,
                "n_drop": n_drop,
            },
        }
        executor_config = {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {
                "time_per_step": "day",
                "generate_portfolio_metrics": True,
            },
        }

        portfolio_metric_dict, indicator_dict = backtest_daily(
            start_time=test_start,
            end_time=end_time,
            strategy=strategy_config,
            executor=executor_config,
            account=account,
            benchmark=benchmark,
        )

        report_normal, positions_normal = portfolio_metric_dict.get("1day")
        self._print_backtest_summary(report_normal, benchmark)

        # 输出最终持仓
        if positions_normal:
            latest_date = max(positions_normal.keys())
            latest_pos = positions_normal[latest_date]
            _print_separator(f"最终持仓 - {latest_date}")
            stock_list = []
            if hasattr(latest_pos, "position"):
                for stock, info in latest_pos.position.items():
                    if stock != "cash":
                        stock_list.append(stock)
                        amount = info.get("amount", "N/A")
                        print(f"  {stock:<12s} 数量: {amount}")
            print(f"\n持仓股票代码（可用于 generate_signal --current_positions）:")
            print(f"  {','.join(stock_list)}")

    def list_experiments(self):
        """列出所有可用的实验和 Recorder。"""
        _print_separator("实验列表")
        exps = R.list_experiments()
        if not exps:
            print("  暂无实验记录。请先运行 train_and_signal 命令。")
            return

        for exp_name, exp_info in exps.items():
            print(f"\n  实验: {exp_name}")
            try:
                exp = R.get_exp(experiment_name=exp_name)
                recorders = exp.list_recorders(rtype=exp.RT_L)
                if recorders:
                    for rid, rec in recorders.items():
                        status = getattr(rec, "status", "unknown")
                        print(f"    Recorder: {rid} (status: {status})")
                else:
                    print("    （无 Recorder）")
            except Exception as e:
                print(f"    读取失败: {e}")

    def _print_backtest_summary(self, report, benchmark):
        """打印回测摘要。"""
        from qlib.contrib.evaluate import risk_analysis

        _print_separator("回测结果摘要")

        analysis = {}
        analysis["超额收益(不含成本)"] = risk_analysis(report["return"] - report["bench"])
        analysis["超额收益(含成本)"] = risk_analysis(report["return"] - report["bench"] - report["cost"])

        for name, result in analysis.items():
            print(f"\n  {name}:")
            if hasattr(result, "to_string"):
                for line in result.to_string().split("\n"):
                    print(f"    {line}")

        # 简洁摘要
        total_return = report["return"].sum()
        bench_return = report["bench"].sum()
        total_cost = report["cost"].sum()
        trading_days = len(report)

        _print_separator("关键指标")
        print(f"  交易天数:        {trading_days}")
        print(f"  策略总收益:      {total_return:+.4f} ({total_return * 100:+.2f}%)")
        print(f"  基准总收益:      {bench_return:+.4f} ({bench_return * 100:+.2f}%)")
        print(f"  超额收益:        {(total_return - bench_return):+.4f} ({(total_return - bench_return) * 100:+.2f}%)")
        print(f"  交易成本:        {total_cost:.4f} ({total_cost * 100:.2f}%)")
        print(f"  净超额收益:      {(total_return - bench_return - total_cost):+.4f} ({(total_return - bench_return - total_cost) * 100:+.2f}%)")


if __name__ == "__main__":
    fire.Fire(DailyTrading)
