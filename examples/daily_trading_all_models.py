"""
多模型 Benchmark 选优与集成交易信号脚本

直接读取 benchmarks/ 目录中的 YAML 配置，训练和评估所有可用模型（含 ML 模型
和规则型技术指标模型），在统一回测条件下比较投资组合回报，自动选出 Top-N ML
模型并 IC 加权集成用于实战交易。

Usage:
    # 1. 跑 benchmark：训练所有可用模型并评估（默认 dataset=all）
    screen -L -S mysession
    screen -L -S mysession --instruments=csi300

    # 按不同指标排名
    python daily_trading_all_models.py run_benchmark --rank_by=sharpe
    python daily_trading_all_models.py run_benchmark --rank_by=ar

    # 只跑特定数据集的模型
    python daily_trading_all_models.py run_benchmark --dataset=Alpha158

    # 只跑指定模型
    python daily_trading_all_models.py run_benchmark --models="LightGBM,LSTM,GRU"

    # 2. 选出最优 ML 模型并生成集成交易信号
    python daily_trading_all_models.py select_and_predict --top_n=5

    # 3. 日常预测（从缓存加载）
    python daily_trading_all_models.py predict

    # 查看所有可用模型
    python daily_trading_all_models.py list_models
"""

import copy
import json
import time
import pickle
import logging
import importlib

import numpy as np
import pandas as pd
import fire
from datetime import datetime
from pathlib import Path
from ruamel.yaml import YAML

import qlib
from qlib.constant import REG_CN
from qlib.utils import init_instance_by_config
from qlib.workflow import R
from qlib.model.trainer import task_train
from qlib.log import get_module_logger

logger = get_module_logger("EnsembleTrading")


def _setup_file_logging(log_dir="./logs"):
    """为 logger 添加按日期分类的文件日志。"""
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    log_file = log_path / f"{datetime.now():%Y-%m-%d}.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logging.getLogger().addHandler(fh)
    logger.info(f"日志文件: {log_file}")


_setup_file_logging()

# ============================================================
# 常量
# ============================================================

SCRIPT_DIR = Path(__file__).parent.resolve()
BENCHMARKS_DIR = SCRIPT_DIR / "benchmarks"

DEFAULT_PROVIDER_URI = "~/.qlib/qlib_data/cn_data"
DEFAULT_BENCHMARK = "SH000300"
EXPERIMENT_PREFIX = "benchmark"

SKIP_MODELS = set()

VARIANT_FILTERS = ("csi500", "multi_freq", "configurable", "multi_pass", "early_stop", "_full")

NON_ML_MODEL_CLASSES = {"FeatureSignalModel"}


# ============================================================
# YAML 扫描与解析
# ============================================================


def _load_yaml(yaml_path):
    """加载 YAML 配置文件。"""
    loader = YAML(typ="safe", pure=True)
    with open(yaml_path, "r") as f:
        return loader.load(f)


def _is_non_ml_model(config):
    """检测是否为非 ML 模型（如纯技术指标策略），用于标注模型类型。"""
    model_class = config.get("task", {}).get("model", {}).get("class", "")
    return model_class in NON_ML_MODEL_CLASSES


def _detect_dependency(model_config):
    """
    根据模型的 module_path 检测所需依赖。

    Returns
    -------
    tuple : (ok: bool, missing_pkg: str or None)
    """
    module_path = model_config.get("module_path", "")
    model_class = model_config.get("class", "")

    checks = []
    if "pytorch" in module_path or "torch" in module_path:
        checks.append("torch")
    if "catboost" in module_path:
        checks.append("catboost")
    if "xgboost" in module_path:
        checks.append("xgboost")
    if "gbdt" in module_path or model_class == "LGBModel":
        checks.append("lightgbm")
    if "double_ensemble" in module_path:
        checks.append("lightgbm")
    if "tensorflow" in module_path or module_path == "tft":
        checks.append("tensorflow")

    for pkg in checks:
        try:
            importlib.import_module(pkg)
        except ImportError:
            return False, pkg

    try:
        importlib.import_module(module_path)
    except ImportError:
        # Fallback: for local qlib modules, check file existence
        if module_path.startswith("qlib."):
            rel = module_path.replace(".", "/") + ".py"
            if (SCRIPT_DIR.parent / rel).exists():
                return True, None
        return False, module_path
    except Exception:
        pass

    return True, None


def _check_file_dependencies(model_config, yaml_dir):
    """
    检查模型配置中引用的外部文件是否存在。

    Returns
    -------
    tuple : (ok: bool, missing_file: str or None)
    """
    kwargs = model_config.get("kwargs", {})
    file_keys = ("model_path", "stock2concept", "stock_index", "pretrained_path")

    for key in file_keys:
        path_str = kwargs.get(key)
        if not path_str:
            continue
        p = Path(path_str)
        if not p.is_absolute():
            candidates = [SCRIPT_DIR / p, yaml_dir / p, Path.cwd() / p]
            if not any(c.exists() for c in candidates):
                return False, f"{key}={path_str}"
        elif not p.exists():
            return False, f"{key}={path_str}"

    return True, None


def _normalize_models_arg(models):
    """将 models 参数统一为集合或 None（表示 all）。"""
    if isinstance(models, (list, tuple)):
        return {str(m).strip() for m in models}
    if isinstance(models, str) and models.lower() != "all":
        return {m.strip() for m in models.split(",")}
    return None


def _scan_benchmarks(dataset="all", models="all"):
    """
    扫描 benchmarks/ 目录，返回匹配的 YAML 配置列表。

    Parameters
    ----------
    dataset : str
        数据集过滤，"all" 扫描每个目录下所有有效配置（如 Alpha158、Alpha360 等），
        或 "Alpha158" / "Alpha360" 只扫描对应数据集
    models : str, list, or tuple
        模型过滤，"all" 或逗号分隔/列表形式的模型目录名

    Returns
    -------
    list of dict : [{"name": str, "dir_name": str, "yaml_path": Path, "config": dict}, ...]
    """
    if not BENCHMARKS_DIR.exists():
        logger.error(f"benchmarks 目录不存在: {BENCHMARKS_DIR}")
        return []

    selected_models = _normalize_models_arg(models)
    is_all = isinstance(dataset, str) and dataset.lower() == "all"

    results = []
    for model_dir in sorted(BENCHMARKS_DIR.iterdir()):
        if not model_dir.is_dir():
            continue
        dir_name = model_dir.name

        if dir_name in SKIP_MODELS:
            continue

        if selected_models and dir_name not in selected_models:
            continue

        if is_all:
            candidates = sorted(model_dir.glob("workflow_config_*.yaml"))
        else:
            candidates = sorted(model_dir.glob(f"workflow_config_*{dataset}*.yaml"))

        valid = [yf for yf in candidates
                 if not any(tag in yf.name for tag in VARIANT_FILTERS)]

        if not valid:
            continue

        for yaml_file in valid:
            try:
                config = _load_yaml(yaml_file)
            except Exception as e:
                logger.warning(f"无法解析 {yaml_file}: {e}")
                continue

            if "task" not in config:
                continue

            handler_cls = (config.get("task", {}).get("dataset", {}).get("kwargs", {})
                           .get("handler", {}).get("class", ""))
            if handler_cls and handler_cls not in ("DataHandlerLP",):
                exp_name = f"{dir_name}_{handler_cls}"
            else:
                exp_name = dir_name

            results.append({
                "name": exp_name,
                "dir_name": dir_name,
                "yaml_path": yaml_file,
                "config": config,
            })

    seen_names = {}
    for entry in results:
        name = entry["name"]
        if name in seen_names:
            seen_names[name] += 1
        else:
            seen_names[name] = 1

    duplicates = {n for n, cnt in seen_names.items() if cnt > 1}
    if duplicates:
        for entry in results:
            if entry["name"] in duplicates:
                model_cls = entry["config"]["task"]["model"].get("class", "")
                stem = entry["yaml_path"].stem.replace("workflow_config_", "")
                entry["name"] = f"{entry['dir_name']}_{stem}"

    return results


def _override_config(config, instruments, start_time, end_time,
                     train_end, valid_start, valid_end, test_start):
    """
    用用户指定的时间段和股票池覆盖 YAML 配置中的默认值。

    修改是 in-place 的。保留原配置中非标准 segments（如 pretrain）。
    """
    task = config["task"]
    ds_kwargs = task["dataset"]["kwargs"]

    handler_kwargs = ds_kwargs["handler"]["kwargs"]
    handler_kwargs["start_time"] = start_time
    handler_kwargs["end_time"] = end_time
    handler_kwargs["instruments"] = instruments
    handler_class = ds_kwargs["handler"].get("class", "")
    _supports_fit_time = handler_class not in ("DataHandlerLP", "DataHandler")
    if _supports_fit_time and ("fit_start_time" in handler_kwargs or "learn_processors" in handler_kwargs):
        handler_kwargs["fit_start_time"] = start_time
        handler_kwargs["fit_end_time"] = train_end

    old_segments = ds_kwargs.get("segments", {})
    new_segments = {
        "train": [start_time, train_end],
        "valid": [valid_start, valid_end],
        "test": [test_start, end_time],
    }
    for key in old_segments:
        if key not in new_segments:
            new_segments[key] = old_segments[key]
    ds_kwargs["segments"] = new_segments

    records = task.get("record", [])
    if isinstance(records, dict):
        records = [records]
    for rec in records:
        rec_kwargs = rec.get("kwargs", {})
        port_cfg = rec_kwargs.get("config", None)
        if port_cfg and "backtest" in port_cfg:
            port_cfg["backtest"]["start_time"] = test_start
            port_cfg["backtest"]["end_time"] = end_time

    if "data_handler_config" in config:
        dhc = config["data_handler_config"]
        dhc["start_time"] = start_time
        dhc["end_time"] = end_time
        dhc["instruments"] = instruments
        if _supports_fit_time and ("fit_start_time" in dhc or "learn_processors" in dhc):
            dhc["fit_start_time"] = start_time
            dhc["fit_end_time"] = train_end

    if "port_analysis_config" in config:
        pac = config["port_analysis_config"]
        if "backtest" in pac:
            pac["backtest"]["start_time"] = test_start
            pac["backtest"]["end_time"] = end_time


# ============================================================
# 规则型模型独立评估
# ============================================================


def _run_rule_model(config, exp_name, instruments, start_time, end_time,
                    train_end, valid_start, valid_end, test_start,
                    skip_backtest=False):
    """
    独立评估规则型模型（FeatureSignalModel），不走 task_train 流程。

    规则型模型不需要训练，只需从特征公式产生信号后评估 IC/ICIR 和回测。
    这里手动构建 DatasetH（不注入 fit_start_time），避免与 DataHandlerLP 的
    兼容性问题。

    Returns
    -------
    recorder : Recorder
    """
    from qlib.data.dataset import Dataset
    from qlib.model.base import Model
    from qlib.utils import fill_placeholder

    task = copy.deepcopy(config["task"])

    # --- 构建 handler 配置（移除 fit_start_time / fit_end_time） ---
    handler_cfg = task["dataset"]["kwargs"]["handler"]
    hkw = handler_cfg.get("kwargs", {})
    hkw["start_time"] = start_time
    hkw["end_time"] = end_time
    hkw["instruments"] = instruments
    hkw.pop("fit_start_time", None)
    hkw.pop("fit_end_time", None)

    # --- segments ---
    segments = {
        "train": [start_time, train_end],
        "valid": [valid_start, valid_end],
        "test": [test_start, end_time],
    }
    task["dataset"]["kwargs"]["segments"] = segments

    # --- 创建 dataset 和 model ---
    dataset = init_instance_by_config(task["dataset"], accept_types=Dataset)
    model = init_instance_by_config(task["model"], accept_types=Model)
    model.fit(dataset)

    # --- 确保 record 包含 SigAnaRecord ---
    records = task.get("record", [])
    if isinstance(records, dict):
        records = [records]

    has_sig_ana = any(r.get("class") == "SigAnaRecord" for r in records)
    if not has_sig_ana:
        sig_idx = next(
            (i for i, r in enumerate(records) if r.get("class") == "SignalRecord"),
            len(records) - 1,
        )
        records.insert(sig_idx + 1, {
            "class": "SigAnaRecord",
            "module_path": "qlib.workflow.record_temp",
            "kwargs": {"ana_long_short": False, "ann_scaler": 252},
        })

    if skip_backtest:
        records = [r for r in records if r.get("class", "") != "PortAnaRecord"]

    # --- 更新 backtest 时间 ---
    for rec in records:
        rec_kwargs = rec.get("kwargs", {})
        port_cfg = rec_kwargs.get("config", None)
        if port_cfg and "backtest" in port_cfg:
            port_cfg["backtest"]["start_time"] = test_start
            port_cfg["backtest"]["end_time"] = end_time

    task["record"] = records

    # --- 在 qlib experiment 中运行 ---
    with R.start(experiment_name=exp_name):
        recorder = R.get_recorder()
        R.save_objects(**{"params.pkl": model})
        R.save_objects(**{"task": task})
        dataset.config(dump_all=False, recursive=True)
        R.save_objects(**{"dataset": dataset})

        placeholder_value = {"<MODEL>": model, "<DATASET>": dataset}
        filled_task = fill_placeholder(copy.deepcopy(task), placeholder_value)

        filled_records = filled_task.get("record", [])
        if isinstance(filled_records, dict):
            filled_records = [filled_records]
        for record in filled_records:
            r = init_instance_by_config(
                record, recorder=recorder,
                default_module="qlib.workflow.record_temp",
                try_kwargs={"model": model, "dataset": dataset},
            )
            r.generate()

    return recorder


# ============================================================
# 工具函数
# ============================================================


def _print_separator(title="", char="=", width=70):
    if title:
        padding = max((width - len(title) - 2) // 2, 1)
        print(f"\n{char * padding} {title} {char * padding}")
    else:
        print(f"\n{char * width}")


def _standardize_by_date(series):
    """按日期对预测值做 z-score 标准化。"""
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    return series.groupby("datetime").transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 0 else x - x.mean()
    )


# ============================================================
# 主类
# ============================================================


class EnsembleTrading:
    """基于 Benchmark 选优的多模型集成交易工具。"""

    def __init__(
        self,
        provider_uri=DEFAULT_PROVIDER_URI,
        region="cn",
        output_dir="./output",
        cache_dir="./model_cache",
    ):
        self.provider_uri = provider_uri
        self.region = region
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        region_map = {"cn": REG_CN}
        qlib.init(provider_uri=provider_uri, region=region_map.get(region, region))
        logger.info(f"Qlib 初始化完成: provider_uri={provider_uri}, region={region}")

    # ----------------------------------------------------------
    # 缓存
    # ----------------------------------------------------------

    def _cache_meta_path(self):
        return self.cache_dir / "cache_meta.json"

    def _save_cache(self, model_name, model_obj, instruments):
        path = self.cache_dir / f"{model_name}_{instruments}.pkl"
        with open(path, "wb") as f:
            pickle.dump(model_obj, f)

    def _load_cache(self, model_name, instruments):
        path = self.cache_dir / f"{model_name}_{instruments}.pkl"
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return pickle.load(f)

    def _save_cache_meta(self, meta):
        with open(self._cache_meta_path(), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    def _load_cache_meta(self):
        path = self._cache_meta_path()
        if not path.exists():
            return None
        with open(path, "r") as f:
            return json.load(f)

    # ----------------------------------------------------------
    # 集成
    # ----------------------------------------------------------

    def _ensemble_predictions(self, predictions, model_ics):
        """IC 加权集成多模型预测。"""
        weights = {}
        for name, ic in model_ics.items():
            if name in predictions:
                weights[name] = max(ic, 0.0)

        total_weight = sum(weights.values())
        if total_weight == 0:
            logger.warning("所有模型 IC <= 0，使用等权平均")
            weights = {name: 1.0 for name in predictions}
            total_weight = len(predictions)

        std_preds = {name: _standardize_by_date(pred) for name, pred in predictions.items()}

        common_index = std_preds[list(std_preds.keys())[0]].index
        for name in list(std_preds.keys())[1:]:
            common_index = common_index.intersection(std_preds[name].index)

        ensemble = pd.Series(0.0, index=common_index)
        for name, pred in std_preds.items():
            w = weights.get(name, 0.0) / total_weight
            ensemble += w * pred.reindex(common_index).fillna(0.0)

        return ensemble

    # ----------------------------------------------------------
    # 回测
    # ----------------------------------------------------------

    def _run_backtest(self, ensemble_pred, test_start, end_time, topk, n_drop,
                      account, benchmark):
        from qlib.contrib.evaluate import backtest_daily
        strategy_config = {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy.signal_strategy",
            "kwargs": {"signal": ensemble_pred, "topk": topk, "n_drop": n_drop},
        }
        executor_config = {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
        }
        report, positions = backtest_daily(
            start_time=test_start, end_time=end_time,
            strategy=strategy_config, executor=executor_config,
            account=account, benchmark=benchmark,
        )
        return report, positions

    def _print_backtest_summary(self, report, benchmark):
        from qlib.contrib.evaluate import risk_analysis
        _print_separator("回测结果摘要")

        for label, series in [
            ("超额收益(不含成本)", report["return"] - report["bench"]),
            ("超额收益(含成本)", report["return"] - report["bench"] - report["cost"]),
        ]:
            result = risk_analysis(series)
            print(f"\n  {label}:")
            if hasattr(result, "to_string"):
                for line in result.to_string().split("\n"):
                    print(f"    {line}")

        total_ret = report["return"].sum()
        bench_ret = report["bench"].sum()
        cost = report["cost"].sum()
        excess = total_ret - bench_ret

        _print_separator("关键指标")
        print(f"  交易天数:        {len(report)}")
        print(f"  策略总收益:      {total_ret:+.4f} ({total_ret * 100:+.2f}%)")
        print(f"  基准总收益:      {bench_ret:+.4f} ({bench_ret * 100:+.2f}%)")
        print(f"  超额收益:        {excess:+.4f} ({excess * 100:+.2f}%)")
        print(f"  交易成本:        {cost:.4f} ({cost * 100:.2f}%)")
        print(f"  净超额收益:      {excess - cost:+.4f} ({(excess - cost) * 100:+.2f}%)")

    # ----------------------------------------------------------
    # 输出
    # ----------------------------------------------------------

    def _output_recommendations(self, ensemble_pred, topk, n_drop,
                                current_positions=None):
        if isinstance(ensemble_pred, pd.DataFrame):
            ensemble_pred = ensemble_pred.iloc[:, 0]

        latest_date = ensemble_pred.index.get_level_values("datetime").max()
        today_signal = ensemble_pred.xs(latest_date, level="datetime").sort_values(ascending=False)

        _print_separator(f"集成交易信号 - {latest_date.strftime('%Y-%m-%d')}")

        buy_list = today_signal.head(topk)
        print(f"\n  买入推荐 Top {topk}（集成得分从高到低）：")
        print(f"  {'-' * 42}")
        for i, (stock, score) in enumerate(buy_list.items(), 1):
            print(f"    {i:2d}. {stock:<12s} 得分: {score:+.6f}")

        avoid_list = today_signal.tail(topk)
        print(f"\n  回避推荐 Bottom {topk}（得分最低）：")
        print(f"  {'-' * 42}")
        for i, (stock, score) in enumerate(avoid_list.items(), 1):
            print(f"    {i:2d}. {stock:<12s} 得分: {score:+.6f}")

        _print_separator("信号统计")
        print(f"  总标的数:      {len(today_signal)}")
        print(f"  平均得分:      {today_signal.mean():+.6f}")
        print(f"  得分标准差:    {today_signal.std():.6f}")
        print(f"  最高得分:      {today_signal.max():+.6f} ({today_signal.idxmax()})")
        print(f"  最低得分:      {today_signal.min():+.6f} ({today_signal.idxmin()})")

        signal_file = self.output_dir / f"ensemble_signal_{latest_date.strftime('%Y%m%d')}.csv"
        df = today_signal.reset_index()
        df.columns = ["instrument", "score"]
        df["rank"] = range(1, len(df) + 1)
        df["recommendation"] = df["rank"].apply(
            lambda x: "BUY" if x <= topk else ("AVOID" if x > len(df) - topk else "HOLD")
        )
        df.to_csv(signal_file, index=False, encoding="utf-8-sig")
        print(f"\n  信号已导出: {signal_file}")

        if current_positions is not None:
            self._print_rebalance(today_signal, current_positions, topk, n_drop, latest_date)

        return {"latest_date": latest_date, "buy_list": buy_list, "avoid_list": avoid_list}

    def _print_rebalance(self, today_signal, current_positions, topk, n_drop, latest_date):
        if isinstance(current_positions, str):
            current_positions = [p.strip() for p in current_positions.split(",") if p.strip()]
        cur = set(current_positions)
        target = set(today_signal.head(topk).index)
        to_buy = target - cur
        to_sell = cur - target

        if len(to_sell) > n_drop:
            scores = {s: today_signal.get(s, float("-inf")) for s in to_sell}
            to_sell = set(sorted(scores, key=scores.get)[:n_drop])
            to_buy = set(list(to_buy)[:n_drop])

        _print_separator(f"调仓计划 - {latest_date.strftime('%Y-%m-%d')}")
        print(f"\n  目标: {topk} | 当前: {len(cur)} | 每次最大调仓: {n_drop}")

        if to_sell:
            print(f"\n  卖出 ({len(to_sell)} 只):")
            for s in sorted(to_sell):
                print(f"    SELL  {s:<12s} 得分: {today_signal.get(s, float('nan')):+.6f}")
        if to_buy:
            print(f"\n  买入 ({len(to_buy)} 只):")
            for s in sorted(to_buy, key=lambda x: today_signal.get(x, 0), reverse=True):
                print(f"    BUY   {s:<12s} 得分: {today_signal.get(s, float('nan')):+.6f}")

        plan_file = self.output_dir / f"ensemble_plan_{latest_date.strftime('%Y%m%d')}.csv"
        rows = []
        for s in to_sell:
            rows.append({"instrument": s, "action": "SELL", "score": today_signal.get(s, float("nan"))})
        for s in to_buy:
            rows.append({"instrument": s, "action": "BUY", "score": today_signal.get(s, float("nan"))})
        for s in cur - to_sell:
            rows.append({"instrument": s, "action": "HOLD", "score": today_signal.get(s, float("nan"))})
        if rows:
            pd.DataFrame(rows).sort_values("score", ascending=False).to_csv(
                plan_file, index=False, encoding="utf-8-sig"
            )
            print(f"\n  调仓计划已导出: {plan_file}")

    # ----------------------------------------------------------
    # 命令: run_benchmark
    # ----------------------------------------------------------

    def run_benchmark(
        self,
        dataset="all",
        models="all",
        instruments="csi300",
        start_time="2018-01-01",
        end_time=None,
        train_end="2023-12-31",
        valid_start="2024-01-01",
        valid_end="2024-06-30",
        test_start="2024-07-01",
        benchmark=DEFAULT_BENCHMARK,
        skip_backtest=False,
        rank_by="icir",
    ):
        """
        扫描 benchmarks/ 目录，训练所有可用模型（含 ML 和规则型）并评估排名。

        Parameters
        ----------
        dataset : str
            数据集，"all" 扫描每个模型目录下所有有效配置（如 Alpha158、Alpha360 等），
            或 "Alpha158" / "Alpha360" 只扫描对应数据集
        models : str
            模型筛选，"all" 或逗号分隔的模型目录名（如 "LightGBM,LSTM,GRU"）
        instruments : str
            股票池
        skip_backtest : bool
            跳过单模型回测（加快速度）
        rank_by : str
            排名依据，可选 "icir"（默认）、"sharpe"、"ar"
        """
        if end_time is None:
            end_time = datetime.now().strftime("%Y-%m-%d")

        # 1. 扫描
        _print_separator("步骤 1: 扫描 benchmark 模型")
        configs = _scan_benchmarks(dataset=dataset, models=models)

        if not configs:
            print(f"  未找到匹配的 YAML 配置（dataset={dataset}, models={models}）")
            return

        available = []
        skipped_reasons = []
        for entry in configs:
            cfg = entry["config"]
            name = entry["name"]

            model_cfg = cfg["task"]["model"]
            ok, missing = _detect_dependency(model_cfg)
            if not ok:
                skipped_reasons.append((name, f"缺少依赖 '{missing}'"))
                continue

            ok, missing_file = _check_file_dependencies(model_cfg, entry["yaml_path"].parent)
            if not ok:
                skipped_reasons.append((name, f"缺少文件 {missing_file}"))
                continue

            available.append(entry)

        if skipped_reasons:
            print(f"  跳过的模型 ({len(skipped_reasons)}):")
            for sname, reason in skipped_reasons:
                print(f"    - {sname}: {reason}")
                logger.warning(f"跳过 {sname}: {reason}")

        if not available:
            print("  没有可用的模型，请检查依赖。")
            return

        ml_entries = [e for e in available if not _is_non_ml_model(e["config"])]
        rule_entries = [e for e in available if _is_non_ml_model(e["config"])]

        print(f"  数据集:    {dataset}")
        print(f"  股票池:    {instruments}")
        print(f"  训练区间:  {start_time} ~ {train_end}")
        print(f"  验证区间:  {valid_start} ~ {valid_end}")
        print(f"  测试区间:  {test_start} ~ {end_time}")
        print(f"  可用模型 ({len(available)}): ML={len(ml_entries)}, 规则型={len(rule_entries)}")
        for e in available:
            tag = " [规则型]" if _is_non_ml_model(e["config"]) else ""
            print(f"    - {e['name']}{tag}  ({e['yaml_path'].name})")

        results = {}

        # 2a. ML 模型训练
        if ml_entries:
            _print_separator("步骤 2a: ML 模型训练与评估")

        for entry in ml_entries:
            name = entry["name"]
            config = copy.deepcopy(entry["config"])
            exp_name = f"{EXPERIMENT_PREFIX}_{name}"
            model_class = config["task"]["model"].get("class", "?")

            _override_config(
                config, instruments, start_time, end_time,
                train_end, valid_start, valid_end, test_start,
            )

            records = config["task"].get("record", [])
            if isinstance(records, dict):
                records = [records]

            has_sig_ana = any(r.get("class") == "SigAnaRecord" for r in records)
            if not has_sig_ana:
                sig_idx = next(
                    (i for i, r in enumerate(records) if r.get("class") == "SignalRecord"),
                    len(records) - 1,
                )
                records.insert(sig_idx + 1, {
                    "class": "SigAnaRecord",
                    "module_path": "qlib.workflow.record_temp",
                    "kwargs": {"ana_long_short": False, "ann_scaler": 252},
                })

            if skip_backtest:
                records = [r for r in records if r.get("class", "") != "PortAnaRecord"]

            config["task"]["record"] = records

            print(f"\n  [{name}] ({model_class}) 开始训练...")
            t0 = time.time()

            try:
                recorder = task_train(config["task"], experiment_name=exp_name)
                elapsed = time.time() - t0

                metrics = recorder.list_metrics()
                ic = metrics.get("IC", 0.0)
                icir = metrics.get("ICIR", 0.0)
                rank_ic = metrics.get("Rank IC", 0.0)
                rank_icir = metrics.get("Rank ICIR", 0.0)

                ar = metrics.get("1day.excess_return_with_cost.annualized_return", None)
                md = metrics.get("1day.excess_return_with_cost.max_drawdown", None)
                ir = metrics.get("1day.excess_return_with_cost.information_ratio", None)

                model_obj = recorder.load_object("params.pkl")
                self._save_cache(name, model_obj, instruments)

                results[name] = {
                    "ic": ic, "icir": icir,
                    "rank_ic": rank_ic, "rank_icir": rank_icir,
                    "ar": ar, "mdd": md, "sharpe": ir,
                    "model_type": "ML",
                    "elapsed": elapsed,
                    "experiment": exp_name,
                    "recorder_id": recorder.id,
                    "yaml_path": str(entry["yaml_path"]),
                    "dataset_class": config["task"]["dataset"].get("class", "DatasetH"),
                    "handler_class": config["task"]["dataset"]["kwargs"]["handler"].get("class", "Alpha158"),
                }

                ar_str = f" AR={ar:+.4f}" if ar is not None else ""
                md_str = f" MDD={md:+.4f}" if md is not None else ""
                ir_str = f" Sharpe={ir:+.4f}" if ir is not None else ""

                print(f"  [{name}] 完成 {elapsed:.1f}s | IC={ic:+.4f} ICIR={icir:+.4f} RankIC={rank_ic:+.4f} RankICIR={rank_icir:+.4f}{ar_str}{md_str}{ir_str}")

            except Exception as e:
                elapsed = time.time() - t0
                logger.exception(f"[{name}] 训练失败 ({elapsed:.1f}s): {e}")
                print(f"  [{name}] 训练失败 ({elapsed:.1f}s): {e}")

        # 2b. 规则型模型独立评估
        if rule_entries:
            _print_separator("步骤 2b: 规则型模型评估")

        for entry in rule_entries:
            name = entry["name"]
            config = copy.deepcopy(entry["config"])
            exp_name = f"{EXPERIMENT_PREFIX}_{name}"
            model_class = config["task"]["model"].get("class", "?")

            print(f"\n  [{name}] ({model_class} [规则型]) 开始评估...")
            t0 = time.time()

            try:
                recorder = _run_rule_model(
                    config, exp_name, instruments,
                    start_time, end_time,
                    train_end, valid_start, valid_end, test_start,
                    skip_backtest=skip_backtest,
                )
                elapsed = time.time() - t0

                metrics = recorder.list_metrics()
                ic = metrics.get("IC", 0.0)
                icir = metrics.get("ICIR", 0.0)
                rank_ic = metrics.get("Rank IC", 0.0)
                rank_icir = metrics.get("Rank ICIR", 0.0)

                ar = metrics.get("1day.excess_return_with_cost.annualized_return", None)
                md = metrics.get("1day.excess_return_with_cost.max_drawdown", None)
                ir = metrics.get("1day.excess_return_with_cost.information_ratio", None)

                results[name] = {
                    "ic": ic, "icir": icir,
                    "rank_ic": rank_ic, "rank_icir": rank_icir,
                    "ar": ar, "mdd": md, "sharpe": ir,
                    "model_type": "规则型",
                    "elapsed": elapsed,
                    "experiment": exp_name,
                    "recorder_id": recorder.id,
                    "yaml_path": str(entry["yaml_path"]),
                    "dataset_class": config["task"]["dataset"].get("class", "DatasetH"),
                    "handler_class": config["task"]["dataset"]["kwargs"]["handler"].get("class", "DataHandlerLP"),
                }

                ar_str = f" AR={ar:+.4f}" if ar is not None else ""
                md_str = f" MDD={md:+.4f}" if md is not None else ""
                ir_str = f" Sharpe={ir:+.4f}" if ir is not None else ""

                print(f"  [{name}] 完成 {elapsed:.1f}s | IC={ic:+.4f} ICIR={icir:+.4f} RankIC={rank_ic:+.4f} RankICIR={rank_icir:+.4f}{ar_str}{md_str}{ir_str}")

            except Exception as e:
                elapsed = time.time() - t0
                logger.exception(f"[{name}] 评估失败 ({elapsed:.1f}s): {e}")
                print(f"  [{name}] 评估失败 ({elapsed:.1f}s): {e}")

        if not results:
            print("\n  所有模型训练失败。")
            return

        # 3. 排名
        rank_key_map = {"icir": "icir", "sharpe": "sharpe", "ar": "ar"}
        rank_key = rank_key_map.get(rank_by, "icir")
        rank_label = {"icir": "ICIR", "sharpe": "Sharpe", "ar": "AR"}.get(rank_by, "ICIR")

        _print_separator(f"步骤 3: 模型排名（按 {rank_label} 降序）")
        ranked = sorted(
            results.items(),
            key=lambda x: x[1].get(rank_key) if x[1].get(rank_key) is not None else float("-inf"),
            reverse=True,
        )

        print(f"\n  {'排名':>4s} {'模型':<30s} {'类型':<5s} {'IC':>8s} {'ICIR':>8s} {'Sharpe':>8s} {'AR':>8s} {'MDD':>8s} {'耗时':>8s}")
        print(f"  {'-' * 95}")
        for i, (name, m) in enumerate(ranked, 1):
            mt = m.get("model_type", "ML")
            ar_s = f"{m['ar']:>+8.4f}" if m.get("ar") is not None else f"{'N/A':>8s}"
            md_s = f"{m['mdd']:>+8.4f}" if m.get("mdd") is not None else f"{'N/A':>8s}"
            sh_s = f"{m['sharpe']:>+8.4f}" if m.get("sharpe") is not None else f"{'N/A':>8s}"
            print(f"  {i:4d} {name:<30s} {mt:<5s} {m['ic']:>+8.4f} {m['icir']:>+8.4f} {sh_s} {ar_s} {md_s} {m['elapsed']:>7.1f}s")

        # 4. 保存元数据
        cache_meta = {
            "dataset": dataset,
            "instruments": instruments,
            "start_time": start_time,
            "train_end": train_end,
            "valid_start": valid_start,
            "valid_end": valid_end,
            "test_start": test_start,
            "benchmark": benchmark,
            "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "models": results,
        }
        self._save_cache_meta(cache_meta)

        comparison_file = self.output_dir / "model_comparison.csv"
        rows = [{"model": name, **{k: v for k, v in m.items() if k not in ("yaml_path",)}} for name, m in ranked]
        pd.DataFrame(rows).to_csv(comparison_file, index=False)
        print(f"\n  排名已导出: {comparison_file}")

        _print_separator("完成")
        print(f"  输出目录: {self.output_dir.resolve()}")
        print(f"  缓存目录: {self.cache_dir.resolve()}")
        print(f"\n  下一步：选出最优模型并生成交易信号：")
        print(f"    python daily_trading_all_models.py select_and_predict --top_n=5")

    # ----------------------------------------------------------
    # 命令: select_and_predict
    # ----------------------------------------------------------

    def select_and_predict(
        self,
        top_n=5,
        topk=10,
        n_drop=3,
        account=1000000,
        current_positions=None,
    ):
        """
        从 benchmark 结果中选出 Top-N 模型，集成预测，回测验证，输出买卖建议。

        Parameters
        ----------
        top_n : int
            选出最优模型数量
        topk : int
            推荐股票数量
        n_drop : int
            每次最大调仓数
        account : int
            回测初始资金
        current_positions : str or None
            当前持仓，逗号分隔
        """
        meta = self._load_cache_meta()
        if meta is None:
            print("  没有 benchmark 结果，请先运行 run_benchmark。")
            return

        instruments = meta["instruments"]
        test_start = meta["test_start"]
        end_time = datetime.now().strftime("%Y-%m-%d")
        benchmark = meta.get("benchmark", DEFAULT_BENCHMARK)

        # 1. 按 ICIR 排名，选 Top-N（仅 ML 模型参与集成）
        _print_separator("步骤 1: 选出最优 ML 模型")
        all_models = meta["models"]
        ml_models = {n: m for n, m in all_models.items() if m.get("model_type", "ML") == "ML"}
        rule_models = {n: m for n, m in all_models.items() if m.get("model_type", "ML") != "ML"}

        ranked = sorted(ml_models.items(), key=lambda x: x[1]["icir"], reverse=True)
        top_models = ranked[:top_n]

        print(f"  ML 模型: {len(ml_models)} 个, 规则型模型: {len(rule_models)} 个")
        print(f"  从 {len(ml_models)} 个 ML 模型中选出 Top-{top_n} 用于集成：")
        for i, (name, m) in enumerate(top_models, 1):
            print(f"    {i}. {name}  ICIR={m['icir']:+.4f}  IC={m['ic']:+.4f}")
        if rule_models:
            print(f"  规则型模型不参与集成（信号量纲不同），但已包含在排名报告中。")

        # 2. 加载预测
        _print_separator("步骤 2: 加载模型预测")
        predictions = {}
        model_ics = {}

        for name, m in top_models:
            try:
                exp_name = m["experiment"]
                rid = m["recorder_id"]
                recorder = R.get_recorder(recorder_id=rid, experiment_name=exp_name)
                pred = recorder.load_object("pred.pkl")
                if isinstance(pred, pd.DataFrame):
                    pred = pred.iloc[:, 0]
                predictions[name] = pred
                model_ics[name] = m["ic"]
                print(f"  [{name}] 加载成功 ({len(pred)} 条)")
            except Exception as e:
                logger.error(f"  [{name}] 加载失败: {e}")

        if not predictions:
            print("  没有可用的预测数据。")
            return

        # 3. 集成
        _print_separator("步骤 3: IC 加权集成")
        ensemble_pred = self._ensemble_predictions(predictions, model_ics)
        print(f"  集成模型数: {len(predictions)}")

        # 4. 回测
        _print_separator("步骤 4: 回测验证")
        try:
            report, positions = self._run_backtest(
                ensemble_pred, test_start, end_time, topk, n_drop, account, benchmark,
            )
            self._print_backtest_summary(report, benchmark)
        except Exception as e:
            logger.exception(f"回测失败: {e}")

        # 5. 缓存 top 模型信息用于 predict
        top_meta = dict(meta)
        top_meta["top_models"] = {name: m for name, m in top_models if name in predictions}
        top_meta["top_n"] = top_n
        self._save_cache_meta(top_meta)

        # 6. 输出推荐
        self._output_recommendations(ensemble_pred, topk, n_drop, current_positions)

        _print_separator("完成")
        print(f"\n  后续每日运行：")
        print(f"    python daily_trading_all_models.py predict --topk={topk}")

    # ----------------------------------------------------------
    # 命令: predict
    # ----------------------------------------------------------

    def predict(
        self,
        instruments=None,
        test_start=None,
        end_time=None,
        topk=10,
        n_drop=3,
        current_positions=None,
    ):
        """
        加载缓存中的 Top-N 模型，构建最新数据集，生成集成信号。

        Parameters
        ----------
        instruments : str or None
            股票池，None 使用训练时的设置
        test_start : str or None
            信号起始日期
        end_time : str or None
            截止日期，None 使用今天
        topk : int
            推荐股票数量
        current_positions : str or None
            当前持仓，逗号分隔
        """
        meta = self._load_cache_meta()
        if meta is None:
            print("  没有缓存，请先运行 run_benchmark 和 select_and_predict。")
            return

        top_models = meta.get("top_models", meta.get("models", {}))
        if not top_models:
            print("  没有可用模型。")
            return

        if instruments is None:
            instruments = meta["instruments"]
        if test_start is None:
            test_start = meta["test_start"]
        if end_time is None:
            end_time = datetime.now().strftime("%Y-%m-%d")

        _print_separator("加载缓存模型")
        print(f"  训练时间: {meta['trained_at']}")
        print(f"  股票池:   {instruments}")
        print(f"  信号区间: {test_start} ~ {end_time}")

        loaded = {}
        model_ics = {}

        for name, info in top_models.items():
            model = self._load_cache(name, instruments)
            if model is not None:
                loaded[name] = {"model": model, "info": info}
                model_ics[name] = info["ic"]
                print(f"  [{name}] 已加载 (IC={info['ic']:+.4f})")
            else:
                logger.warning(f"  [{name}] 缓存缺失")

        if not loaded:
            print("  没有可用的缓存模型。")
            return

        # 按 dataset/handler 类型分组构建数据集
        _print_separator("构建最新数据集")
        ds_params = dict(
            instruments=instruments,
            start_time=meta["start_time"], end_time=end_time,
            train_end=meta["train_end"],
            valid_start=meta["valid_start"], valid_end=meta["valid_end"],
            test_start=test_start,
        )

        datasets_cache = {}
        predictions = {}

        _print_separator("生成预测信号")
        for name, item in loaded.items():
            info = item["info"]
            yaml_path = info.get("yaml_path")

            try:
                if yaml_path and Path(yaml_path).exists():
                    config = copy.deepcopy(_load_yaml(yaml_path))
                    _override_config(
                        config, instruments, ds_params["start_time"], end_time,
                        ds_params["train_end"], ds_params["valid_start"],
                        ds_params["valid_end"], test_start,
                    )
                    ds_config = config["task"]["dataset"]
                else:
                    ds_config = self._build_fallback_dataset(info, ds_params)

                ds_key = json.dumps(ds_config, sort_keys=True, default=str)
                if ds_key not in datasets_cache:
                    datasets_cache[ds_key] = init_instance_by_config(ds_config)
                dataset = datasets_cache[ds_key]

                pred = item["model"].predict(dataset, segment="test")
                if isinstance(pred, pd.DataFrame):
                    pred = pred.iloc[:, 0]
                predictions[name] = pred
                print(f"  [{name}] 预测完成 ({len(pred)} 条)")

            except Exception as e:
                logger.exception(f"  [{name}] 预测失败: {e}")

        if not predictions:
            print("  所有模型预测失败。")
            return

        ensemble_pred = self._ensemble_predictions(predictions, model_ics)
        self._output_recommendations(ensemble_pred, topk, n_drop, current_positions)

    def _build_fallback_dataset(self, info, ds_params):
        """当 YAML 路径不可用时，根据元信息构建基础数据集配置。"""
        handler_class = info.get("handler_class", "Alpha158")
        dataset_class = info.get("dataset_class", "DatasetH")

        ds_config = {
            "class": dataset_class,
            "module_path": "qlib.data.dataset",
            "kwargs": {
                "handler": {
                    "class": handler_class,
                    "module_path": "qlib.contrib.data.handler",
                    "kwargs": {
                        "start_time": ds_params["start_time"],
                        "end_time": ds_params["end_time"],
                        "fit_start_time": ds_params["start_time"],
                        "fit_end_time": ds_params["train_end"],
                        "instruments": ds_params["instruments"],
                    },
                },
                "segments": {
                    "train": [ds_params["start_time"], ds_params["train_end"]],
                    "valid": [ds_params["valid_start"], ds_params["valid_end"]],
                    "test": [ds_params["test_start"], ds_params["end_time"]],
                },
            },
        }
        if dataset_class == "TSDatasetH":
            ds_config["kwargs"]["step_len"] = 20
        return ds_config

    # ----------------------------------------------------------
    # 命令: list_models
    # ----------------------------------------------------------

    def list_models(self, dataset="all"):
        """
        列出 benchmarks/ 中所有可用模型。

        Parameters
        ----------
        dataset : str
            筛选数据集，"all" 列出全部，或 "Alpha158" / "Alpha360" 只列对应数据集
        """
        _print_separator(f"Benchmark 模型列表 ({dataset})")

        configs = _scan_benchmarks(dataset=dataset, models="all")

        print(f"\n  {'模型':<25s} {'模型类':>20s} {'数据集类':>14s} {'依赖':>10s} {'状态':>6s}")
        print(f"  {'-' * 80}")

        for entry in configs:
            cfg = entry["config"]
            model_cfg = cfg["task"]["model"]
            ds_cls = cfg["task"]["dataset"].get("class", "?")

            ok, missing = _detect_dependency(model_cfg)
            if ok:
                ok_f, missing_f = _check_file_dependencies(model_cfg, entry["yaml_path"].parent)
                if ok_f:
                    mt = "规则型" if _is_non_ml_model(cfg) else "ML"
                    status = f"可用({mt})"
                else:
                    status = f"缺文件"
                    missing = missing_f
            else:
                status = f"缺 {missing}"
            print(f"  {entry['name']:<25s} {model_cfg.get('class', '?'):>20s} {ds_cls:>14s} {(missing or '无'):>10s} {status:>10s}")

        meta = self._load_cache_meta()
        if meta and "models" in meta:
            models = meta["models"]
            print(f"\n  已有 benchmark 结果 ({meta['trained_at']}, {len(models)} 个模型):")
            ranked = sorted(models.items(), key=lambda x: x[1].get("icir", 0), reverse=True)
            for i, (name, m) in enumerate(ranked[:10], 1):
                print(f"    {i:2d}. {name:<25s} ICIR={m.get('icir', 0):+.4f}  IC={m.get('ic', 0):+.4f}")
            if len(ranked) > 10:
                print(f"    ... 共 {len(ranked)} 个模型")

        print(f"\n  使用示例:")
        print(f"    python daily_trading_all_models.py run_benchmark --dataset={dataset}")
        print(f"    python daily_trading_all_models.py run_benchmark --models='LightGBM,LSTM'")
        print(f"    python daily_trading_all_models.py select_and_predict --top_n=5")


if __name__ == "__main__":
    fire.Fire(EnsembleTrading)
