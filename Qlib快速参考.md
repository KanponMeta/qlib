# Qlib 快速参考指南

> 这是一个快速查询手册，用于日常开发时快速查找常用命令和配置。
> 
> 详细内容请参考：[[Qlib项目深度解析.md]]

---

## 🚀 快速开始

### 安装
```bash
pip install pyqlib
```

### 获取数据
```bash
# 方法 1: 社区数据源（推荐）
wget https://github.com/chenditc/investment_data/releases/latest/download/qlib_bin.tar.gz
mkdir -p ~/.qlib/qlib_data/cn_data
tar -zxvf qlib_bin.tar.gz -C ~/.qlib/qlib_data/cn_data --strip-components=1

# 方法 2: 官方脚本
python -m qlib.cli.data qlib_data --target_dir ~/.qlib/qlib_data/cn_data --region cn
```

### 最简单的运行
```bash
cd examples
qrun benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml
```

---

## 📋 常用代码模板

### 基础工作流
```python
import qlib
from qlib.constant import REG_CN
from qlib.utils import init_instance_by_config
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord, SigAnaRecord, PortAnaRecord

# 1. 初始化
qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region=REG_CN)

# 2. 配置
model_config = {...}
dataset_config = {...}

# 3. 创建实例
model = init_instance_by_config(model_config)
dataset = init_instance_by_config(dataset_config)

# 4. 训练和评估
with R.start(experiment_name="exp_name"):
    model.fit(dataset)
    R.save_objects(trained_model=model)
    
    recorder = R.get_recorder()
    SignalRecord(model, dataset, recorder).generate()
    SigAnaRecord(recorder).generate()
    PortAnaRecord(recorder, port_config, "day").generate()
```

---

## 🎨 配置速查

### DataHandler 配置
```python
# Alpha158 (158 个因子)
{
    "class": "Alpha158",
    "module_path": "qlib.contrib.data.handler",
    "kwargs": {
        "start_time": "2008-01-01",
        "end_time": "2020-08-01",
        "instruments": "csi300",  # 或 "csi500", "csi100"
        "infer_processors": [
            {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature"}},
            {"class": "Fillna", "kwargs": {"fields_group": "feature"}}
        ],
        "learn_processors": [
            {"class": "DropnaLabel"},
            {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}}
        ]
    }
}
```

### Dataset 配置
```python
{
    "class": "DatasetH",
    "module_path": "qlib.data.dataset",
    "kwargs": {
        "handler": {...},  # DataHandler 配置
        "segments": {
            "train": ["2008-01-01", "2014-12-31"],
            "valid": ["2015-01-01", "2016-12-31"],
            "test": ["2017-01-01", "2020-08-01"]
        }
    }
}
```

### Model 配置

#### LightGBM
```python
{
    "class": "LGBModel",
    "module_path": "qlib.contrib.model.gbdt",
    "kwargs": {
        "loss": "mse",
        "learning_rate": 0.1,
        "max_depth": 8,
        "num_leaves": 128,
        "colsample_bytree": 0.8,
        "subsample": 0.8,
        "lambda_l1": 0,
        "lambda_l2": 0,
        "num_threads": 20
    }
}
```

#### LSTM
```python
{
    "class": "LSTM",
    "module_path": "qlib.contrib.model.pytorch_lstm",
    "kwargs": {
        "d_feat": 158,  # 特征维度
        "hidden_size": 128,
        "num_layers": 2,
        "dropout": 0.2,
        "n_epochs": 100,
        "lr": 1e-3,
        "batch_size": 2000
    }
}
```

#### Transformer
```python
{
    "class": "Transformer",
    "module_path": "qlib.contrib.model.pytorch_transformer",
    "kwargs": {
        "d_model": 256,
        "nhead": 8,
        "num_layers": 6,
        "dropout": 0.1,
        "n_epochs": 100
    }
}
```

### Strategy 配置
```python
# TopkDropoutStrategy
{
    "class": "TopkDropoutStrategy",
    "module_path": "qlib.contrib.strategy.signal_strategy",
    "kwargs": {
        "signal": (model, dataset),
        "topk": 50,       # 持仓股票数
        "n_drop": 5,      # 每次调仓剔除数
        "hold_thresh": 1  # 持仓阈值（天）
    }
}
```

### Executor 配置
```python
{
    "class": "SimulatorExecutor",
    "module_path": "qlib.backtest.executor",
    "kwargs": {
        "time_per_step": "day",
        "generate_portfolio_metrics": True
    }
}
```

### Exchange 配置
```python
{
    "freq": "day",
    "limit_threshold": 0.095,   # 涨跌停限制
    "deal_price": "close",      # 成交价格
    "open_cost": 0.0005,        # 开仓手续费
    "close_cost": 0.0015,       # 平仓手续费
    "min_cost": 5               # 最小手续费
}
```

---

## 📊 常用 Processor

```python
# 1. 缺失值填充
{"class": "Fillna", "kwargs": {"fields_group": "feature"}}

# 2. Z-Score 标准化
{"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}}

# 3. 截面标准化
{"class": "CSZScoreNorm", "kwargs": {"fields_group": "feature"}}

# 4. 截面排序标准化
{"class": "CSRankNorm", "kwargs": {"fields_group": "label"}}

# 5. 删除标签缺失
{"class": "DropnaLabel"}

# 6. 删除特征缺失
{"class": "DropnaFeature"}

# 7. 时间过滤
{"class": "TimeRangeFlt", "kwargs": {"start_time": "2020-01-01", "end_time": "2020-12-31"}}
```

---

## 🔧 命令行工具

### qrun - 运行工作流
```bash
# 运行配置文件
qrun config.yaml

# 调试模式
python -m pdb qlib/cli/run.py config.yaml
```

### 数据管理
```bash
# 下载数据
python -m qlib.cli.data qlib_data --target_dir ~/.qlib/qlib_data/cn_data --region cn

# 下载高频数据
python -m qlib.cli.data qlib_data --target_dir ~/.qlib/qlib_data/cn_data_1min --region cn --interval 1min

# 更新数据
python scripts/data_collector/yahoo/collector.py update_data_to_bin \
    --qlib_data_1d_dir ~/.qlib/qlib_data/cn_data \
    --trading_date 2024-01-01 \
    --end_date 2024-12-31

# 检查数据健康
python scripts/check_data_health.py check_data --qlib_dir ~/.qlib/qlib_data/cn_data
```

### MLflow
```bash
# 启动 MLflow UI
mlflow ui --port 5000

# 指定 MLflow 存储路径
mlflow ui --backend-store-uri file:///path/to/mlruns
```

---

## 📈 数据访问

### 基础数据查询
```python
from qlib.data import D

# 获取交易日历
calendar = D.calendar(start_time="2020-01-01", end_time="2020-12-31", freq="day")

# 获取股票列表
instruments = D.instruments("csi300")
stock_list = D.list_instruments(instruments, start_time="2020-01-01", end_time="2020-12-31")

# 获取单只股票数据
df = D.features(
    ["SH600000"],
    ["$open", "$high", "$low", "$close", "$volume"],
    start_time="2020-01-01",
    end_time="2020-12-31"
)

# 获取多只股票数据
df = D.features(
    instruments,
    ["$close", "$volume", "Mean($close, 5)", "Std($close, 20)"],
    start_time="2020-01-01",
    end_time="2020-12-31"
)
```

### 表达式语法
```python
# 基础字段
$open, $high, $low, $close, $volume, $vwap

# 时间偏移
Ref($close, 1)           # 前一天收盘价
Ref($close, -1)          # 后一天收盘价

# 统计函数
Mean($close, 5)          # 5日均价
Std($close, 20)          # 20日标准差
Sum($volume, 5)          # 5日成交量总和
Max($high, 10)           # 10日最高价
Min($low, 10)            # 10日最低价

# 数学运算
$close / $open - 1       # 当日涨幅
$high / $low - 1         # 振幅
($close - Mean($close, 20)) / Std($close, 20)  # 标准化

# 相关性
Corr($close, $volume, 20)  # 20日价量相关性

# 指数移动平均
EMA($close, 12)          # 12日EMA
```

---

## 🎯 常见任务

### 训练模型
```python
model = init_instance_by_config(model_config)
dataset = init_instance_by_config(dataset_config)

with R.start(experiment_name="train_model"):
    model.fit(dataset)
    R.save_objects(trained_model=model)
```

### 预测
```python
# 加载模型
with R.start(experiment_name="train_model", resume=True):
    model = R.load_object("trained_model")

# 预测
predictions = model.predict(dataset, segment="test")
```

### 回测
```python
port_config = {
    "executor": {...},
    "strategy": {...},
    "backtest": {
        "start_time": "2017-01-01",
        "end_time": "2020-08-01",
        "account": 100000000,
        "benchmark": "SH000300",
        "exchange_kwargs": {...}
    }
}

with R.start(experiment_name="backtest", resume=True):
    recorder = R.get_recorder()
    PortAnaRecord(recorder, port_config, "day").generate()
    
    # 查看结果
    report = recorder.load_object("portfolio_analysis/report_normal_1day.pkl")
    print(report)
```

### 查看实验结果
```python
from qlib.workflow import R

# 列出所有实验
experiments = R.list_experiments()

# 获取特定实验的记录器
recorder = R.get_recorder(
    experiment_name="exp_name",
    recorder_id="recorder_id"  # 可选
)

# 加载对象
pred = recorder.load_object("pred.pkl")
ic = recorder.load_object("sig_analysis/ic.pkl")
report = recorder.load_object("portfolio_analysis/report_normal_1day.pkl")
```

---

## 🔍 调试技巧

### 启用详细日志
```python
import logging
qlib.init(logging_level=logging.DEBUG)
```

### 检查数据
```python
# 查看数据形状
df = dataset.prepare("train", col_set=["feature", "label"])
print("形状:", df["feature"].shape)
print("缺失值:", df["feature"].isnull().sum())
print("数据范围:", df["feature"].describe())

# 查看数据分布
import matplotlib.pyplot as plt
df["feature"].hist(bins=50, figsize=(20, 15))
plt.tight_layout()
plt.savefig("feature_distribution.png")
```

### 单步调试回测
```python
from qlib.backtest.backtest import collect_data_loop

for decision in collect_data_loop(start_time, end_time, strategy, executor):
    print(f"时间: {decision.get_range()}")
    print(f"持仓: {strategy.trade_position}")
    # 在这里设置断点
```

---

## 🐛 常见问题

### 1. 数据加载慢
**解决**：启用缓存
```python
qlib.init(
    provider_uri="~/.qlib/qlib_data/cn_data",
    expression_cache="DiskExpressionCache",
    dataset_cache="DiskDatasetCache"
)
```

### 2. 内存不足
**解决**：减少并行度
```python
qlib.init(kernels=4)  # 使用更少的进程
```

### 3. 数据缺失
**解决**：检查数据健康
```bash
python scripts/check_data_health.py check_data --qlib_dir ~/.qlib/qlib_data/cn_data
```

### 4. 模型性能差
**检查**：
- 数据是否完整
- 特征是否标准化
- 时间段划分是否合理
- 是否存在未来函数

### 5. 回测结果不真实
**检查**：
- 交易成本是否设置
- 涨跌停是否考虑
- 是否使用了未来信息

---

## 📚 参考资源

### 文档
- 官方文档: https://qlib.readthedocs.io/
- GitHub: https://github.com/microsoft/qlib
- 论文: https://arxiv.org/abs/2009.11189

### 示例
- `examples/workflow_by_code.py` - 基础工作流
- `examples/benchmarks/` - 模型示例
- `examples/tutorial/` - 教程 Notebook

### 社区
- Gitter: https://gitter.im/Microsoft/qlib
- Issues: https://github.com/microsoft/qlib/issues

---

**提示**：将此文档添加到你的 Obsidian vault，使用 `Ctrl+F` 快速搜索！
