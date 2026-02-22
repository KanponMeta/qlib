# 每日交易信号生成

将 Qlib 的量化预测能力应用于实际手动交易。本脚本负责**生成选股信号和调仓建议**，用户根据信号自行下单。

## 工作流程

```
每日收盘后:
  1. 更新行情数据
  2. 运行 daily_signal.py 生成信号
  3. 查看 output/ 目录下的 CSV 文件
  4. 次日开盘根据调仓计划手动下单

每月/季度:
  5. 重新训练模型（train_and_signal）
  6. 评估模型表现，调整参数
```

## 前置准备

### 1. 准备 A 股数据

```bash
# 方式一：社区数据（推荐，简单快速）
wget https://github.com/chenditc/investment_data/releases/latest/download/qlib_bin.tar.gz
mkdir -p ~/.qlib/qlib_data/cn_data
tar -zxvf qlib_bin.tar.gz -C ~/.qlib/qlib_data/cn_data --strip-components=1

# 方式二：通过 Qlib 官方脚本
python scripts/get_data.py qlib_data --target_dir ~/.qlib/qlib_data/cn_data --region cn

# 方式三：Yahoo Finance 增量更新
cd scripts/data_collector/yahoo
python collector.py update_data_to_bin --qlib_data_1d_dir ~/.qlib/qlib_data/cn_data
```

### 2. 安装依赖

```bash
pip install fire lightgbm
```

## 使用方法

### 首次运行：训练模型并生成信号

```bash
python daily_signal.py train_and_signal \
    --instruments=csi300 \
    --start_time=2018-01-01 \
    --train_end=2023-12-31 \
    --valid_start=2024-01-01 \
    --valid_end=2024-06-30 \
    --test_start=2024-07-01 \
    --topk=30 \
    --n_drop=3 \
    --account=1000000
```

运行后会输出 `Recorder ID`，后续每日运行需要用到。

### 每日运行：生成最新信号

```bash
# 基本用法（自动加载最新模型）
python daily_signal.py generate_signal \
    --experiment_name=daily_trading

# 指定 Recorder ID
python daily_signal.py generate_signal \
    --experiment_name=daily_trading \
    --recorder_id=<your_recorder_id>

# 传入当前持仓，获得精确的调仓建议
python daily_signal.py generate_signal \
    --experiment_name=daily_trading \
    --current_positions="SH600519,SH601318,SZ000858"
```

### 回测验证

```bash
python daily_signal.py backtest_only \
    --experiment_name=daily_trading \
    --test_start=2024-07-01
```

### 查看历史实验

```bash
python daily_signal.py list_experiments
```

## 输出文件

所有输出默认保存在 `./output/` 目录：

| 文件 | 说明 |
|------|------|
| `signal_YYYYMMDD.csv` | 当日交易信号（含得分、排名、推荐操作） |
| `trading_plan_YYYYMMDD.csv` | 调仓计划（买入/卖出/持有） |
| `prediction_history.csv` | 全量预测历史记录 |

### signal CSV 格式

```csv
instrument,score,rank,recommendation
SH600519,0.032451,1,BUY
SH601318,0.028312,2,BUY
...
SZ002345,-0.015678,295,AVOID
```

- `BUY`：推荐买入（排名在 topk 以内）
- `HOLD`：中性（不在推荐买入或回避列表中）
- `AVOID`：建议回避（排名最低的 10 只）

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `instruments` | `csi300` | 股票池（csi300/csi500/csi100） |
| `topk` | 30 | 目标持仓股票数量 |
| `n_drop` | 3 | 每次最大换仓数量 |
| `account` | 1000000 | 回测初始资金（元） |
| `benchmark` | `SH000300` | 基准指数 |
| `provider_uri` | `~/.qlib/qlib_data/cn_data` | 数据目录 |
| `output_dir` | `./output` | 输出目录 |

## 使用建议

1. **数据时效性**：每天收盘后更新数据再生成信号，否则信号会滞后
2. **模型更新**：建议每 1-3 个月重新训练模型（重跑 `train_and_signal`）
3. **信号解读**：得分是相对排名指标，不是绝对收益预测；分数高 = 模型认为未来表现好
4. **仓位管理**：脚本提供选股建议，具体每只股票买多少需自行决定
5. **风险控制**：建议设置止损线，Qlib 信号仅供参考，不保证盈利
6. **交易成本**：实际交易有佣金和滑点，回测中已按 `open_cost=0.05%`, `close_cost=0.15%` 计算

## 高级用法

### 自定义模型

修改 `daily_signal.py` 中的 `DEFAULT_MODEL_CONFIG`，可切换为其他模型：

```python
# XGBoost
DEFAULT_MODEL_CONFIG = {
    "class": "XGBModel",
    "module_path": "qlib.contrib.model.xgboost",
    "kwargs": {...},
}

# LSTM (需要 PyTorch)
DEFAULT_MODEL_CONFIG = {
    "class": "LSTM",
    "module_path": "qlib.contrib.model.pytorch_lstm",
    "kwargs": {"d_feat": 158, "hidden_size": 64, "num_layers": 2, ...},
}
```

### 更换股票池

```bash
# 中证500
python daily_signal.py train_and_signal --instruments=csi500

# 自定义股票池（需提前在 Qlib 中注册）
python daily_signal.py train_and_signal --instruments=my_pool
```
