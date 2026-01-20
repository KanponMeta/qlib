# Qlib 项目深度解析

> **项目概述**：微软开源的 AI 量化投资平台，旨在实现 AI 技术在量化投资中的潜力。
> 
> **GitHub**: https://github.com/microsoft/qlib
> **文档**: https://qlib.readthedocs.io/
> **版本**: 支持 Python 3.8-3.12

---

## 📋 目录

1. [[#项目概览]]
2. [[#系统架构]]
3. [[#核心抽象]]
4. [[#数据流]]
5. [[#项目结构]]
6. [[#运行示例]]
7. [[#关键组件详解]]
8. [[#最佳实践]]

---

## 项目概览

### 🎯 核心定位

Qlib 是一个完整的 AI 量化投资平台，包含从数据处理到模型训练、回测分析的全流程工具链。

### ✨ 主要特点

- ✅ **完整的 ML 流水线**：数据处理 → 模型训练 → 回测 → 分析
- ✅ **多种学习范式**：监督学习、强化学习、元学习
- ✅ **丰富的模型库**：30+ 预实现的量化模型（LightGBM, LSTM, Transformer, etc.）
- ✅ **高性能数据服务**：自研数据存储格式，比传统数据库快 20-50 倍
- ✅ **灵活的组件化设计**：松耦合模块，每个组件可独立使用
- ✅ **实验管理**：基于 MLflow 的完整实验跟踪系统

### 🎪 支持的场景

```mermaid
graph TB
    A[Qlib 平台] --> B[Alpha 挖掘]
    A --> C[风险建模]
    A --> D[组合优化]
    A --> E[订单执行]
    A --> F[在线服务]
```

---

## 系统架构

### 🏗 整体架构图

```mermaid
graph TB
    subgraph "Interface Layer 接口层"
        CLI[命令行工具 qrun]
        API[Python API]
        Notebook[Jupyter Notebook]
    end
    
    subgraph "Workflow Layer 工作流层"
        IE[Information Extractor<br/>信息提取器]
        FM[Forecast Model<br/>预测模型]
        DG[Decision Generator<br/>决策生成器]
        EE[Execution Env<br/>执行环境]
        
        IE --> FM
        FM --> DG
        DG --> EE
    end
    
    subgraph "Learning Framework Layer 学习框架层"
        SL[Supervised Learning<br/>监督学习]
        RL[Reinforcement Learning<br/>强化学习]
        ML[Meta Learning<br/>元学习]
    end
    
    subgraph "Infrastructure Layer 基础设施层"
        DS[DataServer<br/>数据服务]
        Trainer[Trainer<br/>训练器]
        ExpMgr[Experiment Manager<br/>实验管理]
    end
    
    CLI --> IE
    API --> IE
    Notebook --> IE
    
    FM -.训练.-> SL
    DG -.训练.-> RL
    FM -.适应.-> ML
    
    SL --> Trainer
    RL --> Trainer
    ML --> Trainer
    
    IE --> DS
    Trainer --> ExpMgr
```

### 📐 层次说明

| 层级 | 功能描述 | 主要组件 |
|------|----------|----------|
| **Interface Layer**<br/>接口层 | 提供用户友好的交互接口 | • `qrun` 命令行工具<br/>• Python API<br/>• Jupyter Notebook 支持 |
| **Workflow Layer**<br/>工作流层 | 覆盖量化投资的完整流程 | • DataHandler (数据处理)<br/>• Model (模型)<br/>• Strategy (策略)<br/>• Executor (执行器)<br/>• Recorder (记录器) |
| **Learning Framework Layer**<br/>学习框架层 | 支持多种学习范式 | • 监督学习框架<br/>• 强化学习框架<br/>• 元学习框架 |
| **Infrastructure Layer**<br/>基础设施层 | 提供底层支持 | • 高性能数据服务器<br/>• 灵活的训练器<br/>• MLflow 实验管理 |

---

## 核心抽象

### 🔑 五大核心接口

```python
# 1. BaseModel - 模型基类
class BaseModel(Serializable, metaclass=abc.ABCMeta):
    """所有模型的基类"""
    
    @abstractmethod
    def predict(self, *args, **kwargs) -> object:
        """模型预测接口"""
        pass
    
    def __call__(self, *args, **kwargs):
        """使模型可像函数一样调用"""
        return self.predict(*args, **kwargs)

class Model(BaseModel):
    """可学习的模型"""
    
    def fit(self, dataset: Dataset, reweighter: Reweighter):
        """训练模型"""
        pass
    
    @abstractmethod
    def predict(self, dataset: Dataset, segment: str = "test"):
        """预测"""
        pass
```

```python
# 2. DataHandler - 数据处理器
class DataHandlerABC(Serializable):
    """数据处理器抽象基类
    
    负责：
    - 加载原始数据
    - 特征工程
    - 数据预处理
    - 提供统一的数据访问接口
    """
    
    @abstractmethod
    def fetch(
        self,
        selector: Union[pd.Timestamp, slice, str] = slice(None, None),
        level: Union[str, int] = "datetime",
        col_set: str = "__all",
        data_key: str = "infer"
    ) -> pd.DataFrame:
        """获取处理后的数据"""
        pass
```

```python
# 3. Dataset - 数据集
class Dataset:
    """数据集类，整合 DataHandler 和时间分段
    
    负责：
    - 管理训练/验证/测试集划分
    - 提供统一的数据访问接口
    """
    
    def prepare(
        self,
        segments: Union[str, List[str]],
        col_set: str = DataHandlerLP.CS_ALL,
        data_key: str = DataHandlerLP.DK_I
    ) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
        """准备指定时间段的数据"""
        pass
```

```python
# 4. BaseStrategy - 交易策略
class BaseStrategy:
    """策略基类
    
    负责：
    - 生成交易决策
    - 管理持仓
    """
    
    @abstractmethod
    def generate_trade_decision(self, execute_result=None) -> BaseTradeDecision:
        """生成交易决策"""
        pass
```

```python
# 5. BaseExecutor - 执行器
class BaseExecutor:
    """执行器基类
    
    负责：
    - 执行交易决策
    - 模拟市场环境
    - 记录交易结果
    """
    
    def execute(self, trade_decision: BaseTradeDecision):
        """执行交易决策"""
        pass
```

### 🎨 设计模式

#### 策略模式（Strategy Pattern）
不同的交易策略实现相同接口：
- `TopkDropoutStrategy`：选择预测分数最高的 topk 只股票
- `WeightStrategyBase`：基于权重的策略
- `RLStrategy`：强化学习策略

#### 模板方法模式（Template Method）
`DataHandlerLP` 定义数据处理流程：
```python
raw_data -> shared_processors -> infer_processors -> infer_data
                              \-> learn_processors -> learn_data
```

#### 观察者模式（Observer Pattern）
`Recorder` 记录实验过程中的所有信息：
- 模型参数
- 预测结果
- 回测指标
- 自定义对象

---

## 数据流

### 📊 数据流转全景图

```mermaid
graph TB
    subgraph "1. 数据源 Data Source"
        YF[Yahoo Finance]
        CSV[CSV 文件]
        Custom[自定义数据源]
    end
    
    subgraph "2. 数据收集 Data Collection"
        Collector[数据收集器<br/>scripts/data_collector/]
    end
    
    subgraph "3. 数据存储 Data Storage"
        BinData[Qlib Binary Format<br/>~/.qlib/qlib_data/]
    end
    
    subgraph "4. 数据服务 Data Server"
        DataServer[DataServer<br/>高性能数据服务]
        Cache[多级缓存<br/>Expression/Dataset Cache]
    end
    
    subgraph "5. 数据处理 Data Processing"
        DH[DataHandler<br/>数据处理器]
        
        subgraph "处理流程"
            Loader[DataLoader<br/>加载原始数据]
            SharedProc[Shared Processors<br/>共享处理器]
            InferProc[Infer Processors<br/>推理处理器]
            LearnProc[Learn Processors<br/>学习处理器]
            
            Loader --> SharedProc
            SharedProc --> InferProc
            SharedProc --> LearnProc
        end
    end
    
    subgraph "6. 特征工程 Feature Engineering"
        Alpha158[Alpha158<br/>158个因子]
        Alpha360[Alpha360<br/>360个因子]
        Custom2[自定义因子]
    end
    
    subgraph "7. 数据集 Dataset"
        Dataset[Dataset<br/>train/valid/test]
    end
    
    subgraph "8. 模型训练 Model Training"
        Model[Machine Learning Model]
    end
    
    YF --> Collector
    CSV --> Collector
    Custom --> Collector
    
    Collector --> BinData
    BinData --> DataServer
    DataServer <--> Cache
    
    DataServer --> Loader
    InferProc --> Alpha158
    InferProc --> Alpha360
    InferProc --> Custom2
    
    Alpha158 --> Dataset
    Alpha360 --> Dataset
    Custom2 --> Dataset
    
    Dataset --> Model
    
    style BinData fill:#e1f5ff
    style Cache fill:#fff4e1
    style Dataset fill:#f0ffe1
    style Model fill:#ffe1f5
```

### 🔄 详细数据处理流程

#### 阶段 1: 数据收集与存储

```bash
# 1. 下载原始数据
python scripts/data_collector/yahoo/collector.py download_data \
    --source_dir ./csv_data \
    --region cn \
    --start 2010-01-01 \
    --end 2023-12-31

# 2. 转换为 Qlib 二进制格式（高性能）
python scripts/dump_bin.py dump_all \
    --csv_path ./csv_data \
    --qlib_dir ~/.qlib/qlib_data/cn_data \
    --freq day
```

**Qlib 二进制格式优势**：
- 存储大小：比 CSV 小 50%
- 读取速度：比 HDF5 快 20 倍，比 MySQL 快 50 倍
- 支持增量更新

#### 阶段 2: 数据加载与处理

```python
# DataHandler 配置示例
{
    "class": "Alpha158",
    "module_path": "qlib.contrib.data.handler",
    "kwargs": {
        "start_time": "2008-01-01",
        "end_time": "2020-08-01",
        "fit_start_time": "2008-01-01",
        "fit_end_time": "2014-12-31",
        "instruments": "csi300",  # 沪深300成分股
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

#### 阶段 3: 特征工程

**内置因子库（Alpha158）**：
```python
# Alpha158 包含 158 个技术指标因子
# 分为 6 大类：

# 1. KBAR (K线特征) - 8 个
$close / $open - 1  # 当日涨幅
$high / $low - 1    # 振幅

# 2. KDJ (随机指标) - 18 个
(($close - Ref($low, n)) / (Ref($high, n) - Ref($low, n)))

# 3. ROC (变动率) - 30 个
$close / Ref($close, n) - 1  # n 日收益率

# 4. MA (移动平均) - 30 个
Mean($close, n)  # n 日均价
($close - Mean($close, n)) / Std($close, n)  # 标准化

# 5. MACD (指数平滑移动平均) - 30 个
EMA($close, 12) - EMA($close, 26)

# 6. VOLUME (成交量特征) - 42 个
$volume / Mean($volume, n) - 1  # 量比
Corr($close, $volume, n)  # 价量相关性
```

**自定义因子示例**：
```python
from qlib.contrib.data.handler import Alpha158

class MyCustomHandler(Alpha158):
    """自定义因子"""
    
    def get_feature_config(self):
        fields, names = super().get_feature_config()
        
        # 添加自定义因子
        custom_fields = [
            "($close - Ref($close, 5)) / Ref($close, 5)",  # 5日收益率
            "Corr($close, $volume, 20)",  # 20日价量相关性
            "Std($close, 20) / Mean($close, 20)",  # 20日波动率系数
        ]
        custom_names = ["RET5", "CORR20", "VOL20"]
        
        return fields + custom_fields, names + custom_names
```

#### 阶段 4: 数据集构建

```python
# Dataset 配置
{
    "class": "DatasetH",
    "module_path": "qlib.data.dataset",
    "kwargs": {
        "handler": {
            "class": "Alpha158",
            "module_path": "qlib.contrib.data.handler",
            "kwargs": {...}
        },
        "segments": {
            "train": ["2008-01-01", "2014-12-31"],  # 训练集
            "valid": ["2015-01-01", "2016-12-31"],  # 验证集
            "test": ["2017-01-01", "2020-08-01"]    # 测试集
        }
    }
}
```

### 🚀 数据性能优化

#### 多级缓存机制

```mermaid
graph LR
    A[请求数据] --> B{内存缓存?}
    B -->|命中| C[返回数据]
    B -->|未命中| D{磁盘缓存?}
    D -->|命中| E[加载到内存]
    D -->|未命中| F[从数据服务器加载]
    E --> C
    F --> G[写入磁盘缓存]
    G --> E
```

**缓存类型**：

1. **Expression Cache**（表达式缓存）
   - 缓存计算后的因子值
   - 避免重复计算相同的表达式
   
2. **Dataset Cache**（数据集缓存）
   - 缓存处理后的完整数据集
   - 适合多次使用相同数据集的场景

3. **Memory Cache**（内存缓存）
   - 缓存最近访问的数据
   - 基于 LRU 算法自动管理

```python
# 启用缓存配置
qlib.init(
    provider_uri="~/.qlib/qlib_data/cn_data",
    expression_cache="DiskExpressionCache",
    dataset_cache="DiskDatasetCache",
)
```

---

## 项目结构

### 📁 目录组织

```
qlib/
├── qlib/                          # 核心库代码
│   ├── __init__.py               # 初始化和配置
│   ├── config.py                 # 全局配置管理
│   ├── constant.py               # 常量定义
│   │
│   ├── data/                     # 数据层 - 数据加载、处理、缓存
│   │   ├── base.py              # 数据基类和接口
│   │   ├── data.py              # 核心数据提供者
│   │   ├── cache.py             # 缓存机制
│   │   ├── ops.py               # 数据操作符（表达式引擎）
│   │   ├── filter.py            # 数据过滤器
│   │   ├── dataset/             # 数据集相关
│   │   │   ├── handler.py       # DataHandler 基类
│   │   │   ├── processor.py     # 数据处理器
│   │   │   ├── loader.py        # 数据加载器
│   │   │   └── weight.py        # 样本权重
│   │   └── storage/             # 存储后端
│   │       ├── file_storage.py  # 文件存储
│   │       └── ...
│   │
│   ├── model/                    # 模型层 - 机器学习模型
│   │   ├── base.py              # 模型基类
│   │   ├── trainer.py           # 训练器
│   │   ├── utils.py             # 模型工具
│   │   ├── ens/                 # 集成学习
│   │   ├── interpret/           # 模型解释
│   │   ├── meta/                # 元学习模型
│   │   └── riskmodel/           # 风险模型
│   │
│   ├── contrib/                  # 贡献的模型和工具
│   │   ├── model/               # 30+ 预实现模型
│   │   │   ├── gbdt.py         # LightGBM, XGBoost, CatBoost
│   │   │   ├── pytorch_*.py    # 深度学习模型
│   │   │   ├── pytorch_lstm.py
│   │   │   ├── pytorch_gru.py
│   │   │   ├── pytorch_transformer.py
│   │   │   └── ...
│   │   ├── data/                # 数据处理工具
│   │   │   ├── handler.py      # Alpha158, Alpha360
│   │   │   └── processor.py    # 各种预处理器
│   │   ├── strategy/            # 交易策略
│   │   │   ├── signal_strategy.py  # 信号策略
│   │   │   └── ...
│   │   └── online/              # 在线服务
│   │
│   ├── strategy/                 # 策略层 - 交易策略
│   │   ├── base.py              # 策略基类
│   │   └── ...
│   │
│   ├── backtest/                 # 回测层 - 回测引擎
│   │   ├── backtest.py          # 回测主循环
│   │   ├── executor.py          # 执行器
│   │   ├── exchange.py          # 交易所模拟
│   │   ├── account.py           # 账户管理
│   │   ├── position.py          # 持仓管理
│   │   ├── decision.py          # 交易决策
│   │   ├── order.py             # 订单管理
│   │   └── report.py            # 回测报告
│   │
│   ├── workflow/                 # 工作流层 - 实验管理
│   │   ├── exp.py               # 实验基类
│   │   ├── expm.py              # MLflow 实验管理器
│   │   ├── recorder.py          # 记录器
│   │   ├── record_temp.py       # 记录模板
│   │   ├── task/                # 任务管理
│   │   │   ├── manage.py        # 任务管理器
│   │   │   └── gen.py           # 任务生成器
│   │   └── online/              # 在线工作流
│   │
│   ├── rl/                       # 强化学习 - RL 框架
│   │   ├── simulator.py         # 模拟器
│   │   ├── interpreter.py       # 状态/动作解释器
│   │   ├── reward.py            # 奖励函数
│   │   ├── strategy/            # RL 策略
│   │   ├── trainer/             # RL 训练器
│   │   ├── order_execution/     # 订单执行场景
│   │   └── ...
│   │
│   ├── cli/                      # 命令行工具
│   │   ├── run.py               # qrun 命令
│   │   └── data.py              # 数据管理命令
│   │
│   └── utils/                    # 工具函数
│       ├── serial.py            # 序列化
│       ├── paral.py             # 并行计算
│       ├── time.py              # 时间处理
│       └── ...
│
├── examples/                     # 示例代码
│   ├── benchmarks/              # 模型基准测试
│   │   ├── LightGBM/
│   │   ├── LSTM/
│   │   ├── Transformer/
│   │   └── ...
│   ├── tutorial/                # 教程 Notebook
│   ├── workflow_by_code.py      # 代码方式工作流
│   └── ...
│
├── scripts/                      # 脚本工具
│   ├── get_data.py              # 获取数据
│   ├── dump_bin.py              # 转换数据格式
│   ├── data_collector/          # 数据收集器
│   │   ├── yahoo/               # Yahoo Finance
│   │   ├── cn/                  # 中国市场
│   │   └── ...
│   └── check_data_health.py     # 数据健康检查
│
├── docs/                         # 文档
│   ├── introduction/            # 介绍
│   ├── component/               # 组件文档
│   ├── advanced/                # 高级主题
│   └── ...
│
├── tests/                        # 测试代码
│   ├── test_all_pipeline.py
│   └── ...
│
├── quick_start.py               # 快速开始示例
├── setup.py                     # 安装配置
├── requirements.txt             # 依赖
└── README.md                    # 说明文档
```

### 🎯 核心模块说明

| 模块 | 主要功能 | 关键文件 |
|------|----------|----------|
| **qlib.data** | 数据管理 | `data.py`, `ops.py`, `cache.py` |
| **qlib.model** | 模型定义 | `base.py`, `trainer.py` |
| **qlib.contrib.model** | 预实现模型 | `gbdt.py`, `pytorch_*.py` |
| **qlib.strategy** | 交易策略 | `base.py` |
| **qlib.backtest** | 回测引擎 | `backtest.py`, `executor.py` |
| **qlib.workflow** | 工作流管理 | `recorder.py`, `expm.py` |
| **qlib.rl** | 强化学习 | `simulator.py`, `trainer/` |

---

## 运行示例

### 🚀 示例 1: 使用配置文件（最简单）

```bash
# 1. 准备数据
wget https://github.com/chenditc/investment_data/releases/latest/download/qlib_bin.tar.gz
mkdir -p ~/.qlib/qlib_data/cn_data
tar -zxvf qlib_bin.tar.gz -C ~/.qlib/qlib_data/cn_data --strip-components=1

# 2. 运行预定义模型
cd examples
qrun benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml
```

**配置文件结构** (`workflow_config_lightgbm_Alpha158.yaml`):
```yaml
qlib_init:
    provider_uri: "~/.qlib/qlib_data/cn_data"
    region: cn

market: &market csi300
benchmark: &benchmark SH000300

data_handler_config: &data_handler_config
    class: Alpha158
    module_path: qlib.contrib.data.handler
    kwargs:
        start_time: 2008-01-01
        end_time: 2020-08-01
        fit_start_time: 2008-01-01
        fit_end_time: 2014-12-31
        instruments: *market

task:
    model:
        class: LGBModel
        module_path: qlib.contrib.model.gbdt
        kwargs:
            loss: mse
            learning_rate: 0.1
            max_depth: 8
            num_leaves: 128
    
    dataset:
        class: DatasetH
        module_path: qlib.data.dataset
        kwargs:
            handler: *data_handler_config
            segments:
                train: [2008-01-01, 2014-12-31]
                valid: [2015-01-01, 2016-12-31]
                test: [2017-01-01, 2020-08-01]
    
    record:
        - class: SignalRecord
        - class: SigAnaRecord
        - class: PortAnaRecord
          kwargs:
              config: &port_analysis_config
                  strategy:
                      class: TopkDropoutStrategy
                      module_path: qlib.contrib.strategy.signal_strategy
                      kwargs:
                          topk: 50
                          n_drop: 5
```

### 🎨 示例 2: 使用 Python 代码（更灵活）

```python
#!/usr/bin/env python
"""完整的量化投资工作流示例"""

import qlib
from qlib.constant import REG_CN
from qlib.utils import init_instance_by_config
from qlib.workflow import R
from qlib.workflow.record_temp import SignalRecord, SigAnaRecord, PortAnaRecord

# ========== 步骤 1: 初始化 Qlib ==========
qlib.init(
    provider_uri="~/.qlib/qlib_data/cn_data",
    region=REG_CN,
    expression_cache="DiskExpressionCache",  # 启用表达式缓存
    dataset_cache=None,  # 不使用数据集缓存
)

# ========== 步骤 2: 配置数据处理器 ==========
data_handler_config = {
    "class": "Alpha158",
    "module_path": "qlib.contrib.data.handler",
    "kwargs": {
        "start_time": "2008-01-01",
        "end_time": "2020-08-01",
        "fit_start_time": "2008-01-01",
        "fit_end_time": "2014-12-31",
        "instruments": "csi300",
        # 推理阶段的数据处理器
        "infer_processors": [
            {
                "class": "RobustZScoreNorm",
                "kwargs": {"fields_group": "feature", "clip_outlier": True}
            },
            {
                "class": "Fillna",
                "kwargs": {"fields_group": "feature"}
            }
        ],
        # 学习阶段的数据处理器
        "learn_processors": [
            {"class": "DropnaLabel"},
            {
                "class": "CSRankNorm",
                "kwargs": {"fields_group": "label"}
            }
        ]
    }
}

# ========== 步骤 3: 配置数据集 ==========
dataset_config = {
    "class": "DatasetH",
    "module_path": "qlib.data.dataset",
    "kwargs": {
        "handler": data_handler_config,
        "segments": {
            "train": ["2008-01-01", "2014-12-31"],
            "valid": ["2015-01-01", "2016-12-31"],
            "test": ["2017-01-01", "2020-08-01"]
        }
    }
}

# ========== 步骤 4: 配置模型 ==========
model_config = {
    "class": "LGBModel",
    "module_path": "qlib.contrib.model.gbdt",
    "kwargs": {
        "loss": "mse",
        "colsample_bytree": 0.8879,
        "learning_rate": 0.2,
        "subsample": 0.8789,
        "lambda_l1": 205.6999,
        "lambda_l2": 580.9768,
        "max_depth": 8,
        "num_leaves": 210,
        "num_threads": 20,
    }
}

# ========== 步骤 5: 初始化模型和数据集 ==========
model = init_instance_by_config(model_config)
dataset = init_instance_by_config(dataset_config)

# ========== 步骤 6: 开始实验 ==========
with R.start(experiment_name="csi300_lightgbm"):
    # 6.1 训练模型
    print("训练模型...")
    model.fit(dataset)
    
    # 6.2 保存模型
    R.save_objects(trained_model=model)
    
    # 6.3 获取记录器
    recorder = R.get_recorder()
    
    # 6.4 生成预测信号
    print("生成预测信号...")
    sr = SignalRecord(model, dataset, recorder)
    sr.generate()
    
    # 6.5 信号分析
    print("进行信号分析...")
    sar = SigAnaRecord(recorder)
    sar.generate()
    
    # 6.6 组合分析（回测）
    print("进行回测...")
    port_analysis_config = {
        "executor": {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {
                "time_per_step": "day",
                "generate_portfolio_metrics": True
            }
        },
        "strategy": {
            "class": "TopkDropoutStrategy",
            "module_path": "qlib.contrib.strategy.signal_strategy",
            "kwargs": {
                "signal": (model, dataset),
                "topk": 50,
                "n_drop": 5,
            }
        },
        "backtest": {
            "start_time": "2017-01-01",
            "end_time": "2020-08-01",
            "account": 100000000,
            "benchmark": "SH000300",
            "exchange_kwargs": {
                "freq": "day",
                "limit_threshold": 0.095,
                "deal_price": "close",
                "open_cost": 0.0005,
                "close_cost": 0.0015,
                "min_cost": 5,
            }
        }
    }
    
    par = PortAnaRecord(recorder, port_analysis_config, "day")
    par.generate()
    
    # 6.7 查看结果
    print("\n" + "="*60)
    print("实验完成！")
    print("="*60)
    
    # 加载预测结果
    pred_df = recorder.load_object("pred.pkl")
    print("\n预测结果示例：")
    print(pred_df.head(20))
    
    # 加载 IC 分析
    ic_df = recorder.load_object("sig_analysis/ic.pkl")
    print("\nIC (信息系数):")
    print(ic_df)
    
    # 加载回测报告
    report_df = recorder.load_object("portfolio_analysis/report_normal_1day.pkl")
    print("\n回测报告:")
    print(report_df)
    
    print(f"\n实验记录 ID: {recorder.id}")
    print(f"MLflow URI: mlflow ui --port 5000")
```

### 📊 示例 3: 自定义模型

```python
from qlib.model.base import Model
import lightgbm as lgb
import pandas as pd

class MyCustomModel(Model):
    """自定义 LightGBM 模型"""
    
    def __init__(self, **kwargs):
        self.params = kwargs
        self.model = None
    
    def fit(self, dataset):
        # 获取训练和验证数据
        df_train, df_valid = dataset.prepare(
            ["train", "valid"],
            col_set=["feature", "label"],
            data_key="learn"
        )
        
        x_train, y_train = df_train["feature"], df_train["label"]
        x_valid, y_valid = df_valid["feature"], df_valid["label"]
        
        # 创建 LightGBM 数据集
        train_set = lgb.Dataset(x_train, label=y_train)
        valid_set = lgb.Dataset(x_valid, label=y_valid)
        
        # 训练模型
        self.model = lgb.train(
            self.params,
            train_set,
            valid_sets=[train_set, valid_set],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(20)]
        )
    
    def predict(self, dataset, segment="test"):
        # 获取测试数据
        df_test = dataset.prepare(segment, col_set="feature", data_key="infer")
        
        # 预测
        predictions = self.model.predict(df_test["feature"])
        
        # 返回 pandas Series
        return pd.Series(predictions, index=df_test["feature"].index)

# 使用自定义模型
my_model = MyCustomModel(
    objective="regression",
    learning_rate=0.1,
    num_leaves=128,
    max_depth=8
)

# 训练和预测
with R.start(experiment_name="my_custom_model"):
    my_model.fit(dataset)
    predictions = my_model.predict(dataset, "test")
    print(predictions.head())
```

### 🎯 示例 4: 自定义策略

```python
from qlib.strategy.base import BaseStrategy
from qlib.backtest.decision import Order, OrderDir

class MyTopKStrategy(BaseStrategy):
    """自定义 TopK 策略"""
    
    def __init__(self, signal, topk=50, **kwargs):
        super().__init__(**kwargs)
        self.signal = signal
        self.topk = topk
    
    def generate_trade_decision(self, execute_result=None):
        # 获取当前交易时间
        trade_start_time, trade_end_time = self.trade_calendar.get_step_time()
        
        # 获取预测信号
        pred_score = self.signal.get_signal(
            start_time=trade_start_time,
            end_time=trade_end_time
        )
        
        # 选择 topk 只股票
        pred_score = pred_score.sort_values(ascending=False)
        topk_stocks = pred_score.head(self.topk).index
        
        # 生成订单
        orders = []
        current_position = self.trade_position.get_stock_list()
        target_weight = 1.0 / self.topk
        
        # 买入 topk 股票
        for stock in topk_stocks:
            if stock not in current_position:
                order = Order(
                    stock_id=stock,
                    amount=target_weight,
                    direction=OrderDir.BUY
                )
                orders.append(order)
        
        # 卖出不在 topk 的股票
        for stock in current_position:
            if stock not in topk_stocks:
                order = Order(
                    stock_id=stock,
                    amount=current_position[stock],
                    direction=OrderDir.SELL
                )
                orders.append(order)
        
        return TradeDecisionWO(orders, self)
```

### 🔬 示例 5: 强化学习订单执行

```python
"""使用强化学习优化订单执行"""

from qlib.rl.order_execution import SingleAssetOrderExecution
from qlib.rl.trainer import Trainer
from qlib.rl.utils import DataQueue

# 配置强化学习环境
env_config = {
    "class": "SingleAssetOrderExecution",
    "kwargs": {
        "order": {
            "stock_id": "SH600000",
            "amount": 1000000,  # 100万元
            "direction": "buy"
        },
        "data_dir": "~/.qlib/qlib_data/cn_data_1min",
        "time_per_step": "1min",
        "deal_price": "vwap"
    }
}

# 配置 RL 策略（PPO）
policy_config = {
    "class": "PPO",
    "kwargs": {
        "network": "recurrent",
        "lr": 3e-4,
        "gamma": 0.99,
        "batch_size": 256
    }
}

# 训练 RL 策略
trainer = Trainer(
    env_config=env_config,
    policy_config=policy_config
)

trainer.train(
    num_epochs=100,
    episode_per_epoch=100
)

# 保存策略
trainer.save("rl_order_execution_policy.pkl")

# 测试策略
test_result = trainer.test(
    test_data="2021-01-01",
    num_episodes=50
)

print("平均执行成本:", test_result["cost"])
print("平均滑点:", test_result["slippage"])
```

---

## 关键组件详解

### 1️⃣ DataHandler - 数据处理器

**职责**：数据加载、特征工程、数据预处理

**核心接口**：
```python
class DataHandler:
    def fetch(self, selector, level="datetime", col_set="__all", data_key="infer"):
        """获取数据"""
        pass
```

**内置 DataHandler**：

#### Alpha158 - 158 个技术指标因子
```python
{
    "class": "Alpha158",
    "module_path": "qlib.contrib.data.handler",
    "kwargs": {
        "start_time": "2008-01-01",
        "end_time": "2020-08-01",
        "instruments": "csi300"
    }
}
```

因子分类：
- **KBAR**：K线形态特征（8个）
- **KDJ**：随机指标（18个）
- **ROC**：变动率指标（30个）
- **MA**：移动平均（30个）
- **MACD**：指数平滑移动平均（30个）
- **Volume**：成交量特征（42个）

#### Alpha360 - 360 个因子
```python
{
    "class": "Alpha360",
    "module_path": "qlib.contrib.data.handler",
    "kwargs": {
        "start_time": "2008-01-01",
        "end_time": "2020-08-01",
        "instruments": "csi300"
    }
}
```

包含 Alpha158 的所有因子，plus：
- 更多时间窗口的变体（5/10/20/30/60 天）
- 跨品种相关性特征
- 行业因子

### 2️⃣ Processor - 数据处理器

**职责**：数据清洗、归一化、特征转换

**常用 Processor**：

```python
# 1. 缺失值处理
{
    "class": "Fillna",
    "kwargs": {
        "fields_group": "feature",
        "fill_value": 0
    }
}

# 2. 标准化（Z-Score）
{
    "class": "RobustZScoreNorm",
    "kwargs": {
        "fields_group": "feature",
        "clip_outlier": True  # 裁剪异常值到 [-3, 3]
    }
}

# 3. 截面标准化
{
    "class": "CSZScoreNorm",
    "kwargs": {
        "fields_group": "feature"
    }
}

# 4. 排序标准化
{
    "class": "CSRankNorm",
    "kwargs": {
        "fields_group": "label"
    }
}

# 5. 删除标签缺失的样本
{
    "class": "DropnaLabel"
}

# 6. 时间过滤
{
    "class": "TimeRangeFlt",
    "kwargs": {
        "start_time": "2020-01-01",
        "end_time": "2020-12-31"
    }
}
```

**自定义 Processor**：
```python
from qlib.data.dataset.processor import Processor

class MyProcessor(Processor):
    """自定义处理器"""
    
    def __init__(self, fields_group="feature"):
        self.fields_group = fields_group
    
    def __call__(self, df):
        """处理数据
        
        Args:
            df: MultiIndex DataFrame (instrument, datetime)
        
        Returns:
            处理后的 DataFrame
        """
        # 获取需要处理的列
        cols = get_group_columns(df, self.fields_group)
        
        # 按交易日分组处理
        df[cols] = df[cols].groupby(level="datetime").apply(
            lambda x: (x - x.median()) / x.std()
        )
        
        return df
```

### 3️⃣ Model - 机器学习模型

**预实现模型（30+ 种）**：

#### GBDT 类
```python
# LightGBM
{
    "class": "LGBModel",
    "module_path": "qlib.contrib.model.gbdt",
    "kwargs": {
        "loss": "mse",
        "learning_rate": 0.1,
        "max_depth": 8,
        "num_leaves": 128
    }
}

# XGBoost
{
    "class": "XGBModel",
    "module_path": "qlib.contrib.model.gbdt"
}

# CatBoost
{
    "class": "CatBoostModel",
    "module_path": "qlib.contrib.model.gbdt"
}
```

#### 深度学习类
```python
# LSTM
{
    "class": "LSTM",
    "module_path": "qlib.contrib.model.pytorch_lstm",
    "kwargs": {
        "d_feat": 158,
        "hidden_size": 128,
        "num_layers": 2,
        "dropout": 0.2
    }
}

# GRU
{
    "class": "GRU",
    "module_path": "qlib.contrib.model.pytorch_gru"
}

# Transformer
{
    "class": "Transformer",
    "module_path": "qlib.contrib.model.pytorch_transformer",
    "kwargs": {
        "d_model": 256,
        "nhead": 8,
        "num_layers": 6
    }
}

# ALSTM (Attention LSTM)
{
    "class": "ALSTM",
    "module_path": "qlib.contrib.model.pytorch_alstm"
}

# TabNet
{
    "class": "TabNet",
    "module_path": "qlib.contrib.model.pytorch_tabnet"
}
```

#### 时序模型
```python
# TRA (Temporal Routing Adaptor)
{
    "class": "TRA",
    "module_path": "qlib.contrib.model.pytorch_tra"
}

# HIST (Hypergraph-based Stock Trend)
{
    "class": "HIST",
    "module_path": "qlib.contrib.model.pytorch_hist"
}

# TCN (Temporal Convolutional Network)
{
    "class": "TCN",
    "module_path": "qlib.contrib.model.pytorch_tcn"
}
```

### 4️⃣ Strategy - 交易策略

**内置策略**：

```python
# 1. TopkDropoutStrategy - 选择 topk 只股票
{
    "class": "TopkDropoutStrategy",
    "module_path": "qlib.contrib.strategy.signal_strategy",
    "kwargs": {
        "signal": (model, dataset),
        "topk": 50,  # 持仓股票数
        "n_drop": 5,  # 每次调仓剔除的股票数
        "hold_thresh": 1,  # 持仓阈值
        "only_tradable": True  # 只交易可交易股票
    }
}

# 2. WeightStrategyBase - 基于权重的策略
{
    "class": "WeightStrategyBase",
    "module_path": "qlib.contrib.strategy.signal_strategy",
    "kwargs": {
        "signal": (model, dataset),
        "weight_method": "EW"  # 等权重 (EW) 或预测值加权 (VW)
    }
}
```

### 5️⃣ Executor - 执行器

**SimulatorExecutor** - 模拟执行器：

```python
{
    "class": "SimulatorExecutor",
    "module_path": "qlib.backtest.executor",
    "kwargs": {
        "time_per_step": "day",  # 每步的时间粒度
        "generate_portfolio_metrics": True,  # 生成组合指标
        "verbose": False,
        "indicator_config": {
            "show_indicator": True
        }
    }
}
```

**Exchange** - 交易所配置：

```python
{
    "freq": "day",  # 交易频率
    "limit_threshold": 0.095,  # 涨跌停限制（9.5%）
    "deal_price": "close",  # 成交价格（close/open/vwap）
    "open_cost": 0.0005,  # 开仓手续费（0.05%）
    "close_cost": 0.0015,  # 平仓手续费（0.15%，含印花税）
    "min_cost": 5,  # 最小手续费
    "trade_unit": 100  # 交易单位（1手=100股）
}
```

### 6️⃣ Recorder - 实验记录器

**作用**：记录实验过程中的所有信息

**记录内容**：
- 模型参数和配置
- 训练过程（损失、指标）
- 预测结果
- 回测指标
- 自定义对象

**使用示例**：

```python
with R.start(experiment_name="my_exp"):
    recorder = R.get_recorder()
    
    # 保存对象
    recorder.save_objects(model=model, dataset=dataset)
    
    # 记录指标
    recorder.log_metrics(ic=0.05, rank_ic=0.08)
    
    # 记录参数
    recorder.log_params(learning_rate=0.1, max_depth=8)
    
    # 保存预测结果
    recorder.save_object(predictions, "pred.pkl")
    
    # 加载对象
    loaded_model = recorder.load_object("model")
    loaded_pred = recorder.load_object("pred.pkl")
```

**MLflow UI**：
```bash
# 启动 MLflow UI 查看实验
mlflow ui --port 5000

# 浏览器访问 http://localhost:5000
```

### 7️⃣ Backtest - 回测引擎

**回测流程**：

```mermaid
graph LR
    A[开始回测] --> B[策略生成决策]
    B --> C[执行器执行决策]
    C --> D[交易所处理订单]
    D --> E[更新账户状态]
    E --> F{回测结束?}
    F -->|否| B
    F -->|是| G[生成回测报告]
```

**回测指标**：

| 指标 | 说明 |
|------|------|
| **mean** | 平均日收益率 |
| **std** | 收益率标准差（波动率） |
| **annualized_return** | 年化收益率 |
| **information_ratio** | 信息比率（IR） |
| **max_drawdown** | 最大回撤 |
| **sharpe_ratio** | 夏普比率 |
| **calmar_ratio** | 卡玛比率 |
| **turnover** | 换手率 |

**示例输出**：
```
'The following are analysis results of the excess return without cost.'
                       risk
mean               0.000708
std                0.005626
annualized_return  0.178316
information_ratio  1.996555
max_drawdown      -0.081806

'The following are analysis results of the excess return with cost.'
                       risk
mean               0.000512
std                0.005626
annualized_return  0.128982
information_ratio  1.444287
max_drawdown      -0.091078
```

---

## 最佳实践

### 💡 1. 数据管理

#### 数据更新策略
```python
# 自动更新脚本 (crontab)
# 每个交易日下午 4 点更新数据
0 16 * * 1-5 python scripts/data_collector/yahoo/collector.py \
    update_data_to_bin \
    --qlib_data_1d_dir ~/.qlib/qlib_data/cn_data
```

#### 数据健康检查
```bash
# 检查数据完整性
python scripts/check_data_health.py check_data \
    --qlib_dir ~/.qlib/qlib_data/cn_data
```

### 💡 2. 模型选择

| 场景 | 推荐模型 | 理由 |
|------|----------|------|
| 快速原型 | LightGBM | 训练快、效果好、可解释性强 |
| 高频数据 | ALSTM, TRA | 能捕捉时序依赖 |
| 大规模数据 | CatBoost | 支持类别特征，鲁棒性好 |
| 端到端学习 | Transformer | 强大的表达能力 |
| 市场动态适应 | DDG-DA | 领域自适应 |

### 💡 3. 特征工程

#### 特征重要性分析
```python
from qlib.contrib.model.gbdt import LGBModel

# 训练模型
model = LGBModel()
model.fit(dataset)

# 获取特征重要性
importance = model.get_feature_importance()

# 可视化
import matplotlib.pyplot as plt
importance.sort_values().tail(20).plot(kind='barh')
plt.xlabel('Feature Importance')
plt.title('Top 20 Important Features')
plt.tight_layout()
plt.savefig('feature_importance.png')
```

#### 因子 IC 分析
```python
# 计算因子 IC (Information Coefficient)
from qlib.data import D

# 加载因子和收益率
factor = D.features(instruments, ["$close / Ref($close, 1) - 1"], ...)
returns = D.features(instruments, ["Ref($close, -1) / $close - 1"], ...)

# 计算 IC
ic = factor.corrwith(returns, method='pearson')
print(f"IC: {ic.mean():.4f}")
print(f"IC Std: {ic.std():.4f}")
print(f"ICIR: {ic.mean() / ic.std():.4f}")
```

### 💡 4. 超参数调优

```python
from qlib.contrib.tuner import GridSearchTuner

# 定义搜索空间
param_grid = {
    "model.kwargs.learning_rate": [0.05, 0.1, 0.2],
    "model.kwargs.max_depth": [6, 8, 10],
    "model.kwargs.num_leaves": [64, 128, 256]
}

# 创建调优器
tuner = GridSearchTuner(
    base_config=base_config,
    param_grid=param_grid,
    metric="IC"
)

# 执行调优
best_params, best_score = tuner.tune()
print(f"Best params: {best_params}")
print(f"Best IC: {best_score}")
```

### 💡 5. 模型集成

```python
from qlib.model.ens.ensemble import RollingEnsemble

# 创建集成模型
ensemble_model = RollingEnsemble(
    models=[
        LGBModel(**lgb_params),
        XGBModel(**xgb_params),
        CatBoostModel(**cat_params)
    ],
    weights=[0.4, 0.3, 0.3]  # 模型权重
)

# 训练和预测
ensemble_model.fit(dataset)
predictions = ensemble_model.predict(dataset, "test")
```

### 💡 6. 在线服务

```python
from qlib.workflow.online.manager import OnlineManager

# 配置在线策略
online_config = {
    "exp_name": "online_model",
    "rolling_type": "expanding",  # expanding 或 rolling
    "rolling_step": 20,  # 每 20 天重新训练
    "model_config": model_config,
    "dataset_config": dataset_config
}

# 创建在线管理器
online_mgr = OnlineManager(online_config)

# 首次训练
online_mgr.first_train()

# 日常更新
for date in trading_dates:
    online_mgr.routine(date)
    predictions = online_mgr.get_predictions(date)
    # 使用预测结果进行交易...
```

### 💡 7. 性能优化

#### 启用缓存
```python
qlib.init(
    provider_uri="~/.qlib/qlib_data/cn_data",
    expression_cache="DiskExpressionCache",  # 表达式缓存
    dataset_cache="DiskDatasetCache",  # 数据集缓存
    mem_cache_size_limit=500  # 内存缓存大小（MB）
)
```

#### 并行计算
```python
# config.py 中配置
C["kernels"] = 16  # 使用 16 个进程
C["joblib_backend"] = "multiprocessing"  # 使用多进程后端
```

#### 高频数据优化
```python
# 对于高频数据（1min, 5min）
qlib.init(
    provider_uri={
        "day": "~/.qlib/qlib_data/cn_data",
        "1min": "~/.qlib/qlib_data/cn_data_1min"
    },
    kernels=lambda freq: 1 if freq == "1min" else 30,  # 高频数据用单进程
    maxtasksperchild=1  # 每个进程处理 1 个任务后重启
)
```

### 💡 8. 调试技巧

```python
# 1. 启用日志
import logging
qlib.init(logging_level=logging.DEBUG)

# 2. 检查数据
dataset = init_instance_by_config(dataset_config)
df_train = dataset.prepare("train", col_set=["feature", "label"])
print("训练集形状:", df_train["feature"].shape)
print("缺失值比例:", df_train["feature"].isnull().sum() / len(df_train))

# 3. 单步调试回测
from qlib.backtest.backtest import collect_data_loop

for decision in collect_data_loop(start_time, end_time, strategy, executor):
    print(f"当前时间: {decision.get_range()}")
    print(f"持仓: {strategy.trade_position.get_stock_list()}")
    print(f"决策: {decision}")
    # 在这里设置断点进行调试
```

---

## 🔗 相关资源

### 官方资源
- **GitHub**: https://github.com/microsoft/qlib
- **文档**: https://qlib.readthedocs.io/
- **论文**: [Qlib: An AI-oriented Quantitative Investment Platform](https://arxiv.org/abs/2009.11189)
- **Gitter 讨论**: https://gitter.im/Microsoft/qlib

### 相关项目
- **RD-Agent**: LLM 驱动的量化研发代理
  - https://github.com/microsoft/RD-Agent
- **Qlib-Server**: 在线数据服务
  - https://github.com/microsoft/qlib-server

### 学习路径
1. **入门**：阅读 [[#运行示例]]，运行 `quick_start.py`
2. **理解架构**：学习 [[#系统架构]] 和 [[#核心抽象]]
3. **实战练习**：尝试 `examples/benchmarks/` 下的各种模型
4. **深入研究**：阅读论文，理解算法原理
5. **自定义开发**：实现自己的模型、策略和因子

---

## 📝 总结

### 核心优势

1. **完整的工具链**：从数据到交易的全流程支持
2. **高性能**：自研数据格式，比传统方案快 20-50 倍
3. **丰富的模型库**：30+ 预实现的 SOTA 模型
4. **灵活的架构**：松耦合设计，每个组件可独立使用
5. **工业级质量**：微软出品，持续维护

### 适用场景

✅ **适合**：
- 学术研究
- 量化策略开发
- 因子挖掘
- 模型回测
- 算法交易

❌ **不太适合**：
- 实时高频交易（毫秒级延迟）
- 小规模个人投资（学习成本高）
- 非时序数据（专注于金融时序）

### 下一步行动

1. ⭐ Star 项目：https://github.com/microsoft/qlib
2. 📥 安装 Qlib：`pip install pyqlib`
3. 🚀 运行快速开始：`python quick_start.py`
4. 📚 阅读文档：https://qlib.readthedocs.io/
5. 💬 加入社区：https://gitter.im/Microsoft/qlib

---

**最后更新**: 2026-01-17
**版本**: Qlib v0.9.0+
**作者**: [Your Name]
