# Qlib 架构图解

> 本文档用可视化的方式展示 Qlib 的架构和数据流
> 
> 相关文档：[[Qlib项目深度解析.md]] | [[Qlib快速参考.md]]

---

## 🏗 系统整体架构

```mermaid
graph TB
    subgraph "用户接口层 Interface Layer"
        CLI[qrun 命令行]
        API[Python API]
        Notebook[Jupyter Notebook]
    end
    
    subgraph "工作流层 Workflow Layer"
        subgraph "信息提取 Information Extraction"
            DataHandler[DataHandler<br/>数据处理器]
            Dataset[Dataset<br/>数据集]
        end
        
        subgraph "预测建模 Forecast Modeling"
            Model[Forecast Model<br/>预测模型]
            Signal[Signal<br/>预测信号]
        end
        
        subgraph "决策生成 Decision Making"
            Strategy[Strategy<br/>交易策略]
            Decision[TradeDecision<br/>交易决策]
        end
        
        subgraph "执行环境 Execution"
            Executor[Executor<br/>执行器]
            Exchange[Exchange<br/>交易所]
            Account[Account<br/>账户]
        end
        
        DataHandler --> Dataset
        Dataset --> Model
        Model --> Signal
        Signal --> Strategy
        Strategy --> Decision
        Decision --> Executor
        Executor --> Exchange
        Exchange --> Account
    end
    
    subgraph "学习框架层 Learning Framework"
        SL[Supervised Learning<br/>监督学习]
        RL[Reinforcement Learning<br/>强化学习]
        ML[Meta Learning<br/>元学习]
    end
    
    subgraph "基础设施层 Infrastructure"
        DataServer[DataServer<br/>数据服务器]
        Cache[Cache System<br/>缓存系统]
        Trainer[Trainer<br/>训练器]
        ExpMgr[Experiment Manager<br/>实验管理]
    end
    
    CLI --> DataHandler
    API --> DataHandler
    Notebook --> DataHandler
    
    Model -.训练.-> SL
    Strategy -.训练.-> RL
    Model -.适应.-> ML
    
    DataHandler --> DataServer
    DataServer --> Cache
    SL --> Trainer
    RL --> Trainer
    Trainer --> ExpMgr
    
    style DataHandler fill:#e3f2fd
    style Model fill:#f3e5f5
    style Strategy fill:#e8f5e9
    style Executor fill:#fff3e0
    style DataServer fill:#fce4ec
```

---

## 📊 数据流全景图

```mermaid
graph LR
    subgraph "原始数据源"
        Yahoo[Yahoo Finance]
        CSV[CSV 文件]
        DB[数据库]
    end
    
    subgraph "数据收集"
        Collector[数据收集器<br/>Data Collector]
    end
    
    subgraph "数据存储"
        Binary[二进制格式<br/>Qlib Binary]
    end
    
    subgraph "数据服务"
        Server[DataServer]
        subgraph "多级缓存"
            ExpCache[表达式缓存]
            DatasetCache[数据集缓存]
            MemCache[内存缓存]
        end
    end
    
    subgraph "数据处理"
        Loader[DataLoader<br/>加载器]
        Processor[Processor<br/>处理器]
    end
    
    subgraph "特征工程"
        Alpha158[Alpha158<br/>158因子]
        Custom[自定义因子]
    end
    
    subgraph "数据集构建"
        DS[Dataset<br/>train/valid/test]
    end
    
    subgraph "模型训练"
        Model[Machine Learning<br/>Model]
    end
    
    Yahoo --> Collector
    CSV --> Collector
    DB --> Collector
    
    Collector --> Binary
    Binary --> Server
    
    Server <--> ExpCache
    Server <--> DatasetCache
    Server <--> MemCache
    
    Server --> Loader
    Loader --> Processor
    Processor --> Alpha158
    Processor --> Custom
    
    Alpha158 --> DS
    Custom --> DS
    DS --> Model
    
    style Binary fill:#bbdefb
    style Server fill:#c5cae9
    style DS fill:#c8e6c9
    style Model fill:#ffccbc
```

---

## 🔄 完整工作流

```mermaid
sequenceDiagram
    participant User as 用户
    participant Qlib as Qlib 系统
    participant DataServer as 数据服务器
    participant Model as 模型
    participant Strategy as 策略
    participant Executor as 执行器
    participant Recorder as 记录器
    
    User->>Qlib: 1. qlib.init()
    Qlib->>DataServer: 初始化数据服务
    
    User->>Qlib: 2. 配置 DataHandler
    User->>Qlib: 3. 配置 Dataset
    Qlib->>DataServer: 请求数据
    DataServer-->>Qlib: 返回数据
    
    User->>Model: 4. model.fit(dataset)
    Model->>DataServer: 获取训练数据
    DataServer-->>Model: 返回训练数据
    Model->>Model: 训练模型
    Model-->>User: 训练完成
    
    User->>Recorder: 5. 保存模型
    
    User->>Model: 6. 生成预测信号
    Model->>DataServer: 获取测试数据
    DataServer-->>Model: 返回测试数据
    Model-->>User: 返回预测结果
    
    User->>Strategy: 7. 生成交易决策
    Strategy->>Strategy: 基于信号生成决策
    Strategy-->>User: 返回决策
    
    User->>Executor: 8. 执行回测
    loop 每个交易日
        Executor->>Strategy: 请求决策
        Strategy-->>Executor: 返回决策
        Executor->>Executor: 模拟交易
        Executor->>Recorder: 记录交易
    end
    Executor-->>User: 返回回测结果
    
    User->>Recorder: 9. 生成分析报告
    Recorder-->>User: 返回报告
```

---

## 🎯 核心组件交互

### DataHandler 处理流程

```mermaid
graph TB
    Start[原始数据] --> Loader[DataLoader<br/>加载原始数据]
    Loader --> SharedProc[Shared Processors<br/>共享处理器]
    
    SharedProc --> Split{处理类型}
    
    Split -->|推理流程| InferProc[Infer Processors<br/>推理处理器]
    Split -->|学习流程| LearnPath[学习路径]
    
    InferProc --> InferData[Infer Data<br/>推理数据]
    
    LearnPath --> InferProc2[Infer Processors<br/>推理处理器]
    InferProc2 --> LearnProc[Learn Processors<br/>学习处理器]
    LearnProc --> LearnData[Learn Data<br/>学习数据]
    
    InferData --> Predict[用于预测]
    LearnData --> Train[用于训练]
    
    style SharedProc fill:#e3f2fd
    style InferProc fill:#f3e5f5
    style LearnProc fill:#e8f5e9
```

### 模型训练与预测

```mermaid
graph LR
    subgraph "训练阶段 Training"
        Train[训练集] --> Model1[Model.fit]
        Valid[验证集] --> Model1
        Model1 --> TrainedModel[训练好的模型]
    end
    
    subgraph "预测阶段 Prediction"
        Test[测试集] --> Model2[Model.predict]
        TrainedModel --> Model2
        Model2 --> Predictions[预测结果]
    end
    
    subgraph "评估阶段 Evaluation"
        Predictions --> IC[IC 分析]
        Predictions --> Backtest[回测分析]
    end
    
    style Model1 fill:#ffccbc
    style Model2 fill:#c8e6c9
    style Predictions fill:#fff9c4
```

### 回测执行流程

```mermaid
graph TB
    Start[开始回测] --> Init[初始化<br/>账户/交易所/策略]
    Init --> Loop{交易日循环}
    
    Loop -->|当前交易日| GetSignal[获取预测信号]
    GetSignal --> GenDecision[策略生成决策]
    GenDecision --> GenOrders[生成订单列表]
    
    GenOrders --> ProcessOrders[处理订单]
    ProcessOrders --> CheckLimit[检查涨跌停]
    CheckLimit --> CalcCost[计算交易成本]
    CalcCost --> UpdatePosition[更新持仓]
    UpdatePosition --> UpdateAccount[更新账户]
    UpdateAccount --> Record[记录交易]
    
    Record --> Loop
    Loop -->|结束| Report[生成报告]
    
    Report --> Metrics[计算指标<br/>收益/回撤/夏普]
    Metrics --> End[回测完成]
    
    style GenDecision fill:#e3f2fd
    style ProcessOrders fill:#f3e5f5
    style UpdateAccount fill:#e8f5e9
```

---

## 🔀 策略决策流程

```mermaid
graph TB
    Signal[预测信号<br/>每只股票的分数] --> Rank[排序]
    Rank --> SelectTop[选择 TopK<br/>预测最好的 K 只]
    SelectTop --> CurrentPos[获取当前持仓]
    
    CurrentPos --> Compare{对比分析}
    
    Compare -->|不在 TopK| Sell[生成卖出订单]
    Compare -->|在 TopK 且未持有| Buy[生成买入订单]
    Compare -->|在 TopK 且已持有| Hold[保持持仓]
    
    Sell --> Merge[合并所有订单]
    Buy --> Merge
    Hold --> Merge
    
    Merge --> CalcAmount[计算交易金额<br/>考虑可用资金]
    CalcAmount --> Decision[生成交易决策]
    
    Decision --> Executor[提交给执行器]
    
    style SelectTop fill:#e3f2fd
    style Compare fill:#f3e5f5
    style Decision fill:#e8f5e9
```

---

## 🏭 强化学习架构

```mermaid
graph TB
    subgraph "环境 Environment"
        Simulator[Simulator<br/>市场模拟器]
        StateInt[State Interpreter<br/>状态解释器]
        ActionInt[Action Interpreter<br/>动作解释器]
        RewardFunc[Reward Function<br/>奖励函数]
    end
    
    subgraph "智能体 Agent"
        Policy[Policy Network<br/>策略网络]
        ValueNet[Value Network<br/>价值网络]
    end
    
    subgraph "训练器 Trainer"
        Buffer[Replay Buffer<br/>经验回放]
        Optimizer[Optimizer<br/>优化器]
    end
    
    Simulator --> StateInt
    StateInt --> State[State<br/>状态]
    State --> Policy
    Policy --> Action[Action<br/>动作]
    Action --> ActionInt
    ActionInt --> Simulator
    
    Simulator --> RewardFunc
    RewardFunc --> Reward[Reward<br/>奖励]
    
    State --> ValueNet
    
    State --> Buffer
    Action --> Buffer
    Reward --> Buffer
    
    Buffer --> Optimizer
    Optimizer --> Policy
    Optimizer --> ValueNet
    
    style Policy fill:#e3f2fd
    style Simulator fill:#f3e5f5
    style Buffer fill:#e8f5e9
```

---

## 📦 模块依赖关系

```mermaid
graph TB
    subgraph "qlib.data 数据模块"
        Data[data.py<br/>数据提供者]
        Ops[ops.py<br/>表达式引擎]
        Cache[cache.py<br/>缓存]
        Handler[handler.py<br/>数据处理器]
    end
    
    subgraph "qlib.model 模型模块"
        Base[base.py<br/>模型基类]
        Trainer[trainer.py<br/>训练器]
        GBDTModel[gbdt.py<br/>GBDT模型]
        DLModel[pytorch_*.py<br/>深度学习模型]
    end
    
    subgraph "qlib.strategy 策略模块"
        StrategyBase[base.py<br/>策略基类]
        SignalStrategy[signal_strategy.py<br/>信号策略]
    end
    
    subgraph "qlib.backtest 回测模块"
        Backtest[backtest.py<br/>回测引擎]
        Executor[executor.py<br/>执行器]
        Exchange[exchange.py<br/>交易所]
        Account[account.py<br/>账户]
    end
    
    subgraph "qlib.workflow 工作流模块"
        Recorder[recorder.py<br/>记录器]
        ExpMgr[expm.py<br/>实验管理]
        RecordTemp[record_temp.py<br/>记录模板]
    end
    
    Data --> Ops
    Ops --> Cache
    Cache --> Handler
    
    Handler --> Base
    Base --> Trainer
    Trainer --> GBDTModel
    Trainer --> DLModel
    
    GBDTModel --> SignalStrategy
    DLModel --> SignalStrategy
    StrategyBase --> SignalStrategy
    
    SignalStrategy --> Executor
    Executor --> Exchange
    Executor --> Backtest
    Exchange --> Account
    
    Backtest --> Recorder
    Recorder --> ExpMgr
    RecordTemp --> Recorder
    
    style Data fill:#e3f2fd
    style Base fill:#f3e5f5
    style StrategyBase fill:#e8f5e9
    style Backtest fill:#fff3e0
    style Recorder fill:#fce4ec
```

---

## 🎨 配置继承关系

```mermaid
graph TB
    Config[基础配置] --> ClientMode[Client 模式]
    Config --> ServerMode[Server 模式]
    
    ClientMode --> Region{区域配置}
    Region --> CN[中国市场<br/>REG_CN]
    Region --> US[美国市场<br/>REG_US]
    Region --> TW[台湾市场<br/>REG_TW]
    
    CN --> CNDay[日线数据<br/>~/.qlib/cn_data]
    CN --> CN1Min[1分钟数据<br/>~/.qlib/cn_data_1min]
    
    US --> USDay[日线数据<br/>~/.qlib/us_data]
    
    TW --> TWDay[日线数据<br/>~/.qlib/tw_data]
    
    ServerMode --> Cache[缓存配置]
    Cache --> ExpCache[表达式缓存]
    Cache --> DatasetCache[数据集缓存]
    
    style Config fill:#e3f2fd
    style ClientMode fill:#f3e5f5
    style CN fill:#e8f5e9
```

---

## 🔄 实验管理流程

```mermaid
stateDiagram-v2
    [*] --> 初始化: qlib.init()
    初始化 --> 实验开始: R.start()
    
    实验开始 --> 训练模型: model.fit()
    训练模型 --> 保存模型: R.save_objects()
    
    保存模型 --> 生成信号: SignalRecord
    生成信号 --> 信号分析: SigAnaRecord
    信号分析 --> 组合分析: PortAnaRecord
    
    组合分析 --> 记录指标: recorder.log_metrics()
    记录指标 --> 实验结束: R.end()
    
    实验结束 --> [*]
    
    实验结束 --> 查看结果: MLflow UI
    查看结果 --> [*]
```

---

## 📐 类继承关系

### Model 继承体系

```mermaid
graph TB
    Serializable[Serializable<br/>可序列化] --> BaseModel[BaseModel<br/>模型基类]
    BaseModel --> Model[Model<br/>可学习模型]
    BaseModel --> ModelFT[ModelFT<br/>可微调模型]
    
    Model --> LGBModel[LGBModel<br/>LightGBM]
    Model --> XGBModel[XGBModel<br/>XGBoost]
    Model --> CatBoostModel[CatBoostModel<br/>CatBoost]
    
    Model --> PytorchModel[PytorchModel<br/>PyTorch基类]
    PytorchModel --> LSTM[LSTM]
    PytorchModel --> GRU[GRU]
    PytorchModel --> Transformer[Transformer]
    PytorchModel --> ALSTM[ALSTM]
    
    ModelFT --> FineTunableModel[FineTunableModel<br/>微调模型]
    
    style BaseModel fill:#e3f2fd
    style Model fill:#f3e5f5
    style PytorchModel fill:#e8f5e9
```

### Strategy 继承体系

```mermaid
graph TB
    BaseStrategy[BaseStrategy<br/>策略基类] --> SignalStrategy[SignalStrategy<br/>信号策略]
    BaseStrategy --> RLStrategy[RLStrategy<br/>强化学习策略]
    
    SignalStrategy --> TopkDropout[TopkDropoutStrategy<br/>TopK策略]
    SignalStrategy --> WeightStrategy[WeightStrategyBase<br/>权重策略]
    
    RLStrategy --> PPOStrategy[PPOStrategy<br/>PPO策略]
    RLStrategy --> SACStrategy[SACStrategy<br/>SAC策略]
    
    style BaseStrategy fill:#e3f2fd
    style SignalStrategy fill:#f3e5f5
    style RLStrategy fill:#e8f5e9
```

### DataHandler 继承体系

```mermaid
graph TB
    Serializable[Serializable] --> DataHandlerABC[DataHandlerABC<br/>数据处理器基类]
    DataHandlerABC --> DataHandler[DataHandler<br/>数据处理器]
    DataHandler --> DataHandlerLP[DataHandlerLP<br/>Learn&Predict处理器]
    
    DataHandlerLP --> Alpha158[Alpha158<br/>158因子]
    DataHandlerLP --> Alpha360[Alpha360<br/>360因子]
    DataHandlerLP --> HighFreqHandler[HighFreqHandler<br/>高频数据处理器]
    
    DataHandler --> CustomHandler[CustomHandler<br/>自定义处理器]
    
    style DataHandlerABC fill:#e3f2fd
    style DataHandlerLP fill:#f3e5f5
    style Alpha158 fill:#e8f5e9
```

---

## 🔢 数据结构

### MultiIndex DataFrame

```mermaid
graph TB
    DataFrame[DataFrame] --> Index[MultiIndex]
    Index --> Level0[Level 0: instrument<br/>股票代码]
    Index --> Level1[Level 1: datetime<br/>交易时间]
    
    DataFrame --> Columns[Columns]
    Columns --> Features[Features<br/>特征列]
    Columns --> Label[Label<br/>标签列]
    
    Features --> F1[KBAR1]
    Features --> F2[ROC5]
    Features --> F3[MA10]
    Features --> Fn[...]
    
    Label --> L1[LABEL0]
    
    style Index fill:#e3f2fd
    style Columns fill:#f3e5f5
```

**示例数据**：

```
                                 feature                      label
                          KBAR1   ROC5    MA10    ...    LABEL0
instrument  datetime
SH600000    2020-01-02    0.02   0.05    10.5    ...     0.01
            2020-01-03   -0.01   0.03    10.6    ...     0.02
SH600001    2020-01-02    0.03   0.06    15.2    ...    -0.01
            2020-01-03    0.01   0.04    15.3    ...     0.00
```

---

## 🎯 总结

这些架构图展示了 Qlib 的：

1. **层次化架构**：从基础设施到用户接口的清晰分层
2. **数据流转**：从原始数据到模型预测的完整流程
3. **组件交互**：各模块之间的协作关系
4. **执行流程**：训练、预测、回测的详细步骤
5. **扩展性**：通过继承实现的灵活扩展

### 关键设计原则

- ✅ **松耦合**：各组件相对独立，可单独使用
- ✅ **可扩展**：通过继承和配置轻松扩展
- ✅ **高性能**：多级缓存、并行计算
- ✅ **易用性**：配置文件和代码两种使用方式
- ✅ **可追踪**：完整的实验管理和记录

---

**相关文档**：
- [[Qlib项目深度解析.md]] - 详细的项目分析
- [[Qlib快速参考.md]] - 快速查询手册
- [官方文档](https://qlib.readthedocs.io/) - 官方技术文档

**提示**：这些图表使用 Mermaid 语法，在 Obsidian 中需要安装 Mermaid 插件才能正确显示。
