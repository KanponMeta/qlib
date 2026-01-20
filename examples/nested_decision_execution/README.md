# Nested Decision Execution

This workflow is an example for nested decision execution in backtesting. Qlib supports nested decision execution in backtesting. It means that users can use different strategies to make trade decision in different frequencies.

## Weekly Portfolio Generation and Daily Order Execution

This workflow provides an example that uses a DropoutTopkStrategy (a strategy based on the daily frequency Lightgbm model) in weekly frequency for portfolio generation and uses SBBStrategyEMA (a rule-based strategy that uses EMA for decision-making) to execute orders in daily frequency. 

### Usage

Start backtesting by running the following command:
```bash
    python workflow.py backtest
```

Start collecting data by running the following command:
```bash
    python workflow.py collect_data
```

## Daily Portfolio Generation and Minutely Order Execution

This workflow also provides a high-frequency example that uses a DropoutTopkStrategy for portfolio generation in daily frequency and uses SBBStrategyEMA to execute orders in minutely frequency. 

### Usage

Start backtesting by running the following command:
```bash
    python workflow.py backtest_highfreq
```

## 测试功能
演示回测中的嵌套决策执行：不同频率的组合生成与订单执行协同工作。

## 目标/达成能力
- 验证多频率策略组合与执行的兼容性
- 展示在周/日/分钟级混合频率下的回测流程

## 主要流程与输入输出
1. 选择场景（周频组合+日频执行，或日频组合+分钟执行）
2. 运行对应 `workflow.py` 命令启动回测与数据收集
3. 输出：回测报告、交易记录与策略信号