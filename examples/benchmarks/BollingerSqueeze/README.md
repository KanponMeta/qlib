# Bollinger Band Squeeze (布林带收窄突破)

捕捉低波动到高波动转换的经典策略。当布林带收窄后价格向上突破，通常预示强趋势的开始。

## 核心逻辑

- 波动率收窄: 当前20日标准差 < 60日平均标准差，市场处于压缩状态
- 方向确认: 价格 > 20日均线，向上突破
- 信号强度: 压缩越深（当前波动率远低于历史均值），突破后信号越强
- 同时满足"收窄 + 向上突破"才产生信号

## 信号公式

If($close > Mean($close, 20),
   (Mean(Std($close, 20), 60) - Std($close, 20)) / Mean(Std($close, 20), 60),
   0)

- Std($close, 20): 当前20日波动率
- Mean(Std($close, 20), 60): 波动率的60日均值（历史基准）
- 分子为正表示当前波动率低于历史均值，即 squeeze 状态

## 参数

- 布林带周期: 20日
- 历史基准: 60日
- topk: 20
- min_signal: 0.1
- rebalance_n: 5

## 运行

qrun examples/benchmarks/BollingerSqueeze/workflow_config_bollinger_squeeze.yaml

## 适用场景

- 波动率交替出现的市场（外汇、加密货币）
- 常与 MACD/RSI 结合作为确认信号
- 适合捕捉盘整后的趋势启动
