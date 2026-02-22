# MACD Strategy

动量与趋势结合的经典指标策略，通过 MACD 柱状图捕捉趋势转折点。

## 核心逻辑

- MACD线: EMA(12) - EMA(26)
- 信号线: EMA(MACD线, 9)
- 柱状图: MACD线 - 信号线，归一化
- 柱状图大于0表示看多动量增强
- 柱状图小于0表示看空动量增强
- 跨截面排序后选取动量最强的 TopK 只股票

## 信号公式

((EMA($close,12) - EMA($close,26)) - EMA(EMA($close,12) - EMA($close,26), 9)) / $close

## 参数

- 快线周期: 12 (EMA span)
- 慢线周期: 26 (EMA span)
- 信号线周期: 9 (EMA span)
- topk: 30
- min_signal: 0.0
- rebalance_n: 5

## 运行

qrun examples/benchmarks/MACD/workflow_config_macd.yaml

## 适用场景

- 几乎所有资产类别
- 结合其他指标过滤效果更佳
- 需要信号强度排序而非简单金叉死叉
