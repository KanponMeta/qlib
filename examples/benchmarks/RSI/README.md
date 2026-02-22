# RSI Mean Reversion

基于相对强弱指数 (RSI) 的经典均值回归策略。买入超卖股票，等待价格回归均值。

## 核心逻辑

- RSI = 平均涨幅 / (平均涨幅 + 平均跌幅)，范围 [0, 1]
- RSI < 0.3 表示超卖，买入信号（均值回归机会）
- RSI > 0.7 表示超买，不持仓
- 本策略使用反向RSI作为信号: avg_loss / (avg_gain + avg_loss)
  - 信号值高 = 股票超卖 = 买入
  - 信号值低 = 股票超买 = 不买

## 信号公式

Mean(If(Lt(ret,0), Abs(ret), 0), 14) / (Mean(If(Gt(ret,0), ret, 0), 14) + Mean(If(Lt(ret,0), Abs(ret), 0), 14))

其中 ret = $close/Ref($close,1) - 1

## 参数

- RSI周期: 14日（经典参数）
- topk: 20
- min_signal: 0.6（对应 RSI < 40，超卖区域）
- rebalance_n: 3

## 运行

qrun examples/benchmarks/RSI/workflow_config_rsi.yaml

## 适用场景

- 震荡市场表现最佳
- 短线交易的核心指标
- 趋势市可能持续超买超卖导致亏损
- 建议结合趋势过滤（如均线方向）使用
