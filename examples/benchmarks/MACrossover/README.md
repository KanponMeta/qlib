# Moving Average Crossover (双均线交叉)

最经典的趋势跟随策略。通过比较短期均线和长期均线的相对位置来判断趋势方向。

## 核心逻辑

- **信号公式**：`(MA5 - MA20) / MA20`
- 短期均线 > 长期均线（金叉区域）→ 信号为正 → 看多
- 短期均线 < 长期均线（死叉区域）→ 信号为负 → 不持仓
- 跨截面排序后选取信号最强的 Top-K 只股票

## 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| 短期均线 | 5日 | Mean($close, 5) |
| 长期均线 | 20日 | Mean($close, 20) |
| topk | 30 | 最大持仓数量 |
| min_signal | 0.0 | 信号阈值（CSRankNorm 后） |
| rebalance_n | 5 | 每5个交易日再平衡 |

## 运行

```bash
qrun examples/benchmarks/MACrossover/workflow_config_ma_crossover.yaml
```

## 适用场景

- 趋势明显的市场表现较好
- 震荡市容易产生"鞭锯"（频繁假信号）
- 建议结合波动率过滤或成交量确认
