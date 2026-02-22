# Donchian Channel Breakout (Donchian通道突破)

最纯净的趋势突破策略，也是海龟交易系统的核心信号来源。

## 核心逻辑

- 上轨：20日最高价 Max($high, 20)
- 下轨：20日最低价 Min($low, 20)
- 信号：价格在通道中的相对位置 (0~1)
  - 接近 1 → 价格触及上轨（突破买入）
  - 接近 0 → 价格触及下轨（不持仓）
- 跨截面排序后选取通道位置最高的 Top-K 只股票

## 信号公式

```
($close - Min($low, 20)) / (Max($high, 20) - Min($low, 20))
```

## 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| 通道周期 | 20日 | 经典 Donchian 参数 |
| topk | 20 | 最大持仓数量 |
| min_signal | 0.9 | 仅在通道上部10%区域买入 |
| rebalance_n | 5 | 每5个交易日再平衡 |

## 运行

```bash
qrun examples/benchmarks/DonchianChannel/workflow_config_donchian.yaml
```

## 适用场景

- 商品期货市场经典策略
- 中长期趋势行情表现优异
- 震荡市容易频繁触发假突破
- 可与海龟交易系统的 ATR 仓位管理结合使用
