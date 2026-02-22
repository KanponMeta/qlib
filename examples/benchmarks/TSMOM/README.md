# TSMOM Benchmark (Time-Series Momentum)

Cross-sectional adaptation of Time-Series Momentum (Moskowitz et al., 2012)
with multi-timeframe signals for A-share stock selection.

## Factor Categories

The TSMomentum handler provides ~50 factors:

- **Multi-Period Raw Momentum**: 5/10/20/60/120-day returns
- **Volatility-Adjusted Momentum**: Sharpe-like ratios at each period
- **Momentum Acceleration**: short-period vs long-period momentum spread
- **Volume-Weighted Momentum**: momentum scaled by relative turnover
- **Trend Strength**: R-squared of price regression (10/20/60d)
- **Trend Direction**: slope of price regression
- **MA Alignment**: short/long moving average deviation (crossover signals)
- **Regime Detection**: volatility level, volatility ratio, volume regime
- **Breakout Signals**: new highs/lows relative to 20/60d range
- **Drawdown**: current price vs peak ratio
- **Momentum Asymmetry**: RSI-style up/down ratio

## Usage

```bash
qrun examples/benchmarks/TSMOM/workflow_config_lightgbm_TSMOM.yaml
```

## Reference

Moskowitz, T.J., Ooi, Y.H., & Pedersen, L.H. (2012).
Time series momentum. *Journal of Financial Economics*, 104(2), 228-250.
