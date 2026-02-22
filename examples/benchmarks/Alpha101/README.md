# Alpha101 Benchmark

WorldQuant Alpha101 formulaic factors adapted for qlib, based on
Kakushadze (2016) *"101 Formulaic Alphas"*.

## Factor Categories

The implementation provides ~30 factors from daily OHLCV data:

- **Volume-Price Correlation**: ranked & raw correlations (WQ003, WQ006, WQ044, etc.)
- **Volume-Price Divergence**: signed volume flow, accumulation/distribution (WQ012, WQ043, WQ060)
- **Gap Signals**: overnight return, gap reversal (WQ020, WQ_GAP, WQ_GAPREV)
- **Correlation Dynamics**: temporal changes in correlation structure (WQ022)
- **Volatility-Adjusted Momentum**: Sharpe-like momentum ratios (WQ_MOM5V, WQ_MOM10V, WQ_MOM20V)
- **Liquidity**: Amihud illiquidity, turnover acceleration (WQ_AMIHUD5, WQ_AMIHUD20)
- **Volatility Signals**: vol ratio, range volatility (WQ_VOLRAT, WQ018)
- **Range Position**: Williams %R style indicators (WQ053, WQ_CLOSEPOS5, WQ_CLOSEPOS20)
- **Intraday Pattern**: shadow ratios, body position (WQ_SHADOWUP, WQ_SHADOWDN, WQ_BODYPOS)

## Usage

```bash
qrun examples/benchmarks/Alpha101/workflow_config_lightgbm_Alpha101.yaml
qrun examples/benchmarks/Alpha101/workflow_config_xgboost_Alpha101.yaml
```

## Reference

Kakushadze, Z. (2016). 101 Formulaic Alphas. *Wilmott*, 2016(84), 72-81.
