# PriceTokenizer Benchmark

Price sequence tokenization with Transformer, inspired by the
"Order as Token" / "Price Tokenizer" paradigm (2025-2026 frontier).

## Architecture

```
Daily OHLCV Features [N, T, F]
         │
    ┌────┴────┐
    │ Per-step │
    │ Soft     │  Learned Gaussian mixture binning
    │ Binning  │  (continuous -> soft token distribution)
    └────┬────┘
         │
Token Embeddings [T, N, d_model]
         │
  Positional Encoding
         │
  Transformer Encoder
  (multi-head self-attention)
         │
  Last Step [N, d_model]
         │
  LayerNorm + Linear
         │
  Return Prediction [N]
```

**Soft Binning**: Each continuous feature is mapped to a weighted combination
of `n_bins` learned embeddings using Gaussian kernel weighting. This preserves
gradient flow while discretizing the input space, capturing non-linear
price patterns that hard binning would miss.

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_bins` | 32 | Number of discretization bins per feature |
| `d_model` | 64 | Transformer hidden dimension |
| `nhead` | 4 | Number of attention heads |
| `num_layers` | 3 | Transformer encoder layers |

## Usage

```bash
# With Alpha360 (60-day raw OHLCV, step_len=60)
qrun examples/benchmarks/PriceTokenizer/workflow_config_price_tokenizer_Alpha360.yaml
```
