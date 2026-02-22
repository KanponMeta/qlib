# MultiTimeframeMomentum (MTM) Benchmark

Multi-scale temporal feature extraction with cross-scale attention fusion
for adaptive momentum combination across different time horizons.

## Architecture

```
Input [N, T, F]
       │
  ┌────┼────────────┐
  │    │             │
Conv1D Conv1D    Conv1D
 k=3   k=10      k=20
(short) (mid)    (long)
  │    │             │
  └────┼────────────┘
       │
Cross-Scale Attention
  (each scale attends
   to all other scales)
       │
  Fused Features [N, T', d_model]
       │
     GRU
  (temporal aggregation)
       │
  Last Step [N, d_model]
       │
  LayerNorm + MLP
       │
  Prediction [N]
```

**Multi-Scale Conv**: Parallel 1D convolutions with different kernel sizes
capture momentum patterns at short (3-day), medium (10-day), and long (20-day)
time horizons simultaneously.

**Cross-Scale Attention**: Each scale's representation attends to all other
scales, allowing the model to adaptively weight momentum signals based on
current market regime.

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `d_model` | 64 | Hidden dimension |
| `scale_kernels` | [3, 10, 20] | Conv kernel sizes for each scale |
| `nhead` | 4 | Attention heads |
| `gru_layers` | 1 | GRU aggregation layers |

## Usage

```bash
# Alpha158 features (20 filtered features, step_len=20)
qrun examples/benchmarks/MultiTimeframeMomentum/workflow_config_mtm_Alpha158.yaml

# Alpha360 features (6 raw price fields, step_len=60)
qrun examples/benchmarks/MultiTimeframeMomentum/workflow_config_mtm_Alpha360.yaml
```
