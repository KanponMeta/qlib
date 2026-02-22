# DeepFactor Benchmark

Autoencoder-based deep factor model for stock return prediction.

## Architecture

```
Input Features [N, T, F]
       │
   GRU Encoder (multi-layer)
       │
   Hidden State [N, H]
       │
   Factor Layer (H → K, Tanh)
       │
   Latent Factors [N, K]
      ╱            ╲
Predictor       Decoder
(K → 1)       (K → H → F)
   │               │
Prediction    Reconstruction
```

- **Encoder**: Multi-layer GRU encodes time-series features into hidden state
- **Factor Layer**: Bottleneck projection extracts K latent factors (default K=10)
- **Predictor**: Linear projection from factors to return prediction
- **Decoder**: Reconstructs input for regularization (weighted by `recon_weight`)

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `hidden_size` | 64 | GRU hidden dimension |
| `num_factor` | 10 | Number of latent factors |
| `num_layers` | 2 | GRU layers |
| `recon_weight` | 0.1 | Reconstruction loss weight |

## Usage

```bash
# With Alpha158 features (20 filtered features, step_len=20)
qrun examples/benchmarks/DeepFactor/workflow_config_deep_factor_Alpha158.yaml

# With Alpha360 features (6 raw price fields, step_len=60)
qrun examples/benchmarks/DeepFactor/workflow_config_deep_factor_Alpha360.yaml
```
