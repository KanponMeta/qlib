# Introduction

This is the framework of periodically Rolling Retrain (RR) forecasting models. RR adapts to market dynamics by utilizing the up-to-date data periodically.

## Run the Code
Users can try RR by running the following command:
```bash
    python rolling_benchmark.py run
```

The default forecasting models are `Linear`. Users can choose other forecasting models by changing the `model_type` parameter.
For example, users can try `LightGBM` forecasting models by running the following command:
```bash
    python rolling_benchmark.py --conf_path=workflow_config_lightgbm_Alpha158.yaml run

```

## 测试功能
基于滚动重训（RR）的动态评测基线，定期用最新数据重新训练并评估预测模型。

## 目标/达成能力
- 验证周期性重训对性能衰减的缓解效果
- 提供可替换模型的统一滚动评测框架

## 主要流程与输入输出
1. 选择模型配置（默认 `Linear`，可切换 `LightGBM` 等）
2. 运行 `rolling_benchmark.py run`
3. 输出：每个滚动窗口的预测指标与汇总结果
