# Temporal Fusion Transformers Benchmark
## Source
**Reference**: Lim, Bryan, et al. "Temporal fusion transformers for interpretable multi-horizon time series forecasting." arXiv preprint arXiv:1912.09363 (2019).

**GitHub**: https://github.com/google-research/google-research/tree/master/tft

## Run the Workflow
Users can follow the ``workflow_by_code_tft.py`` to run the benchmark. 

### Notes
1. Please be **aware** that this script can only support `Python 3.6 - 3.7`.
2. If the CUDA version on your machine is not 10.0, please remember to run the following commands `conda install anaconda cudatoolkit=10.0` and `conda install cudnn` on your machine.
3. The model must run in GPU, or an error will be raised.
4. New datasets should be registered in ``data_formatters``, for detail please visit the source.

## 测试功能
基于 Qlib 基准配置训练/评估 TFT，在 Alpha158 上生成信号并回测。

## 目标/达成能力
- 复现 TFT 在 Qlib 数据集上的表现
- 验证 GPU 与特定 Python 版本环境下的可运行性

## 主要流程与输入输出
1. 按要求准备 Python 与 CUDA 环境，并安装依赖
2. 参考 `workflow_by_code_tft.py` 运行配置
3. 输出：训练结果、预测信号与 IC/ICIR、收益、回撤等指标
