# LightGBM
* Code: [https://github.com/microsoft/LightGBM](https://github.com/microsoft/LightGBM)
* Paper: LightGBM: A Highly Efficient Gradient Boosting
Decision Tree. [https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf](https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf).


# Introductions about the settings/configs.

`workflow_config_lightgbm_multi_freq.yaml`
- It uses data sources of different frequencies (i.e. multiple frequencies) for daily prediction.

## 测试功能
基于 Qlib 基准配置训练/评估 LightGBM，覆盖多数据集与多频率配置。

## 目标/达成能力
- 复现 LightGBM 在 Qlib 数据集上的指标
- 演示多频率数据输入的配置方式

## 主要流程与输入输出
1. 安装 `requirements.txt`
2. 选择 `workflow_config_lightgbm_*.yaml` 运行 `qrun`
3. 输出：模型训练结果、预测信号与 IC/ICIR、收益、回撤等指标
