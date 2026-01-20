# Multi-Layer Perceptron (MLP)

## 测试功能
基于 Qlib 基准配置训练/评估 MLP，在 Alpha158/Alpha360 与 CSI300/CSI500 上生成信号并回测。

## 目标/达成能力
- 复现 MLP 在 Qlib 数据集上的指标
- 提供多数据集配置用于基准对比

## 主要流程与输入输出
1. 安装 `requirements.txt`
2. 选择 `workflow_config_mlp_*.yaml` 运行 `qrun`
3. 输出：训练结果、预测信号与 IC/ICIR、收益、回撤等指标
