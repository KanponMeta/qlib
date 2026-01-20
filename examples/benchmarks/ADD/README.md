# ADD
* Paper: [ADD: Augmented Disentanglement Distillation Framework for Improving Stock Trend Forecasting](https://arxiv.org/abs/2012.06289).

## 测试功能
基于 Qlib 基准配置训练/评估 ADD，产出 Alpha360 上的预测信号与回测指标。

## 目标/达成能力
- 复现并验证 ADD 在 Qlib 数据集上的表现
- 提供可复用的基准配置，用于与其他模型横向对比

## 主要流程与输入输出
1. 安装 `requirements.txt` 依赖
2. 运行 `workflow_config_add_Alpha360.yaml`（`qrun`）
3. 输出：模型训练结果、预测信号与 IC/ICIR、收益、回撤等指标
