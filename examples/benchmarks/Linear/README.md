# Linear

## 测试功能
基于 Qlib 基准配置训练/评估线性模型，在 Alpha158 与 CSI300/CSI500 上生成信号并回测。

## 目标/达成能力
- 提供轻量级基线用于对比复杂模型
- 验证多数据集与多回测配置的可运行性

## 主要流程与输入输出
1. 选择 `workflow_config_linear_Alpha158.yaml`、`workflow_config_linear_Alpha158_csi500.yaml` 或 `workflow_config_linear_Alpha158_multi_pass_bt.yaml`
2. 使用 `qrun` 运行对应配置
3. 输出：预测信号与 IC/ICIR、收益、回撤等指标
