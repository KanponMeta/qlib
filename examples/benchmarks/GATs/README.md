# GATs
* Graph Attention Networks(GATs) leverage masked self-attentional layers on graph-structured data. The nodes in stacked layers have different weights and they are able to attend over their
neighborhoods’ features, without requiring any kind of costly matrix operation (such as inversion) or depending on knowing the graph structure upfront.
* This code used in Qlib is implemented with PyTorch by ourselves.
* Paper: Graph Attention Networks https://arxiv.org/pdf/1710.10903.pdf

## 测试功能
基于 Qlib 基准配置训练/评估 GATs，在 Alpha158/Alpha360 上生成信号并回测。

## 目标/达成能力
- 验证图注意力模型在股价预测任务中的效果
- 提供可复用配置用于基准对比

## 主要流程与输入输出
1. 安装 `requirements.txt`
2. 运行 `workflow_config_gats_Alpha158.yaml` 或 `workflow_config_gats_Alpha360.yaml`
3. 输出：模型训练结果、预测信号与 IC/ICIR、收益、回撤等指标