# TabNet
* Code: [https://github.com/dreamquark-ai/tabnet](https://github.com/dreamquark-ai/tabnet)
* Paper: [TabNet: Attentive Interpretable Tabular Learning](https://arxiv.org/pdf/1908.07442.pdf).

## 测试功能
基于 Qlib 基准配置训练/评估 TabNet，在 Alpha158/Alpha360 上生成信号并回测。

## 目标/达成能力
- 复现表格数据注意力模型在 Qlib 数据集上的效果
- 提供可复用配置用于基准对比

## 主要流程与输入输出
1. 安装 `requirements.txt`
2. 运行 `workflow_config_tabnet_Alpha158.yaml` 或 `workflow_config_tabnet_Alpha360.yaml`
3. 输出：训练结果、预测信号与 IC/ICIR、收益、回撤等指标
