# XGBoost
* Code: [https://github.com/dmlc/xgboost](https://github.com/dmlc/xgboost)
* Paper: XGBoost: A Scalable Tree Boosting System. [https://dl.acm.org/doi/pdf/10.1145/2939672.2939785](https://dl.acm.org/doi/pdf/10.1145/2939672.2939785).

## 测试功能
基于 Qlib 基准配置训练/评估 XGBoost，在 Alpha158/Alpha360 上生成信号并回测。

## 目标/达成能力
- 复现 XGBoost 在 Qlib 数据集上的指标
- 提供可复用配置用于基准对比

## 主要流程与输入输出
1. 安装 `requirements.txt`
2. 运行 `workflow_config_xgboost_Alpha158.yaml` 或 `workflow_config_xgboost_Alpha360.yaml`
3. 输出：训练结果、预测信号与 IC/ICIR、收益、回撤等指标