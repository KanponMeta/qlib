# CatBoost
* Code: [https://github.com/catboost/catboost](https://github.com/catboost/catboost)
* Paper: CatBoost: unbiased boosting with categorical features. [https://proceedings.neurips.cc/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf](https://proceedings.neurips.cc/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf).

## 测试功能
基于 Qlib 基准配置训练/评估 CatBoost，在 Alpha158/Alpha360 与 CSI300/CSI500 上生成信号并回测。

## 目标/达成能力
- 复现 CatBoost 在 Qlib 数据集上的指标
- 提供多数据集配置用于横向比较

## 主要流程与输入输出
1. 安装 `requirements.txt`
2. 选择 `workflow_config_catboost_*.yaml` 运行 `qrun`
3. 输出：模型训练结果、预测信号与 IC/ICIR、收益、回撤等指标