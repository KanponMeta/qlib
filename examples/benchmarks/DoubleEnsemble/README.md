# DoubleEnsemble
* DoubleEnsemble is an ensemble framework leveraging learning trajectory based sample reweighting and shuffling based feature selection, to solve both the low signal-to-noise ratio and increasing number of features problems. They identify the key samples based on the training dynamics on each sample and elicit key features based on the ablation impact of each feature via shuffling. The model is applicable to a wide range of base models, capable of extracting complex patterns, while mitigating the overfitting and instability issues for financial market prediction.
* This code used in Qlib is implemented by ourselves.
* Paper: DoubleEnsemble: A New Ensemble Method Based on Sample Reweighting and Feature Selection for Financial Data Analysis [https://arxiv.org/pdf/2010.01265.pdf](https://arxiv.org/pdf/2010.01265.pdf).

## 测试功能
基于 Qlib 基准配置训练/评估 DoubleEnsemble，在 Alpha158/Alpha360 与 CSI300/CSI500 上生成信号并回测。

## 目标/达成能力
- 验证样本重加权与特征选择的集成框架效果
- 提供多数据集配置用于横向对比

## 主要流程与输入输出
1. 安装 `requirements.txt`
2. 选择 `workflow_config_doubleensemble_*.yaml` 运行 `qrun`
3. 输出：模型训练结果、预测信号与 IC/ICIR、收益、回撤等指标