# TCN
* Code: [https://github.com/locuslab/TCN](https://github.com/locuslab/TCN)
* Paper: [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271).

## 测试功能
基于 Qlib 基准配置训练/评估 TCN，在 Alpha158/Alpha360 上生成信号并回测。

## 目标/达成能力
- 复现时间卷积网络在 Qlib 数据集上的表现
- 提供可复用配置用于基准对比

## 主要流程与输入输出
1. 安装 `requirements.txt`
2. 运行 `workflow_config_tcn_Alpha158.yaml` 或 `workflow_config_tcn_Alpha360.yaml`
3. 输出：训练结果、预测信号与 IC/ICIR、收益、回撤等指标
