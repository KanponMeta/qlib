# AdaRNN
* Code: [https://github.com/jindongwang/transferlearning/tree/master/code/deep/adarnn](https://github.com/jindongwang/transferlearning/tree/master/code/deep/adarnn)
* Paper: [AdaRNN: Adaptive Learning and Forecasting for Time Series](https://arxiv.org/pdf/2108.04443.pdf).

## 测试功能
基于 Qlib 基准配置训练/评估 AdaRNN，产出 Alpha360 上的预测信号与回测指标。

## 目标/达成能力
- 复现并验证 AdaRNN 在 Qlib 数据集上的表现
- 提供可复用的基准配置，用于与其他模型横向对比

## 主要流程与输入输出
1. 安装 `requirements.txt` 依赖
2. 选择并运行 `workflow_config_adarnn_Alpha360.yaml`（`qrun`）
3. 输出：训练好的模型、预测信号与 IC/ICIR、收益、回撤等指标
