# ALSTM

- ALSTM contains a temporal attentive aggregation layer based on normal LSTM.

- Paper: A dual-stage attention-based recurrent neural network for time series prediction.

  [https://www.ijcai.org/Proceedings/2017/0366.pdf](https://www.ijcai.org/Proceedings/2017/0366.pdf)

- NOTE: Current version of implementation is just a simplified version of ALSTM. It is an LSTM with attention.

## 测试功能
基于 Qlib 基准配置训练/评估 ALSTM，在 Alpha158/Alpha360 上生成信号并回测。

## 目标/达成能力
- 复现注意力 LSTM 在 Qlib 数据集上的指标
- 提供可复用配置，便于与其他模型对比

## 主要流程与输入输出
1. 安装 `requirements.txt`
2. 运行 `workflow_config_alstm_Alpha158.yaml` 或 `workflow_config_alstm_Alpha360.yaml`
3. 输出：模型训练结果、预测信号与 IC/ICIR、收益、回撤等指标
