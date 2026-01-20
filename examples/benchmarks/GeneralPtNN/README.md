

# Introduction

What is GeneralPtNN
- Fix previous design that fail to support both Time-series and tabular data
- Now you can just replace the Pytorch model structure to run a NN model.

We provide an example to demonstrate the effectiveness of the current design.
- `workflow_config_gru.yaml` align with previous results [GRU(Kyunghyun Cho, et al.)](../README.md#Alpha158-dataset)
  - `workflow_config_gru2mlp.yaml` to demonstrate we can convert config from time-series to tabular data with minimal changes
    - You only have to change the net & dataset class to make the conversion.
- `workflow_config_mlp.yaml` achieved similar functionality with [MLP](../README.md#Alpha158-dataset)

# TODO

- We will align existing models to current design.

- The result of `workflow_config_mlp.yaml` is different with the result of [MLP](../README.md#Alpha158-dataset) since GeneralPtNN has a different stopping method compared to previous implementations. Specificly, GeneralPtNN controls training according to epoches, whereas previous methods controlled by max_steps. 

## 测试功能
演示 GeneralPtNN 的统一接口如何在时序与表格数据间复用网络结构与配置。

## 目标/达成能力
- 验证配置迁移能力（GRU 到 MLP 的最小改动）
- 提供统一的 PyTorch 模型接入模板

## 主要流程与输入输出
1. 选择 `workflow_config_gru.yaml`、`workflow_config_gru2mlp.yaml` 或 `workflow_config_mlp.yaml`
2. 使用 `qrun` 运行对应配置
3. 输出：训练结果、预测信号与对齐的基准指标
