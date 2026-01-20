# Sandwich
* Code: [https://github.com/microsoft/FOST/blob/main/fostool/model/sandwich.py](https://github.com/microsoft/FOST/blob/main/fostool/model/sandwich.py)


# Introductions about the settings/configs.
* Torch_geometric is used in the original model in FOST, but we didn't use it.
make use your CUDA version matches the torch version to allow the usage of GPU, we use CUDA==10.2 and torch.version==1.12.1

## 测试功能
基于 Qlib 基准配置训练/评估 Sandwich，在 Alpha360 上生成信号并回测。

## 目标/达成能力
- 复现 Sandwich 在 Qlib 数据集上的表现
- 验证 CUDA/torch 版本匹配下的可运行性

## 主要流程与输入输出
1. 安装 `requirements.txt` 并确保 CUDA 与 torch 版本匹配
2. 运行 `workflow_config_sandwich_Alpha360.yaml`
3. 输出：训练结果、预测信号与 IC/ICIR、收益、回撤等指标
