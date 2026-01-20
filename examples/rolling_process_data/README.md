# Rolling Process Data

This workflow is an example for `Rolling Process Data`.

## Background

When rolling train the models, data also needs to be generated in the different rolling windows. When the rolling window moves, the training data will change, and the processor's learnable state (such as standard deviation, mean, etc.) will also change. 

In order to avoid regenerating data, this example uses the `DataHandler-based DataLoader` to load the raw features that are not related to the rolling window, and then used Processors to generate processed-features related to the rolling window.


## Run the Code

Run the example by running the following command:
```bash
    python workflow.py rolling_process
```

## 测试功能
演示滚动训练场景下的数据处理复用与按窗口重处理流程。

## 目标/达成能力
- 避免在滚动窗口移动时重复生成全量数据
- 验证 `DataHandler` 与 `Processor` 的滚动一致性

## 主要流程与输入输出
1. 通过 `workflow.py rolling_process` 触发滚动训练流程
2. 先加载与窗口无关的原始特征，再按窗口生成处理后特征
3. 输出：滚动窗口训练/测试数据与任务结果记录