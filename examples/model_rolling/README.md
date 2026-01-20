# Model Rolling

## 测试功能
演示基于 TaskManager 的滚动训练任务生成、训练与结果收集流程。

## 目标/达成能力
- 验证 RollingGen 生成滚动任务的正确性
- 演示多任务训练与结果汇总能力（含多进程 worker）

## 主要流程与输入输出
1. 运行 `task_manager_rolling.py` 生成滚动任务
2. 使用 `TrainerR/TrainerRM` 训练并收集结果
3. 输出：任务配置、训练记录与滚动结果汇总
