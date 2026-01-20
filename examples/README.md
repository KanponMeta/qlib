# Requirements

Here is the minimal hardware requirements to run the `workflow_by_code` example.
- Memory: 16G
- Free Disk: 5G


# NOTE
The results will slightly vary on different OSs(the variance of annualized return will be less than 2%).
The evaluation results in the `README.md` page are from Linux OS.

## 测试功能
本目录汇总 Qlib 的示例工作流与基准案例，覆盖配置驱动与代码驱动两种入口。

## 目标/达成能力
- 提供可运行的端到端案例，帮助快速理解 Qlib 的研究流程
- 作为索引入口，便于定位各子目录的示例能力与测试场景

## 主要流程与输入输出
1. 选择子目录示例并按 README 指引准备数据与依赖
2. 通过 `qrun` 或脚本运行示例（如 `workflow_by_code.py`、`run_all_model.py`）
3. 输出：模型训练结果、预测信号、回测报告与指标汇总表等
