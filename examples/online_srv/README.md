# Online Service Examples

## 测试功能
演示在线预测更新与滚动在线管理流程，包括训练、更新预测与在线模拟回测。

## 目标/达成能力
- 验证 OnlineManager/OnlineTool 的在线更新能力
- 展示滚动任务下的在线训练与信号产出流程

## 主要流程与输入输出
1. `update_online_pred.py`：训练并更新在线预测
2. `rolling_online_management.py`：首轮训练、例行更新与策略追加
3. `online_management_simulate.py`：滚动模拟并做回测与风险分析
4. 输出：在线信号、回测报告与滚动任务记录
