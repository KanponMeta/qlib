# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""
实现原理概述：
- 本模块仅维护 report 相关的可用图表入口名列表，用于统一注册与发现。
- 通过字符串形式的模块路径，便于外部按名称加载/展示对应图表函数。
"""

GRAPH_NAME_LIST = [
    "analysis_position.report_graph",
    "analysis_position.score_ic_graph",
    "analysis_position.cumulative_return_graph",
    "analysis_position.risk_analysis_graph",
    "analysis_position.rank_label_graph",
    "analysis_model.model_performance_graph",
]
