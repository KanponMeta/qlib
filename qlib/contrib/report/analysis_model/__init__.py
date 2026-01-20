# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""
实现原理概述：
- 暴露模型表现分析的图表入口，供外部统一调用。
- 实际图表生成逻辑位于 analysis_model_performance.py。
"""

from .analysis_model_performance import model_performance_graph


__all__ = ["model_performance_graph"]
