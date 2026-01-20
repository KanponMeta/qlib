# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
"""
策略实现原理概述

- BaseOptimizer 定义组合优化器的统一调用接口，供不同优化器实现具体求解逻辑。
"""

import abc


class BaseOptimizer(abc.ABC):
    """Construct portfolio with a optimization related method"""

    @abc.abstractmethod
    def __call__(self, *args, **kwargs) -> object:
        """Generate a optimized portfolio allocation"""
