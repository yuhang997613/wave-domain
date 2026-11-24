"""
弦理论模拟世界 - 系统集成模块

本模块实现系统集成和统一接口:
- SystemIntegrator: 系统集成器
- UnifiedInterface: 统一接口
- PerformanceOptimizer: 性能优化器
"""

from .system_integrator import (
    SystemIntegrator,
    SystemContext,
    UnifiedInterface,
    PerformanceOptimizer,
)

__all__ = [
    'SystemIntegrator',
    'SystemContext',
    'UnifiedInterface',
    'PerformanceOptimizer',
]

__version__ = '0.1.0'
