"""
弦理论模拟世界 - TDA (拓扑数据分析) 模块

本模块提供拓扑数据分析功能:
- PersistentHomology: 持久同调计算 (优化版本)
- TopologicalFeature: 拓扑特征提取 (优化版本)
- ManifoldAnalyzer: 流形分析器 (优化版本)
- optimize_tda_performance: 性能优化函数
"""

from .topological_analysis_optimized import (
    PersistentHomology,
    TopologicalFeature,
    ManifoldAnalyzer,
    optimize_tda_performance,
)

__all__ = [
    'PersistentHomology',
    'TopologicalFeature',
    'ManifoldAnalyzer',
    'optimize_tda_performance',
]

__version__ = '0.2.0'
