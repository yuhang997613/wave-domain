"""
弦理论模拟世界 - 核心模块

本模块提供系统的基础数据结构:
- ComplexTensor: 复数张量
- QuantumState: 量子态
- DensityMatrix: 密度矩阵
- MeasurementResult: 测量结果
"""

from .data_structures import (
    ComplexTensor,
    QuantumState,
    DensityMatrix,
    MeasurementResult,
)

__all__ = [
    'ComplexTensor',
    'QuantumState',
    'DensityMatrix',
    'MeasurementResult',
]

__version__ = '0.1.0'
