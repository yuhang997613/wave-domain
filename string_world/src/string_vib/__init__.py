"""
弦理论模拟世界 - 弦振动模块

本模块实现弦振动模拟:
- StringVibration: 弦振动求解器
- ResonanceMode: 共振模式
- ProbabilityCloud: 自相似概率云
"""

from .string_vibration import (
    ResonanceMode,
    StringVibration,
    ProbabilityCloud,
)

__all__ = [
    'ResonanceMode',
    'StringVibration',
    'ProbabilityCloud',
]

__version__ = '0.1.0'
