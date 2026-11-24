"""
弦理论模拟世界 - 量子化模块

本模块提供量子化神经对与波函数引擎:
- QuantumNeuralPair: 量子神经对
- WaveFunction: 波函数
- SchrodingerSolver: 薛定谔方程求解器
- EntanglementManager: 纠缠管理器
"""                     

# 正确导入：QuantumNeuralPair 在 quantum_neural_pair.py 中
from .quantum_neural_pair import QuantumNeuralPair

from .operators import (
    SchrodingerSolver,
    EntanglementManager,
)

# quantum_core 中的类（如果存在）
try:
    from .quantum_core import WaveFunction
except ImportError:
    pass  # WaveFunction 可能还未实现

__all__ = [
    'QuantumNeuralPair',
    'WaveFunction',
    'SchrodingerSolver',
    'EntanglementManager',
]

__version__ = '0.1.0'
