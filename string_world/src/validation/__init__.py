"""
物理验证模块 - 阶段 8
验证弦理论模拟的物理正确性
"""

from .physics_validation import (
    PhysicsValidator,
    AnalyticalSolutionValidator,
    BellInequalityValidator,
    StringTheoryValidator,
    ValidationResult
)

from .entangled_state import (
    EntangledPair,
    BellTestExperiment
)

__all__ = [
    'PhysicsValidator',
    'AnalyticalSolutionValidator',
    'BellInequalityValidator',
    'StringTheoryValidator',
    'ValidationResult',
    'EntangledPair',
    'BellTestExperiment'
]
