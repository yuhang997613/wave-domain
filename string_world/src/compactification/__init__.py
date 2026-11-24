"""
弦理论模拟世界 - 紧致化模块

紧致化是高维理论 (如 M 理论/弦理论) 联系 4 维物理的关键。

核心组件:
- Ricci 平坦流形 (Calabi-Yau, G2, Spin(7))
- 模空间几何 (Kähler 模，复结构模)
- 稳定性分析 (K 稳定性，斜率稳定性)
- 通量紧致化
"""

from .ricci_flat import (
    RicciFlatManifold,
    CalabiYauManifold,
    G2Manifold,
    Spin7Manifold,
)

from .moduli_space import (
    ModuliSpace,
    KahlerModuli,
    ComplexStructureModuli,
    ModuliStabilization,
)

from .stability import (
    StabilityAnalyzer,
    KSlopeStability,
    SlopeStability,
    TianStability,
)

from .flux_compactification import (
    FluxCompactification,
    GFlux,
    Superpotential,
)

__all__ = [
    # Ricci 平坦流形
    'RicciFlatManifold',
    'CalabiYauManifold',
    'G2Manifold',
    'Spin7Manifold',
    
    # 模空间
    'ModuliSpace',
    'KahlerModuli',
    'ComplexStructureModuli',
    'ModuliStabilization',
    
    # 稳定性
    'StabilityAnalyzer',
    'KSlopeStability',
    'SlopeStability',
    'TianStability',
    
    # 通量紧致化
    'FluxCompactification',
    'GFlux',
    'Superpotential',
]

__version__ = '1.0.0'
