"""
弦理论模拟世界 - 维度约化模块

维度约化是从高维理论 (如 M 理论/弦理论) 得到低维有效理论的关键。

核心组件:
- Kaluza-Klein 理论 (圆周紧致化)
- 有效作用量推导
- KK 塔谱和粒子物理
- 体积模和耦合常数
"""

from .kk_theory import (
    KKTheory,
    KKMode,
    KKTower,
)

from .effective_action import (
    EffectiveAction,
    DimensionalReduction,
    CompactificationVolume,
)

from .particle_spectrum import (
    ParticleSpectrum,
    MassMatrix,
    CouplingConstants,
)

__all__ = [
    # KK 理论
    'KKTheory',
    'KKMode',
    'KKTower',
    
    # 有效作用量
    'EffectiveAction',
    'DimensionalReduction',
    'CompactificationVolume',
    
    # 粒子谱
    'ParticleSpectrum',
    'MassMatrix',
    'CouplingConstants',
]

__version__ = '1.0.0'
