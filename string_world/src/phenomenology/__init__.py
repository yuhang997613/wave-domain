"""
唯象学模块 - Phenomenology Module

弦理论唯象学是连接高维理论与低能实验观测的桥梁：
- 粒子物理唯象学：标准模型、超对称粒子、对撞机物理
- 宇宙学唯象学：暴胀、暗能量、暗物质、宇宙微波背景
- 实验预测：LHC、宇宙学观测、引力波探测

模块结构:
    - particle_physics: 粒子物理唯象学
    - cosmology: 宇宙学唯象学
    - experimental_predictions: 实验预测和验证
"""

from .particle_physics import (
    StandardModel,
    Supersymmetry,
    ParticleSpectrum,
    GaugeCoupling,
    YukawaCoupling,
)
from .cosmology import (
    Inflation,
    DarkEnergy,
    DarkMatter,
    CMBAnisotropy,
)
from .experimental_predictions import (
    LHCPhysics,
    GravitationalWave,
    ExperimentalConstraints,
)

__version__ = '1.0.0'
__all__ = [
    # 粒子物理
    'StandardModel',
    'Supersymmetry',
    'ParticleSpectrum',
    'GaugeCoupling',
    'YukawaCoupling',
    
    # 宇宙学
    'Inflation',
    'DarkEnergy',
    'DarkMatter',
    'CMBAnisotropy',
    
    # 实验预测
    'LHCPhysics',
    'GravitationalWave',
    'ExperimentalConstraints',
]
