"""
弦理论模拟世界 - M 理论模块

M 理论是弦理论的非微扰推广，统一了所有 5 种超弦理论。

核心组件:
- 超对称代数 (Superalgebra)
- 11 维超引力 (11D Supergravity)
- 膜理论 (M2/M5 膜)
- 对偶性网络 (S/T/U 对偶)

维度：11 维 (10 维空间 + 1 维时间)
"""

from .superalgebra import (
    SuperAlgebra,
    SuperCharge,
    SUSYAlgebra,
)

from .supergravity import (
    Supergravity11D,
    Gravitino,
    ThreeForm,
)

from .brane import (
    M2Brane,
    M5Brane,
    BraneWorldVolume,
)

from .duality import (
    DualityNetwork,
    S_Duality,
    T_Duality,
    U_Duality,
)

from .m_theory import (
    MTheory,
    MTheoryVacuum,
    Compactification,
)

__all__ = [
    # 超对称
    'SuperAlgebra',
    'SuperCharge',
    'SUSYAlgebra',
    
    # 超引力
    'Supergravity11D',
    'Gravitino',
    'ThreeForm',
    
    # 膜
    'M2Brane',
    'M5Brane',
    'BraneWorldVolume',
    
    # 对偶性
    'DualityNetwork',
    'S_Duality',
    'T_Duality',
    'U_Duality',
    
    # M 理论核心
    'MTheory',
    'MTheoryVacuum',
    'Compactification',
]

__version__ = '1.0.0'
