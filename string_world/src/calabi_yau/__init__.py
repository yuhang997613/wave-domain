"""
Calabi-Yau 流形模块
弦理论的核心几何结构

包含：
- 拓扑不变量计算 (Hodge 数、欧拉示性数、Chern 类)
- Calabi-Yau 流形核心类
- 具体实现 (五次三维流形、完备交集等)
- 镜像对称
"""

from .topology import (
    compute_hodge_numbers,
    compute_euler_characteristic,
    compute_chern_classes,
    HodgeDiamond
)

from .cy_manifold import (
    CalabiYauManifold,
    CalabiYauThreefold,
    CalabiYauFourfold
)

from .quintic_threefold import (
    QuinticThreefold,
    FermatQuintic
)

from .mirror_symmetry import (
    MirrorSymmetry,
    construct_mirror_manifold
)

__all__ = [
    # 拓扑
    'compute_hodge_numbers',
    'compute_euler_characteristic',
    'compute_chern_classes',
    'HodgeDiamond',
    
    # 流形类
    'CalabiYauManifold',
    'CalabiYauThreefold',
    'CalabiYauFourfold',
    
    # 具体实现
    'QuinticThreefold',
    'FermatQuintic',
    
    # 镜像对称
    'MirrorSymmetry',
    'construct_mirror_manifold'
]
