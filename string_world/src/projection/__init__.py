"""
弦理论模拟世界 - 投影变换模块

投影变换是研究流形嵌入、投影和坐标变换的数学工具。

核心组件:
- 坐标变换 (微分同胚，张量变换)
- 诱导几何 (诱导度规，第二基本形式)
- 投影算子和嵌入映射
- Gauss-Codazzi 方程
"""

from .coordinate_transform import (
    CoordinateTransform,
    TensorTransform,
    Diffeomorphism,
)

from .induced_geometry import (
    InducedGeometry,
    InducedMetric,
    SecondFundamentalForm,
    ExtrinsicCurvature,
)

from .projection import (
    ProjectionOperator,
    EmbeddingMap,
    ProjectionGeometry,
)

__all__ = [
    # 坐标变换
    'CoordinateTransform',
    'TensorTransform',
    'Diffeomorphism',
    
    # 诱导几何
    'InducedGeometry',
    'InducedMetric',
    'SecondFundamentalForm',
    'ExtrinsicCurvature',
    
    # 投影
    'ProjectionOperator',
    'EmbeddingMap',
    'ProjectionGeometry',
]

__version__ = '1.0.0'
