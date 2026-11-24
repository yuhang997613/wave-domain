"""
微分几何模块
提供弦理论数学模型的基础微分几何工具

包含：
- 张量分析 (度规、联络、曲率)
- 微分形式 (外代数、Hodge 星)
- 协变导数与李导数
"""

from .tensors import (
    MetricTensor,
    ChristoffelSymbols,
    RiemannCurvature,
    RicciTensor,
    ScalarCurvature
)

from .forms import (
    DifferentialForm,
    ExteriorDerivative,
    HodgeStar,
    wedge_product
)

from .covariant_derivative import (
    covariant_derivative,
    lie_derivative,
    parallel_transport
)

__all__ = [
    # 张量
    'MetricTensor',
    'ChristoffelSymbols',
    'RiemannCurvature',
    'RicciTensor',
    'ScalarCurvature',
    
    # 微分形式
    'DifferentialForm',
    'ExteriorDerivative',
    'HodgeStar',
    'wedge_product',
    
    # 导数
    'covariant_derivative',
    'lie_derivative',
    'parallel_transport'
]
