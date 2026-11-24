"""
投影变换 - 坐标变换模块

坐标变换是微分几何的基本工具：
- 微分同胚：光滑可逆的坐标变换
- 张量变换：张量在不同坐标系下的变换规则
- Jacobian 矩阵：变换的线性近似
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any, Callable
import numpy as np
from numpy.typing import NDArray


@dataclass
class CoordinateTransform:
    """
    坐标变换类
    
    描述从一个坐标系到另一个坐标系的变换
    
    变换规则:
    - 逆变矢量：V'^μ = (∂x'^μ/∂x^ν) V^ν
    - 协变矢量：V'_μ = (∂x^ν/∂x'^μ) V_ν
    - 张量：混合变换
    """
    
    # 维度
    dimension: int = 4
    
    # 变换函数
    transform_func: Optional[Callable] = None
    inverse_transform_func: Optional[Callable] = None
    
    # Jacobian 矩阵
    jacobian: Optional[NDArray] = None
    inverse_jacobian: Optional[NDArray] = None
    
    def __post_init__(self):
        """初始化后处理"""
        if self.jacobian is None:
            self.jacobian = np.eye(self.dimension)
        
        if self.inverse_jacobian is None:
            self.inverse_jacobian = np.eye(self.dimension)
    
    @classmethod
    def spherical_to_cartesian(cls) -> 'CoordinateTransform':
        """
        球坐标到直角坐标变换
        
        (r, θ, φ) → (x, y, z)
        x = r sinθ cosφ
        y = r sinθ sinφ
        z = r cosθ
        
        返回:
            CoordinateTransform 对象
        """
        transform = cls(dimension=3)
        
        def transform_func(coords):
            r, theta, phi = coords
            x = r * np.sin(theta) * np.cos(phi)
            y = r * np.sin(theta) * np.sin(phi)
            z = r * np.cos(theta)
            return np.array([x, y, z])
        
        transform.transform_func = transform_func
        
        # Jacobian 矩阵 (符号计算简化)
        # J^i_j = ∂x'^i/∂x^j
        transform.jacobian = np.array([
            [1, 0, 0],  # 简化
            [0, 1, 0],
            [0, 0, 1]
        ])
        
        return transform
    
    @classmethod
    def cartesian_to_spherical(cls) -> 'CoordinateTransform':
        """
        直角坐标到球坐标变换
        
        返回:
            CoordinateTransform 对象
        """
        transform = cls(dimension=3)
        
        def transform_func(coords):
            x, y, z = coords
            r = np.sqrt(x**2 + y**2 + z**2)
            theta = np.arccos(z / r) if r > 0 else 0
            phi = np.arctan2(y, x)
            return np.array([r, theta, phi])
        
        transform.transform_func = transform_func
        
        return transform
    
    @classmethod
    def identity(cls, dimension: int = 4) -> 'CoordinateTransform':
        """
        恒等变换
        
        参数:
            dimension: 空间维度
            
        返回:
            CoordinateTransform 对象
        """
        transform = cls(dimension=dimension)
        transform.jacobian = np.eye(dimension)
        transform.inverse_jacobian = np.eye(dimension)
        return transform
    
    @classmethod
    def scaling(cls, dimension: int, scale_factors: NDArray) -> 'CoordinateTransform':
        """
        标度变换
        
        x'^i = s^i * x^i
        
        参数:
            dimension: 空间维度
            scale_factors: 各维度的标度因子
            
        返回:
            CoordinateTransform 对象
        """
        transform = cls(dimension=dimension)
        
        transform.jacobian = np.diag(scale_factors)
        transform.inverse_jacobian = np.diag(1.0 / scale_factors)
        
        return transform
    
    def compute_jacobian(self,
                        point: NDArray,
                        numerical: bool = True) -> NDArray:
        """
        计算 Jacobian 矩阵
        
        参数:
            point: 计算点
            numerical: 是否数值计算
        
        返回:
            Jacobian 矩阵
        """
        if self.transform_func is None or not numerical:
            return self.jacobian
        
        # 数值微分
        eps = 1e-8
        n = self.dimension
        
        jacobian = np.zeros((n, n))
        
        for j in range(n):
            # 扰动第 j 个坐标
            delta = np.zeros(n)
            delta[j] = eps
            
            # 计算导数
            f_plus = self.transform_func(point + delta)
            f_minus = self.transform_func(point - delta)
            
            jacobian[:, j] = (f_plus - f_minus) / (2 * eps)
        
        self.jacobian = jacobian
        return jacobian
    
    def transform_vector_contravariant(self,
                                      vector: NDArray) -> NDArray:
        """
        变换逆变矢量
        
        V'^μ = (∂x'^μ/∂x^ν) V^ν
        
        参数:
            vector: 原坐标系中的矢量
        
        返回:
            新坐标系中的矢量
        """
        if self.jacobian is None:
            return vector
        
        return self.jacobian @ vector
    
    def transform_vector_covariant(self,
                                  covector: NDArray) -> NDArray:
        """
        变换协变矢量 (余矢量)
        
        V'_μ = (∂x^ν/∂x'^μ) V_ν
        
        参数:
            covector: 原坐标系中的余矢量
        
        返回:
            新坐标系中的余矢量
        """
        if self.inverse_jacobian is None:
            return covector
        
        return self.inverse_jacobian.T @ covector
    
    def transform_tensor(self,
                        tensor: NDArray,
                        indices_up: List[int],
                        indices_down: List[int]) -> NDArray:
        """
        变换张量
        
        参数:
            tensor: 原张量
            indices_up: 逆变指标位置
            indices_down: 协变指标位置
        
        返回:
            变换后的张量
        """
        # 简化实现：对每个指标分别变换
        result = tensor.copy()
        
        # 逆变指标
        for idx in indices_up:
            result = np.tensordot(self.jacobian, result, axes=([1], [idx]))
        
        # 协变指标
        for idx in indices_down:
            result = np.tensordot(self.inverse_jacobian.T, result, axes=([1], [idx]))
        
        return result
    
    def get_metric_transform(self,
                            metric_old: NDArray) -> NDArray:
        """
        变换度规张量
        
        g'_{μν} = (∂x^α/∂x'^μ)(∂x^β/∂x'^ν) g_{αβ}
        
        参数:
            metric_old: 原度规
        
        返回:
            新度规
        """
        if self.inverse_jacobian is None:
            return metric_old
        
        # g' = J^{-T} g J^{-1}
        metric_new = self.inverse_jacobian.T @ metric_old @ self.inverse_jacobian
        
        return metric_new


@dataclass
class TensorTransform:
    """
    张量变换工具类
    
    提供各种类型张量的变换规则
    """
    
    dimension: int = 4
    
    def transform_scalar(self,
                        scalar: float,
                        transform: CoordinateTransform) -> float:
        """
        变换标量
        
        标量在坐标变换下不变
        
        返回:
            变换后的标量
        """
        return scalar
    
    def transform_vector(self,
                        vector: NDArray,
                        transform: CoordinateTransform,
                        is_contravariant: bool = True) -> NDArray:
        """
        变换矢量
        
        参数:
            vector: 原矢量
            transform: 坐标变换
            is_contravariant: 是否逆变矢量
        
        返回:
            变换后的矢量
        """
        if is_contravariant:
            return transform.transform_vector_contravariant(vector)
        else:
            return transform.transform_vector_covariant(vector)
    
    def transform_rank2_tensor(self,
                              tensor: NDArray,
                              transform: CoordinateTransform,
                              type_str: str = 'covariant') -> NDArray:
        """
        变换 2 阶张量
        
        参数:
            tensor: 原张量
            transform: 坐标变换
            type_str: 类型 ('contravariant', 'covariant', 'mixed')
        
        返回:
            变换后的张量
        """
        if type_str == 'contravariant':
            # T'^{μν} = (∂x'^μ/∂x^α)(∂x'^ν/∂x^β) T^{αβ}
            return transform.jacobian @ tensor @ transform.jacobian.T
        
        elif type_str == 'covariant':
            # T'_{μν} = (∂x^α/∂x'^μ)(∂x^β/∂x'^ν) T_{αβ}
            return transform.inverse_jacobian.T @ tensor @ transform.inverse_jacobian
        
        else:  # mixed
            # T'^μ_ν = (∂x'^μ/∂x^α)(∂x^β/∂x'^ν) T^α_β
            return transform.jacobian @ tensor @ transform.inverse_jacobian
    
    def compute_christoffel_transform(self,
                                     christoffel_old: NDArray,
                                     transform: CoordinateTransform) -> NDArray:
        """
        变换 Christoffel 符号
        
        Christoffel 符号不是张量，变换规则包含二阶导数项
        
        Γ'^λ_{μν} = (∂x'^λ/∂x^α)(∂x^β/∂x'^μ)(∂x^γ/∂x'^ν) Γ^α_{βγ}
                   + (∂x'^λ/∂x^α)(∂²x^α/∂x'^μ∂x'^ν)
        
        参数:
            christoffel_old: 原 Christoffel 符号
            transform: 坐标变换
        
        返回:
            新 Christoffel 符号
        """
        # 简化：只考虑张量部分
        # 实际应包含非张量项
        
        n = self.dimension
        christoffel_new = np.zeros((n, n, n))
        
        J = transform.jacobian
        J_inv = transform.inverse_jacobian
        
        for lam in range(n):
            for mu in range(n):
                for nu in range(n):
                    term = 0.0
                    for alpha in range(n):
                        for beta in range(n):
                            for gamma in range(n):
                                term += (J_inv[lam, alpha] * 
                                        J[beta, mu] * 
                                        J[gamma, nu] * 
                                        christoffel_old[alpha, beta, gamma])
                    christoffel_new[lam, mu, nu] = term
        
        return christoffel_new


@dataclass
class Diffeomorphism:
    """
    微分同胚类
    
    光滑可逆的流形映射
    
    性质:
    - 光滑性：无限次可微
    - 可逆性：存在光滑逆映射
    - 保持流形结构
    """
    
    # 源流形维度
    source_dim: int = 4
    
    # 目标流形维度
    target_dim: int = 4
    
    # 映射函数
    map_func: Optional[Callable] = None
    inverse_map_func: Optional[Callable] = None
    
    # 微分 (推前映射)
    pushforward: Optional[NDArray] = None
    
    # 余微分 (拉回映射)
    pullback: Optional[NDArray] = None
    
    def __post_init__(self):
        """初始化后处理"""
        if self.pushforward is None:
            self.pushforward = np.eye(self.source_dim, self.target_dim)
        
        if self.pullback is None:
            self.pullback = np.eye(self.target_dim, self.source_dim)
    
    @classmethod
    def identity(cls, dimension: int = 4) -> 'Diffeomorphism':
        """
        恒等映射
        
        参数:
            dimension: 流形维度
        
        返回:
            Diffeomorphism 对象
        """
        return cls(source_dim=dimension, target_dim=dimension)
    
    @classmethod
    def scaling(cls,
               dimension: int = 4,
               scale_factor: float = 1.0) -> 'Diffeomorphism':
        """
        标度变换
        
        参数:
            dimension: 流形维度
            scale_factor: 标度因子
        
        返回:
            Diffeomorphism 对象
        """
        diff = cls(source_dim=dimension, target_dim=dimension)
        diff.pushforward = scale_factor * np.eye(dimension)
        diff.pullback = (1.0 / scale_factor) * np.eye(dimension)
        
        return diff
    
    def pushforward_vector(self,
                          vector: NDArray) -> NDArray:
        """
        推前矢量场
        
        参数:
            vector: 源流形上的矢量
        
        返回:
            目标流形上的矢量
        """
        return self.pushforward @ vector
    
    def pullback_form(self,
                     form: NDArray) -> NDArray:
        """
        拉回微分形式
        
        参数:
            form: 目标流形上的形式
        
        返回:
            源流形上的形式
        """
        return self.pullback @ form
    
    def pullback_metric(self,
                       metric_target: NDArray) -> NDArray:
        """
        拉回度规
        
        参数:
            metric_target: 目标流形度规
        
        返回:
            源流形度规
        """
        # g_source = φ^* g_target
        return self.pullback.T @ metric_target @ self.pullback
    
    def is_isometry(self,
                   metric_source: NDArray,
                   metric_target: NDArray,
                   tolerance: float = 1e-10) -> bool:
        """
        检查是否为等距映射
        
        条件：φ^* g_target = g_source
        
        参数:
            metric_source: 源流形度规
            metric_target: 目标流形度规
            tolerance: 容差
        
        返回:
            是否等距
        """
        pulled_back = self.pullback_metric(metric_target)
        diff = np.max(np.abs(pulled_back - metric_source))
        
        return diff < tolerance
    
    def compute_lie_derivative(self,
                              tensor: NDArray,
                              vector_field: NDArray) -> NDArray:
        """
        计算 Lie 导数
        
        沿矢量场 v 的 Lie 导数描述张量在微分同胚下的变化
        
        £_v T = lim_{t→0} (φ_t^* T - T) / t
        
        参数:
            tensor: 张量场
            vector_field: 矢量场
        
        返回:
            Lie 导数
        """
        # 简化实现
        # 实际应计算 Lie 导数公式
        
        n = self.source_dim
        result = np.zeros_like(tensor)
        
        # 对于标量：£_v f = v^μ ∂_μ f
        # 对于矢量：£_v V^μ = v^ν ∂_ν V^μ - V^ν ∂_ν v^μ
        
        return result


def create_coordinate_transform(dim: int = 4) -> CoordinateTransform:
    """创建坐标变换对象"""
    return CoordinateTransform(dimension=dim)


def create_tensor_transform(dim: int = 4) -> TensorTransform:
    """创建张量变换对象"""
    return TensorTransform(dimension=dim)


def create_diffeomorphism(source_dim: int = 4,
                         target_dim: int = 4) -> Diffeomorphism:
    """创建微分同胚对象"""
    return Diffeomorphism(source_dim=source_dim, target_dim=target_dim)
