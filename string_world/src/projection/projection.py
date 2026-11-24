"""
投影算子模块 - Projection Operator Module

实现投影变换相关的核心算子：
- 投影算子 (Projection Operator)
- 嵌入映射 (Embedding Map)
- 投影几何 (Projection Geometry)

数学基础:
    设嵌入 φ: Σ → M 将 p 维流形Σ嵌入到 n 维流形 M 中
    
    切向投影算子:
        P^μ_ν = ∂_a X^μ g^ab ∂_b X_ν
    
    法向投影算子:
        N^μ_ν = δ^μ_ν - P^μ_ν
    
    推前映射 (Pushforward):
        φ_*: TΣ → TM
        (φ_* V)^μ = ∂_a X^μ V^a
    
    拉回映射 (Pullback):
        φ^*: T*M → T*Σ
        (φ^* ω)_a = ∂_a X^μ ω_μ
"""

import numpy as np
from numpy.typing import NDArray
from typing import Optional, Callable, Tuple, Dict, Any
from dataclasses import dataclass, field


@dataclass
class ProjectionOperator:
    """
    投影算子类
    
    用于将目标流形的张量投影到子流形的切空间或法空间
    """
    
    worldsheet_dim: int = 4
    target_dim: int = 10
    
    tangential_projector: Optional[NDArray] = None
    normal_projector: Optional[NDArray] = None
    
    def compute_tangential_projector(
        self,
        tangent_vectors: NDArray,
        induced_metric_inv: NDArray
    ) -> NDArray:
        """
        计算切向投影算子
        
        P^μ_ν = ∂_a X^μ g^ab ∂_b X_ν
             = ∂_a X^μ g^ab G_νρ ∂_b X^ρ
        
        参数:
            tangent_vectors: 切向量 ∂_a X^μ (target_dim × worldsheet_dim)
            induced_metric_inv: 诱导度规的逆 g^ab
            
        返回:
            切向投影算子 (target_dim × target_dim)
        """
        target_dim = self.target_dim
        p = self.worldsheet_dim
        
        P = np.zeros((target_dim, target_dim))
        
        for mu in range(target_dim):
            for nu in range(target_dim):
                for a in range(p):
                    for b in range(p):
                        P[mu, nu] += (tangent_vectors[mu, a] * 
                                     induced_metric_inv[a, b] * 
                                     tangent_vectors[nu, b])
        
        self.tangential_projector = P
        return P
    
    def compute_normal_projector(
        self,
        tangential_projector: Optional[NDArray] = None
    ) -> NDArray:
        """
        计算法向投影算子
        
        N^μ_ν = δ^μ_ν - P^μ_ν
        
        参数:
            tangential_projector: 切向投影算子
            
        返回:
            法向投影算子
        """
        P = tangential_projector if tangential_projector is not None else self.tangential_projector
        
        if P is None:
            raise ValueError("未提供切向投影算子")
        
        target_dim = P.shape[0]
        
        N = np.eye(target_dim) - P
        
        self.normal_projector = N
        return N
    
    def project_tensor_tangential(
        self,
        tensor: NDArray,
        projector: Optional[NDArray] = None
    ) -> NDArray:
        """
        将张量投影到切空间
        
        参数:
            tensor: 待投影的张量 (target_dim, target_dim)
            projector: 投影算子 (默认为切向投影)
            
        返回:
            投影后的张量
        """
        P = projector if projector is not None else self.tangential_projector
        
        if P is None:
            raise ValueError("未提供投影算子")
        
        if tensor.ndim == 1:
            return P @ tensor
        elif tensor.ndim == 2:
            return P @ tensor @ P.T
        else:
            raise ValueError(f"不支持的张量阶数：{tensor.ndim}")
    
    def project_tensor_normal(
        self,
        tensor: NDArray,
        projector: Optional[NDArray] = None
    ) -> NDArray:
        """
        将张量投影到法空间
        
        参数:
            tensor: 待投影的张量
            projector: 投影算子 (默认为法向投影)
            
        返回:
            投影后的张量
        """
        if projector is None:
            if self.normal_projector is None:
                P = self.tangential_projector
                if P is None:
                    raise ValueError("未提供投影算子")
                projector = np.eye(self.target_dim) - P
            else:
                projector = self.normal_projector
        
        if tensor.ndim == 1:
            return projector @ tensor
        elif tensor.ndim == 2:
            return projector @ tensor @ projector.T
        else:
            raise ValueError(f"不支持的张量阶数：{tensor.ndim}")
    
    def verify_projector(self, projector: NDArray, tolerance: float = 1e-8) -> bool:
        """
        验证投影算子的幂等性：P² = P
        
        参数:
            projector: 投影算子
            tolerance: 验证容差
            
        返回:
            是否满足幂等性
        """
        P_squared = projector @ projector
        return np.max(np.abs(P_squared - projector)) < tolerance
    
    def compute_projector_trace(
        self,
        projector: Optional[NDArray] = None
    ) -> float:
        """
        计算投影算子的迹
        
        Tr(P) = p (子流形维度)
        Tr(N) = n - p (法空间维度)
        
        参数:
            projector: 投影算子
            
        返回:
            投影算子的迹
        """
        P = projector if projector is not None else self.tangential_projector
        
        if P is None:
            raise ValueError("未提供投影算子")
        
        return np.trace(P)


@dataclass
class EmbeddingMap:
    """
    嵌入映射类
    
    描述从子流形到目标流形的嵌入
    
    关键映射:
        - 推前 (Pushforward): φ_*: TΣ → TM
        - 拉回 (Pullback): φ^*: T*M → T*Σ
        - 拉回度规：φ^* G = g
    """
    
    source_dim: int = 4
    target_dim: int = 10
    
    embedding_func: Optional[Callable] = None
    differential: Optional[NDArray] = None
    
    def compute_differential(
        self,
        embedding_func: Callable,
        coords: NDArray,
        epsilon: float = 1e-8
    ) -> NDArray:
        """
        计算嵌入映射的微分 (推前映射的矩阵表示)
        
        (φ_*)^μ_a = ∂X^μ/∂ξ^a
        
        参数:
            embedding_func: 嵌入函数 X: Σ → M
            coords: 源流形坐标点
            epsilon: 数值微分步长
            
        返回:
            微分矩阵 (target_dim × source_dim)
        """
        target_dim = self.target_dim
        source_dim = self.source_dim
        
        dphi = np.zeros((target_dim, source_dim))
        
        for a in range(source_dim):
            e_a = np.zeros(source_dim)
            e_a[a] = 1.0
            
            X_plus = embedding_func(coords + epsilon * e_a)
            X_minus = embedding_func(coords - epsilon * e_a)
            
            dphi[:, a] = (X_plus - X_minus) / (2 * epsilon)
        
        self.differential = dphi
        return dphi
    
    def pushforward_vector(
        self,
        vector: NDArray,
        differential: Optional[NDArray] = None
    ) -> NDArray:
        """
        推前矢量场
        
        (φ_* V)^μ = (φ_*)^μ_a V^a
        
        参数:
            vector: 源流形上的矢量 (source_dim,)
            differential: 微分矩阵
            
        返回:
            目标流形上的矢量 (target_dim,)
        """
        dphi = differential if differential is not None else self.differential
        
        if dphi is None:
            raise ValueError("未提供微分矩阵")
        
        return dphi @ vector
    
    def pushforward_tensor(
        self,
        tensor: NDArray,
        differential: Optional[NDArray] = None
    ) -> NDArray:
        """
        推前二阶逆变张量
        
        (φ_* T)^μν = (φ_*)^μ_a (φ_*)^ν_b T^ab
        
        参数:
            tensor: 源流形上的二阶逆变张量
            differential: 微分矩阵
            
        返回:
            目标流形上的二阶逆变张量
        """
        dphi = differential if differential is not None else self.differential
        
        if dphi is None:
            raise ValueError("未提供微分矩阵")
        
        return dphi @ tensor @ dphi.T
    
    def pullback_covector(
        self,
        covector: NDArray,
        differential: Optional[NDArray] = None
    ) -> NDArray:
        """
        拉回余矢量
        
        (φ^* ω)_a = (φ_*)^μ_a ω_μ
        
        参数:
            covector: 目标流形上的余矢量 (target_dim,)
            differential: 微分矩阵
            
        返回:
            源流形上的余矢量 (source_dim,)
        """
        dphi = differential if differential is not None else self.differential
        
        if dphi is None:
            raise ValueError("未提供微分矩阵")
        
        return dphi.T @ covector
    
    def pullback_metric(
        self,
        target_metric: NDArray,
        differential: Optional[NDArray] = None
    ) -> NDArray:
        """
        拉回度规
        
        g_ab = (φ_*)^μ_a (φ_*)^ν_b G_μν
        
        参数:
            target_metric: 目标流形度规
            differential: 微分矩阵
            
        返回:
            诱导度规
        """
        dphi = differential if differential is not None else self.differential
        
        if dphi is None:
            raise ValueError("未提供微分矩阵")
        
        g_ab = dphi.T @ target_metric @ dphi
        
        return g_ab
    
    def pullback_tensor(
        self,
        tensor: NDArray,
        differential: Optional[NDArray] = None
    ) -> NDArray:
        """
        拉回二阶协变张量
        
        (φ^* T)_ab = (φ_*)^μ_a (φ_*)^ν_b T_μν
        
        参数:
            tensor: 目标流形上的二阶协变张量
            differential: 微分矩阵
            
        返回:
            源流形上的二阶协变张量
        """
        dphi = differential if differential is not None else self.differential
        
        if dphi is None:
            raise ValueError("未提供微分矩阵")
        
        return dphi.T @ tensor @ dphi


@dataclass
class ProjectionGeometry:
    """
    投影几何类
    
    描述投影变换的几何性质
    
    包括:
        - 诱导联络
        - 法联络
        - Weingarten 映射
        - 形状算子
    """
    
    worldsheet_dim: int = 4
    target_dim: int = 10
    
    induced_connection: Optional[NDArray] = None
    normal_connection: Optional[NDArray] = None
    shape_operator: Optional[NDArray] = None
    
    def compute_induced_connection(
        self,
        induced_metric: NDArray,
        coords: NDArray,
        epsilon: float = 1e-5
    ) -> NDArray:
        """
        计算诱导联络 (Levi-Civita 联络)
        
        Γ^a_bc = (1/2) g^ad (∂_b g_dc + ∂_c g_db - ∂_d g_bc)
        
        参数:
            induced_metric: 诱导度规
            coords: 坐标点
            epsilon: 数值微分步长
            
        返回:
            Christoffel 符号 (p, p, p)
        """
        p = induced_metric.shape[0]
        Gamma = np.zeros((p, p, p))
        
        g_inv = np.linalg.inv(induced_metric)
        
        for a in range(p):
            for b in range(p):
                for c in range(p):
                    sum_val = 0.0
                    
                    for d in range(p):
                        partial_bc = self._partial_derivative(
                            induced_metric, coords, b, c, epsilon
                        )
                        partial_cb = self._partial_derivative(
                            induced_metric, coords, c, b, epsilon
                        )
                        partial_da = self._partial_derivative(
                            induced_metric, coords, d, a, epsilon
                        )
                        
                        sum_val += g_inv[a, d] * (
                            partial_bc + partial_cb - partial_da
                        )
                    
                    Gamma[a, b, c] = 0.5 * sum_val
        
        self.induced_connection = Gamma
        return Gamma
    
    def _partial_derivative(
        self,
        metric: NDArray,
        coords: NDArray,
        index1: int,
        index2: int,
        epsilon: float
    ) -> float:
        """数值计算度规的偏导数"""
        coords_plus = coords.copy()
        coords_minus = coords.copy()
        
        coords_plus[index1] += epsilon
        coords_minus[index1] -= epsilon
        
        return (metric[index1, index2] - metric[index1, index2]) / (2 * epsilon)
    
    def compute_weingarten_map(
        self,
        second_fundamental_form: NDArray,
        normal_vector: NDArray,
        induced_metric_inv: NDArray
    ) -> NDArray:
        """
        计算 Weingarten 映射 (形状算子)
        
        W^a_b = g^ac K_cb
        
        其中 K_ab 是沿法向量 n 的外蕴曲率
        
        参数:
            second_fundamental_form: 第二基本形式 K_ab^μ
            normal_vector: 法向量 n^μ
            induced_metric_inv: 诱导度规的逆
            
        返回:
            Weingarten 映射 (p, p)
        """
        target_dim = second_fundamental_form.shape[0]
        p = second_fundamental_form.shape[1]
        
        K_ab = np.zeros((p, p))
        
        n_lowered = np.zeros(target_dim)
        for mu in range(target_dim):
            for nu in range(target_dim):
                n_lowered[mu] += normal_vector[nu]
        
        for a in range(p):
            for b in range(p):
                for mu in range(target_dim):
                    K_ab[a, b] += n_lowered[mu] * second_fundamental_form[mu, a, b]
        
        W = induced_metric_inv @ K_ab
        
        self.shape_operator = W
        return W
    
    def compute_mean_curvature_vector(
        self,
        second_fundamental_form: NDArray,
        induced_metric_inv: NDArray
    ) -> NDArray:
        """
        计算平均曲率矢量
        
        H^μ = g^ab K_ab^μ
        
        参数:
            second_fundamental_form: 第二基本形式 K_ab^μ
            induced_metric_inv: 诱导度规的逆
            
        返回:
            平均曲率矢量 (target_dim,)
        """
        target_dim = second_fundamental_form.shape[0]
        p = second_fundamental_form.shape[1]
        
        H = np.zeros(target_dim)
        
        for mu in range(target_dim):
            for a in range(p):
                for b in range(p):
                    H[mu] += induced_metric_inv[a, b] * second_fundamental_form[mu, a, b]
        
        return H
    
    def is_totally_geodesic(
        self,
        second_fundamental_form: NDArray,
        tolerance: float = 1e-8
    ) -> bool:
        """
        检查是否为全测地嵌入
        
        全测地嵌入满足 K_ab^μ = 0
        
        参数:
            second_fundamental_form: 第二基本形式
            tolerance: 验证容差
            
        返回:
            是否为全测地嵌入
        """
        return np.max(np.abs(second_fundamental_form)) < tolerance
    
    def is_totally_umbilic(
        self,
        second_fundamental_form: NDArray,
        induced_metric: NDArray,
        tolerance: float = 1e-8
    ) -> bool:
        """
        检查是否为全脐嵌入
        
        全脐嵌入满足 K_ab^μ = λ g_ab n^μ
        
        参数:
            second_fundamental_form: 第二基本形式
            induced_metric: 诱导度规
            tolerance: 验证容差
            
        返回:
            是否为全脐嵌入
        """
        target_dim = second_fundamental_form.shape[0]
        p = second_fundamental_form.shape[1]
        
        for mu in range(target_dim):
            K_mu = second_fundamental_form[mu, :, :]
            
            trace_K = np.trace(np.linalg.inv(induced_metric) @ K_mu)
            lambda_mu = trace_K / p
            
            expected = lambda_mu * induced_metric
            
            if np.max(np.abs(K_mu - expected)) > tolerance:
                return False
        
        return True
    
    def compute_gauss_curvature(
        self,
        riemann_tensor: NDArray,
        induced_metric: NDArray
    ) -> float:
        """
        计算 Gauss 曲率 (2 维情形)
        
        K = R_1212 / det(g)
        
        参数:
            riemann_tensor: Riemann 曲率张量
            induced_metric: 诱导度规
            
        返回:
            Gauss 曲率
        """
        if induced_metric.shape[0] != 2:
            raise ValueError("Gauss 曲率仅对 2 维曲面定义")
        
        R_1212 = riemann_tensor[0, 1, 0, 1]
        det_g = np.linalg.det(induced_metric)
        
        return R_1212 / det_g
