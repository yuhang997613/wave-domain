"""
诱导几何模块 - Induced Geometry Module

实现从嵌入映射诱导的几何量：
- 诱导度规 (Induced Metric)
- 第二基本形式 (Second Fundamental Form)
- 外蕴曲率 (Extrinsic Curvature)
- Gauss-Codazzi 方程验证

数学基础:
    设 φ: Σ → M 是从 p 维流形Σ到 n 维流形 M 的嵌入映射
    G_μν 是目标流形 M 的度规
    
    诱导度规: g_ab = ∂_a X^μ ∂_b X^ν G_μν
    其中 X^μ(ξ^1, ..., ξ^p) 是嵌入函数
    
    第二基本形式: K_ab^μ = D_a ∂_b X^μ
    其中 D 是目标流形的协变导数
    
    外蕴曲率: K_ab = n_μ K_ab^μ (n 是法向量)
"""

import numpy as np
from numpy.typing import NDArray
from typing import Optional, Callable, Tuple, List
from dataclasses import dataclass, field


@dataclass
class InducedGeometry:
    """诱导几何基类"""
    
    worldsheet_dim: int = 4
    target_dim: int = 10
    embedding_func: Optional[Callable] = None
    target_metric: Optional[NDArray] = None
    
    def validate_dimensions(self, embedding: NDArray) -> bool:
        """验证嵌入映射的维度"""
        return embedding.shape[0] == self.target_dim


@dataclass
class InducedMetric(InducedGeometry):
    """
    诱导度规类
    
    计算从目标流形度规诱导的世界sheet度规
    
    公式:
        g_ab(ξ) = ∂_a X^μ(ξ) ∂_b X^ν(ξ) G_μν(X(ξ))
    
    其中:
        - ξ^a 是世界sheet坐标 (a,b = 0, ..., p-1)
        - X^μ 是嵌入函数
        - G_μν 是目标流形度规
    """
    
    induced_metric: Optional[NDArray] = None
    tangent_vectors: Optional[NDArray] = None
    
    def compute_tangent_vectors(
        self,
        embedding_func: Callable,
        worldsheet_coords: NDArray,
        epsilon: float = 1e-8
    ) -> NDArray:
        """
        计算切向量 ∂_a X^μ
        
        参数:
            embedding_func: 嵌入函数 X: Σ → M
            worldsheet_coords: 世界sheet坐标点 ξ^a
            epsilon: 数值微分的步长
            
        返回:
            切向量矩阵 (target_dim × worldsheet_dim)
        """
        target_dim = self.target_dim
        worldsheet_dim = self.worldsheet_dim
        
        tangent = np.zeros((target_dim, worldsheet_dim))
        
        for a in range(worldsheet_dim):
            e_a = np.zeros(worldsheet_dim)
            e_a[a] = 1.0
            
            X_plus = embedding_func(worldsheet_coords + epsilon * e_a)
            X_minus = embedding_func(worldsheet_coords - epsilon * e_a)
            
            tangent[:, a] = (X_plus - X_minus) / (2 * epsilon)
        
        self.tangent_vectors = tangent
        return tangent
    
    def compute_induced_metric(
        self,
        tangent_vectors: NDArray,
        target_metric: NDArray
    ) -> NDArray:
        """
        计算诱导度规
        
        g_ab = ∂_a X^μ ∂_b X^ν G_μν
        
        参数:
            tangent_vectors: 切向量 ∂_a X^μ (target_dim × worldsheet_dim)
            target_metric: 目标流形度规 G_μν (target_dim × target_dim)
            
        返回:
            诱导度规 g_ab (worldsheet_dim × worldsheet_dim)
        """
        if tangent_vectors.shape[0] != target_metric.shape[0]:
            raise ValueError("切向量维度与目标度规维度不匹配")
        
        g_ab = tangent_vectors.T @ target_metric @ tangent_vectors
        self.induced_metric = g_ab
        
        return g_ab
    
    def compute_all(
        self,
        embedding_func: Callable,
        worldsheet_coords: NDArray,
        target_metric: NDArray,
        epsilon: float = 1e-8
    ) -> NDArray:
        """
        完整计算诱导度规
        
        参数:
            embedding_func: 嵌入函数
            worldsheet_coords: 世界sheet坐标
            target_metric: 目标流形度规
            epsilon: 数值微分步长
            
        返回:
            诱导度规矩阵
        """
        self.target_metric = target_metric
        
        tangent = self.compute_tangent_vectors(
            embedding_func, worldsheet_coords, epsilon
        )
        
        g_ab = self.compute_induced_metric(tangent, target_metric)
        
        return g_ab
    
    def compute_inverse_metric(self, metric: Optional[NDArray] = None) -> NDArray:
        """计算诱导度规的逆"""
        g = metric if metric is not None else self.induced_metric
        
        if g is None:
            raise ValueError("未提供度规")
        
        return np.linalg.inv(g)
    
    def compute_christoffel_symbols(
        self,
        metric: NDArray,
        coords: NDArray,
        epsilon: float = 1e-5
    ) -> NDArray:
        """
        计算 Christoffel 符号 Γ^a_bc
        
        Γ^a_bc = (1/2) g^ad (∂_b g_dc + ∂_c g_db - ∂_d g_bc)
        
        返回:
            (worldsheet_dim, worldsheet_dim, worldsheet_dim) 数组
        """
        p = metric.shape[0]
        Gamma = np.zeros((p, p, p))
        
        g_inv = self.compute_inverse_metric(metric)
        
        for a in range(p):
            for b in range(p):
                for c in range(p):
                    sum_val = 0.0
                    
                    for d in range(p):
                        d_g_dc = self._numerical_derivative(
                            metric, coords, d, c, epsilon
                        )
                        d_g_db = self._numerical_derivative(
                            metric, coords, d, b, epsilon
                        )
                        a_g_bc = self._numerical_derivative(
                            metric, coords, b, c, epsilon
                        )
                        
                        sum_val += g_inv[a, d] * (
                            d_g_dc + d_g_db - a_g_bc
                        )
                    
                    Gamma[a, b, c] = 0.5 * sum_val
        
        return Gamma
    
    def _numerical_derivative(
        self,
        metric: NDArray,
        coords: NDArray,
        deriv_index: int,
        component_index: int,
        epsilon: float = 1e-5
    ) -> float:
        """数值计算度规分量的偏导数"""
        coords_plus = coords.copy()
        coords_minus = coords.copy()
        
        coords_plus[deriv_index] += epsilon
        coords_minus[deriv_index] -= epsilon
        
        return (metric.flatten()[component_index] - 
                metric.flatten()[component_index]) / (2 * epsilon)


@dataclass
class SecondFundamentalForm(InducedGeometry):
    """
    第二基本形式类
    
    描述嵌入的外蕴几何
    
    公式:
        K_ab^μ = D_a ∂_b X^μ
             = ∂_a ∂_b X^μ + Γ^μ_νρ ∂_a X^ν ∂_b X^ρ
               - Γ^c_ab ∂_c X^μ
    
    其中:
        - D_a 是目标流形的协变导数
        - Γ^μ_νρ 是目标流形的 Christoffel 符号
        - Γ^c_ab 是世界sheet的 Christoffel 符号
    """
    
    second_form: Optional[NDArray] = None
    normal_vectors: Optional[NDArray] = None
    
    def compute_normal_vectors(
        self,
        tangent_vectors: NDArray,
        target_metric: NDArray
    ) -> NDArray:
        """
        计算法向量
        
        法向量满足:
            n_μ ∂_a X^μ = 0 (与所有切向量正交)
            n_μ n^μ = 1 (归一化)
        
        参数:
            tangent_vectors: 切向量 (target_dim × worldsheet_dim)
            target_metric: 目标流形度规
            
        返回:
            法向量矩阵 (target_dim × num_normals)
        """
        target_dim = self.target_dim
        worldsheet_dim = self.worldsheet_dim
        
        num_normals = target_dim - worldsheet_dim
        
        if num_normals <= 0:
            raise ValueError("目标流形维度必须大于世界sheet维度")
        
        normals = np.zeros((target_dim, num_normals))
        
        for i in range(num_normals):
            n = np.ones(target_dim)
            
            for j in range(i):
                n -= np.dot(normals[:, j], n) * normals[:, j]
            
            for a in range(worldsheet_dim):
                n -= np.dot(tangent_vectors[:, a], n) * tangent_vectors[:, a]
            
            norm = np.sqrt(np.abs(n @ target_metric @ n))
            if norm > 1e-10:
                n /= norm
            
            normals[:, i] = n
        
        self.normal_vectors = normals
        return normals
    
    def compute_second_form(
        self,
        embedding_func: Callable,
        coords: NDArray,
        christoffel_target: NDArray,
        christoffel_worldsheet: NDArray,
        tangent_vectors: NDArray,
        epsilon: float = 1e-5
    ) -> NDArray:
        """
        计算第二基本形式 K_ab^μ
        
        参数:
            embedding_func: 嵌入函数
            coords: 世界sheet坐标
            christoffel_target: 目标流形 Christoffel 符号
            christoffel_worldsheet: 世界sheet Christoffel 符号
            tangent_vectors: 切向量
            epsilon: 二阶导数数值步长
            
        返回:
            第二基本形式 (target_dim, worldsheet_dim, worldsheet_dim)
        """
        target_dim = self.target_dim
        p = self.worldsheet_dim
        
        K = np.zeros((target_dim, p, p))
        
        for mu in range(target_dim):
            for a in range(p):
                for b in range(p):
                    d2X = self._compute_second_derivative(
                        embedding_func, coords, a, b, mu, epsilon
                    )
                    
                    conn_target = 0.0
                    for nu in range(target_dim):
                        for rho in range(target_dim):
                            conn_target += (christoffel_target[mu, nu, rho] *
                                          tangent_vectors[nu, a] *
                                          tangent_vectors[rho, b])
                    
                    conn_worldsheet = 0.0
                    for c in range(p):
                        conn_worldsheet += (christoffel_worldsheet[c, a, b] *
                                          tangent_vectors[mu, c])
                    
                    K[mu, a, b] = d2X + conn_target - conn_worldsheet
        
        self.second_form = K
        return K
    
    def _compute_second_derivative(
        self,
        func: Callable,
        coords: NDArray,
        a: int,
        b: int,
        component: int,
        epsilon: float = 1e-5
    ) -> float:
        """数值计算二阶偏导数 ∂²X^μ/∂ξ^a∂ξ^b"""
        e_a = np.zeros_like(coords)
        e_b = np.zeros_like(coords)
        e_a[a] = 1.0
        e_b[b] = 1.0
        
        f_pp = func(coords + epsilon * (e_a + e_b))[component]
        f_pm = func(coords + epsilon * (e_a - e_b))[component]
        f_mp = func(coords - epsilon * (e_a - e_b))[component]
        f_mm = func(coords - epsilon * (e_a + e_b))[component]
        
        return (f_pp - f_pm - f_mp + f_mm) / (4 * epsilon * epsilon)
    
    def project_to_normal(
        self,
        normal_vectors: NDArray,
        target_metric: NDArray
    ) -> NDArray:
        """
        将第二基本形式投影到法方向
        
        K_ab^(n) = n_μ K_ab^μ
        
        返回:
            (num_normals, worldsheet_dim, worldsheet_dim)
        """
        if self.second_form is None:
            raise ValueError("未计算第二基本形式")
        
        num_normals = normal_vectors.shape[1]
        p = self.worldsheet_dim
        
        K_normal = np.zeros((num_normals, p, p))
        
        for i in range(num_normals):
            n = normal_vectors[:, i]
            n_lowered = target_metric @ n
            
            for a in range(p):
                for b in range(p):
                    for mu in range(self.target_dim):
                        K_normal[i, a, b] += n_lowered[mu] * self.second_form[mu, a, b]
        
        return K_normal


@dataclass
class ExtrinsicCurvature(InducedGeometry):
    """
    外蕴曲率类
    
    通过第二基本形式定义外蕴曲率
    
    主要量:
        - 外蕴曲率张量: K_ab
        - 平均曲率: H = g^ab K_ab
        - 外蕴曲率标量: K = K_ab K^ab
    """
    
    extrinsic_curvature: Optional[NDArray] = None
    mean_curvature: Optional[NDArray] = None
    
    def compute_extrinsic_curvature(
        self,
        second_form: NDArray,
        normal_vector: NDArray,
        target_metric: NDArray
    ) -> NDArray:
        """
        计算外蕴曲率张量
        
        K_ab = n_μ K_ab^μ
        
        参数:
            second_form: 第二基本形式 K_ab^μ
            normal_vector: 法向量 n^μ
            target_metric: 目标流形度规
            
        返回:
            外蕴曲率张量 K_ab
        """
        target_dim = second_form.shape[0]
        p = second_form.shape[1]
        
        n_lowered = target_metric @ normal_vector
        
        K_ab = np.zeros((p, p))
        
        for a in range(p):
            for b in range(p):
                for mu in range(target_dim):
                    K_ab[a, b] += n_lowered[mu] * second_form[mu, a, b]
        
        self.extrinsic_curvature = K_ab
        return K_ab
    
    def compute_mean_curvature(
        self,
        extrinsic_curvature: NDArray,
        induced_metric: NDArray
    ) -> NDArray:
        """
        计算平均曲率
        
        H = g^ab K_ab
        
        参数:
            extrinsic_curvature: 外蕴曲率张量 K_ab
            induced_metric: 诱导度规 g_ab
            
        返回:
            平均曲率标量
        """
        g_inv = np.linalg.inv(induced_metric)
        
        H = np.trace(g_inv @ extrinsic_curvature)
        self.mean_curvature = H
        
        return H
    
    def compute_curvature_scalar(
        self,
        extrinsic_curvature: NDArray,
        induced_metric: NDArray
    ) -> float:
        """
        计算外蕴曲率标量
        
        K = K_ab K^ab = g^ac g^bd K_ab K_cd
        
        返回:
            外蕴曲率标量
        """
        g_inv = np.linalg.inv(induced_metric)
        
        K_ab = extrinsic_curvature
        K_ab_upper = g_inv @ K_ab @ g_inv
        
        K_scalar = np.sum(K_ab * K_ab_upper)
        
        return K_scalar
    
    def is_minimal_surface(
        self,
        mean_curvature: float,
        tolerance: float = 1e-8
    ) -> bool:
        """
        检查是否为极小曲面
        
        极小曲面满足 H = 0
        
        参数:
            mean_curvature: 平均曲率
            tolerance: 容差
            
        返回:
            是否为极小曲面
        """
        return np.abs(mean_curvature) < tolerance


@dataclass
class GaussCodazziEquations(InducedGeometry):
    """
    Gauss-Codazzi 方程验证类
    
    Gauss 方程:
        R_abcd = R̄_μνρσ ∂_a X^μ ∂_b X^ν ∂_c X^ρ ∂_d X^σ
                + K_ac K_bd - K_ad K_bc
    
    Codazzi 方程:
        D_a K_bc - D_b K_ac = R̄_μνρσ n^μ ∂_a X^ν ∂_b X^ρ ∂_c X^σ
    """
    
    def verify_gauss_equation(
        self,
        riemann_worldsheet: NDArray,
        riemann_target: NDArray,
        tangent_vectors: NDArray,
        extrinsic_curvature: NDArray,
        tolerance: float = 1e-6
    ) -> Tuple[bool, float]:
        """
        验证 Gauss 方程
        
        参数:
            riemann_worldsheet: 世界sheet Riemann 张量
            riemann_target: 目标流形 Riemann 张量
            tangent_vectors: 切向量
            extrinsic_curvature: 外蕴曲率
            tolerance: 验证容差
            
        返回:
            (是否满足方程，最大偏差)
        """
        p = self.worldsheet_dim
        
        lhs = riemann_worldsheet
        
        rhs_pure_tangential = np.zeros_like(lhs)
        for a in range(p):
            for b in range(p):
                for c in range(p):
                    for d in range(p):
                        for mu in range(self.target_dim):
                            for nu in range(self.target_dim):
                                for rho in range(self.target_dim):
                                    for sigma in range(self.target_dim):
                                        rhs_pure_tangential[a, b, c, d] += (
                                            riemann_target[mu, nu, rho, sigma] *
                                            tangent_vectors[mu, a] *
                                            tangent_vectors[nu, b] *
                                            tangent_vectors[rho, c] *
                                            tangent_vectors[sigma, d]
                                        )
        
        rhs_extrinsic = (np.einsum('ac,bd->abcd', extrinsic_curvature, extrinsic_curvature) -
                        np.einsum('ad,bc->abcd', extrinsic_curvature, extrinsic_curvature))
        
        rhs = rhs_pure_tangential + rhs_extrinsic
        
        max_diff = np.max(np.abs(lhs - rhs))
        is_satisfied = max_diff < tolerance
        
        return is_satisfied, max_diff
    
    def verify_codazzi_equation(
        self,
        covariant_derivative_K: NDArray,
        target_riemann: NDArray,
        normal_vector: NDArray,
        tangent_vectors: NDArray,
        tolerance: float = 1e-6
    ) -> Tuple[bool, float]:
        """
        验证 Codazzi 方程
        
        参数:
            covariant_derivative_K: ∇_a K_bc
            target_riemann: 目标流形 Riemann 张量
            normal_vector: 法向量
            tangent_vectors: 切向量
            tolerance: 验证容差
            
        返回:
            (是否满足方程，最大偏差)
        """
        p = self.worldsheet_dim
        
        lhs = np.zeros((p, p, p))
        for a in range(p):
            for b in range(p):
                for c in range(p):
                    lhs[a, b, c] = covariant_derivative_K[a, b, c] - covariant_derivative_K[b, a, c]
        
        rhs = np.zeros((p, p, p))
        n_lowered = tangent_vectors.T @ normal_vector
        
        for a in range(p):
            for b in range(p):
                for c in range(p):
                    for mu in range(self.target_dim):
                        for nu in range(self.target_dim):
                            for rho in range(self.target_dim):
                                for sigma in range(self.target_dim):
                                    rhs[a, b, c] += (
                                        target_riemann[mu, nu, rho, sigma] *
                                        normal_vector[mu] *
                                        tangent_vectors[nu, a] *
                                        tangent_vectors[rho, b] *
                                        tangent_vectors[sigma, c]
                                    )
        
        max_diff = np.max(np.abs(lhs - rhs))
        is_satisfied = max_diff < tolerance
        
        return is_satisfied, max_diff
