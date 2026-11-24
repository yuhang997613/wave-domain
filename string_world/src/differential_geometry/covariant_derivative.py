"""
协变导数与李导数模块
实现张量的协变微分运算

包含：
- 协变导数 ∇_μ
- 李导数 £_X
- 平行移动
"""

import numpy as np
from typing import Union, List, Tuple, Callable
import sympy as sp
from .tensors import MetricTensor, ChristoffelSymbols


def covariant_derivative(tensor, indices: Tuple[int, ...], 
                        covariant_indices: List[int],
                        christoffel: ChristoffelSymbols,
                        coordinates: List[sp.Symbol]) -> np.ndarray:
    """
    计算张量的协变导数
    
    ∇_μ T^{ν1...νp}_{ρ1...ρq} = ∂_μ T^{ν1...νp}_{ρ1...ρq}
        + Σ_i Γ^{νi}_{μλ} T^{...λ...}_{...}
        - Σ_j Γ^{λ}_{μρj} T^{...}_{...λ...}
    
    参数:
        tensor: 张量分量 (numpy 数组或 sympy 表达式)
        indices: 张量指标的元组
        covariant_indices: 协变指标列表
        christoffel: Christoffel 符号对象
        coordinates: 坐标变量
    
    返回:
        协变导数 ∇_μ T
    """
    dim = len(coordinates)
    tensor_rank = len(indices)
    
    # 创建结果数组 (增加一个协变指标 μ)
    result_shape = tuple([dim] * (tensor_rank + 1))
    result = np.zeros(result_shape, dtype=object)
    
    # 对每个 μ 计算
    for mu in range(dim):
        # 1. 普通偏导数
        for idx in np.ndindex(*([dim] * tensor_rank)):
            tensor_comp = tensor[idx]
            
            # ∂_μ T
            if isinstance(tensor_comp, sp.Expr):
                partial = tensor_comp.diff(coordinates[mu])
            else:
                partial = 0
            
            result[(mu,) + idx] = partial
            
            # 2. 对每个逆变指标加 Γ 项
            for i, nu in enumerate(idx):
                for lam in range(dim):
                    # Γ^{νi}_{μλ} T^{...λ...}
                    gamma = christoffel[nu, mu, lam]
                    
                    # 构造替换后的指标
                    new_idx = list(idx)
                    new_idx[i] = lam
                    new_idx = tuple(new_idx)
                    
                    tensor_with_lam = tensor[new_idx]
                    
                    result[(mu,) + idx] += gamma * tensor_with_lam
            
            # 3. 对每个协变指标减 Γ 项
            for i, rho in enumerate(covariant_indices):
                for lam in range(dim):
                    # -Γ^{λ}_{μρj} T^{...}_{...λ...}
                    gamma = christoffel[lam, mu, rho]
                    
                    # 这里需要更复杂的指标处理
                    # 简化：假设只有 1 个协变指标
                    if i == 0:
                        new_idx = list(idx)
                        # 在位置 i 插入 λ
                        new_idx.insert(i + 1, lam)
                        new_idx = tuple(new_idx)
                        
                        result[(mu,) + idx] -= gamma * tensor_with_lam
    
    return result


def lie_derivative(tensor, vector_field: np.ndarray,
                   coordinates: List[sp.Symbol],
                   tensor_type: str = 'scalar') -> np.ndarray:
    """
    计算张量的李导数
    
    £_X T 表示沿向量场 X 方向的李导数
    
    参数:
        tensor: 张量分量
        vector_field: 向量场 X^μ
        coordinates: 坐标变量
        tensor_type: 张量类型 ('scalar', 'vector', 'covector', 'tensor')
    
    返回:
        李导数 £_X T
    """
    dim = len(coordinates)
    
    if tensor_type == 'scalar':
        # £_X f = X^μ ∂_μ f
        result = 0
        for mu in range(dim):
            if isinstance(tensor, sp.Expr):
                result += vector_field[mu] * tensor.diff(coordinates[mu])
        return result
    
    elif tensor_type == 'vector':
        # £_X V^μ = X^ν ∂_ν V^μ - V^ν ∂_ν X^μ
        result = np.zeros(dim, dtype=object)
        
        for mu in range(dim):
            # X^ν ∂_ν V^μ
            for nu in range(dim):
                if isinstance(tensor[mu], sp.Expr):
                    result[mu] += vector_field[nu] * tensor[mu].diff(coordinates[nu])
                
                # -V^ν ∂_ν X^μ
                if isinstance(vector_field[mu], sp.Expr):
                    result[mu] -= tensor[nu] * vector_field[mu].diff(coordinates[nu])
        
        return result
    
    elif tensor_type == 'covector':
        # £_X ω_μ = X^ν ∂_ν ω_μ + ω_ν ∂_μ X^ν
        result = np.zeros(dim, dtype=object)
        
        for mu in range(dim):
            # X^ν ∂_ν ω_μ
            for nu in range(dim):
                if isinstance(tensor[mu], sp.Expr):
                    result[mu] += vector_field[nu] * tensor[mu].diff(coordinates[nu])
                
                # ω_ν ∂_μ X^ν
                if isinstance(vector_field[nu], sp.Expr):
                    result[mu] += tensor[nu] * vector_field[nu].diff(coordinates[mu])
        
        return result
    
    else:
        raise NotImplementedError(f"李导数对 {tensor_type} 类型尚未实现")


def parallel_transport(geodesic: Callable, 
                      initial_vector: np.ndarray,
                      christoffel: ChristoffelSymbols,
                      t_range: Tuple[float, float, float],
                      coordinates: List[sp.Symbol]) -> np.ndarray:
    """
    计算沿测地线的平行移动
    
    D V^μ/dt = dV^μ/dt + Γ^μ_{νρ} (dx^ν/dt) V^ρ = 0
    
    参数:
        geodesic: 测地线参数化 x^μ(t)
        initial_vector: 初始向量 V^μ(0)
        christoffel: Christoffel 符号
        t_range: (t_start, t_end, dt)
        coordinates: 坐标变量
    
    返回:
        平行移动的向量场 V^μ(t)
    """
    t_start, t_end, dt = t_range
    dim = len(coordinates)
    
    # 时间点数
    n_points = int((t_end - t_start) / dt) + 1
    t_values = np.linspace(t_start, t_end, n_points)
    
    # 存储结果
    result = np.zeros((n_points, dim), dtype=object)
    result[0] = initial_vector
    
    # 数值积分 (Euler 方法)
    for i in range(1, n_points):
        t = t_values[i-1]
        
        # 计算测地线及其导数
        x = geodesic(t)  # x^μ(t)
        dx_dt = [(x[mu].diff(coordinates[mu]) if isinstance(x[mu], sp.Expr) else 0) 
                 for mu in range(dim)]
        
        # 计算 Christoffel 符号在测地线上的值
        Gamma_on_geodesic = [[[
            christoffel[lam, mu, nu].subs([
                (coordinates[i], x[i]) for i in range(dim)
            ])
            for nu in range(dim)] for mu in range(dim)] for lam in range(dim)]
        
        # 解平行移动方程
        # dV^μ/dt = -Γ^μ_{νρ} (dx^ν/dt) V^ρ
        for mu in range(dim):
            dV_dt = 0
            for nu in range(dim):
                for rho in range(dim):
                    dV_dt -= Gamma_on_geodesic[mu][nu][rho] * dx_dt[nu] * result[i-1, rho]
            
            # Euler 步进
            result[i, mu] = result[i-1, mu] + dV_dt * dt
    
    return result


class CovariantDerivativeOperator:
    """
    协变导数算子类
    
    提供便捷的协变导数计算接口
    """
    
    def __init__(self, metric: MetricTensor):
        """
        参数:
            metric: 度规张量
        """
        self.metric = metric
        self.christoffel = ChristoffelSymbols(metric)
        self.coordinates = metric.coord_symbols
        self.dim = metric.dim
    
    def nabla(self, tensor, tensor_indices: str) -> np.ndarray:
        """
        计算协变导数 ∇T
        
        参数:
            tensor: 张量分量
            tensor_indices: 张量指标字符串 (如 'up-up', 'down', 'up-down')
        
        返回:
            ∇_μ T
        """
        if tensor_indices == 'up':
            # 逆变向量 ∇_μ V^ν
            return self._nabla_vector(tensor)
        elif tensor_indices == 'down':
            # 协变向量 (1-形式) ∇_μ ω_ν
            return self._nabla_covector(tensor)
        elif tensor_indices == 'up-up':
            # (2,0) 张量
            return self._nabla_tensor_20(tensor)
        elif tensor_indices == 'down-down':
            # (0,2) 张量
            return self._nabla_tensor_02(tensor)
        else:
            raise NotImplementedError(f"协变导数对指标类型 '{tensor_indices}' 尚未实现")
    
    def _nabla_vector(self, V: np.ndarray) -> np.ndarray:
        """
        计算逆变向量的协变导数
        
        ∇_μ V^ν = ∂_μ V^ν + Γ^ν_{μρ} V^ρ
        
        参数:
            V: 向量分量
        
        返回:
            ∇_μ V^ν (2 阶张量)
        """
        result = np.zeros((self.dim, self.dim), dtype=object)
        
        for mu in range(self.dim):
            for nu in range(self.dim):
                # ∂_μ V^ν
                if isinstance(V[nu], sp.Expr):
                    partial = V[nu].diff(self.coordinates[mu])
                else:
                    partial = 0
                
                # Γ^ν_{μρ} V^ρ
                connection_term = 0
                for rho in range(self.dim):
                    connection_term += self.christoffel[nu, mu, rho] * V[rho]
                
                result[mu, nu] = partial + connection_term
        
        return result
    
    def _nabla_covector(self, omega: np.ndarray) -> np.ndarray:
        """
        计算协变向量的协变导数
        
        ∇_μ ω_ν = ∂_μ ω_ν - Γ^ρ_{μν} ω_ρ
        
        参数:
            omega: 1-形式分量
        
        返回:
            ∇_μ ω_ν (2 阶张量)
        """
        result = np.zeros((self.dim, self.dim), dtype=object)
        
        for mu in range(self.dim):
            for nu in range(self.dim):
                # ∂_μ ω_ν
                if isinstance(omega[nu], sp.Expr):
                    partial = omega[nu].diff(self.coordinates[mu])
                else:
                    partial = 0
                
                # -Γ^ρ_{μν} ω_ρ
                connection_term = 0
                for rho in range(self.dim):
                    connection_term -= self.christoffel[rho, mu, nu] * omega[rho]
                
                result[mu, nu] = partial + connection_term
        
        return result
    
    def _nabla_tensor_20(self, T: np.ndarray) -> np.ndarray:
        """
        计算 (2,0) 张量的协变导数
        
        ∇_μ T^{αβ} = ∂_μ T^{αβ} + Γ^α_{μρ} T^{ρβ} + Γ^β_{μρ} T^{αρ}
        """
        result = np.zeros((self.dim, self.dim, self.dim), dtype=object)
        
        for mu in range(self.dim):
            for alpha in range(self.dim):
                for beta in range(self.dim):
                    # ∂_μ T^{αβ}
                    if isinstance(T[alpha, beta], sp.Expr):
                        partial = T[alpha, beta].diff(self.coordinates[mu])
                    else:
                        partial = 0
                    
                    # Γ^α_{μρ} T^{ρβ}
                    term1 = 0
                    for rho in range(self.dim):
                        term1 += self.christoffel[alpha, mu, rho] * T[rho, beta]
                    
                    # Γ^β_{μρ} T^{αρ}
                    term2 = 0
                    for rho in range(self.dim):
                        term2 += self.christoffel[beta, mu, rho] * T[alpha, rho]
                    
                    result[mu, alpha, beta] = partial + term1 + term2
        
        return result
    
    def _nabla_tensor_02(self, T: np.ndarray) -> np.ndarray:
        """
        计算 (0,2) 张量的协变导数
        
        ∇_μ T_{αβ} = ∂_μ T_{αβ} - Γ^ρ_{μα} T_{ρβ} - Γ^ρ_{μβ} T_{αρ}
        """
        result = np.zeros((self.dim, self.dim, self.dim), dtype=object)
        
        for mu in range(self.dim):
            for alpha in range(self.dim):
                for beta in range(self.dim):
                    # ∂_μ T_{αβ}
                    if isinstance(T[alpha, beta], sp.Expr):
                        partial = T[alpha, beta].diff(self.coordinates[mu])
                    else:
                        partial = 0
                    
                    # -Γ^ρ_{μα} T_{ρβ}
                    term1 = 0
                    for rho in range(self.dim):
                        term1 -= self.christoffel[rho, mu, alpha] * T[rho, beta]
                    
                    # -Γ^ρ_{μβ} T_{αρ}
                    term2 = 0
                    for rho in range(self.dim):
                        term2 -= self.christoffel[rho, mu, beta] * T[alpha, rho]
                    
                    result[mu, alpha, beta] = partial + term1 + term2
        
        return result
