"""
张量分析模块
实现微分几何的核心张量计算

包含：
- 度规张量
- Christoffel 联络符号
- Riemann 曲率张量
- Ricci 张量
- 标量曲率
"""

import numpy as np
from typing import Callable, Union, Tuple, Optional, List
from dataclasses import dataclass
import sympy as sp
from sympy import tensor


@dataclass
class MetricTensor:
    """
    度规张量类
    
    描述流形上的度规结构 g_{μν}
    
    属性:
        dim: 流形维数
        coordinates: 坐标变量
        components: 度规分量 (numpy 数组或 sympy 表达式)
        signature: 度规符号 (默认 Lorentzian: (-,+,+,+,...))
    
    示例:
        # 4D Minkowski 度规
        eta = MetricTensor(
            dim=4,
            coordinates=['t', 'x', 'y', 'z'],
            components=np.diag([-1, 1, 1, 1])
        )
        
        # 2D 球面度规
        theta, phi = sp.symbols('theta phi')
        g_s2 = [[1, 0], [0, sp.sin(theta)**2]]
        sphere = MetricTensor(dim=2, coordinates=[theta, phi], components=g_s2)
    """
    
    dim: int
    coordinates: Union[List[str], List[sp.Symbol]]
    components: Union[np.ndarray, List[List], sp.MutableDenseMatrix]
    signature: str = 'lorentzian'  # 'lorentzian' or 'euclidean'
    
    def __post_init__(self):
        """初始化后处理"""
        # 转换为 sympy 矩阵以便符号计算
        if isinstance(self.components, np.ndarray):
            self.components = sp.Matrix(self.components.tolist())
        elif isinstance(self.components, list):
            self.components = sp.Matrix(self.components)
        
        # 验证对称性
        if not self.components.is_symmetric():
            raise ValueError("度规张量必须是对称的")
        
        # 计算逆度规
        self.inverse = self.components.inv()
        
        # 计算行列式
        self.det = self.components.det()
        
        # 创建坐标符号列表 (如果是字符串)
        if self.coordinates and isinstance(self.coordinates[0], str):
            self.coord_symbols = sp.symbols(self.coordinates)
        else:
            self.coord_symbols = self.coordinates
    
    def get_line_element(self) -> sp.Expr:
        """
        获取线元表达式 ds² = g_{μν} dx^μ dx^ν
        
        返回:
            线元表达式
        """
        dx = sp.symbols(' '.join([f'd{coord}' for coord in self.coord_symbols]))
        
        ds_squared = 0
        for mu in range(self.dim):
            for nu in range(self.dim):
                ds_squared += self.components[mu, nu] * dx[mu] * dx[nu]
        
        return sp.simplify(ds_squared)
    
    def christoffel_symbols(self) -> 'ChristoffelSymbols':
        """
        计算 Christoffel 符号
        
        返回:
            ChristoffelSymbols 对象
        """
        return ChristoffelSymbols(self)
    
    def riemann_curvature(self) -> 'RiemannCurvature':
        """
        计算 Riemann 曲率张量
        
        返回:
            RiemannCurvature 对象
        """
        return RiemannCurvature(self)
    
    def ricci_tensor(self) -> 'RicciTensor':
        """
        计算 Ricci 张量
        
        返回:
            RicciTensor 对象
        """
        return RicciTensor(self)
    
    def scalar_curvature(self) -> 'ScalarCurvature':
        """
        计算标量曲率
        
        返回:
            ScalarCurvature 对象
        """
        return ScalarCurvature(self)


class ChristoffelSymbols:
    """
    Christoffel 符号类 (第二类)
    
    Γ^λ_{μν} = (1/2) g^{λρ} (∂_μ g_{νρ} + ∂_ν g_{μρ} - ∂_ρ g_{μν})
    
    属性:
        metric: 度规张量
        symbols: Christoffel 符号 (3 维数组)
    """
    
    def __init__(self, metric: MetricTensor):
        """
        参数:
            metric: MetricTensor 对象
        """
        self.metric = metric
        self.dim = metric.dim
        self.g = metric.components
        self.g_inv = metric.inverse
        self.coords = metric.coord_symbols
        
        # 计算 Christoffel 符号
        self.symbols = self._compute()
    
    def _compute(self) -> np.ndarray:
        """
        计算 Christoffel 符号
        
        返回:
            3 维数组 Gamma[lambda, mu, nu]
        """
        Gamma = [[[0 for _ in range(self.dim)] for _ in range(self.dim)] 
                 for _ in range(self.dim)]
        
        for lam in range(self.dim):
            for mu in range(self.dim):
                for nu in range(self.dim):
                    # Γ^λ_{μν} = (1/2) g^{λρ} (∂_μ g_{νρ} + ∂_ν g_{μρ} - ∂_ρ g_{μν})
                    gamma_lam_mu_nu = 0
                    
                    for rho in range(self.dim):
                        # 计算偏导数
                        if isinstance(self.g[nu, rho], sp.Expr):
                            d_g_nu_rho_mu = self.g[nu, rho].diff(self.coords[mu])
                        else:
                            d_g_nu_rho_mu = 0
                            
                        if isinstance(self.g[mu, rho], sp.Expr):
                            d_g_mu_rho_nu = self.g[mu, rho].diff(self.coords[nu])
                        else:
                            d_g_mu_rho_nu = 0
                            
                        if isinstance(self.g[mu, nu], sp.Expr):
                            d_g_mu_nu_rho = self.g[mu, nu].diff(self.coords[rho])
                        else:
                            d_g_mu_nu_rho = 0
                        
                        # 组合
                        term = d_g_nu_rho_mu + d_g_mu_rho_nu - d_g_mu_nu_rho
                        gamma_lam_mu_nu += self.g_inv[lam, rho] * term
                    
                    Gamma[lam][mu][nu] = sp.simplify(gamma_lam_mu_nu / 2)
        
        return Gamma
    
    def __getitem__(self, indices: Tuple[int, int, int]) -> sp.Expr:
        """
        获取 Christoffel 符号分量
        
        参数:
            indices: (λ, μ, ν) 三元组
        
        返回:
            Γ^λ_{μν}
        """
        lam, mu, nu = indices
        return self.symbols[lam][mu][nu]
    
    def display(self, indices: Tuple[int, int, int] = None):
        """
        显示 Christoffel 符号
        
        参数:
            indices: 可选，显示特定分量，None 显示所有非零分量
        """
        if indices:
            lam, mu, nu = indices
            print(f"Γ^{lam}_{{{mu}{nu}}} = {self.symbols[lam][mu][nu]}")
        else:
            print("非零 Christoffel 符号:")
            for lam in range(self.dim):
                for mu in range(self.dim):
                    for nu in range(self.dim):
                        if self.symbols[lam][mu][nu] != 0:
                            print(f"Γ^{lam}_{{{mu}{nu}}} = {self.symbols[lam][mu][nu]}")


class RiemannCurvature:
    """
    Riemann 曲率张量类
    
    R^ρ_{σμν} = ∂_μ Γ^ρ_{νσ} - ∂_ν Γ^ρ_{μσ} 
              + Γ^ρ_{μλ} Γ^λ_{νσ} - Γ^ρ_{νλ} Γ^λ_{μσ}
    
    属性:
        metric: 度规张量
        components: Riemann 张量分量 (4 维数组)
    """
    
    def __init__(self, metric: MetricTensor):
        """
        参数:
            metric: MetricTensor 对象
        """
        self.metric = metric
        self.dim = metric.dim
        self.g = metric.components
        self.g_inv = metric.inverse
        self.coords = metric.coord_symbols
        
        # 先计算 Christoffel 符号
        self.christoffel = ChristoffelSymbols(metric)
        self.Gamma = self.christoffel.symbols
        
        # 计算 Riemann 张量
        self.components = self._compute()
    
    def _compute(self) -> np.ndarray:
        """
        计算 Riemann 曲率张量
        
        返回:
            4 维数组 R[rho, sigma, mu, nu]
        """
        R = [[[[0 for _ in range(self.dim)] for _ in range(self.dim)] 
              for _ in range(self.dim)] for _ in range(self.dim)]
        
        for rho in range(self.dim):
            for sigma in range(self.dim):
                for mu in range(self.dim):
                    for nu in range(self.dim):
                        # R^ρ_{σμν} = ∂_μ Γ^ρ_{νσ} - ∂_ν Γ^ρ_{μσ} 
                        #           + Γ^ρ_{μλ} Γ^λ_{νσ} - Γ^ρ_{νλ} Γ^λ_{μσ}
                        
                        r_rho_sigma_mu_nu = 0
                        
                        # 第一项：∂_μ Γ^ρ_{νσ}
                        if isinstance(self.Gamma[rho][nu][sigma], sp.Expr):
                            r_rho_sigma_mu_nu += self.Gamma[rho][nu][sigma].diff(self.coords[mu])
                        
                        # 第二项：-∂_ν Γ^ρ_{μσ}
                        if isinstance(self.Gamma[rho][mu][sigma], sp.Expr):
                            r_rho_sigma_mu_nu -= self.Gamma[rho][mu][sigma].diff(self.coords[nu])
                        
                        # 第三项：Γ^ρ_{μλ} Γ^λ_{νσ}
                        for lam in range(self.dim):
                            r_rho_sigma_mu_nu += (self.Gamma[rho][mu][lam] * 
                                                  self.Gamma[lam][nu][sigma])
                        
                        # 第四项：-Γ^ρ_{νλ} Γ^λ_{μσ}
                        for lam in range(self.dim):
                            r_rho_sigma_mu_nu -= (self.Gamma[rho][nu][lam] * 
                                                  self.Gamma[lam][mu][sigma])
                        
                        R[rho][sigma][mu][nu] = sp.simplify(r_rho_sigma_mu_nu)
        
        return R
    
    def __getitem__(self, indices: Tuple[int, int, int, int]) -> sp.Expr:
        """
        获取 Riemann 张量分量
        
        参数:
            indices: (ρ, σ, μ, ν) 四元组
        
        返回:
            R^ρ_{σμν}
        """
        rho, sigma, mu, nu = indices
        return self.components[rho][sigma][mu][nu]
    
    def display(self, indices: Tuple[int, int, int, int] = None):
        """
        显示 Riemann 张量分量
        
        参数:
            indices: 可选，显示特定分量
        """
        if indices:
            rho, sigma, mu, nu = indices
            print(f"R^{rho}_{{{sigma}{mu}{nu}}} = {self.components[rho][sigma][mu][nu]}")
        else:
            print("非零 Riemann 曲率张量分量:")
            count = 0
            for rho in range(self.dim):
                for sigma in range(self.dim):
                    for mu in range(self.dim):
                        for nu in range(self.dim):
                            if self.components[rho][sigma][mu][nu] != 0:
                                print(f"R^{rho}_{{{sigma}{mu}{nu}}} = {self.components[rho][sigma][mu][nu]}")
                                count += 1
                                if count > 20:  # 限制显示数量
                                    print("... (更多分量省略)")
                                    return


class RicciTensor:
    """
    Ricci 张量类
    
    R_{μν} = R^λ_{μλν} = g^{λρ} R_{λμρν}
    
    属性:
        metric: 度规张量
        components: Ricci 张量分量 (2 维数组)
    """
    
    def __init__(self, metric: MetricTensor):
        """
        参数:
            metric: MetricTensor 对象
        """
        self.metric = metric
        self.dim = metric.dim
        self.g = metric.components
        self.g_inv = metric.inverse
        
        # 先计算 Riemann 张量
        self.riemann = RiemannCurvature(metric)
        self.R = self.riemann.components
        
        # 计算 Ricci 张量
        self.components = self._compute()
    
    def _compute(self) -> np.ndarray:
        """
        计算 Ricci 张量
        
        返回:
            2 维数组 R[mu, nu]
        """
        Ric = [[0 for _ in range(self.dim)] for _ in range(self.dim)]
        
        for mu in range(self.dim):
            for nu in range(self.dim):
                # R_{μν} = R^λ_{μλν}
                ric_mu_nu = 0
                
                for lam in range(self.dim):
                    ric_mu_nu += self.R[lam][mu][lam][nu]
                
                Ric[mu][nu] = sp.simplify(ric_mu_nu)
        
        return Ric
    
    def __getitem__(self, indices: Tuple[int, int]) -> sp.Expr:
        """
        获取 Ricci 张量分量
        
        参数:
            indices: (μ, ν) 二元组
        
        返回:
            R_{μν}
        """
        mu, nu = indices
        return self.components[mu][nu]
    
    def display(self):
        """显示 Ricci 张量"""
        print("Ricci 张量 R_{μν}:")
        for mu in range(self.dim):
            for nu in range(self.dim):
                if self.components[mu][nu] != 0:
                    print(f"R_{{{mu}{nu}}} = {self.components[mu][nu]}")


class ScalarCurvature:
    """
    标量曲率类
    
    R = g^{μν} R_{μν}
    
    属性:
        metric: 度规张量
        value: 标量曲率值
    """
    
    def __init__(self, metric: MetricTensor):
        """
        参数:
            metric: MetricTensor 对象
        """
        self.metric = metric
        self.dim = metric.dim
        self.g_inv = metric.inverse
        
        # 先计算 Ricci 张量
        self.ricci = RicciTensor(metric)
        self.Ric = self.ricci.components
        
        # 计算标量曲率
        self.value = self._compute()
    
    def _compute(self) -> sp.Expr:
        """
        计算标量曲率
        
        返回:
            标量曲率 R
        """
        scalar = 0
        
        for mu in range(self.dim):
            for nu in range(self.dim):
                scalar += self.g_inv[mu, nu] * self.Ric[mu][nu]
        
        return sp.simplify(scalar)
    
    def display(self):
        """显示标量曲率"""
        print(f"标量曲率 R = {self.value}")
    
    def is_ricci_flat(self) -> bool:
        """
        检查是否 Ricci 平坦 (R = 0)
        
        返回:
            True 如果 Ricci 平坦
        """
        return self.value == 0


# 辅助函数
def create_flat_metric(dim: int, signature: str = 'lorentzian') -> MetricTensor:
    """
    创建平直时空度规
    
    参数:
        dim: 维数
        signature: 度规符号 ('lorentzian' 或 'euclidean')
    
    返回:
        MetricTensor 对象
    """
    if signature == 'lorentzian':
        components = np.diag([-1] + [1] * (dim - 1))
        coords = [f'x{i}' for i in range(dim)]
    else:  # euclidean
        components = np.eye(dim)
        coords = [f'x{i}' for i in range(dim)]
    
    return MetricTensor(dim=dim, coordinates=coords, components=components, signature=signature)


def create_spherical_metric(radius: float = 1.0) -> MetricTensor:
    """
    创建 2 维球面度规
    
    参数:
        radius: 球面半径
    
    返回:
        MetricTensor 对象
    """
    theta, phi = sp.symbols('theta phi')
    
    # g = [[1, 0], [0, R²sin²θ]]
    components = [
        [1, 0],
        [0, radius**2 * sp.sin(theta)**2]
    ]
    
    return MetricTensor(dim=2, coordinates=[theta, phi], components=components)


def create_schwarzschild_metric(M: float = 1.0) -> MetricTensor:
    """
    创建 Schwarzschild 度规 (球对称黑洞)
    
    参数:
        M: 黑洞质量
    
    返回:
        MetricTensor 对象
    """
    t, r, theta, phi = sp.symbols('t r theta phi')
    
    # Schwarzschild 半径
    r_s = 2 * M
    
    # 度规分量
    f = 1 - r_s / r
    
    components = [
        [-f, 0, 0, 0],
        [0, 1/f, 0, 0],
        [0, 0, r**2, 0],
        [0, 0, 0, r**2 * sp.sin(theta)**2]
    ]
    
    return MetricTensor(dim=4, coordinates=[t, r, theta, phi], components=components)
