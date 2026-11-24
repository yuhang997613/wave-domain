"""
微分形式模块
实现外代数和微分形式运算

包含：
- 外代数 (wedge product)
- 外微分
- Hodge 星算子
- Laplace-Beltrami 算子
"""

import numpy as np
from typing import Union, List, Tuple, Optional
from dataclasses import dataclass
import sympy as sp
from sympy import factorial


@dataclass
class DifferentialForm:
    """
    微分形式类
    
    表示流形上的微分形式 ω = (1/p!) ω_{i1...ip} dx^{i1} ∧ ... ∧ dx^{ip}
    
    属性:
        dim: 流形维数
        degree: 形式次数 (p-形式)
        components: 分量 (反对称张量)
        coordinates: 坐标变量
    
    示例:
        # 1-形式: ω = f(x,y)dx + g(x,y)dy
        omega = DifferentialForm(
            dim=2,
            degree=1,
            components=[sp.Function('f')(sp.Symbol('x')), 
                       sp.Function('g')(sp.Symbol('y'))],
            coordinates=[sp.Symbol('x'), sp.Symbol('y')]
        )
        
        # 2-形式: η = h(x,y)dx∧dy
        h = sp.Function('h')(sp.Symbol('x'))
        eta = DifferentialForm(
            dim=2,
            degree=2,
            components=[[0, h], [-h, 0]],
            coordinates=[sp.Symbol('x'), sp.Symbol('y')]
        )
    """
    
    dim: int
    degree: int
    components: Union[np.ndarray, List, sp.MutableDenseMatrix]
    coordinates: List[sp.Symbol]
    
    def __post_init__(self):
        """初始化后处理"""
        # 验证次数
        if self.degree < 0 or self.degree > self.dim:
            raise ValueError(f"形式次数必须在 0 到 {self.dim} 之间")
        
        # 转换为 numpy 数组
        if isinstance(self.components, list):
            self.components = np.array(self.components)
        
        # 0-形式是标量
        if self.degree == 0:
            if isinstance(self.components, np.ndarray):
                self.components = self.components.flatten()[0]
        
        # 验证反对称性 (对于 p>0)
        if self.degree > 1:
            self._verify_antisymmetry()
    
    def _verify_antisymmetry(self):
        """验证分量的反对称性"""
        if self.degree == 1:
            return
        
        # 对于 2-形式
        if self.degree == 2:
            comp_array = np.array(self.components)
            if not np.allclose(comp_array + comp_array.T, 0):
                raise ValueError("2-形式的分量必须是反对称的")
    
    def __add__(self, other: 'DifferentialForm') -> 'DifferentialForm':
        """
        加法运算
        
        参数:
            other: 另一个微分形式
        
        返回:
            和微分形式
        """
        if self.dim != other.dim or self.degree != other.degree:
            raise ValueError("只能对同维数同次数的微分形式做加法")
        
        result_components = self.components + other.components
        
        return DifferentialForm(
            dim=self.dim,
            degree=self.degree,
            components=result_components,
            coordinates=self.coordinates
        )
    
    def __mul__(self, scalar: Union[int, float, sp.Expr]) -> 'DifferentialForm':
        """
        数乘运算
        
        参数:
            scalar: 标量因子
        
        返回:
            数乘后的微分形式
        """
        result_components = scalar * self.components
        
        return DifferentialForm(
            dim=self.dim,
            degree=self.degree,
            components=result_components,
            coordinates=self.coordinates
        )
    
    def wedge(self, other: 'DifferentialForm') -> 'DifferentialForm':
        """
        外积 (wedge product)
        
        ω ∧ η 是 (p+q)-形式
        
        参数:
            other: 另一个微分形式
        
        返回:
            外积结果
        """
        new_degree = self.degree + other.degree
        
        if new_degree > self.dim:
            # 根据 Grassmann 代数，结果为 0
            return DifferentialForm(
                dim=self.dim,
                degree=new_degree,
                components=np.zeros(1),
                coordinates=self.coordinates
            )
        
        # 计算外积
        if self.degree == 0:
            # 0-形式 × p-形式
            result = other * self.components
        elif other.degree == 0:
            # p-形式 × 0-形式
            result = self * other.components
        else:
            # 一般情况：使用反对称化
            result = wedge_product(self, other)
        
        return result
    
    def display(self, name: str = "ω"):
        """
        以数学形式显示微分形式
        
        参数:
            name: 形式名称
        """
        print(f"{name} = ", end="")
        
        if self.degree == 0:
            print(f"{self.components}")
            return
        
        # 构建 dx^i 符号
        dx_symbols = [sp.Symbol(f'dx^{i}') for i in range(self.dim)]
        
        # 显示非零分量
        terms = []
        if self.degree == 1:
            for i in range(self.dim):
                comp = self.components[i] if isinstance(self.components, np.ndarray) else self.components
                if comp != 0:
                    terms.append(f"{comp} {dx_symbols[i]}")
        elif self.degree == 2:
            for i in range(self.dim):
                for j in range(i+1, self.dim):
                    comp = self.components[i, j]
                    if comp != 0:
                        terms.append(f"{comp} {dx_symbols[i]}∧{dx_symbols[j]}")
        
        if terms:
            print(" + ".join(terms))
        else:
            print("0")


def wedge_product(omega: DifferentialForm, eta: DifferentialForm) -> DifferentialForm:
    """
    计算两个微分形式的外积
    
    (ω ∧ η)_{i1...ip+q} = (p+q)!/(p!q!) Alt(ω ⊗ η)
    
    参数:
        omega: p-形式
        eta: q-形式
    
    返回:
        (p+q)-形式
    """
    p = omega.degree
    q = eta.degree
    n = p + q
    
    if n > omega.dim:
        return DifferentialForm(
            dim=omega.dim,
            degree=n,
            components=np.zeros(1),
            coordinates=omega.coordinates
        )
    
    # 创建结果分量数组
    if n == 0:
        result_comp = omega.components * eta.components
    else:
        # 使用完全反对称化
        result_shape = tuple([omega.dim] * n)
        result_comp = np.zeros(result_shape, dtype=object)
        
        # 计算外积
        # 简化实现：对于低维情况直接计算
        if p == 1 and q == 1:
            # 1-形式 ∧ 1-形式
            for i in range(omega.dim):
                for j in range(i+1, omega.dim):
                    comp_i = omega.components[i] if isinstance(omega.components, np.ndarray) else omega.components
                    comp_j = eta.components[j] if isinstance(eta.components, np.ndarray) else eta.components
                    result_comp[i, j] = comp_i * comp_j - comp_j * comp_i
    
    return DifferentialForm(
        dim=omega.dim,
        degree=n,
        components=result_comp,
        coordinates=omega.coordinates
    )


class ExteriorDerivative:
    """
    外微分算子
    
    d: Ω^p(M) → Ω^{p+1}(M)
    
    性质:
    - d² = 0
    - d(ω ∧ η) = dω ∧ η + (-1)^p ω ∧ dη
    """
    
    def __init__(self, coordinates: List[sp.Symbol]):
        """
        参数:
            coordinates: 坐标变量列表
        """
        self.coordinates = coordinates
        self.dim = len(coordinates)
    
    def apply(self, form: DifferentialForm) -> DifferentialForm:
        """
        应用外微分
        
        参数:
            form: 微分形式
        
        返回:
            外微分结果 dω
        """
        if form.degree == 0:
            # 0-形式的外微分是梯度
            return self._d_scalar(form.components)
        else:
            # p-形式的外微分
            return self._d_pform(form)
    
    def _d_scalar(self, f: Union[int, float, sp.Expr]) -> DifferentialForm:
        """
        计算 0-形式 (标量函数) 的外微分
        
        df = (∂f/∂x^i) dx^i
        
        参数:
            f: 标量函数
        
        返回:
            1-形式 df
        """
        # 计算梯度
        grad_components = []
        for i in range(self.dim):
            if isinstance(f, sp.Expr):
                partial = f.diff(self.coordinates[i])
            else:
                partial = 0
            grad_components.append(partial)
        
        return DifferentialForm(
            dim=self.dim,
            degree=1,
            components=np.array(grad_components),
            coordinates=self.coordinates
        )
    
    def _d_pform(self, form: DifferentialForm) -> DifferentialForm:
        """
        计算 p-形式的外微分
        
        参数:
            form: p-形式
        
        返回:
            (p+1)-形式
        """
        p = form.degree
        
        if p == 1:
            # 1-形式的外微分
            # dω = (∂_i ω_j - ∂_j ω_i) dx^i ∧ dx^j
            result_shape = (self.dim, self.dim)
            result_comp = np.zeros(result_shape, dtype=object)
            
            for i in range(self.dim):
                for j in range(i+1, self.dim):
                    omega_i = form.components[i]
                    omega_j = form.components[j]
                    
                    # ∂_i ω_j
                    if isinstance(omega_j, sp.Expr):
                        d_omega_j_i = omega_j.diff(self.coordinates[i])
                    else:
                        d_omega_j_i = 0
                    
                    # ∂_j ω_i
                    if isinstance(omega_i, sp.Expr):
                        d_omega_i_j = omega_i.diff(self.coordinates[j])
                    else:
                        d_omega_i_j = 0
                    
                    result_comp[i, j] = d_omega_j_i - d_omega_i_j
                    result_comp[j, i] = -(d_omega_j_i - d_omega_i_j)
            
            return DifferentialForm(
                dim=self.dim,
                degree=2,
                components=result_comp,
                coordinates=self.coordinates
            )
        else:
            # 更高次形式的外微分 (简化实现)
            raise NotImplementedError(f"{p}-形式的外微分尚未实现")


class HodgeStar:
    """
    Hodge 星算子
    
    *: Ω^p(M) → Ω^{n-p}(M)
    
    定义:
    *(dx^{i1} ∧ ... ∧ dx^{ip}) = √|g| g^{i1j1} ... g^{ipjp} ε_{j1...jn} dx^{jp+1} ∧ ... ∧ dx^{jn}
    """
    
    def __init__(self, metric: 'MetricTensor'):
        """
        参数:
            metric: 度规张量
        """
        self.metric = metric
        self.dim = metric.dim
        self.g = metric.components
        self.g_inv = metric.inverse
        self.sqrt_g = sp.sqrt(sp.Abs(self.g.det()))
    
    def apply(self, form: DifferentialForm) -> DifferentialForm:
        """
        应用 Hodge 星算子
        
        参数:
            form: p-形式
        
        返回:
            (n-p)-形式 *ω
        """
        p = form.degree
        new_degree = self.dim - p
        
        if p == 0:
            # *f = f √|g| dx^1 ∧ ... ∧ dx^n (体积形式)
            return self._star_scalar(form.components)
        elif p == self.dim:
            # *(体积形式) = 1/√|g|
            return self._star_volume_form(form)
        else:
            # 一般情况
            raise NotImplementedError(f"{p}-形式的 Hodge 星尚未实现")
    
    def _star_scalar(self, f: Union[int, float, sp.Expr]) -> DifferentialForm:
        """
        计算 0-形式的 Hodge 星
        
        *f = f √|g| dx^1 ∧ ... ∧ dx^n
        
        参数:
            f: 标量函数
        
        返回:
            n-形式 (体积形式)
        """
        # 创建体积形式分量
        vol_comp = np.zeros((self.dim,) * self.dim, dtype=object)
        
        # Levi-Civita 符号
        epsilon = self._levi_civita(self.dim)
        
        # 乘以 √|g|
        for indices in np.ndindex(*([self.dim] * self.dim)):
            vol_comp[indices] = f * self.sqrt_g * epsilon[indices]
        
        return DifferentialForm(
            dim=self.dim,
            degree=self.dim,
            components=vol_comp,
            coordinates=self.metric.coord_symbols
        )
    
    def _star_volume_form(self, form: DifferentialForm) -> DifferentialForm:
        """
        计算体积形式的 Hodge 星
        
        *(dx^1 ∧ ... ∧ dx^n) = 1/√|g|
        
        参数:
            form: n-形式
        
        返回:
            0-形式 (标量)
        """
        return DifferentialForm(
            dim=self.dim,
            degree=0,
            components=1 / self.sqrt_g,
            coordinates=self.metric.coord_symbols
        )
    
    def _levi_civita(self, n: int) -> np.ndarray:
        """
        创建 n 维 Levi-Civita 符号
        
        参数:
            n: 维数
        
        返回:
            n 维数组
        """
        # 简化实现：使用 sympy 的 LeviCivita
        from sympy import LeviCivita
        
        indices = [sp.Symbol(f'i{i}') for i in range(n)]
        epsilon = LeviCivita(*indices)
        
        # 这里返回符号表达式，实际应用需要数值化
        return epsilon


def laplace_beltrami(form: DifferentialForm, metric: 'MetricTensor') -> DifferentialForm:
    """
    Laplace-Beltrami 算子
    
    Δ = dδ + δd = (d + δ)²
    
    其中 δ = *d* 是余微分
    
    参数:
        form: 微分形式
        metric: 度规张量
    
    返回:
        Δω
    """
    # 简化实现：仅对 0-形式 (标量函数)
    if form.degree != 0:
        raise NotImplementedError("仅实现了标量函数的 Laplace-Beltrami 算子")
    
    # 对于标量函数 f:
    # Δf = (1/√|g|) ∂_i (√|g| g^{ij} ∂_j f)
    
    f = form.components
    g_inv = metric.inverse
    sqrt_g = sp.sqrt(sp.Abs(metric.g.det()))
    
    laplacian = 0
    
    for i in range(metric.dim):
        for j in range(metric.dim):
            # ∂_j f
            df_j = f.diff(metric.coord_symbols[j])
            
            # √|g| g^{ij} ∂_j f
            term = sqrt_g * g_inv[i, j] * df_j
            
            # ∂_i (...)
            if isinstance(term, sp.Expr):
                d_term = term.diff(metric.coord_symbols[i])
            else:
                d_term = 0
            
            laplacian += d_term
    
    # 除以 √|g|
    laplacian = laplacian / sqrt_g
    
    return DifferentialForm(
        dim=metric.dim,
        degree=0,
        components=sp.simplify(laplacian),
        coordinates=metric.coord_symbols
    )
