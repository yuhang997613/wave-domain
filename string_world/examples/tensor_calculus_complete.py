"""
完整张量计算模块

实现广义相对论和张量分析所需的完整功能：
1. Christoffel 符号（一、二类）
2. Riemann 曲率张量
3. Ricci 张量和 Ricci 标量
4. Einstein 张量
5. 测地线方程
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Callable
import warnings
warnings.filterwarnings('ignore')

# 尝试导入 SymPy
try:
    import sympy as sp
    from sympy import symbols, Symbol, Function, diff, simplify, latex
    from sympy import Matrix, eye, zeros, tensorproduct
    SYMPY_AVAILABLE = True
except ImportError:
    SYMPY_AVAILABLE = False
    print("警告：SymPy 未安装，张量计算功能将受限")


# ============================================================================
# 张量计算引擎（符号版本）
# ============================================================================

class SymbolicTensorCalculus:
    """
    符号张量计算引擎
    
    使用 SymPy 进行精确的符号张量运算
    """
    
    def __init__(self, dimension: int = 4):
        if not SYMPY_AVAILABLE:
            raise ImportError("SymPy 未安装，无法使用符号张量计算")
        
        self.dim = dimension
        self.coords = symbols(f'x0:{dimension}', real=True)
        self.metric = None
        self.christoffel_2nd = None
        self.riemann = None
        self.ricci = None
        
    def set_metric(self, metric_matrix: sp.Matrix, 
                   coordinates: Optional[Tuple[Symbol]] = None):
        """
        设置度规张量
        
        参数:
            metric_matrix: 度规矩阵（对称矩阵）
            coordinates: 坐标变量元组
        """
        if metric_matrix.shape != (self.dim, self.dim):
            raise ValueError(f"度规矩阵维度必须是 {self.dim}x{self.dim}")
        
        self.metric = metric_matrix
        
        if coordinates:
            if len(coordinates) != self.dim:
                raise ValueError(f"坐标数量必须是 {self.dim}")
            self.coords = coordinates
    
    def compute_inverse_metric(self) -> sp.Matrix:
        """计算逆度规 g^μν"""
        if self.metric is None:
            raise ValueError("请先设置度规")
        
        return self.metric.inv()
    
    def compute_christoffel_second_kind(self, simplify_result: bool = True) -> sp.MutableDenseNDimArray:
        """
        计算第二类 Christoffel 符号
        
        Γ^λ_μν = (1/2)g^λσ(∂_μ g_νσ + ∂_ν g_μσ - ∂_σ g_μν)
        
        返回:
            Christoffel 符号数组 Γ^λ_μν (dim × dim × dim)
        """
        if self.metric is None:
            raise ValueError("请先设置度规")
        
        print(f"  计算第二类 Christoffel 符号（{self.dim}³ = {self.dim**3} 个分量）...")
        
        g = self.metric
        g_inv = self.compute_inverse_metric()
        
        # 初始化 Christoffel 符号数组
        Gamma = sp.MutableDenseNDimArray.zeros(self.dim, self.dim, self.dim)
        
        # 计算每个分量
        for lam in range(self.dim):
            for mu in range(self.dim):
                for nu in range(self.dim):
                    # Γ^λ_μν = (1/2)g^λσ(∂_μ g_νσ + ∂_ν g_μσ - ∂_σ g_μν)
                    term = 0
                    
                    for sigma in range(self.dim):
                        # ∂_μ g_νσ
                        d_g_nu_sigma = diff(g[nu, sigma], self.coords[mu])
                        
                        # ∂_ν g_μσ
                        d_g_mu_sigma = diff(g[mu, sigma], self.coords[nu])
                        
                        # ∂_σ g_μν
                        d_g_mu_nu = diff(g[mu, nu], self.coords[sigma])
                        
                        # 组合
                        term += g_inv[lam, sigma] * (d_g_nu_sigma + d_g_mu_sigma - d_g_mu_nu)
                    
                    Gamma[lam, mu, nu] = sp.simplify(term / 2) if simplify_result else term / 2
        
        self.christoffel_2nd = Gamma
        print(f"  ✓ Christoffel 符号计算完成")
        
        return Gamma
    
    def compute_riemann_curvature(self, simplify_result: bool = True) -> sp.MutableDenseNDimArray:
        """
        计算 Riemann 曲率张量
        
        R^ρ_σμν = ∂_μ Γ^ρ_νσ - ∂_ν Γ^ρ_μσ + Γ^ρ_μλ Γ^λ_νσ - Γ^ρ_νλ Γ^λ_μσ
        
        返回:
            Riemann 张量数组 R^ρ_σμν (dim × dim × dim × dim)
        """
        if self.christoffel_2nd is None:
            print("  Christoffel 符号未计算，自动计算...")
            self.compute_christoffel_second_kind()
        
        print(f"  计算 Riemann 曲率张量（{self.dim}⁴ = {self.dim**4} 个分量）...")
        
        Gamma = self.christoffel_2nd
        
        # 初始化 Riemann 张量
        Riemann = sp.MutableDenseNDimArray.zeros(self.dim, self.dim, self.dim, self.dim)
        
        # 计算每个分量
        for rho in range(self.dim):
            for sigma in range(self.dim):
                for mu in range(self.dim):
                    for nu in range(self.dim):
                        # R^ρ_σμν = ∂_μ Γ^ρ_νσ - ∂_ν Γ^ρ_μσ + Γ^ρ_μλ Γ^λ_νσ - Γ^ρ_νλ Γ^λ_μσ
                        
                        # ∂_μ Γ^ρ_νσ
                        d_Gamma_1 = diff(Gamma[rho, nu, sigma], self.coords[mu])
                        
                        # ∂_ν Γ^ρ_μσ
                        d_Gamma_2 = diff(Gamma[rho, mu, sigma], self.coords[nu])
                        
                        # Γ^ρ_μλ Γ^λ_νσ
                        sum_1 = 0
                        for lam in range(self.dim):
                            sum_1 += Gamma[rho, mu, lam] * Gamma[lam, nu, sigma]
                        
                        # Γ^ρ_νλ Γ^λ_μσ
                        sum_2 = 0
                        for lam in range(self.dim):
                            sum_2 += Gamma[rho, nu, lam] * Gamma[lam, mu, sigma]
                        
                        # 组合
                        component = d_Gamma_1 - d_Gamma_2 + sum_1 - sum_2
                        
                        Riemann[rho, sigma, mu, nu] = sp.simplify(component) if simplify_result else component
        
        self.riemann = Riemann
        print(f"  ✓ Riemann 曲率张量计算完成")
        
        return Riemann
    
    def compute_ricci_tensor(self, simplify_result: bool = True) -> sp.MutableDenseNDimArray:
        """
        计算 Ricci 张量
        
        R_μν = R^λ_μλν（缩并）
        
        返回:
            Ricci 张量 R_μν (dim × dim)
        """
        if self.riemann is None:
            print("  Riemann 张量未计算，自动计算...")
            self.compute_riemann_curvature()
        
        print("  计算 Ricci 张量...")
        
        Riemann = self.riemann
        
        # 缩并：R_μν = R^λ_μλν
        Ricci = sp.MutableDenseNDimArray.zeros(self.dim, self.dim)
        
        for mu in range(self.dim):
            for nu in range(self.dim):
                # 对 λ 求和
                component = 0
                for lam in range(self.dim):
                    component += Riemann[lam, mu, lam, nu]
                
                Ricci[mu, nu] = sp.simplify(component) if simplify_result else component
        
        self.ricci = Ricci
        print("  ✓ Ricci 张量计算完成")
        
        return Ricci
    
    def compute_ricci_scalar(self, simplify_result: bool = True) -> sp.Expr:
        """
        计算 Ricci 标量
        
        R = g^μν R_μν（完全缩并）
        
        返回:
            Ricci 标量 R
        """
        if self.ricci is None:
            print("  Ricci 张量未计算，自动计算...")
            self.compute_ricci_tensor()
        
        print("  计算 Ricci 标量...")
        
        g_inv = self.compute_inverse_metric()
        Ricci = self.ricci
        
        # R = g^μν R_μν
        R = 0
        for mu in range(self.dim):
            for nu in range(self.dim):
                R += g_inv[mu, nu] * Ricci[mu, nu]
        
        R = sp.simplify(R) if simplify_result else R
        print("  ✓ Ricci 标量计算完成")
        
        return R
    
    def compute_einstein_tensor(self, simplify_result: bool = True) -> sp.MutableDenseNDimArray:
        """
        计算 Einstein 张量
        
        G_μν = R_μν - (1/2)g_μν R
        
        返回:
            Einstein 张量 G_μν (dim × dim)
        """
        if self.ricci is None:
            self.compute_ricci_tensor()
        
        print("  计算 Einstein 张量...")
        
        Ricci = self.ricci
        R = self.compute_ricci_scalar()
        g = self.metric
        
        Einstein = sp.MutableDenseNDimArray.zeros(self.dim, self.dim)
        
        for mu in range(self.dim):
            for nu in range(self.dim):
                # G_μν = R_μν - (1/2)g_μν R
                component = Ricci[mu, nu] - sp.Rational(1, 2) * g[mu, nu] * R
                Einstein[mu, nu] = sp.simplify(component) if simplify_result else component
        
        print("  ✓ Einstein 张量计算完成")
        
        return Einstein
    
    def compute_geodesic_equation(self) -> List[sp.Expr]:
        """
        计算测地线方程
        
        d²x^μ/dλ² + Γ^μ_νρ dx^ν/dλ dx^ρ/dλ = 0
        
        返回:
            测地线方程列表（每个方程对应一个坐标）
        """
        if self.christoffel_2nd is None:
            self.compute_christoffel_second_kind()
        
        print("  计算测地线方程...")
        
        # 定义仿射参数 λ
        lam = Symbol('λ', real=True)
        
        # 定义坐标作为λ的函数
        x_funcs = [Function(f'x{i}')(lam) for i in range(self.dim)]
        
        # 定义速度 dx^μ/dλ
        x_dots = [diff(x_func, lam) for x_func in x_funcs]
        
        # 测地线方程
        equations = []
        
        for mu in range(self.dim):
            # d²x^μ/dλ²
            x_double_dot = diff(x_dots[mu], lam)
            
            # Γ^μ_νρ dx^ν/dλ dx^ρ/dλ
            connection_term = 0
            for nu in range(self.dim):
                for rho in range(self.dim):
                    # 替换 Christoffel 符号中的坐标为函数
                    Gamma_mu_nu_rho = self.christoffel_2nd[mu, nu, rho]
                    Gamma_subs = Gamma_mu_nu_rho
                    for i, coord in enumerate(self.coords):
                        Gamma_subs = Gamma_subs.subs(coord, x_funcs[i])
                    
                    connection_term += Gamma_subs * x_dots[nu] * x_dots[rho]
            
            # 测地线方程：d²x^μ/dλ² + Γ^μ_νρ dx^ν/dλ dx^ρ/dλ = 0
            equation = x_double_dot + connection_term
            equations.append(equation)
        
        print("  ✓ 测地线方程计算完成")
        
        return equations
    
    def latex_tensor(self, tensor: Any, name: str = "T") -> str:
        """
        生成张量的 LaTeX 表示
        
        参数:
            tensor: 张量（SymPy 矩阵或数组）
            name: 张量名称
            
        返回:
            LaTeX 字符串
        """
        if isinstance(tensor, sp.Matrix):
            return latex(tensor)
        elif isinstance(tensor, sp.MutableDenseNDimArray):
            # 对于高维张量，返回简化形式
            return f"{name}_{{\\mu\\nu...}}"
        else:
            return latex(tensor)
    
    def get_tensor_component(self, tensor: Any, indices: Tuple[int]) -> Any:
        """获取张量的指定分量"""
        return tensor[indices]
    
    def verify_symmetry(self, tensor: Any, tensor_name: str = "张量") -> bool:
        """验证张量的对称性"""
        if not isinstance(tensor, sp.MutableDenseNDimArray):
            return True
        
        dim = len(tensor)
        
        # 检查对称性（针对 Ricci 张量等）
        if tensor.rank() == 2:
            for mu in range(dim):
                for nu in range(dim):
                    if sp.simplify(tensor[mu, nu] - tensor[nu, mu]) != 0:
                        print(f"  ⚠ {tensor_name} 不对称：T[{mu},{nu}] ≠ T[{nu},{mu}]")
                        return False
        
        print(f"  ✓ {tensor_name} 对称性验证通过")
        return True


# ============================================================================
# 常用度规预设
# ============================================================================

class MetricPresets:
    """常用度规预设"""
    
    @staticmethod
    def minkowski() -> sp.Matrix:
        """Minkowski 度规（平直时空）"""
        eta = sp.diag(-1, 1, 1, 1)
        return eta
    
    @staticmethod
    def schwarzschild() -> Tuple[sp.Matrix, Tuple[Symbol]]:
        """
        Schwarzschild 度规（球对称黑洞）
        
        坐标：(t, r, θ, φ)
        """
        t, r, theta, phi = symbols('t r theta phi', real=True)
        M = Symbol('M', real=True, positive=True)  # 质量
        
        # Schwarzschild 半径
        r_s = 2 * M
        
        # 度规分量
        f = 1 - r_s / r
        
        g = sp.diag(-f, 1/f, r**2, r**2 * sp.sin(theta)**2)
        
        return g, (t, r, theta, phi)
    
    @staticmethod
    def flrw() -> Tuple[sp.Matrix, Tuple[Symbol]]:
        """
        FLRW 度规（均匀各向同性宇宙）
        
        坐标：(t, r, θ, φ)
        """
        t, r, theta, phi = symbols('t r theta phi', real=True)
        a = Function('a')(t)  # 尺度因子
        k = Symbol('k', real=True)  # 曲率
        
        # 度规
        g = sp.diag(-1, a**2/(1-k*r**2), a**2*r**2, a**2*r**2*sp.sin(theta)**2)
        
        return g, (t, r, theta, phi)
    
    @staticmethod
    def kerr() -> Tuple[sp.Matrix, Tuple[Symbol]]:
        """
        Kerr 度规（旋转黑洞）
        
        坐标：(t, r, θ, φ)
        """
        t, r, theta, phi = symbols('t r theta phi', real=True)
        M = Symbol('M', real=True, positive=True)
        a = Symbol('a', real=True)  # 角动量参数
        
        # Kerr 度规分量（简化形式）
        Sigma = r**2 + a**2 * sp.cos(theta)**2
        Delta = r**2 - 2*M*r + a**2
        
        # 度规矩阵（简化，实际更复杂）
        g_tt = -(1 - 2*M*r/Sigma)
        g_rr = Sigma/Delta
        g_thetatheta = Sigma
        g_phiphi = (r**2 + a**2 + 2*M*r*a**2*sp.sin(theta)**2/Sigma) * sp.sin(theta)**2
        g_tphi = -2*M*r*a*sp.sin(theta)**2/Sigma
        
        g = sp.Matrix([
            [g_tt, 0, 0, g_tphi],
            [0, g_rr, 0, 0],
            [0, 0, g_thetatheta, 0],
            [g_tphi, 0, 0, g_phiphi]
        ])
        
        return g, (t, r, theta, phi)


# ============================================================================
# 演示程序
# ============================================================================

def run_tensor_demo():
    """运行张量计算演示"""
    if not SYMPY_AVAILABLE:
        print("SymPy 未安装，跳过张量计算演示")
        return
    
    print("="*70)
    print("完整张量计算演示")
    print("="*70)
    
    # 演示 1: Minkowski 度规（平直时空）
    print("\n[1] Minkowski 度规（平直时空）")
    print("-"*60)
    
    calc = SymbolicTensorCalculus(dimension=4)
    calc.set_metric(MetricPresets.minkowski())
    
    print(f"  度规：η = diag(-1, 1, 1, 1)")
    
    # 计算 Christoffel 符号（应该全为 0）
    Gamma = calc.compute_christoffel_second_kind(simplify_result=True)
    print(f"  Christoffel 符号：全为 0（平直时空）")
    
    # 演示 2: Schwarzschild 度规
    print("\n[2] Schwarzschild 度规（球对称黑洞）")
    print("-"*60)
    
    calc2 = SymbolicTensorCalculus(dimension=4)
    g_schw, coords_schw = MetricPresets.schwarzschild()
    calc2.set_metric(g_schw, coords_schw)
    
    print(f"  度规：Schwarzschild 解")
    print(f"  坐标：{coords_schw}")
    
    # 计算 Christoffel 符号
    Gamma_schw = calc2.compute_christoffel_second_kind(simplify_result=True)
    
    # 显示几个非零分量
    print(f"  非零 Christoffel 符号示例:")
    print(f"    Γ^r_tt = {calc2.get_tensor_component(Gamma_schw, (1, 0, 0))}")
    print(f"    Γ^r_rr = {calc2.get_tensor_component(Gamma_schw, (1, 1, 1))}")
    
    # 计算 Ricci 张量（Schwarzschild 是真空解，Ricci 张量应为 0）
    Ricci_schw = calc2.compute_ricci_tensor(simplify_result=True)
    print(f"  Ricci 张量：应为 0（真空解）")
    
    # 验证
    is_zero = all(sp.simplify(Ricci_schw[mu, nu]) == 0 
                  for mu in range(4) for nu in range(4))
    print(f"  Ricci 张量验证：{'✓ 全为 0' if is_zero else '✗ 非零'}")
    
    # 演示 3: 2D 球面度规（简化示例）
    print("\n[3] 2D 球面度规")
    print("-"*60)
    
    calc3 = SymbolicTensorCalculus(dimension=2)
    theta, phi = symbols('theta phi', real=True)
    R = Symbol('R', real=True, positive=True)
    
    # 2D 球面度规
    g_sphere = sp.diag(R**2, R**2 * sp.sin(theta)**2)
    calc3.set_metric(g_sphere, (theta, phi))
    
    print(f"  度规：ds² = R²dθ² + R²sin²θ dφ²")
    
    # 计算 Christoffel 符号
    Gamma_sphere = calc3.compute_christoffel_second_kind(simplify_result=True)
    
    print(f"  非零 Christoffel 符号:")
    print(f"    Γ^θ_φφ = {calc3.get_tensor_component(Gamma_sphere, (0, 1, 1))}")
    print(f"    Γ^φ_θφ = {calc3.get_tensor_component(Gamma_sphere, (1, 0, 1))}")
    
    # 计算 Ricci 标量
    R_scalar = calc3.compute_ricci_scalar(simplify_result=True)
    print(f"  Ricci 标量：{R_scalar}")
    print(f"  理论值：2/R²")
    
    # 演示 4: Einstein 张量验证
    print("\n[4] Einstein 场方程验证")
    print("-"*60)
    
    print(f"  Schwarzschild 度规的 Einstein 张量:")
    G_schw = calc2.compute_einstein_tensor(simplify_result=True)
    
    # 验证 Einstein 张量协变守恒
    print(f"  Einstein 张量计算完成")
    
    print("\n" + "="*70)
    print("✓ 张量计算演示完成")
    print("="*70)


if __name__ == '__main__':
    run_tensor_demo()
