"""
维度约化 - 有效作用量模块

有效作用量是维度约化后得到的低维理论的作用量。

一般形式:
S_eff = ∫ d^d x √(-g_d) [L_gravity + L_matter + L_moduli]

其中:
- L_gravity: 引力部分 (Einstein-Hilbert 项)
- L_matter: 物质场 (规范场，费米子)
- L_moduli: 模场 (体积模，形状模)

从 D 维到 d 维:
S_D = (1/2κ_D²) ∫ d^D x √(-g_D) R_D
↓ 维度约化
S_d = (1/2κ_d²) ∫ d^d x √(-g_d) [R_d + ...]
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
from numpy.typing import NDArray


@dataclass
class CompactificationVolume:
    """
    紧致化体积类
    
    描述紧致空间的体积及其动力学
    
    体积模:
    V(x) = ∫ d^{D-d}y √(g_compact)
    
    体积模场出现在低维作用量中:
    L ⊃ -∂_μ V ∂^μ V
    """
    
    # 维度
    total_dimension: int = 10
    compact_dimension: int = 6
    noncompact_dimension: int = 4
    
    # 体积参数
    volume: float = 1.0
    volume_modulus: Optional[float] = None
    
    # 几何参数
    shape_moduli: Dict[str, float] = field(default_factory=dict)
    
    def __post_init__(self):
        """初始化后处理"""
        if self.volume_modulus is None:
            self.volume_modulus = np.log(self.volume)
    
    @classmethod
    def from_radii(cls,
                  radii: NDArray,
                  geometry_type: str = 'torus') -> 'CompactificationVolume':
        """
        从半径计算体积
        
        参数:
            radii: 紧致化半径数组
            geometry_type: 几何类型
        
        返回:
            CompactificationVolume 对象
        """
        n_compact = len(radii)
        volume = cls(total_dimension=n_compact + 4,
                    compact_dimension=n_compact,
                    noncompact_dimension=4)
        
        if geometry_type == 'torus':
            # 环面体积：V = ∏ (2πR_i)
            volume.volume = np.prod(2 * np.pi * radii)
        elif geometry_type == 'sphere':
            # 球体积 (简化)
            R = np.mean(radii)
            volume.volume = 2 * np.pi**((n_compact+1)/2) / np.gamma((n_compact+1)/2) * R**n_compact
        else:
            # 默认
            volume.volume = np.prod(radii)
        
        volume.volume_modulus = np.log(volume.volume)
        
        return volume
    
    def compute_volume_modulus_kinetic_term(self) -> float:
        """
        计算体积模动能项系数
        
        L_kin = -(1/2) (∂φ)²
        其中 φ = ln V
        
        返回:
            动能项系数
        """
        # 归一化因子
        # 对于 D 维到 d 维约化
        normalization = np.sqrt((self.total_dimension - 2) / 
                               ((self.noncompact_dimension - 2) * 
                                (self.total_dimension - self.noncompact_dimension)))
        
        return normalization
    
    def get_weyl_rescaling_factor(self) -> float:
        """
        获取 Weyl 重标度因子
        
        从 D 维度规到 d 维度规需要 Weyl 重标度:
        g_{μν}^{(d)} = V^{2/(d-2)} g_{μν}^{(D)}
        
        返回:
            Weyl 因子
        """
        d = self.noncompact_dimension
        V = self.volume
        
        if d > 2:
            factor = V**(2.0 / (d - 2))
        else:
            factor = 1.0
        
        return factor
    
    def display_properties(self) -> None:
        """显示体积性质"""
        print("=" * 60)
        print("紧致化体积")
        print("=" * 60)
        print(f"总维度：{self.total_dimension}")
        print(f"紧致维度：{self.compact_dimension}")
        print(f"非紧致维度：{self.noncompact_dimension}")
        print(f"体积：V = {self.volume:.4f}")
        print(f"体积模：φ = ln V = {self.volume_modulus:.4f}")
        
        # Weyl 因子
        weyl = self.get_weyl_rescaling_factor()
        print(f"Weyl 重标度因子：Ω = {weyl:.4f}")
        
        # 动能项
        kinetic = self.compute_volume_modulus_kinetic_term()
        print(f"体积模动能项归一化：{kinetic:.4f}")
        
        print("=" * 60 + "\n")


@dataclass
class DimensionalReduction:
    """
    维度约化类
    
    执行从高维到低维的维度约化
    
    约化方案:
    1. 度规分解: g_{MN} → (g_{μν}, A_μ^a, φ^i)
    2. 场展开: Φ(x,y) = Σ_n φ_n(x) Y_n(y)
    3. 积分紧致坐标: ∫ d^{D-d}y
    """
    
    # 维度
    higher_dimension: int = 10
    lower_dimension: int = 4
    
    # 紧致化体积
    compact_volume: Optional[CompactificationVolume] = None
    
    # 耦合常数
    higher_dim_planck_mass: float = 1.0
    lower_dim_planck_mass: Optional[float] = None
    
    def __post_init__(self):
        """初始化后处理"""
        if self.compact_volume is None:
            self.compact_volume = CompactificationVolume(
                total_dimension=self.higher_dimension,
                compact_dimension=self.higher_dimension - self.lower_dimension,
                noncompact_dimension=self.lower_dimension
            )
    
    def compute_effective_planck_mass(self) -> float:
        """
        计算有效 Planck 质量
        
        关系:
        M_Pl,d² = M_Pl,D^{D-2} × V_compact
        
        返回:
            低维 Planck 质量
        """
        D = self.higher_dimension
        d = self.lower_dimension
        V = self.compact_volume.volume
        M_D = self.higher_dim_planck_mass
        
        # M_Pl,d^{d-2} = M_Pl,D^{D-2} × V
        if d > 2:
            M_d = (M_D**(D-2) * V)**(1.0 / (d - 2))
        else:
            M_d = M_D
        
        self.lower_dim_planck_mass = M_d
        return M_d
    
    def reduce_einstein_hilbert_action(self) -> Dict[str, Any]:
        """
        约化 Einstein-Hilbert 作用量
        
        S = (1/2κ_D²) ∫ d^D x √(-g_D) R_D
        ↓
        S = (1/2κ_d²) ∫ d^d x √(-g_d) [R_d + ...]
        
        返回:
            约化后的作用量信息
        """
        # 引力耦合常数关系
        V = self.compact_volume.volume
        kappa_D = np.sqrt(8 * np.pi) / self.higher_dim_planck_mass**(
            (self.higher_dimension - 2) / 2)
        
        # 低维耦合
        kappa_d = kappa_D / np.sqrt(V)
        
        # 额外项
        extra_terms = [
            'volume modulus kinetic term',
            'gauge field kinetic terms',
            'scalar potential from curvature'
        ]
        
        return {
            'action_type': 'Einstein-Hilbert',
            'higher_dim_coupling': kappa_D,
            'lower_dim_coupling': kappa_d,
            'volume_factor': V,
            'extra_terms': extra_terms
        }
    
    def reduce_gauge_field(self,
                          gauge_group: str = 'U(1)') -> Dict[str, Any]:
        """
        约化规范场
        
        高维规范场 A_M 分解为:
        - A_μ: d 维规范场
        - A_m: 标量场 (来自额外维)
        
        参数:
            gauge_group: 规范群
        
        返回:
            约化结果
        """
        n_compact = self.higher_dimension - self.lower_dimension
        
        return {
            'gauge_group': gauge_group,
            'd_dim_gauge_fields': 1,  # 简化
            'scalar_fields': n_compact,  # Wilson lines
            'gauge_coupling': self.compute_gauge_coupling()
        }
    
    def compute_gauge_coupling(self) -> float:
        """
        计算低维规范耦合
        
        关系:
        1/g_d² = V / g_D²
        
        返回:
            规范耦合常数
        """
        # 假设高维耦合为 1
        g_D = 1.0
        V = self.compact_volume.volume
        
        g_d = g_D / np.sqrt(V)
        
        return g_d
    
    def get_kaluza_klein_spectrum(self) -> Dict[str, Any]:
        """
        获取 KK 谱信息
        
        返回:
            KK 谱字典
        """
        # KK 标度
        V = self.compact_volume.volume
        R_eff = V**(1.0 / (self.higher_dimension - self.lower_dimension))
        
        m_KK = 1.0 / R_eff
        
        return {
            'kk_scale': m_KK,
            'mass_formula': f'm_n² = n²/{R_eff:.4f}²',
            'zero_modes': 'massless in d dimensions',
            'excited_modes': 'massive KK tower'
        }
    
    def display_reduction_result(self) -> None:
        """显示维度约化结果"""
        print("=" * 60)
        print(f"维度约化：{self.higher_dimension}D → {self.lower_dimension}D")
        print("=" * 60)
        
        # Planck 质量
        M_d = self.compute_effective_planck_mass()
        print(f"\nPlanck 质量:")
        print(f"  高维：M_{self.higher_dimension} = {self.higher_dim_planck_mass}")
        print(f"  低维：M_{self.lower_dimension} = {M_d:.4f}")
        
        # 作用量约化
        eh_result = self.reduce_einstein_hilbert_action()
        print(f"\nEinstein-Hilbert 作用量约化:")
        print(f"  高维耦合：κ_{self.higher_dimension} = {eh_result['higher_dim_coupling']:.4f}")
        print(f"  低维耦合：κ_{self.lower_dimension} = {eh_result['lower_dim_coupling']:.4f}")
        print(f"  体积因子：V = {eh_result['volume_factor']:.4f}")
        
        # 规范场
        gauge_result = self.reduce_gauge_field()
        print(f"\n规范场约化:")
        print(f"  规范群：{gauge_result['gauge_group']}")
        print(f"  d 维规范场：{gauge_result['d_dim_gauge_fields']}")
        print(f"  标量场：{gauge_result['scalar_fields']}")
        print(f"  规范耦合：g = {gauge_result['gauge_coupling']:.4f}")
        
        # KK 谱
        kk_result = self.get_kaluza_klein_spectrum()
        print(f"\nKK 谱:")
        print(f"  KK 标度：M_KK = {kk_result['kk_scale']:.4f}")
        print(f"  质量公式：{kk_result['mass_formula']}")
        
        print("=" * 60 + "\n")


@dataclass
class EffectiveAction:
    """
    有效作用量类
    
    描述维度约化后的完整低维作用量
    
    S_eff = ∫ d^d x √(-g) [
        M_Pl^{d-2} R
        - (1/2)(∂φ)² - V(φ)
        - (1/4g²) F_{μν}F^{μν}
        + 物质场项
    ]
    """
    
    # 维度
    dimension: int = 4
    
    # 作用量参数
    planck_mass: float = 1.0
    cosmological_constant: float = 0.0
    
    # 场内容
    scalar_fields: List[str] = field(default_factory=list)
    gauge_fields: List[str] = field(default_factory=list)
    fermion_fields: List[str] = field(default_factory=list)
    
    # 耦合
    couplings: Dict[str, float] = field(default_factory=dict)
    
    def __post_init__(self):
        """初始化后处理"""
        if not self.scalar_fields:
            self.scalar_fields = ['volume_modulus', 'dilaton']
        
        if not self.gauge_fields:
            self.gauge_fields = ['U(1)']
    
    def get_gravitational_part(self) -> str:
        """获取引力部分"""
        return (
            f"S_grav = ∫ d^{self.dimension}x √(-g) [\n"
            f"  {self.planck_mass:.2f} M_Pl^{{{self.dimension}-2}} R\n"
            f"  - {self.cosmological_constant:.2f} Λ\n"
            f"]"
        )
    
    def get_scalar_part(self) -> str:
        """获取标量场部分"""
        n_scalars = len(self.scalar_fields)
        return (
            f"S_scalar = ∫ d^{self.dimension}x √(-g) [\n"
            f"  - (1/2) Σ_{{i=1}}^{{{n_scalars}}} (∂φ_{{i}})²\n"
            f"  - V(φ_{{i}})\n"
            f"]"
        )
    
    def get_gauge_part(self) -> str:
        """获取规范场部分"""
        gauge_str = ', '.join(self.gauge_fields)
        g = self.couplings.get('gauge', 1.0)
        
        return (
            f"S_gauge = ∫ d^{self.dimension}x √(-g) [\n"
            f"  - (1/4g²) Σ_{{a}} F_{{μν}}^{{a}} F^{{μν,a}}\n"
            f"  规范群：{gauge_str}\n"
            f"  耦合常数：g = {g:.4f}\n"
            f"]"
        )
    
    def get_full_action(self) -> str:
        """获取完整作用量"""
        parts = [
            "完整有效作用量:",
            "=" * 50,
            self.get_gravitational_part(),
            "",
            self.get_scalar_part(),
            "",
            self.get_gauge_part(),
            "=" * 50
        ]
        
        return '\n'.join(parts)
    
    def display_action(self) -> None:
        """显示作用量"""
        print("=" * 60)
        print(f"{self.dimension}D 有效作用量")
        print("=" * 60)
        print(self.get_full_action())
        print("=" * 60 + "\n")


def create_dimensional_reduction(high_d: int,
                                low_d: int,
                                volume: float = 1.0) -> DimensionalReduction:
    """创建维度约化对象"""
    dr = DimensionalReduction(higher_dimension=high_d, lower_dimension=low_d)
    dr.compact_volume.volume = volume
    dr.compact_volume.volume_modulus = np.log(volume)
    return dr


def create_effective_action(dim: int = 4) -> EffectiveAction:
    """创建有效作用量"""
    return EffectiveAction(dimension=dim)
