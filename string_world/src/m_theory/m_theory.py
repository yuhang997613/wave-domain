"""
M 理论核心类

M 理论是弦理论的非微扰完成，统一了所有 5 种超弦理论。

关键特性:
- 11 维时空
- 唯一已知的自洽量子引力理论
- 包含 M2 和 M5 膜
- 低能极限是 11 维超引力
- 通过紧致化联系所有弦理论
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
from numpy.typing import NDArray

from .supergravity import Supergravity11D
from .brane import M2Brane, M5Brane
from .duality import DualityNetwork, S_Duality, T_Duality, U_Duality
from .superalgebra import SUSYAlgebra


@dataclass
class MTheoryVacuum:
    """
    M 理论真空
    
    描述 M 理论的不同真空态，包括：
    - 平直 11 维 Minkowski 时空
    - 紧致化真空 (Calabi-Yau, G2 流形等)
    - AdS 真空
    """
    
    # 真空类型
    vacuum_type: str = 'flat_11d'
    
    # 几何参数
    dimension: int = 11
    compactification: Optional[str] = None
    
    # 背景场
    background_fields: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """初始化后处理"""
        if self.compactification:
            self.vacuum_type = f'compactified_{self.compactification}'
    
    def get_geometry(self) -> Dict[str, Any]:
        """
        获取几何信息
        
        返回:
            几何字典
        """
        if self.vacuum_type == 'flat_11d':
            return {
                'metric': 'η_{μν} = diag(-1, 1, 1, ..., 1)',
                'curvature': 0,
                'holonomy': 'trivial',
                'supersymmetry': 32  # 最大超对称
            }
        elif 'calabi_yau' in self.vacuum_type:
            return {
                'metric': 'Calabi-Yau 度量',
                'curvature': 'Ricci-flat',
                'holonomy': 'SU(3)',
                'supersymmetry': 4,  # N=1 in 4D
                'hodge_numbers': '(h^{1,1}, h^{2,1})'
            }
        elif 'g2' in self.vacuum_type:
            return {
                'metric': 'G2 度量',
                'curvature': 'Ricci-flat',
                'holonomy': 'G2',
                'supersymmetry': 4,  # N=1 in 4D
                'dimension': '7 (compact)'
            }
        elif 'ads' in self.vacuum_type:
            return {
                'metric': 'AdS_{d} × S^{11-d}',
                'curvature': 'negative',
                'cosmological_constant': '< 0',
                'supersymmetry': 'depends on radius'
            }
        
        return {}
    
    def get_effective_theory(self) -> str:
        """
        获取有效理论
        
        返回:
            有效理论描述
        """
        if self.vacuum_type == 'flat_11d':
            return '11 维超引力'
        elif 'calabi_yau_3' in self.vacuum_type:
            return '4D N=1 超引力 + 物质场'
        elif 'g2' in self.vacuum_type:
            return '4D N=1 超引力'
        elif 'ads_4' in self.vacuum_type:
            return '3D CFT (通过 AdS/CFT)'
        
        return '未知有效理论'


@dataclass
class Compactification:
    """
    紧致化方案
    
    描述如何从 11 维 M 理论得到低维物理
    
    常见方案:
    - S¹ 紧致化 → IIA 弦理论
    - S¹/Z₂ 紧致化 → Hořava-Witten 理论
    - Calabi-Yau 3 折紧致化 → 4D N=1
    - G2 流形紧致化 → 4D N=1
    """
    
    # 紧致化流形
    manifold: str = ''
    
    # 维度
    compact_dim: int = 0
    noncompact_dim: int = 4
    
    # 模参数
    moduli: Dict[str, float] = field(default_factory=dict)
    
    def __post_init__(self):
        """初始化后处理"""
        if not self.manifold:
            if self.compact_dim == 1:
                self.manifold = 'S¹'
            elif self.compact_dim == 7:
                self.manifold = 'G2'
    
    @classmethod
    def on_circle(cls, radius: float = 1.0) -> 'Compactification':
        """
        圆周紧致化
        
        参数:
            radius: 圆周半径
        
        返回:
            Compactification 对象
        """
        comp = cls(manifold='S¹', compact_dim=1, noncompact_dim=10)
        comp.moduli['radius'] = radius
        return comp
    
    @classmethod
    def on_calabi_yau(cls, 
                     h11: float = 1.0,
                     h21: float = 101.0) -> 'Compactification':
        """
        Calabi-Yau 紧致化
        
        参数:
            h11: Hodge 数 h^{1,1}
            h21: Hodge 数 h^{2,1}
        
        返回:
            Compactification 对象
        """
        comp = cls(manifold='Calabi-Yau 3-fold', compact_dim=6, noncompact_dim=4)
        comp.moduli['h11'] = h11
        comp.moduli['h21'] = h21
        return comp
    
    @classmethod
    def on_g2_manifold(cls) -> 'Compactification':
        """G2 流形紧致化"""
        return cls(manifold='G2', compact_dim=7, noncompact_dim=4)
    
    def get_spectrum(self) -> Dict[str, Any]:
        """
        获取紧致化后的粒子谱
        
        返回:
            粒子谱字典
        """
        if self.manifold == 'S¹':
            return {
                'graviton': '10D N=1 超引力',
                'dilaton': '来自 g_{11,11}',
                'R-R 1-form': '来自 g_{μ,11}',
                'theory': 'IIA 弦理论'
            }
        elif 'calabi_yau' in self.manifold.lower():
            return {
                'graviton': '4D N=1',
                'vector_multiplets': f'h^{1,1} = {self.moduli.get("h11", 0)}',
                'chiral_multiplets': f'h^{2,1} = {self.moduli.get("h21", 0)}',
                'gauge_group': 'depends on CY geometry'
            }
        elif self.manifold == 'G2':
            return {
                'graviton': '4D N=1',
                'vector_multiplets': 'b2 (2-forms)',
                'chiral_multiplets': 'b3 (3-forms)',
                'gauge_group': 'from ADE singularities'
            }
        
        return {}
    
    def get_moduli_space(self) -> str:
        """
        获取模空间
        
        返回:
            模空间描述
        """
        if self.manifold == 'S¹':
            return 'ℝ⁺ (半径参数)'
        elif 'calabi_yau' in self.manifold.lower():
            h11 = self.moduli.get('h11', 0)
            h21 = self.moduli.get('h21', 0)
            return (
                f'Kähler 模空间：dim = {h11}\n'
                f'复结构模空间：dim = {h21}\n'
                f'总模数：{h11 + h21}'
            )
        elif self.manifold == 'G2':
            return 'G2 模空间：dim = b3 (3-form 形变)'
        
        return '未知模空间'


@dataclass
class MTheory:
    """
    M 理论核心类
    
    统一描述 M 理论的各个方面
    
    属性:
        dimension: 时空维度 (11)
        supersymmetry: 超对称数 (32)
        vacuum: 真空态
        compactification: 紧致化方案
    """
    
    # 基本参数
    dimension: int = 11
    supersymmetry: int = 32  # N=1 in 11D has 32 supercharges
    
    # 物理对象
    vacuum: Optional[MTheoryVacuum] = None
    compactification: Optional[Compactification] = None
    supergravity: Optional[Supergravity11D] = None
    
    # 膜
    m2_branes: List[M2Brane] = field(default_factory=list)
    m5_branes: List[M5Brane] = field(default_factory=list)
    
    # 对偶性
    duality_network: Optional[DualityNetwork] = None
    
    def __post_init__(self):
        """初始化后处理"""
        if self.vacuum is None:
            self.vacuum = MTheoryVacuum()
        
        if self.supergravity is None:
            self.supergravity = Supergravity11D()
        
        if self.duality_network is None:
            self.duality_network = DualityNetwork()
        
        # 默认创建一个 M2 膜和一个 M5 膜
        if not self.m2_branes:
            self.m2_branes = [M2Brane.create_bps_solution()]
        if not self.m5_branes:
            self.m5_branes = [M5Brane.create_bps_solution()]
    
    @classmethod
    def create_flat_vacuum(cls) -> 'MTheory':
        """创建平直时空的 M 理论"""
        return cls(vacuum=MTheoryVacuum(vacuum_type='flat_11d'))
    
    @classmethod
    def create_compactified_on_circle(cls, radius: float = 1.0) -> 'MTheory':
        """
        创建圆周紧致化的 M 理论
        
        这联系到 IIA 弦理论
        
        参数:
            radius: 圆周半径
        
        返回:
            MTheory 对象
        """
        mtheory = cls()
        mtheory.compactification = Compactification.on_circle(radius)
        mtheory.vacuum = MTheoryVacuum(
            vacuum_type='compactified_circle',
            compactification='circle'
        )
        return mtheory
    
    @classmethod
    def create_calabi_yau_compactification(cls,
                                          h11: float = 1.0,
                                          h21: float = 101.0) -> 'MTheory':
        """
        创建 Calabi-Yau 紧致化
        
        参数:
            h11: Hodge 数 h^{1,1}
            h21: Hodge 数 h^{2,1}
        
        返回:
            MTheory 对象
        """
        mtheory = cls(dimension=4)  # 4D 有效理论
        mtheory.compactification = Compactification.on_calabi_yau(h11, h21)
        mtheory.vacuum = MTheoryVacuum(
            vacuum_type='compactified_calabi_yau',
            compactification='calabi_yau'
        )
        return mtheory
    
    def get_low_energy_limit(self) -> str:
        """
        获取低能极限理论
        
        返回:
            低能理论描述
        """
        if self.vacuum.vacuum_type == 'flat_11d':
            return '11 维超引力'
        elif self.compactification and self.compactification.manifold == 'S¹':
            return '10D IIA 超引力'
        elif self.compactification and 'calabi_yau' in self.compactification.manifold.lower():
            return '4D N=1 超引力 + 物质场'
        
        return '未知低能理论'
    
    def get_string_theory_limit(self) -> Dict[str, str]:
        """
        获取弦理论极限
        
        返回:
            弦理论描述
        """
        limits = {}
        
        # IIA 极限
        if self.compactification and self.compactification.manifold == 'S¹':
            limits['IIA'] = {
                'relation': 'M 理论在 S¹ 上',
                'coupling': 'g_s = (R_{11}/l_p)^{3/2}',
                'string_length': 'l_s = l_p (l_p/R_{11})^{1/2}'
            }
        
        # IIB 极限 (通过 T² 紧致化)
        limits['IIB'] = {
            'relation': 'M 理论在 T² 上',
            'coupling': 'g_s = R_2/R_1',
            'axion': 'C₀ = C_{01}'
        }
        
        return limits
    
    def count_bps_states(self) -> Dict[str, int]:
        """
        计算 BPS 态数量
        
        返回:
            BPS 态字典
        """
        return {
            '1/2 BPS (M2)': len(self.m2_branes),
            '1/2 BPS (M5)': len(self.m5_branes),
            'total_bps': len(self.m2_branes) + len(self.m5_branes),
            'preserved_susy_per_state': 16  # 32/2
        }
    
    def get_anomalies(self) -> Dict[str, Any]:
        """
        获取反常信息
        
        返回:
            反常字典
        """
        return {
            'gravitational_anomaly': 'cancelled by inflow from M5',
            'gauge_anomaly': 'depends on compactification',
            'global_anomaly': 'Witten SU(2) anomaly in 4D'
        }
    
    def get_partition_function(self, 
                              temperature: float = 1.0) -> complex:
        """
        计算配分函数 (简化)
        
        参数:
            temperature: 温度
        
        返回:
            配分函数
        """
        # 简化计算
        # 实际应包含所有激发态的贡献
        
        beta = 1.0 / temperature
        
        # 引力子贡献
        Z_graviton = np.exp(-beta * 0.0)  # 零模
        
        # 膜贡献
        Z_branes = 1.0
        for m2 in self.m2_branes:
            Z_branes *= np.exp(-beta * m2.tension)
        for m5 in self.m5_branes:
            Z_branes *= np.exp(-beta * m5.tension)
        
        return Z_graviton * Z_branes
    
    def display_properties(self) -> None:
        """显示 M 理论性质"""
        print("=" * 60)
        print("M 理论性质")
        print("=" * 60)
        print(f"时空维度：{self.dimension}")
        print(f"超对称：{self.supersymmetry} 个超荷")
        print(f"真空：{self.vacuum.vacuum_type}")
        print(f"低能极限：{self.get_low_energy_limit()}")
        
        if self.compactification:
            print(f"\n紧致化：{self.compactification.manifold}")
            print(f"紧致维度：{self.compactification.compact_dim}")
            print(f"非紧致维度：{self.compactification.noncompact_dim}")
        
        print(f"\n膜内容:")
        print(f"  M2 膜：{len(self.m2_branes)}个")
        print(f"  M5 膜：{len(self.m5_branes)}个")
        
        print(f"\nBPS 态:")
        bps_count = self.count_bps_states()
        print(f"  总 BPS 态：{bps_count['total_bps']}")
        print(f"  每个态保持超对称：{bps_count['preserved_susy_per_state']}/32")
        
        print("\n对偶性网络:")
        print(self.duality_network.visualize_web())
        print("=" * 60 + "\n")


def create_m_theory() -> MTheory:
    """创建 M 理论对象"""
    return MTheory()


def m_theory_on_circle(radius: float = 1.0) -> MTheory:
    """创建圆周紧致化的 M 理论"""
    return MTheory.create_compactified_on_circle(radius)


def m_theory_on_calabi_yau(h11: float = 1.0, 
                          h21: float = 101.0) -> MTheory:
    """创建 Calabi-Yau 紧致化的 M 理论"""
    return MTheory.create_calabi_yau_compactification(h11, h21)
