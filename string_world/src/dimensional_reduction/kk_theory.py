"""
维度约化 - Kaluza-Klein 理论模块

Kaluza-Klein 理论通过紧致化额外维度，从高维理论得到低维物理。

核心思想:
- 高维场可以展开为 KK 塔
- KK 模式质量：m_n² = n²/R²
- 零模 (n=0) 对应低维物理
- 激发态 (n≠0) 是重粒子

经典 KK 紧致化:
- 5D → 4D: 得到引力 + 电磁场
- 11D → 4D: M 理论紧致化
- 10D → 4D: 弦理论紧致化
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
from numpy.typing import NDArray


@dataclass
class KKMode:
    """
    KK 模式类
    
    描述单个 KK 激发态
    
    属性:
        mode_number: KK 量子数 n
        mass: KK 模式质量
        spin: 自旋
        charge: 荷 (如电荷)
    """
    
    mode_number: int
    mass: float
    spin: float = 0.0
    charge: float = 0.0
    
    def __post_init__(self):
        """初始化后处理"""
        # 确保模式数是整数
        self.mode_number = int(self.mode_number)
    
    @classmethod
    def from_compactification_radius(cls,
                                    n: int,
                                    radius: float,
                                    spin: float = 0.0,
                                    charge: float = 0.0) -> 'KKMode':
        """
        从紧致化半径创建 KK 模式
        
        参数:
            n: KK 量子数
            radius: 紧致化半径 R
            spin: 自旋
            charge: 电荷
        
        返回:
            KKMode 对象
        """
        # KK 质量：m_n = |n|/R
        mass = np.abs(n) / radius
        
        return cls(mode_number=n, mass=mass, spin=spin, charge=charge)
    
    def is_zero_mode(self) -> bool:
        """检查是否为零模"""
        return self.mode_number == 0
    
    def get_energy_scale(self) -> float:
        """获取能量标度"""
        return self.mass


@dataclass
class KKTower:
    """
    KK 塔类
    
    描述完整的 KK 激发谱
    
    属性:
        base_mass: 基础质量 (零模质量)
        compactification_radius: 紧致化半径
        max_mode: 最大模式数
        modes: KK 模式列表
    """
    
    compactification_radius: float
    base_mass: float = 0.0
    max_mode: int = 10
    modes: List[KKMode] = field(default_factory=list)
    
    def __post_init__(self):
        """初始化后处理"""
        if not self.modes:
            self.generate_tower()
    
    def generate_tower(self) -> List[KKMode]:
        """
        生成 KK 塔
        
        返回:
            KK 模式列表
        """
        self.modes = []
        
        # 零模
        zero_mode = KKMode(
            mode_number=0,
            mass=self.base_mass,
            spin=0.0
        )
        self.modes.append(zero_mode)
        
        # 激发态
        for n in range(1, self.max_mode + 1):
            # 正负模式质量相同
            mass = np.sqrt(self.base_mass**2 + (n / self.compactification_radius)**2)
            
            mode_plus = KKMode(mode_number=n, mass=mass)
            mode_minus = KKMode(mode_number=-n, mass=mass)
            
            self.modes.extend([mode_plus, mode_minus])
        
        return self.modes
    
    def get_mass_spectrum(self) -> NDArray:
        """
        获取质量谱
        
        返回:
            质量数组
        """
        return np.array([mode.mass for mode in self.modes])
    
    def get_mass_gap(self) -> float:
        """
        获取质量间隙
        
        返回:
            第一激发态与零模的质量差
        """
        if len(self.modes) < 2:
            return 0.0
        
        return self.modes[1].mass - self.modes[0].mass
    
    def get_effective_number_of_states(self,
                                       energy_scale: float) -> int:
        """
        获取给定能量标度下的有效状态数
        
        参数:
            energy_scale: 能量标度
        
        返回:
            可访问的状态数
        """
        count = 0
        for mode in self.modes:
            if mode.mass <= energy_scale:
                count += 1
        
        return count
    
    def display_spectrum(self) -> None:
        """显示 KK 谱"""
        print("=" * 60)
        print("KK 塔谱")
        print("=" * 60)
        print(f"紧致化半径：R = {self.compactification_radius}")
        print(f"零模质量：m_0 = {self.base_mass}")
        print(f"质量间隙：Δm = {self.get_mass_gap():.4f}")
        print(f"总模式数：{len(self.modes)}")
        
        print(f"\n前 10 个模式:")
        for i, mode in enumerate(self.modes[:10]):
            print(f"  n={mode.mode_number:3d}: m = {mode.mass:.4f}")
        
        print("=" * 60 + "\n")


@dataclass
class KKTheory:
    """
    Kaluza-Klein 理论类
    
    统一描述维度约化的各个方面
    
    属性:
        higher_dimension: 高维维度 D
        lower_dimension: 低维维度 d
        compact_dimensions: 紧致维度数 D-d
        compactification_type: 紧致化类型
    """
    
    higher_dimension: int = 5
    lower_dimension: int = 4
    compact_dimensions: int = 1
    compactification_type: str = 'circle'  # circle, torus, sphere
    
    # 紧致化参数
    compactification_radii: Optional[NDArray] = None
    
    # KK 塔
    kk_towers: List[KKTower] = field(default_factory=list)
    
    def __post_init__(self):
        """初始化后处理"""
        if self.compact_dimensions != self.higher_dimension - self.lower_dimension:
            self.compact_dimensions = self.higher_dimension - self.lower_dimension
        
        if self.compactification_radii is None:
            # 默认所有半径为 1
            self.compactification_radii = np.ones(self.compact_dimensions)
    
    @classmethod
    def from_5d_to_4d(cls, radius: float = 1.0) -> 'KKTheory':
        """
        创建 5D→4D KK 理论
        
        参数:
            radius: 圆周紧致化半径
        
        返回:
            KKTheory 对象
        """
        theory = cls(
            higher_dimension=5,
            lower_dimension=4,
            compactification_type='circle'
        )
        theory.compactification_radii = np.array([radius])
        return theory
    
    @classmethod
    def from_11d_to_4d(cls,
                      compactification_scheme: str = 'calabi_yau') -> 'KKTheory':
        """
        创建 11D→4D KK 理论 (M 理论紧致化)
        
        参数:
            compactification_scheme: 紧致化方案
        
        返回:
            KKTheory 对象
        """
        theory = cls(
            higher_dimension=11,
            lower_dimension=4,
            compact_dimensions=7,
            compactification_type=compactification_scheme
        )
        
        # 典型紧致化半径
        if compactification_scheme == 'calabi_yau':
            theory.compactification_radii = np.ones(7) * 0.1
        elif compactification_scheme == 'g2':
            theory.compactification_radii = np.ones(7) * 0.1
        
        return theory
    
    def compute_kk_masses(self,
                         field_type: str = 'scalar') -> KKTower:
        """
        计算 KK 质量谱
        
        参数:
            field_type: 场类型 ('scalar', 'fermion', 'vector')
        
        返回:
            KK 塔对象
        """
        # 对于多紧致维，质量公式:
        # m_n² = m_0² + Σ_i (n_i/R_i)²
        
        tower = KKTower(
            compactification_radius=self.compactification_radii[0],
            max_mode=10
        )
        
        tower.generate_tower()
        self.kk_towers.append(tower)
        
        return tower
    
    def get_effective_coupling(self,
                              higher_dim_coupling: float,
                              compactification_volume: float) -> float:
        """
        计算有效耦合常数
        
        关系:
        g_d² = g_D² / V_compact
        
        参数:
            higher_dim_coupling: 高维耦合常数
            compactification_volume: 紧致化体积
        
        返回:
            低维有效耦合
        """
        return higher_dim_coupling / np.sqrt(compactification_volume)
    
    def compute_compactification_volume(self) -> float:
        """
        计算紧致化体积
        
        对于环面紧致化:
        V = (2πR_1) × (2πR_2) × ... × (2πR_n)
        
        返回:
            紧致化体积
        """
        # 每个圆周的体积是 2πR
        volume = np.prod(2 * np.pi * self.compactification_radii)
        
        return volume
    
    def get_effective_field_theory(self) -> Dict[str, Any]:
        """
        获取有效场论信息
        
        返回:
            有效场论字典
        """
        return {
            'dimension': self.lower_dimension,
            'compactification_volume': self.compute_compactification_volume(),
            'kk_scale': 1.0 / self.compactification_radii[0],
            'number_of_kk_towers': len(self.kk_towers),
            'field_content': 'depends on higher-dim theory'
        }
    
    def analyze_gauge_symmetry(self) -> Dict[str, Any]:
        """
        分析规范对称性
        
        KK 紧致化产生规范对称性:
        - 5D 引力 → 4D 引力 + U(1) 规范场
        - 更高维 → 更大规范群
        
        返回:
            规范对称性信息
        """
        if self.compactification_type == 'circle':
            gauge_group = 'U(1)'
        elif self.compactification_type == 'torus':
            n = self.compact_dimensions
            gauge_group = f'U(1)^{n}'
        elif self.compactification_type == 'sphere':
            gauge_group = 'SO(n+1)'  # 简化
        else:
            gauge_group = 'unknown'
        
        return {
            'gauge_group': gauge_group,
            'origin': 'isometry of compact space',
            'kk_vector_fields': self.compact_dimensions
        }
    
    def display_properties(self) -> None:
        """显示 KK 理论性质"""
        print("=" * 60)
        print("Kaluza-Klein 理论")
        print("=" * 60)
        print(f"维度约化：{self.higher_dimension}D → {self.lower_dimension}D")
        print(f"紧致维度数：{self.compact_dimensions}")
        print(f"紧致化类型：{self.compactification_type}")
        print(f"紧致化半径：{self.compactification_radii}")
        
        # 体积
        volume = self.compute_compactification_volume()
        print(f"\n紧致化体积：V = {volume:.4f}")
        
        # KK 标度
        kk_scale = 1.0 / self.compactification_radii[0]
        print(f"KK 标度：M_KK = {kk_scale:.4f}")
        
        # 规范对称性
        gauge = self.analyze_gauge_symmetry()
        print(f"\n规范对称性:")
        print(f"  规范群：{gauge['gauge_group']}")
        print(f"  来源：{gauge['origin']}")
        
        # 有效场论
        eft = self.get_effective_field_theory()
        print(f"\n有效场论:")
        print(f"  维度：{eft['dimension']}D")
        print(f"  KK 塔数：{eft['number_of_kk_towers']}")
        
        print("=" * 60 + "\n")


def create_kk_mode(n: int, radius: float) -> KKMode:
    """创建 KK 模式"""
    return KKMode.from_compactification_radius(n, radius)


def create_kk_tower(radius: float, max_n: int = 10) -> KKTower:
    """创建 KK 塔"""
    return KKTower(compactification_radius=radius, max_mode=max_n)


def create_kk_theory(high_d: int, low_d: int, radii: NDArray) -> KKTheory:
    """创建 KK 理论"""
    return KKTheory(
        higher_dimension=high_d,
        lower_dimension=low_d,
        compactification_radii=radii
    )
