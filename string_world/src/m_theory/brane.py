"""
M 理论 - 膜理论模块

M 理论包含两种基本的延展物体：
- M2 膜：2 维空间延展 (2+1 维世界体)
- M5 膜：5 维空间延展 (5+1 维世界体)    

它们是 M 理论的非微扰激发态，对偶于弦理论中的 D 膜。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
from numpy.typing import NDArray


@dataclass
class BraneWorldVolume:
    """
    膜世界体几何
    
    描述膜的内在几何和动力学
    
    属性:
        dimension: 世界体维度 (p+1)
        coordinates: 世界体坐标
        induced_metric: 诱导度规
    """
    
    dimension: int  # p+1 (p 是空间维度)
    coordinates: Optional[NDArray] = None
    induced_metric: Optional[NDArray] = None
    embedding: Optional[NDArray] = None  # 在 11 维时空中的嵌入
    
    def __post_init__(self):
        """初始化后处理"""
        if self.coordinates is None:
            # 参数化坐标 (σ^0, σ^1, ..., σ^p)
            self.coordinates = np.linspace(0, 1, 10)
        
        if self.induced_metric is None:
            # 诱导度规 γ_{ab} = ∂_a X^μ ∂_b X^ν g_{μν}
            self.induced_metric = np.eye(self.dimension)
    
    def compute_induced_metric(self, 
                              spacetime_metric: NDArray,
                              embedding_map: NDArray) -> NDArray:
        """
        计算诱导度规
        
        γ_{ab} = ∂_a X^μ ∂_b X^ν g_{μν}
        
        参数:
            spacetime_metric: 时空度规 g_{μν}
            embedding_map: 嵌入映射 X^μ(σ)
        
        返回:
            诱导度规 γ_{ab}
        """
        # 简化计算
        n_coords = self.dimension
        induced = np.zeros((n_coords, n_coords))
        
        for a in range(n_coords):
            for b in range(n_coords):
                # γ_{ab} = η_{ab} (对于平直嵌入)
                induced[a, b] = -1 if a == b == 0 else (1 if a == b else 0)
        
        self.induced_metric = induced
        return induced
    
    def get_worldvolume_action(self, tension: float) -> complex:
        """
        计算世界体作用量
        
        S = -T_p ∫ d^{p+1}σ √(-det γ)
        
        参数:
            tension: 膜张力 T_p
        
        返回:
            作用量值
        """
        if self.induced_metric is None:
            self.induced_metric = np.eye(self.dimension)
        
        # Nambu-Goto 作用量
        det_gamma = np.linalg.det(self.induced_metric)
        
        if det_gamma < 0:
            action = -tension * np.sqrt(-det_gamma)
        else:
            action = -tension * np.sqrt(det_gamma) * 1j  # 类空
        
        return action
    
    def compute_christoffel_symbols(self) -> NDArray:
        """
        计算 Christoffel 符号
        
        Γ^a_{bc} = (1/2) γ^{ad} (∂_b γ_{dc} + ∂_c γ_{db} - ∂_d γ_{bc})
        
        返回:
            Christoffel 符号
        """
        # 简化：假设度规是常数，Γ=0
        return np.zeros((self.dimension, self.dimension, self.dimension))


@dataclass
class M2Brane:
    """
    M2 膜 - 2 维空间延展的膜
    
    性质:
    - 世界体维度：2+1 = 3 维
    - 耦合到 3-形式场 A₃
    - 张力：T_{M2} = 1/(2π l_p²)
    - BPS 态，保持 1/2 超对称
    
    作用量:
    S = -T_{M2} ∫ d³σ √(-det γ) + T_{M2} ∫ A₃
    """
    
    # 基本参数
    tension: float = 1.0
    planck_length: float = 1.0
    
    # 世界体
    worldvolume: Optional[BraneWorldVolume] = None
    
    # 位置
    position: Optional[NDArray] = None
    orientation: Optional[NDArray] = None
    
    def __post_init__(self):
        """初始化后处理"""
        if self.worldvolume is None:
            self.worldvolume = BraneWorldVolume(dimension=3)  # 2+1 维
        
        if self.position is None:
            # 在 11 维时空中的位置
            self.position = np.zeros(11)
        
        if self.orientation is None:
            # 空间方向
            self.orientation = np.eye(3)
        
        # 计算张力
        self.tension = 1.0 / (2 * np.pi * self.planck_length**2)
    
    @classmethod
    def create_bps_solution(cls) -> 'M2Brane':
        """
        创建 BPS M2 膜解
        
        返回:
            BPS M2 膜对象
        """
        brane = cls()
        brane.worldvolume = BraneWorldVolume(dimension=3)
        return brane
    
    def get_metric_solution(self, 
                           radial_distance: float = 1.0) -> Dict[str, float]:
        """
        获取 M2 膜的引力背景解
        
        度规：
        ds² = H(r)^{-2/3} η_{μν} dx^μ dx^ν + H(r)^{1/3} δ_{ij} dy^i dy^j
        
        其中 H(r) = 1 + (R/r)^6
        
        参数:
            radial_distance: 径向距离 r
        
        返回:
            度规分量
        """
        # 特征半径
        R = (np.pi * self.planck_length**2)**(1/6)
        
        # 调和函数
        H = 1 + (R / radial_distance)**6
        
        # 度规分量
        g_worldvolume = H**(-2/3)  # 沿世界体方向
        g_transverse = H**(1/3)    # 横向方向
        
        return {
            'harmonic_function': H,
            'worldvolume_metric': g_worldvolume,
            'transverse_metric': g_transverse,
            'horizon_radius': R
        }
    
    def compute_charge(self) -> complex:
        """
        计算 M2 膜荷
        
        Q_{M2} = ∫_{S^7} *F₄
        
        返回:
            膜荷
        """
        # 通过通量量子化
        # Q_{M2} = N T_{M2} (N 是整数)
        
        charge = self.tension * 2 * np.pi * self.planck_length**2
        
        return charge
    
    def get_preserved_susy(self) -> int:
        """
        获取保持的超对称数
        
        M2 膜是 1/2 BPS，保持 16 个超对称
        
        返回:
            保持的超对称生成元数
        """
        return 16  # 32/2
    
    def get_effective_action(self) -> str:
        """
        获取有效作用量表达式
        
        返回:
            作用量公式
        """
        return (
            "S_{M2} = -T_{M2} ∫ d³σ √(-det γ_{ab}) + T_{M2} ∫ A₃\n"
            "其中：\n"
            "  - T_{M2} = 1/(2π l_p²)\n"
            "  - γ_{ab} = ∂_a X^μ ∂_b X^ν g_{μν}\n"
            "  - A₃ 是 11 维超引力的 3-形式场"
        )


@dataclass
class M5Brane:
    """
    M5 膜 - 5 维空间延展的膜
    
    性质:
    - 世界体维度：5+1 = 6 维
    - 耦合到 6-形式场 A₆ (A₃ 的对偶)
    - 张力：T_{M5} = 1/((2π)^5 l_p^6)
    - BPS 态，保持 1/2 超对称
    - 世界体理论包含自对偶 2-形式场
    
    作用量:
    S = -T_{M5} ∫ d⁶σ √(-det(γ + iF̃)) + T_{M5} ∫ A₆
    """
    
    # 基本参数
    tension: float = 1.0
    planck_length: float = 1.0
    
    # 世界体
    worldvolume: Optional[BraneWorldVolume] = None
    
    # 位置
    position: Optional[NDArray] = None
    
    # 自对偶 2-形式场
    two_form: Optional[NDArray] = None
    
    def __post_init__(self):
        """初始化后处理"""
        if self.worldvolume is None:
            self.worldvolume = BraneWorldVolume(dimension=6)  # 5+1 维
        
        if self.position is None:
            self.position = np.zeros(11)
        
        # 计算张力
        self.tension = 1.0 / ((2 * np.pi)**5 * self.planck_length**6)
        
        # 自对偶 2-形式场 (在 6 维世界体上)
        if self.two_form is None:
            self.two_form = np.zeros((6, 6), dtype=complex)
    
    @classmethod
    def create_bps_solution(cls) -> 'M5Brane':
        """创建 BPS M5 膜解"""
        brane = cls()
        brane.worldvolume = BraneWorldVolume(dimension=6)
        return brane
    
    def get_metric_solution(self,
                           radial_distance: float = 1.0) -> Dict[str, float]:
        """
        获取 M5 膜的引力背景解
        
        度规：
        ds² = H(r)^{-1/3} η_{μν} dx^μ dx^ν + H(r)^{2/3} δ_{ij} dy^i dy^j
        
        其中 H(r) = 1 + (R/r)^3
        
        参数:
            radial_distance: 径向距离 r
        
        返回:
            度规分量
        """
        # 特征半径
        R = (np.pi * self.planck_length**3)**(1/3)
        
        # 调和函数
        H = 1 + (R / radial_distance)**3
        
        # 度规分量
        g_worldvolume = H**(-1/3)
        g_transverse = H**(2/3)
        
        return {
            'harmonic_function': H,
            'worldvolume_metric': g_worldvolume,
            'transverse_metric': g_transverse,
            'horizon_radius': R
        }
    
    def compute_charge(self) -> complex:
        """
        计算 M5 膜荷
        
        Q_{M5} = ∫_{S^4} F₄
        
        返回:
            膜荷
        """
        charge = self.tension * (2 * np.pi)**5 * self.planck_length**6
        
        return charge
    
    def get_preserved_susy(self) -> int:
        """获取保持的超对称数"""
        return 16  # 1/2 BPS
    
    def get_self_dual_field_equation(self) -> str:
        """
        获取自对偶场方程
        
        世界体上的 2-形式场 B 满足：
        H = *H，其中 H = dB
        
        返回:
            方程描述
        """
        return (
            "自对偶条件：H_{abc} = (1/3!) ε_{abcdef} H^{def}\n"
            "其中 H = dB 是 3-形式场强"
        )
    
    def get_effective_action(self) -> str:
        """获取有效作用量表达式"""
        return (
            "S_{M5} = -T_{M5} ∫ d⁶σ √(-det(γ_{ab} + iH̃_{ab})) + T_{M5} ∫ A₆\n"
            "其中：\n"
            "  - T_{M5} = 1/((2π)^5 l_p^6)\n"
            "  - H̃ 是自对偶 2-形式场的场强"
        )


@dataclass
class BraneIntersection:
    """
    膜相交构型
    
    描述多个膜的相交方式，这对构造物理模型很重要
    
    相交规则:
    - M2 ⊥ M2: 0 维相交 (点)
    - M2 ⊥ M5: 1 维相交 (弦)
    - M5 ⊥ M5: 3 维相交
    """
    
    branes: List[Any]  # M2Brane 或 M5Brane 列表
    intersection_dim: int
    preserved_susy: int = 0
    
    def __post_init__(self):
        """初始化后处理"""
        # 计算保持的超对称
        n_branes = len(self.branes)
        # 每个膜破坏 1/2 超对称
        self.preserved_susy = 32 // (2**n_branes)
    
    def get_intersection_geometry(self) -> Dict[str, Any]:
        """
        获取相交几何信息
        
        返回:
            相交几何字典
        """
        brane_types = [type(b).__name__ for b in self.branes]
        
        return {
            'brane_types': brane_types,
            'intersection_dimension': self.intersection_dim,
            'preserved_susy_fraction': f"{self.preserved_susy}/32",
            'preserved_susy_count': self.preserved_susy
        }


def create_m2_brane(position: Optional[NDArray] = None) -> M2Brane:
    """创建 M2 膜"""
    brane = M2Brane()
    if position is not None:
        brane.position = position
    return brane


def create_m5_brane(position: Optional[NDArray] = None) -> M5Brane:
    """创建 M5 膜"""
    brane = M5Brane()
    if position is not None:
        brane.position = position
    return brane


def compute_branes_intersection(brane1: Any, brane2: Any, 
                               angle: float = 0.0) -> BraneIntersection:
    """
    计算两个膜的相交
    
    参数:
        brane1: 第一个膜
        brane2: 第二个膜
        angle: 相交角度
    
    返回:
        相交构型
    """
    # 确定相交维度
    if isinstance(brane1, M2Brane) and isinstance(brane2, M2Brane):
        intersection_dim = 0  # 点
    elif (isinstance(brane1, M2Brane) and isinstance(brane2, M5Brane)) or \
         (isinstance(brane1, M5Brane) and isinstance(brane2, M2Brane)):
        intersection_dim = 1  # 弦
    elif isinstance(brane1, M5Brane) and isinstance(brane2, M5Brane):
        intersection_dim = 3  # 3 维
    
    return BraneIntersection(
        branes=[brane1, brane2],
        intersection_dim=intersection_dim
    )
