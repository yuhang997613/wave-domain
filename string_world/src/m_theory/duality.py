"""
M 理论 - 对偶性网络模块

实现弦理论/M 理论的各种对偶性：
- S 对偶：强弱耦合对偶
- T 对偶：靶空间几何对偶
- U 对偶：S 和 T 的组合

这些对偶性揭示了不同弦理论之间的深刻联系，
并统一在 M 理论框架下。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
from numpy.typing import NDArray


@dataclass
class S_Duality:
    """
    S 对偶 (强弱耦合对偶)
    
    S 对偶将强耦合理论与弱耦合理论联系起来：
    g_s → 1/g_s
    
    例子:
    - IIB 型弦理论是自对偶的
    - I 型弦 ↔ SO(32) 杂化弦
    - M 理论在 T² 上 ↔ IIB 弦
    """
    
    # 耦合常数
    g_s: float = 1.0
    g_s_dual: Optional[float] = None
    
    # 理论类型
    theory_type: str = 'IIB'
    
    def __post_init__(self):
        """初始化后处理"""
        if self.g_s_dual is None:
            self.g_s_dual = 1.0 / self.g_s
    
    def transform_coupling(self) -> float:
        """
        变换耦合常数
        
        返回:
            对偶耦合常数
        """
        return 1.0 / self.g_s
    
    def transform_rr_fields(self, 
                           C0: float, 
                           C2: NDArray, 
                           C4: NDArray) -> Dict[str, Any]:
        """
        变换 R-R 场 (针对 IIB 理论)
        
        在 SL(2,Z) S 对偶下：
        τ = C₀ + i/g_s → (aτ + b)/(cτ + d)
        
        参数:
            C0: 轴子场
            C2: 2-形式 R-R 场
            C4: 4-形式 R-R 场
        
        返回:
            变换后的场
        """
        # 复耦合
        tau = C0 + 1j / self.g_s
        
        # SL(2,Z) 变换 (S 生成元：τ → -1/τ)
        tau_dual = -1.0 / tau
        
        # 变换后的场
        C0_dual = tau_dual.real
        g_s_dual = -1.0 / tau_dual.imag
        
        return {
            'C0_dual': C0_dual,
            'g_s_dual': g_s_dual,
            'C2_dual': -C4,  # 简化
            'C4_dual': C2   # 简化
        }
    
    def map_strings_to_d1(self) -> str:
        """
        映射基本弦到 D1 膜
        
        在 S 对偶下：
        F1 (基本弦) ↔ D1 (D1 膜)
        
        返回:
            映射描述
        """
        return (
            "S 对偶映射:\n"
            "  F1 弦 (NS-NS) ↔ D1 膜 (R-R)\n"
            "  张力关系：T_{D1} = T_{F1} / g_s"
        )
    
    def get_sl2_z_multiplet(self) -> List[str]:
        """
        获取 SL(2,Z) 多重态
        
        返回:
            多重态成员列表
        """
        if self.theory_type == 'IIB':
            return [
                'F1 弦 (p=1, q=0)',
                'D1 膜 (p=0, q=1)',
                '(p,q) 弦 (p,q 互质)'
            ]
        return []


@dataclass
class T_Duality:
    """
    T 对偶 (靶空间几何对偶)
    
    T 对偶联系紧致化在不同半径上的理论：
    R → α'/R
    
    性质:
    - IIA 型 ↔ IIB 型 (在圆周上)
    - E8×E8 杂化 ↔ SO(32) 杂化
    - 交换动量模式和缠绕模式
    """
    
    # 紧致化半径
    radius: float = 1.0
    radius_dual: Optional[float] = None
    
    # 弦长度平方
    alpha_prime: float = 1.0
    
    # 紧致维度数
    n_compact: int = 1
    
    def __post_init__(self):
        """初始化后处理"""
        if self.radius_dual is None:
            self.radius_dual = self.alpha_prime / self.radius
    
    def transform_radius(self, direction: int = 0) -> float:
        """
        变换半径
        
        参数:
            direction: 紧致化方向
        
        返回:
            对偶半径
        """
        return self.alpha_prime / self.radius
    
    def exchange_momentum_winding(self, 
                                 n: int,  # 动量量子数
                                 w: int) -> Tuple[int, int]:  # 缠绕量子数
        """
        交换动量和缠绕数
        
        在 T 对偶下：
        n ↔ w
        
        参数:
            n: 动量量子数
            w: 缠绕量子数
        
        返回:
            (n_dual, w_dual)
        """
        return (w, n)
    
    def transform_mass_spectrum(self, 
                               n: int, 
                               w: int,
                               oscillator_n: int = 0,
                               oscillator_w: int = 0) -> Dict[str, float]:
        """
        变换质量谱
        
        质量公式：
        M² = (n/R)² + (wR/α')² + (2/α')(N + Ñ - 2)
        
        参数:
            n: 动量量子数
            w: 缠绕量子数
            oscillator_n: 左移振荡器数
            oscillator_w: 右移振荡器数
        
        返回:
            质量平方
        """
        # 原始质量
        M2_original = (n / self.radius)**2 + (w * self.radius / self.alpha_prime)**2 + \
                     (2 / self.alpha_prime) * (oscillator_n + oscillator_w - 2)
        
        # 对偶质量
        R_dual = self.alpha_prime / self.radius
        n_dual, w_dual = self.exchange_momentum_winding(n, w)
        
        M2_dual = (n_dual / R_dual)**2 + (w_dual * R_dual / self.alpha_prime)**2 + \
                 (2 / self.alpha_prime) * (oscillator_n + oscillator_w - 2)
        
        return {
            'M2_original': M2_original,
            'M2_dual': M2_dual,
            'invariant': np.abs(M2_original - M2_dual) < 1e-10
        }
    
    def map_theory_type(self, theory: str) -> str:
        """
        映射理论类型
        
        参数:
            theory: 原始理论
        
        返回:
            对偶理论
        """
        mapping = {
            'IIA': 'IIB',
            'IIB': 'IIA',
            'HE (E8×E8)': 'HO (SO(32))',
            'HO (SO(32))': 'HE (E8×E8)'
        }
        
        return mapping.get(theory, theory)
    
    def get_buscher_rules(self) -> Dict[str, str]:
        """
        获取 Buscher 规则 (T 对偶的度规变换)
        
        返回:
            变换规则
        """
        return {
            'g_yy': '→ 1/g_yy',
            'g_μy': '→ B_μy/g_yy',
            'B_μy': '→ g_μy/g_yy',
            'g_μν': '→ g_μν - (g_μy g_νy - B_μy B_νy)/g_yy',
            'B_μν': '→ B_μν - (g_μy B_νy - B_μy g_νy)/g_yy',
            'e^Φ': '→ e^Φ / √g_yy'
        }


@dataclass
class U_Duality:
    """
    U 对偶 (统一对偶)
    
    U 对偶是 S 和 T 对偶的组合，生成更大的对偶群。
    
    例子:
    - M 理论在 Tⁿ 上的 U 对偶群是 E_{n(n)}(Z)
    - n=7: E_{7(7)}(Z)
    - n=8: E_{8(8)}(Z)
    """
    
    # 紧致化维度数
    n_compact: int = 7
    
    # 对偶群
    duality_group: str = ''
    
    def __post_init__(self):
        """初始化后处理"""
        # 确定 U 对偶群
        if self.n_compact <= 6:
            self.duality_group = f"SO({self.n_compact},{self.n_compact})"
        elif self.n_compact == 7:
            self.duality_group = 'E_{7(7)}'
        elif self.n_compact == 8:
            self.duality_group = 'E_{8(8)}'
    
    def get_u_duality_group(self) -> str:
        """获取 U 对偶群"""
        return self.duality_group
    
    def get_charge_multiplet(self) -> List[str]:
        """
        获取荷多重态
        
        返回:
            多重态成员
        """
        if self.n_compact == 7:
            return [
                '动量 (7 个)',
                'M2 膜荷 (21 个)',
                'M5 膜荷 (21 个)',
                'KK 单极 (7 个)',
                '总维数：56 (E7 的基本表示)'
            ]
        elif self.n_compact == 8:
            return [
                '动量 (8 个)',
                'M2 膜荷 (28 个)',
                'M5 膜荷 (28 个)',
                'KK 单极 (8 个)',
                'Exotic 荷 (52 个)',
                '总维数：248 (E8 的伴随表示)'
            ]
        return []
    
    def relate_m_to_iia(self) -> Dict[str, str]:
        """
        关联 M 理论和 IIA 弦理论
        
        M 理论在 S¹ 上 ↔ IIA 弦理论
        
        返回:
            关系字典
        """
        return {
            'M 理论维度': '11',
            'IIA 维度': '10',
            '紧致化': 'S¹',
            '关系': 'R_{11} = g_s l_s',
            'M2 膜': '→ D2 膜 (完全在 10D 内)',
            'M2 膜 (缠绕)': '→ F1 弦',
            'M5 膜': '→ D4 膜',
            'M5 膜 (缠绕)': '→ NS5 膜',
            'KK 单极': '→ D6 膜'
        }


@dataclass
class DualityNetwork:
    """
    对偶性网络
    
    统一描述所有对偶性及其关系
    
    弦理论 web:
    ```
                    M 理论 (11D)
                       |
                    紧致化 S¹
                       |
           +-----------+-----------+
           |                       |
        IIA (10D)               IIB (10D)
           |                       |
        T 对偶                  S 对偶
           |                       |
           +-----------+-----------+
                       |
                    杂化弦
    ```
    """
    
    # 理论列表
    theories: List[str] = field(default_factory=list)
    
    # 对偶映射
    duality_map: Dict[str, Dict[str, str]] = field(default_factory=dict)
    
    def __post_init__(self):
        """初始化后处理"""
        if not self.theories:
            self.theories = [
                'M 理论',
                'IIA 弦',
                'IIB 弦',
                'I 型弦',
                'HE 杂化弦',
                'HO 杂化弦'
            ]
        
        if not self.duality_map:
            self._initialize_duality_map()
    
    def _initialize_duality_map(self) -> None:
        """初始化对偶映射"""
        self.duality_map = {
            'M 理论': {
                '紧致化 (S¹)': 'IIA 弦',
                '紧致化 (S¹/Z₂)': 'HE 杂化弦',
                '紧致化 (T²)': 'IIB 弦'
            },
            'IIA 弦': {
                'T 对偶': 'IIB 弦',
                '强耦合': 'M 理论',
                'S 对偶': 'IIA 弦 (非微扰)'
            },
            'IIB 弦': {
                'T 对偶': 'IIA 弦',
                'S 对偶': 'IIB 弦 (自对偶)',
                '强耦合': 'M 理论 (F 理论)'
            },
            'I 型弦': {
                'S 对偶': 'HO 杂化弦',
                'T 对偶': 'I 型弦 (定向)'
            },
            'HE 杂化弦': {
                'T 对偶': 'HO 杂化弦',
                '强耦合': 'M 理论 (Hořava-Witten)'
            },
            'HO 杂化弦': {
                'T 对偶': 'HE 杂化弦',
                'S 对偶': 'I 型弦'
            }
        }
    
    def get_duality_chain(self, 
                         from_theory: str, 
                         to_theory: str) -> List[str]:
        """
        获取对偶链
        
        参数:
            from_theory: 起始理论
            to_theory: 目标理论
        
        返回:
            对偶变换序列
        """
        # 简化：直接返回路径
        if from_theory == to_theory:
            return [from_theory]
        
        # 查找路径 (简化实现)
        if from_theory == 'M 理论' and to_theory == 'IIB 弦':
            return ['M 理论', '紧致化 (T²)', 'IIB 弦']
        elif from_theory == 'IIA 弦' and to_theory == 'IIB 弦':
            return ['IIA 弦', 'T 对偶', 'IIB 弦']
        
        return [from_theory, '未知路径', to_theory]
    
    def get_all_dualities(self) -> Dict[str, List[str]]:
        """
        获取所有对偶性信息
        
        返回:
            对偶性字典
        """
        return {
            'S 对偶': [
                'IIB 自对偶',
                'I 型 ↔ HO 杂化',
                '强弱耦合交换'
            ],
            'T 对偶': [
                'IIA ↔ IIB',
                'HE ↔ HO',
                'R ↔ α\'/R'
            ],
            'U 对偶': [
                'M 理论在 Tⁿ',
                'E_{n(n)}(Z) 对称性',
                '统一 S 和 T 对偶'
            ]
        }
    
    def visualize_web(self) -> str:
        """
        可视化弦理论 web
        
        返回:
            ASCII 图
        """
        return """
                    M 理论 (11D)
                        |
              +---------+---------+
              |                   |
        紧致化 S¹            紧致化 S¹/Z₂
              |                   |
              v                   v
           IIA 弦              HE 杂化
              |                   |
         T 对偶|              强耦合
              |                   |
              v                   v
           IIB 弦 ←------------→ HO 杂化
              |      S 对偶        |
         S 对偶|                   | T 对偶
              |                   |
              v                   v
           IIB 弦              I 型弦
        (自对偶)
        """


def create_s_duality(g_s: float = 1.0, theory: str = 'IIB') -> S_Duality:
    """创建 S 对偶对象"""
    return S_Duality(g_s=g_s, theory_type=theory)


def create_t_duality(radius: float = 1.0, n_compact: int = 1) -> T_Duality:
    """创建 T 对偶对象"""
    return T_Duality(radius=radius, n_compact=n_compact)


def create_u_duality(n_compact: int = 7) -> U_Duality:
    """创建 U 对偶对象"""
    return U_Duality(n_compact=n_compact)


def create_duality_network() -> DualityNetwork:
    """创建对偶性网络"""
    return DualityNetwork()
