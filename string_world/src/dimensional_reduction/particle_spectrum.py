"""
维度约化 - 粒子谱模块

维度约化后得到的粒子谱包括:
- 零模：无质量或轻质量粒子 (标准模型粒子)
- KK 激发态：重粒子 (超出标准模型)

质量矩阵:
- 来自 KK 约化
- 来自自发对称性破缺
- 来自超对称破缺

耦合常数:
- 规范耦合
- Yukawa 耦合
- 引力耦合
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
from numpy.typing import NDArray


@dataclass
class ParticleSpectrum:
    """
    粒子谱类
    
    描述维度约化后的粒子内容
    
    属性:
        particles: 粒子列表
        mass_matrix: 质量矩阵
        gauge_group: 规范群
    """
    
    # 粒子内容
    particles: List[Dict[str, Any]] = field(default_factory=list)
    
    # 规范群
    gauge_group: str = 'Standard Model'
    
    # 超对称
    supersymmetric: bool = False
    
    def __post_init__(self):
        """初始化后处理"""
        if not self.particles:
            self._generate_standard_model_particles()
    
    def _generate_standard_model_particles(self) -> None:
        """生成标准模型粒子"""
        self.particles = []
        
        # 夸克
        quarks = ['u', 'd', 'c', 's', 't', 'b']
        for q in quarks:
            self.particles.append({
                'name': f'{q}_quark',
                'type': 'fermion',
                'spin': 0.5,
                'mass': 0.0,  # 零模近似无质量
                'charge': 2/3 if q in ['u', 'c', 't'] else -1/3,
                'color': 'triplet'
            })
        
        # 轻子
        leptons = ['e', 'mu', 'tau']
        for l in leptons:
            self.particles.append({
                'name': f'{l}_lepton',
                'type': 'fermion',
                'spin': 0.5,
                'mass': 0.0,
                'charge': -1,
                'color': 'singlet'
            })
            self.particles.append({
                'name': f'{l}_neutrino',
                'type': 'fermion',
                'spin': 0.5,
                'mass': 0.0,
                'charge': 0,
                'color': 'singlet'
            })
        
        # 规范玻色子
        gauge_bosons = [
            ('gluon', 0, 8),
            ('photon', 0, 1),
            ('W', 80.4, 1),
            ('Z', 91.2, 1)
        ]
        for name, mass, charge in gauge_bosons:
            self.particles.append({
                'name': name,
                'type': 'boson',
                'spin': 1.0,
                'mass': mass,
                'charge': charge,
                'color': 'adjoint' if name == 'gluon' else 'singlet'
            })
        
        # Higgs
        self.particles.append({
            'name': 'higgs',
            'type': 'boson',
            'spin': 0.0,
            'mass': 125.0,
            'charge': 0,
            'color': 'singlet'
        })
    
    def add_kk_excitations(self,
                          kk_scale: float,
                          n_levels: int = 3) -> None:
        """
        添加 KK 激发态
        
        参数:
            kk_scale: KK 标度
            n_levels: KK 激发层数
        """
        original_count = len(self.particles)
        
        for i in range(original_count):
            particle = self.particles[i].copy()
            base_mass = particle['mass']
            
            for n in range(1, n_levels + 1):
                # KK 质量：m_n² = m_0² + n²/R²
                kk_mass = np.sqrt(base_mass**2 + (n * kk_scale)**2)
                
                excited = particle.copy()
                excited['name'] = f"{particle['name']}^(n={n})"
                excited['mass'] = kk_mass
                excited['kk_level'] = n
                
                self.particles.append(excited)
    
    def get_mass_spectrum(self) -> NDArray:
        """获取质量谱"""
        return np.array([p['mass'] for p in self.particles])
    
    def count_particles_by_type(self) -> Dict[str, int]:
        """按类型计数粒子"""
        counts = {}
        for particle in self.particles:
            ptype = particle['type']
            counts[ptype] = counts.get(ptype, 0) + 1
        
        return counts
    
    def display_spectrum(self) -> None:
        """显示粒子谱"""
        print("=" * 60)
        print(f"粒子谱 ({self.gauge_group})")
        print("=" * 60)
        
        counts = self.count_particles_by_type()
        print(f"\n总粒子数：{len(self.particles)}")
        print(f"费米子：{counts.get('fermion', 0)}")
        print(f"玻色子：{counts.get('boson', 0)}")
        
        if self.supersymmetric:
            print(f"超对称：是 (每个粒子有 superpartner)")
        else:
            print(f"超对称：否")
        
        # 质量谱统计
        masses = self.get_mass_spectrum()
        print(f"\n质量统计:")
        print(f"  最小质量：{np.min(masses):.2f}")
        print(f"  最大质量：{np.max(masses):.2f}")
        print(f"  平均质量：{np.mean(masses):.2f}")
        
        # 显示前 10 个粒子
        print(f"\n前 10 个粒子:")
        for i, p in enumerate(self.particles[:10]):
            print(f"  {i+1}. {p['name']}: m = {p['mass']:.2f}, "
                  f"spin = {p['spin']}, Q = {p['charge']:.1f}")
        
        print("=" * 60 + "\n")


@dataclass
class MassMatrix:
    """
    质量矩阵类
    
    计算和分析质量矩阵
    
    质量来源:
    1. KK 约化：m_KK² = n²/R²
    2. Higgs 机制：m = y v
    3. Majorana 质量：m_M
    """
    
    # 矩阵维度
    n_fermions: int = 15  # 标准模型费米子
    n_scalars: int = 4    # Higgs 双重态
    
    # 质量矩阵
    fermion_mass_matrix: Optional[NDArray] = None
    scalar_mass_matrix: Optional[NDArray] = None
    
    # 参数
    yukawa_couplings: Optional[NDArray] = None
    higgs_vev: float = 246.0  # GeV
    
    def __post_init__(self):
        """初始化后处理"""
        if self.fermion_mass_matrix is None:
            self._generate_mass_matrix()
    
    def _generate_mass_matrix(self) -> None:
        """生成质量矩阵"""
        # 简化：对角矩阵
        # 实际应包含混合
        
        # 费米子质量 (GeV)
        # 夸克：u, d, c, s, t, b
        # 轻子：e, mu, tau
        masses = np.array([
            0.002, 0.005,  # u, d
            1.3, 0.1,      # c, s
            173.0, 4.2,    # t, b
            0.0005,        # e
            0.106,         # mu
            1.777          # tau
        ])
        
        # 扩展为对角矩阵
        self.fermion_mass_matrix = np.diag(masses)
        
        # 标量质量 (Higgs)
        self.scalar_mass_matrix = np.diag([125.0] * self.n_scalars)
    
    def compute_mass_eigenvalues(self) -> NDArray:
        """计算质量本征值"""
        if self.fermion_mass_matrix is None:
            return np.array([])
        
        # 对角元即为本征值
        eigenvalues = np.diag(self.fermion_mass_matrix)
        
        return eigenvalues
    
    def get_mass_hierarchy(self) -> Dict[str, float]:
        """获取质量等级"""
        eigenvalues = self.compute_mass_eigenvalues()
        
        if len(eigenvalues) == 0:
            return {}
        
        return {
            'lightest': np.min(eigenvalues),
            'heaviest': np.max(eigenvalues),
            'ratio': np.max(eigenvalues) / np.min(eigenvalues[eigenvalues > 0]),
            'geometric_mean': np.exp(np.mean(np.log(eigenvalues[eigenvalues > 0])))
        }
    
    def add_kk_contributions(self,
                            kk_scale: float,
                            n_kk_levels: int = 1) -> None:
        """
        添加 KK 贡献
        
        参数:
            kk_scale: KK 标度
            n_kk_levels: KK 层数
        """
        # 简化：每个 KK 模式增加质量
        if self.fermion_mass_matrix is not None:
            # 对角元素增加 KK 质量
            for i in range(min(self.fermion_mass_matrix.shape[0], 
                             self.fermion_mass_matrix.shape[1])):
                base_mass = self.fermion_mass_matrix[i, i]
                
                # 加上 KK 贡献
                kk_mass = np.sqrt(base_mass**2 + kk_scale**2)
                self.fermion_mass_matrix[i, i] = kk_mass
    
    def display_mass_matrix(self) -> None:
        """显示质量矩阵"""
        print("=" * 60)
        print("质量矩阵")
        print("=" * 60)
        
        if self.fermion_mass_matrix is not None:
            print(f"\n费米子质量矩阵 ({self.fermion_mass_matrix.shape[0]}×{self.fermion_mass_matrix.shape[1]}):")
            print(self.fermion_mass_matrix)
        
        if self.scalar_mass_matrix is not None:
            print(f"\n标量质量矩阵 ({self.scalar_mass_matrix.shape[0]}×{self.scalar_mass_matrix.shape[1]}):")
            print(self.scalar_mass_matrix)
        
        # 质量等级
        hierarchy = self.get_mass_hierarchy()
        if hierarchy:
            print(f"\n质量等级:")
            print(f"  最轻：{hierarchy['lightest']:.6f} GeV")
            print(f"  最重：{hierarchy['heaviest']:.2f} GeV")
            print(f"  比率：{hierarchy['ratio']:.2e}")
        
        print("=" * 60 + "\n")


@dataclass
class CouplingConstants:
    """
    耦合常数类
    
    描述维度约化后的耦合常数
    
    耦合常数:
    - 规范耦合 g₁, g₂, g₃
    - Yukawa 耦合 y_f
    - 引力耦合 κ
    """
    
    # 规范耦合
    g1: float = 0.357  # U(1)_Y
    g2: float = 0.652  # SU(2)_L
    g3: float = 1.221  # SU(3)_c
    
    # Yukawa 耦合
    yukawa_top: float = 1.0  # top quark
    
    # 引力耦合
    planck_mass: float = 1.22e19  # GeV
    
    # 紧致化参数
    compactification_volume: float = 1.0
    
    def __post_init__(self):
        """初始化后处理"""
        # 计算有效耦合
        self._compute_effective_couplings()
    
    def _compute_effective_couplings(self) -> None:
        """计算有效耦合"""
        # 紧致化修正
        V = self.compactification_volume
        
        # 有效规范耦合
        if V > 0:
            self.g1_eff = self.g1 / np.sqrt(V)
            self.g2_eff = self.g2 / np.sqrt(V)
            self.g3_eff = self.g3 / np.sqrt(V)
        else:
            self.g1_eff = self.g1
            self.g2_eff = self.g2
            self.g3_eff = self.g3
    
    def get_fine_structure_constants(self) -> Dict[str, float]:
        """获取精细结构常数"""
        return {
            'alpha_em': self.g1**2 * self.g2**2 / (4 * np.pi * (self.g1**2 + self.g2**2)),
            'alpha_weak': self.g2**2 / (4 * np.pi),
            'alpha_strong': self.g3**2 / (4 * np.pi)
        }
    
    def check_gauge_unification(self,
                               energy_scale: float = 1e16) -> bool:
        """
        检查规范统一
        
        参数:
            energy_scale: 能量标度
        
        返回:
            是否统一
        """
        # 简化：检查耦合是否在 GUT 标度接近
        # 实际应包含 RG 演化
        
        diff_12 = np.abs(self.g1 - self.g2) / self.g2
        diff_23 = np.abs(self.g2 - self.g3) / self.g3
        
        # 如果差异小于 10%，认为统一
        return diff_12 < 0.1 and diff_23 < 0.1
    
    def get_gravitational_coupling(self) -> float:
        """获取引力耦合"""
        return 1.0 / self.planck_mass**2
    
    def display_couplings(self) -> None:
        """显示耦合常数"""
        print("=" * 60)
        print("耦合常数")
        print("=" * 60)
        
        # 规范耦合
        print(f"\n规范耦合:")
        print(f"  g₁ (U(1)_Y) = {self.g1:.3f}")
        print(f"  g₂ (SU(2)_L) = {self.g2:.3f}")
        print(f"  g₃ (SU(3)_c) = {self.g3:.3f}")
        
        # 精细结构常数
        alpha = self.get_fine_structure_constants()
        print(f"\n精细结构常数:")
        print(f"  α_em = {alpha['alpha_em']:.6f} (1/α = {1/alpha['alpha_em']:.1f})")
        print(f"  α_weak = {alpha['alpha_weak']:.6f}")
        print(f"  α_strong = {alpha['alpha_strong']:.6f}")
        
        # Yukawa 耦合
        print(f"\nYukawa 耦合:")
        print(f"  y_top = {self.yukawa_top:.3f}")
        
        # 引力耦合
        kappa = self.get_gravitational_coupling()
        print(f"\n引力耦合:")
        print(f"  κ = 1/M_Pl² = {kappa:.2e} GeV⁻²")
        
        # 规范统一
        unified = self.check_gauge_unification()
        print(f"\n规范统一：{'✓ 是' if unified else '✗ 否'} (在 GUT 标度)")
        
        print("=" * 60 + "\n")


def create_particle_spectrum(susy: bool = False) -> ParticleSpectrum:
    """创建粒子谱"""
    return ParticleSpectrum(supersymmetric=susy)


def create_mass_matrix(n_fermions: int = 15) -> MassMatrix:
    """创建质量矩阵"""
    return MassMatrix(n_fermions=n_fermions)


def create_coupling_constants() -> CouplingConstants:
    """创建耦合常数"""
    return CouplingConstants()
