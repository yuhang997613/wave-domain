"""
粒子物理唯象学模块 - Particle Physics Phenomenology

实现从弦理论导出的粒子物理唯象学：
- 标准模型粒子谱和相互作用
- 超对称粒子谱 (MSSM)
- 规范耦合常数统一
- Yukawa 耦合和质量生成
- 对称性破缺机制

数学基础:
    标准模型规范群：SU(3)_C × SU(2)_L × U(1)_Y
    
    超对称扩展：MSSM (Minimal Supersymmetric Standard Model)
    
    规范耦合统一条件：
        g_1(M_GUT) = g_2(M_GUT) = g_3(M_GUT)
    
    重整化群方程 (RGE):
        dg_i/dt = b_i g_i³/(16π²)
"""

import numpy as np
from numpy.typing import NDArray
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum


class ParticleType(Enum):
    """粒子类型枚举"""
    QUARK = "quark"
    LEPTON = "lepton"
    GAUGE_BOSON = "gauge_boson"
    HIGGS = "higgs"
    SUPERSYMMETRIC = "supersymmetric"


class Charge(Enum):
    """电荷枚举"""
    POSITIVE_2_3 = 2/3    # 上型夸克
    NEGATIVE_1_3 = -1/3   # 下型夸克
    NEGATIVE_1 = -1       # 带电轻子
    NEUTRAL = 0           # 中微子、中性规范玻色子
    POSITIVE_1 = 1        # W 玻色子


@dataclass
class Particle:
    """
    粒子数据类
    
    属性:
        name: 粒子名称
        mass: 质量 (GeV)
        spin: 自旋
        charge: 电荷
        color: 色荷表示 (0=单态，3=三重态)
        generation: 代 (1, 2, 3)
        particle_type: 粒子类型
    """
    
    name: str
    mass: float = 0.0
    spin: float = 0.0
    charge: float = 0.0
    color: int = 0
    generation: int = 0
    particle_type: ParticleType = ParticleType.LEPTON
    
    def is_fermion(self) -> bool:
        """是否为费米子"""
        return self.spin == 0.5
    
    def is_boson(self) -> bool:
        """是否为玻色子"""
        return self.spin == 1 or self.spin == 0
    
    def is_supersymmetric(self) -> bool:
        """是否为超对称粒子"""
        return self.particle_type == ParticleType.SUPERSYMMETRIC


@dataclass
class StandardModel:
    """
    标准模型类
    
    实现标准模型的粒子谱和相互作用
    
    粒子内容:
        - 夸克：u, d, c, s, t, b (6 种味)
        - 轻子：e, μ, τ 及其中微子
        - 规范玻色子：gluon, W, Z, photon
        - Higgs 玻色子
    """
    
    particles: Dict[str, Particle] = field(default_factory=dict)
    gauge_couplings: Dict[str, float] = field(default_factory=dict)
    yukawa_couplings: Dict[str, NDArray] = field(default_factory=dict)
    
    def __post_init__(self):
        """初始化标准模型粒子谱"""
        self._init_particles()
        self._init_gauge_couplings()
        self._init_yukawa_couplings()
    
    def _init_particles(self):
        """初始化粒子谱"""
        # 夸克 (3 代)
        self.particles['u'] = Particle('u', mass=0.0023, spin=0.5, charge=2/3, 
                                       color=3, generation=1, particle_type=ParticleType.QUARK)
        self.particles['d'] = Particle('d', mass=0.0048, spin=0.5, charge=-1/3,
                                       color=3, generation=1, particle_type=ParticleType.QUARK)
        
        self.particles['c'] = Particle('c', mass=1.275, spin=0.5, charge=2/3,
                                       color=3, generation=2, particle_type=ParticleType.QUARK)
        self.particles['s'] = Particle('s', mass=0.095, spin=0.5, charge=-1/3,
                                       color=3, generation=2, particle_type=ParticleType.QUARK)
        
        self.particles['t'] = Particle('t', mass=173.0, spin=0.5, charge=2/3,
                                       color=3, generation=3, particle_type=ParticleType.QUARK)
        self.particles['b'] = Particle('b', mass=4.18, spin=0.5, charge=-1/3,
                                       color=3, generation=3, particle_type=ParticleType.QUARK)
        
        # 轻子
        self.particles['e'] = Particle('e', mass=0.000511, spin=0.5, charge=-1,
                                       color=0, generation=1, particle_type=ParticleType.LEPTON)
        self.particles['nu_e'] = Particle('nu_e', mass=0.0, spin=0.5, charge=0,
                                          color=0, generation=1, particle_type=ParticleType.LEPTON)
        
        self.particles['mu'] = Particle('mu', mass=0.1057, spin=0.5, charge=-1,
                                        color=0, generation=2, particle_type=ParticleType.LEPTON)
        self.particles['nu_mu'] = Particle('nu_mu', mass=0.0, spin=0.5, charge=0,
                                           color=0, generation=2, particle_type=ParticleType.LEPTON)
        
        self.particles['tau'] = Particle('tau', mass=1.777, spin=0.5, charge=-1,
                                         color=0, generation=3, particle_type=ParticleType.LEPTON)
        self.particles['nu_tau'] = Particle('nu_tau', mass=0.0, spin=0.5, charge=0,
                                            color=0, generation=3, particle_type=ParticleType.LEPTON)
        
        # 规范玻色子
        self.particles['gluon'] = Particle('gluon', mass=0.0, spin=1, charge=0,
                                           color=8, generation=0, particle_type=ParticleType.GAUGE_BOSON)
        self.particles['photon'] = Particle('photon', mass=0.0, spin=1, charge=0,
                                            color=0, generation=0, particle_type=ParticleType.GAUGE_BOSON)
        self.particles['W'] = Particle('W', mass=80.379, spin=1, charge=1,
                                       color=0, generation=0, particle_type=ParticleType.GAUGE_BOSON)
        self.particles['Z'] = Particle('Z', mass=91.1876, spin=1, charge=0,
                                       color=0, generation=0, particle_type=ParticleType.GAUGE_BOSON)
        
        # Higgs 玻色子
        self.particles['h'] = Particle('h', mass=125.1, spin=0, charge=0,
                                       color=0, generation=0, particle_type=ParticleType.HIGGS)
    
    def _init_gauge_couplings(self):
        """初始化规范耦合常数 (在 M_Z 能标)"""
        # 精细结构常数 alpha = e²/(4π) ≈ 1/127.9
        alpha_em = 1/127.9
        alpha_s = 0.118  # 强耦合常数
        
        # SU(3)_C 耦合
        self.gauge_couplings['g3'] = np.sqrt(4 * np.pi * alpha_s)
        
        # SU(2)_L 耦合 (通过 Weinberg 角)
        sin2_theta_W = 0.231
        alpha_2 = alpha_em / sin2_theta_W
        self.gauge_couplings['g2'] = np.sqrt(4 * np.pi * alpha_2)
        
        # U(1)_Y 耦合
        cos2_theta_W = 1 - sin2_theta_W
        alpha_1 = alpha_em / cos2_theta_W
        self.gauge_couplings['g1'] = np.sqrt(4 * np.pi * alpha_1)
    
    def _init_yukawa_couplings(self):
        """初始化 Yukawa 耦合矩阵"""
        v = 246.0  # Higgs VEV (GeV)
        
        # 上型夸克 Yukawa 耦合
        self.yukawa_couplings['Y_u'] = np.diag([
            self.particles['u'].mass / v,
            self.particles['c'].mass / v,
            self.particles['t'].mass / v
        ])
        
        # 下型夸克 Yukawa 耦合
        self.yukawa_couplings['Y_d'] = np.diag([
            self.particles['d'].mass / v,
            self.particles['s'].mass / v,
            self.particles['b'].mass / v
        ])
        
        # 带电轻子 Yukawa 耦合
        self.yukawa_couplings['Y_e'] = np.diag([
            self.particles['e'].mass / v,
            self.particles['mu'].mass / v,
            self.particles['tau'].mass / v
        ])
    
    def get_particle(self, name: str) -> Optional[Particle]:
        """获取粒子"""
        return self.particles.get(name)
    
    def get_gauge_coupling(self, group: str, scale: float = 91.1876) -> float:
        """
        获取规范耦合常数
        
        参数:
            group: 规范群 ('g1', 'g2', 'g3')
            scale: 能标 (GeV)
            
        返回:
            耦合常数值
        """
        return self.gauge_couplings.get(group, 0.0)
    
    def run_coupling_to_scale(self, group: str, 
                              scale_initial: float, 
                              scale_final: float) -> float:
        """
        使用重整化群方程将耦合常数演化到不同能标
        
        dg/dt = b g³/(16π²)
        
        参数:
            group: 规范群
            scale_initial: 初始能标
            scale_final: 最终能标
            
        返回:
            演化后的耦合常数
        """
        g_initial = self.gauge_couplings.get(group, 0.0)
        
        # 标准模型 beta 函数系数
        beta_coeffs = {
            'g1': 41/10,
            'g2': -19/6,
            'g3': -7
        }
        
        b = beta_coeffs.get(group, 0.0)
        
        t = np.log(scale_final / scale_initial)
        
        # 单圈 RGE 解
        g_final_sq = g_initial**2 / (1 - b * g_initial**2 * t / (8 * np.pi**2))
        
        return np.sqrt(g_final_sq) if g_final_sq > 0 else 0.0
    
    def check_gauge_unification(self, tolerance: float = 0.1) -> Tuple[bool, float]:
        """
        检查规范耦合是否统一
        
        参数:
            tolerance: 统一容差
            
        返回:
            (是否统一，最大偏差)
        """
        M_GUT = 2e16  # GUT 能标 ~ 2×10^16 GeV
        M_Z = 91.1876
        
        g1_GUT = self.run_coupling_to_scale('g1', M_Z, M_GUT)
        g2_GUT = self.run_coupling_to_scale('g2', M_Z, M_GUT)
        g3_GUT = self.run_coupling_to_scale('g3', M_Z, M_GUT)
        
        g_avg = (g1_GUT + g2_GUT + g3_GUT) / 3
        
        max_deviation = max(
            abs(g1_GUT - g_avg) / g_avg,
            abs(g2_GUT - g_avg) / g_avg,
            abs(g3_GUT - g_avg) / g_avg
        )
        
        return max_deviation < tolerance, max_deviation


@dataclass
class Supersymmetry:
    """
    超对称模块
    
    实现最小超对称标准模型 (MSSM)
    
    新粒子:
        - 标量夸克 (squark): q̃
        - 标量轻子 (slepton): ℓ̃
        - 胶微子 (gluino): g̃
        - 电微子 (chargino/neutralino): χ̃^±, χ̃^0
        - Higgs 微子 (higgsino)
    
    参数:
        m_SUSY: 超对称破缺能标
        tan_beta: tanβ = v_u/v_d (两个 Higgs 二重态的 VEV 比值)
    """
    
    m_SUSY: float = 1000.0  # 超对称破缺能标 (GeV)
    tan_beta: float = 10.0
    soft_masses: Dict[str, float] = field(default_factory=dict)
    sparticles: Dict[str, Particle] = field(default_factory=dict)
    
    def __post_init__(self):
        """初始化超对称粒子谱"""
        self._init_soft_masses()
        self._init_sparticles()
    
    def _init_soft_masses(self):
        """初始化软破缺质量参数"""
        # 标量夸克质量
        self.soft_masses['m_Q'] = self.m_SUSY  # 左手标量夸克二重态
        self.soft_masses['m_U'] = self.m_SUSY  # 右手上型标量夸克
        self.soft_masses['m_D'] = self.m_SUSY  # 右手下型标量夸克
        
        # 标量轻子质量
        self.soft_masses['m_L'] = self.m_SUSY / 2  # 左手标量轻子二重态
        self.soft_masses['m_E'] = self.m_SUSY / 2  # 右手标量轻子
        
        # 胶微子质量
        self.soft_masses['M_3'] = self.m_SUSY  # SU(3) 胶微子质量
        
        # 电弱微子质量
        self.soft_masses['M_2'] = self.m_SUSY / 2  # SU(2) 微子质量
        self.soft_masses['M_1'] = self.m_SUSY / 4  # U(1) 微子质量
        
        # Higgs 微子质量参数
        self.soft_masses['mu'] = self.m_SUSY / 2  # Higgsino 质量参数
    
    def _init_sparticles(self):
        """初始化超对称伴子"""
        # 标量夸克 (squarks)
        generations = [1, 2, 3]
        flavors = ['u', 'd', 'c', 's', 't', 'b']
        flavor_masses = {
            'u': self.m_SUSY, 'd': self.m_SUSY,
            'c': self.m_SUSY, 's': self.m_SUSY,
            't': np.sqrt(self.m_SUSY**2 + 173.0**2),  # stop 质量包含 top 质量贡献
            'b': np.sqrt(self.m_SUSY**2 + 4.18**2)    # sbottom 质量
        }
        
        for flavor in flavors:
            self.sparticles[f'{flavor}_tilde'] = Particle(
                name=f'{flavor}_tilde',
                mass=flavor_masses[flavor],
                spin=0,
                charge=self._get_quark_charge(flavor),
                color=3,
                generation=generations[flavors.index(flavor) // 2],
                particle_type=ParticleType.SUPERSYMMETRIC
            )
        
        # 标量轻子 (sleptons)
        leptons = ['e', 'mu', 'tau']
        for lepton in leptons:
            self.sparticles[f'{lepton}_tilde'] = Particle(
                name=f'{lepton}_tilde',
                mass=self.m_SUSY / 2,
                spin=0,
                charge=-1,
                color=0,
                generation=leptons.index(lepton) + 1,
                particle_type=ParticleType.SUPERSYMMETRIC
            )
            self.sparticles[f'nu_{lepton}_tilde'] = Particle(
                name=f'nu_{lepton}_tilde',
                mass=self.m_SUSY / 2,
                spin=0,
                charge=0,
                color=0,
                generation=leptons.index(lepton) + 1,
                particle_type=ParticleType.SUPERSYMMETRIC
            )
        
        # 胶微子 (gluino)
        self.sparticles['gluino'] = Particle(
            name='gluino',
            mass=self.m_SUSY,
            spin=0.5,
            charge=0,
            color=8,
            generation=0,
            particle_type=ParticleType.SUPERSYMMETRIC
        )
        
        # 中性微子 (neutralinos) - 简化处理
        for i in range(4):
            self.sparticles[f'chi0_{i+1}'] = Particle(
                name=f'chi0_{i+1}',
                mass=self.m_SUSY * (0.5 + i * 0.3),
                spin=0.5,
                charge=0,
                color=0,
                generation=0,
                particle_type=ParticleType.SUPERSYMMETRIC
            )
        
        # 带电微子 (charginos)
        for i in range(2):
            self.sparticles[f'chi+_{i+1}'] = Particle(
                name=f'chi+_{i+1}',
                mass=self.m_SUSY * (0.6 + i * 0.4),
                spin=0.5,
                charge=1,
                color=0,
                generation=0,
                particle_type=ParticleType.SUPERSYMMETRIC
            )
    
    def _get_quark_charge(self, flavor: str) -> float:
        """获取夸克电荷"""
        up_type = ['u', 'c', 't']
        return 2/3 if flavor in up_type else -1/3
    
    def get_sparticle_mass(self, name: str) -> float:
        """获取超对称伴子质量"""
        particle = self.sparticles.get(name)
        return particle.mass if particle else 0.0
    
    def get_lightest_sparticle(self) -> Optional[Particle]:
        """
        获取最轻超对称伴子 (LSP)
        
        LSP 是暗物质候选者
        """
        if not self.sparticles:
            return None
        
        min_mass = float('inf')
        lsp = None
        
        for particle in self.sparticles.values():
            if particle.mass < min_mass:
                min_mass = particle.mass
                lsp = particle
        
        return lsp
    
    def compute_higgs_mass(self) -> float:
        """
        计算最轻 Higgs 玻色子质量
        
        在 MSSM 中，tree-level: m_h ≤ M_Z |cos 2β|
        辐射修正 (主要来自 top-stop 圈) 可提升到 ~125 GeV
        
        返回:
            Higgs 质量 (GeV)
        """
        M_Z = 91.1876
        m_t = 173.0
        m_stop = self.m_SUSY
        v = 246.0  # Higgs VEV
        
        # Tree-level 质量
        cos_2beta = (1 - self.tan_beta**2) / (1 + self.tan_beta**2)
        m_h_tree = M_Z * abs(cos_2beta)
        
        # 单圈辐射修正 (简化公式)
        delta_m_sq = (3 * m_t**4 / (2 * np.pi**2 * v**2)) * np.log(m_stop**2 / m_t**2)
        
        m_h = np.sqrt(m_h_tree**2 + delta_m_sq)
        
        return m_h


@dataclass
class ParticleSpectrum:
    """
    粒子谱计算类
    
    整合标准模型和超对称粒子谱
    计算物理可观测量
    """
    
    standard_model: StandardModel = field(default_factory=StandardModel)
    supersymmetry: Optional[Supersymmetry] = field(default=None)
    
    def get_all_particles(self) -> Dict[str, Particle]:
        """获取所有粒子"""
        all_particles = dict(self.standard_model.particles)
        
        if self.supersymmetry:
            all_particles.update(self.supersymmetry.sparticles)
        
        return all_particles
    
    def get_mass_spectrum(self) -> Dict[str, float]:
        """获取质量谱"""
        spectrum = {}
        
        for name, particle in self.get_all_particles().items():
            spectrum[name] = particle.mass
        
        return spectrum
    
    def compute_decay_width(self, particle_name: str, 
                           final_states: List[str]) -> float:
        """
        计算粒子衰变宽度 (简化实现)
        
        参数:
            particle_name: 初始粒子
            final_states: 末态粒子列表
            
        返回:
            衰变宽度 (GeV)
        """
        # 简化实现：相空间因子估计
        initial = self.get_all_particles().get(particle_name)
        
        if not initial:
            return 0.0
        
        # 相空间因子
        final_masses = [self.get_all_particles().get(f, Particle(f)).mass 
                       for f in final_states]
        
        total_final_mass = sum(final_masses)
        
        if initial.mass < total_final_mass:
            return 0.0  # 运动学禁戒
        
        # 简化衰变宽度估计
        phase_space = np.sqrt(1 - (total_final_mass / initial.mass)**2)
        
        return 1e-5 * phase_space  # 简化耦合常数
    
    def compute_branching_ratio(self, particle_name: str,
                               final_states: List[str]) -> float:
        """
        计算分支比
        
        参数:
            particle_name: 初始粒子
            final_states: 末态粒子
            
        返回:
            分支比
        """
        # 这里应该计算所有可能的衰变道
        # 简化实现
        width = self.compute_decay_width(particle_name, final_states)
        
        # 总宽度 (简化)
        total_width = width * 10  # 假设 10 个衰变道
        
        return width / total_width if total_width > 0 else 0.0
    
    def check_experimental_constraints(self) -> Dict[str, bool]:
        """
        检查实验限制
        
        返回:
            各项实验限制的通过情况
        """
        constraints = {}
        
        # Higgs 质量限制
        higgs = self.standard_model.particles.get('h')
        if higgs:
            constraints['higgs_mass_125'] = abs(higgs.mass - 125.1) < 0.5
        
        # 超对称粒子质量下限 (LHC)
        if self.supersymmetry:
            gluino_mass = self.supersymmetry.get_sparticle_mass('gluino')
            constraints['gluino_limit'] = gluino_mass > 2000  # LHC 下限 ~2 TeV
            
            stop_mass = self.supersymmetry.get_sparticle_mass('t_tilde')
            constraints['stop_limit'] = stop_mass > 1000  # stop 质量下限 ~1 TeV
        
        return constraints


@dataclass
class GaugeCoupling:
    """
    规范耦合计算类
    
    专门处理规范耦合常数的重整化群演化
    """
    
    def run_one_loop(self, g_initial: float, b: float,
                    scale_initial: float, scale_final: float) -> float:
        """
        单圈 RGE 演化
        
        参数:
            g_initial: 初始耦合常数
            b: Beta 函数系数
            scale_initial: 初始能标
            scale_final: 最终能标
            
        返回:
            演化后的耦合常数
        """
        t = np.log(scale_final / scale_initial)
        
        g_final_sq = g_initial**2 / (1 - b * g_initial**2 * t / (8 * np.pi**2))
        
        return np.sqrt(g_final_sq) if g_final_sq > 0 else 0.0
    
    def run_two_loop(self, g_initial: float, b: float, c: float,
                    scale_initial: float, scale_final: float) -> float:
        """
        两圈 RGE 演化
        
        参数:
            g_initial: 初始耦合常数
            b: 单圈 Beta 函数系数
            c: 两圈 Beta 函数系数
            scale_initial: 初始能标
            scale_final: 最终能标
            
        返回:
            演化后的耦合常数
        """
        t = np.log(scale_final / scale_initial)
        
        # 两圈 RGE 解 (近似)
        g = g_initial
        dg_dt = (b * g**3 + c * g**5 / (16 * np.pi**2)) / (16 * np.pi**2)
        
        g_final = g + dg_dt * t
        
        return g_final
    
    def compute_unification_scale(self, g1: float, g2: float, g3: float,
                                 b1: float, b2: float, b3: float,
                                 scale_initial: float = 91.1876) -> Tuple[float, float]:
        """
        计算规范统一能标
        
        参数:
            g1, g2, g3: 三个规范耦合
            b1, b2, b3: Beta 函数系数
            scale_initial: 初始能标
            
        返回:
            (统一能标，统一耦合常数)
        """
        # 求解 g1(μ) = g2(μ)
        t_unif = np.log(1/g2**2 - 1/g1**2) / ((b1 - b2) / (8 * np.pi**2))
        
        M_GUT = scale_initial * np.exp(t_unif)
        
        g_GUT = self.run_one_loop(g1, b1, scale_initial, M_GUT)
        
        return M_GUT, g_GUT


@dataclass
class YukawaCoupling:
    """
    Yukawa 耦合类
    
    处理费米子质量生成和混合
    """
    
    vev: float = 246.0  # Higgs VEV
    
    def mass_to_yukawa(self, mass: float) -> float:
        """
        从质量计算 Yukawa 耦合
        
        m_f = y_f v / √2
        
        参数:
            mass: 费米子质量
            
        返回:
            Yukawa 耦合
        """
        return mass * np.sqrt(2) / self.vev
    
    def yukawa_to_mass(self, yukawa: float) -> float:
        """
        从 Yukawa 耦合计算质量
        
        参数:
            yukawa: Yukawa 耦合
            
        返回:
            费米子质量
        """
        return yukawa * self.vev / np.sqrt(2)
    
    def run_yukawa_rge(self, y_initial: float, 
                      scale_initial: float, 
                      scale_final: float) -> float:
        """
        Yukawa 耦合的 RGE 演化
        
        参数:
            y_initial: 初始 Yukawa 耦合
            scale_initial: 初始能标
            scale_final: 最终能标
            
        返回:
            演化后的 Yukawa 耦合
        """
        # 简化 RGE (仅考虑主导项)
        t = np.log(scale_final / scale_initial)
        
        # dy/dt = y (a y² - b g²) / (16π²)
        a = 1.5  # 自相互作用
        b = 0.0  # 规范耦合贡献 (简化)
        
        y_final_sq = y_initial**2 / (1 - a * y_initial**2 * t / (8 * np.pi**2))
        
        return np.sqrt(y_final_sq) if y_final_sq > 0 else 0.0
