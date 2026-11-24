"""
实验预测模块 - Experimental Predictions

实现弦理论唯象学的实验预测和验证：
- LHC 物理：对撞机截面、衰变分支比、新粒子寻找
- 引力波：原初引力波、宇宙弦引力波
- 实验限制：当前实验数据对比、未来实验预测

实验设施:
    - LHC (Large Hadron Collider): 质子 - 质子对撞
    - LIGO/Virgo: 引力波探测
    - Planck: CMB 观测
    - XENON/LZ: 暗物质直接探测
"""

import numpy as np
from numpy.typing import NDArray
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field


@dataclass
class LHCPhysics:
    """
    LHC 物理模块
    
    实现 LHC 对撞机物理的预测
    
    对撞过程:
        - 标准模型过程：Higgs 产生、top 夸克对产生
        - 超对称过程：squark/gluino 对产生
        - 新物理：Z' 玻色子、leptoquark 等
    
    可观测:
        - 产生截面 σ
        - 分支比 BR
        - 运动学分布
    """
    
    sqrt_s: float = 13.6e3  # 质心能量 (GeV)
    luminosity: float = 140.0  # 积分亮度 (fb^-1)
    
    # 标准模型截面 (pb)
    sm_cross_sections: Dict[str, float] = field(default_factory=dict)
    
    def __post_init__(self):
        """初始化标准模型截面"""
        self._init_sm_cross_sections()
    
    def _init_sm_cross_sections(self):
        """初始化标准模型过程的产生截面"""
        # Higgs 产生截面 (13 TeV)
        self.sm_cross_sections['ggF_h'] = 48.6  # 胶子融合
        self.sm_cross_sections['vbf_h'] = 3.8   # 矢量玻色子融合
        self.sm_cross_sections['wh_h'] = 1.4    # 伴随 W
        self.sm_cross_sections['zh_h'] = 0.9    # 伴随 Z
        self.sm_cross_sections['tt_h'] = 0.5    # 伴随 tt
        
        # Top 夸克对产生
        self.sm_cross_sections['ttbar'] = 832.0
        
        # W/Z 玻色子产生
        self.sm_cross_sections['w_production'] = 20000.0
        self.sm_cross_sections['z_production'] = 6000.0
        
        # 多玻色子产生
        self.sm_cross_sections['ww'] = 118.0
        self.sm_cross_sections['wz'] = 50.0
        self.sm_cross_sections['zz'] = 16.0
    
    def compute_higgs_cross_section(self, mass_higgs: float = 125.1) -> float:
        """
        计算 Higgs 产生总截面
        
        参数:
            mass_higgs: Higgs 质量
            
        返回:
            总截面 (pb)
        """
        total = sum(self.sm_cross_sections.values())
        
        # 质量依赖修正 (简化)
        mass_factor = (mass_higgs / 125.1)**2
        
        return total * mass_factor
    
    def compute_higgs_branching_ratios(self) -> Dict[str, float]:
        """
        计算 Higgs 衰变分支比
        
        返回:
            各衰变道的分支比
        """
        # 标准模型预测 (m_h = 125 GeV)
        branching_ratios = {
            'bb': 0.582,    # H → bb
            'ww': 0.215,    # H → WW*
            'gg': 0.086,    # H → gg
            'tautau': 0.063,  # H → ττ
            'cc': 0.029,    # H → cc
            'zz': 0.026,    # H → ZZ*
            'phiphi': 0.002,  # H → γγ
            'zgamma': 0.0015,  # H → Zγ
        }
        
        return branching_ratios
    
    def compute_sparticle_cross_section(self, 
                                       particle_type: str,
                                       mass: float) -> float:
        """
        计算超对称粒子产生截面
        
        参数:
            particle_type: 粒子类型 ('gluino', 'squark', 'stop', ...)
            mass: 粒子质量 (GeV)
            
        返回:
            产生截面 (fb)
        """
        # NLO 截面近似 (简化)
        if particle_type == 'gluino':
            # 胶微子对产生
            m_ref = 2000  # 参考质量
            sigma_ref = 1.0  # fb
            
            # 质量依赖
            ratio = mass / m_ref
            sigma = sigma_ref * ratio**(-6)  # 近似标度律
        
        elif particle_type == 'squark':
            # 标量夸克对产生
            m_ref = 1500
            sigma_ref = 5.0
            
            ratio = mass / m_ref
            sigma = sigma_ref * ratio**(-5)
        
        elif particle_type == 'stop':
            # stop 产生
            m_ref = 1000
            sigma_ref = 10.0
            
            ratio = mass / m_ref
            sigma = sigma_ref * ratio**(-4)
        
        else:
            sigma = 0.1  # 默认小截面
        
        return max(sigma, 0.01)  # 最小截面
    
    def compute_expected_events(self, 
                               process: str,
                               cross_section: float,
                               efficiency: float = 0.1) -> float:
        """
        计算预期事例数
        
        N = σ × L × ε
        
        参数:
            process: 物理过程
            cross_section: 截面 (pb)
            efficiency: 探测效率
            
        返回:
            预期事例数
        """
        # N = σ (pb) × L (fb^-1) × 1000 × ε
        N = cross_section * self.luminosity * 1000 * efficiency
        
        return N
    
    def compute_significance(self, 
                            signal_events: float,
                            background_events: float) -> float:
        """
        计算统计显著性
        
        S = N_sig / √N_bkg
        
        参数:
            signal_events: 信号事例数
            background_events: 背景事例数
            
        返回:
            显著性 (标准差)
        """
        if background_events <= 0:
            return float('inf') if signal_events > 0 else 0.0
        
        # 简化公式
        significance = signal_events / np.sqrt(background_events)
        
        # 更精确的公式 (Asimov)
        if signal_events > 0:
            significance = np.sqrt(2 * ((signal_events + background_events) * 
                              np.log(1 + signal_events/background_events) - 
                              signal_events))
        
        return significance
    
    def check_exclusion_limits(self, 
                              particle_type: str,
                              mass: float) -> bool:
        """
        检查是否被 LHC 排除
        
        参数:
            particle_type: 粒子类型
            mass: 假设质量
            
        返回:
            是否被排除
        """
        # 当前 LHC 排除下限 (近似)
        exclusion_limits = {
            'gluino': 2200,  # GeV
            'squark': 1500,
            'stop': 1100,
            'sbottom': 1000,
            'chi+': 600,
        }
        
        limit = exclusion_limits.get(particle_type, 0)
        
        return mass < limit
    
    def predict_discovery_potential(self,
                                   particle_type: str,
                                   mass: float,
                                   future_luminosity: float = 3000.0) -> Dict[str, Any]:
        """
        预测未来发现潜力
        
        参数:
            particle_type: 粒子类型
            mass: 粒子质量
            future_luminosity: 未来积分亮度 (fb^-1)
            
        返回:
            预测结果
        """
        # 计算截面
        sigma = self.compute_sparticle_cross_section(particle_type, mass)
        
        # 预期信号事例
        N_sig = sigma * future_luminosity * 0.1  # 假设 10% 效率
        
        # 背景估计 (简化)
        N_bkg = 100 * (mass / 1000)**2
        
        # 显著性
        significance = self.compute_significance(N_sig, N_bkg)
        
        result = {
            'cross_section_fb': sigma,
            'signal_events': N_sig,
            'background_events': N_bkg,
            'significance': significance,
            'discoverable': significance > 5,
            'excluded': self.check_exclusion_limits(particle_type, mass),
        }
        
        return result


@dataclass
class GravitationalWave:
    """
    引力波模块
    
    实现引力波信号的预测
    
    引力波源:
        - 原初引力波 (暴胀产生)
        - 宇宙弦
        - 一级相变
        - 致密双星并合
    
    探测器:
        - LIGO/Virgo/KAGRA: 地面探测器
        - LISA: 空间探测器
        - PTA: 脉冲星计时阵列
    """
    
    # 宇宙学参数
    h: float = 0.674
    
    # 探测器参数
    detector: str = 'LIGO'
    
    def primordial_gw_spectrum(self, 
                               f: float, 
                               r: float = 0.01,
                               n_t: float = 0.0) -> float:
        """
        原初引力波功率谱
        
        Ω_gw(f) = (r/16) A_s (f/f_*)^{n_t}
        
        参数:
            f: 频率 (Hz)
            r: 张量 - 标量比
            n_t: 张量谱指数
            
        返回:
            Ω_gw(f)
        """
        A_s = 2.1e-9  # 原初扰动振幅
        f_star = 0.05  # pivot scale (Mpc^-1)
        
        # 转换为 Hz
        f_star_hz = f_star * 3e8 / (2 * np.pi)
        
        omega_gw = (r / 16) * A_s * (f / f_star_hz)**n_t
        
        return omega_gw
    
    def cosmic_string_gw_spectrum(self,
                                  f: float,
                                  G_mu: float = 1e-10,
                                  alpha: float = 0.1) -> float:
        """
        宇宙弦引力波背景
        
        参数:
            f: 频率 (Hz)
            G_mu: 弦张力
            alpha: 圈大小参数
            
        返回:
            Ω_gw(f)
        """
        # 简化公式
        omega_gw = 1e-8 * (G_mu / 1e-10)**2 * (f / 100)**(-1)
        
        return omega_gw
    
    def phase_transition_gw_spectrum(self,
                                     f: float,
                                     T_star: float = 100.0,  # GeV
                                     alpha_pt: float = 0.1,
                                     beta_H: float = 100) -> float:
        """
        一级相变引力波谱
        
        参数:
            f: 频率 (Hz)
            T_star: 相变温度 (GeV)
            alpha_pt: 相变强度
            beta_H: 相变持续时间倒数
            
        返回:
            Ω_gw(f)
        """
        # 峰值频率
        f_peak = 1.6e-5 * (T_star / 100) * (beta_H / 100)
        
        # 峰值幅度
        omega_peak = 1e-6 * alpha_pt**2 * (100 / beta_H)**2
        
        # 谱形 (简化)
        if f < f_peak:
            omega_gw = omega_peak * (f / f_peak)**3
        else:
            omega_gw = omega_peak * (f / f_peak)**(-1)
        
        return omega_gw
    
    def detector_sensitivity(self, f: float) -> float:
        """
        探测器灵敏度曲线
        
        参数:
            f: 频率 (Hz)
            
        返回:
            应变灵敏度 h_c(f)
        """
        if self.detector == 'LIGO':
            # LIGO O4 灵敏度 (简化)
            f_min = 10
            f_max = 5000
            
            if f < f_min or f > f_max:
                return float('inf')
            
            # 简化曲线
            h_c = 1e-23 * (f / 100)**2 * np.exp(-f / 1000)
        
        elif self.detector == 'LISA':
            # LISA 灵敏度
            f_min = 1e-4
            f_max = 1
            
            if f < f_min or f > f_max:
                return float('inf')
            
            h_c = 1e-20 * (f / 0.01)**2
        
        elif self.detector == 'PTA':
            # PTA 灵敏度
            h_c = 1e-15 * (f / 1e-8)**(-2/3)
        
        else:
            h_c = 1e-20
        
        return h_c
    
    def compute_snr(self,
                   omega_gw_func: Callable,
                   observation_time: float = 1.0) -> float:
        """
        计算信噪比
        
        参数:
            omega_gw_func: Ω_gw(f) 函数
            observation_time: 观测时间 (年)
            
        返回:
            信噪比
        """
        # 频率范围
        if self.detector == 'LIGO':
            f_min, f_max = 10, 5000
        elif self.detector == 'LISA':
            f_min, f_max = 1e-4, 1
        else:
            f_min, f_max = 1e-9, 1e-7
        
        # 数值积分
        f_values = np.logspace(np.log10(f_min), np.log10(f_max), 1000)
        
        snr_sq = 0.0
        for f in f_values:
            omega_gw = omega_gw_func(f)
            h_c = self.detector_sensitivity(f)
            
            if h_c < float('inf'):
                # SNR² ∝ ∫ df Ω_gw² / (f³ h_c²)
                integrand = omega_gw**2 / (f**3 * h_c**2)
                snr_sq += integrand
        
        # 转换为对数间隔
        d_log_f = (np.log10(f_max) - np.log10(f_min)) / 1000
        snr_sq *= d_log_f * np.log(10)
        
        snr_sq *= observation_time * 3.154e7  # 年 → 秒
        
        return np.sqrt(snr_sq) if snr_sq > 0 else 0.0
    
    def check_detectability(self,
                           source_type: str,
                           parameters: Dict[str, float]) -> Dict[str, Any]:
        """
        检查可探测性
        
        参数:
            source_type: 源类型
            parameters: 源参数
            
        返回:
            探测性分析结果
        """
        if source_type == 'primordial':
            r = parameters.get('r', 0.01)
            omega_func = lambda f: self.primordial_gw_spectrum(f, r)
        
        elif source_type == 'cosmic_string':
            G_mu = parameters.get('G_mu', 1e-10)
            omega_func = lambda f: self.cosmic_string_gw_spectrum(f, G_mu)
        
        elif source_type == 'phase_transition':
            T_star = parameters.get('T_star', 100)
            alpha_pt = parameters.get('alpha', 0.1)
            beta_H = parameters.get('beta_H', 100)
            omega_func = lambda f: self.phase_transition_gw_spectrum(f, T_star, alpha_pt, beta_H)
        
        else:
            return {'detectable': False, 'reason': '未知源类型'}
        
        snr = self.compute_snr(omega_func)
        
        result = {
            'snr': snr,
            'detectable': snr > 5,
            'detector': self.detector,
        }
        
        return result


@dataclass
class ExperimentalConstraints:
    """
    实验限制模块
    
    整合各种实验限制
    
    实验类型:
        - 对撞机物理 (LHC)
        - 暗物质探测 (XENON, LZ, PandaX)
        - 宇宙学观测 (Planck, ACT, SPT)
        - 引力波探测 (LIGO, Virgo)
        - 味物理 (LHCb, Belle II)
    """
    
    # 当前实验数据
    lhc_energy: float = 13.6e3  # GeV
    lhc_luminosity: float = 140.0  # fb^-1
    
    # 宇宙学参数限制
    planck_omega_cdm: float = 0.265
    planck_n_s: float = 0.965
    planck_r_limit: float = 0.07
    
    def check_particle_constraints(self,
                                  particle_spectrum: Dict[str, float]) -> Dict[str, Any]:
        """
        检查粒子物理实验限制
        
        参数:
            particle_spectrum: 粒子谱 {name: mass}
            
        返回:
            限制结果
        """
        constraints = {}
        
        # Higgs 质量
        if 'h' in particle_spectrum:
            m_h = particle_spectrum['h']
            constraints['higgs_mass'] = {
                'value': m_h,
                'limit': '125.1 ± 0.2',
                'passed': abs(m_h - 125.1) < 0.5,
            }
        
        # 超对称粒子质量下限
        susy_limits = {
            'gluino': 2200,
            'squark': 1500,
            'stop': 1100,
            'sbottom': 1000,
        }
        
        for particle, limit in susy_limits.items():
            if particle in particle_spectrum:
                mass = particle_spectrum[particle]
                constraints[f'{particle}_mass'] = {
                    'value': mass,
                    'limit': f'> {limit} GeV',
                    'passed': mass > limit,
                }
        
        return constraints
    
    def check_cosmology_constraints(self,
                                   omega_dm: float,
                                   n_s: float,
                                   r: float) -> Dict[str, Any]:
        """
        检查宇宙学限制
        
        参数:
            omega_dm: 暗物质密度
            n_s: 标量谱指数
            r: 张量 - 标量比
            
        返回:
            限制结果
        """
        constraints = {}
        
        # 暗物质密度
        constraints['omega_dm'] = {
            'value': omega_dm,
            'limit': f'{self.planck_omega_cdm:.3f} ± 0.007',
            'passed': abs(omega_dm - self.planck_omega_cdm) < 0.02,
        }
        
        # 标量谱指数
        constraints['n_s'] = {
            'value': n_s,
            'limit': f'{self.planck_n_s:.3f} ± 0.004',
            'passed': abs(n_s - self.planck_n_s) < 0.008,
        }
        
        # 张量 - 标量比
        constraints['r'] = {
            'value': r,
            'limit': f'< {self.planck_r_limit}',
            'passed': r < self.planck_r_limit,
        }
        
        return constraints
    
    def check_dark_matter_constraints(self,
                                     mass: float,
                                     sigma_si: float) -> Dict[str, Any]:
        """
        检查暗物质直接探测限制
        
        参数:
            mass: 暗物质质量 (GeV)
            sigma_si: 自旋无关截面 (cm²)
            
        返回:
            限制结果
        """
        # XENON1T/LZ 限制 (简化)
        if mass < 10:
            limit = 1e-40
        elif mass < 100:
            limit = 1e-46
        else:
            limit = 5e-47
        
        constraints = {
            'direct_detection': {
                'value': sigma_si,
                'limit': f'< {limit} cm²',
                'passed': sigma_si < limit,
            }
        }
        
        return constraints
    
    def get_global_fit_quality(self,
                              constraints: Dict[str, Any]) -> Tuple[float, str]:
        """
        计算全局拟合优度
        
        参数:
            constraints: 各项限制
            
        返回:
            (拟合优度，评价)
        """
        n_total = len(constraints)
        n_passed = sum(1 for c in constraints.values() if c.get('passed', False))
        
        if n_total == 0:
            return 1.0, '无限制数据'
        
        fraction = n_passed / n_total
        
        if fraction == 1.0:
            quality = '优秀 - 所有实验限制都满足'
        elif fraction > 0.8:
            quality = '良好 - 大部分限制满足'
        elif fraction > 0.5:
            quality = '一般 - 部分限制满足'
        else:
            quality = '较差 - 多数限制不满足'
        
        return fraction, quality
    
    def print_constraint_summary(self, constraints: Dict[str, Any]) -> str:
        """
        打印限制总结
        
        参数:
            constraints: 限制字典
            
        返回:
            总结字符串
        """
        lines = []
        lines.append("=" * 60)
        lines.append("实验限制总结")
        lines.append("=" * 60)
        
        for name, constraint in constraints.items():
            value = constraint.get('value', 'N/A')
            limit = constraint.get('limit', 'N/A')
            passed = constraint.get('passed', False)
            
            status = '✓' if passed else '✗'
            lines.append(f"{status} {name}: {value} ({limit})")
        
        # 全局拟合
        quality, comment = self.get_global_fit_quality(constraints)
        lines.append("-" * 60)
        lines.append(f"拟合优度：{quality:.1%} - {comment}")
        lines.append("=" * 60)
        
        return '\n'.join(lines)
