"""
宇宙学唯象学模块 - Cosmology Phenomenology

实现弦理论宇宙学唯象学：
- 暴胀宇宙学：暴胀子、暴胀势、原初扰动
- 暗能量：宇宙学常数、精质场 (quintessence)
- 暗物质：WIMP、轴子、超对称暗物质
- 宇宙微波背景 (CMB) 各向异性
- 引力波背景

数学基础:
    Friedmann 方程:
        H² = (8πG/3) ρ - k/a² + Λ/3
    
    暴胀慢滚参数:
        ε = (M_P²/2) (V'/V)²
        η = M_P² V''/V
    
    原初功率谱:
        P_R(k) = A_s (k/k_*)^{n_s-1}
    
    状态方程:
        w = p/ρ
"""

import numpy as np
from numpy.typing import NDArray
from typing import Dict, List, Optional, Tuple, Callable
from dataclasses import dataclass, field


# 物理常数
M_P = 2.435e18  # 约化 Planck 质量 (GeV)
G_N = 6.674e-11  # 牛顿引力常数 (m³/kg·s²)
c = 2.998e8  # 光速 (m/s)
hbar = 6.582e-25  # 约化 Planck 常数 (GeV·s)
k_B = 8.617e-14  # Boltzmann 常数 (GeV/K)


@dataclass
class Inflation:
    """
    暴胀模块
    
    实现各种暴胀模型及其观测预言
    
    暴胀势类型:
        - 混沌暴胀：V(φ) = (1/2) m² φ²
        - 自然暴胀：V(φ) = Λ⁴ [1 + cos(φ/f)]
        - Higgs 暴胀：V(φ) = λ φ⁴ / (1 + ξ φ²/M_P²)²
        - Starobinsky 暴胀：V(φ) ∝ (1 - e^{-√(2/3) φ/M_P})²
    
    观测量:
        - 标量谱指数 n_s
        - 张量 - 标量比 r
        - running of spectral index dn_s/dlnk
    """
    
    potential_type: str = 'chaotic'
    parameters: Dict[str, float] = field(default_factory=dict)
    
    e_folds: float = 60.0  # 暴胀 e-folds 数
    phi_initial: Optional[float] = None
    
    def __post_init__(self):
        """初始化暴胀参数"""
        self._init_parameters()
    
    def _init_parameters(self):
        """初始化各种暴胀模型的参数"""
        if self.potential_type == 'chaotic':
            # 混沌暴胀 V = (1/2) m² φ²
            if 'm' not in self.parameters:
                self.parameters['m'] = 1e13  # 暴胀子质量 (GeV)
        
        elif self.potential_type == 'natural':
            # 自然暴胀 V = Λ⁴ [1 + cos(φ/f)]
            if 'Lambda' not in self.parameters:
                self.parameters['Lambda'] = 1e16
            if 'f' not in self.parameters:
                self.parameters['f'] = 5 * M_P
        
        elif self.potential_type == 'starobinsky':
            # Starobinsky 暴胀
            if 'M' not in self.parameters:
                self.parameters['M'] = 1.3e-5 * M_P
        
        elif self.potential_type == 'higgs':
            # Higgs 暴胀
            if 'lambda' not in self.parameters:
                self.parameters['lambda'] = 0.1
            if 'xi' not in self.parameters:
                self.parameters['xi'] = 10000
    
    def potential(self, phi: float) -> float:
        """
        暴胀势 V(φ)
        
        参数:
            phi: 暴胀子场值
            
        返回:
            势能密度
        """
        if self.potential_type == 'chaotic':
            m = self.parameters.get('m', 1e13)
            return 0.5 * m**2 * phi**2
        
        elif self.potential_type == 'natural':
            Lambda = self.parameters.get('Lambda', 1e16)
            f = self.parameters.get('f', 5 * M_P)
            return Lambda**4 * (1 + np.cos(phi / f))
        
        elif self.potential_type == 'starobinsky':
            M = self.parameters.get('M', 1.3e-5 * M_P)
            return M**2 * M_P**2 * (1 - np.exp(-np.sqrt(2/3) * phi / M_P))**2
        
        elif self.potential_type == 'higgs':
            lam = self.parameters.get('lambda', 0.1)
            xi = self.parameters.get('xi', 10000)
            return lam * phi**4 / (4 * (1 + xi * phi**2 / M_P**2)**2)
        
        else:
            raise ValueError(f"未知的暴胀势类型：{self.potential_type}")
    
    def potential_derivative(self, phi: float) -> float:
        """
        暴胀势的一阶导数 V'(φ)
        
        参数:
            phi: 暴胀子场值
            
        返回:
            V'(φ)
        """
        eps = 1e-6 * M_P
        
        # 数值微分
        return (self.potential(phi + eps) - self.potential(phi - eps)) / (2 * eps)
    
    def potential_second_derivative(self, phi: float) -> float:
        """
        暴胀势的二阶导数 V''(φ)
        
        参数:
            phi: 暴胀子场值
            
        返回:
            V''(φ)
        """
        eps = 1e-6 * M_P
        
        # 数值微分
        return (self.potential(phi + eps) - 2 * self.potential(phi) + 
                self.potential(phi - eps)) / (eps**2)
    
    def slow_roll_epsilon(self, phi: float) -> float:
        """
        慢滚参数 ε
        
        ε = (M_P²/2) (V'/V)²
        
        参数:
            phi: 暴胀子场值
            
        返回:
            慢滚参数 ε
        """
        V = self.potential(phi)
        V_prime = self.potential_derivative(phi)
        
        if V == 0:
            return float('inf')
        
        return (M_P**2 / 2) * (V_prime / V)**2
    
    def slow_roll_eta(self, phi: float) -> float:
        """
        慢滚参数 η
        
        η = M_P² V''/V
        
        参数:
            phi: 暴胀子场值
            
        返回:
            慢滚参数 η
        """
        V = self.potential(phi)
        V_double_prime = self.potential_second_derivative(phi)
        
        if V == 0:
            return float('inf')
        
        return M_P**2 * V_double_prime / V
    
    def compute_e_folds(self, phi_start: float, phi_end: float) -> float:
        """
        计算 e-folds 数
        
        N = ∫_{φ_end}^{φ_start} (V/V') dφ / M_P²
        
        参数:
            phi_start: 初始场值
            phi_end: 终止场值
            
        返回:
            e-folds 数
        """
        # 数值积分
        n_steps = 1000
        phi_values = np.linspace(phi_end, phi_start, n_steps)
        
        integrand = np.zeros(n_steps)
        for i, phi in enumerate(phi_values):
            V = self.potential(phi)
            V_prime = self.potential_derivative(phi)
            
            if V_prime != 0:
                integrand[i] = V / V_prime / M_P**2
            else:
                integrand[i] = 0
        
        # 梯形积分
        N = np.trapz(integrand, phi_values)
        
        return N
    
    def find_phi_at_e_folds(self, N_target: float = 60.0) -> float:
        """
        找到对应 N e-folds 的场值
        
        参数:
            N_target: 目标 e-folds 数
            
        返回:
            场值 φ
        """
        # 首先找到暴胀结束的场值 (ε = 1)
        phi_end = self._find_phi_epsilon_one()
        
        # 二分法找 φ_N
        phi_low = phi_end
        phi_high = 10 * M_P
        
        for _ in range(50):
            phi_mid = (phi_low + phi_high) / 2
            N = self.compute_e_folds(phi_mid, phi_end)
            
            if abs(N - N_target) < 0.1:
                return phi_mid
            elif N < N_target:
                phi_low = phi_mid
            else:
                phi_high = phi_mid
        
        return phi_mid
    
    def _find_phi_epsilon_one(self) -> float:
        """找到 ε = 1 时的场值 (暴胀结束)"""
        phi = M_P
        
        while self.slow_roll_epsilon(phi) < 1 and phi > 0.01 * M_P:
            phi *= 0.9
        
        return phi
    
    def compute_spectral_index(self) -> float:
        """
        计算标量谱指数 n_s
        
        n_s = 1 - 6ε + 2η
        
        返回:
            标量谱指数
        """
        phi_N = self.find_phi_at_e_folds(self.e_folds)
        
        epsilon = self.slow_roll_epsilon(phi_N)
        eta = self.slow_roll_eta(phi_N)
        
        return 1 - 6 * epsilon + 2 * eta
    
    def compute_tensor_scalar_ratio(self) -> float:
        """
        计算张量 - 标量比 r
        
        r = 16ε
        
        返回:
            张量 - 标量比
        """
        phi_N = self.find_phi_at_e_folds(self.e_folds)
        
        epsilon = self.slow_roll_epsilon(phi_N)
        
        return 16 * epsilon
    
    def compute_amplitude(self) -> float:
        """
        计算原初扰动振幅 A_s
        
        A_s = V / (24π² M_P⁴ ε)
        
        返回:
            振幅
        """
        phi_N = self.find_phi_at_e_folds(self.e_folds)
        
        V = self.potential(phi_N)
        epsilon = self.slow_roll_epsilon(phi_N)
        
        return V / (24 * np.pi**2 * M_P**4 * epsilon)
    
    def check_observational_constraints(self) -> Dict[str, bool]:
        """
        检查观测限制 (Planck 2018)
        
        返回:
            各项限制的通过情况
        """
        n_s = self.compute_spectral_index()
        r = self.compute_tensor_scalar_ratio()
        A_s = self.compute_amplitude()
        
        # Planck 2018 限制
        constraints = {
            'spectral_index': abs(n_s - 0.965) < 0.008,  # n_s = 0.9649 ± 0.0042
            'tensor_ratio': r < 0.07,  # r < 0.07 (95% CL)
            'amplitude': abs(np.log10(A_s) - (-9)) < 0.5,  # ln(10^10 A_s) = 3.044 ± 0.014
        }
        
        return constraints


@dataclass
class DarkEnergy:
    """
    暗能量模块
    
    实现各种暗能量模型
    
    模型类型:
        - 宇宙学常数 (Λ): w = -1
        - 精质场 (Quintessence): w(z) 随时间演化
        - Phantom: w < -1
        - k-essence: 非标准动能项
    
    状态方程参数化:
        w(a) = w_0 + w_a (1 - a)
        (CPL 参数化)
    """
    
    model_type: str = 'Lambda'
    w_0: float = -1.0
    w_a: float = 0.0
    
    omega_lambda: float = 0.684  # 暗能量密度参数
    omega_m: float = 0.315  # 物质密度参数
    h: float = 0.674  # 约化 Hubble 常数
    
    def equation_of_state(self, z: float = 0.0) -> float:
        """
        暗能量状态方程 w(z)
        
        参数:
            z: 红移
            
        返回:
            w(z)
        """
        a = 1 / (1 + z)  # 尺度因子
        
        if self.model_type == 'Lambda':
            return -1.0
        
        elif self.model_type == 'quintessence':
            # CPL 参数化
            return self.w_0 + self.w_a * (1 - a)
        
        elif self.model_type == 'phantom':
            return self.w_0  # w_0 < -1
        
        else:
            return self.w_0
    
    def dark_energy_density(self, z: float) -> float:
        """
        暗能量密度随红移演化
        
        ρ_DE(z) = ρ_DE,0 exp[3 ∫_0^z (1+w(z')) dz'/(1+z')]
        
        参数:
            z: 红移
            
        返回:
            暗能量密度 (相对于现在的比值)
        """
        if self.model_type == 'Lambda':
            return 1.0
        
        # 数值积分
        z_values = np.linspace(0, z, 1000)
        w_values = [self.equation_of_state(zz) for zz in z_values]
        
        integrand = (1 + np.array(w_values)) / (1 + z_values)
        integral = np.trapz(integrand, z_values)
        
        return np.exp(3 * integral)
    
    def hubble_parameter(self, z: float) -> float:
        """
        Hubble 参数 H(z)
        
        H(z)² = H_0² [Ω_m (1+z)³ + Ω_DE ρ_DE(z) + Ω_r (1+z)⁴ + Ω_k (1+z)²]
        
        参数:
            z: 红移
            
        返回:
            H(z) (km/s/Mpc)
        """
        H0 = 100 * self.h  # km/s/Mpc
        
        omega_r = 9e-5  # 辐射密度 (近似)
        omega_k = 1 - self.omega_m - self.omega_lambda  # 曲率
        
        rho_de = self.dark_energy_density(z)
        
        E_sq = (self.omega_m * (1 + z)**3 + 
                self.omega_lambda * rho_de +
                omega_r * (1 + z)**4 +
                omega_k * (1 + z)**2)
        
        return H0 * np.sqrt(E_sq)
    
    def luminosity_distance(self, z: float) -> float:
        """
        光度距离 d_L(z)
        
        d_L(z) = (1+z) ∫_0^z c dz'/H(z')
        
        参数:
            z: 红移
            
        返回:
            光度距离 (Mpc)
        """
        # 数值积分
        z_values = np.linspace(0, z, 1000)
        H_values = [self.hubble_parameter(zz) for zz in z_values]
        
        integrand = c / np.array(H_values)
        integral = np.trapz(integrand, z_values)
        
        return (1 + z) * integral
    
    def distance_modulus(self, z: float) -> float:
        """
        距离模数 μ(z)
        
        μ = 5 log10(d_L / 10 pc)
        
        参数:
            z: 红移
            
        返回:
            距离模数
        """
        d_L = self.luminosity_distance(z)  # Mpc
        
        return 5 * np.log10(d_L * 1e6 / 10)
    
    def compute_age_of_universe(self) -> float:
        """
        计算宇宙年龄
        
        t_0 = ∫_0^∞ dz / [(1+z) H(z)]
        
        返回:
            宇宙年龄 (Gyr)
        """
        # 数值积分到 z = 1000
        z_values = np.linspace(0, 1000, 10000)
        H_values = [self.hubble_parameter(zz) for zz in z_values]
        
        # H(z) 单位是 km/s/Mpc
        # t_0 = ∫ dz / [(1+z) H(z)]
        # 1/H0 ≈ 9.78 h^-1 Gyr
        H0 = 100 * self.h  # km/s/Mpc
        
        # 无量纲积分
        integrand = H0 / ((1 + z_values) * np.array(H_values))
        integral_dimless = np.trapz(integrand, z_values)
        
        # 转换为 Gyr
        t_0 = integral_dimless * 9.78 / self.h
        
        return t_0


@dataclass
class DarkMatter:
    """
    暗物质模块
    
    实现各种暗物质候选者及其性质
    
    候选者类型:
        - WIMP (Weakly Interacting Massive Particles)
        - 轴子 (Axion)
        - 超对称中性微子 (Neutralino)
        - 惰性中微子 (Sterile Neutrino)
        - 原初黑洞
    """
    
    candidate_type: str = 'WIMP'
    mass: float = 100.0  # 暗物质粒子质量 (GeV)
    omega_dm: float = 0.265  # 暗物质密度参数
    
    # WIMP 参数
    annihilation_cross_section: float = 3e-26  # <σv> (cm³/s)
    
    # 轴子参数
    axion_decay_constant: float = 1e11  # f_a (GeV)
    
    def relic_density(self) -> float:
        """
        计算暗物质遗迹密度
        
        对于 WIMP:
            Ω h² ≈ 0.1 pb / <σv>
        
        返回:
            Ω h²
        """
        if self.candidate_type == 'WIMP':
            # 热遗迹密度
            sigma_v = self.annihilation_cross_section
            
            # 标准热平均截面 ~ 3×10^-26 cm³/s
            omega_h2 = 0.1 * (3e-26 / sigma_v)
            
            return omega_h2
        
        elif self.candidate_type == 'axion':
            # 轴子遗迹密度 (简化)
            f_a = self.axion_decay_constant
            
            omega_h2 = 0.1 * (f_a / 1e11)**1.17
            
            return omega_h2
        
        else:
            return self.omega_dm * (self.h / 0.674)**2
    
    def direct_detection_cross_section(self) -> float:
        """
        直接探测截面
        
        返回:
            自旋无关散射截面 (cm²)
        """
        if self.candidate_type == 'WIMP':
            # 简化估计
            m_chi = self.mass
            m_N = 0.938  # 核子质量 (GeV)
            
            # 约化质量
            mu = m_chi * m_N / (m_chi + m_N)
            
            # 截面估计 (简化)
            sigma_SI = 1e-45 * (mu / m_N)**2
            
            return sigma_SI
        
        return 0.0
    
    def indirect_detection_signal(self) -> float:
        """
        间接探测信号强度
        
        返回:
            光子通量 (cm^-2 s^-1)
        """
        if self.candidate_type == 'WIMP':
            # 简化估计
            m_chi = self.mass
            sigma_v = self.annihilation_cross_section
            
            # J-factor (简化，取典型值)
            J_factor = 1e19  # GeV² cm^-5
            
            # 通量
            flux = (sigma_v / (8 * np.pi * m_chi**2)) * J_factor
            
            return flux
        
        return 0.0
    
    def check_experimental_constraints(self) -> Dict[str, bool]:
        """
        检查实验限制
        
        返回:
            各项限制的通过情况
        """
        constraints = {}
        
        # 遗迹密度限制 (Planck)
        omega_h2 = self.relic_density()
        constraints['relic_density'] = abs(omega_h2 - 0.12) < 0.02
        
        # 直接探测限制 (XENON1T/LZ)
        if self.candidate_type == 'WIMP':
            sigma_SI = self.direct_detection_cross_section()
            constraints['direct_detection'] = sigma_SI < 1e-46
        
        # 间接探测限制 (Fermi-LAT)
        if self.candidate_type == 'WIMP' and self.mass < 1000:
            flux = self.indirect_detection_signal()
            constraints['indirect_detection'] = flux < 1e-12
        
        return constraints


@dataclass
class CMBAnisotropy:
    """
    宇宙微波背景各向异性模块
    
    计算 CMB 温度各向异性和极化功率谱
    
    功率谱:
        C_ℓ^TT: 温度 - 温度关联
        C_ℓ^EE: E 模极化
        C_ℓ^BB: B 模极化
        C_ℓ^TE: 温度 - 极化交叉关联
    
    物理效应:
        - Sachs-Wolfe 效应
        - Doppler 效应
        - Silk 阻尼
        - 引力透镜
    """
    
    # 宇宙学参数
    omega_b: float = 0.0224  # 重子密度
    omega_cdm: float = 0.120  # 冷暗物质密度
    omega_lambda: float = 0.684  # 暗能量密度
    h: float = 0.674  # Hubble 常数
    n_s: float = 0.965  # 标量谱指数
    A_s: float = 2.1e-9  # 原初扰动振幅
    tau: float = 0.054  # 再电离光学深度
    
    def angular_power_spectrum_TT(self, ell: int) -> float:
        """
        计算 TT 功率谱 C_ℓ^TT
        
        参数:
            ell: 多极矩 ℓ
            
        返回:
            D_ℓ = ℓ(ℓ+1)C_ℓ/(2π) (μK²)
        """
        # 简化拟合公式 (基于 CAMB/CLASS 结果)
        
        # 第一声学峰位置
        ell_peak1 = 220
        
        # 峰值幅度 (简化)
        A_TT = 5000  # μK²
        
        # 阻尼因子
        ell_damping = 1500
        
        # 简化功率谱形状
        if ell < 30:
            # Sachs-Wolfe 平台
            D_ell = A_TT * (ell / 30)**2
        elif ell < 1000:
            # 声学振荡区域
            # 使用 cos 使得在 ell_peak1 处达到峰值
            oscillation = np.cos((ell - ell_peak1) / ell_peak1 * np.pi / 2)**2
            envelope = np.exp(-(ell - ell_peak1)**2 / (2 * 300**2))
            D_ell = A_TT * oscillation * envelope
        else:
            # 阻尼尾部
            D_ell = A_TT * np.exp(-(ell - ell_peak1) / ell_damping)
        
        return D_ell
    
    def angular_power_spectrum_EE(self, ell: int) -> float:
        """
        计算 EE 功率谱 C_ℓ^EE
        
        参数:
            ell: 多极矩 ℓ
            
        返回:
            D_ℓ^EE (μK²)
        """
        # E 模功率谱 (简化)
        A_EE = 300  # μK²
        
        if ell < 10:
            # 再电离驼峰
            D_ell = A_EE * (ell / 10)**2 * np.exp(-ell / 10)
        else:
            # 主峰区域
            oscillation = np.sin(ell / 400 * np.pi)**2
            D_ell = A_EE * oscillation
        
        return D_ell
    
    def angular_power_spectrum_BB(self, ell: int, r: float = 0.01) -> float:
        """
        计算 BB 功率谱 C_ℓ^BB (原初引力波)
        
        参数:
            ell: 多极矩 ℓ
            r: 张量 - 标量比
            
        返回:
            D_ℓ^BB (μK²)
        """
        # B 模功率谱正比于 r
        A_BB = r * 0.1  # μK²
        
        if ell < 100:
            # 再电离驼峰
            D_ell = A_BB * (ell / 50)**2 * np.exp(-ell / 50)
        else:
            # 复合时期峰值
            D_ell = A_BB * np.exp(-(ell - 80)**2 / (2 * 50**2))
        
        return D_ell
    
    def angular_power_spectrum_TE(self, ell: int) -> float:
        """
        计算 TE 交叉功率谱 C_ℓ^TE
        
        参数:
            ell: 多极矩 ℓ
            
        返回:
            D_ℓ^TE (μK²)
        """
        # TE 交叉关联 (简化)
        A_TE = 200  # μK²
        
        # 振荡相位与 TT 不同
        oscillation = np.sin(ell / 220 * np.pi) * np.cos(ell / 220 * np.pi)
        
        D_ell = A_TE * oscillation * np.exp(-(ell - 220)**2 / (2 * 300**2))
        
        return D_ell
    
    def compute_sound_horizon(self) -> float:
        """
        计算声视界
        
        r_s = ∫_0^{t_*} c_s dt/a
        
        返回:
            声视界 (Mpc)
        """
        # 近似公式
        omega_m = self.omega_cdm + self.omega_b
        
        r_s = 44.5 * np.log(9.83 / omega_m) / np.sqrt(1 + 10 * self.omega_b**0.75)
        
        return r_s
    
    def compute_angular_diameter_distance(self) -> float:
        """
        计算复合时期的角直径距离
        
        返回:
            d_A (Mpc)
        """
        z_star = 1090  # 复合红移
        
        # 简化计算
        H0 = 100 * self.h
        omega_m = self.omega_cdm + self.omega_b
        
        # 共动距离
        chi = 2 * c / H0 / np.sqrt(omega_m) * (1 - 1/np.sqrt(1 + z_star))
        
        # 角直径距离
        d_A = chi / (1 + z_star)
        
        return d_A
    
    def compute_peak_positions(self) -> Dict[str, float]:
        """
        计算声学峰位置
        
        返回:
            各峰的多极矩位置
        """
        r_s = self.compute_sound_horizon()
        d_A = self.compute_angular_diameter_distance()
        
        # 特征多极矩
        ell_A = np.pi * d_A / r_s
        
        peaks = {
            'peak1': ell_A,
            'peak2': 2 * ell_A,
            'peak3': 3 * ell_A,
        }
        
        return peaks
