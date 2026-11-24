"""
新物理模块 - 弦宇宙学与膜世界模型

本模块实现超出标准模型的物理现象模拟：
1. 弦宇宙学场景（弦气体宇宙学、膜宇宙学）
2. 膜世界模型（RS 模型、DGP 模型）
3. 额外维度物理
4. 早期宇宙暴胀模型

作者：弦理论模拟世界项目组
日期：2026-04-11
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any, Callable
from scipy import integrate, optimize, special
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# 弦气体宇宙学
# ============================================================================

@dataclass
class StringGasCosmology:
    """
    弦气体宇宙学模型
    
    基于弦理论的热气体宇宙学场景，
    实现 Hagedorn 相变和早期宇宙演化
    """
    
    # 弦参数
    string_scale: float = 1.0e18  # GeV (弦能标)
    hagedorn_temp: float = 1.0e17  # GeV (Hagedorn 温度)
    string_coupling: float = 0.1  # 弦耦合常数
    
    # 宇宙学参数
    n_dimensions: int = 10  # 总维度
    n_compact: int = 6      # 紧致维度数
    current_temp: float = 2.725  # K (当前 CMB 温度)
    
    # 状态
    scale_factor: float = 1.0
    temperature: float = 1.0e16  # GeV
    
    def compute_energy_density(self, temp: float = None) -> float:
        """
        计算弦气体能量密度
        
        参数:
            temp: 温度 (GeV)
            
        返回:
            能量密度
        """
        if temp is None:
            temp = self.temperature
        
        # Hagedorn 温度附近的能量密度
        if temp < self.hagedorn_temp:
            # 低温相（辐射为主）
            g_star = 106.75  # 有效自由度
            rho = (np.pi**2 / 30) * g_star * temp**4
        else:
            # Hagedorn 相（弦激发态）
            delta_t = temp - self.hagedorn_temp
            if delta_t > 0:
                # 指数增长的状态密度
                rho = self.hagedorn_temp**4 * np.exp(delta_t / self.hagedorn_temp)
            else:
                rho = self.hagedorn_temp**4
        
        return rho
    
    def compute_pressure(self, temp: float = None) -> float:
        """计算压强"""
        if temp is None:
            temp = self.temperature
        
        rho = self.compute_energy_density(temp)
        
        # 状态方程
        if temp < self.hagedorn_temp:
            w = 1/3  # 辐射
        else:
            w = -1/3  # 弦气体（可能导致暴胀）
        
        return w * rho
    
    def equation_of_state(self, temp: float = None) -> float:
        """状态方程参数 w = p/ρ"""
        if temp is None:
            temp = self.temperature
        
        if temp < self.hagedorn_temp:
            return 1/3
        else:
            return -1/3
    
    def hubble_parameter(self, temp: float = None) -> float:
        """计算 Hubble 参数"""
        rho = self.compute_energy_density(temp)
        
        # Friedmann 方程
        m_pl = 1.22e19  # GeV (Planck 质量)
        h = np.sqrt(rho / (3 * m_pl**2))
        
        return h
    
    def compute_spectral_index(self, n_e_foldings: int = 60) -> float:
        """
        计算原初功率谱谱指数
        
        参数:
            n_e_foldings: 暴胀 e 折叠数
            
        返回:
            谱指数 n_s
        """
        # 弦气体暴胀预言
        n_s = 1 - 2 / n_e_foldings
        return n_s
    
    def tensor_to_scalar_ratio(self) -> float:
        """张量 - 标量比"""
        # 弦气体模型预言很小的 r
        return 0.01 * (self.hagedorn_temp / self.string_scale)**2
    
    def display_properties(self):
        """显示模型性质"""
        print("="*60)
        print("弦气体宇宙学模型")
        print("="*60)
        print(f"\n基本参数:")
        print(f"  弦能标：{self.string_scale:.2e} GeV")
        print(f"  Hagedorn 温度：{self.hagedorn_temp:.2e} GeV")
        print(f"  弦耦合：{self.string_coupling}")
        print(f"  维度：{self.n_dimensions}D ({self.n_compact} 紧致)")
        
        print(f"\n当前状态:")
        print(f"  温度：{self.temperature:.2e} GeV")
        print(f"  能量密度：{self.compute_energy_density():.2e} GeV^4")
        print(f"  压强：{self.compute_pressure():.2e} GeV^4")
        print(f"  状态方程：w = {self.equation_of_state():.2f}")
        print(f"  Hubble 参数：{self.hubble_parameter():.2e} GeV")
        
        print(f"\n暴胀预言:")
        print(f"  谱指数 n_s = {self.compute_spectral_index():.4f}")
        print(f"  张量 - 标量比 r = {self.tensor_to_scalar_ratio():.4e}")
        print(f"  (Planck 观测：n_s ≈ 0.965, r < 0.07)")
        print("="*60 + "\n")


# ============================================================================
# 膜世界模型 (Randall-Sundrum)
# ============================================================================

@dataclass
class RandallSundrumModel:
    """
    Randall-Sundrum 膜世界模型
    
    实现 RS-I 和 RS-II 模型的引力物理
    """
    
    # 模型类型
    model_type: str = 'RS-II'  # 'RS-I' 或 'RS-II'
    
    # 物理参数
    bulk_cosmological_const: float = -1.0  # 体宇宙学常数 Λ_5
    brane_tension: float = 1.0            # 膜张力 σ
    ads_curvature: float = 1.0            # AdS 曲率 k
    
    # 额外维度
    extra_dim_size: float = 1.0           # 额外维度尺寸
    warp_factor: float = 1.0              #  warp 因子
    
    def compute_gravitational_potential(self, r: float) -> float:
        """
        计算修正的引力势
        
        参数:
            r: 距离
            
        返回:
            引力势
        """
        if self.model_type == 'RS-II':
            # RS-II 模型：无限大额外维度
            # V(r) = -GM/r * (1 + 2/(3πkr)^2)
            newtonian = -1.0 / r
            correction = 1.0 + 2.0 / (3 * np.pi * self.ads_curvature * r)**2
            return newtonian * correction
        
        else:  # RS-I
            # RS-I 模型：紧致额外维度
            # V(r) = -GM/r * (1 + Σ exp(-m_n r))
            correction = 1.0
            for n in range(1, 10):  # KK 模式求和
                m_n = n * self.ads_curvature
                correction += np.exp(-m_n * r)
            return -1.0 / r * correction
    
    def compute_kk_mode_masses(self, n_modes: int = 10) -> np.ndarray:
        """计算 KK 激发态质量"""
        n = np.arange(1, n_modes + 1)
        
        if self.model_type == 'RS-II':
            # 连续谱
            return n * self.ads_curvature
        else:
            # 离散谱
            m_n = n * np.pi / self.extra_dim_size
            return m_n
    
    def effective_planck_mass(self) -> float:
        """有效 Planck 质量"""
        if self.model_type == 'RS-II':
            # 4D Planck 质量与 5D 的关系
            m_pl_4 = np.sqrt(self.brane_tension / (6 * np.abs(self.bulk_cosmological_const)))
            return m_pl_4
        else:
            return 1.0
    
    def compute_friedmann_equation(self, rho: float) -> float:
        """
        膜世界修正的 Friedmann 方程
        
        H² = (8πG/3)ρ * (1 + ρ/(2σ)) + Λ/3 - k/a²
        
        参数:
            rho: 能量密度
            
        返回:
            H²
        """
        g_newton = 1.0 / self.effective_planck_mass()**2
        
        # 标准项
        standard = (8 * np.pi * g_newton / 3) * rho
        
        # 膜修正项（高密度时重要）
        brane_correction = 1.0 + rho / (2 * self.brane_tension)
        
        # 宇宙学常数
        lambda_term = self.bulk_cosmological_const / 3
        
        return standard * brane_correction + lambda_term
    
    def gravitational_wave_correction(self) -> float:
        """引力波传播修正"""
        # 引力波可能泄露到额外维度
        if self.model_type == 'RS-II':
            # 振幅衰减修正
            correction = 1.0 - 0.1 * np.exp(-self.ads_curvature)
            return correction
        else:
            return 1.0
    
    def display_properties(self):
        """显示模型性质"""
        print("="*60)
        print(f"Randall-Sundrum 膜世界模型 ({self.model_type})")
        print("="*60)
        print(f"\n基本参数:")
        print(f"  体宇宙学常数：Λ_5 = {self.bulk_cosmological_const}")
        print(f"  膜张力：σ = {self.brane_tension}")
        print(f"  AdS 曲率：k = {self.ads_curvature}")
        
        print(f"\n引力性质:")
        print(f"  有效 Planck 质量：M_Pl = {self.effective_planck_mass():.2f}")
        print(f"  r=1 处引力势：V(1) = {self.compute_gravitational_potential(1):.4f}")
        
        print(f"\nKK 激发态 (前 5 个):")
        masses = self.compute_kk_mode_masses(5)
        for i, m in enumerate(masses, 1):
            print(f"  m_{i} = {m:.2f}")
        
        print(f"\n膜宇宙学修正:")
        print(f"  H²(ρ=1) = {self.compute_friedmann_equation(1):.4f}")
        print(f"  引力波修正：{self.gravitational_wave_correction():.4f}")
        print("="*60 + "\n")


# ============================================================================
# DGP 膜世界模型 (Dvali-Gabadadze-Porrati)
# ============================================================================

@dataclass
class DGPModel:
    """
    DGP 膜世界模型
    
    实现引力在膜上的诱导爱因斯坦 - 希尔伯特项
    """
    
    #  crossover 尺度（5D 引力过渡到 4D 的尺度）
    crossover_scale: float = 1.0  # r_c
    
    # 宇宙学参数
    omega_m: float = 0.3      # 物质密度参数
    omega_lambda: float = 0.7 # 暗能量密度参数
    
    def compute_hubble_parameter(self, redshift: float) -> float:
        """
        计算 Hubble 参数 H(z)
        
        DGP 模型：H² ± H/r_c = (8πG/3)ρ
        
        参数:
            redshift: 红移
            
        返回:
            H(z)/H₀
        """
        # 物质密度演化
        omega_z = self.omega_m * (1 + redshift)**3
        
        # DGP 修正
        discriminant = 1 + 4 * omega_z / (3 * (1 - self.omega_m))
        
        if discriminant >= 0:
            h_squared = (np.sqrt(discriminant) + 1)**2 / 4
            return np.sqrt(h_squared)
        else:
            return np.sqrt(omega_z)
    
    def distance_modulus(self, redshift: float) -> float:
        """
        距离模数
        
        参数:
            redshift: 红移
            
        返回:
            μ = 5 log₁₀(d_L/10pc)
        """
        # 数值积分计算光度距离
        def integrand(z):
            return 1.0 / self.compute_hubble_parameter(z)
        
        integral, _ = integrate.quad(integrand, 0, redshift)
        
        # 光度距离
        d_l = (1 + redshift) * integral
        
        # 距离模数
        mu = 5 * np.log10(d_l * 1e6) + 25
        
        return mu
    
    def growth_factor(self, redshift: float) -> float:
        """结构增长因子"""
        # DGP 模型中结构增长被抑制
        omega_eff = self.omega_m / (self.compute_hubble_parameter(redshift)**2)
        
        # 增长指数 γ ≈ 11/16 (DGP) vs 6/11 (ΛCDM)
        gamma = 11.0 / 16.0
        f = omega_eff**gamma
        
        return f
    
    def display_properties(self):
        """显示模型性质"""
        print("="*60)
        print("DGP 膜世界模型")
        print("="*60)
        print(f"\n基本参数:")
        print(f"  Crossover 尺度：r_c = {self.crossover_scale}")
        print(f"  物质密度：Ω_m = {self.omega_m}")
        print(f"  暗能量密度：Ω_Λ = {self.omega_lambda}")
        
        print(f"\n宇宙学演化:")
        for z in [0, 0.5, 1.0, 2.0]:
            h = self.compute_hubble_parameter(z)
            print(f"  H(z={z})/H₀ = {h:.4f}")
        
        print(f"\n结构增长:")
        print(f"  增长因子 f(z=0) = {self.growth_factor(0):.4f}")
        print(f"  (ΛCDM 预言：f ≈ Ω_m^0.55 ≈ {self.omega_m**0.55:.4f})")
        
        print(f"\n距离模数:")
        for z in [0.1, 0.5, 1.0]:
            mu = self.distance_modulus(z)
            print(f"  μ(z={z}) = {mu:.2f}")
        
        print("="*60 + "\n")


# ============================================================================
# 早期宇宙暴胀模型（弦理论动机）
# ============================================================================

@dataclass
class StringInflationModel:
    """
    弦理论暴胀模型
    
    实现多种弦理论动机的暴胀场景：
    - D-brane 暴胀
    - Fibre 暴胀
    - Kähler 模暴胀
    """
    
    # 暴胀类型
    inflation_type: str = 'brane'  # 'brane', 'fibre', 'kahler'
    
    # 物理参数
    string_scale: float = 1.0e16  # GeV
    compactification_volume: float = 100.0  # 紧致化体积
    flux_number: int = 100       # 通量量子数
    
    # 暴胀子参数
    inflaton_mass: float = 1.0e13  # GeV
    coupling_constant: float = 0.1
    
    def potential(self, phi: float) -> float:
        """
        暴胀势
        
        参数:
            phi: 暴胀子场值
            
        返回:
            势能 V(φ)
        """
        if self.inflation_type == 'brane':
            # D-brane 暴胀：V = V₀ (1 - (φ/μ)^p)
            p = 4
            mu = 1.0
            v0 = self.inflaton_mass**4
            return v0 * (1 - (phi / mu)**p)
        
        elif self.inflation_type == 'fibre':
            # Fibre 暴胀：V = V₀ (1 - α e^(-βφ))
            alpha = 0.1
            beta = 0.5
            v0 = self.inflaton_mass**4
            return v0 * (1 - alpha * np.exp(-beta * phi))
        
        else:  # kahler
            # Kähler 模暴胀
            v0 = self.inflaton_mass**4
            return v0 * (phi**2 / (phi**2 + 1))
    
    def slow_roll_parameters(self, phi: float) -> Dict[str, float]:
        """
        慢滚参数
        
        参数:
            phi: 暴胀子场值
            
        返回:
            慢滚参数字典
        """
        # 数值微分
        dphi = 1e-6
        v = self.potential(phi)
        v_prime = (self.potential(phi + dphi) - self.potential(phi - dphi)) / (2 * dphi)
        v_double_prime = (self.potential(phi + dphi) - 2*v + self.potential(phi - dphi)) / dphi**2
        
        # 慢滚参数
        epsilon = 0.5 * (v_prime / v)**2
        eta = v_double_prime / v
        
        return {
            'epsilon': epsilon,
            'eta': eta
        }
    
    def compute_spectral_index(self, n_e_foldings: int = 60) -> float:
        """计算谱指数"""
        # n_s = 1 - 6ε + 2η
        # 在暴胀结束时 ε ≈ 1
        # 典型值：n_s ≈ 0.96-0.97
        
        if self.inflation_type == 'brane':
            n_s = 1 - 2 / n_e_foldings - 4 / n_e_foldings**2
        elif self.inflation_type == 'fibre':
            n_s = 1 - 3 / (2 * n_e_foldings)
        else:
            n_s = 1 - 2 / n_e_foldings
        
        return n_s
    
    def tensor_to_scalar_ratio(self, n_e_foldings: int = 60) -> float:
        """张量 - 标量比"""
        if self.inflation_type == 'brane':
            r = 16 / n_e_foldings
        elif self.inflation_type == 'fibre':
            r = 8 / n_e_foldings
        else:
            r = 12 / n_e_foldings
        
        return r
    
    def non_gaussianity(self) -> float:
        """非高斯性 f_NL"""
        # 弦理论暴胀通常预言小的非高斯性
        if self.inflation_type == 'brane':
            # DBI 暴胀可能产生大的 f_NL
            return -10.0 * self.coupling_constant
        else:
            return -0.01  # 标准单场暴胀
    
    def display_properties(self):
        """显示模型性质"""
        print("="*60)
        print(f"弦理论暴胀模型 ({self.inflation_type})")
        print("="*60)
        print(f"\n基本参数:")
        print(f"  弦能标：{self.string_scale:.2e} GeV")
        print(f"  紧致化体积：{self.compactification_volume}")
        print(f"  暴胀子质量：{self.inflaton_mass:.2e} GeV")
        
        print(f"\n暴胀势 (φ=0.5):")
        print(f"  V(0.5) = {self.potential(0.5):.2e} GeV^4")
        
        sr = self.slow_roll_parameters(0.5)
        print(f"\n慢滚参数 (φ=0.5):")
        print(f"  ε = {sr['epsilon']:.4e}")
        print(f"  η = {sr['eta']:.4e}")
        
        print(f"\nCMB 预言 (N=60):")
        print(f"  谱指数 n_s = {self.compute_spectral_index():.4f}")
        print(f"  张量 - 标量比 r = {self.tensor_to_scalar_ratio():.4f}")
        print(f"  非高斯性 f_NL = {self.non_gaussianity():.2f}")
        
        print(f"\n观测对比:")
        print(f"  Planck 2018: n_s = 0.9649 ± 0.0042")
        print(f"  Planck 2018: r < 0.07 (95% CL)")
        print(f"  Planck 2018: f_NL = -0.9 ± 5.1")
        print("="*60 + "\n")


# ============================================================================
# 额外维度物理
# ============================================================================

@dataclass
class ExtraDimensionsPhysics:
    """
    额外维度物理
    
    研究额外维度对可观测物理的影响
    """
    
    # 维度数
    n_extra_dims: int = 2
    
    # 紧致化半径
    compactification_radii: List[float] = field(default_factory=lambda: [1.0, 1.0])
    
    # 引力能标
    fundamental_scale: float = 1.0  # TeV
    
    def compute_kk_spectrum(self, max_level: int = 10) -> np.ndarray:
        """计算 KK 激发态谱"""
        masses = []
        
        for n1 in range(max_level + 1):
            for n2 in range(max_level + 1):
                if n1 == 0 and n2 == 0:
                    continue  # 零模
                
                # KK 质量
                m_kk = np.sqrt((n1 / self.compactification_radii[0])**2 + 
                              (n2 / self.compactification_radii[1])**2)
                masses.append(m_kk)
        
        return np.array(sorted(masses))
    
    def compute_gravity_modification(self, distance: float) -> float:
        """
        计算引力修正
        
        参数:
            distance: 测试距离
            
        返回:
            引力修正因子
        """
        # 短距离时引力增强
        if distance < min(self.compactification_radii):
            # (2+n) 维引力
            n = self.n_extra_dims
            return (distance)**(-(1 + n))
        else:
            # 4D 引力
            return distance**(-2)
    
    def missing_energy_signature(self, collision_energy: float) -> float:
        """
        对撞机中的丢失能量信号
        
        参数:
            collision_energy: 对撞能量 (TeV)
            
        返回:
            丢失能量截面 (pb)
        """
        # KK 引力子产生截面
        if collision_energy > self.fundamental_scale:
            # 高于阈值
            sigma = 100.0 * (collision_energy / self.fundamental_scale)**2
            return sigma
        else:
            return 0.0
    
    def display_properties(self):
        """显示模型性质"""
        print("="*60)
        print("额外维度物理")
        print("="*60)
        print(f"\n基本参数:")
        print(f"  额外维度数：n = {self.n_extra_dims}")
        print(f"  紧致化半径：R = {self.compactification_radii}")
        print(f"  基本能标：M_* = {self.fundamental_scale} TeV")
        
        print(f"\nKK 激发态谱 (前 10 个):")
        masses = self.compute_kk_spectrum(3)
        for i, m in enumerate(masses[:10], 1):
            print(f"  m_KK[{i}] = {m:.2f}")
        
        print(f"\n引力修正:")
        for r in [0.1, 0.5, 1.0, 2.0]:
            mod = self.compute_gravity_modification(r)
            print(f"  F(r={r}) ∝ {mod:.4f}")
        
        print(f"\n对撞机信号:")
        for e in [1, 5, 10, 14]:  # TeV
            sigma = self.missing_energy_signature(e)
            if sigma > 0:
                print(f"  √s={e} TeV: σ = {sigma:.2f} pb")
            else:
                print(f"  √s={e} TeV: 低于阈值")
        
        print("="*60 + "\n")


# ============================================================================
# 演示程序
# ============================================================================

def run_demo():
    """运行新物理模块演示"""
    print("="*70)
    print("新物理模块 - 弦宇宙学与膜世界模型演示")
    print("="*70)
    
    # 弦气体宇宙学
    print("\n[1] 弦气体宇宙学")
    print("-"*60)
    string_gas = StringGasCosmology(
        string_scale=1.0e18,
        hagedorn_temp=1.0e17,
        temperature=5.0e16
    )
    string_gas.display_properties()
    
    # RS 膜世界
    print("\n[2] Randall-Sundrum 膜世界")
    print("-"*60)
    rs_model = RandallSundrumModel(
        model_type='RS-II',
        ads_curvature=0.5
    )
    rs_model.display_properties()
    
    # DGP 模型
    print("\n[3] DGP 膜世界")
    print("-"*60)
    dgp_model = DGPModel(
        crossover_scale=1.0,
        omega_m=0.3
    )
    dgp_model.display_properties()
    
    # 弦理论暴胀
    print("\n[4] 弦理论暴胀模型")
    print("-"*60)
    inflation = StringInflationModel(
        inflation_type='fibre',
        inflaton_mass=1.0e13
    )
    inflation.display_properties()
    
    # 额外维度物理
    print("\n[5] 额外维度物理")
    print("-"*60)
    extra_dims = ExtraDimensionsPhysics(
        n_extra_dims=2,
        compactification_radii=[1.0, 1.0],
        fundamental_scale=5.0
    )
    extra_dims.display_properties()
    
    print("\n" + "="*70)
    print("✓ 新物理模块演示完成")
    print("="*70)


if __name__ == '__main__':
    run_demo()
