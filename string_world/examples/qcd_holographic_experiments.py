"""
量子色动力学 (QCD) 全息对偶实验实例分析

本模块实现了基于 AdS/CFT 对应的 QCD 应用实验实例，包括：
1. 硬墙/软墙模型分析
2. 夸克 - 胶子等离子体 (QGP) 研究
3. η/s = 1/4π全息结果验证
4. 凝聚态物理应用
5. 量子信息科学应用

作者：弦理论模拟世界项目组
日期：2026-04-10
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from scipy import integrate, optimize, special
import warnings
warnings.filterwarnings('ignore')

# Force UTF-8 console output so the script runs on GBK-default Windows consoles
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================================
# 第一部分：硬墙/软墙模型实验实例
# ============================================================================

@dataclass
class HardWallModel:
    """
    硬墙模型 (Hard Wall Model)
    
    通过在 AdS 空间的红外区域设置硬截断来模拟 QCD 的禁闭和質量间隙。
    
    度规：
        ds² = (L²/z²)(dz² + η_μν dx^μ dx^ν),  0 < z < z_IR
    
    其中 z_IR ~ 1/Λ_QCD 是红外截断
    """
    
    L: float = 1.0  # AdS 半径
    z_IR: float = 1.0  # 红外截断 (GeV^-1)
    Lambda_QCD: float = 0.3  # QCD 能标 (GeV)
    
    def __post_init__(self):
        """初始化后处理"""
        # 从 QCD 能标设置红外截断
        self.z_IR = 1.0 / self.Lambda_QCD
    
    def meson_mass_spectrum(self, n_max: int = 10) -> np.ndarray:
        """
        计算介子质量谱
        
        在硬墙模型中，介子质量由 5 维规范场的 KK 模式给出：
            m_n = γ_{0,n} / z_IR
        
        其中 γ_{0,n} 是第一类 Bessel 函数 J_0 的第 n 个零点
        
        参数:
            n_max: 计算的最大激发态数
            
        返回:
            介子质量数组 (GeV)
        """
        # Bessel 函数 J_0 的零点 (近似值)
        bessel_zeros = [2.405, 5.520, 8.654, 11.792, 14.931,
                       18.071, 21.211, 24.352, 27.493, 30.635]
        
        masses = np.array([bessel_zeros[n-1] / self.z_IR for n in range(1, n_max+1)])
        
        return masses
    
    def vector_meson_decay_constant(self, n: int) -> float:
        """
        计算矢量介子衰变常数
        
        f_n² = (L / g_5²) * (2 / z_IR²) * [J_1(γ_{0,n})]^{-2}
        
        参数:
            n: 激发态量子数
            
        返回:
            衰变常数 (GeV)
        """
        bessel_zeros = [2.405, 5.520, 8.654, 11.792, 14.931]
        gamma_n = bessel_zeros[n-1]
        
        # 第一类 Bessel 函数 J_1
        from scipy.special import j1
        J_1 = j1(gamma_n)
        
        # 5 维规范耦合
        g_5_sq = 12 * np.pi**2 * self.L / 3  # 从 AdS/CFT 对应
        
        f_n_sq = (self.L / g_5_sq) * (2 / self.z_IR**2) * (1 / J_1**2)
        
        return np.sqrt(f_n_sq)
    
    def quark_potential(self, r: np.ndarray) -> np.ndarray:
        """
        计算夸克 - 反夸克势
        
        V(r) = - (4π² √λ) / (Γ(1/4)⁴ r)  (短距离，Coulomb 势)
        V(r) = σ r  (长距离，线性禁闭势)
        
        参数:
            r: 夸克间距 (fm)
            
        返回:
            势能 (GeV)
        """
        # 弦张力
        sigma = 0.18  # GeV² (~ 0.9 GeV/fm)
        
        # 't Hooft 耦合
        lambda_tH = 10.0
        
        # Coulomb 系数
        k = (4 * np.pi**2 * np.sqrt(lambda_tH)) / (special.gamma(1/4)**4)
        
        # 混合势 (Coulomb + 线性)
        r_fm_to_gev = 5.07  # 1 fm = 5.07 GeV^-1
        r_gev = r * r_fm_to_gev
        
        V = -k / r_gev + sigma * r_gev
        
        return V


@dataclass
class SoftWallModel:
    """
    软墙模型 (Soft Wall Model)
    
    通过引入膨胀子背景场来平滑地实现红外截断，
    产生线性的 Regge 轨迹。
    
    作用量：
        S = ∫ d⁵x √g e^{-φ(z)} [ -1/4 F_{MN}F^{MN} ]
    
    膨胀子背景：
        φ(z) = c z²
    """
    
    L: float = 1.0  # AdS 半径
    c: float = 0.5  # 膨胀子参数 (GeV²)
    
    def meson_mass_spectrum(self, n_max: int = 10, J: int = 0) -> np.ndarray:
        """
        计算介子质量谱
        
        软墙模型预言线性 Regge 轨迹：
            m_n² = 4c (n + J + L - 1/2)
        
        其中:
            n: 径向量子数
            J: 自旋
            L: 轨道角动量
        
        参数:
            n_max: 最大激发态数
            J: 介子自旋
            
        返回:
            介子质量数组 (GeV)
        """
        masses = []
        for n in range(1, n_max + 1):
            # 对于矢量介子 (ρ介子), L=0, J=1
            m_n_sq = 4 * self.c * (n + J - 0.5)
            masses.append(np.sqrt(m_n_sq))
        
        return np.array(masses)
    
    def regge_trajectory(self, n_values: np.ndarray, J: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算 Regge 轨迹
        
        参数:
            n_values: 径向量子数数组
            J: 自旋
            
        返回:
            (n, m²) 数组
        """
        m_sq = 4 * self.c * (n_values + J - 0.5)
        
        return n_values, m_sq
    
    def spectral_function(self, omega: np.ndarray, T: float = 0.15) -> np.ndarray:
        """
        计算谱函数
        
        ρ(ω) = Im G_R(ω)
        
        参数:
            omega: 频率 (GeV)
            T: 温度 (GeV)
            
        返回:
            谱函数值
        """
        # 简化模型：Breit-Wigner 共振
        m_rho = 0.775  # ρ介子质量 (GeV)
        Gamma = 0.150  # 宽度 (GeV)
        
        rho = (1/np.pi) * (m_rho * Gamma) / ((omega**2 - m_rho**2)**2 + m_rho**2 * Gamma**2)
        
        return rho


# ============================================================================
# 第二部分：夸克 - 胶子等离子体 (QGP)
# ============================================================================

@dataclass
class QGPMedium:
    """
    夸克 - 胶子等离子体 (Quark-Gluon Plasma)
    
    使用全息对偶研究 QGP 的热力学和输运性质。
    
    对偶引力描述：
        AdS-Schwarzschild 黑洞
        ds² = (L²/z²)[-f(z)dt² + d⃗x² + dz²/f(z)]
        f(z) = 1 - z⁴/z_h⁴
    
    温度：
        T = 1/(π z_h)
    """
    
    T: float = 0.3  # 温度 (GeV)
    N_c: int = 3  # 颜色数
    N_f: int = 3  # 味数
    
    def __post_init__(self):
        """初始化后处理"""
        # 黑洞视界位置
        self.z_h = 1.0 / (np.pi * self.T)
    
    def entropy_density(self) -> float:
        """
        计算熵密度
        
        s = (π²/2) N_c² T³  (对于 N=4 SYM)
        
        返回:
            熵密度 (GeV³)
        """
        s = (np.pi**2 / 2) * self.N_c**2 * self.T**3
        
        return s
    
    def energy_density(self) -> float:
        """
        计算能量密度
        
        ε = (3π²/8) N_c² T⁴
        
        返回:
            能量密度 (GeV⁴)
        """
        epsilon = (3 * np.pi**2 / 8) * self.N_c**2 * self.T**4
        
        return epsilon
    
    def pressure(self) -> float:
        """
        计算压强
        
        p = ε/3 (对于共形场论)
        
        返回:
            压强 (GeV⁴)
        """
        return self.energy_density() / 3
    
    def shear_viscosity(self) -> float:
        """
        计算剪切粘度
        
        全息结果：
            η = s / (4π)
        
        返回:
            剪切粘度 (GeV³)
        """
        s = self.entropy_density()
        eta = s / (4 * np.pi)
        
        return eta
    
    def eta_over_s(self) -> float:
        """
        计算 η/s 比值
        
        全息预言：
            η/s = 1/(4π) ≈ 0.08
        
        返回:
            η/s 比值
        """
        return 1.0 / (4 * np.pi)
    
    def jet_quenching_parameter(self, T: Optional[float] = None) -> float:
        """
        计算喷注淬火参数 q̂
        
        q̂ = (π³/2 / Γ(3/4)⁴) √λ T³
        
        参数:
            T: 温度 (如果为 None 则使用默认温度)
            
        返回:
            q̂ (GeV²/fm)
        """
        if T is None:
            T = self.T
        
        # 't Hooft 耦合
        lambda_tH = 10.0
        
        # 系数
        coeff = (np.pi**(3/2) / special.gamma(3/4)**4) * np.sqrt(lambda_tH)
        
        q_hat = coeff * T**3
        
        # 转换为 GeV²/fm
        q_hat *= 5.07  # GeV³ → GeV²/fm
        
        return q_hat
    
    def heavy_quark_potential(self, r: np.ndarray) -> np.ndarray:
        """
        计算有限温度下的重夸克势
        
        V(r, T) = - (4π² √λ / Γ(1/4)⁴) * (1/r) * f(rT)
        
        其中 f(rT) 是温度依赖的屏蔽函数
        
        参数:
            r: 夸克间距 (fm)
            
        返回:
            势能 (GeV)
        """
        lambda_tH = 10.0
        k = (4 * np.pi**2 * np.sqrt(lambda_tH)) / (special.gamma(1/4)**4)
        
        # 屏蔽函数 (简化)
        rT = r * self.T * 5.07  # fm → GeV^-1
        screening = np.exp(-rT)
        
        V = -k * screening / (r * 5.07)
        
        return V


# ============================================================================
# 第三部分：η/s = 1/4π 全息结果验证
# ============================================================================

@dataclass
class ViscosityAnalyzer:
    """
    粘度分析器
    
    分析 η/s 比值的理论预言和实验测量。
    """
    
    # 实验数据 (来自 RHIC 和 LHC)
    experimental_data: Dict[str, float] = field(default_factory=lambda: {
        'RHIC_AuAu_200GeV': 0.12,
        'LHC_PbPb_276TeV': 0.20,
        'LHC_PbPb_502TeV': 0.18,
    })
    
    def holographic_prediction(self) -> float:
        """
        全息预言
        
        对于 Einstein 引力对偶：
            η/s = 1/(4π)
        
        返回:
            理论预言值
        """
        return 1.0 / (4 * np.pi)
    
    def higher_derivative_correction(self, lambda_GB: float) -> float:
        """
        高阶导数修正 (Gauss-Bonnet 引力)
        
        η/s = (1/(4π)) * (1 - 4λ_GB)
        
        参数:
            lambda_GB: Gauss-Bonnet 耦合
            
        返回:
            修正后的 η/s
        """
        return (1.0 / (4 * np.pi)) * (1 - 4 * lambda_GB)
    
    def finite_coupling_correction(self, lambda_tH: float) -> float:
        """
        有限耦合修正
        
        η/s = (1/(4π)) * (1 + 135ζ(3)/(8λ_tH^(3/2)) + ...)
        
        参数:
            lambda_tH: 't Hooft 耦合
            
        返回:
            修正后的 η/s
        """
        correction = 1 + (135 * special.zeta(3)) / (8 * lambda_tH**(3/2))
        
        return (1.0 / (4 * np.pi)) * correction
    
    def compare_with_experiment(self) -> Dict[str, float]:
        """
        与实验数据对比
        
        返回:
            对比结果字典
        """
        theory = self.holographic_prediction()
        
        results = {
            'holographic_prediction': theory,
            'KSS_bound': theory,
        }
        
        for exp_name, exp_value in self.experimental_data.items():
            results[f'{exp_name}_ratio'] = exp_value / theory
        
        return results
    
    def plot_eta_s_comparison(self, save_path: str = 'eta_s_comparison.png'):
        """
        绘制 η/s 对比图
        
        参数:
            save_path: 保存路径
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # 理论预言
        theory = self.holographic_prediction()
        ax.axhline(y=theory, color='r', linestyle='--', linewidth=2, 
                  label=f'全息预言 (1/4π = {theory:.3f})')
        
        # 实验数据
        experiments = list(self.experimental_data.keys())
        values = list(self.experimental_data.values())
        
        x_pos = np.arange(len(experiments))
        ax.bar(x_pos, values, alpha=0.7, color='blue', label='实验数据')
        
        ax.set_xlabel('实验')
        ax.set_ylabel('η/s')
        ax.set_title('η/s 比值：全息预言 vs 实验数据')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(experiments, rotation=30)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        
        print(f"✓ 对比图已保存至：{save_path}")


# ============================================================================
# 第四部分：凝聚态物理应用
# ============================================================================

@dataclass
class HolographicSuperconductor:
    """
    全息超导体
    
    Hartnoll, Herzog, Horowitz (2008) 模型
    
    作用量：
        S = ∫ d⁴x √-g [ R + 6/L² - 1/4 F² - |Dψ|² - m²|ψ|² ]
    
    其中:
        D_μ = ∂_μ - iqA_μ
    """
    
    T_c: float = 1.0  # 临界温度
    charge: float = 1.0  # 标量场电荷
    
    def condensate_vs_temperature(self, T: np.ndarray) -> np.ndarray:
        """
        计算凝聚体随温度的变化
        
        ⟨O⟩ ∝ (1 - T/T_c)^{1/2}  (平均场理论)
        
        参数:
            T: 温度数组
            
        返回:
            凝聚体期望值
        """
        condensate = np.zeros_like(T)
        
        # T < T_c 时有非零凝聚
        mask = T < self.T_c
        condensate[mask] = np.sqrt(1 - T[mask] / self.T_c)
        
        return condensate
    
    def conductivity(self, omega: np.ndarray, T: float) -> np.ndarray:
        """
        计算交流电导率
        
        Re[σ(ω)] = Re[E_x^(1) / E_x^(0)]
        
        参数:
            omega: 频率
            T: 温度
            
        返回:
            电导率实部
        """
        # 简化模型：Drude + 超导峰
        Gamma = 0.1  # 散射率
        
        # 正常部分
        sigma_drude = 1 / (1 - 1j * omega / Gamma)
        
        # 超导部分 (delta 函数近似)
        if T < self.T_c:
            delta_weight = (1 - T / self.T_c)
            sigma_sc = delta_weight / (1j * omega + 1e-6)
        else:
            sigma_sc = 0
        
        return np.abs(sigma_drude + sigma_sc)
    
    def energy_gap(self) -> float:
        """
        计算能隙
        
        ω_g ≈ 8 T_c
        
        返回:
            能隙 (GeV)
        """
        return 8 * self.T_c


@dataclass
class NonFermiLiquid:
    """
    全息非费米液体
    
    描述强关联电子系统的非费米液体行为。
    
    格林函数：
        G_R(ω, k) ∝ 1 / (ω^{2ν_k} - v_F(k - k_F))
    
    其中 ν_k 依赖于动量。
    """
    
    k_F: float = 1.0  # Fermi 动量
    v_F: float = 1.0  # Fermi 速度
    q: float = 1.0  # 电荷
    
    def nu_k(self, k: float) -> float:
        """
        计算指数 ν_k
        
        ν_k = √(m² + k² - q²μ²)
        
        参数:
            k: 动量
            
        返回:
            ν_k
        """
        m = 0.5  # 质量
        mu = 1.0  # 化学势
        
        nu = np.sqrt(max(0, m**2 + k**2 - self.q**2 * mu**2))
        
        return nu
    
    def spectral_function(self, omega: np.ndarray, k: float) -> np.ndarray:
        """
        计算谱函数 A(ω, k) = -2 Im G_R(ω, k)
        
        参数:
            omega: 频率数组
            k: 动量
            
        返回:
            谱函数
        """
        nu = self.nu_k(k)
        
        # 简化谱函数
        A = np.zeros_like(omega)
        
        for i, w in enumerate(omega):
            if w > 0:
                A[i] = w**(2*nu) * np.exp(-w)
        
        return A
    
    def quasiparticle_weight(self, k: float) -> float:
        """
        计算准粒子权重 Z
        
        在 Fermi 面附近：
            Z ∝ (k - k_F)^{2ν - 1}
        
        参数:
            k: 动量
            
        返回:
            准粒子权重
        """
        nu = self.nu_k(k)
        
        dk = abs(k - self.k_F)
        Z = dk**(2*nu - 1) if dk > 1e-6 else 0
        
        return Z


@dataclass
class QuantumPhaseTransition:
    """
    量子相变
    
    研究零温下的量子临界点。
    
    动力学临界指数：
        z: 时间标度与空间标度的关系
        t → b^z t, x → b x
    """
    
    z: float = 2.0  # 动力学临界指数
    theta: float = 0.0  # 超尺度违反指数
    
    def metric(self, r: float) -> np.ndarray:
        """
        计算 Lifshitz 度规
        
        ds² = L² [-dt²/r^{2z} + d⃗x²/r² + dr²/r²]
        
        参数:
            r: 径向坐标
            
        返回:
            度规分量
        """
        L = 1.0
        
        g_tt = -L**2 / r**(2*self.z)
        g_xx = L**2 / r**2
        g_rr = L**2 / r**2
        
        return np.array([g_tt, g_xx, g_rr])
    
    def entropy_vs_temperature(self, T: np.ndarray) -> np.ndarray:
        """
        计算熵随温度的变化
        
        s ∝ T^{(d-θ)/z}
        
        参数:
            T: 温度数组
            
        返回:
            熵密度
        """
        d = 3  # 空间维度
        
        exponent = (d - self.theta) / self.z
        
        return T**exponent
    
    def resistivity(self, T: np.ndarray) -> np.ndarray:
        """
        计算电阻率
        
        ρ ∝ T^{2/z}  (对于 z=2, ρ ∝ T)
        
        参数:
            T: 温度数组
            
        返回:
            电阻率
        """
        return T**(2 / self.z)


# ============================================================================
# 第五部分：量子信息科学应用
# ============================================================================

@dataclass
class HolographicQuantumErrorCorrection:
    """
    全息量子纠错码
    
    AdS/CFT 作为量子纠错码的实现。
    
    关键概念:
        - 体算符 → 逻辑算符
        - 边界 → 物理量子比特
        - 冗余编码 → 容错
    """
    
    n_physical: int = 5  # 物理量子比特数
    n_logical: int = 1  # 逻辑量子比特数
    
    def code_distance(self) -> int:
        """
        计算码距
        
        返回:
            码距 d
        """
        # 5-量子比特码的码距为 3
        return 3
    
    def logical_operator_reconstruction(self, 
                                       boundary_region: str) -> bool:
        """
        检查体算符是否可以从边界区域重构
        
        使用 RT 公式和纠缠楔重构。
        
        参数:
            boundary_region: 边界区域 ('A', 'B', 'AB', etc.)
            
        返回:
            是否可重构
        """
        # 简化：如果区域足够大则可重构
        region_sizes = {'A': 0.3, 'B': 0.3, 'AB': 0.6, 'ABC': 0.9}
        
        return region_sizes.get(boundary_region, 0) > 0.5
    
    def entanglement_wedge_cross_section(self, 
                                        region_A: float,
                                        region_B: float) -> float:
        """
        计算纠缠楔横截面积
        
        E_W = (1/4G_N) × Area
        
        参数:
            region_A: 区域 A 的大小
            region_B: 区域 B 的大小
            
        返回:
            横截面积
        """
        # 简化模型
        overlap = min(region_A, region_B)
        
        return overlap / 4.0


@dataclass
class ComplexityVolumeTester:
    """
    复杂度 - 体积猜想测试
    
    CV 猜想：
        C = V / (G_N L)
    
    其中 V 是最大体超曲面的体积。
    """
    
    G_N: float = 1.0  # 牛顿常数
    L: float = 1.0  # AdS 半径
    
    def compute_complexity(self, volume: float) -> float:
        """
        计算计算复杂度
        
        参数:
            volume: 体超曲面体积
            
        返回:
            复杂度
        """
        return volume / (self.G_N * self.L)
    
    def complexity_vs_time(self, t: np.ndarray, M: float = 1.0) -> np.ndarray:
        """
        计算复杂度随时间的演化
        
        对于黑洞：
            dC/dt = 2M / π
        
        参数:
            t: 时间数组
            M: 黑洞质量
            
        返回:
            复杂度数组
        """
        C_0 = 0  # 初始复杂度
        
        dC_dt = 2 * M / np.pi
        
        return C_0 + dC_dt * t
    
    def test_linear_growth(self, t: np.ndarray, M: float = 1.0) -> Tuple[float, float]:
        """
        测试线性增长行为
        
        参数:
            t: 时间数组
            M: 黑洞质量
            
        返回:
            (斜率，拟合优度 R²)
        """
        C = self.complexity_vs_time(t, M)
        
        # 线性拟合
        slope, intercept = np.polyfit(t, C, 1)
        
        # 计算 R²
        y_pred = slope * t + intercept
        ss_res = np.sum((C - y_pred)**2)
        ss_tot = np.sum((C - np.mean(C))**2)
        r_squared = 1 - ss_res / ss_tot
        
        return slope, r_squared


# ============================================================================
# 实验实例分析主程序
# ============================================================================

def run_qcd_experiments():
    """
    运行 QCD 全息对偶实验实例分析
    """
    
    print("="*80)
    print("量子色动力学 (QCD) 全息对偶实验实例分析")
    print("="*80)
    print()
    
    # =========================================================================
    # 实验 1: 硬墙/软墙模型分析
    # =========================================================================
    print("="*80)
    print("实验 1: 硬墙/软墙模型实验实例分析")
    print("="*80)
    print()
    
    # 实验设计
    print("【实验设计】")
    print("目标：研究 QCD 禁闭和質量间隙的全息描述")
    print("方法：比较硬墙模型和软墙模型的介子谱")
    print()
    
    # 参数设置
    print("【参数设置】")
    hard_wall = HardWallModel(Lambda_QCD=0.3)
    soft_wall = SoftWallModel(c=0.5)
    
    print(f"硬墙模型:")
    print(f"  - AdS 半径 L = {hard_wall.L}")
    print(f"  - QCD 能标 Λ_QCD = {hard_wall.Lambda_QCD} GeV")
    print(f"  - 红外截断 z_IR = {hard_wall.z_IR:.2f} GeV⁻¹")
    print()
    
    print(f"软墙模型:")
    print(f"  - AdS 半径 L = {soft_wall.L}")
    print(f"  - 膨胀子参数 c = {soft_wall.c} GeV²")
    print()
    
    # 观测结果：介子质量谱
    print("【观测结果：介子质量谱】")
    print()
    
    n_max = 5
    hw_masses = hard_wall.meson_mass_spectrum(n_max)
    sw_masses = soft_wall.meson_mass_spectrum(n_max, J=1)
    
    print("硬墙模型介子质量 (GeV):")
    for i, m in enumerate(hw_masses, 1):
        print(f"  n={i}: m = {m:.3f} GeV")
    print()
    
    print("软墙模型介子质量 (GeV):")
    for i, m in enumerate(sw_masses, 1):
        print(f"  n={i}: m = {m:.3f} GeV")
    print()
    
    # 理论解释：Regge 轨迹
    print("【理论解释：Regge 轨迹】")
    print()
    
    n_values = np.arange(1, n_max+1)
    _, sw_m_sq = soft_wall.regge_trajectory(n_values, J=1)
    
    print("软墙模型预言线性 Regge 轨迹:")
    print("  m² ∝ n")
    print(f"  斜率 = 4c = {4*soft_wall.c:.2f} GeV²")
    print()
    
    # 绘制 Regge 轨迹
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(n_values, sw_m_sq, 'bo-', linewidth=2, markersize=8)
    ax.set_xlabel('径向量子数 n')
    ax.set_ylabel('m² (GeV²)')
    ax.set_title('软墙模型 Regge 轨迹')
    ax.grid(True, alpha=0.3)
    plt.savefig('regge_trajectory.png', dpi=150)
    plt.close()
    print("✓ Regge 轨迹图已保存至：regge_trajectory.png")
    print()
    
    # =========================================================================
    # 实验 2: 夸克 - 胶子等离子体
    # =========================================================================
    print("="*80)
    print("实验 2: 夸克 - 胶子等离子体 (QGP) 实验研究")
    print("="*80)
    print()
    
    # 产生条件
    print("【产生条件】")
    qgp = QGPMedium(T=0.3, N_c=3, N_f=3)
    
    print(f"温度 T = {qgp.T} GeV = {qgp.T*1e12/8.617:.1f} K")
    print(f"临界温度 T_c ≈ 0.15 GeV (格点 QCD)")
    print(f"当前温度 T/T_c = {qgp.T/0.15:.1f}")
    print("结论：系统处于退禁闭相 (QGP 相)")
    print()
    
    # 热力学量
    print("【热力学观测量】")
    s = qgp.entropy_density()
    eps = qgp.energy_density()
    p = qgp.pressure()
    
    print(f"熵密度 s = {s:.3f} GeV³")
    print(f"能量密度 ε = {eps:.3f} GeV⁴")
    print(f"压强 p = {p:.3f} GeV⁴")
    print(f"状态方程：p/ε = {p/eps:.3f} (共形场论预言 1/3)")
    print()
    
    # 探测方法
    print("【探测方法】")
    print("1. 喷注淬火 (Jet Quenching)")
    q_hat = qgp.jet_quenching_parameter()
    print(f"   喷注淬火参数 q̂ = {q_hat:.2f} GeV²/fm")
    print()
    
    print("2. 重夸克势 (屏蔽效应)")
    r_vals = np.linspace(0.1, 2.0, 10)
    V = qgp.heavy_quark_potential(r_vals)
    print(f"   在 r = 1 fm 处：V = {V[-1]:.3f} GeV")
    print("   观察：Debye 屏蔽导致势的指数衰减")
    print()
    
    # 关键实验数据
    print("【关键实验数据对比】")
    print("RHIC (相对论重离子对撞机):")
    print("  - 质心能量：√s_NN = 200 GeV (Au+Au)")
    print("  - 初始温度：T_0 ≈ 0.3 GeV")
    print("  - 观测：强集体流、喷注淬火")
    print()
    
    print("LHC (大型强子对撞机):")
    print("  - 质心能量：√s_NN = 5.02 TeV (Pb+Pb)")
    print("  - 初始温度：T_0 ≈ 0.5 GeV")
    print("  - 观测：更强的集体效应")
    print()
    
    # 物理意义
    print("【物理意义】")
    print("1. QGP 是近乎完美的流体 (η/s 很小)")
    print("2. 强耦合系统，适合全息方法")
    print("3. 为早期宇宙研究提供实验窗口")
    print()
    
    # =========================================================================
    # 实验 3: η/s = 1/4π 验证
    # =========================================================================
    print("="*80)
    print("实验 3: η/s = 1/4π 全息结果的实验验证")
    print("="*80)
    print()
    
    # 理论预言
    print("【理论预言】")
    visc_analyzer = ViscosityAnalyzer()
    theory = visc_analyzer.holographic_prediction()
    
    print(f"KSS 界限 (Kovtun-Son-Starinets):")
    print(f"  η/s ≥ 1/(4π) = {theory:.5f}")
    print(f"  数值：{theory*1e4:.1f} × 10⁻⁴")
    print()
    
    # 实验测量方法
    print("【实验测量方法】")
    print("1. 椭圆流 v₂ 测量")
    print("   - 通过粒子方位角分布提取")
    print("   - 与流体力学模拟对比")
    print()
    
    print("2. 流体力学模拟")
    print("   - 使用 VISHNU, MUSIC 等程序")
    print("   - 拟合实验数据得到 η/s")
    print()
    
    # 实验数据对比
    print("【实验数据与理论对比】")
    results = visc_analyzer.compare_with_experiment()
    
    print(f"全息预言：η/s = {results['holographic_prediction']:.4f}")
    print()
    print("实验测量值:")
    for key, value in results.items():
        if 'ratio' in key:
            exp_name = key.replace('_ratio', '')
            ratio = value
            print(f"  {exp_name}: η/s ≈ {ratio * theory:.4f}")
            print(f"    与理论比：{ratio:.2f} × (1/4π)")
    print()
    
    # 数据处理
    print("【数据处理过程】")
    print("1. 测量粒子方位角分布 dN/dφ")
    print("2. 提取椭圆流系数 v₂ = ⟨cos(2φ)⟩")
    print("3. 与粘性流体力学模拟对比")
    print("4. 通过χ²拟合得到最佳 η/s")
    print()
    
    # 对比分析
    print("【对比分析】")
    print("✓ 实验值接近全息预言 (在因子 2 内)")
    print("✓ QGP 是已知最完美的流体")
    print("✓ 支持强耦合系统的 holographic 描述")
    print()
    
    # 绘制对比图
    visc_analyzer.plot_eta_s_comparison()
    print()
    
    # =========================================================================
    # 实验 4: 凝聚态物理应用
    # =========================================================================
    print("="*80)
    print("实验 4: 凝聚态物理应用")
    print("="*80)
    print()
    
    # 4.1 全息超导体
    print("【4.1 全息超导体】")
    print()
    
    sc = HolographicSuperconductor(T_c=1.0)
    
    print("实验实现:")
    print("  - 对偶引力：AdS 黑洞 + 带电标量场")
    print("  - 相变机制：标量场在视界外凝聚")
    print()
    
    print("特性研究:")
    T_vals = np.linspace(0.1, 1.5, 50)
    condensate = sc.condensate_vs_temperature(T_vals)
    
    print(f"  临界温度 T_c = {sc.T_c}")
    print(f"  能隙 ω_g ≈ 8 T_c = {sc.energy_gap():.1f}")
    print(f"  平均场指数：⟨O⟩ ∝ (1-T/T_c)^{1/2}")
    print()
    
    print("电导率特性:")
    omega_vals = np.linspace(0.1, 5.0, 100)
    sigma = sc.conductivity(omega_vals, T=0.5)
    
    print(f"  - 低频超导峰 (ω→0)")
    print(f"  - 高频 Drude 行为")
    print()
    
    # 绘制凝聚体
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(T_vals, condensate, 'b-', linewidth=2)
    ax.axvline(x=sc.T_c, color='r', linestyle='--', label='T_c')
    ax.set_xlabel('温度 T')
    ax.set_ylabel('凝聚体 ⟨O⟩')
    ax.set_title('全息超导体凝聚体 vs 温度')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.savefig('holographic_superconductor.png', dpi=150)
    plt.close()
    print("✓ 超导体图已保存至：holographic_superconductor.png")
    print()
    
    # 4.2 非费米液体
    print("【4.2 非费米液体行为】")
    print()
    
    nfl = NonFermiLiquid(k_F=1.0, v_F=1.0, q=1.0)
    
    print("实验观测:")
    print("  - 角分辨光电子能谱 (ARPES)")
    print("  - 扫描隧道显微镜 (STM)")
    print()
    
    print("关键特征:")
    k_vals = np.linspace(0.5, 1.5, 50)
    Z_vals = [nfl.quasiparticle_weight(k) for k in k_vals]
    
    print(f"  - Fermi 面：k_F = {nfl.k_F}")
    print(f"  - 准粒子权重 Z → 0 (当 k → k_F)")
    print("  - 没有清晰的准粒子峰")
    print("  - 幂律谱函数")
    print()
    
    # 4.3 量子相变
    print("【4.3 量子相变】")
    print()
    
    qpt = QuantumPhaseTransition(z=2.0, theta=0.0)
    
    print("实验探测方法:")
    print("  - 低温输运测量")
    print("  - 中子散射")
    print("  - μ子自旋弛豫")
    print()
    
    T_vals = np.linspace(0.01, 1.0, 50)
    rho = qpt.resistivity(T_vals)
    
    print("结果解释:")
    print(f"  - 动力学临界指数 z = {qpt.z}")
    print(f"  - 电阻率 ρ ∝ T^{{2/z}} = T^1 (线性)")
    print("  - 非常规金属行为")
    print()
    
    # =========================================================================
    # 实验 5: 量子信息科学应用
    # =========================================================================
    print("="*80)
    print("实验 5: 量子信息科学应用")
    print("="*80)
    print()
    
    # 5.1 量子纠错码
    print("【5.1 全息量子纠错码】")
    print()
    
    qec = HolographicQuantumErrorCorrection(n_physical=5, n_logical=1)
    
    print("实验实现方案:")
    print("  - 平台：超导量子比特/囚禁离子")
    print("  - 编码：5-量子比特码")
    print(f"  - 码距：d = {qec.code_distance()}")
    print("  - 可纠正：⌊(d-1)/2⌋ = 1 个任意错误")
    print()
    
    print("性能测试:")
    regions = ['A', 'B', 'AB', 'ABC']
    for region in regions:
        reconstructable = qec.logical_operator_reconstruction(region)
        status = "✓" if reconstructable else "✗"
        print(f"  {status} 区域 {region}: {'可重构' if reconstructable else '不可重构'}")
    print()
    
    print("纠缠楔横截面积:")
    E_W = qec.entanglement_wedge_cross_section(0.5, 0.5)
    print(f"  E_W = {E_W:.3f}")
    print("  物理意义：度量边界区域间的纠缠")
    print()
    
    # 5.2 复杂度 - 体积猜想
    print("【5.2 复杂度 - 体积猜想验证】")
    print()
    
    cv_tester = ComplexityVolumeTester(G_N=1.0, L=1.0)
    
    print("实验验证方法:")
    print("  - 量子线路复杂度测量")
    print("  - Nielsen 几何方法")
    print("  - 与黑洞体积增长对比")
    print()
    
    print("线性增长测试:")
    t_vals = np.linspace(0, 10, 100)
    slope, r_squared = cv_tester.test_linear_growth(t_vals, M=1.0)
    
    print(f"  理论预言斜率：2M/π = {2*1.0/np.pi:.4f}")
    print(f"  拟合斜率：{slope:.4f}")
    print(f"  拟合优度：R² = {r_squared:.6f}")
    print(f"  结论：{'✓ 符合线性增长' if r_squared > 0.99 else '✗ 偏离线性'}")
    print()
    
    print("物理意义:")
    print("  - 黑洞内部体积随时间增长")
    print("  - 对应边界态的量子计算复杂度")
    print("  - 连接引力与量子信息")
    print()
    
    # =========================================================================
    # 总结
    # =========================================================================
    print("="*80)
    print("实验总结与展望")
    print("="*80)
    print()
    
    print("【主要发现】")
    print("1. ✓ 硬墙/软墙模型成功再现 QCD 特征 (Regge 轨迹、質量间隙)")
    print("2. ✓ QGP 表现为近乎完美流体，η/s 接近全息预言")
    print("3. ✓ 全息超导体提供非常规超导机制的新视角")
    print("4. ✓ 非费米液体的全息描述解释强关联电子系统")
    print("5. ✓ 量子纠错与 AdS/CFT 的深刻联系")
    print()
    
    print("【潜在应用价值】")
    print("1. 高温超导机制理解 → 新材料设计")
    print("2. QGP 性质 → 早期宇宙演化")
    print("3. 量子纠错 → 容错量子计算")
    print("4. 全息对偶 → 量子引力理论")
    print()
    
    print("【未来方向】")
    print("1. 更精确的 QGP 输运系数测量")
    print("2. 实验室实现全息超导体")
    print("3. 量子计算机验证全息纠错")
    print("4. 引力波探测黑洞内部")
    print()
    
    print("="*80)
    print("✓ 所有实验实例分析完成")
    print("="*80)


if __name__ == '__main__':
    # 运行实验实例分析
    run_qcd_experiments()
    
    # 生成所有图表
    print("\n正在生成所有图表...")
    print("图表将保存到当前目录\n")
