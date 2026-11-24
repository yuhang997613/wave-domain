from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

"""
弦理论模拟世界 - 弦振动模块

本模块实现弦振动模拟:
- StringVibration: 弦振动求解器
- ResonanceMode: 共振模式
- ProbabilityCloud: 自相似概率云
"""

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any, Callable
import numpy as np

def _pearson_r2(x, y):
    """手写 Pearson 相关系数平方 (避免 np.corrcoef 的 OpenBLAS 崩溃)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2: return 1.0
    xm = x.mean(); ym = y.mean()
    num = float(np.sum((x - xm) * (y - ym)))
    den = float(np.sqrt(np.sum((x - xm) ** 2) * np.sum((y - ym) ** 2)))
    if den == 0: return 1.0
    r = num / den
    return float(np.clip(r, -1.0, 1.0)) ** 2

def _stable_linfit(x, y):
    """手写线性最小二乘 (避免 np.polyfit/lstsq 在 OpenBLAS 下的线程崩溃)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2:
        return 0.0, 0.0
    xm = x.mean(); ym = y.mean()
    den = float(np.sum((x - xm) ** 2))
    slope = float(np.sum((x - xm) * (y - ym)) / den) if den != 0 else 0.0
    intercept = float(ym - slope * xm)
    return slope, intercept


from numpy.typing import NDArray
from scipy import fft
import matplotlib.pyplot as plt


@dataclass
class ResonanceMode:
    """
    共振模式类 - 表示弦的振动模式
    
    属性:
        mode_number: 模式数 (n)
        frequency: 频率
        amplitude: 振幅
        phase: 相位
        wavelength: 波长
    
    方法:
        get_wave_function(): 获取波函数
        get_energy(): 获取能量
        superpose(): 叠加
    """
    
    mode_number: int
    frequency: float
    amplitude: float = 1.0
    phase: float = 0.0
    wavelength: Optional[float] = None
    string_length: float = 1.0
    
    def __post_init__(self):
        """初始化后处理"""
        if self.wavelength is None:
            # 对于固定端点弦：λ_n = 2L/n
            self.wavelength = 2 * self.string_length / self.mode_number
        
        # 波数 k = 2π/λ
        self.wavenumber = 2 * np.pi / self.wavelength
        
        # 角频率 ω = 2πf
        self.angular_frequency = 2 * np.pi * self.frequency
    
    @classmethod
    def fundamental_mode(cls,
                        string_length: float = 1.0,
                        tension: float = 1.0,
                        mass_density: float = 0.01) -> 'ResonanceMode':
        """
        创建基频模式
        
        参数:
            string_length: 弦长度
            tension: 张力
            mass_density: 线密度
        
        返回:
            基频模式
        """
        # 波速 v = √(T/μ)
        wave_speed = np.sqrt(tension / mass_density)
        
        # 基频 f₁ = v/(2L)
        frequency = wave_speed / (2 * string_length)
        
        return cls(
            mode_number=1,
            frequency=frequency,
            string_length=string_length
        )
    
    @classmethod
    def harmonic_mode(cls,
                     n: int,
                     fundamental: 'ResonanceMode') -> 'ResonanceMode':
        """
        创建谐波模式
        
        参数:
            n: 谐波次数
            fundamental: 基频模式
        
        返回:
            第 n 次谐波模式
        """
        return cls(
            mode_number=n,
            frequency=n * fundamental.frequency,
            amplitude=fundamental.amplitude,
            string_length=fundamental.string_length
        )
    
    def get_wave_function(self,
                         x: NDArray,
                         t: float = 0.0) -> NDArray:
        """
        获取波函数
        
        ψ(x,t) = A sin(kx) cos(ωt + φ)
        
        参数:
            x: 位置数组
            t: 时间
        
        返回:
            波函数值
        """
        # 驻波解
        spatial_part = np.sin(self.wavenumber * x)
        temporal_part = np.cos(self.angular_frequency * t + self.phase)
        
        return self.amplitude * spatial_part * temporal_part
    
    def get_energy(self,
                  mass_density: float = 0.01) -> float:
        """
        计算模式能量
        
        E = (1/4) μ L ω² A²
        
        参数:
            mass_density: 线密度
        
        返回:
            能量
        """
        energy = 0.25 * mass_density * self.string_length * \
                 self.angular_frequency**2 * self.amplitude**2
        
        return energy
    
    def get_quantum_energy(self,
                          hbar: float = 1.054571817e-34) -> float:
        """
        计算量子化能量
        
        E_n = ℏω(n + 1/2)
        
        参数:
            hbar: 约化普朗克常数
        
        返回:
            量子化能量
        """
        return hbar * self.angular_frequency * (self.mode_number + 0.5)
    
    def __repr__(self) -> str:
        return (f"ResonanceMode(n={self.mode_number}, "
                f"f={self.frequency:.2f}Hz, "
                f"λ={self.wavelength:.2e}m)")


@dataclass
class StringVibration:
    """
    弦振动求解器
    
    属性:
        length: 弦长度
        tension: 张力
        mass_density: 线密度
        modes: 振动模式列表
    
    方法:
        solve_wave_equation(): 求解波动方程
        get_modes(): 获取振动模式
        animate(): 动画演示
    """
    
    length: float = 1.0
    tension: float = 1.0
    mass_density: float = 0.01
    modes: List[ResonanceMode] = field(default_factory=list)
    boundary_conditions: str = 'fixed'  # fixed, periodic, free
    
    def __post_init__(self):
        """初始化后处理"""
        # 计算波速
        self.wave_speed = np.sqrt(self.tension / self.mass_density)
        
        # 如果没有模式，创建基频
        if not self.modes:
            fundamental = ResonanceMode.fundamental_mode(
                self.length, self.tension, self.mass_density
            )
            self.modes.append(fundamental)
    
    @classmethod
    def create_with_modes(cls,
                         n_modes: int = 10,
                         **kwargs) -> 'StringVibration':
        """
        创建包含多个模式的弦振动
        
        参数:
            n_modes: 模式数量
            **kwargs: 其他参数
        
        返回:
            StringVibration 对象
        """
        string = cls(**kwargs)
        
        # 创建基频
        fundamental = ResonanceMode.fundamental_mode(
            string.length, string.tension, string.mass_density
        )
        
        # 创建谐波
        string.modes = [
            ResonanceMode.harmonic_mode(n, fundamental)
            for n in range(1, n_modes + 1)
        ]
        
        return string
    
    def solve_wave_equation(self,
                           initial_displacement: Optional[Callable] = None,
                           initial_velocity: Optional[Callable] = None,
                           n_points: int = 100,
                           n_steps: int = 100,
                           total_time: float = 1.0) -> Tuple[NDArray, NDArray, NDArray]:
        """
        求解波动方程
        
        ∂²ψ/∂t² = v² ∂²ψ/∂x²
        
        参数:
            initial_displacement: 初始位移函数 ψ(x,0)
            initial_velocity: 初始速度函数 ∂ψ/∂t(x,0)
            n_points: 空间点数
            n_steps: 时间步数
            total_time: 总时间
        
        返回:
            (x_grid, t_grid, psi(x,t))
        """
        # 创建网格
        x = np.linspace(0, self.length, n_points)
        t = np.linspace(0, total_time, n_steps)
        
        dx = x[1] - x[0]
        dt = t[1] - t[0]
        
        # 稳定性条件：CFL 数
        cfl = self.wave_speed * dt / dx
        if cfl > 1:
            print(f"警告：CFL 数={cfl:.2f} > 1，可能不稳定")
        
        # 初始化波函数
        psi = np.zeros((n_steps, n_points))
        
        # 初始条件
        if initial_displacement:
            psi[0, :] = initial_displacement(x)
        else:
            # 使用模式叠加
            for mode in self.modes:
                psi[0, :] += mode.get_wave_function(x, t=0)
        
        # 初始速度
        if initial_velocity:
            # 使用中心差分
            psi[1, :] = psi[0, :] + dt * initial_velocity(x)
        else:
            # 从零速度开始
            psi[1, :] = psi[0, :]
        
        # 时间演化 (有限差分法)
        for i in range(1, n_steps - 1):
            for j in range(1, n_points - 1):
                # 波动方程的有限差分格式
                psi[i+1, j] = (2 * psi[i, j] - psi[i-1, j] +
                              cfl**2 * (psi[i, j+1] - 2*psi[i, j] + psi[i, j-1]))
            
            # 边界条件
            if self.boundary_conditions == 'fixed':
                psi[i+1, 0] = 0
                psi[i+1, -1] = 0
            elif self.boundary_conditions == 'free':
                # 自由端点：∂ψ/∂x = 0
                psi[i+1, 0] = psi[i+1, 1]
                psi[i+1, -1] = psi[i+1, -2]
        
        return x, t, psi
    
    def get_modes(self) -> List[ResonanceMode]:
        """获取所有振动模式"""
        return self.modes
    
    def add_mode(self,
                mode: ResonanceMode) -> None:
        """添加振动模式"""
        self.modes.append(mode)
    
    def get_total_energy(self) -> float:
        """获取总能量"""
        total_energy = 0.0
        for mode in self.modes:
            total_energy += mode.get_energy(self.mass_density)
        return total_energy
    
    def get_dispersion_relation(self,
                               n_points: int = 100) -> Tuple[NDArray, NDArray]:
        """
        获取色散关系
        
        ω(k) = vk
        
        参数:
            n_points: 点数
        
        返回:
            (k_array, omega_array)
        """
        k = np.linspace(0, 2*np.pi/self.length, n_points)
        omega = self.wave_speed * k
        
        return k, omega
    
    def plot_modes(self,
                  t: float = 0.0,
                  save_path: Optional[str] = None) -> None:
        """
        绘制振动模式
        
        参数:
            t: 时间
            save_path: 保存路径
        """
        x = np.linspace(0, self.length, 1000)
        
        fig, axes = plt.subplots(len(self.modes), 1, figsize=(10, 2*len(self.modes)))
        
        if len(self.modes) == 1:
            axes = [axes]
        
        for i, ax in enumerate(axes):
            mode = self.modes[i]
            psi = mode.get_wave_function(x, t)
            
            ax.plot(x, psi, 'b-', linewidth=2)
            ax.set_title(f'Mode {mode.mode_number}: f={mode.frequency:.2f}Hz')
            ax.grid(True, alpha=0.3)
            ax.set_ylim(-1.5, 1.5)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        else:
            plt.show()
    
    def __repr__(self) -> str:
        return (f"StringVibration(L={self.length:.2f}m, "
                f"v={self.wave_speed:.2f}m/s, "
                f"modes={len(self.modes)})")


@dataclass
class ProbabilityCloud:
    """
    自相似概率云
    
    属性:
        density_grid: 密度网格
        fractal_dimension: 分形维数
        self_similarity: 自相似性参数
    
    方法:
        compute_density(): 计算概率密度
        generate_cloud(): 生成概率云
        analyze_fractal(): 分析分形结构
    """
    
    density_grid: Optional[NDArray] = None
    fractal_dimension: float = 0.0
    self_similarity: float = 0.0
    grid_range: Tuple[float, float] = (-1.0, 1.0)
    
    @classmethod
    def from_wave_function(cls,
                          wave_function: NDArray,
                          grid: NDArray) -> 'ProbabilityCloud':
        """
        从波函数创建概率云
        
        参数:
            wave_function: 波函数值
            grid: 空间网格
        
        返回:
            ProbabilityCloud 对象
        """
        # 概率密度 ρ = |ψ|²
        density = np.abs(wave_function)**2
        
        # 归一化
        density /= np.trapz(density, grid)
        
        cloud = cls(
            density_grid=density,
            grid_range=(grid[0], grid[-1])
        )
        
        # 计算分形维数
        cloud.analyze_fractal()
        
        return cloud
    
    @classmethod
    def from_string_modes(cls,
                         string: StringVibration,
                         n_points: int = 100,
                         time: float = 0.0) -> 'ProbabilityCloud':
        """
        从弦振动模式创建概率云
        
        参数:
            string: 弦振动对象
            n_points: 点数
            time: 时间
        
        返回:
            ProbabilityCloud 对象
        """
        x = np.linspace(0, string.length, n_points)
        
        # 叠加所有模式
        total_wave = np.zeros(n_points, dtype=complex)
        for mode in string.modes:
            wave = mode.get_wave_function(x, time)
            total_wave += wave
        
        return cls.from_wave_function(total_wave, x)
    
    def compute_density(self,
                       position: Optional[NDArray] = None) -> NDArray:
        """
        计算概率密度
        
        参数:
            position: 位置 (可选，默认返回整个网格)
        
        返回:
            概率密度
        """
        if self.density_grid is None:
            raise ValueError("密度网格未初始化")
        
        if position is None:
            return self.density_grid
        else:
            # 插值
            x_grid = np.linspace(self.grid_range[0], self.grid_range[1],
                               len(self.density_grid))
            return np.interp(position, x_grid, self.density_grid)
    
    def generate_cloud(self,
                      n_samples: int = 10000,
                      seed: Optional[int] = None) -> NDArray:
        """
        生成概率云采样
        
        参数:
            n_samples: 采样点数
            seed: 随机种子
        
        返回:
            采样点
        """
        if seed is not None:
            np.random.seed(seed)
        
        if self.density_grid is None:
            raise ValueError("密度网格未初始化")
        
        # 创建累积分布函数
        x_grid = np.linspace(self.grid_range[0], self.grid_range[1],
                           len(self.density_grid))
        cdf = np.cumsum(self.density_grid)
        cdf /= cdf[-1]
        
        # 随机采样
        random_values = np.random.rand(n_samples)
        samples = np.interp(random_values, cdf, x_grid)
        
        return samples
    
    def analyze_fractal(self,
                       method: str = 'box_counting') -> Dict[str, float]:
        """
        分析分形结构
        
        参数:
            method: 分析方法 ('box_counting', 'correlation')
        
        返回:
            分形分析结果
        """
        if self.density_grid is None:
            raise ValueError("密度网格未初始化")
        
        if method == 'box_counting':
            return self._box_counting_dimension()
        elif method == 'correlation':
            return self._correlation_dimension()
        else:
            raise ValueError(f"未知方法：{method}")
    
    def _box_counting_dimension(self) -> Dict[str, float]:
        """
        计算盒计数维数
        
        返回:
            分形维数信息
        """
        # 简化实现：使用不同尺度的覆盖数
        sizes = []
        counts = []
        
        density = self.density_grid
        n = len(density)
        
        # 不同尺度的盒子
        for scale in [2, 4, 8, 16, 32]:
            if n % scale != 0:
                continue
            
            # 重新采样
            reshaped = density[:n - n%scale].reshape(-1, scale)
            # 计算非空盒子数
            count = np.sum(np.any(reshaped > 0.01 * np.max(density), axis=1))
            
            sizes.append(scale)
            counts.append(count)
        
        if len(sizes) < 2:
            self.fractal_dimension = 1.0
            return {'dimension': 1.0, 'method': 'box_counting'}
        
        # 拟合分形维数：N(ε) ∝ ε^(-D)
        log_sizes = np.log(sizes)
        log_counts = np.log(counts)
        
        # 线性拟合 (手写最小二乘, 避免 np.linalg.lstsq 的 OpenBLAS 线程崩溃)
        n_pts = len(log_sizes)
        x_mean = sum(log_sizes) / n_pts
        y_mean = sum(log_counts) / n_pts
        num = sum((x - x_mean) * (y - y_mean) for x, y in zip(log_sizes, log_counts))
        den = sum((x - x_mean) ** 2 for x in log_sizes)
        slope = (num / den) if den != 0 else 0.0
        dimension = -slope
        
        self.fractal_dimension = dimension
        
        # 计算自相似性
        self.self_similarity = self._calculate_self_similarity()
        
        return {
            'dimension': dimension,
            'method': 'box_counting',
            'fit_quality': _pearson_r2(log_sizes, log_counts)
        }
    
    def _correlation_dimension(self) -> Dict[str, float]:
        """
        计算关联维数
        
        返回:
            分形维数信息
        """
        # 生成采样点
        samples = self.generate_cloud(n_samples=1000)
        
        # 计算关联积分
        distances = np.abs(samples[:, None] - samples[None, :])
        
        radii = np.logspace(-3, 0, 20)
        correlation_integral = []
        
        for r in radii:
            # 距离小于 r 的点对比例
            C = np.sum(distances < r) / len(samples)**2
            correlation_integral.append(C)
        
        # 拟合关联维数：C(r) ∝ r^D
        log_radii = np.log(radii)
        log_C = np.log(correlation_integral)
        
        # 排除饱和区域
        valid = np.isfinite(log_C) & (log_C > -10)
        slope, _ = _stable_linfit(log_radii[valid], log_C[valid])
        
        dimension = slope
        
        return {
            'dimension': dimension,
            'method': 'correlation'
        }
    
    def _calculate_self_similarity(self) -> float:
        """
        计算自相似性度量
        
        返回:
            自相似性参数 (0-1)
        """
        density = self.density_grid
        
        # 使用自相关函数
        autocorr = np.correlate(density, density, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        
        # 归一化
        autocorr /= autocorr[0]
        
        # 寻找次级峰值
        peaks = []
        for i in range(1, len(autocorr) - 1):
            if autocorr[i] > autocorr[i-1] and autocorr[i] > autocorr[i+1]:
                if autocorr[i] > 0.1:  # 显著峰值
                    peaks.append(autocorr[i])
        
        if not peaks:
            return 0.0
        
        # 自相似性 = 平均次级峰值高度
        self_similarity = np.mean(peaks)
        
        return min(1.0, self_similarity)
    
    def plot_density(self,
                    save_path: Optional[str] = None) -> None:
        """
        绘制概率密度
        
        参数:
            save_path: 保存路径
        """
        if self.density_grid is None:
            raise ValueError("密度网格未初始化")
        
        x = np.linspace(self.grid_range[0], self.grid_range[1],
                       len(self.density_grid))
        
        plt.figure(figsize=(10, 6))
        plt.plot(x, self.density_grid, 'b-', linewidth=2)
        plt.fill_between(x, self.density_grid, alpha=0.3)
        plt.xlabel('Position')
        plt.ylabel('Probability Density')
        plt.title(f'Probability Cloud (D={self.fractal_dimension:.3f})')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        else:
            plt.show()
    
    def plot_samples(self,
                    n_samples: int = 10000,
                    save_path: Optional[str] = None) -> None:
        """
        绘制采样点
        
        参数:
            n_samples: 采样点数
            save_path: 保存路径
        """
        samples = self.generate_cloud(n_samples)
        
        plt.figure(figsize=(10, 2))
        plt.hist(samples, bins=100, density=True, alpha=0.7, color='blue')
        
        if self.density_grid is not None:
            x = np.linspace(self.grid_range[0], self.grid_range[1],
                          len(self.density_grid))
            plt.plot(x, self.density_grid, 'r-', linewidth=2)
        
        plt.xlabel('Position')
        plt.ylabel('Density')
        plt.title(f'Probability Cloud Samples (n={n_samples})')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        else:
            plt.show()
    
    def __repr__(self) -> str:
        return (f"ProbabilityCloud(D={self.fractal_dimension:.3f}, "
                f"self-similarity={self.self_similarity:.3f})")
