"""
物理世界引擎 — 基于弦理论的环境模拟

职责:
1. 维护环境波函数 Ψ_env
2. 处理Agent行动对物理世界的影响
3. 提供Agent感知接口
4. 弦振动模式演化
"""

import torch
import numpy as np
from typing import Dict, Optional, Tuple, List

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.core.config import WorldConfig


class StringVibrationSimulator:
    """
    弦振动模拟器
    
    弦振动模式: f_n = nv/2L
    波形: y(x,t) = Σ A_n·sin(nπx/L)·cos(2πf_n·t)
    """
    
    def __init__(self, length: float = 1.0, tension: float = 1.0,
                 n_modes: int = 64, linear_density: float = 1.0):
        self.length = length
        self.tension = tension
        self.n_modes = n_modes
        self.linear_density = linear_density
        
        # 波速 v = √(T/μ)
        self.wave_speed = np.sqrt(tension / linear_density)
        
        # 振动模式振幅和相位 (可更新)
        self.mode_amplitudes = np.random.randn(n_modes) * 0.1
        self.mode_phases = np.random.uniform(0, 2 * np.pi, n_modes)
        
        # 频率 f_n = nv/2L
        self.frequencies = np.array([
            n * self.wave_speed / (2 * length) 
            for n in range(1, n_modes + 1)
        ])
    
    def compute_modes(self) -> Dict[str, np.ndarray]:
        """计算当前振动模式"""
        return {
            'frequencies': self.frequencies,
            'amplitudes': self.mode_amplitudes.copy(),
            'phases': self.mode_phases.copy(),
            'wave_speed': self.wave_speed,
        }
    
    def get_waveform(self, n_points: int = 256, t: float = 0.0) -> np.ndarray:
        """获取弦波形"""
        x = np.linspace(0, self.length, n_points)
        waveform = np.zeros(n_points)
        
        for n in range(self.n_modes):
            k_n = (n + 1) * np.pi / self.length
            omega_n = 2 * np.pi * self.frequencies[n]
            waveform += self.mode_amplitudes[n] * np.sin(k_n * x) * np.cos(omega_n * t + self.mode_phases[n])
        
        return waveform
    
    def apply_force(self, force_profile: np.ndarray):
        """施加外力 (改变振动模式)"""
        # 将力投影到振动模式
        n_points = len(force_profile)
        x = np.linspace(0, self.length, n_points)
        
        for n in range(self.n_modes):
            k_n = (n + 1) * np.pi / self.length
            mode_shape = np.sin(k_n * x)
            # 投影系数
            projection = np.sum(force_profile * mode_shape) / n_points
            self.mode_amplitudes[n] += 0.01 * projection
    
    def evolve(self, dt: float, damping: float = 0.001):
        """时间演化"""
        # 相位演化
        self.mode_phases += 2 * np.pi * self.frequencies * dt
        
        # 阻尼衰减
        self.mode_amplitudes *= (1 - damping)
        
        # 归一化
        norm = np.sqrt(np.sum(self.mode_amplitudes ** 2))
        if norm > 0:
            self.mode_amplitudes /= norm
    
    def to_wavefunction(self, n_points: int = 256, t: float = 0.0) -> ComplexWaveTensor:
        """转换为波函数"""
        waveform = self.get_waveform(n_points, t)
        amplitude = np.abs(waveform) + 0.01  # 避免零振幅
        phase = np.angle(waveform + 0.01j)
        
        return ComplexWaveTensor(
            amplitude=torch.tensor(amplitude, dtype=torch.float32),
            phase=torch.tensor(phase, dtype=torch.float32)
        )


class TopologicalAnalyzer:
    """
    拓扑数据分析器 (简化TDA)
    
    计算持久同调特征
    """
    
    def __init__(self):
        self._feature_dim = 16
    
    def compute_persistence(self, wave: ComplexWaveTensor, 
                            max_dim: int = 2) -> Dict[str, np.ndarray]:
        """
        计算波函数的拓扑特征
        
        简化实现: 使用峰值检测和连接组件分析
        """
        data = wave.to_complex().real.numpy()
        n = len(data)
        
        # 0维: 连接组件 (峰值检测)
        peaks = self._find_peaks(data)
        n_components = len(peaks)
        
        # 1维: 环 (周期性模式检测)
        n_cycles = self._count_cycles(data)
        
        # 持久性图 (简化)
        persistence_diagram = self._compute_persistence_diagram(data)
        
        return {
            'n_components': n_components,
            'n_cycles': n_cycles,
            'persistence_diagram': persistence_diagram,
            'betti_numbers': np.array([n_components, n_cycles]),
            'euler_characteristic': n_components - n_cycles,
        }
    
    def _find_peaks(self, data: np.ndarray) -> List[int]:
        """找到数据中的峰值"""
        peaks = []
        for i in range(1, len(data) - 1):
            if data[i] > data[i-1] and data[i] > data[i+1]:
                peaks.append(i)
        return peaks
    
    def _count_cycles(self, data: np.ndarray) -> int:
        """计算周期性模式 (简化)"""
        # 使用自相关检测周期性
        if len(data) < 4:
            return 0
        autocorr = np.correlate(data - np.mean(data), data - np.mean(data), mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        peaks = self._find_peaks(autocorr[1:])
        return min(len(peaks), 5)  # 限制最大环数
    
    def _compute_persistence_diagram(self, data: np.ndarray, 
                                     n_bins: int = 20) -> np.ndarray:
        """计算持久性图 (简化版)"""
        min_val, max_val = data.min(), data.max()
        if max_val - min_val < 1e-10:
            return np.zeros((n_bins, 2))
        
        histogram, _ = np.histogram(data, bins=n_bins, range=(min_val, max_val))
        persistence = np.zeros((n_bins, 2))
        persistence[:, 0] = np.linspace(min_val, max_val, n_bins)  # birth
        persistence[:, 1] = histogram.astype(float) / max(1, histogram.max())  # death (归一化)
        
        return persistence


class PhysicalWorldEngine:
    """
    物理世界引擎 — 基于弦理论的环境模拟
    
    职责:
    1. 维护环境波函数 Ψ_env
    2. 处理Agent行动影响
    3. 提供Agent感知接口
    4. 弦振动模式演化
    """
    
    def __init__(self, cfg: WorldConfig):
        self.cfg = cfg
        
        # 弦振动
        self.string_vibration = StringVibrationSimulator(
            length=cfg.string_length,
            tension=cfg.string_tension,
            n_modes=cfg.n_modes
        )
        
        # TDA拓扑分析
        self.tda = TopologicalAnalyzer()
        
        # 环境波函数 (初始化为弦振动波函数)
        self.env_wavefunction = self.string_vibration.to_wavefunction(256)
        
        # TDA特征
        self.tda_features = self.tda.compute_persistence(self.env_wavefunction)
        
        # 时间
        self.time = 0.0
        
        # Agent位置 → 局部环境缓存
        self._n_points = 256
        self._spatial_grid = np.linspace(0, cfg.string_length, self._n_points)
    
    def perceive(self, agent_position: np.ndarray,
                 agent_wave: ComplexWaveTensor) -> ComplexWaveTensor:
        """
        Agent感知物理世界
        
        Ψ_perceive = Ψ_env ⊗ Ψ_agent (在agent位置的波函数值)
        """
        # 获取局部波函数
        local_env = self._get_local_wavefunction(agent_position)
        
        # 与环境波函数干涉 (感知)
        perceived = local_env.interference_with(agent_wave, alpha=0.6)
        
        return perceived
    
    def apply_action(self, agent_id: int, action: ComplexWaveTensor) -> Dict:
        """
        Agent行动影响物理世界
        
        Ψ_env' = Ψ_env + α·action (微扰)
        """
        # 微扰环境波函数
        action_data = action.to_complex().real.numpy()
        # 确保1D
        if action_data.ndim > 1:
            action_data = action_data.flatten()
        if len(action_data) != self._n_points:
            # 调整大小
            action_data = np.interp(
                self._spatial_grid,
                np.linspace(0, 1, len(action_data)),
                action_data
            )
        
        perturbation_strength = 0.01
        self.string_vibration.apply_force(perturbation_strength * action_data)
        
        # 更新环境波函数
        self.env_wavefunction = self.string_vibration.to_wavefunction(self._n_points, self.time)
        
        return {
            'agent_id': agent_id,
            'perturbation_norm': np.linalg.norm(action_data),
        }
    
    def evolve(self, dt: float) -> Dict:
        """物理世界时间演化"""
        self.time += dt
        
        # 弦振动演化
        self.string_vibration.evolve(dt)
        
        # 更新环境波函数
        self.env_wavefunction = self.string_vibration.to_wavefunction(self._n_points, self.time)
        
        # TDA更新 (周期性)
        if int(self.time / dt) % 10 == 0:
            self.tda_features = self.tda.compute_persistence(self.env_wavefunction)
        
        return {
            'time': self.time,
            'vibration_modes': self.string_vibration.compute_modes(),
            'tda_features': self.tda_features,
        }
    
    def _get_local_wavefunction(self, agent_position: np.ndarray) -> ComplexWaveTensor:
        """获取agent位置的局部波函数"""
        # 找到最近的空间网格点
        if agent_position.ndim > 0:
            pos = agent_position[0] % self.cfg.string_length
        else:
            pos = agent_position % self.cfg.string_length
        
        idx = int(pos / self.cfg.string_length * (self._n_points - 1))
        idx = max(0, min(idx, self._n_points - 1))
        
        # 取局部窗口
        window_size = 16
        start = max(0, idx - window_size // 2)
        end = min(self._n_points, idx + window_size // 2)
        
        local_wave = self.env_wavefunction.extract_slice(slice(start, end))
        
        # 填充到标准大小
        target_size = 128
        if local_wave.shape[0] < target_size:
            pad_size = target_size - local_wave.shape[0]
            padded_amp = torch.nn.functional.pad(local_wave.amplitude, (0, pad_size))
            padded_phase = torch.nn.functional.pad(local_wave.phase, (0, pad_size))
            local_wave = ComplexWaveTensor(amplitude=padded_amp, phase=padded_phase)
        
        return local_wave
    
    def get_world_state(self) -> Dict:
        """获取世界状态"""
        return {
            'time': self.time,
            'env_wavefunction_norm': self.env_wavefunction.norm,
            'env_wavefunction_entropy': self.env_wavefunction.entropy(),
            'tda_features': self.tda_features,
            'vibration_modes': self.string_vibration.compute_modes(),
        }
