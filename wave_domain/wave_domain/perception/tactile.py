"""
触觉/力觉感知 — 将压力/温度/振动编码为波域张量

核心组件:
- TactileEncoder: 压力/温度/振动 → 波张量
- PressureMap: 2D 压力分布 → 波振幅图
- TemperatureSensor: 温度 → 波频率调制
- VibrationSensor: 振动频率 → 波振荡
- TextureClassifier: 纹理特征 → 波模式
"""

import numpy as np
from typing import Tuple, Optional, List, Dict
from dataclasses import dataclass

import torch

from wave_domain.core.wave_tensor import ComplexWaveTensor


def _numpy_to_wave(amplitude: np.ndarray, phase: np.ndarray) -> ComplexWaveTensor:
    """将 numpy 振幅/相位数组转换为 ComplexWaveTensor"""
    amp_tensor = torch.from_numpy(np.ascontiguousarray(amplitude)).float()
    phase_tensor = torch.from_numpy(np.ascontiguousarray(phase)).float()
    return ComplexWaveTensor(amplitude=amp_tensor, phase=phase_tensor)


# ───────── TactileEncoder ─────────

class TactileEncoder:
    """
    触觉编码器: 将压力/温度/振动数据编码为波张量

    将三种触觉信号融合为统一波张量:
    - 压力 → 振幅
    - 温度 → 相位 (频率调制)
    - 振动 → 叠加振荡

    Args:
        wave_dim: 输出波维度
        pressure_range: 压力范围 (min, max)
        temperature_range: 温度范围 (min, max)
    """

    def __init__(self, wave_dim: int = 128,
                 pressure_range: Tuple[float, float] = (0.0, 100.0),
                 temperature_range: Tuple[float, float] = (-20.0, 60.0)):
        self.wave_dim = wave_dim
        self.pressure_range = pressure_range
        self.temperature_range = temperature_range

    def encode(self, pressure: np.ndarray, temperature: np.ndarray,
               vibration: np.ndarray) -> ComplexWaveTensor:
        """
        编码触觉数据为波张量

        Args:
            pressure: 压力值数组, shape (n,) 或标量
            temperature: 温度值数组, shape (n,) 或标量
            vibration: 振动值数组, shape (n,) 或标量

        Returns:
            ComplexWaveTensor, shape (wave_dim,)
        """
        # 确保为一维
        p = np.atleast_1d(pressure.astype(np.float64)).flatten()
        t = np.atleast_1d(temperature.astype(np.float64)).flatten()
        v = np.atleast_1d(vibration.astype(np.float64)).flatten()

        # 归一化到 [0, 1]
        p_norm = np.clip((p - self.pressure_range[0]) /
                         (self.pressure_range[1] - self.pressure_range[0] + 1e-10), 0, 1)
        t_norm = np.clip((t - self.temperature_range[0]) /
                         (self.temperature_range[1] - self.temperature_range[0] + 1e-10), 0, 1)
        v_norm = np.clip(np.abs(v) / (np.abs(v).max() + 1e-10), 0, 1)

        # 上/下采样到 wave_dim
        p_resampled = self._resample(p_norm, self.wave_dim)
        t_resampled = self._resample(t_norm, self.wave_dim)
        v_resampled = self._resample(v_norm, self.wave_dim)

        # 压力 → 振幅基底
        amplitude = p_resampled * 0.5 + 0.1  # 最小振幅 0.1

        # 温度 → 相位 (频率调制)
        phase = t_resampled * np.pi  # [0, π]

        # 振动 → 叠加振荡
        vibration_signal = v_resampled * np.sin(
            2 * np.pi * np.linspace(0, 4, self.wave_dim) * v_resampled
        )
        amplitude = amplitude + np.abs(vibration_signal) * 0.3

        return _numpy_to_wave(amplitude, phase)

    @staticmethod
    def _resample(arr: np.ndarray, target_len: int) -> np.ndarray:
        """重采样数组到目标长度"""
        if len(arr) == 0:
            return np.zeros(target_len)
        if len(arr) == target_len:
            return arr
        indices = np.linspace(0, len(arr) - 1, target_len)
        return np.interp(indices, np.arange(len(arr)), arr)


# ───────── PressureMap ─────────

class PressureMap:
    """
    压力分布图: 2D 压力分布 → 波振幅图

    将触觉传感器的 2D 压力分布编码为波张量。
    压力值映射为振幅，压力梯度映射为相位。

    Args:
        target_dim: 输出波维度
        grid_size: 压力网格大小 (height, width)
    """

    def __init__(self, target_dim: int = 64, grid_size: Tuple[int, int] = (8, 8)):
        self.target_dim = target_dim
        self.grid_size = grid_size

    def encode(self, pressure_grid: np.ndarray) -> ComplexWaveTensor:
        """
        编码 2D 压力分布为波张量

        Args:
            pressure_grid: 压力网格 (H, W), 值域 [0, max_pressure]

        Returns:
            ComplexWaveTensor, shape (target_dim,)
        """
        grid = pressure_grid.astype(np.float64)

        # 归一化
        max_val = grid.max()
        if max_val > 1e-10:
            grid_norm = grid / max_val
        else:
            grid_norm = grid

        # 计算梯度
        if grid.shape[0] > 1 and grid.shape[1] > 1:
            grad_y = np.gradient(grid_norm, axis=0)
            grad_x = np.gradient(grid_norm, axis=1)
            grad_magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
            grad_direction = np.arctan2(grad_y, grad_x)
        else:
            grad_magnitude = np.zeros_like(grid_norm)
            grad_direction = np.zeros_like(grid_norm)

        # 展平并重采样
        flat_pressure = grid_norm.flatten()
        flat_grad_dir = grad_direction.flatten()

        pressure_resampled = self._resample(flat_pressure, self.target_dim)
        grad_resampled = self._resample(flat_grad_dir, self.target_dim)

        # 振幅 = 压力值, 相位 = 梯度方向
        amplitude = pressure_resampled
        phase = grad_resampled

        return _numpy_to_wave(amplitude, phase)

    @staticmethod
    def _resample(arr: np.ndarray, target_len: int) -> np.ndarray:
        """重采样数组到目标长度"""
        if len(arr) == 0:
            return np.zeros(target_len)
        if len(arr) == target_len:
            return arr
        indices = np.linspace(0, len(arr) - 1, target_len)
        return np.interp(indices, np.arange(len(arr)), arr)


# ───────── TemperatureSensor ─────────

class TemperatureSensor:
    """
    温度传感器: 温度 → 波频率调制

    温度映射为波的频率:
    - 低温 → 低频 (长波长)
    - 高温 → 高频 (短波长)

    Args:
        wave_dim: 输出波维度
        temp_range: 温度范围 (min, max)
        base_freq: 基础频率
    """

    def __init__(self, wave_dim: int = 64,
                 temp_range: Tuple[float, float] = (-20.0, 60.0),
                 base_freq: float = 1.0):
        self.wave_dim = wave_dim
        self.temp_range = temp_range
        self.base_freq = base_freq

    def encode(self, temperature: np.ndarray) -> ComplexWaveTensor:
        """
        编码温度数据为波张量

        Args:
            temperature: 温度数组, shape (n,) 或标量

        Returns:
            ComplexWaveTensor, shape (wave_dim,)
        """
        t = np.atleast_1d(temperature.astype(np.float64)).flatten()

        # 归一化到 [0, 1]
        t_norm = np.clip((t - self.temp_range[0]) /
                         (self.temp_range[1] - self.temp_range[0] + 1e-10), 0, 1)

        # 重采样
        t_resampled = self._resample(t_norm, self.wave_dim)

        # 频率调制: 温度 → 频率
        freq = self.base_freq + t_resampled * 5.0  # [1, 6] Hz

        # 生成波
        x = np.linspace(0, 2 * np.pi, self.wave_dim)
        wave = np.sin(freq * x)

        amplitude = np.abs(wave) * 0.5 + t_resampled * 0.5
        phase = freq * x

        return _numpy_to_wave(amplitude, phase)

    @staticmethod
    def _resample(arr: np.ndarray, target_len: int) -> np.ndarray:
        if len(arr) == 0:
            return np.zeros(target_len)
        if len(arr) == target_len:
            return arr
        indices = np.linspace(0, len(arr) - 1, target_len)
        return np.interp(indices, np.arange(len(arr)), arr)


# ───────── VibrationSensor ─────────

class VibrationSensor:
    """
    振动传感器: 振动频率 → 波振荡

    振动频率和振幅编码为波张量:
    - 振动频率 → 波频率
    - 振动幅度 → 波振幅

    Args:
        wave_dim: 输出波维度
        freq_range: 振动频率范围 (min, max) Hz
    """

    def __init__(self, wave_dim: int = 64,
                 freq_range: Tuple[float, float] = (1.0, 500.0)):
        self.wave_dim = wave_dim
        self.freq_range = freq_range

    def encode(self, vibration_signal: np.ndarray) -> ComplexWaveTensor:
        """
        编码振动信号为波张量

        Args:
            vibration_signal: 振动信号, shape (n,)

        Returns:
            ComplexWaveTensor, shape (wave_dim,)
        """
        v = vibration_signal.astype(np.float64).flatten()

        if len(v) < 2:
            return _numpy_to_wave(np.zeros(self.wave_dim), np.zeros(self.wave_dim))

        # FFT 分析振动频率
        spectrum = np.abs(np.fft.rfft(v))
        freqs = np.fft.rfftfreq(len(v))

        # 找主频率
        if len(spectrum) > 1:
            peak_idx = np.argmax(spectrum[1:]) + 1  # 跳过 DC
            dominant_freq = freqs[peak_idx]
            dominant_amp = spectrum[peak_idx]
        else:
            dominant_freq = 0.0
            dominant_amp = 0.0

        # 归一化主频率
        freq_norm = np.clip(dominant_freq / (0.5 + 1e-10), 0, 1)

        # 生成波振荡
        x = np.linspace(0, 4 * np.pi, self.wave_dim)
        wave_freq = 1.0 + freq_norm * 10.0  # [1, 11] 周期
        wave = np.sin(wave_freq * x)

        amplitude = np.abs(wave) * 0.3 + 0.2
        phase = wave_freq * x

        return _numpy_to_wave(amplitude, phase)


# ───────── TextureClassifier ─────────

class TextureClassifier:
    """
    纹理分类器: 纹理特征 → 波模式

    从触觉信号提取纹理特征:
    - 粗糙度 → 高频振荡
    - 光滑度 → 低频平稳
    - 硬度 → 高振幅
    - 柔软度 → 低振幅

    Args:
        wave_dim: 输出波维度
        n_textures: 纹理类别数
    """

    # 纹理类别
    TEXTURES = ["smooth", "rough", "hard", "soft", "sticky", "slippery"]

    def __init__(self, wave_dim: int = 64, n_textures: int = 6):
        self.wave_dim = wave_dim
        self.n_textures = n_textures
        # 每种纹理的波模式参数
        self._texture_params = {
            "smooth": {"freq": 0.5, "amp": 0.3, "phase_offset": 0.0},
            "rough": {"freq": 5.0, "amp": 0.8, "phase_offset": np.pi / 4},
            "hard": {"freq": 2.0, "amp": 1.0, "phase_offset": 0.0},
            "soft": {"freq": 1.0, "amp": 0.2, "phase_offset": np.pi / 2},
            "sticky": {"freq": 3.0, "amp": 0.6, "phase_offset": np.pi},
            "slippery": {"freq": 4.0, "amp": 0.4, "phase_offset": 3 * np.pi / 4},
        }

    def classify(self, tactile_signal: np.ndarray) -> ComplexWaveTensor:
        """
        从触觉信号分类纹理并编码为波张量

        Args:
            tactile_signal: 触觉信号, shape (n,)

        Returns:
            ComplexWaveTensor, shape (wave_dim,), 纹理波模式
        """
        sig = tactile_signal.astype(np.float64).flatten()

        if len(sig) < 2:
            return _numpy_to_wave(np.zeros(self.wave_dim), np.zeros(self.wave_dim))

        # 提取纹理特征
        # 粗糙度: 高频能量比
        spectrum = np.abs(np.fft.rfft(sig))
        n = len(spectrum)
        if n > 2:
            low_freq_energy = np.sum(spectrum[:n // 2] ** 2)
            high_freq_energy = np.sum(spectrum[n // 2:] ** 2)
            roughness = high_freq_energy / (low_freq_energy + high_freq_energy + 1e-10)
        else:
            roughness = 0.5

        # 硬度: 信号峰值
        hardness = np.clip(np.max(np.abs(sig)) / (np.std(sig) + 1e-10), 0, 1)

        # 选择最匹配的纹理
        if roughness > 0.6:
            texture = "rough"
        elif roughness < 0.3:
            texture = "smooth"
        elif hardness > 0.7:
            texture = "hard"
        elif hardness < 0.3:
            texture = "soft"
        else:
            texture = "rough" if roughness > 0.5 else "smooth"

        # 生成纹理波模式
        params = self._texture_params.get(texture, self._texture_params["smooth"])
        x = np.linspace(0, 2 * np.pi, self.wave_dim)

        amplitude = params["amp"] * (0.5 + 0.5 * np.sin(params["freq"] * x))
        phase = params["freq"] * x + params["phase_offset"]

        # 混合粗糙度/硬度信息
        amplitude = amplitude * (0.5 + 0.5 * roughness)
        phase = phase + hardness * np.pi * 0.5

        return _numpy_to_wave(amplitude, phase)
