"""
音频/语音感知 — 将音频波形编码为波域张量

核心组件:
- AudioEncoder: 音频波形 → 波张量
- FFTExtractor: FFT → 频率 bin → 波振幅
- SpectrogramBuilder: 短时 FFT → 频谱图 → 波模式
- PitchDetector: 自相关基频检测 → 波频率
- VoiceActivityDetector: 能量 VAD → 波门控信号
"""

import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass

import torch

from wave_domain.core.wave_tensor import ComplexWaveTensor


def _numpy_to_wave(amplitude: np.ndarray, phase: np.ndarray) -> ComplexWaveTensor:
    """将 numpy 振幅/相位数组转换为 ComplexWaveTensor"""
    amp_tensor = torch.from_numpy(np.ascontiguousarray(amplitude)).float()
    phase_tensor = torch.from_numpy(np.ascontiguousarray(phase)).float()
    return ComplexWaveTensor(amplitude=amp_tensor, phase=phase_tensor)


# ───────── AudioEncoder ─────────

class AudioEncoder:
    """
    音频编码器: 将音频波形编码为波张量

    将时域波形分段，每段计算能量和过零率，
    能量映射为振幅，过零率映射为相位。

    Args:
        wave_dim: 输出波维度
        sample_rate: 采样率
    """

    def __init__(self, wave_dim: int = 128, sample_rate: int = 16000):
        self.wave_dim = wave_dim
        self.sample_rate = sample_rate

    def encode(self, waveform: np.ndarray) -> ComplexWaveTensor:
        """
        编码音频波形为波张量

        Args:
            waveform: 一维音频波形, 值域 [-1, 1] 或 [-32768, 32767]

        Returns:
            ComplexWaveTensor, shape (wave_dim,)
        """
        audio = waveform.astype(np.float64).flatten()
        if np.abs(audio).max() > 1.0:
            audio = audio / 32768.0

        # 分段
        n_samples = len(audio)
        segment_len = max(1, n_samples // self.wave_dim)

        amplitudes = []
        phases = []

        for i in range(self.wave_dim):
            start = i * segment_len
            end = min(start + segment_len, n_samples)
            if start >= n_samples:
                amplitudes.append(0.0)
                phases.append(0.0)
                continue

            segment = audio[start:end]

            # 能量 → 振幅
            energy = np.sqrt(np.mean(segment ** 2))
            amplitudes.append(energy)

            # 过零率 → 相位
            if len(segment) > 1:
                zero_crossings = np.sum(np.abs(np.diff(np.sign(segment))) > 0)
                zcr = zero_crossings / (len(segment) - 1)
            else:
                zcr = 0.0
            phases.append(zcr * np.pi)  # 过零率 [0,1] → 相位 [0, π]

        amplitude = np.array(amplitudes)
        phase = np.array(phases)

        return _numpy_to_wave(amplitude, phase)


# ───────── FFTExtractor ─────────

class FFTExtractor:
    """
    FFT 特征提取器: 计算 FFT，将频率 bin 映射为波振幅

    Args:
        n_fft: FFT 点数
        n_bins: 输出频率 bin 数
        sample_rate: 采样率
    """

    def __init__(self, n_fft: int = 512, n_bins: int = 64, sample_rate: int = 16000):
        self.n_fft = n_fft
        self.n_bins = n_bins
        self.sample_rate = sample_rate

    def extract(self, waveform: np.ndarray) -> ComplexWaveTensor:
        """
        提取 FFT 频率特征为波张量

        Args:
            waveform: 一维音频波形

        Returns:
            ComplexWaveTensor, shape (n_bins,)
        """
        audio = waveform.astype(np.float64).flatten()

        # 补零到 n_fft
        if len(audio) < self.n_fft:
            audio = np.pad(audio, (0, self.n_fft - len(audio)))
        else:
            audio = audio[:self.n_fft]

        # 加窗 (Hann)
        window = 0.5 * (1 - np.cos(2 * np.pi * np.arange(self.n_fft) / self.n_fft))
        windowed = audio * window

        # FFT
        spectrum = np.fft.rfft(windowed)
        magnitude = np.abs(spectrum)

        # 分 bin 聚合
        n_freq = len(magnitude)
        bin_size = max(1, n_freq // self.n_bins)

        amplitudes = []
        phases = []

        for i in range(self.n_bins):
            start = i * bin_size
            end = min(start + bin_size, n_freq)
            if start >= n_freq:
                amplitudes.append(0.0)
                phases.append(0.0)
                continue

            bin_mag = magnitude[start:end]
            amplitudes.append(np.mean(bin_mag))

            # 频率 bin 中心 → 相位
            freq_center = (start + end) / 2 * self.sample_rate / self.n_fft
            phases.append(2 * np.pi * freq_center / self.sample_rate)

        amplitude = np.array(amplitudes)
        phase = np.array(phases)

        # 归一化振幅
        max_amp = amplitude.max()
        if max_amp > 1e-10:
            amplitude = amplitude / max_amp

        return _numpy_to_wave(amplitude, phase)


# ───────── SpectrogramBuilder ─────────

class SpectrogramBuilder:
    """
    频谱图构建器: 短时 FFT → 频谱图 → 波模式

    Args:
        n_fft: FFT 点数
        hop_length: 跳跃长度
        n_mels: Mel 频带数 (0 表示不使用 Mel)
        sample_rate: 采样率
    """

    def __init__(self, n_fft: int = 256, hop_length: int = 128,
                 n_mels: int = 0, sample_rate: int = 16000):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.sample_rate = sample_rate

    def build(self, waveform: np.ndarray) -> ComplexWaveTensor:
        """
        构建频谱图并编码为波张量

        Args:
            waveform: 一维音频波形

        Returns:
            ComplexWaveTensor, shape (n_freq_bins * n_time_frames,) 展平的频谱图
        """
        audio = waveform.astype(np.float64).flatten()

        # Hann 窗
        window = 0.5 * (1 - np.cos(2 * np.pi * np.arange(self.n_fft) / self.n_fft))

        # 短时 FFT
        n_samples = len(audio)
        n_frames = max(1, (n_samples - self.n_fft) // self.hop_length + 1)

        # 补零
        if n_samples < self.n_fft:
            audio = np.pad(audio, (0, self.n_fft - n_samples))
            n_frames = 1

        spectrogram = []
        for t in range(n_frames):
            start = t * self.hop_length
            end = start + self.n_fft
            if end > len(audio):
                break
            frame = audio[start:end] * window
            spectrum = np.abs(np.fft.rfft(frame))
            spectrogram.append(spectrum)

        if not spectrogram:
            return _numpy_to_wave(np.array([0.0]), np.array([0.0]))

        spec = np.array(spectrogram)  # (n_frames, n_freq)

        # Mel 滤波 (简化)
        if self.n_mels > 0 and self.n_mels < spec.shape[1]:
            spec = self._apply_mel_filter(spec, self.n_mels)

        # 展平为波张量
        flat = spec.flatten()
        amplitude = np.abs(flat)

        # 相位: 时间帧索引 × 频率索引 → 二维位置编码
        n_f = spec.shape[1]
        phase = np.zeros_like(flat)
        for t in range(spec.shape[0]):
            for f in range(n_f):
                idx = t * n_f + f
                phase[idx] = 2 * np.pi * (t * n_f + f) / len(flat)

        # 归一化
        max_amp = amplitude.max()
        if max_amp > 1e-10:
            amplitude = amplitude / max_amp

        return _numpy_to_wave(amplitude, phase)

    def _apply_mel_filter(self, spec: np.ndarray, n_mels: int) -> np.ndarray:
        """简化的 Mel 滤波"""
        n_freq = spec.shape[1]
        mel_spec = np.zeros((spec.shape[0], n_mels))
        bin_size = max(1, n_freq // n_mels)
        for m in range(n_mels):
            start = m * bin_size
            end = min(start + bin_size, n_freq)
            mel_spec[:, m] = np.mean(spec[:, start:end], axis=1)
        return mel_spec


# ───────── PitchDetector ─────────

class PitchDetector:
    """
    基频检测器: 自相关基频检测 → 波频率

    使用自相关函数检测周期性，找到基频。

    Args:
        sample_rate: 采样率
        min_freq: 最低检测频率 (Hz)
        max_freq: 最高检测频率 (Hz)
    """

    def __init__(self, sample_rate: int = 16000,
                 min_freq: float = 50.0, max_freq: float = 800.0):
        self.sample_rate = sample_rate
        self.min_freq = min_freq
        self.max_freq = max_freq

    def detect(self, waveform: np.ndarray) -> ComplexWaveTensor:
        """
        检测基频并编码为波张量

        Args:
            waveform: 一维音频波形

        Returns:
            ComplexWaveTensor, shape (3,), 包含 [基频归一化, 置信度, 谐波性]
        """
        audio = waveform.astype(np.float64).flatten()

        # 自相关
        n = len(audio)
        if n < 2:
            return _numpy_to_wave(np.array([0.0, 0.0, 0.0]),
                                  np.array([0.0, 0.0, 0.0]))

        # 归一化
        audio = audio - np.mean(audio)
        audio_std = np.std(audio)
        if audio_std < 1e-10:
            return _numpy_to_wave(np.array([0.0, 0.0, 0.0]),
                                  np.array([0.0, 0.0, 0.0]))
        audio = audio / audio_std

        # 自相关 (简化: 使用 FFT 加速)
        corr = np.correlate(audio, audio, mode='full')
        corr = corr[n - 1:]  # 取正延迟部分
        corr = corr / corr[0]  # 归一化

        # 搜索范围
        min_lag = max(1, int(self.sample_rate / self.max_freq))
        max_lag = min(n - 1, int(self.sample_rate / self.min_freq))

        if min_lag >= max_lag:
            return _numpy_to_wave(np.array([0.0, 0.0, 0.0]),
                                  np.array([0.0, 0.0, 0.0]))

        # 找第一个峰值
        search_region = corr[min_lag:max_lag + 1]
        peak_idx = np.argmax(search_region)
        peak_lag = peak_idx + min_lag
        peak_value = search_region[peak_idx]

        # 基频
        if peak_lag > 0:
            pitch = self.sample_rate / peak_lag
        else:
            pitch = 0.0

        # 归一化基频到 [0, 1]
        pitch_norm = np.clip(pitch / self.max_freq, 0, 1)

        # 置信度 = 峰值自相关值
        confidence = float(np.clip(peak_value, 0, 1))

        # 谐波性: 检查倍频处是否也有峰值
        harmonic_score = 0.0
        if peak_lag > 0 and confidence > 0.3:
            n_harmonics = 0
            for h in range(2, 5):
                h_lag = peak_lag * h
                if h_lag < len(corr):
                    if corr[h_lag] > 0.2:
                        n_harmonics += 1
            harmonic_score = n_harmonics / 3.0

        amplitude = np.array([pitch_norm, confidence, harmonic_score])
        phase = np.array([0.0, np.pi / 2, np.pi])  # 不同特征用不同相位区分

        return _numpy_to_wave(amplitude, phase)


# ───────── VoiceActivityDetector ─────────

class VoiceActivityDetector:
    """
    语音活动检测器: 能量 VAD → 波门控信号

    基于短时能量判断是否有语音活动，
    输出门控信号 (1=有语音, 0=静音)。

    Args:
        frame_length: 帧长 (样本数)
        hop_length: 跳跃长度
        energy_threshold: 能量阈值 (相对于最大帧能量)
        sample_rate: 采样率
    """

    def __init__(self, frame_length: int = 400, hop_length: int = 160,
                 energy_threshold: float = 0.1, sample_rate: int = 16000):
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.energy_threshold = energy_threshold
        self.sample_rate = sample_rate

    def detect(self, waveform: np.ndarray) -> ComplexWaveTensor:
        """
        检测语音活动，输出门控波张量

        Args:
            waveform: 一维音频波形

        Returns:
            ComplexWaveTensor, shape (n_frames,), 每帧的门控信号
        """
        audio = waveform.astype(np.float64).flatten()

        n_samples = len(audio)
        n_frames = max(1, (n_samples - self.frame_length) // self.hop_length + 1)

        # 计算每帧能量
        energies = []
        for t in range(n_frames):
            start = t * self.hop_length
            end = start + self.frame_length
            if end > n_samples:
                frame = audio[start:]
                frame = np.pad(frame, (0, self.frame_length - len(frame)))
            else:
                frame = audio[start:end]
            energy = np.mean(frame ** 2)
            energies.append(energy)

        energies = np.array(energies)

        # 归一化
        max_energy = energies.max()
        if max_energy > 1e-10:
            energies_norm = energies / max_energy
        else:
            energies_norm = energies

        # 门控: 能量 > 阈值 → 1, 否则 → 0
        gate = (energies_norm > self.energy_threshold).astype(np.float64)

        # 振幅 = 帧能量 (连续值), 相位 = 门控信号 (0 或 π)
        amplitude = energies_norm
        phase = gate * np.pi  # 有语音 → π, 静音 → 0

        return _numpy_to_wave(amplitude, phase)
