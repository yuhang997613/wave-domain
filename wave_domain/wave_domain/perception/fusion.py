"""
多模态融合 — 将多种感知模态融合为统一波张量

核心组件:
- ModalFusion: 融合多模态为统一波张量
- AttentionFusion: 跨模态注意力权重
- TemporalAlignment: 按时间戳对齐模态
- ConfidenceWeighting: 按模态置信度加权
- FusionResult: 融合结果 (统一波张量 + 各模态贡献)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

import torch

from wave_domain.core.wave_tensor import ComplexWaveTensor


def _numpy_to_wave(amplitude: np.ndarray, phase: np.ndarray) -> ComplexWaveTensor:
    """将 numpy 振幅/相位数组转换为 ComplexWaveTensor"""
    amp_tensor = torch.from_numpy(np.ascontiguousarray(amplitude)).float()
    phase_tensor = torch.from_numpy(np.ascontiguousarray(phase)).float()
    return ComplexWaveTensor(amplitude=amp_tensor, phase=phase_tensor)


# ───────── FusionResult ─────────

@dataclass
class FusionResult:
    """
    融合结果

    Attributes:
        unified_wave: 统一融合波张量
        contributions: 各模态贡献字典 {modality_name: contribution_ratio}
        modality_waves: 各模态的原始波张量
        confidence_scores: 各模态置信度
        method: 使用的融合方法
    """
    unified_wave: ComplexWaveTensor
    contributions: Dict[str, float]
    modality_waves: Dict[str, ComplexWaveTensor]
    confidence_scores: Dict[str, float]
    method: str = "unknown"


# ───────── ModalFusion ─────────

class ModalFusion:
    """
    多模态融合器: 将多种模态融合为统一波张量

    支持融合方式:
    - "average": 简单平均
    - "weighted": 按权重加权
    - "interference": 波函数干涉叠加

    Args:
        target_dim: 输出波维度
        method: 默认融合方法
    """

    def __init__(self, target_dim: int = 128, method: str = "average"):
        self.target_dim = target_dim
        self.method = method

    def fuse(self, modality_waves: Dict[str, ComplexWaveTensor],
             method: Optional[str] = None) -> FusionResult:
        """
        融合多模态波张量

        Args:
            modality_waves: 各模态波张量 {name: wave}
            method: 融合方法 (覆盖默认)

        Returns:
            FusionResult
        """
        if not modality_waves:
            raise ValueError("modality_waves 不能为空")

        fuse_method = method or self.method

        # 统一维度: 将所有波张量重采样到 target_dim
        aligned_waves = {}
        for name, wave in modality_waves.items():
            aligned_waves[name] = self._align_dimension(wave, self.target_dim)

        if fuse_method == "average":
            unified = self._fuse_average(aligned_waves)
        elif fuse_method == "weighted":
            unified = self._fuse_weighted(aligned_waves)
        elif fuse_method == "interference":
            unified = self._fuse_interference(aligned_waves)
        else:
            raise ValueError(f"未知融合方法: {fuse_method}")

        # 计算各模态贡献
        contributions = self._compute_contributions(aligned_waves, unified)

        # 置信度 (简化: 基于波能量)
        confidence_scores = {}
        for name, wave in aligned_waves.items():
            energy = float(torch.sum(wave.intensity).detach().cpu())
            confidence_scores[name] = min(1.0, energy / (self.target_dim + 1e-10))

        return FusionResult(
            unified_wave=unified,
            contributions=contributions,
            modality_waves=aligned_waves,
            confidence_scores=confidence_scores,
            method=fuse_method,
        )

    def _align_dimension(self, wave: ComplexWaveTensor, target_dim: int) -> ComplexWaveTensor:
        """将波张量对齐到目标维度"""
        current_dim = wave.shape[-1] if len(wave.shape) > 0 else 1

        if current_dim == target_dim:
            return wave

        # 使用干涉的插值方法
        amp = wave.amplitude.detach().cpu().numpy().flatten()
        pha = wave.phase.detach().cpu().numpy().flatten()

        # 线性插值重采样
        indices = np.linspace(0, len(amp) - 1, target_dim)
        amp_resampled = np.interp(indices, np.arange(len(amp)), amp)
        pha_resampled = np.interp(indices, np.arange(len(pha)), pha)

        return _numpy_to_wave(amp_resampled, pha_resampled)

    def _fuse_average(self, waves: Dict[str, ComplexWaveTensor]) -> ComplexWaveTensor:
        """简单平均融合"""
        n = len(waves)
        wave_list = list(waves.values())

        # 累加振幅和相位
        amp_sum = torch.zeros_like(wave_list[0].amplitude)
        pha_sum = torch.zeros_like(wave_list[0].phase)

        for w in wave_list:
            amp_sum = amp_sum + w.amplitude
            pha_sum = pha_sum + w.phase

        return ComplexWaveTensor(
            amplitude=amp_sum / n,
            phase=pha_sum / n,
        )

    def _fuse_weighted(self, waves: Dict[str, ComplexWaveTensor],
                       weights: Optional[Dict[str, float]] = None) -> ComplexWaveTensor:
        """加权融合"""
        if weights is None:
            # 等权重
            n = len(waves)
            weights = {name: 1.0 / n for name in waves}

        total_weight = sum(weights.values())
        amp_sum = None
        pha_sum = None

        for name, w in waves.items():
            weight = weights.get(name, 0.0) / total_weight
            if amp_sum is None:
                amp_sum = w.amplitude * weight
                pha_sum = w.phase * weight
            else:
                amp_sum = amp_sum + w.amplitude * weight
                pha_sum = pha_sum + w.phase * weight

        return ComplexWaveTensor(amplitude=amp_sum, phase=pha_sum)

    def _fuse_interference(self, waves: Dict[str, ComplexWaveTensor]) -> ComplexWaveTensor:
        """波函数干涉叠加"""
        wave_list = list(waves.values())
        result = wave_list[0]
        for w in wave_list[1:]:
            result = result.interference_with(w, alpha=0.5)
        return result

    def _compute_contributions(self, waves: Dict[str, ComplexWaveTensor],
                               unified: ComplexWaveTensor) -> Dict[str, float]:
        """计算各模态对融合结果的贡献"""
        contributions = {}
        total_energy = 0.0
        energies = {}

        for name, w in waves.items():
            energy = float(torch.sum(w.intensity).detach().cpu())
            energies[name] = energy
            total_energy += energy

        if total_energy < 1e-10:
            n = len(waves)
            return {name: 1.0 / n for name in waves}

        for name, energy in energies.items():
            contributions[name] = energy / total_energy

        return contributions


# ───────── AttentionFusion ─────────

class AttentionFusion:
    """
    注意力融合: 跨模态注意力权重

    计算模态间的注意力权重，用于加权融合。
    注意力权重基于模态间的相干性。

    Args:
        target_dim: 输出波维度
        temperature: 注意力温度参数
    """

    def __init__(self, target_dim: int = 128, temperature: float = 1.0):
        self.target_dim = target_dim
        self.temperature = temperature

    def fuse(self, modality_waves: Dict[str, ComplexWaveTensor]) -> FusionResult:
        """
        注意力加权融合

        Args:
            modality_waves: 各模态波张量

        Returns:
            FusionResult
        """
        if not modality_waves:
            raise ValueError("modality_waves 不能为空")

        # 对齐维度
        aligned = {}
        for name, wave in modality_waves.items():
            aligned[name] = self._align_dimension(wave, self.target_dim)

        names = list(aligned.keys())
        n_modalities = len(names)

        # 计算注意力权重: 基于模态能量
        energies = {}
        for name, wave in aligned.items():
            energy = float(torch.sum(wave.intensity).detach().cpu())
            energies[name] = energy

        # Softmax 归一化
        energy_values = np.array([energies[n] for n in names])
        # 温度缩放
        scaled = energy_values / self.temperature
        # 数值稳定 softmax
        scaled = scaled - np.max(scaled)
        exp_vals = np.exp(scaled)
        attention_weights = exp_vals / (np.sum(exp_vals) + 1e-10)

        # 加权融合
        weight_dict = {names[i]: float(attention_weights[i]) for i in range(n_modalities)}

        amp_sum = None
        pha_sum = None
        for i, name in enumerate(names):
            w = aligned[name]
            weight = float(attention_weights[i])
            if amp_sum is None:
                amp_sum = w.amplitude * weight
                pha_sum = w.phase * weight
            else:
                amp_sum = amp_sum + w.amplitude * weight
                pha_sum = pha_sum + w.phase * weight

        unified = ComplexWaveTensor(amplitude=amp_sum, phase=pha_sum)

        # 计算跨模态相干性
        coherence_matrix = {}
        for i, n1 in enumerate(names):
            for j, n2 in enumerate(names):
                if i < j:
                    coh = float(aligned[n1].coherence(aligned[n2]).detach().cpu())
                    coherence_matrix[f"{n1}-{n2}"] = coh

        contributions = weight_dict
        confidence_scores = {name: float(attention_weights[i]) for i, name in enumerate(names)}

        return FusionResult(
            unified_wave=unified,
            contributions=contributions,
            modality_waves=aligned,
            confidence_scores=confidence_scores,
            method="attention",
        )

    def _align_dimension(self, wave: ComplexWaveTensor, target_dim: int) -> ComplexWaveTensor:
        """将波张量对齐到目标维度"""
        current_dim = wave.shape[-1] if len(wave.shape) > 0 else 1
        if current_dim == target_dim:
            return wave

        amp = wave.amplitude.detach().cpu().numpy().flatten()
        pha = wave.phase.detach().cpu().numpy().flatten()

        indices = np.linspace(0, len(amp) - 1, target_dim)
        amp_resampled = np.interp(indices, np.arange(len(amp)), amp)
        pha_resampled = np.interp(indices, np.arange(len(pha)), pha)

        return _numpy_to_wave(amp_resampled, pha_resampled)


# ───────── TemporalAlignment ─────────

class TemporalAlignment:
    """
    时间对齐: 按时间戳对齐不同模态

    不同模态可能有不同的采样率和时间偏移，
    此模块将它们对齐到统一时间轴。

    Args:
        sample_rate: 统一采样率 (Hz)
        max_lag: 最大允许时间偏移 (秒)
    """

    def __init__(self, sample_rate: float = 100.0, max_lag: float = 0.5):
        self.sample_rate = sample_rate
        self.max_lag = max_lag

    def align(self, modality_data: Dict[str, Tuple[ComplexWaveTensor, float]]) -> Dict[str, ComplexWaveTensor]:
        """
        按时间戳对齐模态

        Args:
            modality_data: {modality_name: (wave_tensor, timestamp)}
                           timestamp 为相对于参考时间的偏移 (秒)

        Returns:
            对齐后的波张量字典
        """
        if not modality_data:
            return {}

        # 找最早时间戳作为参考
        timestamps = {name: ts for name, (_, ts) in modality_data.items()}
        ref_time = min(timestamps.values())

        aligned = {}
        for name, (wave, ts) in modality_data.items():
            offset = ts - ref_time

            if abs(offset) > self.max_lag:
                # 超出最大偏移，截断
                offset = np.sign(offset) * self.max_lag

            # 时间偏移 → 相位偏移
            phase_shift = 2 * np.pi * offset * self.sample_rate

            aligned[name] = wave.apply_phase_shift(phase_shift)

        return aligned


# ───────── ConfidenceWeighting ─────────

class ConfidenceWeighting:
    """
    置信度加权: 按各模态置信度加权融合

    置信度来源:
    - 信号质量 (信噪比)
    - 模态完整性
    - 历史可靠性

    Args:
        target_dim: 输出波维度
        min_confidence: 最低置信度阈值
    """

    def __init__(self, target_dim: int = 128, min_confidence: float = 0.1):
        self.target_dim = target_dim
        self.min_confidence = min_confidence

    def fuse(self, modality_waves: Dict[str, ComplexWaveTensor],
             confidence_scores: Optional[Dict[str, float]] = None) -> FusionResult:
        """
        按置信度加权融合

        Args:
            modality_waves: 各模态波张量
            confidence_scores: 各模态置信度 {name: score}
                              若为 None, 自动从波能量估算

        Returns:
            FusionResult
        """
        if not modality_waves:
            raise ValueError("modality_waves 不能为空")

        # 对齐维度
        aligned = {}
        for name, wave in modality_waves.items():
            aligned[name] = self._align_dimension(wave, self.target_dim)

        # 估算或使用给定置信度
        if confidence_scores is None:
            confidence_scores = self._estimate_confidence(aligned)

        # 过滤低置信度模态
        filtered = {}
        filtered_scores = {}
        for name, score in confidence_scores.items():
            if score >= self.min_confidence and name in aligned:
                filtered[name] = aligned[name]
                filtered_scores[name] = score

        if not filtered:
            # 全部低于阈值，使用原始数据
            filtered = aligned
            filtered_scores = {name: self.min_confidence for name in aligned}

        # 归一化置信度
        total_conf = sum(filtered_scores.values())
        if total_conf < 1e-10:
            n = len(filtered)
            normalized = {name: 1.0 / n for name in filtered}
        else:
            normalized = {name: score / total_conf for name, score in filtered_scores.items()}

        # 加权融合
        amp_sum = None
        pha_sum = None
        for name, wave in filtered.items():
            weight = normalized[name]
            if amp_sum is None:
                amp_sum = wave.amplitude * weight
                pha_sum = wave.phase * weight
            else:
                amp_sum = amp_sum + wave.amplitude * weight
                pha_sum = pha_sum + wave.phase * weight

        unified = ComplexWaveTensor(amplitude=amp_sum, phase=pha_sum)

        contributions = normalized
        # 所有模态的置信度 (包括被过滤的)
        all_confidence = {name: confidence_scores.get(name, 0.0) for name in modality_waves}

        return FusionResult(
            unified_wave=unified,
            contributions=contributions,
            modality_waves=aligned,
            confidence_scores=all_confidence,
            method="confidence_weighting",
        )

    def _estimate_confidence(self, waves: Dict[str, ComplexWaveTensor]) -> Dict[str, float]:
        """从波能量估算置信度"""
        confidences = {}
        for name, wave in waves.items():
            energy = float(torch.sum(wave.intensity).detach().cpu())
            # 简化: 能量越高置信度越高，但不超过 1
            confidences[name] = min(1.0, energy / (self.target_dim * 0.5 + 1e-10))
        return confidences

    def _align_dimension(self, wave: ComplexWaveTensor, target_dim: int) -> ComplexWaveTensor:
        """将波张量对齐到目标维度"""
        current_dim = wave.shape[-1] if len(wave.shape) > 0 else 1
        if current_dim == target_dim:
            return wave

        amp = wave.amplitude.detach().cpu().numpy().flatten()
        pha = wave.phase.detach().cpu().numpy().flatten()

        indices = np.linspace(0, len(amp) - 1, target_dim)
        amp_resampled = np.interp(indices, np.arange(len(amp)), amp)
        pha_resampled = np.interp(indices, np.arange(len(pha)), pha)

        return _numpy_to_wave(amp_resampled, pha_resampled)
