"""
FDM 频分复用路由器 — 多Agent频分隔离

分配不同频率通道给不同Agent对，实现并行通信互不干扰
"""

import numpy as np
import torch
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass

from wave_domain.core.wave_tensor import ComplexWaveTensor


@dataclass
class Channel:
    """频分通道"""
    frequency: float       # 中心频率 (Hz)
    bandwidth: float       # 带宽 (Hz)
    sender: int
    receiver: int
    quality: float = 1.0
    
    def contains(self, freq: float) -> bool:
        """频率是否在通道范围内"""
        return abs(freq - self.frequency) < self.bandwidth / 2


class FDMRouter:
    """
    频分复用路由器
    
    职责:
    1. 动态分配频分通道
    2. 频分复用 (发送端)
    3. 频分解复用 (接收端)
    4. 通道质量监控
    """
    
    # 频段定义
    HIGH_FREQ_RANGE = (1e9, 2e9)     # 1-2 GHz: 高优先级
    MID_FREQ_RANGE = (500e6, 1e9)    # 500MHz-1GHz: 中优先级
    LOW_FREQ_RANGE = (100e6, 500e6)  # 100-500MHz: 低优先级
    
    def __init__(self, n_channels: int = 100, base_freq: float = 1e9,
                 channel_spacing: float = 100e6):
        self.n_channels = n_channels
        self.base_freq = base_freq
        self.channel_spacing = channel_spacing
        
        # 通道池
        self._channels: Dict[int, Channel] = {}  # (sender, receiver) -> Channel
        self._used_frequencies: set = set()
        self._channel_id_counter = 0
        
        # 通道质量记录
        self._quality_history: Dict[Tuple[int, int], List[float]] = {}
    
    def allocate(self, sender_id: int, receiver_id: int, 
                 priority: Optional[float] = None) -> Channel:
        """
        动态频分通道分配
        
        策略:
        - 高优先级 (0.8~1.0): 高频段, 大带宽
        - 中优先级 (0.5~0.8): 中频段, 中带宽
        - 低优先级 (0.0~0.5): 低频段, 小带宽
        """
        key = (sender_id, receiver_id)
        
        # 检查是否已有通道
        if key in self._channels:
            channel = self._channels[key]
            # 更新优先级
            if priority is not None:
                channel.quality = priority
            return channel
        
        if priority is None:
            priority = self._default_priority(sender_id, receiver_id)
        
        # 选择频段
        if priority > 0.8:
            freq_range = self.HIGH_FREQ_RANGE
            bandwidth = 200e6
        elif priority > 0.5:
            freq_range = self.MID_FREQ_RANGE
            bandwidth = 100e6
        else:
            freq_range = self.LOW_FREQ_RANGE
            bandwidth = 50e6
        
        # 分配频率
        freq = self._allocate_frequency(freq_range)
        
        channel = Channel(
            frequency=freq,
            bandwidth=bandwidth,
            sender=sender_id,
            receiver=receiver_id,
            quality=priority
        )
        
        self._channels[key] = channel
        self._quality_history[key] = []
        
        return channel
    
    def _allocate_frequency(self, freq_range: Tuple[float, float]) -> float:
        """分配未使用的频率"""
        low, high = freq_range
        for _ in range(100):  # 最多尝试100次
            freq = np.random.uniform(low, high - self.channel_spacing)
            # 检查是否与已有频率冲突
            conflict = False
            for used_freq in self._used_frequencies:
                if abs(freq - used_freq) < self.channel_spacing:
                    conflict = True
                    break
            if not conflict:
                self._used_frequencies.add(freq)
                return freq
        # 如果找不到，返回随机频率 (允许一定干扰)
        freq = np.random.uniform(low, high)
        self._used_frequencies.add(freq)
        return freq
    
    def _default_priority(self, sender_id: int, receiver_id: int) -> float:
        """默认优先级计算"""
        # 基于距离 (简化: 使用ID差的倒数)
        distance = abs(sender_id - receiver_id)
        if distance == 0:
            return 1.0
        return max(0.3, 1.0 - 0.01 * distance)
    
    def multiplex(self, signals: Dict[Tuple[int, int], ComplexWaveTensor]) -> ComplexWaveTensor:
        """
        频分复用: 多信号合并到同一通道
        
        Ψ_fdm = Σ Ψ_i · exp(i·2π·f_i·t)
        """
        if not signals:
            return ComplexWaveTensor.zeros((128,))
        
        # 获取时间轴
        n_samples = max(s.shape[0] for s in signals.values())
        t = torch.linspace(0, 1, n_samples, device=next(iter(signals.values())).device)
        
        combined = None
        for (sender, receiver), signal in signals.items():
            key = (sender, receiver)
            if key in self._channels:
                freq = self._channels[key].frequency
                # 调制
                carrier = torch.exp(1j * 2 * np.pi * freq * t[:signal.shape[0]])
                modulated = signal.to_complex() * carrier
                if combined is None:
                    combined = modulated
                else:
                    combined = combined + modulated
        
        if combined is None:
            return ComplexWaveTensor.zeros((128,))
        
        return ComplexWaveTensor.from_complex(combined)
    
    def demultiplex(self, signal: ComplexWaveTensor, 
                    target_channel: Channel) -> ComplexWaveTensor:
        """
        频分解复用: 从复合信号中提取目标通道
        
        Ψ_target = Ψ_fdm · exp(-i·2π·f_target·t) (解调)
        """
        # 确保 signal 是 1D
        if signal.to_complex().dim() > 1:
            signal = ComplexWaveTensor(
                amplitude=signal.amplitude.view(-1),
                phase=signal.phase.view(-1)
            )
        
        n_samples = signal.shape[0]
        t = torch.linspace(0, 1, n_samples, device=signal.device)
        
        # 使用归一化频率 (避免超大频率导致的数值问题)
        # 将绝对频率映射到 0-1 范围
        freq_range_span = self.HIGH_FREQ_RANGE[1] - self.LOW_FREQ_RANGE[0]
        normalized_freq = (target_channel.frequency - self.LOW_FREQ_RANGE[0]) / freq_range_span
        normalized_freq = max(0.1, min(0.9, normalized_freq))  # 限制在合理范围
        
        # 解调 - carrier 形状必须与信号一致
        carrier = torch.exp(-1j * 2 * np.pi * normalized_freq * t)
        
        wave_complex = signal.to_complex()
        # 确保形状匹配
        if carrier.shape[0] != wave_complex.shape[0]:
            carrier = torch.linspace(0, 1, wave_complex.shape[0], device=signal.device)
            carrier = torch.exp(-1j * 2 * np.pi * normalized_freq * carrier)
        
        demodulated = wave_complex * carrier
        
        # 低通滤波 (简化: 取实部)
        filtered = demodulated.real + 1j * demodulated.imag
        
        return ComplexWaveTensor.from_complex(filtered)
    
    def release(self, sender_id: int, receiver_id: int):
        """释放通道"""
        key = (sender_id, receiver_id)
        if key in self._channels:
            freq = self._channels[key].frequency
            self._used_frequencies.discard(freq)
            del self._channels[key]
    
    def record_quality(self, sender_id: int, receiver_id: int, quality: float):
        """记录通道质量"""
        key = (sender_id, receiver_id)
        if key in self._quality_history:
            self._quality_history[key].append(quality)
    
    def get_quality(self, sender_id: int, receiver_id: int) -> float:
        """获取通道质量 (最近10次平均)"""
        key = (sender_id, receiver_id)
        if key in self._quality_history and self._quality_history[key]:
            recent = self._quality_history[key][-10:]
            return sum(recent) / len(recent)
        return 1.0
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        return {
            "n_channels": len(self._channels),
            "n_used_frequencies": len(self._used_frequencies),
            "freq_usage": len(self._used_frequencies) / max(1, self.n_channels),
        }
