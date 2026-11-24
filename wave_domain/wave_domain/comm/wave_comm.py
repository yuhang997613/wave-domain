"""
波函数通信管理器 — 全域波函数通信

职责:
1. Agent间波函数通信路由
2. FDM频分分配与管理
3. 量子调制/解调
4. 通信质量监控
5. 通信-计算融合 (干涉即计算)
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.core.config import CommConfig
from wave_domain.comm.fdm_router import FDMRouter, Channel


@dataclass
class CommResult:
    """通信结果"""
    received_wave: ComplexWaveTensor
    channel: Optional[Channel] = None
    quality: float = 1.0
    latency: float = 0.0


class QuantumModulator:
    """
    量子调制器 — 波函数量子调制/解调
    
    调制方案: QPSK, QAM, 偏振
    """
    
    def __init__(self, scheme: str = "QPSK", entanglement_strength: float = 0.9):
        self.scheme = scheme
        self.entanglement_strength = entanglement_strength
    
    def modulate(self, wave: ComplexWaveTensor) -> ComplexWaveTensor:
        """
        量子调制: Ψ → Ψ_quantum
        
        在波函数上编码量子信息
        """
        complex_data = wave.to_complex()
        
        if self.scheme == "QPSK":
            # QPSK调制: 相位调制到4个象限
            phase_quantized = self._quantize_phase(wave.phase, 4)
            modulated = ComplexWaveTensor(
                amplitude=wave.amplitude,
                phase=phase_quantized
            )
        elif self.scheme == "QAM":
            # QAM调制: 振幅+相位联合调制
            amp_quantized = self._quantize_amplitude(wave.amplitude, 16)
            phase_quantized = self._quantize_phase(wave.phase, 16)
            modulated = ComplexWaveTensor(
                amplitude=amp_quantized,
                phase=phase_quantized
            )
        else:
            modulated = wave
        
        return modulated
    
    def modulate_entangled(self, wave: ComplexWaveTensor,
                           entangled_state: torch.Tensor) -> ComplexWaveTensor:
        """
        纠缠态调制: 利用量子纠缠实现非局域传输
        
        Ψ_entangled = Ψ ⊗ |Bell⟩
        """
        complex_data = wave.to_complex()
        
        # 与纠缠态干涉
        entangled_wave = ComplexWaveTensor.from_complex(entangled_state)
        modulated = wave.interference_with(
            entangled_wave, 
            alpha=self.entanglement_strength
        )
        
        return modulated
    
    def demodulate(self, wave: ComplexWaveTensor) -> ComplexWaveTensor:
        """量子解调"""
        # 简化: 直接返回 (实际需对应调制方案)
        return wave
    
    def _quantize_phase(self, phase: torch.Tensor, n_levels: int) -> torch.Tensor:
        """相位量化"""
        step = 2 * np.pi / n_levels
        return torch.round(phase / step) * step
    
    def _quantize_amplitude(self, amplitude: torch.Tensor, n_levels: int) -> torch.Tensor:
        """振幅量化"""
        max_amp = amplitude.max()
        step = max_amp / n_levels
        return torch.round(amplitude / step) * step


class VacuumChannel:
    """
    真空通道 — 低延迟波函数传输
    
    模拟真空中的光脉冲传输
    """
    
    def __init__(self, length: float = 1.0, loss_coefficient: float = 0.01):
        self.length = length
        self.loss_coefficient = loss_coefficient
        self.speed_of_light = 3e8  # m/s
    
    def transmit(self, wave: ComplexWaveTensor) -> ComplexWaveTensor:
        """
        真空传输
        
        衰减: A → A · exp(-α·L)
        延迟: t = L / c
        相位噪声: φ → φ + noise
        """
        # 振幅衰减
        attenuation = torch.exp(-torch.tensor(self.loss_coefficient * self.length))
        attenuated_amplitude = wave.amplitude * attenuation
        
        # 相位噪声 (真空涨落)
        phase_noise = torch.randn_like(wave.phase) * 0.01 * self.length
        noisy_phase = wave.phase + phase_noise
        
        # 传输延迟
        latency = self.length / self.speed_of_light
        
        received = ComplexWaveTensor(
            amplitude=attenuated_amplitude,
            phase=noisy_phase
        )
        
        return received


class EntanglementManager:
    """
    纠缠管理器 — 量子纠缠态创建和管理
    """
    
    def __init__(self, max_entangled_pairs: int = 10000):
        self.max_pairs = max_entangled_pairs
        self._entangled_pairs: Dict[Tuple[int, int], torch.Tensor] = {}
        self._ghz_states: Dict[Tuple[int, ...], torch.Tensor] = {}
    
    def has_entangled_pair(self, sender_id: int, receiver_id: int) -> bool:
        """检查是否有纠缠对"""
        key = (min(sender_id, receiver_id), max(sender_id, receiver_id))
        return key in self._entangled_pairs
    
    def get_pair(self, sender_id: int, receiver_id: int) -> torch.Tensor:
        """获取纠缠对"""
        key = (min(sender_id, receiver_id), max(sender_id, receiver_id))
        return self._entangled_pairs.get(key)
    
    def create_entangled_pair(self, agent_a: int, agent_b: int,
                              dim: int = 128) -> torch.Tensor:
        """
        创建Bell纠缠态
        
        |Φ⁺⟩ = (|00⟩ + |11⟩) / √2
        """
        key = (min(agent_a, agent_b), max(agent_a, agent_b))
        
        # 创建简化纠缠态
        entangled = torch.randn(dim, dtype=torch.complex64)
        entangled = entangled / entangled.norm()
        
        self._entangled_pairs[key] = entangled
        return entangled
    
    def create_ghz_state(self, agents: List[int], dim: int = 128) -> torch.Tensor:
        """
        创建GHZ纠缠态 (多体纠缠)
        
        |GHZ⟩ = (|00...0⟩ + |11...1⟩) / √2
        """
        key = tuple(sorted(agents))
        
        # 创建简化GHZ态
        ghz = torch.randn(dim, dtype=torch.complex64)
        ghz = ghz / ghz.norm()
        
        self._ghz_states[key] = ghz
        return ghz
    
    def destroy_pair(self, agent_a: int, agent_b: int):
        """销毁纠缠对"""
        key = (min(agent_a, agent_b), max(agent_a, agent_b))
        self._entangled_pairs.pop(key, None)
    
    def get_statistics(self) -> Dict:
        """获取统计"""
        return {
            "n_pairs": len(self._entangled_pairs),
            "n_ghz_states": len(self._ghz_states),
        }


class CommQualityMonitor:
    """
    通信质量监控
    """
    
    def __init__(self):
        self._quality_log: Dict[Tuple[int, int], List[float]] = {}
    
    def record(self, sender_id: int, receiver_id: int, quality: float):
        """记录通信质量"""
        key = (sender_id, receiver_id)
        if key not in self._quality_log:
            self._quality_log[key] = []
        self._quality_log[key].append(quality)
    
    def get_quality(self, sender_id: int, receiver_id: int) -> float:
        """获取质量 (最近平均)"""
        key = (sender_id, receiver_id)
        if key in self._quality_log and self._quality_log[key]:
            recent = self._quality_log[key][-10:]
            return sum(recent) / len(recent)
        return 1.0
    
    def get_global_quality(self) -> float:
        """获取全局平均质量"""
        all_qualities = []
        for qualities in self._quality_log.values():
            all_qualities.extend(qualities[-10:])
        if not all_qualities:
            return 1.0
        return sum(all_qualities) / len(all_qualities)


class WaveCommManager:
    """
    全域波函数通信管理器
    
    整合: FDM路由 + 量子调制 + 真空通道 + 纠缠管理 + 质量监控
    """
    
    def __init__(self, cfg: CommConfig):
        # 频分复用器
        self.fdm_router = FDMRouter(
            n_channels=cfg.n_comm_channels,
            base_freq=cfg.fdm_base_freq,
            channel_spacing=cfg.fdm_spacing
        )
        
        # 量子调制器
        self.quantum_modulator = QuantumModulator(
            scheme=cfg.modulation_scheme,
            entanglement_strength=cfg.entanglement_strength
        )
        
        # 真空通道
        self.vacuum_channel = VacuumChannel(
            length=cfg.channel_length,
            loss_coefficient=cfg.loss_coefficient
        )
        
        # 纠缠管理器
        self.entanglement_manager = EntanglementManager(
            max_entangled_pairs=cfg.max_entangled_pairs
        )
        
        # 通信质量监控
        self.quality_monitor = CommQualityMonitor()
        
        # 订阅关系 (用于广播)
        self._subscribers: Dict[int, List[int]] = {}
    
    def send(self, sender_id: int, receiver_id: int,
             message: ComplexWaveTensor) -> CommResult:
        """
        Agent间波函数通信
        
        流程:
        1. 语义编码 → 2. 量子调制 → 3. FDM复用 → 
        4. 脉冲生成 → 5. 真空传输 → 6. 接收解码
        """
        import time
        start_time = time.time()
        
        # 1. 分配频分通道
        channel = self.fdm_router.allocate(sender_id, receiver_id)
        
        # 2. 量子调制
        if self.entanglement_manager.has_entangled_pair(sender_id, receiver_id):
            entangled_state = self.entanglement_manager.get_pair(sender_id, receiver_id)
            modulated = self.quantum_modulator.modulate_entangled(message, entangled_state)
        else:
            modulated = self.quantum_modulator.modulate(message)
        
        # 3. 真空传输
        received = self.vacuum_channel.transmit(modulated)
        
        # 4. 解调
        received_wave = self.quantum_modulator.demodulate(received)
        
        # 5. 计算质量
        quality = self._compute_quality(message, received_wave)
        
        # 6. 记录
        latency = time.time() - start_time
        self.quality_monitor.record(sender_id, receiver_id, quality)
        self.fdm_router.record_quality(sender_id, receiver_id, quality)
        
        return CommResult(
            received_wave=received_wave,
            channel=channel,
            quality=quality,
            latency=latency
        )
    
    def broadcast(self, sender_id: int, 
                  message: ComplexWaveTensor) -> Dict[int, CommResult]:
        """
        一对多广播 (使用GHZ纠缠态)
        """
        receivers = self._subscribers.get(sender_id, [])
        
        if len(receivers) > 2:
            # 创建GHZ纠缠态
            self.entanglement_manager.create_ghz_state([sender_id] + receivers)
        
        results = {}
        for receiver_id in receivers:
            results[receiver_id] = self.send(sender_id, receiver_id, message)
        
        return results
    
    def compute_via_interference(self, waves: List[ComplexWaveTensor]) -> ComplexWaveTensor:
        """
        通信-计算融合: 通过波函数干涉执行计算
        
        多个Agent的波函数在通道中自然干涉，
        干涉结果即为某种聚合计算 (平均、投票等)
        """
        if not waves:
            return ComplexWaveTensor.zeros((128,))
        
        # 波函数叠加 (干涉)
        combined = waves[0]
        for wave in waves[1:]:
            combined = combined + wave
        
        # 归一化
        combined = combined.normalize()
        
        return combined
    
    def subscribe(self, sender_id: int, receiver_id: int):
        """订阅发送者的广播"""
        if sender_id not in self._subscribers:
            self._subscribers[sender_id] = []
        if receiver_id not in self._subscribers[sender_id]:
            self._subscribers[sender_id].append(receiver_id)
    
    def unsubscribe(self, sender_id: int, receiver_id: int):
        """取消订阅"""
        if sender_id in self._subscribers:
            if receiver_id in self._subscribers[sender_id]:
                self._subscribers[sender_id].remove(receiver_id)
    
    def _compute_quality(self, original: ComplexWaveTensor, 
                         received: ComplexWaveTensor) -> float:
        """计算通信质量 (相干性)"""
        try:
            coherence = original.coherence(received)
            return coherence.item()
        except:
            return 0.0
    
    def get_statistics(self) -> Dict:
        """获取通信统计"""
        return {
            "fdm_stats": self.fdm_router.get_statistics(),
            "entanglement": self.entanglement_manager.get_statistics(),
            "global_quality": self.quality_monitor.get_global_quality(),
        }
