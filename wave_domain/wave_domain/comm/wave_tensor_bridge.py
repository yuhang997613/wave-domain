"""
Cross-Subproject Wave Tensor Bridge — 跨子项目复波张量桥接

═══════════════════════════════════════════════════════════════════════
轨道 D1: 4 子项目 wave_tensor 实现分析
═══════════════════════════════════════════════════════════════════════

1. string_world (src/core/data_structures.py: ComplexTensor)
   - 后端: numpy.complex128
   - 容器: dataclass(data: NDArray[np.complex128])
   - 维度: 任意 (shape 由 data 决定)
   - 操作: norm/normalize/tensor_product/partial_trace/evolve/conjugate/
           transpose/dagger/inner_product/outer_product/__add__/__sub__/
           __mul__/__matmul__/__neg__/__getitem__
   - 缺失: 无 GPU 加速, 无振幅/相位分解

2. neurocognitive (interfaces.py: WaveFunction)
   - 后端: torch.Tensor
   - 容器: dataclass(A: torch.Tensor, P: torch.Tensor, modality, purity, frequency)
   - 维度: 任意 (由 A/P 决定)
   - 操作: 仅作为数据载体, 无内建运算
   - 缺失: 无 norm/normalize/coherence/entropy 等物理量

3. agent_sync (communication/protocols.py: WaveSignal)
   - 后端: torch.Tensor
   - 容器: dataclass(amplitudes[64], phases[64], fundamental_freq, agent_id, ...)
   - 维度: 固定 64 (硬编码)
   - 操作: to_params/from_params (1 + 64 + 64 = 129)
   - 缺失: 维度固定, 无内积/干涉/纠缠运算

4. phase3 (hierarchical_brain_phase3 / phase3.py)
   - 后端: python dict (lists)
   - 容器: dict{'A_in': list, 'phi_in': list, 'A_tgt': list, 'phi_tgt': list, 'weight': float}
   - 维度: DIM=64
   - 操作: 无内建运算, 纯数据格式
   - 缺失: 无设备/精度概念, 仅 L1-L5 训练样本

═══════════════════════════════════════════════════════════════════════
统一目标: wave_domain.core.wave_tensor.ComplexWaveTensor
═══════════════════════════════════════════════════════════════════════
- 后端: torch.Tensor (CPU/CUDA)
- 容器: dataclass(amplitude: Tensor, phase: Tensor)
- 维度: 任意 [*dims]
- 操作: 完整 (norm/normalize/coherence/entropy/interference/entangle/
        add/sub/mul/div/neg/concat/slice/to_complex/to_numpy/to_torch)
- 额外: 批处理 (batch_stack/from_batch), 设备迁移 (to/cuda/half/float),
        池化 (from_pool/release_to_pool)

═══════════════════════════════════════════════════════════════════════
本文件: 4 个子项目 → ComplexWaveTensor 桥接适配器
═══════════════════════════════════════════════════════════════════════
"""

import numpy as np
import torch
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field

# wave_domain imports (核心目标)
from wave_domain.core.wave_tensor import ComplexWaveTensor


# ─────────────────────────────────────────────────────────────────────
# 1. string_world ComplexTensor ↔ ComplexWaveTensor
# ─────────────────────────────────────────────────────────────────────

class StringWorldBridge:
    """
    string_world.src.core.data_structures.ComplexTensor ↔ ComplexWaveTensor

    string_world 使用 numpy 复数数组, 我们转换为 torch 复数张量,
    然后通过 ComplexWaveTensor.from_complex 拆分为振幅/相位。
    """

    @staticmethod
    def from_complex_tensor(ct) -> 'ComplexWaveTensor':
        """
        string_world.ComplexTensor → ComplexWaveTensor

        Args:
            ct: ComplexTensor (data: NDArray[np.complex128])
        """
        # 延迟导入, 避免强依赖
        try:
            from string_world.src.core.data_structures import ComplexTensor
        except ImportError:
            # 接受任何带 .data 属性的 duck-typed 对象
            pass

        if not hasattr(ct, 'data'):
            raise TypeError(f"Expected ComplexTensor-like object, got {type(ct)}")

        # numpy → torch (complex64 节省内存, complex128 保留精度)
        data = ct.data
        if data.dtype == np.complex64:
            torch_dtype = torch.complex64
        else:
            torch_dtype = torch.complex128
        torch_data = torch.from_numpy(data).to(torch_dtype)

        return ComplexWaveTensor.from_complex(torch_data)

    @staticmethod
    def to_complex_tensor(cwt: ComplexWaveTensor) -> 'ComplexTensor':
        """
        ComplexWaveTensor → string_world.ComplexTensor

        Returns:
            ComplexTensor (data: NDArray[np.complex128])
        """
        from string_world.src.core.data_structures import ComplexTensor
        np_data = cwt.to_numpy().astype(np.complex128)
        return ComplexTensor(data=np_data)

    @staticmethod
    def to_dict(cwt: ComplexWaveTensor) -> Dict[str, np.ndarray]:
        """
        ComplexWaveTensor → dict 序列化 (用于 JSON/跨进程传输)

        Returns:
            {'amplitude': ndarray, 'phase': ndarray, 'shape': tuple}
        """
        return {
            'amplitude': cwt.amplitude.detach().cpu().numpy(),
            'phase': cwt.phase.detach().cpu().numpy(),
            'shape': list(cwt.shape),
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> 'ComplexWaveTensor':
        """
        dict 序列化 → ComplexWaveTensor
        """
        amp = torch.from_numpy(np.asarray(d['amplitude']))
        phs = torch.from_numpy(np.asarray(d['phase']))
        return ComplexWaveTensor(amplitude=amp, phase=phs)


# ─────────────────────────────────────────────────────────────────────
# 2. neurocognitive WaveFunction ↔ ComplexWaveTensor
# ─────────────────────────────────────────────────────────────────────

class NeurocognitiveBridge:
    """
    neurocognitive.interfaces.WaveFunction ↔ ComplexWaveTensor

    neurocognitive 用 A (amplitude) + P (phase) 双张量, 与 ComplexWaveTensor
    字段名一致, 但额外携带 modality/purity/frequency 元数据。
    """

    @staticmethod
    def from_wave_function(wf) -> 'ComplexWaveTensor':
        """
        neurocognitive.WaveFunction → ComplexWaveTensor

        Args:
            wf: WaveFunction (A, P, modality, purity, frequency)
        """
        if not (hasattr(wf, 'A') and hasattr(wf, 'P')):
            raise TypeError(f"Expected WaveFunction-like object, got {type(wf)}")

        amplitude = wf.A.clone()
        phase = wf.P.clone()
        return ComplexWaveTensor(amplitude=amplitude, phase=phase)

    @staticmethod
    def to_wave_function(cwt: ComplexWaveTensor,
                         modality: str = 'semantic',
                         purity: Optional[torch.Tensor] = None,
                         frequency: Optional[torch.Tensor] = None):
        """
        ComplexWaveTensor → neurocognitive.WaveFunction
        """
        from neurocognitive.interfaces import WaveFunction
        return WaveFunction(
            A=cwt.amplitude.clone(),
            P=cwt.phase.clone(),
            modality=modality,
            purity=purity,
            frequency=frequency,
        )

    @staticmethod
    def from_torch_tensor(t: torch.Tensor) -> 'ComplexWaveTensor':
        """
        torch.Tensor → ComplexWaveTensor

        兼容 neurocognitive 中所有传递 torch.Tensor 的接口。
        实数张量 → 振幅=|t|, 相位=0
        复数张量 → 振幅=|t|, 相位=angle(t)
        """
        if t.is_complex():
            return ComplexWaveTensor.from_complex(t)
        else:
            amp = torch.abs(t)
            phs = torch.zeros_like(t)
            return ComplexWaveTensor(amplitude=amp, phase=phs)

    @staticmethod
    def to_torch_tensor(cwt: ComplexWaveTensor) -> torch.Tensor:
        """
        ComplexWaveTensor → torch.Tensor (复数张量)
        """
        return cwt.complex_data


# ─────────────────────────────────────────────────────────────────────
# 3. agent_sync WaveSignal ↔ ComplexWaveTensor
# ─────────────────────────────────────────────────────────────────────

class AgentSyncBridge:
    """
    agent_sync.communication.protocols.WaveSignal ↔ ComplexWaveTensor

    WaveSignal 固定 64 维振幅/相位, 还携带 agent_id/timestamp/fundamental_freq
    等元数据。ComplexWaveTensor 任意维度, 通过 pad/truncate 适配。
    """

    @staticmethod
    def from_wave_signal(ws, target_dim: Optional[int] = None) -> 'ComplexWaveTensor':
        """
        agent_sync.WaveSignal → ComplexWaveTensor

        Args:
            ws: WaveSignal (amplitudes[64], phases[64], ...)
            target_dim: 目标维度, None 表示保持 64, 否则 pad/truncate
        """
        if not (hasattr(ws, 'amplitudes') and hasattr(ws, 'phases')):
            raise TypeError(f"Expected WaveSignal-like object, got {type(ws)}")

        amp = ws.amplitudes.float()
        phs = ws.phases.float()
        cwt = ComplexWaveTensor(amplitude=amp, phase=phs)

        if target_dim is not None and target_dim != amp.shape[0]:
            cwt = AgentSyncBridge._resize_last_dim(cwt, target_dim)
        return cwt

    @staticmethod
    def to_wave_signal(cwt: ComplexWaveTensor,
                       agent_id: int,
                       timestamp: float,
                       fundamental_freq: float = 100.0,
                       semantic_hash: str = "",
                       emotion_tag: int = 0):
        """
        ComplexWaveTensor → agent_sync.WaveSignal

        注: WaveSignal 要求 64 维, 因此会自动 pad/truncate 到 64。
        """
        from agent_sync.communication.protocols import WaveSignal
        cwt_64 = AgentSyncBridge._resize_last_dim(cwt, 64) \
            if cwt.shape[-1] != 64 else cwt
        return WaveSignal(
            agent_id=agent_id,
            timestamp=timestamp,
            fundamental_freq=fundamental_freq,
            amplitudes=cwt_64.amplitude.clone(),
            phases=cwt_64.phase.clone(),
            semantic_hash=semantic_hash,
            emotion_tag=emotion_tag,
        )

    @staticmethod
    def _resize_last_dim(cwt: 'ComplexWaveTensor', target: int) -> 'ComplexWaveTensor':
        """
        调整最后一个维度到 target 大小 (pad with 0 / truncate)。
        """
        cur = cwt.shape[-1]
        if cur == target:
            return cwt
        elif cur > target:
            return ComplexWaveTensor(
                amplitude=cwt.amplitude[..., :target],
                phase=cwt.phase[..., :target],
            )
        else:  # cur < target
            pad_shape = list(cwt.amplitude.shape)
            pad_shape[-1] = target - cur
            amp_pad = torch.zeros(pad_shape, dtype=cwt.amplitude.dtype,
                                  device=cwt.amplitude.device)
            phs_pad = torch.zeros(pad_shape, dtype=cwt.phase.dtype,
                                  device=cwt.phase.device)
            return ComplexWaveTensor(
                amplitude=torch.cat([cwt.amplitude, amp_pad], dim=-1),
                phase=torch.cat([cwt.phase, phs_pad], dim=-1),
            )

    @staticmethod
    def from_params(params: torch.Tensor, agent_id: int = 0,
                    timestamp: float = 0.0) -> 'ComplexWaveTensor':
        """
        WaveSignal.to_params() 产生的 129-维向量 → ComplexWaveTensor

        params[0]    = fundamental_freq (标量)
        params[1:65] = amplitudes[64]
        params[65:129] = phases[64]
        """
        if params.shape != (129,):
            raise ValueError(f"Params shape must be (129,), got {params.shape}")
        amplitudes = params[1:65]
        phases = params[65:129]
        return ComplexWaveTensor(amplitude=amplitudes, phase=phases)

    @staticmethod
    def to_params(cwt: 'ComplexWaveTensor', fundamental_freq: float = 100.0) -> torch.Tensor:
        """
        ComplexWaveTensor → 129-维 params 向量 (与 WaveSignal.to_params() 对齐)
        """
        cwt_64 = AgentSyncBridge._resize_last_dim(cwt, 64) \
            if cwt.shape[-1] != 64 else cwt
        return torch.cat([
            torch.tensor([fundamental_freq], dtype=cwt_64.amplitude.dtype,
                         device=cwt_64.amplitude.device),
            cwt_64.amplitude,
            cwt_64.phase,
        ])


# ─────────────────────────────────────────────────────────────────────
# 4. phase3 (hierarchical_brain_phase3) dict ↔ ComplexWaveTensor
# ─────────────────────────────────────────────────────────────────────

class HierarchicalBrainBridge:
    """
    phase3 dict 训练样本 ↔ ComplexWaveTensor

    phase3 使用 dict 格式: {'A_in': list, 'phi_in': list, 'A_tgt': list,
                             'phi_tgt': list, 'weight': float}
    每条样本代表一个 (输入波, 目标波, 权重) 三元组。
    """

    @staticmethod
    def from_sample(sample: Dict[str, Any],
                    device: str = "cpu",
                    dtype: torch.dtype = torch.float32) -> 'ComplexWaveTensor':
        """
        phase3 dict 样本 → ComplexWaveTensor (取 A_in/phi_in 作为输入波)

        Args:
            sample: {'A_in': list, 'phi_in': list, ...}
        """
        A_in = torch.tensor(sample['A_in'], dtype=dtype, device=device)
        phi_in = torch.tensor(sample['phi_in'], dtype=dtype, device=device)
        return ComplexWaveTensor(amplitude=A_in, phase=phi_in)

    @staticmethod
    def from_target(sample: Dict[str, Any],
                    device: str = "cpu",
                    dtype: torch.dtype = torch.float32) -> 'ComplexWaveTensor':
        """
        phase3 dict 样本 → ComplexWaveTensor (取 A_tgt/phi_tgt 作为目标波)
        """
        A_tgt = torch.tensor(sample['A_tgt'], dtype=dtype, device=device)
        phi_tgt = torch.tensor(sample['phi_tgt'], dtype=dtype, device=device)
        return ComplexWaveTensor(amplitude=A_tgt, phase=phi_tgt)

    @staticmethod
    def to_sample(input_cwt: 'ComplexWaveTensor',
                  target_cwt: 'ComplexWaveTensor',
                  weight: float = 1.0,
                  include_complex: bool = True) -> Dict[str, Any]:
        """
        ComplexWaveTensor (输入+目标) → phase3 dict 样本

        Returns:
            dict with 'A_in', 'phi_in', 'A_tgt', 'phi_tgt', 'weight',
            plus optional 'psi_in', 'psi_tgt' (complex, for convenience)
        """
        sample = {
            'A_in': input_cwt.amplitude.detach().cpu().tolist(),
            'phi_in': input_cwt.phase.detach().cpu().tolist(),
            'A_tgt': target_cwt.amplitude.detach().cpu().tolist(),
            'phi_tgt': target_cwt.phase.detach().cpu().tolist(),
            'weight': float(weight),
        }
        if include_complex:
            sample['psi_in'] = input_cwt.complex_data.detach().cpu().tolist()
            sample['psi_tgt'] = target_cwt.complex_data.detach().cpu().tolist()
        return sample

    @staticmethod
    def from_dataset_list(samples: List[Dict[str, Any]],
                          device: str = "cpu",
                          dtype: torch.dtype = torch.float32
                          ) -> Tuple['ComplexWaveTensor', 'ComplexWaveTensor', torch.Tensor]:
        """
        整批 phase3 样本 → (input_batch, target_batch, weights)

        输出的 input_batch 和 target_batch 沿第 0 维堆叠, 形成 [N, DIM] 形状。
        """
        if not samples:
            raise ValueError("samples list is empty")
        dim = len(samples[0]['A_in'])
        in_amps = torch.zeros((len(samples), dim), dtype=dtype, device=device)
        in_phases = torch.zeros((len(samples), dim), dtype=dtype, device=device)
        tgt_amps = torch.zeros((len(samples), dim), dtype=dtype, device=device)
        tgt_phases = torch.zeros((len(samples), dim), dtype=dtype, device=device)
        weights = torch.zeros(len(samples), dtype=dtype, device=device)

        for i, s in enumerate(samples):
            in_amps[i] = torch.tensor(s['A_in'], dtype=dtype, device=device)
            in_phases[i] = torch.tensor(s['phi_in'], dtype=dtype, device=device)
            tgt_amps[i] = torch.tensor(s['A_tgt'], dtype=dtype, device=device)
            tgt_phases[i] = torch.tensor(s['phi_tgt'], dtype=dtype, device=device)
            weights[i] = float(s.get('weight', 1.0))

        input_batch = ComplexWaveTensor(amplitude=in_amps, phase=in_phases)
        target_batch = ComplexWaveTensor(amplitude=tgt_amps, phase=tgt_phases)
        return input_batch, target_batch, weights


# ─────────────────────────────────────────────────────────────────────
# 统一桥接管理器 (convenience facade)
# ─────────────────────────────────────────────────────────────────────

class WaveTensorBridgeHub:
    """
    4 子项目桥接统一入口

    Usage:
        hub = WaveTensorBridgeHub()
        cwt = hub.from_string_world(complex_tensor)
        cwt = hub.from_neurocognitive(wave_function)
        cwt = hub.from_agent_sync(wave_signal)
        cwt = hub.from_phase3(sample_dict)
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.string_world = StringWorldBridge
        self.neurocognitive = NeurocognitiveBridge
        self.agent_sync = AgentSyncBridge
        self.phase3 = HierarchicalBrainBridge

    def from_string_world(self, ct) -> ComplexWaveTensor:
        return StringWorldBridge.from_complex_tensor(ct)

    def from_neurocognitive(self, wf) -> ComplexWaveTensor:
        return NeurocognitiveBridge.from_wave_function(wf)

    def from_agent_sync(self, ws, target_dim: Optional[int] = None) -> ComplexWaveTensor:
        return AgentSyncBridge.from_wave_signal(ws, target_dim=target_dim)

    def from_phase3(self, sample: Dict[str, Any]) -> ComplexWaveTensor:
        return HierarchicalBrainBridge.from_sample(sample, device=self.device)


__all__ = [
    "StringWorldBridge",
    "NeurocognitiveBridge",
    "AgentSyncBridge",
    "HierarchicalBrainBridge",
    "WaveTensorBridgeHub",
]
