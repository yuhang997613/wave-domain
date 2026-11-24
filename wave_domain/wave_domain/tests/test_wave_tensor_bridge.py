"""
跨项目 wave_tensor 桥接测试套件

═══════════════════════════════════════════════════════════════════════
轨道 D1: 验证 4 子项目 → ComplexWaveTensor 转换正确性
═══════════════════════════════════════════════════════════════════════

测试覆盖:
  1. string_world ComplexTensor → ComplexWaveTensor → ComplexTensor
  2. neurocognitive WaveFunction → ComplexWaveTensor → WaveFunction
  3. agent_sync WaveSignal → ComplexWaveTensor → WaveSignal
  4. phase3 dict → ComplexWaveTensor (input/target)
  5. 跨项目传输 (string_world → neurocognitive 等)
  6. 振幅/相位物理量守恒测试
  7. Round-trip 一致性测试
  8. 参数向量 (params) 转换测试
"""

import sys
import os
import math
import numpy as np
import torch
import pytest

# 路径配置: wave_domain/tests → wave_domain 项目根
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.comm.wave_tensor_bridge import (
    StringWorldBridge,
    NeurocognitiveBridge,
    AgentSyncBridge,
    HierarchicalBrainBridge,
    WaveTensorBridgeHub,
)


# ─────────────────────────────────────────────────────────────────────
# 1. string_world ComplexTensor 测试
# ─────────────────────────────────────────────────────────────────────

class TestStringWorldBridge:
    """string_world ComplexTensor ↔ ComplexWaveTensor 桥接测试"""

    def setup_method(self):
        try:
            from string_world.src.core.data_structures import ComplexTensor
            self.has_sw = True
        except ImportError:
            self.has_sw = False

    def test_from_complex_tensor_basic(self):
        """基本转换: numpy 复数数组 → ComplexWaveTensor"""
        if not self.has_sw:
            pytest.skip("string_world not available")
        from string_world.src.core.data_structures import ComplexTensor

        # 创建 1D 复数张量
        data = np.array([1+2j, 3-4j, -1+0j, 0-2j], dtype=np.complex128)
        ct = ComplexTensor(data=data)
        cwt = StringWorldBridge.from_complex_tensor(ct)

        # 验证振幅
        expected_amp = np.abs(data)
        np.testing.assert_allclose(
            cwt.amplitude.detach().cpu().numpy(),
            expected_amp,
            rtol=1e-5
        )
        # 验证相位
        expected_phase = np.angle(data)
        np.testing.assert_allclose(
            cwt.phase.detach().cpu().numpy(),
            expected_phase,
            rtol=1e-5
        )

    def test_round_trip_complex_tensor(self):
        """往返一致性: ComplexTensor → CWT → ComplexTensor"""
        if not self.has_sw:
            pytest.skip("string_world not available")
        from string_world.src.core.data_structures import ComplexTensor

        data = np.random.randn(8) + 1j * np.random.randn(8)
        ct = ComplexTensor(data=data)
        cwt = StringWorldBridge.from_complex_tensor(ct)
        ct2 = StringWorldBridge.to_complex_tensor(cwt)

        np.testing.assert_allclose(ct.data, ct2.data, rtol=1e-5)

    def test_from_complex_tensor_2d(self):
        """2D 复数张量转换"""
        if not self.has_sw:
            pytest.skip("string_world not available")
        from string_world.src.core.data_structures import ComplexTensor

        data = np.random.randn(4, 4) + 1j * np.random.randn(4, 4)
        ct = ComplexTensor(data=data)
        cwt = StringWorldBridge.from_complex_tensor(ct)

        assert cwt.shape == (4, 4)

    def test_dict_serialization(self):
        """dict 序列化: CWT → dict → CWT"""
        cwt_orig = ComplexWaveTensor.random((16,), device="cpu")
        d = StringWorldBridge.to_dict(cwt_orig)
        cwt_restored = StringWorldBridge.from_dict(d)

        np.testing.assert_allclose(
            cwt_orig.amplitude.detach().cpu().numpy(),
            cwt_restored.amplitude.detach().cpu().numpy(),
            rtol=1e-6
        )
        np.testing.assert_allclose(
            cwt_orig.phase.detach().cpu().numpy(),
            cwt_restored.phase.detach().cpu().numpy(),
            rtol=1e-6
        )


# ─────────────────────────────────────────────────────────────────────
# 2. neurocognitive WaveFunction 测试
# ─────────────────────────────────────────────────────────────────────

class TestNeurocognitiveBridge:
    """neurocognitive WaveFunction ↔ ComplexWaveTensor 桥接测试"""

    def setup_method(self):
        try:
            from neurocognitive.interfaces import WaveFunction
            self.has_nc = True
        except ImportError:
            self.has_nc = False

    def test_from_wave_function_basic(self):
        """WaveFunction → CWT 字段对齐"""
        if not self.has_nc:
            pytest.skip("neurocognitive not available")
        from neurocognitive.interfaces import WaveFunction

        A = torch.rand(64)
        P = torch.rand(64) * 2 * np.pi - np.pi
        wf = WaveFunction(A=A, P=P, modality='semantic')
        cwt = NeurocognitiveBridge.from_wave_function(wf)

        assert torch.allclose(cwt.amplitude, A)
        assert torch.allclose(cwt.phase, P)

    def test_round_trip_wave_function(self):
        """WaveFunction → CWT → WaveFunction 往返"""
        if not self.has_nc:
            pytest.skip("neurocognitive not available")
        from neurocognitive.interfaces import WaveFunction

        A = torch.rand(32)
        P = torch.rand(32) * 2 - 1
        wf = WaveFunction(A=A.clone(), P=P.clone(), modality='audio',
                          purity=torch.tensor(0.9))
        cwt = NeurocognitiveBridge.from_wave_function(wf)
        wf2 = NeurocognitiveBridge.to_wave_function(
            cwt, modality='audio', purity=torch.tensor(0.9)
        )

        assert torch.allclose(wf2.A, A)
        assert torch.allclose(wf2.P, P)
        assert wf2.modality == 'audio'

    def test_from_torch_real(self):
        """实数 torch.Tensor → CWT (振幅=|t|, 相位=0)"""
        t = torch.tensor([1.0, -2.0, 3.0, -0.5])
        cwt = NeurocognitiveBridge.from_torch_tensor(t)

        np.testing.assert_allclose(
            cwt.amplitude.detach().cpu().numpy(),
            np.abs(t.numpy()),
        )
        np.testing.assert_allclose(
            cwt.phase.detach().cpu().numpy(),
            np.zeros(4),
        )

    def test_from_torch_complex(self):
        """复数 torch.Tensor → CWT (振幅/相位分解)"""
        t = torch.tensor([1+1j, 2-2j, -1+0j, 0+3j], dtype=torch.complex64)
        cwt = NeurocognitiveBridge.from_torch_tensor(t)

        np.testing.assert_allclose(
            cwt.amplitude.detach().cpu().numpy(),
            np.abs([1+1j, 2-2j, -1+0j, 0+3j]),
            rtol=1e-5
        )
        np.testing.assert_allclose(
            cwt.phase.detach().cpu().numpy(),
            np.angle([1+1j, 2-2j, -1+0j, 0+3j]),
            rtol=1e-5
        )


# ─────────────────────────────────────────────────────────────────────
# 3. agent_sync WaveSignal 测试
# ─────────────────────────────────────────────────────────────────────

class TestAgentSyncBridge:
    """agent_sync WaveSignal ↔ ComplexWaveTensor 桥接测试"""

    def setup_method(self):
        try:
            from agent_sync.communication.protocols import WaveSignal
            self.has_as = True
        except ImportError:
            self.has_as = False

    def test_from_wave_signal_default(self):
        """WaveSignal (64 维) → CWT 默认 64 维"""
        if not self.has_as:
            pytest.skip("agent_sync not available")
        from agent_sync.communication.protocols import WaveSignal

        amp = torch.rand(64) * 0.5
        phs = torch.rand(64) * 2 * np.pi - np.pi
        ws = WaveSignal(agent_id=0, timestamp=0.0, fundamental_freq=100.0,
                        amplitudes=amp, phases=phs)
        cwt = AgentSyncBridge.from_wave_signal(ws)

        assert cwt.shape == (64,)
        assert torch.allclose(cwt.amplitude, amp)

    def test_from_wave_signal_resize(self):
        """WaveSignal → CWT 维度转换 (64 → 128)"""
        if not self.has_as:
            pytest.skip("agent_sync not available")
        from agent_sync.communication.protocols import WaveSignal

        amp = torch.rand(64) * 0.5
        phs = torch.rand(64) * 2 * np.pi - np.pi
        ws = WaveSignal(agent_id=1, timestamp=1.0, fundamental_freq=120.0,
                        amplitudes=amp, phases=phs)
        cwt = AgentSyncBridge.from_wave_signal(ws, target_dim=128)

        assert cwt.shape == (128,)
        # 前 64 维应保持原值
        assert torch.allclose(cwt.amplitude[:64], amp)
        # 后 64 维应为 0 (padding)
        assert torch.allclose(cwt.amplitude[64:], torch.zeros(64))

    def test_round_trip_wave_signal(self):
        """WaveSignal → CWT → WaveSignal 往返"""
        if not self.has_as:
            pytest.skip("agent_sync not available")
        from agent_sync.communication.protocols import WaveSignal

        amp = torch.rand(64) * 0.5
        phs = torch.rand(64) * 2 * np.pi - np.pi
        ws = WaveSignal(agent_id=2, timestamp=2.0, fundamental_freq=80.0,
                        amplitudes=amp, phases=phs)
        cwt = AgentSyncBridge.from_wave_signal(ws)
        ws2 = AgentSyncBridge.to_wave_signal(
            cwt, agent_id=2, timestamp=2.0, fundamental_freq=80.0
        )

        assert torch.allclose(ws2.amplitudes, amp, atol=1e-6)
        assert torch.allclose(ws2.phases, phs, atol=1e-5)

    def test_params_conversion(self):
        """params 129-维向量 ↔ CWT 转换"""
        params = torch.zeros(129)
        params[0] = 100.0  # fundamental_freq
        params[1:65] = torch.rand(64) * 0.5
        params[65:129] = torch.rand(64) * 2 * np.pi - np.pi

        cwt = AgentSyncBridge.from_params(params, agent_id=0, timestamp=0.0)
        params2 = AgentSyncBridge.to_params(cwt, fundamental_freq=100.0)

        assert torch.allclose(params, params2, atol=1e-5)

    def test_cwt_to_params_pad(self):
        """CWT 64 维 → params 129 维 (无需 padding)"""
        cwt = ComplexWaveTensor.random((64,))
        params = AgentSyncBridge.to_params(cwt, fundamental_freq=120.0)
        assert params.shape == (129,)

    def test_cwt_to_params_truncate(self):
        """CWT 128 维 → params 129 维 (截断到 64)"""
        cwt = ComplexWaveTensor.random((128,))
        params = AgentSyncBridge.to_params(cwt, fundamental_freq=120.0)
        assert params.shape == (129,)


# ─────────────────────────────────────────────────────────────────────
# 4. phase3 dict 测试
# ─────────────────────────────────────────────────────────────────────

class TestHierarchicalBrainBridge:
    """phase3 dict ↔ ComplexWaveTensor 桥接测试"""

    def test_from_sample_input(self):
        """dict 样本 → CWT (input 路径)"""
        sample = {
            'A_in': [0.1, 0.5, 0.3, 0.8],
            'phi_in': [0.0, 0.5, 1.0, 1.5],
            'A_tgt': [0.2, 0.4, 0.6, 0.7],
            'phi_tgt': [0.1, 0.6, 0.9, 1.4],
            'weight': 1.0,
        }
        cwt = HierarchicalBrainBridge.from_sample(sample)
        assert cwt.shape == (4,)
        np.testing.assert_allclose(cwt.amplitude.detach().cpu().numpy(), sample['A_in'])
        np.testing.assert_allclose(cwt.phase.detach().cpu().numpy(), sample['phi_in'])

    def test_from_sample_target(self):
        """dict 样本 → CWT (target 路径)"""
        sample = {
            'A_in': [0.1, 0.2, 0.3, 0.4],
            'phi_in': [0.0, 0.5, 1.0, 1.5],
            'A_tgt': [0.5, 0.6, 0.7, 0.8],
            'phi_tgt': [0.5, 1.0, 1.5, 2.0],
            'weight': 0.8,
        }
        cwt = HierarchicalBrainBridge.from_target(sample)
        np.testing.assert_allclose(cwt.amplitude.detach().cpu().numpy(), sample['A_tgt'])

    def test_to_sample(self):
        """CWT (input + target) → dict 样本"""
        input_cwt = ComplexWaveTensor.random((4,))
        target_cwt = ComplexWaveTensor.random((4,))
        sample = HierarchicalBrainBridge.to_sample(
            input_cwt, target_cwt, weight=0.5, include_complex=True
        )
        assert 'A_in' in sample
        assert 'phi_tgt' in sample
        assert 'weight' in sample
        assert sample['weight'] == 0.5
        assert 'psi_in' in sample  # complex form included

    def test_from_dataset_list(self):
        """整批样本 → (input_batch, target_batch, weights)"""
        samples = [
            {
                'A_in': np.random.rand(8).tolist(),
                'phi_in': np.random.rand(8).tolist(),
                'A_tgt': np.random.rand(8).tolist(),
                'phi_tgt': np.random.rand(8).tolist(),
                'weight': 1.0,
            }
            for _ in range(10)
        ]
        in_batch, tgt_batch, weights = \
            HierarchicalBrainBridge.from_dataset_list(samples)

        assert in_batch.shape == (10, 8)
        assert tgt_batch.shape == (10, 8)
        assert weights.shape == (10,)
        assert torch.allclose(weights, torch.ones(10))


# ─────────────────────────────────────────────────────────────────────
# 5. 跨项目传输测试
# ─────────────────────────────────────────────────────────────────────

class TestCrossProjectTransport:
    """测试数据在不同子项目间传输时是否保持一致"""

    def test_string_to_neurocognitive(self):
        """string_world.ComplexTensor → CWT → neurocognitive.WaveFunction"""
        try:
            from string_world.src.core.data_structures import ComplexTensor
            from neurocognitive.interfaces import WaveFunction
        except ImportError:
            pytest.skip("string_world or neurocognitive not available")

        data = np.array([1+2j, 3-4j, -1+0j, 0-2j], dtype=np.complex128)
        ct = ComplexTensor(data=data)

        # string_world → CWT
        cwt = StringWorldBridge.from_complex_tensor(ct)
        # CWT → neurocognitive
        wf = NeurocognitiveBridge.to_wave_function(cwt, modality='semantic')

        # 验证相位匹配 (弧度域)
        np.testing.assert_allclose(
            wf.P.detach().cpu().numpy(),
            np.angle(data),
            rtol=1e-5
        )

    def test_neuro_to_agent_sync(self):
        """neurocognitive.WaveFunction → CWT → agent_sync.WaveSignal"""
        try:
            from neurocognitive.interfaces import WaveFunction
            from agent_sync.communication.protocols import WaveSignal
        except ImportError:
            pytest.skip("neurocognitive or agent_sync not available")

        A = torch.rand(64) * 0.5
        P = torch.rand(64) * 2 * np.pi - np.pi
        wf = WaveFunction(A=A, P=P)

        # neuro → CWT
        cwt = NeurocognitiveBridge.from_wave_function(wf)
        # CWT → agent_sync (固定 64 维)
        ws = AgentSyncBridge.to_wave_signal(
            cwt, agent_id=0, timestamp=0.0, fundamental_freq=100.0
        )

        assert ws.amplitudes.shape == (64,)
        assert torch.allclose(ws.amplitudes, A, atol=1e-5)

    def test_agent_to_phase3(self):
        """agent_sync.WaveSignal → CWT → phase3 dict 样本"""
        try:
            from agent_sync.communication.protocols import WaveSignal
        except ImportError:
            pytest.skip("agent_sync not available")

        amp = torch.rand(64) * 0.5
        phs = torch.rand(64) * 2 * np.pi - np.pi
        ws = WaveSignal(agent_id=0, timestamp=0.0, fundamental_freq=100.0,
                        amplitudes=amp, phases=phs)
        cwt = AgentSyncBridge.from_wave_signal(ws)

        # 模拟另一个 CWT 作为 target
        target_cwt = ComplexWaveTensor.random((64,))
        sample = HierarchicalBrainBridge.to_sample(cwt, target_cwt, weight=1.0)

        assert len(sample['A_in']) == 64
        np.testing.assert_allclose(
            np.array(sample['A_in']),
            amp.detach().cpu().numpy(),
            atol=1e-5
        )

    def test_phase3_to_string_world(self):
        """phase3 dict → CWT → string_world.ComplexTensor"""
        try:
            from string_world.src.core.data_structures import ComplexTensor
        except ImportError:
            pytest.skip("string_world not available")

        sample = {
            'A_in': [0.5, 0.6, 0.7, 0.8],
            'phi_in': [0.0, math.pi/2, math.pi, 3*math.pi/2],
            'A_tgt': [0.1] * 4,
            'phi_tgt': [0.0] * 4,
            'weight': 1.0,
        }
        cwt = HierarchicalBrainBridge.from_sample(sample)
        ct = StringWorldBridge.to_complex_tensor(cwt)

        expected_complex = np.array(sample['A_in']) * np.exp(1j * np.array(sample['phi_in']))
        np.testing.assert_allclose(ct.data, expected_complex, rtol=1e-5)


# ─────────────────────────────────────────────────────────────────────
# 6. 物理量守恒测试
# ─────────────────────────────────────────────────────────────────────

class TestPhysicalInvariant:
    """振幅/相位物理量在桥接过程中是否守恒"""

    def test_norm_preserved_complex_tensor(self):
        """||Ψ|| 在 ComplexTensor → CWT 转换中守恒"""
        try:
            from string_world.src.core.data_structures import ComplexTensor
        except ImportError:
            pytest.skip("string_world not available")

        data = np.random.randn(16) + 1j * np.random.randn(16)
        ct = ComplexTensor(data=data)
        cwt = StringWorldBridge.from_complex_tensor(ct)

        # L2 范数
        np_norm = float(np.linalg.norm(data))
        cwt_norm = cwt.norm

        assert abs(np_norm - cwt_norm) < 1e-4, \
            f"norm mismatch: np={np_norm}, cwt={cwt_norm}"

    def test_intensity_preserved(self):
        """intensity = A² 在转换中守恒"""
        try:
            from string_world.src.core.data_structures import ComplexTensor
        except ImportError:
            pytest.skip("string_world not available")

        data = np.array([3+4j, 0+5j, -2+0j, 1-1j], dtype=np.complex128)
        ct = ComplexTensor(data=data)
        cwt = StringWorldBridge.from_complex_tensor(ct)

        np_intensity = np.abs(data) ** 2
        cwt_intensity = cwt.intensity.detach().cpu().numpy()

        np.testing.assert_allclose(np_intensity, cwt_intensity, rtol=1e-5)

    def test_coherence_self(self):
        """同一波函数与自身的相干性 = 1"""
        cwt = ComplexWaveTensor.random((32,))
        coh = cwt.coherence(cwt)
        assert abs(coh.item() - 1.0) < 1e-4, f"self-coherence = {coh.item()}"

    def test_coherence_orthogonal(self):
        """相互正交的波函数相干性 ≈ 0"""
        # 构造两个正交波: 一个只在 dim=0, 另一个只在 dim=1
        a1 = torch.zeros(8); a1[0] = 1.0
        a2 = torch.zeros(8); a2[1] = 1.0
        cwt1 = ComplexWaveTensor(amplitude=a1, phase=torch.zeros(8))
        cwt2 = ComplexWaveTensor(amplitude=a2, phase=torch.zeros(8))

        coh = cwt1.coherence(cwt2)
        assert abs(coh.item()) < 1e-4, f"orthogonal coherence = {coh.item()}"


# ─────────────────────────────────────────────────────────────────────
# 7. Round-trip 一致性测试
# ─────────────────────────────────────────────────────────────────────

class TestRoundTripConsistency:
    """完整往返一致性"""

    def test_dict_round_trip_preserves_complex(self):
        """dict 序列化 → CWT → dict 序列化, 复数值不变"""
        cwt_orig = ComplexWaveTensor.random((32,))
        complex_orig = cwt_orig.complex_data.detach().cpu().numpy()

        d1 = StringWorldBridge.to_dict(cwt_orig)
        cwt_restored = StringWorldBridge.from_dict(d1)
        complex_restored = cwt_restored.complex_data.detach().cpu().numpy()

        np.testing.assert_allclose(complex_orig, complex_restored, rtol=1e-6)

    def test_params_round_trip(self):
        """params 转换往返一致性"""
        cwt_orig = ComplexWaveTensor.random((64,))
        params = AgentSyncBridge.to_params(cwt_orig, fundamental_freq=150.0)
        cwt_restored = AgentSyncBridge.from_params(params, agent_id=0)

        np.testing.assert_allclose(
            cwt_orig.amplitude.detach().cpu().numpy(),
            cwt_restored.amplitude.detach().cpu().numpy(),
            rtol=1e-5
        )

    def test_dataset_list_round_trip(self):
        """整批样本往返一致性"""
        cwt_in_orig = ComplexWaveTensor.random((5, 16))
        cwt_tgt_orig = ComplexWaveTensor.random((5, 16))
        weights_orig = torch.rand(5)

        # CWT → dict 列表
        samples = []
        for i in range(5):
            in_i = ComplexWaveTensor(
                amplitude=cwt_in_orig.amplitude[i],
                phase=cwt_in_orig.phase[i]
            )
            tgt_i = ComplexWaveTensor(
                amplitude=cwt_tgt_orig.amplitude[i],
                phase=cwt_tgt_orig.phase[i]
            )
            samples.append(HierarchicalBrainBridge.to_sample(in_i, tgt_i, weight=weights_orig[i].item()))

        # dict 列表 → CWT 批量
        in_batch, tgt_batch, weights_restored = \
            HierarchicalBrainBridge.from_dataset_list(samples)

        assert torch.allclose(cwt_in_orig.amplitude, in_batch.amplitude, rtol=1e-5)
        assert torch.allclose(cwt_in_orig.phase, in_batch.phase, rtol=1e-5)
        assert torch.allclose(weights_orig, weights_restored, rtol=1e-5)


# ─────────────────────────────────────────────────────────────────────
# 8. BridgeHub 统一入口测试
# ─────────────────────────────────────────────────────────────────────

class TestBridgeHub:
    """WaveTensorBridgeHub 统一入口测试"""

    def setup_method(self):
        self.hub = WaveTensorBridgeHub(device="cpu")

    def test_hub_string_world_method_exists(self):
        assert hasattr(self.hub, 'from_string_world')
        assert callable(self.hub.from_string_world)

    def test_hub_neurocognitive_method_exists(self):
        assert hasattr(self.hub, 'from_neurocognitive')
        assert callable(self.hub.from_neurocognitive)

    def test_hub_agent_sync_method_exists(self):
        assert hasattr(self.hub, 'from_agent_sync')
        assert callable(self.hub.from_agent_sync)

    def test_hub_phase3_method_exists(self):
        assert hasattr(self.hub, 'from_phase3')
        assert callable(self.hub.from_phase3)

    def test_hub_from_phase3(self):
        sample = {
            'A_in': [0.5] * 8,
            'phi_in': [0.0] * 8,
            'A_tgt': [0.3] * 8,
            'phi_tgt': [0.5] * 8,
            'weight': 1.0,
        }
        cwt = self.hub.from_phase3(sample)
        assert cwt.shape == (8,)


# ─────────────────────────────────────────────────────────────────────
# 主测试入口
# ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # 简易运行入口 (不依赖 pytest)
    print("=" * 70)
    print("  Wave Tensor Bridge 跨项目测试")
    print("=" * 70)

    test_classes = [
        TestStringWorldBridge,
        TestNeurocognitiveBridge,
        TestAgentSyncBridge,
        TestHierarchicalBrainBridge,
        TestCrossProjectTransport,
        TestPhysicalInvariant,
        TestRoundTripConsistency,
        TestBridgeHub,
    ]

    total = 0
    passed = 0
    skipped = 0
    failed = 0

    for cls in test_classes:
        print(f"\n>>> {cls.__name__}")
        instance = cls()
        for method_name in dir(instance):
            if not method_name.startswith('test_'):
                continue
            method = getattr(instance, method_name)
            total += 1
            try:
                # setup_method 模拟
                if hasattr(cls, 'setup_method'):
                    instance.setup_method()
                method()
                passed += 1
                print(f"  [PASS] {method_name}")
            except pytest.skip.Exception as e:
                skipped += 1
                print(f"  [SKIP] {method_name}: {e}")
            except Exception as e:
                failed += 1
                print(f"  [FAIL] {method_name}: {e}")

    print("\n" + "=" * 70)
    print(f"  Total: {total} | Passed: {passed} | "
          f"Skipped: {skipped} | Failed: {failed}")
    print("=" * 70)
