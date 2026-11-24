"""
弦理论模拟世界 - 综合模块测试

测试所有已实现的模块:
1. 量子化模块 (quantum)
2. TDA 模块 (tda)
3. 通信模块 (comm)
"""

import os
# 解决 OpenMP 冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
from pathlib import Path

# 添加路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

import numpy as np


def test_quantum_module():
    """测试量子化模块"""
    print("=" * 70)
    print("测试量子化模块")
    print("=" * 70)
    
    from quantum import QuantumNeuralPair, WaveFunction, SchrodingerSolver, EntanglementManager
    
    # 1. 测试 QuantumNeuralPair
    print("\n1. 测试 QuantumNeuralPair")
    from core import QuantumState
    
    ground = QuantumState.ground_state(2)
    pair = QuantumNeuralPair.from_quantum_state(ground)
    print(f"   ✓ 创建量子神经对：{pair}")
    
    # 创建纠缠对
    pair1, pair2 = QuantumNeuralPair.create_entangled_pair()
    print(f"   ✓ 创建纠缠对：entanglement={pair1.entanglement_degree:.2f}")
    
    # 2. 测试 WaveFunction
    print("\n2. 测试 WaveFunction")
    wave_packet = WaveFunction.gaussian_wave_packet(center=0.0, width=0.5, momentum=1.0)
    print(f"   ✓ 创建高斯波包：{wave_packet}")
    
    # 概率密度
    prob_density = wave_packet.probability_density()
    print(f"   ✓ 概率密度计算：max={np.max(prob_density):.6f}")
    
    # 3. 测试 SchrodingerSolver
    print("\n3. 测试 SchrodingerSolver")
    solver = SchrodingerSolver.create_harmonic_oscillator(omega=1e15, n_points=50)
    print(f"   ✓ 创建谐振子求解器：{solver}")
    
    # 获取能量本征值
    energies, eigenstates = solver.get_energy(n_eigenstates=5)
    print(f"   ✓ 基态能量：E₀ = {energies[0]:.6e} J")
    print(f"   ✓ 第一激发态能量：E₁ = {energies[1]:.6e} J")
    
    # 验证能级间隔
    hbar = 1.054571817e-34
    omega_calc = (energies[1] - energies[0]) / hbar
    print(f"   ✓ 计算频率：ω = {omega_calc:.2e} rad/s")
    
    # 4. 测试 EntanglementManager
    print("\n4. 测试 EntanglementManager")
    manager = EntanglementManager(fidelity_threshold=0.9)
    
    # 创建纠缠对
    pair_id = manager.create_pair("test_pair_1")
    print(f"   ✓ 创建纠缠对：{pair_id}")
    
    # 分发纠缠
    fidelity, success = manager.distribute(pair_id, distance=50.0)
    print(f"   ✓ 分发纠缠：fidelity={fidelity:.4f}, success={success:.4f}")
    
    # 测量纠缠
    stats = manager.measure_entanglement(pair_id)
    print(f"   ✓ 纠缠测量：Bell violation={stats['bell_violation']}")
    
    # 统计
    mgr_stats = manager.get_statistics()
    print(f"   ✓ 管理器统计：{mgr_stats}")
    
    print("\n✓ 量子化模块测试完成\n")


def test_tda_module():
    """测试 TDA 模块"""
    print("=" * 70)
    print("测试 TDA 模块")
    print("=" * 70)
    
    from tda import PersistentHomology, TopologicalFeature, ManifoldAnalyzer
    
    # 1. 测试 PersistentHomology
    print("\n1. 测试 PersistentHomology")
    
    # 创建简单点云 (圆环)
    n_points = 100
    theta = np.linspace(0, 2*np.pi, n_points)
    point_cloud = np.column_stack([np.cos(theta), np.sin(theta)])
    
    ph = PersistentHomology(point_cloud=point_cloud, max_dimension=2)
    print(f"   ✓ 创建持久同调：{ph}")
    
    # 计算持久同调
    persistence = ph.compute()
    print(f"   ✓ 计算持久同调完成")
    
    # 获取 Betti 数
    betti = ph.get_betti_numbers(epsilon=0.3)
    print(f"   ✓ Betti 数：β₀={betti[0]}, β₁={betti[1]}")
    
    # 绘制持久图
    birth, death = ph.plot_diagram(persistence, dimension=0)
    print(f"   ✓ 持久图：{len(birth)}个特征")
    
    # 2. 测试 TopologicalFeature
    print("\n2. 测试 TopologicalFeature")
    
    feature = TopologicalFeature.from_persistence(persistence, threshold=0.01)
    print(f"   ✓ 创建拓扑特征：{feature}")
    
    # 获取 Betti 序列
    betti_seq = feature.get_betti_sequence()
    print(f"   ✓ Betti 序列：{betti_seq}")
    
    # 获取持久统计
    stats = feature.get_persistence_statistics(dimension=0)
    if stats:
        print(f"   ✓ 持久统计：mean={stats['mean']:.4f}")
    
    # 转换为向量
    vector = feature.to_vector()
    print(f"   ✓ 特征向量：{vector}")
    
    # 3. 测试 ManifoldAnalyzer
    print("\n3. 测试 ManifoldAnalyzer")
    
    analyzer = ManifoldAnalyzer.analyze_point_cloud(point_cloud)
    print(f"   ✓ 分析流形：type={analyzer.manifold_type}")
    
    # 分析曲率
    curvature_stats = analyzer.analyze_curvature(point_cloud)
    print(f"   ✓ 曲率分析：mean={curvature_stats['mean_curvature']:.6f}")
    
    # 维度约减
    high_dim_data = np.random.randn(100, 10)
    embedded = analyzer.reduce_dimension(high_dim_data, target_dim=2)
    print(f"   ✓ 维度约减：{high_dim_data.shape} → {embedded.shape}")
    
    print("\n✓ TDA 模块测试完成\n")


def test_comm_module():
    """测试通信模块"""
    print("=" * 70)
    print("测试通信模块")
    print("=" * 70)
    
    from comm import LightPulse, PulseSequence, VacuumChannel, QuantumModulation, ModulationScheme
    
    # 1. 测试 LightPulse
    print("\n1. 测试 LightPulse")
    
    pulse = LightPulse.gaussian_pulse(
        wavelength=1550e-9,
        duration=100e-15,
        center_time=0.0,
        fwhm=100e-15
    )
    print(f"   ✓ 创建高斯脉冲：{pulse}")
    
    # 生成波形
    time_array, electric_field = pulse.generate()
    print(f"   ✓ 生成波形：{len(time_array)}个点")
    
    # 调制
    pulse.modulate(1, ModulationScheme.BPSK)
    print(f"   ✓ BPSK 调制：phase={pulse.phase:.2f}")
    
    # 检测
    intensity = pulse.detect(time_array, electric_field, 'intensity')
    print(f"   ✓ 强度检测：{intensity:.6f}")
    
    # 添加噪声
    pulse.add_noise(snr_db=20)
    print(f"   ✓ 添加噪声：SNR=20dB")
    
    # 2. 测试 PulseSequence
    print("\n2. 测试 PulseSequence")
    
    seq = PulseSequence.create_train(
        n_pulses=10,
        repetition_rate=10e9,
        wavelength=1550e-9
    )
    print(f"   ✓ 创建脉冲序列：{seq}")
    
    # 调制
    data = [0, 1, 1, 0, 1, 0, 1, 1, 0, 1]
    seq.modulate(data, ModulationScheme.OOK)
    print(f"   ✓ OOK 调制：{len(data)}比特")
    
    # 生成波形
    time_array, waveform = seq.generate_waveform()
    print(f"   ✓ 生成波形：{len(waveform)}个点")
    
    # 3. 测试 VacuumChannel
    print("\n3. 测试 VacuumChannel")
    
    channel = VacuumChannel(length=1000.0)
    print(f"   ✓ 创建真空通道：{channel}")
    
    # 传输
    received = channel.transmit(seq)
    print(f"   ✓ 传输完成")
    
    # 接收
    detected = channel.receive(received)
    print(f"   ✓ 接收完成")
    
    # 估计通道
    channel_info = channel.estimate_channel(seq)
    print(f"   ✓ 通道估计：loss={channel_info['total_loss']:.4f}dB")
    
    # 信道容量
    capacity = channel.get_capacity(bandwidth=10e9, snr_db=30)
    print(f"   ✓ 信道容量：{capacity/1e9:.2f} Gbps")
    
    # 4. 测试 QuantumModulation
    print("\n4. 测试 QuantumModulation")
    
    modulator = QuantumModulation(
        modulation_scheme=ModulationScheme.QUANTUM_POLARIZATION,
        coding_rate=0.875
    )
    print(f"   ✓ 创建量子调制器：{modulator}")
    
    # 编码
    test_data = b"Hello"
    encoded = modulator.encode(test_data, use_ecc=True)
    print(f"   ✓ 编码：{len(test_data)}字节 → {len(encoded.pulses)}脉冲")
    
    # 通过通道传输
    encoded = channel.transmit(encoded)
    encoded = channel.receive(encoded)
    
    # 解码
    decoded = modulator.decode(encoded, use_ecc=True)
    print(f"   ✓ 解码：{len(decoded)}字节")
    print(f"   ✓ 原始数据：{test_data}")
    print(f"   ✓ 解码数据：{decoded}")
    
    # 计算误码率
    original_bits = []
    for byte in test_data:
        for i in range(8):
            original_bits.append((byte >> i) & 1)
    
    decoded_bits = []
    for byte in decoded:
        for i in range(8):
            decoded_bits.append((byte >> i) & 1)
    
    ber = modulator.calculate_ber(original_bits[:len(decoded_bits)], decoded_bits)
    print(f"   ✓ 误码率：BER = {ber:.6f}")
    
    print("\n✓ 通信模块测试完成\n")


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("弦理论模拟世界 - 综合模块测试")
    print("=" * 70 + "\n")
    
    try:
        # 测试量子化模块
        test_quantum_module()
        
        # 测试 TDA 模块
        test_tda_module()
        
        # 测试通信模块
        test_comm_module()
        
        print("=" * 70)
        print("所有模块测试完成！✓")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n✗ 测试失败：{e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
