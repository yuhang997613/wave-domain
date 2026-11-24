"""
端到端集成测试

测试WaveDomainSystem全链路功能
"""

import sys
import os
import numpy as np
import torch

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.core.config import WaveDomainConfig
from wave_domain.agent.wave_agent import WaveAgent
from wave_domain.sync.kuramoto import KuramotoModel, DistributedKuramotoSynchronizer
from wave_domain.emergence.emotion_emergence import EmotionEmergenceEngine, EmergentBehaviorModule
from wave_domain.physics.world_engine import PhysicalWorldEngine, WorldConfig


def test_wave_tensor():
    """测试复波张量"""
    print("=" * 50)
    print("测试: 复波张量 ComplexWaveTensor")
    print("=" * 50)
    
    # 创建
    psi1 = ComplexWaveTensor.random((128,), amplitude_dist="rayleigh")
    print(f"  随机波函数: {psi1}")
    
    # 平面波
    psi2 = ComplexWaveTensor.plane_wave((256,), k=2.0)
    print(f"  平面波: {psi2}")
    
    # 干涉
    psi3 = psi1.interference_with(psi2)
    print(f"  干涉后: {psi3}")
    
    # 相干性
    coherence = psi1.coherence(psi2)
    print(f"  相干性: {coherence:.4f}")
    
    # 熵
    entropy = psi1.entropy()
    print(f"  熵: {entropy:.4f}")
    
    # 归一化
    psi_norm = psi1.normalize()
    print(f"  归一化后范数: {psi_norm.norm:.4f}")
    
    print("  [PASS] 复波张量测试通过\n")
    return True


def test_agent():
    """测试Agent三层认知"""
    print("=" * 50)
    print("测试: WaveAgent 三层认知")
    print("=" * 50)
    
    from wave_domain.core.config import AgentConfig
    
    cfg = AgentConfig(agent_id=0, world_dim=3)
    cfg.elnn_config.input_dim = 128
    cfg.elnn_config.emotion_dim = 8
    cfg.cognition_config.hidden_dim = 64
    cfg.cognition_config.output_dim = 32
    cfg.meta_config.hidden_dim = 32
    cfg.meta_config.output_dim = 16
    
    agent = WaveAgent(0, cfg, device="cpu")
    
    # 感知
    perception = ComplexWaveTensor.random((128,), device="cpu")
    agent.receive_perception(perception)
    
    # 认知处理
    diagnostics = agent.cognitive_step()
    print(f"  情感诊断: {agent.wave_state.get_tension_level():.4f}")
    print(f"  情感效价: {agent.wave_state.get_emotion_valence():.4f}")
    print(f"  决策范数: {agent.wave_state.meta.norm if agent.wave_state.meta else 0:.4f}")
    
    # 决策
    action = agent.decide_action()
    print(f"  行动: {action}")
    
    # 状态
    summary = agent.to_dict()
    print(f"  状态: phase={summary['phase']:.3f}, freq={summary['natural_freq']:.3f}")
    
    print("  [PASS] Agent测试通过\n")
    return True


def test_synchronization():
    """测试Kuramoto同步"""
    print("=" * 50)
    print("测试: Kuramoto 同步")
    print("=" * 50)
    
    n_agents = 100
    phases = np.random.uniform(0, 2 * np.pi, n_agents)
    frequencies = np.ones(n_agents)  # 相同频率才能同步
    
    # 经典Kuramoto
    kuramoto = KuramotoModel(n_agents, coupling_strength=5.0)  # 强耦合
    result = kuramoto.sync(phases, frequencies=frequencies, n_steps=500)
    
    print(f"  初始序参量: {kuramoto.order_parameter(phases):.4f}")
    print(f"  同步序参量: {result.order_parameter:.4f}")
    print(f"  相位锁定值: {result.phase_locking_value:.4f}")
    
    assert result.order_parameter > 0.8, f"同步序参量应 > 0.8, 实际 {result.order_parameter}"
    
    # 分层同步
    sync_cfg = type('obj', (object,), {'n_agents': n_agents, 'cluster_size': 20, 'coupling_strength': 1.0})()
    dist_sync = DistributedKuramotoSynchronizer(sync_cfg)
    result2 = dist_sync.sync(phases)
    print(f"  分布式同步序参量: {result2.order_parameter:.4f}")
    
    print("  [PASS] 同步测试通过\n")
    return True


def test_emergence():
    """测试情感涌现"""
    print("=" * 50)
    print("测试: 情感涌现引擎")
    print("=" * 50)
    
    from wave_domain.agent.wave_state import AgentWaveState
    
    n_agents = 50
    agents = []
    for i in range(n_agents):
        ws = AgentWaveState()
        ws.emotion = ComplexWaveTensor.random((8,), device="cpu")
        ws.phase = np.random.uniform(0, 2 * np.pi)
        agents.append(ws)
    
    emergence_cfg = type('obj', (object,), {
        'n_agents': n_agents,
        'emotion_dim': 8,
        'propagation_steps': 3,
        'propagation_coupling': 0.1,
        'resonance_steps': 3,
        'collective_memory': True,
        'creative_emergence': True,
        'social_structure': True,
        'cultural_transmission': True,
        'polarization_threshold': 0.5,
    })()
    
    engine = EmotionEmergenceEngine(emergence_cfg)
    result = engine.step(agents)
    
    print(f"  涌现强度: {result['emergence_strength']:.4f}")
    print(f"  共鸣强度: {result['resonance_result']['resonance_strength']:.4f}")
    print(f"  极化程度: {result['polarization']['polarization_degree']:.4f}")
    print(f"  行为模式: {result['emergence_state']['behavior_mode']}")
    print(f"  趋势: {result['emergence_state']['trend']}")
    
    metrics = engine.get_metrics()
    print(f"  指标: {metrics}")
    
    print("  [PASS] 涌现测试通过\n")
    return True


def test_physical_world():
    """测试物理世界引擎"""
    print("=" * 50)
    print("测试: 物理世界引擎")
    print("=" * 50)
    
    world_cfg = WorldConfig(
        string_length=1.0,
        string_tension=1.0,
        n_modes=32,
        enable_tda=True,
        dt=0.01
    )
    
    engine = PhysicalWorldEngine(world_cfg)
    
    # 初始状态
    state = engine.get_world_state()
    print(f"  初始时间: {state['time']:.4f}")
    print(f"  环境波函数范数: {state['env_wavefunction_norm']:.4f}")
    print(f"  环境波函数熵: {state['env_wavefunction_entropy']:.4f}")
    
    # 演化
    for _ in range(10):
        engine.evolve(0.01)
    
    state = engine.get_world_state()
    print(f"  演化后时间: {state['time']:.4f}")
    print(f"  TDA特征: {state['tda_features']['n_components']} 组件, {state['tda_features']['n_cycles']} 环")
    
    # Agent感知
    agent_pos = np.array([0.5])
    agent_wave = ComplexWaveTensor.random((128,))
    perceived = engine.perceive(agent_pos, agent_wave)
    print(f"  感知波函数: {perceived}")
    
    # Agent行动
    action = ComplexWaveTensor.random((256,))
    result = engine.apply_action(0, action)
    print(f"  行动结果: perturbation_norm={result['perturbation_norm']:.4f}")
    
    print("  [PASS] 物理世界测试通过\n")
    return True


def test_full_system():
    """测试完整系统 (小规模)"""
    print("=" * 50)
    print("测试: 完整系统 (10 Agent, 20步)")
    print("=" * 50)
    
    from wave_domain.system import WaveDomainSystem
    
    cfg = WaveDomainConfig()
    cfg.n_agents = 10
    cfg.n_pcu = 100
    cfg.device = "cpu"
    cfg.world_dt = 0.01
    cfg.world.n_modes = 16
    cfg.sync.cluster_size = 10
    cfg.sync.n_agents = 10
    cfg.emergence.n_agents = 10
    cfg.emergence.emotion_dim = 8
    cfg.agent.elnn_config.input_dim = 128
    cfg.agent.elnn_config.emotion_dim = 8
    cfg.agent.cognition_config.hidden_dim = 32
    cfg.agent.cognition_config.output_dim = 16
    cfg.agent.meta_config.hidden_dim = 16
    cfg.agent.meta_config.output_dim = 8
    
    system = WaveDomainSystem(cfg)
    
    # 运行20步
    result = system.run_simulation(n_steps=20, verbose=True)
    
    print(f"\n  结果:")
    print(f"    总耗时: {result.total_time:.2f}s")
    print(f"    平均每步: {result.total_time / result.n_steps * 1000:.1f}ms")
    print(f"    涌现指标: {result.emergence_metrics}")
    print(f"    同步序参量: {result.sync_metrics.get('order_parameter', 0):.4f}")
    
    summary = system.get_global_summary()
    print(f"    全局摘要: {summary['monitor_summary']}")
    
    print("  [PASS] 完整系统测试通过\n")
    return True


def main():
    """运行所有测试"""
    print("\n" + "=" * 70)
    print("  WeaveSummer 全域波域Agent系统 - 集成测试")
    print("=" * 70 + "\n")
    
    tests = [
        ("复波张量", test_wave_tensor),
        ("Agent三层认知", test_agent),
        ("Kuramoto同步", test_synchronization),
        ("情感涌现", test_emergence),
        ("物理世界引擎", test_physical_world),
        ("完整系统", test_full_system),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_fn in tests:
        try:
            if test_fn():
                passed += 1
            else:
                failed += 1
                print(f"  [FAIL] {name} 测试失败")
        except Exception as e:
            failed += 1
            print(f"  [ERROR] {name} 测试异常: {e}")
            import traceback
            traceback.print_exc()
    
    print("=" * 70)
    print(f"  测试结果: {passed} 通过, {failed} 失败")
    print("=" * 70)
    
    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
