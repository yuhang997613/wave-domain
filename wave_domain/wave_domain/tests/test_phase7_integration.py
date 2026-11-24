"""
Phase 7: 全局集成测试

覆盖:
1. PapercraneWaveBridge 纸鹤↔Agent双向映射
2. 纸鹤协同协议 → RTL通信全链路
3. 纠缠网络 ↔ 波域纠缠管理器
4. 故障检测与恢复
5. 端到端全模块联调 (Papercrane + WaveDomain + RTL)
"""

import torch
import numpy as np
import pytest
import time

from wave_domain.comm.papercrane_bridge import PapercraneWaveBridge, PapercraneWaveState
from wave_domain.comm.neurocognitive_bridge import NeurocognitiveWaveBridge, NeurocognitiveConfig
from wave_domain.comm.thousand_crane_bridge import ThousandCraneWaveDomainBridge, GlobalSystemState
from wave_domain.comm.qtx_simulator import ConfigMode
from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.agent.wave_state import AgentWaveState


# ═══════════════════════════════════════════════════════
# 1. PapercraneWaveBridge 基础测试
# ═══════════════════════════════════════════════════════

def test_bridge_registration():
    """测试纸鹤注册"""
    bridge = PapercraneWaveBridge(n_crane=10, n_channels=8)
    
    # 注册纸鹤
    state = bridge.register_crane(0, x=0, y=0)
    assert state.crane_id == 0
    assert state.x == 0
    assert state.y == 0
    assert state.status == "idle"
    
    # 注册多个
    for i in range(1, 5):
        bridge.register_crane(i, x=i, y=0)
    
    assert len(bridge.crane_agents) == 5
    
    # 注销
    assert bridge.unregister_crane(0) == True
    assert len(bridge.crane_agents) == 4
    assert bridge.unregister_crane(99) == False


def test_bridge_entanglement():
    """测试纸鹤纠缠网络"""
    bridge = PapercraneWaveBridge(n_crane=4, n_channels=4)
    
    bridge.register_crane(0, 0, 0)
    bridge.register_crane(1, 1, 0)
    bridge.register_crane(2, 2, 0)
    
    # 创建纠缠对
    assert bridge.create_entanglement(0, 1) == True
    assert bridge.create_entanglement(1, 2) == True
    
    # 验证双向
    assert 1 in bridge.crane_agents[0].entangled_peers
    assert 0 in bridge.crane_agents[1].entangled_peers
    assert 2 in bridge.crane_agents[1].entangled_peers
    assert 1 in bridge.crane_agents[2].entangled_peers
    
    # 无效ID
    assert bridge.create_entanglement(0, 99) == False


def test_bridge_to_crane_node():
    """测试CraneNode转换"""
    bridge = PapercraneWaveBridge(n_crane=2)
    bridge.register_crane(42, x=5, y=3, capabilities=[0, 1, 2])
    
    state = bridge.crane_agents[42]
    node = state.to_crane_node()
    
    assert node['crane_id'] == 42
    assert node['x'] == 5
    assert node['y'] == 3
    assert node['status'] == "idle"


# ═══════════════════════════════════════════════════════
# 2. 纸鹤协同协议测试
# ═══════════════════════════════════════════════════════

def test_coop_message_sync():
    """测试SYNC协同协议 (opcode=0)"""
    bridge = PapercraneWaveBridge(n_crane=4, n_channels=4)
    bridge.register_crane(0, 0, 0)
    bridge.register_crane(1, 1, 0)
    
    result = bridge.process_coop_message(0, 1, 0)  # SYNC
    
    assert 'comm' in result
    assert 'handler' in result
    assert result['handler']['status'] == 'synced'
    assert bridge.total_messages == 1


def test_coop_message_heartbeat():
    """测试HEARTBEAT协同协议 (opcode=3)"""
    bridge = PapercraneWaveBridge(n_crane=4)
    bridge.register_crane(0, 0, 0)
    bridge.register_crane(1, 1, 0)
    
    result = bridge.process_coop_message(0, 1, 3)  # HEARTBEAT
    
    assert result['handler']['status'] == 'alive'
    assert bridge.crane_agents[0].status == "idle"


def test_coop_message_failover():
    """测试FAILOVER协同协议 (opcode=4)"""
    bridge = PapercraneWaveBridge(n_crane=4)
    bridge.register_crane(0, 0, 0)
    bridge.register_crane(1, 1, 0)
    
    result = bridge.process_coop_message(0, 1, 4)  # FAILOVER
    
    assert result['handler']['status'] == 'failover'
    assert bridge.crane_agents[0].status == "failed"
    assert bridge.total_failovers == 1


def test_coop_message_migrate():
    """测试MIGRATE协同协议 (opcode=2)"""
    bridge = PapercraneWaveBridge(n_crane=4)
    bridge.register_crane(0, 0, 0)
    bridge.register_crane(1, 1, 0)
    
    result = bridge.process_coop_message(0, 1, 2, payload={'task': 'compute'})
    
    assert result['handler']['status'] == 'migrated'
    assert result['comm']['quality'] >= 0.0


def test_broadcast_sync():
    """测试群体同步广播"""
    bridge = PapercraneWaveBridge(n_crane=6, n_channels=4)
    
    for i in range(5):
        bridge.register_crane(i, i, 0)
    
    # 从crane 0广播到所有其他
    results = bridge.broadcast_sync(0)
    
    # 应该发送给4个接收者
    assert len(results) == 4
    for receiver_id, result in results.items():
        assert 'comm' in result
        assert 'handler' in result


# ═══════════════════════════════════════════════════════
# 3. 故障检测与恢复测试
# ═══════════════════════════════════════════════════════

def test_failure_detection():
    """测试故障检测"""
    bridge = PapercraneWaveBridge(n_crane=4)
    
    for i in range(4):
        bridge.register_crane(i, i, 0)
    
    # 手动设置旧时间戳模拟超时
    import time
    old_time = time.time() - 60  # 60秒前
    for state in bridge.crane_agents.values():
        state.last_comm_time = old_time
    
    # 检测故障
    failed = bridge.detect_failures(timeout=30.0)
    assert len(failed) == 4


def test_mixed_status():
    """测试混合状态场景"""
    bridge = PapercraneWaveBridge(n_crane=4, n_channels=4)
    
    for i in range(4):
        bridge.register_crane(i, i, 0)
    
    # 发送一些消息
    bridge.process_coop_message(0, 1, 0)
    bridge.process_coop_message(0, 2, 3)
    
    # 标记一个为故障
    bridge.crane_agents[3].status = "failed"
    
    stats = bridge.get_statistics()
    assert stats['n_registered'] == 4
    assert stats['n_active'] == 3
    assert stats['n_failed'] == 1
    assert stats['total_messages'] == 2


# ═══════════════════════════════════════════════════════
# 4. 大规模测试
# ═══════════════════════════════════════════════════════

def test_large_scale_registration():
    """测试大规模纸鹤注册"""
    bridge = PapercraneWaveBridge(n_crane=100, n_channels=16)
    
    for i in range(50):
        x = i // 10
        y = i % 10
        bridge.register_crane(i, x, y)
    
    assert len(bridge.crane_agents) == 50
    
    # 创建纠缠网络
    for i in range(0, 49, 2):
        bridge.create_entanglement(i, i + 1)
    
    # 发送消息
    for i in range(0, 10):
        bridge.process_coop_message(i, i + 1, 0)
    
    stats = bridge.get_statistics()
    assert stats['n_registered'] == 50
    assert stats['total_messages'] == 10


def test_config_modes():
    """测试不同配置模式"""
    for mode in ConfigMode:
        bridge = PapercraneWaveBridge(
            n_crane=4, n_channels=4,
            config_mode=mode
        )
        bridge.register_crane(0, 0, 0)
        bridge.register_crane(1, 1, 0)
        
        result = bridge.process_coop_message(0, 1, 0)
        assert result['comm']['quality'] >= 0.0


# ═══════════════════════════════════════════════════════
# 5. 全模块端到端测试
# ═══════════════════════════════════════════════════════

def test_full_pipeline_crane_to_agent():
    """测试完整纸鹤→Agent→通信链路"""
    bridge = PapercraneWaveBridge(n_crane=4, n_channels=8)
    
    # 注册
    for i in range(4):
        bridge.register_crane(i, i, 0)
    
    # 创建纠缠
    bridge.create_entanglement(0, 1)
    bridge.create_entanglement(2, 3)
    
    # 发送协同消息
    bridge.process_coop_message(0, 1, 0)  # SYNC
    bridge.process_coop_message(2, 3, 1)  # SHARE
    
    # 验证
    stats = bridge.get_statistics()
    assert stats['total_messages'] == 2
    assert stats['n_active'] == 4
    
    # RTL通信统计
    rtl_stats = stats['rtl_comm']
    assert 'qtx_controller' in rtl_stats
    assert 'protocol_stacks' in rtl_stats


def test_full_pipeline_broadcast_and_recover():
    """测试广播+故障恢复"""
    bridge = PapercraneWaveBridge(n_crane=8, n_channels=8)
    
    # 注册
    for i in range(8):
        bridge.register_crane(i, i // 4, i % 4)
    
    # 创建纠缠网络
    for i in range(0, 7, 2):
        bridge.create_entanglement(i, i + 1)
    
    # 广播同步 (这会更新0→1,2,3,4,5,6,7的comm_time)
    results = bridge.broadcast_sync(0)
    assert len(results) == 7
    
    # 标记3和5为故障
    bridge.crane_agents[3].status = "failed"
    bridge.crane_agents[5].status = "failed"
    
    # 设置其他节点为旧时间戳 (模拟超时)
    import time
    old_time = time.time() - 60
    for cid in [1, 2, 4, 6, 7]:
        bridge.crane_agents[cid].last_comm_time = old_time
    
    # 检测故障 (已标记为failed的不会重复检测)
    failed = bridge.detect_failures(timeout=30.0)
    assert len(failed) >= 3  # 至少3个超时
    
    # 故障切换
    bridge.process_coop_message(3, 4, 4)  # FAILOVER
    
    stats = bridge.get_statistics()
    assert stats['n_failed'] >= 1
    assert stats['total_failovers'] >= 1


def test_full_pipeline_wave_interference():
    """测试波干涉计算在桥接中的应用"""
    bridge = PapercraneWaveBridge(n_crane=4)
    
    for i in range(4):
        bridge.register_crane(i, i, 0)
    
    # 获取所有Agent的波消息
    waves = []
    for state in bridge.crane_agents.values():
        waves.append(state.to_wave_message())
    
    # 干涉计算
    combined = bridge.rtl_comm.compute_via_interference(waves)
    assert combined is not None
    assert combined.shape[0] > 0


# ═══════════════════════════════════════════════════════
# 6. Neurocognitive 桥接测试
# ═══════════════════════════════════════════════════════

def test_neurocognitive_multimodal_to_wave():
    """测试多模态→波函数融合"""
    bridge = NeurocognitiveWaveBridge(
        NeurocognitiveConfig(n_agents=10, modality_dim=128)
    )
    
    # 3模态输入
    modalities = [
        torch.randn(128),  # 听觉
        torch.randn(128),  # 视觉
        torch.randn(64),   # 语义 (较小维度)
    ]
    
    wave = bridge.multimodal_to_wave(modalities)
    assert wave is not None
    assert wave.shape[0] == 128


def test_neurocognitive_sync():
    """测试Kuramoto同步"""
    bridge = NeurocognitiveWaveBridge(
        NeurocognitiveConfig(n_agents=50, coupling_strength=5.0)
    )
    
    phases = np.random.uniform(0, 2 * np.pi, 50)
    result = bridge.sync_step(phases)
    
    assert 'order_parameter' in result
    assert result['order_parameter'] > 0.0


def test_neurocognitive_emotion_coupling():
    """测试情感耦合"""
    bridge = NeurocognitiveWaveBridge(
        NeurocognitiveConfig(n_agents=20, emotion_dim=8)
    )
    
    emotions = [torch.randn(8) for _ in range(20)]
    result = bridge.emotion_coupling_step(emotions)
    
    assert 'emergence_strength' in result
    assert 'collective_emotion' in result


def test_neurocognitive_metacognitive_monitor():
    """测试元认知监控"""
    from wave_domain.agent.wave_agent import WaveAgent
    from wave_domain.core.config import WaveDomainConfig
    
    bridge = NeurocognitiveWaveBridge(
        NeurocognitiveConfig(n_agents=10)
    )
    
    cfg = WaveDomainConfig()
    cfg.agent.elnn_config.input_dim = 128
    cfg.agent.elnn_config.emotion_dim = 8
    cfg.agent.cognition_config.hidden_dim = 32
    cfg.agent.cognition_config.output_dim = 16
    cfg.agent.meta_config.hidden_dim = 16
    cfg.agent.meta_config.output_dim = 8
    
    agent = WaveAgent(agent_id=0, cfg=cfg.agent, device='cpu')
    
    metrics = bridge.metacognitive_monitor(agent)
    
    assert 'certainty' in metrics
    assert 'confidence' in metrics
    assert 'uncertainty' in metrics
    assert 'understanding_quality' in metrics


def test_neurocognitive_full_cognitive_step():
    """测试完整认知同步一步"""
    from wave_domain.agent.wave_agent import WaveAgent
    from wave_domain.core.config import WaveDomainConfig
    
    cfg = WaveDomainConfig()
    cfg.agent.elnn_config.input_dim = 128
    cfg.agent.elnn_config.emotion_dim = 8
    cfg.agent.cognition_config.hidden_dim = 32
    cfg.agent.cognition_config.output_dim = 16
    cfg.agent.meta_config.hidden_dim = 16
    cfg.agent.meta_config.output_dim = 8
    
    # 创建5个Agent
    agents = []
    for i in range(5):
        agent = WaveAgent(agent_id=i, cfg=cfg.agent, device='cpu')
        agents.append(agent)
    
    bridge = NeurocognitiveWaveBridge(
        NeurocognitiveConfig(n_agents=5, modality_dim=128, emotion_dim=8)
    )
    
    result = bridge.full_cognitive_step(agents)
    
    assert 'sync' in result
    assert 'emergence' in result
    assert 'agent_metrics' in result
    assert result['order_parameter'] > 0.0


def test_neurocognitive_statistics():
    """测试桥接统计"""
    bridge = NeurocognitiveWaveBridge(
        NeurocognitiveConfig(n_agents=10)
    )
    
    stats = bridge.get_statistics()
    
    assert 'n_sync_steps' in stats
    assert 'n_emergence_steps' in stats
    assert 'nc_integrator_available' in stats
    assert 'emotional_coupling_available' in stats


def test_neurocognitive_multi_step():
    """测试多步认知同步"""
    from wave_domain.agent.wave_agent import WaveAgent
    from wave_domain.core.config import WaveDomainConfig
    
    cfg = WaveDomainConfig()
    cfg.agent.elnn_config.input_dim = 128
    cfg.agent.elnn_config.emotion_dim = 8
    cfg.agent.cognition_config.hidden_dim = 32
    cfg.agent.cognition_config.output_dim = 16
    cfg.agent.meta_config.hidden_dim = 16
    cfg.agent.meta_config.output_dim = 8
    
    agents = []
    for i in range(10):
        agent = WaveAgent(agent_id=i, cfg=cfg.agent, device='cpu')
        agents.append(agent)
    
    bridge = NeurocognitiveWaveBridge(
        NeurocognitiveConfig(n_agents=10, modality_dim=128, emotion_dim=8,
                            coupling_strength=10.0)
    )
    
    # 运行5步
    order_params = []
    for _ in range(5):
        result = bridge.full_cognitive_step(agents)
        order_params.append(result['order_parameter'])
    
    # 序参量应该逐渐增大 (同步性提高)
    assert len(order_params) == 5
    assert all(op > 0.0 for op in order_params)


# ═══════════════════════════════════════════════════════
# 7. ThousandCrane ↔ WaveDomainSystem 全局整合测试
# ═══════════════════════════════════════════════════════

def test_thousand_crane_bridge_registration():
    """测试千纸鹤全局桥接注册"""
    bridge = ThousandCraneWaveDomainBridge(n_crane=20, n_channels=4)
    
    for i in range(10):
        assert bridge.register_crane(i, x=i//5, y=i%5) == True
    
    state = bridge.get_global_state()
    assert state.n_cranes == 10
    assert state.n_agents == 10


def test_thousand_crane_bridge_entanglement():
    """测试千纸鹤纠缠同步"""
    bridge = ThousandCraneWaveDomainBridge(n_crane=20, n_channels=4)
    
    for i in range(8):
        bridge.register_crane(i, i//4, i%4)
    
    # 创建纠缠
    assert bridge.create_entanglement(0, 1, "group_A") == True
    assert bridge.create_entanglement(2, 3, "group_A") == True
    
    stats = bridge.crane_coordinator.get_stats()
    assert stats['n_groups'] == 1
    assert stats['entangled'] >= 2


def test_thousand_crane_bridge_global_sync():
    """测试全局同步"""
    bridge = ThousandCraneWaveDomainBridge(n_crane=10, n_channels=4)
    
    for i in range(5):
        bridge.register_crane(i, i//3, i%3)
    
    result = bridge.run_global_sync()
    
    assert 'crane_sync' in result
    assert 'cognitive' in result
    assert 'order_parameter' in result


def test_thousand_crane_bridge_heartbeat_and_failover():
    """测试心跳检测+故障恢复"""
    bridge = ThousandCraneWaveDomainBridge(n_crane=10, n_channels=4, hb_timeout=5.0)
    
    for i in range(8):
        bridge.register_crane(i, i//4, i%4)
    
    # 模拟运行一步
    bridge.run_global_sync()
    
    # 设置旧的心跳时间戳模拟超时
    old_time = time.time() - 60  # 60秒前
    for cid in [3, 5]:
        if cid in bridge.crane_coordinator._cranes:
            bridge.crane_coordinator._cranes[cid].last_heartbeat = old_time
    
    # 心跳检测
    dead = bridge.run_heartbeat_check()
    assert 3 in dead or 5 in dead
    
    # 故障切换
    result = bridge.run_failover(3)
    assert 'failover_to' in result


def test_thousand_crane_bridge_auto_balance():
    """测试自动负载均衡"""
    bridge = ThousandCraneWaveDomainBridge(n_crane=10, n_channels=4)
    
    for i in range(8):
        bridge.register_crane(i, i//4, i%4)
    
    # 运行同步建立序参量
    bridge.run_global_sync()
    
    # 手动设置负载差异
    for cid, node in bridge.crane_coordinator._cranes.items():
        if cid % 2 == 0:
            node.load = 0.9  # 过载
        else:
            node.load = 0.1  # 低载
    
    # 自动平衡
    migrations = bridge.run_auto_balance(threshold=0.3)
    assert isinstance(migrations, list)


def test_thousand_crane_bridge_full_pipeline():
    """测试完整全局整合流水线"""
    bridge = ThousandCraneWaveDomainBridge(n_crane=20, n_channels=8)
    
    # 注册
    for i in range(12):
        bridge.register_crane(i, i//6, i%6)
    
    # 纠缠网络
    for i in range(0, 11, 2):
        bridge.create_entanglement(i, i+1, f"group_{i//2}")
    
    # 运行3步
    order_params = []
    emergence_strengths = []
    for _ in range(3):
        result = bridge.run_global_sync()
        order_params.append(result['order_parameter'])
        emergence_strengths.append(result['emergence_strength'])
    
    assert len(order_params) == 3
    assert all(op >= 0.0 for op in order_params)


def test_thousand_crane_bridge_statistics():
    """测试全局统计"""
    bridge = ThousandCraneWaveDomainBridge(n_crane=10, n_channels=4)
    
    for i in range(6):
        bridge.register_crane(i, i//3, i%3)
    
    bridge.run_global_sync()
    bridge.run_global_sync()
    
    stats = bridge.get_statistics()
    
    assert 'global_state' in stats
    assert 'paper_bridge' in stats
    assert 'neuro_bridge' in stats
    assert 'crane_coordinator' in stats
    assert 'history' in stats
    assert stats['history']['n_sync_steps'] == 2


def test_thousand_crane_bridge_message():
    """测试纸鹤消息发送"""
    bridge = ThousandCraneWaveDomainBridge(n_crane=10, n_channels=4)
    
    bridge.register_crane(0, 0, 0)
    bridge.register_crane(1, 1, 0)
    
    result = bridge.send_crane_message(0, 1, 0)  # SYNC
    
    assert 'comm' in result
    assert 'handler' in result
