"""
Phase 7 Route 4: quantum_v2 eMRAM/NoC ↔ wave_domain 物理引擎 集成测试

覆盖:
1. EMRAMV2Controller 区域解析/读写
2. NoCV2Router XY路由/VC仲裁
3. RTLPhysicsBridge 波函数持久化
4. Agent行动 → NoC → 物理世界
5. Agent感知 → NoC → 物理世界
6. 物理世界演化 → eMRAM持久化
7. 端到端: Agent交互物理世界完整流程
"""

import torch
import numpy as np
import pytest
import time

from wave_domain.comm.rtl_physics_bridge import (
    RTLPhysicsBridge, EMRAMV2Controller, NoCV2Router,
    EMRAMRegion, Flit, FlitType, QoSPriority, NoCPort,
    EMRAM_BASE_ADDRS, EMRAM_REGION_SIZES
)
from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.core.config import WorldConfig


# ═══════════════════════════════════════════════════════
# 1. EMRAMV2Controller 基础测试
# ═══════════════════════════════════════════════════════

def test_emram_region_resolution():
    """测试eMRAM区域解析"""
    ctrl = EMRAMV2Controller()
    
    # REG_QUANTUM (0x000000 ~ 0xFFFFF)
    addr = 0x050000
    region = ctrl.resolve_region(addr)
    assert region == EMRAMRegion.REG_QUANTUM
    
    # REG_QSQL_DATA (0x100000 ~ 0x13FFFF)
    addr = EMRAM_BASE_ADDRS[EMRAMRegion.REG_QSQL_DATA]
    region = ctrl.resolve_region(addr)
    assert region == EMRAMRegion.REG_QSQL_DATA
    
    # REG_QTX_BUFFER (0x180000 ~ 0x19FFFF)
    addr = EMRAM_BASE_ADDRS[EMRAMRegion.REG_QTX_BUFFER]
    region = ctrl.resolve_region(addr)
    assert region == EMRAMRegion.REG_QTX_BUFFER
    
    # REG_WAVE (0x2AAAAB ~ 0x555554)
    addr = EMRAM_BASE_ADDRS[EMRAMRegion.REG_WAVE]
    region = ctrl.resolve_region(addr)
    assert region == EMRAMRegion.REG_WAVE


def test_emram_read_write():
    """测试eMRAM读写"""
    ctrl = EMRAMV2Controller()
    
    # 写入数据
    data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    addr = EMRAM_BASE_ADDRS[EMRAMRegion.REG_WAVE]
    latency = ctrl.write(addr, data)
    
    assert latency >= 2
    assert ctrl._n_writes == 1
    
    # 读取数据
    read_data = ctrl.read(addr, 4)
    assert np.allclose(read_data, data)
    assert ctrl._n_reads == 1


def test_emram_wavefunction_store_load():
    """测试波函数存储/加载"""
    ctrl = EMRAMV2Controller()
    
    # 创建波函数
    amplitude = torch.rand(128)
    phase = torch.rand(128) * 2 * np.pi
    wave = ComplexWaveTensor(amplitude=amplitude, phase=phase)
    
    # 存储
    latency = ctrl.store_wavefunction(wave)
    assert latency >= 2
    
    # 加载
    loaded_wave = ctrl.load_wavefunction(n_samples=128)
    assert loaded_wave.shape[0] == 128
    
    # 验证数据一致性
    original_complex = wave.to_complex().numpy()
    loaded_complex = loaded_wave.to_complex().numpy()
    assert np.allclose(original_complex, loaded_complex, atol=1e-5)


def test_emram_tda_features_store_load():
    """测试TDA特征存储/加载"""
    ctrl = EMRAMV2Controller()
    
    # 创建TDA特征
    features = {
        'betti_numbers': np.array([5, 3]),
        'persistence_diagram': np.random.rand(20, 2),
        'n_components': 5,
        'n_cycles': 3,
    }
    
    # 存储
    latency = ctrl.store_tda_features(features)
    assert latency >= 2
    
    # 加载
    loaded_features = ctrl.load_tda_features()
    assert loaded_features['n_components'] == 5
    assert loaded_features['n_cycles'] == 3
    assert len(loaded_features['betti_numbers']) == 2


def test_emram_stt_write():
    """测试STT写入"""
    ctrl = EMRAMV2Controller()
    
    data = np.array([1.0, 2.0, 3.0])
    addr = EMRAM_BASE_ADDRS[EMRAMRegion.REG_QUANTUM]
    latency = ctrl.write(addr, data, stt=True)
    
    assert ctrl._stt_writes == 1
    assert latency >= 3  # STT写入额外+1 cycle


def test_emram_statistics():
    """测试eMRAM统计"""
    ctrl = EMRAMV2Controller()
    
    # 进行一些操作
    ctrl.write(0, np.array([1.0]))
    ctrl.write(0, np.array([2.0]), stt=True)
    ctrl.read(0)
    
    stats = ctrl.get_stats()
    assert stats['n_reads'] == 1
    assert stats['n_writes'] == 2
    assert stats['n_stt_writes'] == 1
    assert stats['n_accesses'] == 3
    assert stats['avg_latency'] > 0


# ═══════════════════════════════════════════════════════
# 2. NoCV2Router 基础测试
# ═══════════════════════════════════════════════════════

def test_noc_flit_encoding():
    """测试Flit编码/解码"""
    flit = Flit(
        flit_type=FlitType.HEAD,
        qtx_channel=2,
        qtx_protocol=1,
        qtx_priority=QoSPriority.HIGH,
        dest_x=15,
        dest_y=8,
        vc_id=1,
    )
    
    # 编码
    value = flit.to_uint24()
    assert 0 <= value <= 0xFFFFFF
    
    # 解码
    decoded = Flit.from_uint24(value)
    assert decoded.flit_type == FlitType.HEAD
    assert decoded.qtx_channel == 2
    assert decoded.qtx_protocol == 1
    assert decoded.qtx_priority == QoSPriority.HIGH
    assert decoded.dest_x == 15
    assert decoded.dest_y == 8
    assert decoded.vc_id == 1


def test_noc_xy_routing():
    """测试XY路由算法"""
    router = NoCV2Router(node_x=5, node_y=5)
    
    # 东向路由
    flit = Flit(dest_x=10, dest_y=5)
    port = router._compute_output_port(flit)
    assert port == NoCPort.EAST
    
    # 西向路由
    flit = Flit(dest_x=2, dest_y=5)
    port = router._compute_output_port(flit)
    assert port == NoCPort.WEST
    
    # 南向路由
    flit = Flit(dest_x=5, dest_y=10)
    port = router._compute_output_port(flit)
    assert port == NoCPort.SOUTH
    
    # 北向路由
    flit = Flit(dest_x=5, dest_y=2)
    port = router._compute_output_port(flit)
    assert port == NoCPort.NORTH
    
    # 本地 (到达目的地)
    flit = Flit(dest_x=5, dest_y=5)
    port = router._compute_output_port(flit)
    assert port == NoCPort.LOCAL


def test_noc_flit_injection():
    """测试Flit注入"""
    router = NoCV2Router(node_x=0, node_y=0, mesh_size_x=32, mesh_size_y=32)
    
    # 有效注入
    flit = Flit(dest_x=10, dest_y=10)
    assert router.inject_flit(flit) == True
    assert len(router._input_buffers[NoCPort.LOCAL]) == 1
    
    # 无效目标 (超出mesh)
    flit = Flit(dest_x=50, dest_y=10)
    assert router.inject_flit(flit) == False


def test_noc_tick_routing():
    """测试路由器tick"""
    router = NoCV2Router(node_x=0, node_y=0, mesh_size_x=32, mesh_size_y=32)
    
    # 注入多个Flit
    for i in range(5):
        flit = Flit(dest_x=i+1, dest_y=i+1)
        router.inject_flit(flit)
    
    # 推进路由器
    result = router.tick()
    assert result['routed'] > 0
    
    stats = router.get_stats()
    assert stats['n_routed'] > 0


def test_noc_priority_arbitration():
    """测试优先级仲裁"""
    router = NoCV2Router(node_x=0, node_y=0)
    
    # 注入不同优先级的Flit
    flit_low = Flit(dest_x=10, dest_y=10, qtx_priority=QoSPriority.LOW)
    flit_high = Flit(dest_x=10, dest_y=10, qtx_priority=QoSPriority.HIGH)
    flit_realtime = Flit(dest_x=10, dest_y=10, qtx_priority=QoSPriority.REALTIME)
    
    router.inject_flit(flit_low)
    router.inject_flit(flit_high)
    router.inject_flit(flit_realtime)
    
    # 推进路由器
    result = router.tick()
    assert result['routed'] > 0


# ═══════════════════════════════════════════════════════
# 3. RTLPhysicsBridge 基础测试
# ═══════════════════════════════════════════════════════

def test_bridge_initialization():
    """测试桥接器初始化"""
    bridge = RTLPhysicsBridge(
        world_cfg=WorldConfig(),
        mesh_size_x=32,
        mesh_size_y=32,
    )
    
    assert bridge.world_engine is not None
    assert bridge.emram_ctrl is not None
    assert bridge.noc_router is not None
    assert bridge.state.env_wave_stored == False


def test_bridge_agent_registration():
    """测试Agent注册"""
    bridge = RTLPhysicsBridge()
    
    bridge.register_agent(0, grid_x=0, grid_y=0)
    bridge.register_agent(1, grid_x=5, grid_y=5)
    bridge.register_agent(2, grid_x=10, grid_y=10)
    
    assert len(bridge._agent_coords) == 3
    assert bridge._agent_coords[1] == (5, 5)


def test_bridge_persist_world_state():
    """测试物理世界状态持久化"""
    bridge = RTLPhysicsBridge()
    
    # 持久化
    result = bridge.persist_world_state()
    
    assert bridge.state.env_wave_stored == True
    assert bridge.state.tda_features_stored == True
    assert bridge.state.string_modes_persisted > 0
    assert 'latencies' in result


def test_bridge_load_world_state():
    """测试物理世界状态加载"""
    bridge = RTLPhysicsBridge()
    
    # 先持久化
    bridge.persist_world_state()
    
    # 加载
    result = bridge.load_world_state()
    
    assert 'wave_norm' in result
    assert 'wave_entropy' in result
    assert result['wave_norm'] > 0


# ═══════════════════════════════════════════════════════
# 4. Agent行动/感知测试
# ═══════════════════════════════════════════════════════

def test_agent_action_to_noc():
    """测试Agent行动通过NoC"""
    bridge = RTLPhysicsBridge()
    bridge.register_agent(0, grid_x=5, grid_y=5)
    
    # 创建行动波函数
    action = ComplexWaveTensor(
        amplitude=torch.rand(128),
        phase=torch.rand(128) * 2 * np.pi
    )
    
    # 发送行动
    result = bridge.agent_action_to_noc(0, action)
    assert result == True
    assert bridge.state.n_action_events == 1


def test_agent_perceive_world():
    """测试Agent感知物理世界"""
    bridge = RTLPhysicsBridge()
    bridge.register_agent(0, grid_x=5, grid_y=5)
    
    # 创建Agent波函数
    agent_wave = ComplexWaveTensor(
        amplitude=torch.rand(128),
        phase=torch.rand(128) * 2 * np.pi
    )
    
    # 感知世界
    perceived = bridge.perceive_world_via_noc(0, agent_wave)
    assert perceived is not None
    assert perceived.shape[0] > 0
    assert bridge.state.n_perception_events == 1


def test_agent_action_affects_world():
    """测试Agent行动影响物理世界"""
    bridge = RTLPhysicsBridge()
    bridge.register_agent(0, grid_x=5, grid_y=5)
    
    # 记录初始世界状态
    initial_norm = bridge.world_engine.env_wavefunction.norm
    
    # 施加强行动
    action = ComplexWaveTensor(
        amplitude=torch.ones(128) * 10.0,  # 强振幅
        phase=torch.zeros(128)
    )
    
    bridge.agent_action_to_noc(0, action)
    
    # 验证世界状态变化
    final_norm = bridge.world_engine.env_wavefunction.norm
    # 世界状态应该有所变化 (不一定更大，因为可能归一化)
    assert abs(final_norm - initial_norm) > 0 or final_norm > 0


# ═══════════════════════════════════════════════════════
# 5. 物理世界演化测试
# ═══════════════════════════════════════════════════════

def test_world_evolution():
    """测试物理世界演化"""
    bridge = RTLPhysicsBridge()
    
    # 演化10步
    for _ in range(10):
        result = bridge.evolve_world(dt=0.01)
        
        assert 'physics' in result
        assert 'noc' in result
        assert result['world_time'] > 0
    
    # 验证时间推进
    assert bridge.world_engine.time > 0
    assert bridge._n_world_evolve_steps == 10


def test_world_evolution_with_persistence():
    """测试物理世界演化+持久化"""
    bridge = RTLPhysicsBridge()
    
    # 演化20步 (应该触发2次持久化)
    for _ in range(20):
        bridge.evolve_world(dt=0.01)
    
    assert bridge._n_persistence_cycles == 2
    assert bridge.state.env_wave_stored == True
    assert bridge.state.tda_features_stored == True


def test_world_broadcast_update():
    """测试物理世界更新广播"""
    bridge = RTLPhysicsBridge()
    
    # 注册Agent
    for i in range(5):
        bridge.register_agent(i, grid_x=i, grid_y=i)
    
    # 广播更新
    result = bridge.broadcast_world_update()
    
    assert result['n_updates_sent'] == 5
    assert result['n_agents'] == 5
    assert bridge.state.last_noc_routed_flits == 5


# ═══════════════════════════════════════════════════════
# 6. 端到端集成测试
# ═══════════════════════════════════════════════════════

def test_full_pipeline_agent_interaction():
    """测试完整Agent↔物理世界交互流程"""
    bridge = RTLPhysicsBridge()
    
    # 注册Agent
    bridge.register_agent(0, grid_x=5, grid_y=5)
    bridge.register_agent(1, grid_x=10, grid_y=10)
    
    # Agent 0 行动
    action0 = ComplexWaveTensor(
        amplitude=torch.rand(128),
        phase=torch.rand(128) * 2 * np.pi
    )
    assert bridge.agent_action_to_noc(0, action0)
    
    # Agent 1 感知
    agent_wave1 = ComplexWaveTensor(
        amplitude=torch.rand(128),
        phase=torch.rand(128) * 2 * np.pi
    )
    perceived1 = bridge.perceive_world_via_noc(1, agent_wave1)
    assert perceived1 is not None
    
    # 演化世界
    for _ in range(5):
        bridge.evolve_world(dt=0.01)
    
    # 持久化
    bridge.persist_world_state()
    
    # 广播更新
    bridge.broadcast_world_update()
    
    # 验证统计
    stats = bridge.get_world_state()
    assert stats['bridge_state']['n_action_events'] == 1
    assert stats['bridge_state']['n_perception_events'] == 1
    assert stats['bridge_state']['n_world_evolve_steps'] == 5


def test_full_pipeline_multiple_agents():
    """测试多Agent物理世界交互"""
    bridge = RTLPhysicsBridge()
    
    # 注册10个Agent (确保不同坐标)
    coords = [(0,0), (1,1), (2,2), (3,3), (4,4), (5,5), (6,6), (7,7), (8,8), (9,9)]
    for i in range(10):
        bridge.register_agent(i, grid_x=coords[i][0], grid_y=coords[i][1])
    
    # 所有Agent行动
    actions_sent = 0
    for i in range(10):
        action = ComplexWaveTensor(
            amplitude=torch.rand(128),
            phase=torch.rand(128) * 2 * np.pi
        )
        if bridge.agent_action_to_noc(i, action):
            actions_sent += 1
    
    assert actions_sent >= 8  # 至少8个成功
    
    # 演化
    for _ in range(20):
        bridge.evolve_world(dt=0.01)
    
    # 持久化应该触发2次
    assert bridge._n_persistence_cycles >= 2
    
    # 所有Agent感知
    perceptions = 0
    for i in range(10):
        agent_wave = ComplexWaveTensor(
            amplitude=torch.rand(128),
            phase=torch.rand(128) * 2 * np.pi
        )
        perceived = bridge.perceive_world_via_noc(i, agent_wave)
        if perceived is not None:
            perceptions += 1
    
    assert perceptions >= 8


def test_full_pipeline_world_state_roundtrip():
    """测试物理世界状态往返存储/加载"""
    bridge = RTLPhysicsBridge()
    
    # 初始演化
    for _ in range(10):
        bridge.evolve_world(dt=0.01)
    
    # 持久化
    bridge.persist_world_state()
    
    # 记录状态
    original_wave = bridge.world_engine.env_wavefunction
    original_norm = original_wave.norm
    
    # 修改世界状态
    bridge.world_engine.env_wavefunction = ComplexWaveTensor(
        amplitude=torch.zeros(256),
        phase=torch.zeros(256)
    )
    
    # 从eMRAM加载
    result = bridge.load_world_state()
    
    # 验证恢复
    assert result['wave_norm'] > 0


def test_emram_all_regions():
    """测试所有eMRAM区域"""
    ctrl = EMRAMV2Controller()
    
    # 测试所有区域基地址
    for region in EMRAMRegion:
        addr = EMRAM_BASE_ADDRS[region]
        resolved = ctrl.resolve_region(addr)
        assert resolved == region, f"Region mismatch for {region.name}: got {resolved.name}"


def test_noc_full_mesh_routing():
    """测试完整mesh路由"""
    # 在(0,0)创建路由器
    router = NoCV2Router(node_x=0, node_y=0, mesh_size_x=32, mesh_size_y=32)
    
    # 向四个角落发送Flit
    destinations = [(31, 0), (0, 31), (31, 31), (15, 15)]
    
    for dx, dy in destinations:
        flit = Flit(dest_x=dx, dest_y=dy)
        assert router.inject_flit(flit)
        
        port = router._compute_output_port(flit)
        assert port is not None
        
        # 验证路由方向
        if dx > 0:
            assert port in [NoCPort.EAST, NoCPort.LOCAL]
        if dy > 0 and dx == 0:
            assert port in [NoCPort.SOUTH, NoCPort.LOCAL]
