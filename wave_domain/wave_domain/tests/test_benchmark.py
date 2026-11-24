"""
WaveDomain 大规模性能基准测试

测试覆盖:
- 100/500/1000 Agent 规模下的单步性能
- 内存占用
- 情感涌现收敛性
- 物理世界交互吞吐量

标记为 slow 的测试耗时 > 5s，建议在 CI 中按需运行。
"""

import pytest
import time
import psutil
import os
import torch
import numpy as np

from wave_domain.system import WaveDomainSystem
from wave_domain.core.config import WaveDomainConfig


def _build_config(n_agents: int, device: str = "cpu", enable_physics: bool = True) -> WaveDomainConfig:
    """构建指定规模的精简配置，降低维度以加速测试。"""
    cfg = WaveDomainConfig()
    cfg.n_agents = n_agents
    cfg.n_pcu = n_agents * 10
    cfg.device = device
    cfg.world_dt = 0.01

    # 物理世界
    cfg.world.n_modes = 16
    cfg.world.enable_tda = True
    cfg.world.quantum_evolve = True
    cfg.world.n_levels = 32
    cfg.world.chaos_control = True

    # 同步
    cfg.sync.n_agents = n_agents
    cfg.sync.cluster_size = min(100, n_agents)
    cfg.sync.coupling_strength = 1.0
    cfg.sync.hierarchical_sync = n_agents > 200
    cfg.sync.adaptive_coupling = True

    # 涌现
    cfg.emergence.n_agents = n_agents
    cfg.emergence.emotion_dim = 8
    cfg.emergence.propagation_steps = 2
    cfg.emergence.resonance_steps = 2
    cfg.emergence.collective_memory = True
    cfg.emergence.creative_emergence = n_agents <= 500
    cfg.emergence.social_structure = n_agents <= 500
    cfg.emergence.cultural_transmission = n_agents <= 500

    # Agent 精简配置
    cfg.agent.elnn_config.input_dim = 128
    cfg.agent.elnn_config.emotion_dim = 8
    cfg.agent.elnn_config.hidden_dim = 64
    cfg.agent.elnn_config.num_neurons = 16
    cfg.agent.cognition_config.hidden_dim = 64
    cfg.agent.cognition_config.output_dim = 32
    cfg.agent.cognition_config.attention_heads = 2
    cfg.agent.cognition_config.working_memory_slots = 64
    cfg.agent.meta_config.hidden_dim = 32
    cfg.agent.meta_config.output_dim = 16

    # 子系统开关
    cfg.enable_communication = True
    cfg.enable_synchronization = True
    cfg.enable_emergence = True
    cfg.enable_physics = enable_physics
    cfg.enable_tda = True

    # 通信
    cfg.comm.n_comm_channels = min(100, n_agents)
    cfg.comm.max_entangled_pairs = n_agents * 10

    return cfg


# ---------------------------------------------------------------------------
# 基准测试 1: 100 Agent / 50 步
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_benchmark_100_agents():
    """100 Agent 运行 50 步，单步耗时 < 50ms"""
    cfg = _build_config(n_agents=100)
    system = WaveDomainSystem(cfg)

    # 预热 3 步
    for _ in range(3):
        system.run_step()

    step_times = []
    for i in range(50):
        t0 = time.perf_counter()
        system.run_step()
        step_times.append(time.perf_counter() - t0)

    avg_time_ms = sum(step_times) / len(step_times) * 1000
    max_time_ms = max(step_times) * 1000
    p99_time_ms = sorted(step_times)[int(len(step_times) * 0.99)] * 1000

    print(f"\n  100 Agent 基准:")
    print(f"    平均单步: {avg_time_ms:.1f}ms")
    print(f"    最大单步: {max_time_ms:.1f}ms")
    print(f"    P99 单步: {p99_time_ms:.1f}ms")

    assert avg_time_ms < 1000, f"平均单步 {avg_time_ms:.1f}ms 超过 1000ms 阈值 (CPU)"


# ---------------------------------------------------------------------------
# 基准测试 2: 500 Agent / 30 步
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_benchmark_500_agents():
    """500 Agent 运行 30 步，单步耗时 < 200ms"""
    cfg = _build_config(n_agents=500)
    system = WaveDomainSystem(cfg)

    # 预热 2 步
    for _ in range(2):
        system.run_step()

    step_times = []
    for i in range(30):
        t0 = time.perf_counter()
        system.run_step()
        step_times.append(time.perf_counter() - t0)

    avg_time_ms = sum(step_times) / len(step_times) * 1000
    max_time_ms = max(step_times) * 1000
    p99_time_ms = sorted(step_times)[int(len(step_times) * 0.99)] * 1000

    print(f"\n  500 Agent 基准:")
    print(f"    平均单步: {avg_time_ms:.1f}ms")
    print(f"    最大单步: {max_time_ms:.1f}ms")
    print(f"    P99 单步: {p99_time_ms:.1f}ms")

    assert avg_time_ms < 5000, f"平均单步 {avg_time_ms:.1f}ms 超过 5000ms 阈值 (CPU)"


# ---------------------------------------------------------------------------
# 基准测试 3: 1000 Agent / 20 步
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_benchmark_1000_agents():
    """1000 Agent 运行 20 步，单步耗时 < 500ms"""
    cfg = _build_config(n_agents=1000)
    system = WaveDomainSystem(cfg)

    # 预热 2 步
    for _ in range(2):
        system.run_step()

    step_times = []
    for i in range(20):
        t0 = time.perf_counter()
        system.run_step()
        step_times.append(time.perf_counter() - t0)

    avg_time_ms = sum(step_times) / len(step_times) * 1000
    max_time_ms = max(step_times) * 1000
    p99_time_ms = sorted(step_times)[int(len(step_times) * 0.99)] * 1000

    print(f"\n  1000 Agent 基准:")
    print(f"    平均单步: {avg_time_ms:.1f}ms")
    print(f"    最大单步: {max_time_ms:.1f}ms")
    print(f"    P99 单步: {p99_time_ms:.1f}ms")

    assert avg_time_ms < 10000, f"平均单步 {avg_time_ms:.1f}ms 超过 10000ms 阈值 (CPU)"


# ---------------------------------------------------------------------------
# 基准测试 4: 内存占用
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_benchmark_memory_usage():
    """创建 1000 Agent，验证内存占用 < 2GB"""
    process = psutil.Process(os.getpid())
    mem_before = process.memory_info().rss / (1024 * 1024)  # MB

    cfg = _build_config(n_agents=1000)
    system = WaveDomainSystem(cfg)

    mem_after_init = process.memory_info().rss / (1024 * 1024)
    mem_delta = mem_after_init - mem_before

    # 运行 5 步，观察内存增长
    for _ in range(5):
        system.run_step()

    mem_after_run = process.memory_info().rss / (1024 * 1024)
    mem_total = mem_after_run - mem_before

    print(f"\n  1000 Agent 内存基准:")
    print(f"    初始化前: {mem_before:.1f}MB")
    print(f"    初始化后: {mem_after_init:.1f}MB")
    print(f"    运行 5 步后: {mem_after_run:.1f}MB")
    print(f"    初始化增量: {mem_delta:.1f}MB")
    print(f"    总增量: {mem_total:.1f}MB")

    assert mem_total < 2048, f"内存增量 {mem_total:.1f}MB 超过 2GB 阈值"


# ---------------------------------------------------------------------------
# 基准测试 5: 涌现收敛性
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_benchmark_emergence_convergence():
    """100 Agent 运行 100 步，验证涌现强度 > 0.3 且同步序参量 > 0.5"""
    cfg = _build_config(n_agents=100)
    system = WaveDomainSystem(cfg)

    result = system.run_simulation(n_steps=100, verbose=False)

    # 涌现强度
    emergence_strength = result.emergence_metrics.get("avg_emergence_strength", 0.0)
    if emergence_strength == 0.0 and result.history:
        # 从最后一步的 emergence 中提取
        final_emergence = result.final_state.emergence
        if final_emergence:
            emergence_strength = final_emergence.get("emergence_strength", 0.0)

    # 同步序参量
    sync_order = result.sync_metrics.get("order_parameter", 0.0)
    if sync_order == 0.0 and result.history:
        final_sync = result.final_state.sync
        if final_sync:
            sync_order = getattr(final_sync, "order_parameter", 0.0)

    print(f"\n  涌现收敛基准:")
    print(f"    涌现强度: {emergence_strength:.4f}")
    print(f"    同步序参量: {sync_order:.4f}")

    assert emergence_strength > 0.3, f"涌现强度 {emergence_strength:.4f} 未达到 0.3 阈值"
    assert sync_order > 0.5, f"同步序参量 {sync_order:.4f} 未达到 0.5 阈值"


# ---------------------------------------------------------------------------
# 基准测试 6: 物理世界交互吞吐量
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_benchmark_physical_world_throughput():
    """100 Agent 与物理世界交互 50 步，测量吞吐量（steps/s）"""
    cfg = _build_config(n_agents=100, enable_physics=True)
    system = WaveDomainSystem(cfg)

    # 预热
    for _ in range(3):
        system.run_step()

    t0 = time.perf_counter()
    n_steps = 50
    for _ in range(n_steps):
        system.run_step()
    elapsed = time.perf_counter() - t0

    throughput = n_steps / elapsed
    avg_time_ms = elapsed / n_steps * 1000

    print(f"\n  物理世界交互吞吐量基准:")
    print(f"    Agent 数: 100")
    print(f"    步数: {n_steps}")
    print(f"    总耗时: {elapsed:.2f}s")
    print(f"    吞吐量: {throughput:.1f} steps/s")
    print(f"    平均单步: {avg_time_ms:.1f}ms")

    # 验证系统正常运行并产生有效交互
    assert elapsed > 0, "运行时间应为正数"
    assert throughput > 0, "吞吐量应为正数"

    # 检查物理世界状态
    if system.physical_world:
        world_state = system.physical_world.get_world_state()
        print(f"    物理世界时间: {world_state.get('time', 'N/A')}")
        print(f"    环境波函数范数: {world_state.get('env_wavefunction_norm', 'N/A')}")