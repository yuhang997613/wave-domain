"""
10K Agent 大规模部署验证测试

测试覆盖:
- test_sparse_memory: 稀疏张量操作验证
- test_paged_loading: 10K Agent 分页内存验证
- test_memory_budget_10k: 10K Agent 内存预算 < 8GB
- test_distributed_cluster: 4节点集群 × 2500 Agent 验证
- test_10k_agent_throughput: 10K Agent 吞吐量 > 10 agents/s
"""

import pytest
import time
import psutil
import os
import torch
import numpy as np
import struct

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.pcu.pcu_executor import PCUBatchExecutor
from wave_domain.pcu.shared_batch_nn import SharedBatchNN, AgentState
from wave_domain.core.config import AgentConfig, WaveDomainConfig
from wave_domain.pcu.sparse_memory import (
    SparseTensor,
    PagedMemory,
    SparseMemoryPool,
    PAGE_SIZE,
)
from wave_domain.pcu.distributed_cluster import (
    PCUNode,
    PCUNodeConfig,
    DistributedCluster,
    LoadBalancer,
    ClusterSync,
    run_parallel_cluster,
)


# ═══════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════

def _get_process_memory_mb() -> float:
    """获取当前进程内存使用量（MB）"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def _make_agent_states(n: int) -> list:
    """创建 n 个 AgentState"""
    return [
        AgentState(
            agent_id=i,
            phase=np.random.uniform(0, 2 * np.pi),
            natural_freq=np.random.normal(1.0, 0.1),
        )
        for i in range(n)
    ]


def _make_wave_tensor(shape, device="cpu"):
    """创建随机复波张量"""
    return ComplexWaveTensor.random(shape, device=device)


# ═══════════════════════════════════════════════════════
# Test: SparseTensor
# ═══════════════════════════════════════════════════════

class TestSparseMemory:
    """稀疏张量操作测试"""

    def test_sparse_tensor_creation(self):
        """测试稀疏张量创建"""
        print("\n[test_sparse_tensor_creation]")

        # 从稠密张量创建
        dense = torch.tensor([
            [1.0, 0.0, 2.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 4.0],
        ])
        sparse = SparseTensor.from_dense(dense, threshold=0.0)
        assert sparse.nnz == 4, f"Expected 4 nonzeros, got {sparse.nnz}"
        assert sparse.shape == (3, 3)
        print(f"  nnz={sparse.nnz}, density={sparse.density:.4f}")

        # 转回稠密
        recovered = sparse.to_dense()
        assert torch.allclose(dense, recovered), "Dense recovery failed"
        print(f"  dense recovery: OK")

        print(f"  PASSED")

    def test_sparse_tensor_pack_unpack(self):
        """测试稀疏张量打包/解包"""
        print("\n[test_sparse_tensor_pack_unpack]")

        dense = torch.randn(100, 128)
        # 50% 稀疏性
        mask = torch.rand(100, 128) > 0.5
        dense = dense * mask

        sparse = SparseTensor.from_dense(dense, threshold=1e-6)
        print(f"  original: shape={sparse.shape}, nnz={sparse.nnz}")

        # 打包
        packed = sparse.pack()
        print(f"  packed size: {len(packed)} bytes")

        # 解包
        unpacked = SparseTensor.unpack(packed)
        print(f"  unpacked: shape={unpacked.shape}, nnz={unpacked.nnz}")

        assert sparse.nnz == unpacked.nnz, "nnz mismatch after pack/unpack"
        assert sparse.shape == unpacked.shape, "shape mismatch after pack/unpack"

        # 恢复稠密并比较
        original_dense = sparse.to_dense()
        unpacked_dense = unpacked.to_dense()
        assert torch.allclose(original_dense, unpacked_dense, atol=1e-5), \
            "values mismatch after pack/unpack"

        print(f"  PASSED")

    def test_sparse_wave_tensor(self):
        """测试从 ComplexWaveTensor 创建稀疏张量"""
        print("\n[test_sparse_wave_tensor]")

        wave = ComplexWaveTensor.random((32, 64), device="cpu")
        sparse = SparseTensor.from_wave_tensor(wave, threshold=0.01)
        print(f"  wave shape={wave.shape}, sparse nnz={sparse.nnz}, density={sparse.density:.6f}")

        # 恢复
        recovered = sparse.to_wave_tensor()
        assert recovered.shape == wave.shape, "shape mismatch"
        print(f"  recovered shape={recovered.shape}")

        print(f"  PASSED")


# ═══════════════════════════════════════════════════════
# Test: PagedMemory
# ═══════════════════════════════════════════════════════

class TestPagedMemory:
    """分页内存测试"""

    def test_paged_loading(self):
        """测试 10K Agent 分页加载"""
        print("\n[test_paged_loading]")

        N_AGENTS = 10000
        STATE_DIM = 128

        paged_mem = PagedMemory(
            total_agents=N_AGENTS,
            agent_state_dim=STATE_DIM,
            max_pages=64,
            device="cpu",
        )

        print(f"  total_agents={N_AGENTS}, state_dim={STATE_DIM}")
        print(f"  agents_per_page={paged_mem.agents_per_page}")
        print(f"  total_pages={paged_mem.total_pages}")

        # 写入一些 Agent 状态
        write_ids = list(range(0, 1000))
        write_states = torch.randn(1000, STATE_DIM)
        write_phases = torch.rand(1000) * 2 * np.pi
        write_freqs = torch.ones(1000) * 1.0

        t0 = time.perf_counter()
        paged_mem.write(write_ids, write_states, write_phases, write_freqs)
        write_time = time.perf_counter() - t0
        print(f"  write 1000 agents: {write_time*1000:.2f} ms")

        # 读取
        read_ids = list(range(0, 600))
        t0 = time.perf_counter()
        result = paged_mem.read(read_ids)
        read_time = time.perf_counter() - t0
        print(f"  read 600 agents: {read_time*1000:.2f} ms")

        assert result['states'].shape == (600, STATE_DIM)
        assert result['phases'].shape == (600,)
        assert result['freqs'].shape == (600,)

        # 验证前几个
        assert torch.allclose(result['states'][:5], write_states[:5], atol=1e-5), \
            "state values mismatch"

        stats = paged_mem.get_stats()
        print(f"  page_hits={stats['page_hits']}, page_faults={stats['page_faults']}")
        print(f"  hit_rate={stats['hit_rate']:.4f}")
        print(f"  evictions={stats['evictions']}")

        print(f"  PASSED")

    def test_paged_memory_lru_eviction(self):
        """测试 LRU 淘汰"""
        print("\n[test_paged_memory_lru_eviction]")

        N_AGENTS = 5000
        STATE_DIM = 64
        MAX_PAGES = 8  # 小页面缓存，强制淘汰

        paged_mem = PagedMemory(
            total_agents=N_AGENTS,
            agent_state_dim=STATE_DIM,
            max_pages=MAX_PAGES,
            device="cpu",
        )

        print(f"  agents_per_page={paged_mem.agents_per_page}, max_pages={MAX_PAGES}")

        # 顺序访问大量不同页，触发 LRU 淘汰
        for page_id in range(0, min(20, paged_mem.total_pages)):
            start = page_id * paged_mem.agents_per_page
            end = min(start + 5, N_AGENTS)
            ids = list(range(start, end))
            paged_mem.read(ids)

        stats = paged_mem.get_stats()
        print(f"  page_faults={stats['page_faults']}, evictions={stats['evictions']}")
        print(f"  cached_pages={stats['cached_pages']}")

        assert stats['evictions'] > 0, "Expected evictions with small max_pages"
        assert stats['cached_pages'] <= MAX_PAGES, "Cache should not exceed max_pages"

        print(f"  PASSED")


# ═══════════════════════════════════════════════════════
# Test: Memory Budget
# ═══════════════════════════════════════════════════════

class TestMemoryBudget:
    """内存预算测试"""

    def test_memory_pool_usage(self):
        """测试稀疏内存池使用"""
        print("\n[test_memory_pool_usage]")

        pool = SparseMemoryPool(pool_size=64 * 1024 * 1024, device="cpu")

        # 分配多个 wave tensor
        waves = []
        for _ in range(100):
            wave = pool.acquire_wave((32, 128))
            waves.append(wave)

        stats = pool.get_stats()
        print(f"  pool_size={stats['pool_size_mb']:.1f} MB")
        print(f"  current_usage={stats['current_usage_mb']:.1f} MB")
        print(f"  peak_usage={stats['peak_usage_mb']:.1f} MB")
        print(f"  utilization={stats['utilization']:.4f}")

        assert stats['current_usage_mb'] > 0, "Pool should have usage"
        assert stats['peak_usage_mb'] <= stats['pool_size_mb'], "Peak usage exceeds pool size"

        # 重置
        pool.reset()
        stats2 = pool.get_stats()
        assert stats2['current_usage_mb'] == 0.0, "Reset should clear usage"

        print(f"  PASSED")

    def test_memory_budget_10k(self):
        """验证 10K Agent 内存使用 < 8GB"""
        print("\n[test_memory_budget_10k]")

        N_AGENTS = 10000
        STATE_DIM = 128
        BYTES_PER_FLOAT32 = 4

        # 每个 Agent 的内存开销估算
        agent_state_bytes = STATE_DIM * BYTES_PER_FLOAT32  # 状态向量
        agent_phase_bytes = 1 * BYTES_PER_FLOAT32          # 相位
        agent_freq_bytes = 1 * BYTES_PER_FLOAT32           # 频率
        agent_overhead_bytes = 256                          # Python 对象开销

        total_per_agent = agent_state_bytes + agent_phase_bytes + agent_freq_bytes + agent_overhead_bytes
        total_estimated_mb = (total_per_agent * N_AGENTS) / (1024 * 1024)

        print(f"  Per-agent memory: {total_per_agent} bytes")
        print(f"  Total estimated: {total_estimated_mb:.1f} MB")

        # 使用 PagedMemory 的实际内存
        mem_before = _get_process_memory_mb()

        paged_mem = PagedMemory(
            total_agents=N_AGENTS,
            agent_state_dim=STATE_DIM,
            max_pages=64,
            device="cpu",
        )

        # 写入全部 10K Agent 状态
        all_ids = list(range(N_AGENTS))
        all_states = torch.randn(N_AGENTS, STATE_DIM)
        all_phases = torch.rand(N_AGENTS) * 2 * np.pi
        all_freqs = torch.ones(N_AGENTS)

        paged_mem.write(all_ids, all_states, all_phases, all_freqs)

        mem_after = _get_process_memory_mb()
        mem_used = mem_after - mem_before

        print(f"  Memory before: {mem_before:.1f} MB")
        print(f"  Memory after:  {mem_after:.1f} MB")
        print(f"  Memory used:   {mem_used:.1f} MB")

        assert mem_used < 8 * 1024, f"Memory usage {mem_used:.1f} MB exceeds 8GB budget"

        # 验证读取
        result = paged_mem.read(list(range(100)))
        assert result['states'].shape == (100, STATE_DIM)
        print(f"  Read verification: OK")

        # 内存预算合理性检查
        active_memory_mb = (
            paged_mem.max_pages * paged_mem.agents_per_page * STATE_DIM * BYTES_PER_FLOAT32
        ) / (1024 * 1024)
        print(f"  Active page memory (cached): ~{active_memory_mb:.1f} MB")

        print(f"  PASSED")


# ═══════════════════════════════════════════════════════
# Test: Distributed Cluster
# ═══════════════════════════════════════════════════════

class TestDistributedCluster:
    """分布式集群测试"""

    def test_cluster_creation(self):
        """测试集群创建"""
        print("\n[test_cluster_creation]")

        cluster = DistributedCluster(
            n_nodes=4,
            n_pcu_per_node=16,
            device="cpu",
        )

        assert cluster.n_nodes == 4
        assert len(cluster.nodes) == 4
        for node in cluster.nodes:
            assert node.config.n_pcu == 16

        stats = cluster.get_cluster_stats()
        print(f"  n_nodes={stats['n_nodes']}")
        print(f"  total_pcu={stats['total_pcu']}")
        print(f"  total_cu={stats['total_cu']}")

        print(f"  PASSED")

    def test_agent_distribution(self):
        """测试 Agent 分配到各节点"""
        print("\n[test_agent_distribution]")

        cluster = DistributedCluster(
            n_nodes=4,
            n_pcu_per_node=16,
            device="cpu",
        )

        total_agents = 1000
        cluster.initialize_agents(total_agents=total_agents, agent_state_dim=128)

        agent_counts = [node.get_agent_count() for node in cluster.nodes]
        total = sum(agent_counts)
        print(f"  Agent distribution: {agent_counts}")
        print(f"  Total agents: {total}")

        assert total == total_agents, f"Expected {total_agents} agents, got {total}"
        assert all(c > 0 for c in agent_counts), "Each node should have agents"

        print(f"  PASSED")

    def test_distributed_cluster(self):
        """测试 4节点集群 × 2500 Agent"""
        print("\n[test_distributed_cluster]")

        cluster = DistributedCluster(
            n_nodes=4,
            n_pcu_per_node=32,
            device="cpu",
        )

        total_agents = 10000  # 10K total
        cluster.initialize_agents(total_agents=total_agents, agent_state_dim=128)

        agent_counts = [node.get_agent_count() for node in cluster.nodes]
        total = sum(agent_counts)
        print(f"  Agent distribution: {agent_counts}")
        print(f"  Total agents: {total}")
        assert total == total_agents

        # 每个节点大约 2500 agents
        for i, count in enumerate(agent_counts):
            assert abs(count - 2500) <= 10, \
                f"Node {i} has {count} agents, expected ~2500"

        # 测试 scatter/gather
        data = torch.randn(total_agents, 128)
        chunks = cluster.scatter(data)
        print(f"  Scatter chunks: {[c.shape[0] for c in chunks]}")

        gathered = cluster.gather(chunks)
        assert gathered.shape == data.shape
        assert torch.allclose(gathered, data), "Gather should recover original data"

        # 测试 reduce
        reduced = cluster.reduce(chunks, op="sum")
        assert reduced.shape == chunks[0].shape, f"Reduce shape {reduced.shape} != chunk shape {chunks[0].shape}"
        print(f"  Reduce sum shape: {reduced.shape}")

        # 测试负载均衡
        balancer_stats = cluster.balancer.get_stats()
        print(f"  Balancer: {balancer_stats}")

        # 测试集群统计
        stats = cluster.get_cluster_stats()
        print(f"  total_pcu={stats['total_pcu']}")
        print(f"  total_cu={stats['total_cu']}")

        print(f"  PASSED")

    def test_load_balancer(self):
        """测试负载均衡器"""
        print("\n[test_load_balancer]")

        # 创建节点
        nodes = []
        for i in range(4):
            config = PCUNodeConfig(
                node_id=i,
                n_pcu=16,
                n_cu_per_pcu=4,
                device="cpu",
            )
            nodes.append(PCUNode(config))

        # 初始化内存
        for node in nodes:
            node.initialize_memory(total_agents=1000, agent_state_dim=128, max_pages=16)

        # 注册不同数量的 Agent 模拟不均衡
        agent_counts = [300, 200, 100, 400]
        agent_id = 0
        for i, node in enumerate(nodes):
            for j in range(agent_counts[i]):
                state = AgentState(agent_id=agent_id, phase=0.0, natural_freq=1.0)
                node.register_agent(agent_id, state)
                agent_id += 1

        balancer = LoadBalancer(nodes, strategy="least_loaded")
        stats_before = balancer.get_stats()
        print(f"  Before balance: {stats_before['node_loads']}")

        # 分配新 Agent（使用 least_loaded）
        assignments = balancer.schedule(100)
        print(f"  New assignments (100 agents): first 10 nodes = {assignments[:10]}")

        # 执行负载均衡
        migrated = balancer.balance(threshold_ratio=0.2)
        print(f"  Migrated agents: {migrated}")

        stats_after = balancer.get_stats()
        print(f"  After balance: {stats_after['node_loads']}")

        print(f"  PASSED")

    def test_cluster_sync(self):
        """测试 Ring-allreduce 同步"""
        print("\n[test_cluster_sync]")

        nodes = []
        for i in range(4):
            config = PCUNodeConfig(node_id=i, n_pcu=4, device="cpu")
            nodes.append(PCUNode(config))

        sync = ClusterSync(nodes)

        # 每个节点有不同的梯度
        gradients = [
            torch.tensor([1.0, 2.0, 3.0, 4.0]),
            torch.tensor([5.0, 6.0, 7.0, 8.0]),
            torch.tensor([9.0, 10.0, 11.0, 12.0]),
            torch.tensor([13.0, 14.0, 15.0, 16.0]),
        ]

        synced = sync.allreduce_simple(gradients)

        # 平均值应为 [7.0, 8.0, 9.0, 10.0]
        expected = torch.tensor([7.0, 8.0, 9.0, 10.0])
        for s in synced:
            assert torch.allclose(s, expected, atol=1e-5), \
                f"Sync failed: {s} != {expected}"

        stats = sync.get_stats()
        print(f"  sync_count={stats['sync_count']}")
        print(f"  avg_sync_time_ms={stats['avg_sync_time_ms']:.2f}")

        print(f"  PASSED")


# ═══════════════════════════════════════════════════════
# Test: 10K Agent Throughput
# ═══════════════════════════════════════════════════════

class Test10KThroughput:
    """10K Agent 吞吐量测试"""

    def test_10k_agent_throughput(self):
        """验证 10K Agent 吞吐量 > 10 agents/s"""
        print("\n[test_10k_agent_throughput]")

        N_AGENTS = 10000
        STATE_DIM = 128
        BATCH_SIZE = 256

        print(f"  Creating {N_AGENTS} agents...")

        # 创建 Agent 状态
        agent_states = _make_agent_states(N_AGENTS)

        # 创建感知输入
        perceptions = torch.randn(N_AGENTS, STATE_DIM)

        # 创建 SharedBatchNN 用于批量推理
        cfg = AgentConfig()
        cfg.elnn_config.input_dim = STATE_DIM
        cfg.elnn_config.emotion_dim = 8
        cfg.elnn_config.hidden_dim = 64
        cfg.elnn_config.num_neurons = 16
        cfg.cognition_config.hidden_dim = 128
        cfg.cognition_config.output_dim = 64
        cfg.cognition_config.attention_heads = 2
        cfg.cognition_config.working_memory_slots = 64
        cfg.meta_config.hidden_dim = 64
        cfg.meta_config.output_dim = 32

        shared_nn = SharedBatchNN(cfg, device="cpu")

        # 创建 PCU 执行器并设置 shared_nn
        pcu = PCUBatchExecutor(
            n_pcu=64,
            n_cu_per_pcu=4,
            device="cpu",
        )
        pcu.set_shared_nn(shared_nn)

        print(f"  pcu: {pcu.n_pcu} PCUs, {pcu.total_cu} total CUs")

        # 预热
        print(f"  Warming up...")
        warmup_states = agent_states[:BATCH_SIZE]
        warmup_perceptions = perceptions[:BATCH_SIZE]
        pcu.batch_cognitive_step([], warmup_perceptions, warmup_states)

        # 执行基准测试
        N_STEPS = 5
        print(f"  Running {N_STEPS} steps of {N_AGENTS} agents...")

        step_times = []
        for step in range(N_STEPS):
            t0 = time.perf_counter()

            for i in range(0, N_AGENTS, BATCH_SIZE):
                batch_end = min(i + BATCH_SIZE, N_AGENTS)
                batch_states = agent_states[i:batch_end]
                batch_perceptions = perceptions[i:batch_end]
                pcu.batch_cognitive_step([], batch_perceptions, batch_states)

            elapsed = time.perf_counter() - t0
            step_times.append(elapsed)

        avg_step_time = np.mean(step_times)
        throughput = N_AGENTS / avg_step_time if avg_step_time > 0 else 0

        print(f"  Step times: {[f'{t:.2f}s' for t in step_times]}")
        print(f"  Avg step time: {avg_step_time:.2f}s")
        print(f"  Throughput: {throughput:.1f} agents/s")

        pcu_stats = pcu.get_throughput()
        print(f"  PCU throughput: {pcu_stats['ops_per_second']:.1f} ops/s")
        print(f"  PCU avg batch time: {pcu_stats['avg_batch_time_ms']:.2f} ms")

        assert throughput > 10, \
            f"Throughput {throughput:.1f} agents/s < 10 agents/s threshold"

        print(f"  PASSED")

    def test_10k_agent_paged_throughput(self):
        """测试 10K Agent 分页内存吞吐量"""
        print("\n[test_10k_agent_paged_throughput]")

        N_AGENTS = 10000
        STATE_DIM = 128

        paged_mem = PagedMemory(
            total_agents=N_AGENTS,
            agent_state_dim=STATE_DIM,
            max_pages=128,
            device="cpu",
        )

        # 写入测试
        print(f"  Writing {N_AGENTS} agent states...")
        t0 = time.perf_counter()
        all_ids = list(range(N_AGENTS))
        all_states = torch.randn(N_AGENTS, STATE_DIM)
        all_phases = torch.rand(N_AGENTS) * 2 * np.pi
        all_freqs = torch.ones(N_AGENTS)
        paged_mem.write(all_ids, all_states, all_phases, all_freqs)
        write_time = time.perf_counter() - t0
        write_throughput = N_AGENTS / write_time if write_time > 0 else 0
        print(f"  Write time: {write_time:.2f}s, throughput: {write_throughput:.0f} agents/s")

        # 读取测试
        print(f"  Reading {N_AGENTS} agent states...")
        t0 = time.perf_counter()
        paged_mem.read(all_ids)
        read_time = time.perf_counter() - t0
        read_throughput = N_AGENTS / read_time if read_time > 0 else 0
        print(f"  Read time: {read_time:.2f}s, throughput: {read_throughput:.0f} agents/s")

        stats = paged_mem.get_stats()
        print(f"  Page stats: hits={stats['page_hits']}, faults={stats['page_faults']}")

        assert write_throughput > 100, f"Write throughput too low: {write_throughput:.0f}"
        assert read_throughput > 100, f"Read throughput too low: {read_throughput:.0f}"

        print(f"  PASSED")


# ═══════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])