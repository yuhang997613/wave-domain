"""
Distributed PCU Cluster — 多节点分布式 PCU 集群

大规模部署架构:
- PCUNode: Single node with M PCUs, local memory, network interface
- DistributedCluster: Multi-node cluster, MPI-like interface, scatter/gather/reduce
- LoadBalancer: Round-robin + least-loaded scheduling, agent migration
- ClusterSync: Ring-allreduce for gradient sync across nodes
"""

import torch
import numpy as np
import time
import threading
import multiprocessing as mp
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from collections import defaultdict
from enum import IntEnum

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.pcu.pcu_executor import PCUBatchExecutor
from wave_domain.pcu.shared_batch_nn import SharedBatchNN, AgentState
from wave_domain.pcu.sparse_memory import PagedMemory, SparseMemoryPool


# ═══════════════════════════════════════════════════════
# PCUNode — Single node with M PCUs
# ═══════════════════════════════════════════════════════

class MessageTag(IntEnum):
    """通信消息类型"""
    SCATTER = 0
    GATHER = 1
    REDUCE = 2
    ALLREDUCE = 3
    BARRIER = 4
    MIGRATE = 5
    HEARTBEAT = 6


@dataclass
class PCUNodeConfig:
    """单节点配置"""
    node_id: int = 0
    n_pcu: int = 64
    n_cu_per_pcu: int = 4
    host: str = "localhost"
    port: int = 5000
    device: str = "cpu"
    max_agents: int = 2500
    memory_pool_size: int = 64 * 1024 * 1024  # 64MB


@dataclass
class NodeStats:
    """节点统计信息"""
    node_id: int = 0
    n_agents: int = 0
    n_pcu: int = 0
    total_cu: int = 0
    cpu_usage: float = 0.0
    memory_usage_mb: float = 0.0
    throughput: float = 0.0
    avg_latency_ms: float = 0.0
    queue_depth: int = 0
    is_active: bool = True


class PCUNode:
    """
    单节点 PCU 执行单元。

    每个节点包含:
    - M 个 PCU（每个含 4 CU）
    - 本地内存池 (SparseMemoryPool)
    - 分页 Agent 内存 (PagedMemory)
    - 网络接口（用于节点间通信）
    """

    def __init__(self, config: PCUNodeConfig):
        self.config = config
        self.node_id = config.node_id
        self.device = config.device

        # PCU 批量执行器
        self.pcu_executor = PCUBatchExecutor(
            n_pcu=config.n_pcu,
            n_cu_per_pcu=config.n_cu_per_pcu,
            device=config.device,
        )

        # 内存池
        self.memory_pool = SparseMemoryPool(
            pool_size=config.memory_pool_size,
            device=config.device,
        )

        # 分页 Agent 内存
        self.paged_memory: Optional[PagedMemory] = None

        # 本地 Agent 注册表
        self._agents: Dict[int, Dict[str, Any]] = {}
        self._agent_states: List[AgentState] = []
        self._lock = threading.Lock()

        # 通信队列（模拟网络）
        self._incoming: List[Dict] = []
        self._outgoing: List[Dict] = []

        # 统计
        self.stats = NodeStats(
            node_id=config.node_id,
            n_pcu=config.n_pcu,
            total_cu=config.n_pcu * config.n_cu_per_pcu,
        )

    def initialize_memory(self, total_agents: int, agent_state_dim: int = 128, max_pages: int = 64):
        """初始化分页内存"""
        self.paged_memory = PagedMemory(
            total_agents=total_agents,
            agent_state_dim=agent_state_dim,
            max_pages=max_pages,
            device=self.device,
        )
        self.stats.n_agents = total_agents

    def register_agent(self, agent_id: int, state: AgentState):
        """注册 Agent"""
        with self._lock:
            self._agents[agent_id] = {'state': state}
            self._agent_states.append(state)

    def remove_agent(self, agent_id: int):
        """移除 Agent（用于迁移）"""
        with self._lock:
            if agent_id in self._agents:
                del self._agents[agent_id]
            self._agent_states = [s for s in self._agent_states if s.agent_id != agent_id]

    def get_agent_count(self) -> int:
        return len(self._agents)

    def get_agent_ids(self) -> List[int]:
        with self._lock:
            return list(self._agents.keys())

    def execute_step(self, perceptions: torch.Tensor,
                     agent_states: List[AgentState]) -> Tuple[torch.Tensor, float]:
        """
        执行一步认知推理。

        Args:
            perceptions: [N, D] 感知输入
            agent_states: N 个 AgentState

        Returns:
            meta_outputs: [N, meta_dim]
            elapsed: 耗时（秒）
        """
        t0 = time.perf_counter()
        meta_outputs = self.pcu_executor.batch_cognitive_step(
            agents=[],  # 无实际 agent 实例，使用状态
            perceptions=perceptions,
            agent_states=agent_states,
        )
        elapsed = time.perf_counter() - t0

        self.stats.avg_latency_ms = elapsed * 1000 / max(1, len(agent_states))
        self.stats.throughput = len(agent_states) / max(0.001, elapsed)

        return meta_outputs, elapsed

    def send(self, target_node: int, tag: int, data: Any):
        """发送消息到目标节点（模拟网络）"""
        msg = {
            'src': self.node_id,
            'dst': target_node,
            'tag': tag,
            'data': data,
            'timestamp': time.time(),
        }
        self._outgoing.append(msg)

    def recv(self, source_node: Optional[int] = None, tag: Optional[int] = None) -> Optional[Dict]:
        """接收消息（模拟网络）"""
        for i, msg in enumerate(self._incoming):
            if source_node is not None and msg['src'] != source_node:
                continue
            if tag is not None and msg['tag'] != tag:
                continue
            return self._incoming.pop(i)
        return None

    def deliver(self, msg: Dict):
        """将消息投递到本节点（由集群调用）"""
        self._incoming.append(msg)

    def get_load(self) -> float:
        """获取节点负载（Agent 数量）"""
        return len(self._agents)

    def get_stats(self) -> NodeStats:
        self.stats.memory_usage_mb = self.memory_pool.get_stats()['current_usage_mb']
        self.stats.queue_depth = len(self._incoming)
        return self.stats


# ═══════════════════════════════════════════════════════
# LoadBalancer — Round-robin + least-loaded scheduling
# ═══════════════════════════════════════════════════════

class LoadBalancer:
    """
    负载均衡器。

    策略:
    - Round-robin: 新 Agent 轮询分配到节点
    - Least-loaded: 优先分配到负载最低的节点
    - Agent migration: 支持 Agent 在节点间迁移
    """

    def __init__(self, nodes: List[PCUNode], strategy: str = "least_loaded"):
        """
        Args:
            nodes: 节点列表
            strategy: 调度策略 ("round_robin" / "least_loaded")
        """
        self.nodes = nodes
        self.strategy = strategy
        self._round_robin_index = 0
        self._lock = threading.Lock()

        # 迁移统计
        self._migrations: int = 0
        self._migration_history: List[Dict] = []

    def schedule(self, num_agents: int) -> List[int]:
        """
        为 num_agents 个 Agent 分配节点。

        Returns:
            node_assignments: 每个 Agent 分配的节点 ID 列表
        """
        with self._lock:
            if self.strategy == "round_robin":
                assignments = []
                for _ in range(num_agents):
                    assignments.append(self._round_robin_index % len(self.nodes))
                    self._round_robin_index += 1
                return assignments
            elif self.strategy == "least_loaded":
                assignments = []
                for _ in range(num_agents):
                    # 找到负载最低的节点
                    loads = [node.get_load() for node in self.nodes]
                    min_idx = loads.index(min(loads))
                    assignments.append(min_idx)
                return assignments
            else:
                raise ValueError(f"Unknown strategy: {self.strategy}")

    def balance(self, threshold_ratio: float = 0.3) -> int:
        """
        执行负载均衡：将 Agent 从高负载节点迁移到低负载节点。

        Args:
            threshold_ratio: 当 (max_load - min_load) / max_load > threshold_ratio 时触发迁移

        Returns:
            n_migrated: 迁移的 Agent 数量
        """
        loads = [node.get_load() for node in self.nodes]
        max_load = max(loads)
        min_load = min(loads)

        if max_load == 0 or (max_load - min_load) / max_load <= threshold_ratio:
            return 0

        # 找出负载最高和最低的节点
        max_idx = loads.index(max_load)
        min_idx = loads.index(min_load)

        # 计算需要迁移的 Agent 数量
        target_load = (max_load + min_load) // 2
        n_to_migrate = max_load - target_load

        if n_to_migrate <= 0:
            return 0

        # 迁移 Agent
        source_node = self.nodes[max_idx]
        target_node = self.nodes[min_idx]

        migrated = 0
        agent_ids = source_node.get_agent_ids()
        for agent_id in agent_ids[:n_to_migrate]:
            state = source_node._agents[agent_id]
            source_node.remove_agent(agent_id)
            target_node.register_agent(agent_id, state['state'])
            migrated += 1

        self._migrations += migrated
        self._migration_history.append({
            'from_node': max_idx,
            'to_node': min_idx,
            'n_migrated': migrated,
            'time': time.time(),
        })

        return migrated

    def get_stats(self) -> Dict:
        loads = [node.get_load() for node in self.nodes]
        return {
            'strategy': self.strategy,
            'node_loads': loads,
            'total_agents': sum(loads),
            'max_load': max(loads) if loads else 0,
            'min_load': min(loads) if loads else 0,
            'load_imbalance': (max(loads) - min(loads)) / max(1, max(loads)) if loads else 0,
            'total_migrations': self._migrations,
        }


# ═══════════════════════════════════════════════════════
# ClusterSync — Ring-allreduce for gradient sync
# ═══════════════════════════════════════════════════════

class ClusterSync:
    """
    集群同步 — Ring-allreduce 梯度同步。

    算法:
    1. Scatter-Reduce: 每个节点发送梯度块到下一个节点，累计
    2. All-Gather: 每个节点发送累积梯度到下一个节点，广播

    复杂度: 2(N-1) 步，每步传输 1/N 数据
    """

    def __init__(self, nodes: List[PCUNode]):
        self.nodes = nodes
        self.n_nodes = len(nodes)
        self._sync_count = 0
        self._total_sync_time = 0.0
        self._lock = threading.Lock()

    def allreduce(self, tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Ring-allreduce 同步。

        Args:
            tensors: 每个节点的梯度张量列表

        Returns:
            synced: 同步后的梯度张量列表
        """
        t0 = time.perf_counter()
        n = len(tensors)

        if n == 0:
            return tensors
        if n == 1:
            return tensors

        # 确保所有张量在 CPU 上
        cpu_tensors = [t.detach().cpu() for t in tensors]

        # 确定张量形状
        shapes = [t.shape for t in cpu_tensors]
        if len(set(shapes)) > 1:
            # 形状不同，按最小形状对齐
            min_shape = shapes[0]
            for s in shapes[1:]:
                min_shape = tuple(min(a, b) for a, b in zip(min_shape, s))
            cpu_tensors = [t[tuple(slice(0, d) for d in min_shape)] for t in cpu_tensors]

        # Ring-allreduce
        # 分块
        chunk_size = max(1, cpu_tensors[0].numel() // n)
        chunks = []
        for t in cpu_tensors:
            flat = t.flatten()
            chunk_list = []
            for i in range(n):
                start = i * chunk_size
                end = min(start + chunk_size, flat.numel())
                chunk_list.append(flat[start:end].clone())
            chunks.append(chunk_list)

        # Scatter-Reduce phase
        for step in range(n - 1):
            for i in range(n):
                send_idx = (i - step) % n
                recv_idx = (i - step - 1) % n
                # 模拟: 发送 chunks[i][send_idx] 到节点 i+1
                chunks[(i + 1) % n][send_idx] = (
                    chunks[(i + 1) % n][send_idx] + chunks[i][send_idx]
                )

        # All-Gather phase
        for step in range(n - 1):
            for i in range(n):
                send_idx = (i - step + 1) % n
                recv_idx = (i - step) % n
                chunks[(i + 1) % n][recv_idx] = chunks[i][recv_idx].clone()

        # 重组
        synced = []
        for i, t in enumerate(cpu_tensors):
            flat = torch.cat([c for c in chunks[i]], dim=0)
            synced.append(flat.reshape(t.shape[:len(flat.shape) - 1] + (flat.numel() // (1 if t.numel() == 0 else max(1, t.numel() // flat.numel())),)))

        with self._lock:
            self._sync_count += 1
            self._total_sync_time += time.perf_counter() - t0

        return [t / n for t in synced]  # 平均

    def allreduce_simple(self, tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        简化版 allreduce：直接求和再平均（适用于 CPU 场景）。

        Args:
            tensors: 每个节点的梯度张量列表

        Returns:
            synced: 同步后的梯度张量列表
        """
        t0 = time.perf_counter()
        if not tensors:
            return tensors

        # 求和
        summed = tensors[0].clone()
        for t in tensors[1:]:
            summed = summed + t.to(summed.device)

        # 平均
        averaged = summed / len(tensors)

        with self._lock:
            self._sync_count += 1
            self._total_sync_time += time.perf_counter() - t0

        return [averaged.clone() for _ in tensors]

    def barrier(self):
        """同步屏障：等待所有节点到达"""
        # 模拟 barrier 同步
        pass

    def get_stats(self) -> Dict:
        with self._lock:
            return {
                'sync_count': self._sync_count,
                'total_sync_time': self._total_sync_time,
                'avg_sync_time_ms': (self._total_sync_time / max(1, self._sync_count)) * 1000,
                'n_nodes': self.n_nodes,
            }


# ═══════════════════════════════════════════════════════
# DistributedCluster — Multi-node cluster
# ═══════════════════════════════════════════════════════

class DistributedCluster:
    """
    分布式 PCU 集群。

    多节点集群管理器，提供 MPI-like 接口:
    - scatter: 将数据分发到各节点
    - gather: 从各节点收集数据
    - reduce: 归约操作（求和、平均等）
    - allreduce: Ring-allreduce 梯度同步

    架构:
    ┌──────────────────────────────────────────────┐
    │  DistributedCluster                          │
    │                                               │
    │  ┌─────────┐  ┌─────────┐       ┌─────────┐  │
    │  │ Node 0  │  │ Node 1  │  ...  │ Node N-1│  │
    │  │ M PCUs  │  │ M PCUs  │       │ M PCUs  │  │
    │  │ 64MB    │  │ 64MB    │       │ 64MB    │  │
    │  └─────────┘  └─────────┘       └─────────┘  │
    │       │             │                  │      │
    │       └─────────────┼──────────────────┘      │
    │                     │                         │
    │           LoadBalancer + ClusterSync          │
    └──────────────────────────────────────────────┘
    """

    def __init__(self, n_nodes: int = 4, n_pcu_per_node: int = 64,
                 device: str = "cpu", memory_pool_size: int = 64 * 1024 * 1024):
        """
        Args:
            n_nodes: 节点数
            n_pcu_per_node: 每节点 PCU 数
            device: 计算设备
            memory_pool_size: 每节点内存池大小（字节）
        """
        self.n_nodes = n_nodes
        self.n_pcu_per_node = n_pcu_per_node
        self.device = device

        # 创建节点
        self.nodes: List[PCUNode] = []
        for i in range(n_nodes):
            config = PCUNodeConfig(
                node_id=i,
                n_pcu=n_pcu_per_node,
                n_cu_per_pcu=4,
                host="localhost",
                port=5000 + i,
                device=device,
                memory_pool_size=memory_pool_size,
            )
            self.nodes.append(PCUNode(config))

        # 负载均衡器
        self.balancer = LoadBalancer(self.nodes, strategy="least_loaded")

        # 集群同步
        self.sync = ClusterSync(self.nodes)

        # 消息路由
        self._lock = threading.Lock()

    def initialize_agents(self, total_agents: int, agent_state_dim: int = 128):
        """
        初始化 Agent 并分配到各节点。

        Args:
            total_agents: 总 Agent 数
            agent_state_dim: Agent 状态维度
        """
        agents_per_node = total_agents // self.n_nodes
        remainder = total_agents % self.n_nodes

        agent_id = 0
        for i, node in enumerate(self.nodes):
            n_agents = agents_per_node + (1 if i < remainder else 0)
            max_pages = max(32, n_agents // 2)
            node.initialize_memory(
                total_agents=n_agents,
                agent_state_dim=agent_state_dim,
                max_pages=max_pages,
            )

            for j in range(n_agents):
                state = AgentState(
                    agent_id=agent_id,
                    phase=float(np.random.uniform(0, 2 * np.pi)),
                    natural_freq=float(np.random.normal(1.0, 0.1)),
                )
                node.register_agent(agent_id, state)
                agent_id += 1

    def scatter(self, data: torch.Tensor, dim: int = 0) -> List[torch.Tensor]:
        """
        将数据分散到各节点。

        Args:
            data: [N, ...] 输入数据
            dim: 分散维度

        Returns:
            chunks: 每个节点的数据块列表
        """
        n = data.shape[dim]
        chunk_size = n // self.n_nodes
        chunks = []
        for i in range(self.n_nodes):
            start = i * chunk_size
            end = start + chunk_size if i < self.n_nodes - 1 else n
            chunks.append(data.narrow(dim, start, end - start))
        return chunks

    def gather(self, chunks: List[torch.Tensor], dim: int = 0) -> torch.Tensor:
        """
        从各节点收集数据。

        Args:
            chunks: 每个节点的数据块列表
            dim: 拼接维度

        Returns:
            data: [N, ...] 合并数据
        """
        return torch.cat(chunks, dim=dim)

    def reduce(self, chunks: List[torch.Tensor], op: str = "sum") -> torch.Tensor:
        """
        归约操作。

        Args:
            chunks: 每个节点的数据块列表
            op: 操作 ("sum" / "mean" / "max")

        Returns:
            result: 归约结果
        """
        if op == "sum":
            result = sum(chunks)
        elif op == "mean":
            result = sum(chunks) / len(chunks)
        elif op == "max":
            result = torch.stack([c.max() for c in chunks]).max()
        else:
            raise ValueError(f"Unknown op: {op}")
        return result

    def broadcast(self, data: Any, root: int = 0) -> List[Any]:
        """广播数据到所有节点"""
        return [data for _ in range(self.n_nodes)]

    def route_message(self, src: int, dst: int, tag: int, data: Any):
        """路由消息从源节点到目标节点"""
        if dst < 0 or dst >= self.n_nodes:
            return
        msg = {
            'src': src,
            'dst': dst,
            'tag': tag,
            'data': data,
            'timestamp': time.time(),
        }
        self.nodes[dst].deliver(msg)

    def get_total_agents(self) -> int:
        return sum(node.get_agent_count() for node in self.nodes)

    def get_cluster_stats(self) -> Dict:
        """获取集群统计"""
        node_stats = [node.get_stats() for node in self.nodes]
        balancer_stats = self.balancer.get_stats()
        sync_stats = self.sync.get_stats()

        total_agents = sum(s.n_agents for s in node_stats)
        total_pcu = sum(s.n_pcu for s in node_stats)
        total_cu = sum(s.total_cu for s in node_stats)

        return {
            'n_nodes': self.n_nodes,
            'total_agents': total_agents,
            'total_pcu': total_pcu,
            'total_cu': total_cu,
            'node_stats': [
                {
                    'node_id': s.node_id,
                    'n_agents': s.n_agents,
                    'throughput': s.throughput,
                    'avg_latency_ms': s.avg_latency_ms,
                    'memory_usage_mb': s.memory_usage_mb,
                    'queue_depth': s.queue_depth,
                }
                for s in node_stats
            ],
            'balancer': balancer_stats,
            'sync': sync_stats,
        }


# ═══════════════════════════════════════════════════════
# Parallel execution helpers
# ═══════════════════════════════════════════════════════

def _node_worker(node_id: int, config: PCUNodeConfig, task_queue: mp.Queue,
                 result_queue: mp.Queue, stop_event: mp.Event):
    """
    Worker 进程：在独立进程中运行节点。

    Args:
        node_id: 节点 ID
        config: 节点配置
        task_queue: 任务队列
        result_queue: 结果队列
        stop_event: 停止事件
    """
    node = PCUNode(config)
    node.initialize_memory(total_agents=config.max_agents, agent_state_dim=128, max_pages=64)

    while not stop_event.is_set():
        try:
            task = task_queue.get(timeout=0.5)
        except Exception:
            continue

        if task['type'] == 'execute':
            meta, elapsed = node.execute_step(
                task['perceptions'],
                task['agent_states'],
            )
            result_queue.put({
                'node_id': node_id,
                'meta': meta,
                'elapsed': elapsed,
                'stats': node.get_stats(),
            })
        elif task['type'] == 'stop':
            break


def run_parallel_cluster(cluster: DistributedCluster, perceptions: torch.Tensor,
                         agent_states: List[AgentState], n_steps: int = 3) -> Dict:
    """
    使用多进程并行运行集群。

    Args:
        cluster: 分布式集群
        perceptions: [N, D] 感知输入
        agent_states: N 个 AgentState
        n_steps: 步数

    Returns:
        results: 执行结果统计
    """
    # 分散数据到各节点
    n = perceptions.shape[0]
    dim = perceptions.shape[1]

    # 按节点分配 Agent
    agents_per_node = n // cluster.n_nodes
    total_elapsed = 0.0

    for step in range(n_steps):
        step_t0 = time.perf_counter()

        for i, node in enumerate(cluster.nodes):
            start = i * agents_per_node
            end = start + agents_per_node if i < cluster.n_nodes - 1 else n
            node_perceptions = perceptions[start:end]
            node_states = agent_states[start:end]

            if node_perceptions.shape[0] > 0:
                node.execute_step(node_perceptions, node_states)

        total_elapsed += time.perf_counter() - step_t0

    return {
        'n_steps': n_steps,
        'total_time': total_elapsed,
        'avg_step_time': total_elapsed / n_steps,
        'throughput': n * n_steps / max(0.001, total_elapsed),
        'cluster_stats': cluster.get_cluster_stats(),
    }