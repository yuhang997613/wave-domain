"""
Kuramoto 同步模型 — 分布式同步器

实现:
- 经典Kuramoto模型
- 自适应耦合Kuramoto
- 分层Kuramoto (簇内+簇间)
- 分布式Kuramoto (万级Agent)

dθ_i/dt = ω_i + (K/N)·Σ sin(θ_j - θ_i)
"""

import torch
import numpy as np
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass

from wave_domain.core.config import SyncConfig


@dataclass
class SyncResult:
    """同步结果"""
    synced_phases: np.ndarray       # 同步后的相位
    order_parameter: float          # 序参量 r ∈ [0, 1]
    phase_locking_value: float      # 相位锁定值
    coherence: float                # 相干性
    cluster_order_params: Optional[List[float]] = None
    inter_cluster_order: Optional[float] = None


class KuramotoModel:
    """
    经典Kuramoto同步模型
    
    dθ_i/dt = ω_i + (K/N)·Σ sin(θ_j - θ_i)
    """
    
    def __init__(self, n_agents: int = 1000, coupling_strength: float = 1.0):
        self.n_agents = n_agents
        self.K = coupling_strength
        self.dt = 0.05
        self.n_steps = 200
    
    def sync(self, phases: np.ndarray, frequencies: Optional[np.ndarray] = None,
             adjacency: Optional[np.ndarray] = None, n_steps: Optional[int] = None) -> SyncResult:
        """
        执行同步
        
        Args:
            phases: 初始相位 [n_agents]
            frequencies: 自然频率 [n_agents], 默认从均匀分布采样
            adjacency: 邻接矩阵 [n_agents, n_agents], 默认全连接
            n_steps: 模拟步数
        
        Returns:
            SyncResult: 同步结果
        """
        n = len(phases)
        phases = phases.copy().astype(np.float64)
        
        if frequencies is None:
            frequencies = np.ones(n)
        
        if adjacency is None:
            adjacency = np.ones((n, n)) - np.eye(n)
        
        steps = n_steps or self.n_steps
        
        for _ in range(steps):
            # 计算相位差: θ_j - θ_i
            phase_diff = phases[np.newaxis, :] - phases[:, np.newaxis]  # [n, n]
            
            # 计算耦合项
            coupling = np.sum(adjacency * np.sin(phase_diff), axis=1)
            
            # 更新相位
            d_phases = frequencies + (self.K / n) * coupling
            phases += self.dt * d_phases
            
            # 归一化到 [0, 2π]
            phases = phases % (2 * np.pi)
        
        # 计算序参量
        r = self.order_parameter(phases)
        plv = self.phase_locking_value(phases)
        
        return SyncResult(
            synced_phases=phases,
            order_parameter=r,
            phase_locking_value=plv,
            coherence=r
        )
    
    def order_parameter(self, phases: np.ndarray) -> float:
        """
        计算同步序参量 r = |Σ exp(iθ_j)| / N
        
        r ∈ [0, 1], r=1 表示完全同步
        """
        e_sum = np.sum(np.exp(1j * phases))
        return np.abs(e_sum) / len(phases)
    
    def phase_locking_value(self, phases: np.ndarray) -> float:
        """计算相位锁定值"""
        return self.order_parameter(phases)


class AdaptiveKuramoto:
    """
    自适应耦合Kuramoto模型
    
    耦合强度 K_i 根据局部同步状态自适应调整
    
    dθ_i/dt = ω_i + (1/N)·Σ K_ij·sin(θ_j - θ_i)
    dK_ij/dt = ε·[cos(θ_j - θ_i) - K_ij]
    """
    
    def __init__(self, n_agents: int = 1000, base_coupling: float = 1.0,
                 adaptation_rate: float = 0.01):
        self.n_agents = n_agents
        self.K_base = base_coupling
        self.epsilon = adaptation_rate
        self.dt = 0.01
        self.n_steps = 100
    
    def sync(self, phases: np.ndarray, frequencies: Optional[np.ndarray] = None,
             n_steps: Optional[int] = None) -> SyncResult:
        """执行自适应同步"""
        n = len(phases)
        phases = phases.copy().astype(np.float64)
        
        if frequencies is None:
            frequencies = np.ones(n)
        
        # 初始化耦合矩阵
        K = np.full((n, n), self.K_base)
        np.fill_diagonal(K, 0)
        
        steps = n_steps or self.n_steps
        
        for _ in range(steps):
            phase_diff = phases[np.newaxis, :] - phases[:, np.newaxis]
            
            # 相位更新
            coupling = np.sum(K * np.sin(phase_diff), axis=1)
            d_phases = frequencies + (1.0 / n) * coupling
            phases += self.dt * d_phases
            
            # 耦合自适应更新
            d_K = self.epsilon * (np.cos(phase_diff) - K)
            K += self.dt * d_K
            K = np.clip(K, 0, 2 * self.K_base)
            np.fill_diagonal(K, 0)
            
            phases = phases % (2 * np.pi)
        
        r = self._order_parameter(phases)
        
        return SyncResult(
            synced_phases=phases,
            order_parameter=r,
            phase_locking_value=r,
            coherence=r
        )
    
    def _order_parameter(self, phases: np.ndarray) -> float:
        e_sum = np.sum(np.exp(1j * phases))
        return np.abs(e_sum) / len(phases)


class HierarchicalKuramoto:
    """
    分层Kuramoto同步模型
    
    两层同步:
    1. 层内同步 (高耦合)
    2. 层间同步 (低耦合)
    """
    
    def __init__(self, n_agents: int = 1000, n_clusters: int = 10):
        self.n_agents = n_agents
        self.n_clusters = n_clusters
        self.cluster_size = (n_agents + n_clusters - 1) // n_clusters
        self.intra_coupling = 2.0   # 层内耦合强度
        self.inter_coupling = 0.5   # 层间耦合强度
        self.dt = 0.01
        self.n_steps = 100
    
    def sync(self, phases: np.ndarray, frequencies: Optional[np.ndarray] = None,
             n_steps: Optional[int] = None) -> SyncResult:
        """执行分层同步"""
        n = len(phases)
        phases = phases.copy().astype(np.float64)
        
        if frequencies is None:
            frequencies = np.ones(n)
        
        # 构建分层邻接矩阵
        adjacency = self._build_hierarchical_adjacency(n)
        
        # 构建分层耦合矩阵
        K = self._build_coupling_matrix(n)
        
        steps = n_steps or self.n_steps
        
        for _ in range(steps):
            phase_diff = phases[np.newaxis, :] - phases[:, np.newaxis]
            
            # 加权耦合
            coupling = np.sum(K * adjacency * np.sin(phase_diff), axis=1)
            d_phases = frequencies + (1.0 / n) * coupling
            phases += self.dt * d_phases
            phases = phases % (2 * np.pi)
        
        # 计算簇内序参量
        cluster_order_params = []
        for c in range(self.n_clusters):
            start = c * self.cluster_size
            end = min(start + self.cluster_size, n)
            cluster_phases = phases[start:end]
            if len(cluster_phases) > 0:
                r_c = np.abs(np.sum(np.exp(1j * cluster_phases))) / len(cluster_phases)
                cluster_order_params.append(r_c)
        
        # 全局序参量
        r = np.abs(np.sum(np.exp(1j * phases))) / n
        
        return SyncResult(
            synced_phases=phases,
            order_parameter=r,
            phase_locking_value=r,
            coherence=r,
            cluster_order_params=cluster_order_params,
            inter_cluster_order=np.mean(cluster_order_params) if cluster_order_params else 0.0
        )
    
    def _build_hierarchical_adjacency(self, n: int) -> np.ndarray:
        """构建分层邻接矩阵"""
        adj = np.zeros((n, n))
        for c in range(self.n_clusters):
            start = c * self.cluster_size
            end = min(start + self.cluster_size, n)
            # 簇内全连接
            adj[start:end, start:end] = 1.0
        return adj - np.eye(n)
    
    def _build_coupling_matrix(self, n: int) -> np.ndarray:
        """构建分层耦合矩阵"""
        K = np.full((n, n), self.inter_coupling)
        for c in range(self.n_clusters):
            start = c * self.cluster_size
            end = min(start + self.cluster_size, n)
            K[start:end, start:end] = self.intra_coupling
        np.fill_diagonal(K, 0)
        return K


class DistributedKuramotoSynchronizer:
    """
    分布式Kuramoto同步器 — 支持万级Agent
    
    策略:
    1. 分层同步: 簇内同步 → 簇间同步 → 全局调整
    2. 异步更新: Agent不必等待所有邻居
    3. 近似计算: 用采样代替全量求和
    """
    
    def __init__(self, cfg: SyncConfig):
        self.n_agents = cfg.n_agents
        self.cluster_size = cfg.cluster_size
        self.n_clusters = (self.n_agents + self.cluster_size - 1) // self.cluster_size
        
        # 簇内同步器 (可并行)
        self.cluster_synchronizers = [
            AdaptiveKuramoto(n_agents=min(self.cluster_size, self.n_agents - c * self.cluster_size),
                           base_coupling=cfg.coupling_strength * 1.5)
            for c in range(self.n_clusters)
        ]
        
        # 簇间同步器
        self.inter_cluster_synchronizer = HierarchicalKuramoto(
            n_agents=self.n_clusters,
            n_clusters=max(1, self.n_clusters // 5)
        )
        
        self.dt = 0.01
        self.n_steps = 50
    
    def sync(self, phases: np.ndarray, 
             frequencies: Optional[np.ndarray] = None) -> SyncResult:
        """
        分层同步
        
        Phase 1: 簇内同步 (可并行)
        Phase 2: 簇间同步
        Phase 3: 全局调整
        """
        n = len(phases)
        phases = phases.copy()
        
        if frequencies is None:
            frequencies = np.ones(n)
        
        # Phase 1: 簇内同步 (并行)
        cluster_synced = []
        cluster_order_params = []
        
        for c in range(self.n_clusters):
            start = c * self.cluster_size
            end = min(start + self.cluster_size, n)
            cluster_phases = phases[start:end].copy()
            cluster_freqs = frequencies[start:end]
            
            result = self.cluster_synchronizers[c].sync(
                cluster_phases, cluster_freqs, n_steps=self.n_steps
            )
            cluster_synced.append(result.synced_phases)
            cluster_order_params.append(result.order_parameter)
            
            phases[start:end] = result.synced_phases
        
        # Phase 2: 簇间同步
        cluster_centers = np.array([np.mean(cs) for cs in cluster_synced if len(cs) > 0])
        if len(cluster_centers) > 1:
            inter_result = self.inter_cluster_synchronizer.sync(cluster_centers)
            inter_cluster_order = inter_result.order_parameter
            
            # Phase 3: 全局调整
            for c in range(self.n_clusters):
                start = c * self.cluster_size
                end = min(start + self.cluster_size, n)
                if len(cluster_synced[c]) > 0:
                    cluster_center = inter_result.synced_phases[c]
                    phases[start:end] = 0.9 * phases[start:end] + 0.1 * cluster_center
        else:
            inter_cluster_order = cluster_order_params[0] if cluster_order_params else 0.0
        
        # 全局序参量
        r = np.abs(np.sum(np.exp(1j * phases))) / n
        
        return SyncResult(
            synced_phases=phases,
            order_parameter=r,
            phase_locking_value=r,
            coherence=r,
            cluster_order_params=cluster_order_params,
            inter_cluster_order=inter_cluster_order
        )
