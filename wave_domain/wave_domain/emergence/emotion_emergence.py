"""
情感涌现引擎

整合:
- 个体情感: ELNN
- 情感传播: PropagationNetwork
- 集体共鸣: CollectiveEmotionResonance
- 涌现行为检测
- 涌现模块管理

四级涌现框架:
Level 0: 个体情感 (MICRO)
Level 1: 情感传播 (MESO-1)
Level 2: 集体共鸣 (MESO-2)
Level 3: 涌现行为 (MACRO)
Level 4: 涌现观测 (META)
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.core.config import EmergenceConfig
from wave_domain.agent.wave_state import AgentWaveState


class EmotionPropagationNetwork:
    """
    情感传播网络 — 情感在Agent间的传播
    
    E_i(t+1) = E_i(t) + Σ_j coupling_ij · (E_j - E_i)
    """
    
    def __init__(self, num_agents: int, emotion_dim: int = 8,
                 propagation_steps: int = 3, coupling: float = 0.1):
        self.num_agents = num_agents
        self.emotion_dim = emotion_dim
        self.propagation_steps = propagation_steps
        self.coupling = coupling
    
    def forward(self, emotions: torch.Tensor,
                adjacency: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            emotions: [n_agents, emotion_dim]
            adjacency: [n_agents, n_agents] 邻接矩阵
        
        Returns:
            propagated: 传播后的情感
            history: 传播历史
        """
        n = emotions.shape[0]
        propagated = emotions.clone()
        history = [propagated.clone()]
        
        if adjacency is None:
            # 默认全连接
            adjacency = torch.ones(n, n) - torch.eye(n)
            adjacency = adjacency / (n - 1)
        
        # 行归一化
        row_sums = adjacency.sum(dim=1, keepdim=True)
        row_sums = torch.clamp(row_sums, min=1e-10)
        adj_normalized = adjacency / row_sums
        
        for step in range(self.propagation_steps):
            # 传播: E_i' = E_i + α·Σ A_ij·(E_j - E_i)
            neighbor_avg = adj_normalized @ propagated
            diff = neighbor_avg - propagated
            propagated = propagated + self.coupling * diff
            history.append(propagated.clone())
        
        return propagated, {'history': history, 'n_steps': self.propagation_steps}


class CollectiveEmotionResonance:
    """
    集体情感共鸣模块
    
    Ψ_collective = CER(Ψ_emotion_all_agents)
    """
    
    def __init__(self, num_agents: int, emotion_dim: int = 8):
        self.num_agents = num_agents
        self.emotion_dim = emotion_dim
        
        # 共鸣权重 (可学习，简化为固定)
        self.resonance_weight = 1.0 / num_agents
    
    def forward(self, emotions: torch.Tensor,
                adjacency: Optional[torch.Tensor] = None,
                num_steps: int = 3) -> Dict:
        """
        Args:
            emotions: [n_agents, seq_len, emotion_dim] 或 [n_agents, emotion_dim]
        
        Returns:
            collective_emotion: 集体情感
            resonance_strength: 共鸣强度
            individual_contribution: 个体贡献
        """
        # 确保2D
        if emotions.ndim == 3:
            emotions = emotions.mean(dim=1)  # [n_agents, emotion_dim]
        
        n = emotions.shape[0]
        
        # 1. 计算集体情感 (加权平均)
        if adjacency is not None:
            # 使用邻接矩阵加权
            weights = adjacency.sum(dim=1)
            weights = weights / (weights.sum() + 1e-10)
            collective = (weights.unsqueeze(1) * emotions).sum(dim=0)
        else:
            collective = emotions.mean(dim=0)
        
        # 2. 共鸣强度 (个体与集体的相似度)
        similarities = torch.nn.functional.cosine_similarity(
            emotions, collective.unsqueeze(0).expand(n, -1), dim=1
        )
        resonance_strength = similarities.mean().item()
        
        # 3. 个体贡献
        individual_contribution = (emotions * collective.unsqueeze(0)).sum(dim=1)
        individual_contribution = individual_contribution / (individual_contribution.abs().sum() + 1e-10)
        
        # 4. 情感一致性
        emotion_variance = emotions.var(dim=0).mean().item()
        consistency = 1.0 / (1.0 + emotion_variance)
        
        return {
            'collective_emotion': collective,
            'resonance_strength': resonance_strength,
            'individual_contribution': individual_contribution,
            'consistency': consistency,
            'emotions_aligned': emotions + 0.1 * (collective.unsqueeze(0) - emotions),
        }


class GroupPolarizationDetector:
    """
    群体极化检测器
    
    检测Agent群体是否出现情感/意见极化
    """
    
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
    
    def detect(self, emotions: torch.Tensor) -> Dict:
        """
        Args:
            emotions: [n_agents, emotion_dim]
        
        Returns:
            is_polarized: 是否极化
            polarization_degree: 极化程度
            n_clusters: 聚类数
            cluster_sizes: 各聚类大小
        """
        # 确保2D
        if emotions.ndim == 1:
            emotions = emotions.unsqueeze(0)
        
        n = emotions.shape[0]
        if n < 2:
            return {
                'is_polarized': False,
                'polarization_degree': 0.0,
                'n_clusters': 1,
                'cluster_sizes': [n],
            }
        
        # 简化: 使用KMeans聚类 (K=2)
        # 计算情感均值作为参考
        mean_emotion = emotions.mean(dim=0)
        
        # 计算每个Agent与均值的距离
        distances = torch.norm(emotions - mean_emotion.unsqueeze(0), dim=1)
        
        # 聚类 (简化: 以距离中位数为界)
        median_dist = distances.median()
        cluster_a = (distances <= median_dist).sum().item()
        cluster_b = (distances > median_dist).sum().item()
        
        # 极化程度 (两组大小差异 + 组内距离)
        size_imbalance = abs(cluster_a - cluster_b) / n
        group_variance = (distances.var() / (distances.mean() + 1e-10)).item()
        polarization_degree = 0.5 * size_imbalance + 0.5 * min(1.0, group_variance)
        
        is_polarized = polarization_degree > self.threshold
        
        return {
            'is_polarized': bool(is_polarized),
            'polarization_degree': float(polarization_degree),
            'n_clusters': 2,
            'cluster_sizes': [cluster_a, cluster_b],
            'size_imbalance': float(size_imbalance),
            'group_variance': float(group_variance),
        }


class EmergentBehaviorModule:
    """
    涌现行为检测模块
    
    检测: 同步性模式/空间模式/行为模式
    """
    
    def __init__(self):
        self.history = []
        self.max_history = 100
    
    def process(self, state: Dict) -> Dict:
        """
        检测涌现行为
        
        Args:
            state: 包含agent_states, environment
        """
        agent_states = state.get('agent_states', [])
        if not agent_states:
            return self._empty_result()
        
        # 1. 同步性模式
        phases = [a.wave_state.phase if hasattr(a, 'wave_state') else 0.0 for a in agent_states]
        phases = np.array(phases)
        sync_order = self._compute_sync_order(phases)
        
        # 2. 情感一致性
        if hasattr(agent_states[0], 'wave_state') and agent_states[0].wave_state.emotion:
            tensions = [a.wave_state.get_tension_level() for a in agent_states]
            tension_variance = np.var(tensions)
            emotion_consistency = 1.0 / (1.0 + tension_variance)
        else:
            emotion_consistency = 0.5
        
        # 3. 涌现强度
        emergence_strength = 0.5 * sync_order + 0.5 * emotion_consistency
        
        # 4. 行为模式分类
        behavior_mode = self._classify_behavior(sync_order, emotion_consistency)
        
        # 更新历史
        self.history.append({
            'sync_order': sync_order,
            'emotion_consistency': emotion_consistency,
            'emergence_strength': emergence_strength,
        })
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
        
        return {
            'sync_order': sync_order,
            'emotion_consistency': emotion_consistency,
            'emergence_strength': emergence_strength,
            'behavior_mode': behavior_mode,
            'emergent_behavior': behavior_mode,
            'trend': self._compute_trend(),
        }
    
    def _compute_sync_order(self, phases: np.ndarray) -> float:
        """计算同步序参量"""
        e_sum = np.sum(np.exp(1j * phases))
        return float(np.abs(e_sum) / len(phases))
    
    def _classify_behavior(self, sync: float, consistency: float) -> str:
        """行为模式分类"""
        if sync > 0.8 and consistency > 0.8:
            return "synchronized_consensus"  # 同步共识
        elif sync > 0.8 and consistency < 0.5:
            return "synchronized_divergent"  # 同步但分歧
        elif sync < 0.3 and consistency < 0.3:
            return "chaotic"                  # 混沌
        elif sync > 0.5:
            return "partial_sync"            # 部分同步
        else:
            return "independent"              # 独立
    
    def _compute_trend(self) -> str:
        """计算涌现趋势"""
        if len(self.history) < 5:
            return "insufficient_data"
        
        recent = self.history[-5:]
        strengths = [h['emergence_strength'] for h in recent]
        
        # 简单线性趋势
        if strengths[-1] > strengths[0] * 1.2:
            return "increasing"
        elif strengths[-1] < strengths[0] * 0.8:
            return "decreasing"
        else:
            return "stable"
    
    def _empty_result(self) -> Dict:
        return {
            'sync_order': 0.0,
            'emotion_consistency': 0.0,
            'emergence_strength': 0.0,
            'behavior_mode': "none",
            'emergent_behavior': "none",
            'trend': "no_data",
        }


class CollectiveMemoryModule:
    """
    集体记忆模块 — Agent间共享记忆的涌现
    
    当多个Agent反复交互相似信息时，会自发形成集体记忆
    """
    
    def __init__(self, dim: int = 128):
        self.dim = dim
        self.shared_prototypes = torch.zeros(0, dim)
        self.access_counts = torch.zeros(0)
    
    def update(self, agent_memories: List[torch.Tensor]) -> Dict:
        """更新集体记忆"""
        if not agent_memories:
            return {'n_prototypes': 0}
        
        # 聚合记忆 (取平均)
        avg_memory = torch.stack(agent_memories).mean(dim=0)
        
        # 添加到共享原型库
        self.shared_prototypes = torch.cat([self.shared_prototypes, avg_memory.unsqueeze(0)], dim=0)
        self.access_counts = torch.cat([self.access_counts, torch.tensor([1.0])])
        
        # 限制大小
        if len(self.shared_prototypes) > 256:
            # 保留最常访问的
            top_indices = torch.topk(self.access_counts, 256).indices
            self.shared_prototypes = self.shared_prototypes[top_indices]
            self.access_counts = self.access_counts[top_indices]
        
        return {
            'n_prototypes': len(self.shared_prototypes),
            'memory_strength': self.access_counts.mean().item(),
        }


class CreativityEmergenceModule:
    """
    创造力涌现模块

    检测Agent行为中无法用简单模仿解释的新颖模式
    - 基于KL散度的新颖性评分
    - 从噪声+集体记忆中生成新颖波形
    - 追踪随时间变化的创造力率
    """

    def __init__(self, behavior_dim: int = 64, memory_dim: int = 128,
                 novelty_threshold: float = 0.3):
        self.behavior_dim = behavior_dim
        self.memory_dim = memory_dim
        self.novelty_threshold = novelty_threshold

        # 预期行为分布 (逐步更新以反映 baseline)
        self.expected_dist = torch.ones(behavior_dim) / behavior_dim
        self.dist_decay = 0.95

        # 创造力率追踪
        self.creativity_rates = []

    def detect_novelty(self, behaviors: torch.Tensor) -> Dict:
        """
        检测行为中的新颖性

        Args:
            behaviors: [n_agents, behavior_dim] 行为特征

        Returns:
            novelty_score, kl_divergences per agent
        """
        n = behaviors.shape[0]
        if n == 0:
            return {'novelty_score': 0.0, 'kl_divergences': torch.zeros(0)}

        # 聚合行为分布
        observed_dist = behaviors.mean(dim=0)
        observed_dist = torch.clamp(observed_dist, min=1e-10)
        observed_dist = observed_dist / observed_dist.sum()

        # KL 散度: D_KL(observed || expected)
        epsilon = 1e-10
        expected_clamped = torch.clamp(self.expected_dist, min=epsilon)
        observed_clamped = torch.clamp(observed_dist, min=epsilon)
        kl_div = (observed_clamped * (observed_clamped.log() - expected_clamped.log())).sum().item()
        novelty_score = 1.0 / (1.0 + torch.exp(torch.tensor(-5.0 * (kl_div - self.novelty_threshold)))).item()

        # 更新预期分布
        self.expected_dist = (self.dist_decay * self.expected_dist +
                              (1.0 - self.dist_decay) * observed_dist)
        self.expected_dist = self.expected_dist / self.expected_dist.sum()

        # 每个 agent 的 KL 散度
        agent_kl = []
        for i in range(n):
            agent_dist = torch.clamp(behaviors[i], min=epsilon)
            agent_dist = agent_dist / (agent_dist.sum() + epsilon)
            kl = (agent_dist * (agent_dist.log() - expected_clamped.log())).sum().item()
            agent_kl.append(kl)
        kl_divergences = torch.tensor(agent_kl)

        return {
            'novelty_score': float(novelty_score),
            'kl_divergence': float(kl_div),
            'kl_divergences': kl_divergences,
            'is_novel': novelty_score > 0.5,
        }

    def generate_creative_pattern(self, collective_memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        从噪声+集体记忆中生成新颖波形

        Args:
            collective_memory: [n_prototypes, dim] 集体记忆原型
        Returns:
            creative_pattern: [behavior_dim]
        """
        # 基础噪声
        noise = torch.randn(self.behavior_dim) * 0.2
        noise = noise / (noise.norm() + 1e-10)

        # 如果存在集体记忆，融合记忆成分
        if collective_memory is not None and collective_memory.shape[0] > 0:
            mem_dim = min(collective_memory.shape[1], self.behavior_dim)
            mem_prototype = collective_memory[torch.randint(0, collective_memory.shape[0], (1,))].squeeze(0)
            if mem_prototype.shape[0] < self.behavior_dim:
                mem_prototype = torch.nn.functional.pad(mem_prototype, (0, self.behavior_dim - mem_prototype.shape[0]))
            elif mem_prototype.shape[0] > self.behavior_dim:
                mem_prototype = mem_prototype[:self.behavior_dim]
            creative = 0.3 * noise + 0.7 * mem_prototype
        else:
            creative = noise

        creative = creative / (creative.norm() + 1e-10)
        return creative

    def step(self, creativity_rate: float):
        """记录一步的创造力率"""
        self.creativity_rates.append(creativity_rate)

    def get_creativity_trend(self) -> Dict:
        """获取创造力趋势"""
        if len(self.creativity_rates) < 2:
            return {'trend': 'insufficient_data', 'avg_rate': 0.0, 'n_steps': len(self.creativity_rates)}

        recent = self.creativity_rates[-10:]
        avg_rate = sum(recent) / len(recent)
        if len(recent) >= 5:
            first_half = sum(recent[:len(recent)//2]) / (len(recent)//2)
            second_half = sum(recent[len(recent)//2:]) / (len(recent) - len(recent)//2)
            if second_half > first_half * 1.1:
                trend = 'increasing'
            elif second_half < first_half * 0.9:
                trend = 'decreasing'
            else:
                trend = 'stable'
        else:
            trend = 'stable'

        return {'trend': trend, 'avg_rate': avg_rate, 'n_steps': len(self.creativity_rates)}


class CulturalTransmissionModule:
    """
    文化传播模块

    建模行为模式在Agent间的传播
    - 文化特质: 表示行为倾向的向量
    - 传播率: 与交互频率和相似度成正比
    - 文化漂移: 传播中的随机变异
    - Agent间文化距离度量
    """

    def __init__(self, num_agents: int, trait_dim: int = 32, drift_rate: float = 0.01,
                 transmission_strength: float = 0.1):
        self.num_agents = num_agents
        self.trait_dim = trait_dim
        self.drift_rate = drift_rate
        self.transmission_strength = transmission_strength

        # 初始化文化特质 (每个agent一个特质向量)
        self.cultural_traits = torch.randn(num_agents, trait_dim)
        self.cultural_traits = self.cultural_traits / (self.cultural_traits.norm(dim=1, keepdim=True) + 1e-10)

        # 传播历史
        self.transmission_history = []

    def transmit(self, adjacency: torch.Tensor, steps: int = 2) -> Dict:
        """
        根据邻接矩阵传播文化特质

        Args:
            adjacency: [n_agents, n_agents] 交互邻接矩阵
            steps: 传播步数

        Returns:
            transmission data
        """
        n = adjacency.shape[0]
        traits = self.cultural_traits.clone()

        total_flow = 0.0
        for _ in range(steps):
            # 每个agent接受邻居的文化影响
            neighbor_influence = adjacency @ traits  # [n, dim]
            row_sums = adjacency.sum(dim=1, keepdim=True).clamp(min=1e-10)
            neighbor_avg = neighbor_influence / row_sums

            # 传播: 基于相似度的选择性吸收
            similarity = torch.einsum('id,id->i', traits, neighbor_avg)  # [n]
            similarity = torch.sigmoid(5.0 * (similarity - 0.5))  # 归一化到 [0,1]
            acceptance = similarity.unsqueeze(1) * self.transmission_strength

            traits = traits + acceptance * (neighbor_avg - traits)
            traits = traits / (traits.norm(dim=1, keepdim=True) + 1e-10)

            total_flow += acceptance.mean().item()

        # 文化漂移 (随机变异)
        drift = torch.randn_like(traits) * self.drift_rate
        traits = traits + drift
        traits = traits / (traits.norm(dim=1, keepdim=True) + 1e-10)

        # 更新存储
        displacement = (traits - self.cultural_traits).norm(dim=1).mean().item()
        self.cultural_traits = traits

        self.transmission_history.append({
            'total_flow': total_flow,
            'drift_magnitude': drift.norm(dim=1).mean().item(),
            'displacement': displacement,
        })

        return {
            'total_flow': total_flow,
            'drift_magnitude': drift.norm(dim=1).mean().item(),
            'displacement': displacement,
            'n_transmissions': len(self.transmission_history),
        }

    def cultural_distance(self, agent_i: int, agent_j: int) -> float:
        """两个agent之间的文化距离"""
        if agent_i >= self.num_agents or agent_j >= self.num_agents:
            return 1.0
        diff = self.cultural_traits[agent_i] - self.cultural_traits[agent_j]
        return float(diff.norm().item())

    def distance_matrix(self) -> torch.Tensor:
        """所有agent之间的文化距离矩阵"""
        traits = self.cultural_traits  # [n, dim]
        # pairwise L2 distances
        diff = traits.unsqueeze(0) - traits.unsqueeze(1)  # [n, n, dim]
        distances = diff.norm(dim=2)  # [n, n]
        return distances

    def mean_distance(self) -> float:
        """平均文化距离"""
        return float(self.distance_matrix().mean().item())

    def get_transmission_rate(self) -> float:
        """当前传播率 (最近的平均 flow)"""
        if not self.transmission_history:
            return 0.0
        recent = self.transmission_history[-10:]
        return sum(t['total_flow'] for t in recent) / len(recent)

    def get_metrics(self) -> Dict:
        """获取文化传播指标"""
        return {
            'mean_cultural_distance': self.mean_distance(),
            'transmission_rate': self.get_transmission_rate(),
            'n_transmissions': len(self.transmission_history),
            'drift_rate': self.drift_rate,
        }


class SocialStructureModule:
    """
    社会结构模块

    检测自发形成的社会层级
    - 角色分配: LEADER, FOLLOWER, BRIDGE, ISOLATE
    - 层级深度: 影响图中最大链长
    - 角色稳定性: agent保持角色的时长
    - 社会网络指标: 中心度、聚集系数
    """

    def __init__(self, num_agents: int, role_stability_window: int = 50):
        self.num_agents = num_agents
        self.role_stability_window = role_stability_window

        # 当前角色
        self.current_roles = ['ISOLATE'] * num_agents
        # 角色历史 (用于稳定性计算)
        self.role_history = [[] for _ in range(num_agents)]
        # 层级深度历史
        self.hierarchy_depths = []

    def detect_structure(self, adjacency: torch.Tensor) -> Dict:
        """
        检测社会结构

        Args:
            adjacency: [n_agents, n_agents] 交互/影响邻接矩阵

        Returns:
            roles, hierarchy_depth, network metrics
        """
        n = adjacency.shape[0]

        # 1. 计算网络指标
        in_degree = adjacency.sum(dim=0)   # 被多少agent影响 (入度)
        out_degree = adjacency.sum(dim=1)  # 影响多少agent (出度)
        total_degree = in_degree + out_degree

        # PageRank风格的中心度
        centrality = self._compute_centrality(adjacency)

        # 聚集系数 (简化)
        clustering = self._compute_clustering_coefficient(adjacency)

        # 2. 角色分配
        roles = []
        for i in range(n):
            if total_degree[i] == 0:
                roles.append('ISOLATE')
            elif out_degree[i] > 0.7 * in_degree[i] and centrality[i] > 0.7:
                roles.append('LEADER')
            elif in_degree[i] > 0.7 * out_degree[i] and centrality[i] > 0.3:
                roles.append('FOLLOWER')
            elif out_degree[i] > 0 and in_degree[i] > 0 and clustering[i] > 0.5:
                roles.append('BRIDGE')
            else:
                roles.append('ISOLATE')

        # 3. 层级深度: 影响图最大链长
        hierarchy_depth = self._compute_hierarchy_depth(adjacency)
        self.hierarchy_depths.append(hierarchy_depth)

        # 4. 角色稳定性
        stability = self._compute_stability(roles)

        # 更新角色历史和当前角色
        for i in range(n):
            self.role_history[i].append(roles[i])

        self.current_roles = roles

        return {
            'roles': roles,
            'role_counts': {
                'LEADER': roles.count('LEADER'),
                'FOLLOWER': roles.count('FOLLOWER'),
                'BRIDGE': roles.count('BRIDGE'),
                'ISOLATE': roles.count('ISOLATE'),
            },
            'hierarchy_depth': hierarchy_depth,
            'role_stability': stability,
            'centrality': centrality.numpy(),
            'clustering_coefficient': clustering.numpy(),
            'mean_centrality': centrality.mean().item(),
            'mean_clustering': clustering.mean().item(),
        }

    def _compute_centrality(self, adjacency: torch.Tensor) -> torch.Tensor:
        """计算 PageRank 风格中心度 (简化迭代)"""
        n = adjacency.shape[0]
        row_sums = adjacency.sum(dim=1, keepdim=True).clamp(min=1e-10)
        transition = adjacency / row_sums  # 出度归一化

        pagerank = torch.ones(n) / n
        damping = 0.85
        for _ in range(20):
            pagerank = (1.0 - damping) / n + damping * (transition.t() @ pagerank)
        return pagerank

    def _compute_clustering_coefficient(self, adjacency: torch.Tensor) -> torch.Tensor:
        """计算每个节点的聚集系数"""
        n = adjacency.shape[0]
        coeffs = torch.zeros(n)

        # 二值化邻接矩阵
        adj_binary = (adjacency > 0.01).float()
        for i in range(n):
            neighbors = (adj_binary[i] > 0).nonzero(as_tuple=True)[0]
            k = len(neighbors)
            if k < 2:
                coeffs[i] = 0.0
                continue
            # 邻居之间的连接数
            sub_adj = adj_binary[neighbors][:, neighbors]
            possible_edges = k * (k - 1)
            actual_edges = sub_adj.sum() - k  # 减去自环
            coeffs[i] = actual_edges / possible_edges
        return coeffs

    def _compute_hierarchy_depth(self, adjacency: torch.Tensor) -> int:
        """计算层级深度: 影响图中最大有向链长"""
        n = adjacency.shape[0]
        # 构建有向图 (只保留强影响边)
        threshold = adjacency.mean() + adjacency.std()
        adj_directed = (adjacency > threshold).float()

        # BFS 计算每个节点的最长链
        max_depth = 0
        for start in range(n):
            visited = {start}
            frontier = [start]
            depth = 0
            while frontier and depth < n:
                depth += 1
                next_frontier = []
                for node in frontier:
                    out_neighbors = (adj_directed[node] > 0).nonzero(as_tuple=True)[0]
                    for nb in out_neighbors:
                        if nb.item() not in visited:
                            visited.add(nb.item())
                            next_frontier.append(nb.item())
                frontier = next_frontier
                if not frontier:
                    break
            max_depth = max(max_depth, depth)
        return max_depth

    def _compute_stability(self, new_roles: List[str]) -> Dict:
        """计算角色稳定性"""
        stability_scores = []
        stability_change = 0
        for i, roles in enumerate(self.role_history):
            if len(roles) == 0:
                stability_scores.append(1.0)
                continue
            # 最近窗口中相同角色的比例
            window = roles[-min(len(roles), self.role_stability_window):]
            most_common = max(set(window), key=window.count)
            score = window.count(most_common) / len(window)
            stability_scores.append(score)
            # 检测角色变化
            if i < len(new_roles) and len(roles) >= 1 and roles[-1] != new_roles[i]:
                stability_change += 1

        if not stability_scores:
            return {'mean_stability': 1.0, 'n_changes': 0}

        return {
            'mean_stability': sum(stability_scores) / len(stability_scores),
            'n_changes': stability_change,
            'stability_per_role': {
                role: sum(stability_scores[j] for j, r in enumerate(new_roles) if r == role) / max(1, new_roles.count(role))
                for role in set(new_roles)
            },
        }

    def get_metrics(self) -> Dict:
        """获取社会结构指标"""
        return {
            'current_roles': self.current_roles,
            'role_counts': {
                'LEADER': self.current_roles.count('LEADER'),
                'FOLLOWER': self.current_roles.count('FOLLOWER'),
                'BRIDGE': self.current_roles.count('BRIDGE'),
                'ISOLATE': self.current_roles.count('ISOLATE'),
            },
            'hierarchy_depth': self.hierarchy_depths[-1] if self.hierarchy_depths else 0,
            'mean_hierarchy_depth': sum(self.hierarchy_depths) / len(self.hierarchy_depths) if self.hierarchy_depths else 0.0,
        }


class EmotionEmergenceEngine:
    """
    全域情感涌现引擎
    
    四级涌现: 个体→传播→共鸣→涌现行为
    """
    
    def __init__(self, cfg: EmergenceConfig):
        self.cfg = cfg
        
        # 情感传播
        self.propagation_net = EmotionPropagationNetwork(
            num_agents=cfg.n_agents,
            emotion_dim=cfg.emotion_dim,
            propagation_steps=cfg.propagation_steps,
            coupling=cfg.propagation_coupling
        )
        
        # 集体共鸣
        self.collective_resonance = CollectiveEmotionResonance(
            num_agents=cfg.n_agents,
            emotion_dim=cfg.emotion_dim
        )
        
        # 涌现行为检测
        self.emergence_detector = EmergentBehaviorModule()
        
        # 极化检测
        self.polarization_detector = GroupPolarizationDetector(
            threshold=cfg.polarization_threshold
        )
        
        # 集体记忆 (可选)
        self.collective_memory = None
        if cfg.collective_memory:
            self.collective_memory = CollectiveMemoryModule()
        
        # 创造力涌现 (可选)
        self.creative_emergence = None
        if cfg.creative_emergence:
            self.creative_emergence = CreativityEmergenceModule(
                behavior_dim=cfg.emotion_dim * 2,
                novelty_threshold=0.3
            )
        
        # 文化传播 (可选)
        self.cultural_transmission = None
        if cfg.cultural_transmission:
            self.cultural_transmission = CulturalTransmissionModule(
                num_agents=cfg.n_agents,
                trait_dim=32,
                drift_rate=0.01,
                transmission_strength=0.1
            )
        
        # 社会结构 (可选)
        self.social_structure = None
        if cfg.social_structure:
            self.social_structure = SocialStructureModule(
                num_agents=cfg.n_agents
            )
        
        # 指标记录
        self.metrics_history = []
    
    def step(self, agent_states: List[AgentWaveState],
             adjacency_matrix: torch.Tensor = None) -> Dict:
        """
        情感涌现单步
        
        流程:
        1. 提取个体情感
        2. 情感传播
        3. 集体共鸣
        4. 涌现行为检测
        5. 极化检测
        6. 反馈到个体
        """
        # 1. 提取个体情感
        emotions = []
        for agent in agent_states:
            # 兼容两种Agent类型: 有wave_state属性 或 本身就是AgentWaveState
            ws = getattr(agent, 'wave_state', agent)
            if ws.emotion:
                emotions.append(ws.emotion.to_complex().mean(dim=-1, keepdim=True).real)
            else:
                emotions.append(torch.zeros(1))
        
        emotions = torch.cat(emotions, dim=0)  # [n_agents]
        n = len(agent_states)
        
        if emotions.ndim == 1:
            emotions = emotions.unsqueeze(1)  # [n_agents, 1]
        if emotions.shape[-1] < self.cfg.emotion_dim:
            emotions = torch.nn.functional.pad(emotions, (0, self.cfg.emotion_dim - emotions.shape[-1]))
        
        # 2. 情感传播 (确保2D: [n_agents, emotion_dim])
        emotions_2d = emotions.squeeze(1) if emotions.ndim == 3 else emotions
        propagated, prop_history = self.propagation_net.forward(emotions_2d, adjacency_matrix)
        
        # 3. 集体共鸣
        resonance_result = self.collective_resonance.forward(
            propagated.unsqueeze(1),  # [n_agents, 1, dim]
            adjacency_matrix,
            num_steps=self.cfg.resonance_steps
        )
        collective_emotion = resonance_result['collective_emotion']
        
        # 4. 涌现行为检测
        emergence_state = self.emergence_detector.process({
            'agent_states': agent_states,
            'environment': {}
        })
        
        # 5. 极化检测
        polarization = self.polarization_detector.detect(propagated)
        
        # 6. 集体记忆更新
        memory_result = {}
        if self.collective_memory:
            memories = []
            for agent in agent_states:
                ws = getattr(agent, 'wave_state', agent)
                if ws.memory_prototypes.shape[0] > 0:
                    mem = ws.memory_prototypes.mean(dim=0)
                    # 确保维度匹配
                    if mem.shape[0] < self.collective_memory.dim:
                        mem = torch.nn.functional.pad(mem, (0, self.collective_memory.dim - mem.shape[0]))
                    elif mem.shape[0] > self.collective_memory.dim:
                        mem = mem[:self.collective_memory.dim]
                    memories.append(mem)
            if memories:
                memory_result = self.collective_memory.update(memories)
        
        # 7. 创造力涌现检测
        creative_result = {}
        if self.creative_emergence:
            # 使用传播后的情感作为行为特征 (扩展维度)
            behaviors = propagated.repeat(1, self.creative_emergence.behavior_dim // propagated.shape[1] + 1)
            behaviors = behaviors[:, :self.creative_emergence.behavior_dim]
            behaviors = behaviors / (behaviors.norm(dim=1, keepdim=True) + 1e-10)
            creative_result = self.creative_emergence.detect_novelty(behaviors)
            # 生成创造性模式
            collective_mem_tensor = None
            if self.collective_memory and self.collective_memory.shared_prototypes.shape[0] > 0:
                collective_mem_tensor = self.collective_memory.shared_prototypes
            creative_pattern = self.creative_emergence.generate_creative_pattern(collective_mem_tensor)
            creative_result['creative_pattern'] = creative_pattern
            # 记录创造力率
            self.creative_emergence.step(creative_result['novelty_score'])
        
        # 8. 文化传播
        cultural_result = {}
        if self.cultural_transmission and adjacency_matrix is not None:
            cultural_result = self.cultural_transmission.transmit(adjacency_matrix, steps=2)
        
        # 9. 社会结构检测
        social_result = {}
        if self.social_structure and adjacency_matrix is not None:
            social_result = self.social_structure.detect_structure(adjacency_matrix)
        
        # 10. 反馈到个体 (集体情感调制)
        collective_emotion_val = collective_emotion.mean().item() if collective_emotion.ndim > 0 else collective_emotion.item()
        for i, agent in enumerate(agent_states):
            ws = getattr(agent, 'wave_state', agent)
            if i < propagated.shape[0]:
                # 更新情感诊断
                ws.emotion_diagnostics['collective_emotion'] = collective_emotion_val
                ws.emotion_diagnostics['emergence_strength'] = emergence_state['emergence_strength']
                ws.emotion_diagnostics['polarization'] = polarization['polarization_degree']
                # 更新社会角色
                if social_result and 'roles' in social_result:
                    ws.emotion_diagnostics['social_role'] = social_result['roles'][i]
                # 更新文化距离
                if cultural_result and 'displacement' in cultural_result:
                    ws.emotion_diagnostics['cultural_displacement'] = cultural_result['displacement']
        
        # 11. 记录指标
        metrics = {
            'collective_resonance': resonance_result['resonance_strength'],
            'emergence_strength': emergence_state['emergence_strength'],
            'polarization_degree': polarization['polarization_degree'],
            'behavior_mode': emergence_state['behavior_mode'],
            'emotion_consistency': emergence_state['emotion_consistency'],
        }
        # 扩展指标
        if creative_result:
            metrics['creativity_novelty'] = creative_result.get('novelty_score', 0.0)
            metrics['creativity_kl'] = creative_result.get('kl_divergence', 0.0)
        if cultural_result:
            metrics['cultural_transmission_rate'] = cultural_result.get('total_flow', 0.0)
            metrics['cultural_drift'] = cultural_result.get('drift_magnitude', 0.0)
        if social_result:
            metrics['hierarchy_depth'] = social_result.get('hierarchy_depth', 0)
            metrics['n_leaders'] = social_result.get('role_counts', {}).get('LEADER', 0)
            metrics['role_stability'] = social_result.get('role_stability', {}).get('mean_stability', 0.0)
        self.metrics_history.append(metrics)
        
        return {
            'collective_emotion': collective_emotion,
            'emergence_strength': emergence_state['emergence_strength'],
            'polarization': polarization,
            'resonance_result': resonance_result,
            'emergence_state': emergence_state,
            'memory_result': memory_result,
            'creative_result': creative_result,
            'cultural_result': cultural_result,
            'social_result': social_result,
            'metrics': metrics,
        }
    
    def get_metrics(self) -> Dict:
        """获取涌现指标"""
        if not self.metrics_history:
            return {}
        
        recent = self.metrics_history[-10:]
        result = {
            'avg_emergence_strength': sum(m['emergence_strength'] for m in recent) / len(recent),
            'avg_resonance': sum(m['collective_resonance'] for m in recent) / len(recent),
            'avg_polarization': sum(m['polarization_degree'] for m in recent) / len(recent),
            'current_behavior_mode': recent[-1]['behavior_mode'],
            'n_steps': len(self.metrics_history),
        }
        
        # 创造力指标
        if self.creative_emergence:
            creativity_trend = self.creative_emergence.get_creativity_trend()
            result['creativity_trend'] = creativity_trend['trend']
            result['creativity_avg_rate'] = creativity_trend['avg_rate']
        
        # 文化传播指标
        if self.cultural_transmission:
            cultural_metrics = self.cultural_transmission.get_metrics()
            result['mean_cultural_distance'] = cultural_metrics['mean_cultural_distance']
            result['cultural_transmission_rate'] = cultural_metrics['transmission_rate']
        
        # 社会结构指标
        if self.social_structure:
            social_metrics = self.social_structure.get_metrics()
            result['role_counts'] = social_metrics['role_counts']
            result['hierarchy_depth'] = social_metrics['hierarchy_depth']
            result['mean_hierarchy_depth'] = social_metrics['mean_hierarchy_depth']
        
        return result
