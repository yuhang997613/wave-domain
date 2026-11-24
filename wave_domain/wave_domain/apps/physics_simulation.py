"""
物理世界模拟场景 — 波域系统下的物理模拟

基于Agent的物理世界模拟场景:
- 群体集群: Boids-like 集群行为，使用波通信协调
- 捕食者-猎物: 捕食者-猎物动态，波函数感知
- 灾害响应: Agent响应环境灾害，协调救援
- 交通流: 基于Agent的交通模拟，波通信协调

每个场景使用波函数进行:
- 感知: Ψ_sense = 环境波函数
- 通信: Agent间通过波干涉共享信息
- 决策: 基于波状态的行动选择
"""

import torch
import numpy as np
import time
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from abc import ABC, abstractmethod

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.system import WaveDomainSystem
from wave_domain.pcu.shared_batch_nn import AgentState


# ============================================================
# 场景基类
# ============================================================

class PhysicsScenario(ABC):
    """物理模拟场景基类"""

    def __init__(self, name: str, n_agents: int, world_size: float = 10.0):
        self.name = name
        self.n_agents = n_agents
        self.world_size = world_size
        self.positions: Optional[torch.Tensor] = None  # [n_agents, 2]
        self.velocities: Optional[torch.Tensor] = None  # [n_agents, 2]
        self.metrics_history: List[Dict] = []
        self._step_count = 0

    @abstractmethod
    def init_positions(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """初始化位置和速度"""
        pass

    @abstractmethod
    def compute_forces(self, system: WaveDomainSystem) -> torch.Tensor:
        """计算每个Agent的力"""
        pass

    def update_positions(self, forces: torch.Tensor, dt: float = 0.1):
        """更新位置和速度"""
        max_force = 2.0
        forces = torch.clamp(forces, -max_force, max_force)

        self.velocities += forces * dt
        max_speed = 2.0
        speeds = torch.norm(self.velocities, dim=1, keepdim=True)
        self.velocities = torch.where(
            speeds > max_speed,
            self.velocities / speeds * max_speed,
            self.velocities
        )

        self.positions += self.velocities * dt

        # 边界环绕
        self.positions = torch.where(
            self.positions > self.world_size,
            self.positions - 2 * self.world_size,
            self.positions
        )
        self.positions = torch.where(
            self.positions < -self.world_size,
            self.positions + 2 * self.world_size,
            self.positions
        )

    def sync_to_system(self, system: WaveDomainSystem):
        """将场景位置同步到系统中的Agent"""
        agents = list(system.agents.values())
        for i, agent in enumerate(agents):
            if i < self.positions.shape[0]:
                pos = self.positions[i].tolist()
                agent.position = np.array([pos[0], pos[1], 0.0])

    def step(self, system: WaveDomainSystem, dt: float = 0.1) -> Dict:
        """执行一步模拟"""
        forces = self.compute_forces(system)
        self.update_positions(forces, dt)
        self.sync_to_system(system)
        self._step_count += 1

        metrics = self.collect_metrics(system)
        self.metrics_history.append(metrics)
        return metrics

    @abstractmethod
    def collect_metrics(self, system: WaveDomainSystem) -> Dict:
        """收集指标"""
        pass

    def get_summary(self) -> Dict:
        """获取场景摘要"""
        return {
            'name': self.name,
            'n_agents': self.n_agents,
            'n_steps': self._step_count,
            'metrics': self.metrics_history[-1] if self.metrics_history else {},
        }


# ============================================================
# 群体集群场景 (Boids)
# ============================================================

class FlockingScenario(PhysicsScenario):
    """
    群体集群场景 — Boids-like 集群行为

    使用波通信实现集群三规则:
    1. 分离 (Separation): 避免与邻居碰撞
    2. 对齐 (Alignment): 与邻居平均方向一致
    3. 凝聚 (Cohesion): 向邻居平均位置靠近

    波函数增强:
    - 波相干性用于邻居选择 (高相干 = 近邻)
    - 波相位用于方向编码
    - 波同步程度影响集群紧凑度

    验证指标:
    - 集群紧凑度 (平均距离)
    - 方向一致性 (速度相关性)
    - 集群大小分布
    """

    def __init__(self, n_agents: int = 30, world_size: float = 10.0,
                 separation_weight: float = 1.5, alignment_weight: float = 1.0,
                 cohesion_weight: float = 1.0, neighbor_radius: float = 3.0):
        super().__init__("Flocking", n_agents, world_size)
        self.separation_weight = separation_weight
        self.alignment_weight = alignment_weight
        self.cohesion_weight = cohesion_weight
        self.neighbor_radius = neighbor_radius

    def init_positions(self) -> Tuple[torch.Tensor, torch.Tensor]:
        self.positions = torch.randn(self.n_agents, 2) * (self.world_size * 0.3)
        self.velocities = torch.randn(self.n_agents, 2) * 0.5
        return self.positions, self.velocities

    def compute_forces(self, system: WaveDomainSystem) -> torch.Tensor:
        forces = torch.zeros(self.n_agents, 2)
        agents = list(system.agents.values())

        for i in range(self.n_agents):
            pos_i = self.positions[i]
            vel_i = self.velocities[i]

            neighbors = []
            neighbor_weights = []

            for j in range(self.n_agents):
                if i == j:
                    continue
                dist = torch.norm(self.positions[j] - pos_i)
                if dist < self.neighbor_radius:
                    # 波相干性增强: 高相干邻居权重更高
                    if i < len(agents) and j < len(agents):
                        if agents[i].wave_state.emotion is not None and agents[j].wave_state.emotion is not None:
                            coherence = agents[i].wave_state.emotion.coherence(
                                agents[j].wave_state.emotion
                            ).item()
                            weight = 0.5 + 0.5 * coherence
                        else:
                            weight = 1.0
                    else:
                        weight = 1.0

                    neighbors.append(j)
                    neighbor_weights.append(weight)

            if not neighbors:
                # 随机小扰动
                forces[i] = torch.randn(2) * 0.1
                continue

            weights = torch.tensor(neighbor_weights)
            weights = weights / (weights.sum() + 1e-10)

            # 1. 分离力: 远离太近的邻居
            separation = torch.zeros(2)
            for j_idx, j in enumerate(neighbors):
                diff = pos_i - self.positions[j]
                dist = torch.norm(diff)
                if dist > 0:
                    separation += (diff / dist) / (dist + 0.1) * weights[j_idx].item()
            separation *= self.separation_weight

            # 2. 对齐力: 匹配邻居平均速度
            alignment = torch.zeros(2)
            for j_idx, j in enumerate(neighbors):
                alignment += self.velocities[j] * weights[j_idx].item()
            alignment = (alignment / len(neighbors) - vel_i) * self.alignment_weight

            # 3. 凝聚力: 向邻居质心移动
            cohesion = torch.zeros(2)
            for j_idx, j in enumerate(neighbors):
                cohesion += self.positions[j] * weights[j_idx].item()
            cohesion = (cohesion / len(neighbors) - pos_i) * self.cohesion_weight

            forces[i] = separation + alignment + cohesion

            # 边界回避
            for dim in range(2):
                if abs(pos_i[dim]) > self.world_size * 0.8:
                    forces[i, dim] -= pos_i[dim] * 0.5

        return forces

    def collect_metrics(self, system: WaveDomainSystem) -> Dict:
        agents = list(system.agents.values())

        # 集群紧凑度: 平均成对距离
        if self.n_agents > 1:
            distances = []
            for i in range(min(self.n_agents, 50)):
                for j in range(i + 1, min(self.n_agents, 50)):
                    d = torch.norm(self.positions[i] - self.positions[j]).item()
                    distances.append(d)
            avg_distance = np.mean(distances)
        else:
            avg_distance = 0.0

        # 方向一致性: 速度方向相关性
        vel_norms = torch.norm(self.velocities, dim=1, keepdim=True)
        vel_normed = self.velocities / (vel_norms + 1e-10)
        alignment = float(torch.mean(torch.sum(vel_normed * vel_normed.mean(dim=0), dim=1)).item())

        # 波同步程度
        if agents:
            phases = np.array([agent.wave_state.phase for agent in agents])
            z = np.mean(np.exp(1j * phases))
            sync_order = float(np.abs(z))
        else:
            sync_order = 0.0

        return {
            'avg_distance': avg_distance,
            'alignment': alignment,
            'sync_order': sync_order,
            'n_agents': self.n_agents,
        }


# ============================================================
# 捕食者-猎物场景
# ============================================================

class PredatorPreyScenario(PhysicsScenario):
    """
    捕食者-猎物场景

    场景:
    - 捕食者: 追逐猎物，使用波函数感知猎物位置
    - 猎物: 逃离捕食者，使用波函数感知威胁
    - 波函数感知范围: 振幅衰减 = exp(-dist/σ)

    动态:
    - 捕食者速度略快于猎物
    - 猎物被捕获后重生
    - 波通信用于捕食者间协调围猎

    验证指标:
    - 捕食成功率
    - 种群平衡
    - 捕食者协调效率
    """

    def __init__(self, n_predators: int = 5, n_prey: int = 25,
                 world_size: float = 10.0, capture_radius: float = 0.5):
        super().__init__("PredatorPrey", n_predators + n_prey, world_size)
        self.n_predators = n_predators
        self.n_prey = n_prey
        self.capture_radius = capture_radius
        self.predator_speed = 1.5
        self.prey_speed = 1.2
        self.captures = 0
        self.prey_alive = torch.ones(n_prey, dtype=torch.bool)
        self.sense_range = 5.0

    def init_positions(self) -> Tuple[torch.Tensor, torch.Tensor]:
        total = self.n_predators + self.n_prey
        self.positions = torch.randn(total, 2) * (self.world_size * 0.4)
        self.velocities = torch.randn(total, 2) * 0.5
        return self.positions, self.velocities

    def compute_forces(self, system: WaveDomainSystem) -> torch.Tensor:
        total = self.n_agents
        forces = torch.zeros(total, 2)
        agents = list(system.agents.values())

        pred_pos = self.positions[:self.n_predators]
        prey_pos = self.positions[self.n_predators:]

        # ── 捕食者行为 ──
        for i in range(self.n_predators):
            pos_i = pred_pos[i]

            # 寻找最近的活猎物
            min_dist = float('inf')
            nearest_prey = None
            for j in range(self.n_prey):
                if not self.prey_alive[j]:
                    continue
                dist = torch.norm(prey_pos[j] - pos_i).item()
                if dist < min_dist:
                    min_dist = dist
                    nearest_prey = j

            if nearest_prey is not None and min_dist < self.sense_range:
                # 追逐猎物
                direction = prey_pos[nearest_prey] - pos_i
                direction = direction / (torch.norm(direction) + 1e-10)
                forces[i] = direction * self.predator_speed

                # 波通信: 向其他捕食者发送猎物位置
                if i < len(agents):
                    for k in range(self.n_predators):
                        if k != i and k < len(agents):
                            prey_wave = ComplexWaveTensor(
                                amplitude=torch.tensor([1.0 / (min_dist + 0.1)]),
                                phase=torch.tensor([float(torch.atan2(direction[1], direction[0]))])
                            )
                            agents[i].send_message(agents[k].id, prey_wave)
            else:
                # 随机搜索
                forces[i] = torch.randn(2) * 0.3

        # ── 猎物行为 ──
        for i in range(self.n_prey):
            if not self.prey_alive[i]:
                continue

            prey_idx = self.n_predators + i
            pos_i = prey_pos[i]

            # 感知所有捕食者
            escape_force = torch.zeros(2)
            for j in range(self.n_predators):
                diff = pos_i - pred_pos[j]
                dist = torch.norm(diff)
                if dist < self.sense_range:
                    # 逃离力: 距离越近力越大
                    escape_force += diff / (dist + 0.1) ** 2

            if torch.norm(escape_force) > 0:
                escape_force = escape_force / (torch.norm(escape_force) + 1e-10)
                forces[prey_idx] = escape_force * self.prey_speed
            else:
                # 随机移动
                forces[prey_idx] = torch.randn(2) * 0.3

                # 波通信: 猎物间共享威胁信息
                if prey_idx < len(agents):
                    for k in range(self.n_prey):
                        if k != i and self.prey_alive[k]:
                            target_idx = self.n_predators + k
                            if target_idx < len(agents):
                                alert_wave = ComplexWaveTensor(
                                    amplitude=torch.ones(1),
                                    phase=torch.tensor([float(np.pi)])  # π相位表示危险
                                )
                                agents[prey_idx].send_message(agents[target_idx].id, alert_wave)

        # ── 边界约束 ──
        for i in range(total):
            for dim in range(2):
                if abs(self.positions[i, dim]) > self.world_size:
                    forces[i, dim] -= self.positions[i, dim] * 0.5

        return forces

    def update_positions(self, forces: torch.Tensor, dt: float = 0.1):
        super().update_positions(forces, dt)

        # 检查捕食成功
        for i in range(self.n_predators):
            for j in range(self.n_prey):
                if not self.prey_alive[j]:
                    continue
                dist = torch.norm(self.positions[i] - self.positions[self.n_predators + j])
                if dist < self.capture_radius:
                    self.prey_alive[j] = False
                    self.captures += 1
                    # 猎物重生
                    self.positions[self.n_predators + j] = torch.randn(2) * (self.world_size * 0.4)
                    self.prey_alive[j] = True

    def collect_metrics(self, system: WaveDomainSystem) -> Dict:
        n_alive = int(self.prey_alive.sum().item())

        # 捕食-猎物距离比
        if self.n_predators > 0 and self.n_prey > 0:
            pred_center = self.positions[:self.n_predators].mean(dim=0)
            prey_center = self.positions[self.n_predators:].mean(dim=0)
            predator_prey_distance = float(torch.norm(pred_center - prey_center).item())
        else:
            predator_prey_distance = 0.0

        return {
            'n_alive': n_alive,
            'total_captures': self.captures,
            'predator_prey_distance': predator_prey_distance,
            'n_predators': self.n_predators,
            'n_prey': self.n_prey,
        }


# ============================================================
# 灾害响应场景
# ============================================================

class DisasterResponseScenario(PhysicsScenario):
    """
    灾害响应场景

    场景:
    - 环境中有灾害区域 (高温/危险)
    - Agent需要感知灾害、疏散、救援
    - 波通信用于协调救援行动

    Agent类型:
    - 响应者 (Responder): 主动接近灾害进行救援
    - 疏散者 (Evacuee): 远离灾害区域
    - 协调者 (Coordinator): 协调救援行动

    验证指标:
    - 疏散成功率
    - 救援效率
    - 响应时间
    """

    def __init__(self, n_agents: int = 30, world_size: float = 10.0,
                 n_disasters: int = 3, safe_radius: float = 1.0):
        super().__init__("DisasterResponse", n_agents, world_size)
        self.n_disasters = n_disasters
        self.safe_radius = safe_radius

        # 灾害位置和强度
        self.disaster_positions = torch.randn(n_disasters, 2) * (world_size * 0.3)
        self.disaster_intensity = torch.ones(n_disasters) * 3.0  # 初始强度
        self.disaster_radius = torch.ones(n_disasters) * 2.0

        # 安全区域
        self.safe_zones = torch.tensor([
            [-world_size * 0.7, -world_size * 0.7],
            [world_size * 0.7, world_size * 0.7],
            [-world_size * 0.7, world_size * 0.7],
        ])

        # Agent角色
        self.agent_roles: Dict[int, str] = {}
        self.evacuated = torch.zeros(n_agents, dtype=torch.bool)
        self.rescued = 0

    def init_positions(self) -> Tuple[torch.Tensor, torch.Tensor]:
        self.positions = torch.randn(self.n_agents, 2) * (self.world_size * 0.4)
        self.velocities = torch.zeros(self.n_agents, 2)

        # 分配角色: 20% 响应者, 70% 疏散者, 10% 协调者
        for i in range(self.n_agents):
            r = np.random.random()
            if r < 0.2:
                self.agent_roles[i] = 'responder'
            elif r < 0.9:
                self.agent_roles[i] = 'evacuee'
            else:
                self.agent_roles[i] = 'coordinator'

        return self.positions, self.velocities

    def compute_forces(self, system: WaveDomainSystem) -> torch.Tensor:
        forces = torch.zeros(self.n_agents, 2)
        agents = list(system.agents.values())

        for i in range(self.n_agents):
            if self.evacuated[i]:
                continue

            pos_i = self.positions[i]
            role = self.agent_roles.get(i, 'evacuee')

            # 计算灾害影响
            total_danger = torch.zeros(2)
            for d in range(self.n_disasters):
                diff = pos_i - self.disaster_positions[d]
                dist = torch.norm(diff)
                if dist < self.disaster_radius[d]:
                    # 危险力: 远离灾害
                    danger = self.disaster_intensity[d] / (dist + 0.1) ** 2
                    total_danger += diff / (dist + 0.1) * danger

            if role == 'evacuee':
                # 疏散者: 远离灾害，向安全区移动
                if torch.norm(total_danger) > 0:
                    forces[i] = -total_danger * 1.5
                else:
                    # 向最近的安全区移动
                    nearest_safe = self.safe_zones[0]
                    min_dist = torch.norm(pos_i - nearest_safe)
                    for sz in self.safe_zones[1:]:
                        d = torch.norm(pos_i - sz)
                        if d < min_dist:
                            min_dist = d
                            nearest_safe = sz
                    forces[i] = (nearest_safe - pos_i) * 0.3

                # 检查是否到达安全区
                for sz in self.safe_zones:
                    if torch.norm(pos_i - sz) < self.safe_radius:
                        self.evacuated[i] = True
                        break

            elif role == 'responder':
                # 响应者: 接近灾害，减少灾害强度
                nearest_disaster = 0
                min_dist = float('inf')
                for d in range(self.n_disasters):
                    dist = torch.norm(pos_i - self.disaster_positions[d])
                    if dist < min_dist:
                        min_dist = dist
                        nearest_disaster = d

                if min_dist < self.disaster_radius[nearest_disaster] * 2:
                    direction = self.disaster_positions[nearest_disaster] - pos_i
                    direction = direction / (torch.norm(direction) + 1e-10)
                    forces[i] = direction * 1.0
                else:
                    forces[i] = torch.randn(2) * 0.3

                # 波通信: 发送灾害信息
                if i < len(agents):
                    disaster_wave = ComplexWaveTensor(
                        amplitude=torch.tensor([1.0 / (min_dist + 0.1)]),
                        phase=torch.tensor([float(torch.atan2(
                            self.disaster_positions[nearest_disaster][1] - pos_i[1],
                            self.disaster_positions[nearest_disaster][0] - pos_i[0]
                        ))])
                    )
                    for j in range(self.n_agents):
                        if j != i and j < len(agents):
                            agents[i].send_message(agents[j].id, disaster_wave)

            elif role == 'coordinator':
                # 协调者: 在疏散者和响应者之间协调
                # 向中心移动，广播协调信息
                forces[i] = -pos_i * 0.1  # 向中心移动

                if i < len(agents):
                    coord_wave = ComplexWaveTensor(
                        amplitude=torch.ones(1),
                        phase=torch.zeros(1)
                    )
                    for j in range(self.n_agents):
                        if j != i and j < len(agents):
                            agents[i].send_message(agents[j].id, coord_wave)

        # 边界约束
        for i in range(self.n_agents):
            for dim in range(2):
                if abs(self.positions[i, dim]) > self.world_size:
                    forces[i, dim] -= self.positions[i, dim] * 0.5

        return forces

    def update_positions(self, forces: torch.Tensor, dt: float = 0.1):
        super().update_positions(forces, dt)

        # 响应者减少灾害强度
        for i in range(self.n_agents):
            if self.agent_roles.get(i) == 'responder':
                for d in range(self.n_disasters):
                    dist = torch.norm(self.positions[i] - self.disaster_positions[d])
                    if dist < self.disaster_radius[d]:
                        self.disaster_intensity[d] -= 0.05
                        self.disaster_intensity[d] = max(0.0, self.disaster_intensity[d].item())

    def collect_metrics(self, system: WaveDomainSystem) -> Dict:
        n_evacuated = int(self.evacuated.sum().item())
        n_evacuees = sum(1 for r in self.agent_roles.values() if r == 'evacuee')
        evacuation_rate = n_evacuated / max(n_evacuees, 1)

        total_intensity = float(self.disaster_intensity.sum().item())
        initial_intensity = self.n_disasters * 3.0
        disaster_control = 1.0 - total_intensity / initial_intensity

        return {
            'n_evacuated': n_evacuated,
            'evacuation_rate': evacuation_rate,
            'disaster_control': disaster_control,
            'total_intensity': total_intensity,
            'n_disasters': self.n_disasters,
        }


# ============================================================
# 交通流场景
# ============================================================

class TrafficFlowScenario(PhysicsScenario):
    """
    交通流场景

    场景:
    - Agent在道路上行驶 (从起点到终点)
    - 波通信用于协调速度和换道
    - 避免碰撞，保持交通流畅

    交通规则:
    - 保持安全距离
    - 波相位差表示速度差异
    - 高相干性Agent可以编队行驶

    验证指标:
    - 平均通行速度
    - 碰撞次数
    - 交通密度
    - 编队数量
    """

    def __init__(self, n_agents: int = 30, world_size: float = 10.0,
                 road_length: float = 10.0, safe_distance: float = 0.5):
        super().__init__("TrafficFlow", n_agents, world_size)
        self.road_length = road_length
        self.safe_distance = safe_distance
        self.n_lanes = 3
        self.lane_width = 0.8
        self.target_speed = 1.0

        # 每个Agent的目标位置
        self.targets = torch.ones(n_agents, 2) * world_size * 0.8
        self.targets[:, 1] = torch.linspace(-world_size * 0.5, world_size * 0.5, n_agents)

        self.collisions = 0
        self.arrivals = 0

    def init_positions(self) -> Tuple[torch.Tensor, torch.Tensor]:
        # Agent沿道路分布
        self.positions = torch.zeros(self.n_agents, 2)
        self.positions[:, 0] = torch.linspace(-self.road_length * 0.9, self.road_length * 0.5, self.n_agents)
        self.positions[:, 1] = torch.randn(self.n_agents) * 0.2  # 微小的车道偏移

        self.velocities = torch.zeros(self.n_agents, 2)
        self.velocities[:, 0] = self.target_speed * (0.5 + 0.5 * torch.rand(self.n_agents))
        return self.positions, self.velocities

    def compute_forces(self, system: WaveDomainSystem) -> torch.Tensor:
        forces = torch.zeros(self.n_agents, 2)
        agents = list(system.agents.values())

        for i in range(self.n_agents):
            pos_i = self.positions[i]
            vel_i = self.velocities[i]

            # 目标导向力
            direction = self.targets[i] - pos_i
            dist_to_target = torch.norm(direction)
            if dist_to_target > 0.1:
                direction = direction / dist_to_target
                forces[i] += direction * self.target_speed * 0.5

            # 前方车辆避碰
            front_force = torch.zeros(2)
            for j in range(self.n_agents):
                if i == j:
                    continue
                diff = self.positions[j] - pos_i
                dist = torch.norm(diff)

                # 前方车辆 (x方向)
                if diff[0] > 0 and abs(diff[1]) < self.lane_width:
                    if dist < self.safe_distance * 2:
                        # 减速
                        front_force[0] -= 1.0 / (dist + 0.1)

                # 侧向碰撞避免
                if dist < self.safe_distance:
                    front_force -= diff / (dist + 0.01) ** 2
                    self.collisions += 1 if dist < self.safe_distance * 0.3 else 0

            forces[i] += front_force

            # 波通信: 速度协调
            if i < len(agents):
                for j in range(self.n_agents):
                    if j != i and j < len(agents):
                        dist = torch.norm(self.positions[j] - pos_i)
                        if dist < 2.0:
                            # 编码速度差为波相位
                            speed_diff = self.velocities[i, 0] - self.velocities[j, 0]
                            speed_wave = ComplexWaveTensor(
                                amplitude=torch.tensor([1.0]),
                                phase=torch.tensor([float(speed_diff * np.pi)])
                            )
                            agents[i].send_message(agents[j].id, speed_wave)

                            # 速度协调: 向邻居速度靠拢
                            forces[i, 0] += speed_diff * 0.05

        # 保持速度在合理范围
        for i in range(self.n_agents):
            if self.velocities[i, 0] > self.target_speed * 1.5:
                forces[i, 0] -= 0.5
            if self.velocities[i, 0] < 0.1:
                forces[i, 0] += 0.5

        return forces

    def update_positions(self, forces: torch.Tensor, dt: float = 0.1):
        super().update_positions(forces, dt)

        # 检查到达
        for i in range(self.n_agents):
            if torch.norm(self.positions[i] - self.targets[i]) < 0.3:
                self.arrivals += 1
                # 重置到起点
                self.positions[i, 0] = -self.road_length * 0.9
                self.positions[i, 1] = torch.randn(1).item() * 0.2

    def collect_metrics(self, system: WaveDomainSystem) -> Dict:
        avg_speed = float(torch.norm(self.velocities, dim=1).mean().item())

        # 交通密度
        positions_sorted = self.positions[:, 0].sort().values
        if len(positions_sorted) > 1:
            gaps = (positions_sorted[1:] - positions_sorted[:-1]).abs()
            density = 1.0 / (gaps.mean().item() + 0.1)
        else:
            density = 0.0

        return {
            'avg_speed': avg_speed,
            'collisions': self.collisions,
            'arrivals': self.arrivals,
            'traffic_density': density,
            'n_agents': self.n_agents,
        }


# ============================================================
# 场景运行器
# ============================================================

class ScenarioRunner:
    """
    场景运行器

    运行物理模拟场景，收集指标:
    - 单场景运行
    - 多场景对比运行
    - 指标收集和汇总
    """

    def __init__(self):
        self.scenarios: Dict[str, PhysicsScenario] = {}
        self.results: Dict[str, Dict] = {}

    def add_scenario(self, scenario: PhysicsScenario):
        """添加场景"""
        self.scenarios[scenario.name] = scenario

    def run_scenario(self, name: str, system: WaveDomainSystem,
                     n_steps: int = 50, dt: float = 0.1,
                     verbose: bool = True) -> Dict:
        """
        运行单个场景

        Args:
            name: 场景名称
            system: WaveDomainSystem 实例
            n_steps: 运行步数
            dt: 时间步长
            verbose: 是否打印进度

        Returns:
            运行结果
        """
        if name not in self.scenarios:
            raise ValueError(f"Unknown scenario: {name}")

        scenario = self.scenarios[name]
        scenario.init_positions()
        scenario.sync_to_system(system)

        if verbose:
            print(f"\n--- 运行场景: {name} ---")
            print(f"  Agent数量: {scenario.n_agents}")
            print(f"  步数: {n_steps}")

        start_time = time.time()
        final_metrics = {}

        for step in range(n_steps):
            metrics = scenario.step(system, dt)
            final_metrics = metrics

            if verbose and (step + 1) % max(1, n_steps // 10) == 0:
                parts = [f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in metrics.items()]
                print(f"  Step {step + 1}/{n_steps} | {', '.join(parts[:5])}")

        elapsed = time.time() - start_time

        result = {
            'name': name,
            'n_steps': n_steps,
            'final_metrics': final_metrics,
            'metrics_history': scenario.metrics_history,
            'elapsed_time': elapsed,
            'summary': scenario.get_summary(),
        }
        self.results[name] = result

        if verbose:
            print(f"  完成: {elapsed:.2f}s")
            print(f"  最终指标: {final_metrics}")

        return result

    def run_all(self, system: WaveDomainSystem, n_steps: int = 50,
                dt: float = 0.1, verbose: bool = True) -> Dict[str, Dict]:
        """运行所有场景"""
        if verbose:
            print("=" * 60)
            print("  物理模拟场景运行器")
            print("=" * 60)

        for name in self.scenarios:
            self.run_scenario(name, system, n_steps, dt, verbose)

        return self.results

    def compare_results(self) -> Dict:
        """对比所有场景的结果"""
        comparison = {}
        for name, result in self.results.items():
            comparison[name] = result.get('final_metrics', {})
        return comparison

    def get_summary(self) -> Dict:
        """获取运行器摘要"""
        return {
            'n_scenarios': len(self.scenarios),
            'scenarios': list(self.scenarios.keys()),
            'results': {name: result.get('final_metrics', {})
                        for name, result in self.results.items()},
        }