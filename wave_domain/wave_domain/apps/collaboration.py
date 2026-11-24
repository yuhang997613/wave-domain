"""
多智能体协作 — 资源收集与群体涌现

任务: 智能体需要集体寻找并搬运资源到目标点。
核心机制:
- CollaborationEnv: 2D 网格世界，含资源、目标、障碍
- CollaborativeAgent: 智能体 (Scout/Transporter/Builder 三种角色)
- 波纠缠通信: 智能体通过波函数共享资源位置
- 集体奖励: 资源到达目标 → 全队获得奖励
- 涌现行为: 角色分配、任务分配、领导者涌现
- EpisodeRunner: 多回合实验追踪

数学:
  Ψ_comm = Σ_i α_i · Ψ_i (波叠加通信)
  coherence(Ψ_a, Ψ_b) > threshold → 信息共享成功
  reward = Σ_{r ∈ delivered} value(r) − λ · steps
"""

import torch
import numpy as np
import time
import math
import random
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict, Counter

from wave_domain.core.wave_tensor import ComplexWaveTensor


# ============================================================
# 角色定义
# ============================================================

class Role(Enum):
    """智能体角色 — 涌现式分配"""
    SCOUT = "scout"           # 侦察兵: 探索并定位资源
    TRANSPORTER = "transporter"  # 运输者: 搬运资源到目标
    BUILDER = "builder"       # 建造者: 在目标处构建 (消耗资源)
    LEADER = "leader"         # 领导者: 协调其他角色 (从涌现产生)


# ============================================================
# 协作环境
# ============================================================

class CollaborationEnv:
    """
    2D 网格协作环境

    元素:
    - grid: 二维网格 (0=空, 1=障碍, 2=资源, 3=目标)
    - resources: 资源集合 (位置, 价值, 状态)
    - goal: 目标位置
    - agents: 智能体字典
    """

    # 网格元素编码
    EMPTY = 0
    OBSTACLE = 1
    RESOURCE = 2
    GOAL = 3
    AGENT = 4

    def __init__(self,
                 grid_size: int = 12,
                 n_resources: int = 8,
                 n_obstacles: int = 8,
                 seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.grid_size = grid_size
        self.n_resources = n_resources
        self.n_obstacles = n_obstacles
        self.rng = np.random.default_rng(seed)

        # 初始化网格
        self.grid = np.zeros((grid_size, grid_size), dtype=np.int32)
        self.resources: Dict[int, Dict] = {}  # resource_id -> {pos, value, delivered}
        self.goal_pos: Tuple[int, int] = (grid_size - 1, grid_size - 1)
        self._next_resource_id = 0

        self._place_obstacles()
        self._place_resources()
        self._place_goal()

        # 智能体 (agent_id -> CollaborativeAgent)
        self.agents: Dict[int, "CollaborativeAgent"] = {}

        # 共享通信缓冲
        self.shared_wave: Optional[ComplexWaveTensor] = None
        self.shared_knowledge: Dict[int, Dict] = {}  # resource_id -> {pos, value, fidelity}

        # 步计数
        self.step_count = 0

    # ── 初始化辅助 ──

    def _place_obstacles(self):
        for _ in range(self.n_obstacles):
            for _try in range(50):
                r, c = int(self.rng.integers(0, self.grid_size)), int(self.rng.integers(0, self.grid_size))
                if self.grid[r, c] == self.EMPTY and (r, c) != (0, 0) and (r, c) != self.goal_pos:
                    self.grid[r, c] = self.OBSTACLE
                    break

    def _place_resources(self):
        for _ in range(self.n_resources):
            placed = False
            for _try in range(50):
                r, c = int(self.rng.integers(0, self.grid_size)), int(self.rng.integers(0, self.grid_size))
                if self.grid[r, c] == self.EMPTY:
                    self.grid[r, c] = self.RESOURCE
                    self.resources[self._next_resource_id] = {
                        "pos": (r, c),
                        "value": float(self.rng.uniform(1.0, 3.0)),
                        "delivered": False,
                        "carried_by": None,
                    }
                    self._next_resource_id += 1
                    placed = True
                    break
            if not placed:
                break

    def _place_goal(self):
        self.grid[self.goal_pos[0], self.goal_pos[1]] = self.GOAL

    # ── 注册智能体 ──

    def add_agent(self, agent: "CollaborativeAgent"):
        """注册智能体到环境"""
        self.agents[agent.agent_id] = agent
        agent.env = self

    # ── 移动与交互 ──

    def is_blocked(self, pos: Tuple[int, int]) -> bool:
        r, c = pos
        if r < 0 or r >= self.grid_size or c < 0 or c >= self.grid_size:
            return True
        return self.grid[r, c] == self.OBSTACLE

    def get_resource_at(self, pos: Tuple[int, int]) -> Optional[int]:
        for rid, info in self.resources.items():
            if not info["delivered"] and info["carried_by"] is None and info["pos"] == pos:
                return rid
        return None

    def step_agent(self, agent: "CollaborativeAgent") -> Dict:
        """
        单个智能体执行一步动作 (含感知 / 通信 / 移动 / 操作)

        Returns:
            步骤信息
        """
        info = {
            "agent_id": agent.agent_id,
            "action": "noop",
            "moved_to": agent.position,
            "communicated": 0,
            "delivered": None,
        }

        # 1) 感知
        perception = agent.perceive(self)

        # 2) 角色决策
        action = agent.decide(perception)
        info["action"] = action["name"]

        # 3) 波通信 (纠缠): 共享已知资源位置
        n_shared = self._wave_communicate(agent, perception)
        info["communicated"] = n_shared

        # 4) 执行动作
        if action["name"] == "move":
            new_pos = action["pos"]
            if not self.is_blocked(new_pos):
                # 离开一格, 更新智能体位置
                old_pos = agent.position
                self.grid[old_pos[0], old_pos[1]] = self.EMPTY
                agent.position = new_pos
                self.grid[new_pos[0], new_pos[1]] = self.AGENT
                info["moved_to"] = new_pos

                # 检查是否到达资源/目标
                self._check_position(agent, info)

        elif action["name"] == "pickup":
            rid = action.get("resource_id")
            if rid is not None and self.resources[rid]["carried_by"] is None:
                self.resources[rid]["carried_by"] = agent.agent_id
                agent.carrying = rid
                # 智能体能量变化
                agent.wave_state.amplitude = agent.wave_state.amplitude * 0.8 + 0.2

        elif action["name"] == "drop":
            rid = action.get("resource_id")
            if rid is not None and self.resources[rid]["carried_by"] == agent.agent_id:
                # 在目标处投放 = 交付
                if agent.position == self.goal_pos:
                    self.resources[rid]["delivered"] = True
                    self.resources[rid]["carried_by"] = None
                    agent.carrying = None
                    info["delivered"] = rid
                else:
                    self.resources[rid]["carried_by"] = None
                    self.resources[rid]["pos"] = agent.position
                    self.grid[agent.position[0], agent.position[1]] = self.RESOURCE
                    agent.carrying = None

        # 5) 角色自适应: 基于波函数振幅漂移角色
        agent.evolve_role()
        return info

    def _check_position(self, agent: "CollaborativeAgent", info: Dict):
        """智能体移动后检查是否拾取了资源"""
        if agent.carrying is not None:
            return
        rid = self.get_resource_at(agent.position)
        if rid is not None and agent.role in (Role.TRANSPORTER, Role.BUILDER, Role.LEADER):
            self.resources[rid]["carried_by"] = agent.agent_id
            agent.carrying = rid
            info["action"] = "pickup"
            info["delivered"] = None

    # ── 波纠缠通信 ──

    def _wave_communicate(self, agent: "CollaborativeAgent", perception: Dict) -> int:
        """
        波纠缠通信: 智能体通过波函数共享资源位置

        机制:
        - 智能体将已知资源位置编码为相位
        - 群体叠加形成共享波
        - 高相干性邻居可解码资源信息

        Returns:
            成功通信的智能体对数
        """
        if not agent.known_resources:
            return 0

        # 编码本地已知资源
        n_known = min(len(agent.known_resources), 16)
        resource_ids = list(agent.known_resources.keys())[:n_known]

        positions = []
        for rid in resource_ids:
            pos = agent.known_resources[rid]["pos"]
            positions.append(pos[0] * self.grid_size + pos[1])

        # 振幅 = 知识强度, 相位 = 资源位置编码
        amp = torch.tensor(
            [agent.known_resources[rid]["fidelity"] for rid in resource_ids],
            dtype=torch.float32
        )
        phase = torch.tensor(
            [p / (self.grid_size * self.grid_size) * 2 * math.pi for p in positions],
            dtype=torch.float32
        )

        local_wave = ComplexWaveTensor(amplitude=amp, phase=phase)

        # 群体叠加: 与共享波干涉
        if self.shared_wave is not None:
            try:
                self.shared_wave = self.shared_wave.interference_with(local_wave, alpha=0.7)
            except Exception:
                self.shared_wave = local_wave
        else:
            self.shared_wave = local_wave

        # 向高相干性邻居广播
        n_shared = 0
        for other in self.agents.values():
            if other.agent_id == agent.agent_id:
                continue
            try:
                if other.wave_state.amplitude.shape[0] != local_wave.amplitude.shape[0]:
                    other_aligned = ComplexWaveTensor(
                        amplitude=torch.ones(local_wave.amplitude.shape[0]) * 0.5,
                        phase=torch.zeros(local_wave.amplitude.shape[0]),
                    )
                else:
                    other_aligned = other.wave_state
                coh = local_wave.coherence(other_aligned).item()
            except Exception:
                coh = 0.5

            # 相干性 > 阈值时共享
            if coh > 0.3:
                for rid in resource_ids:
                    if rid not in other.known_resources:
                        other.known_resources[rid] = {
                            "pos": agent.known_resources[rid]["pos"],
                            "value": agent.known_resources[rid]["value"],
                            "fidelity": max(0.0, coh - 0.3),
                        }
                    else:
                        # 更新信息保真度
                        f = other.known_resources[rid]["fidelity"]
                        other.known_resources[rid]["fidelity"] = min(1.0, f + 0.1 * coh)
                n_shared += 1

        return n_shared

    # ── 全局信息 ──

    def get_state(self) -> Dict:
        """获取环境全局状态"""
        delivered = sum(1 for r in self.resources.values() if r["delivered"])
        total_value = sum(r["value"] for r in self.resources.values())
        delivered_value = sum(r["value"] for r in self.resources.values() if r["delivered"])
        return {
            "step": self.step_count,
            "n_resources": len(self.resources),
            "delivered": delivered,
            "total_value": total_value,
            "delivered_value": delivered_value,
            "completion": delivered / max(1, len(self.resources)),
            "value_completion": delivered_value / max(1e-9, total_value),
        }

    def reset(self):
        self.grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        self.resources.clear()
        self._next_resource_id = 0
        self.shared_wave = None
        self.shared_knowledge.clear()
        self._place_obstacles()
        self._place_resources()
        self._place_goal()
        for agent in self.agents.values():
            agent.reset()
        self.step_count = 0


# ============================================================
# 协作智能体
# ============================================================

class CollaborativeAgent:
    """
    协作智能体 — 带波状态的实体

    属性:
    - agent_id, role: 智能体标识与角色
    - position: 网格位置
    - wave_state: 波函数状态 (用于通信)
    - known_resources: 已知资源知识库
    - carrying: 当前携带的资源 ID
    - energy: 能量 (用于执行动作)
    """

    def __init__(self,
                 agent_id: int,
                 role: Role = Role.SCOUT,
                 start_pos: Tuple[int, int] = (0, 0),
                 wave_dim: int = 16):
        self.agent_id = agent_id
        self.role = role
        self.position = start_pos
        self.wave_dim = wave_dim
        # 每个智能体独立的波状态
        phase0 = np.random.uniform(0, 2 * math.pi, wave_dim)
        amp0 = np.ones(wave_dim) * 0.5
        self.wave_state = ComplexWaveTensor(
            amplitude=torch.tensor(amp0, dtype=torch.float32),
            phase=torch.tensor(phase0, dtype=torch.float32),
        )
        self.known_resources: Dict[int, Dict] = {}
        self.carrying: Optional[int] = None
        self.energy: float = 1.0
        self.env: Optional[CollaborationEnv] = None
        self.history: List[Dict] = []

    def reset(self):
        self.known_resources.clear()
        self.carrying = None
        self.energy = 1.0

    # ── 感知 ──

    def perceive(self, env: CollaborationEnv) -> Dict:
        """感知环境: 视野内 (半径 3) 的实体"""
        r, c = self.position
        vision_radius = 3
        r_lo, r_hi = max(0, r - vision_radius), min(env.grid_size, r + vision_radius + 1)
        c_lo, c_hi = max(0, c - vision_radius), min(env.grid_size, c + vision_radius + 1)

        seen_resources: List[int] = []
        seen_obstacles: List[Tuple[int, int]] = []
        goal_visible = False

        for rr in range(r_lo, r_hi):
            for cc in range(c_lo, c_hi):
                if env.grid[rr, cc] == env.RESOURCE:
                    rid = env.get_resource_at((rr, cc))
                    if rid is not None:
                        seen_resources.append(rid)
                elif env.grid[rr, cc] == env.OBSTACLE:
                    seen_obstacles.append((rr, cc))
                elif env.grid[rr, cc] == env.GOAL:
                    goal_visible = True

        # 更新本地知识
        for rid in seen_resources:
            if rid not in self.known_resources:
                self.known_resources[rid] = {
                    "pos": env.resources[rid]["pos"],
                    "value": env.resources[rid]["value"],
                    "fidelity": 1.0,
                }

        return {
            "position": self.position,
            "goal_visible": goal_visible,
            "seen_resources": seen_resources,
            "seen_obstacles": seen_obstacles,
            "carrying": self.carrying,
            "n_known": len(self.known_resources),
        }

    # ── 决策 ──

    def decide(self, perception: Dict) -> Dict:
        """
        基于角色 + 感知 + 波状态做决策

        角色行为策略:
        - SCOUT: 探索未知区域 / 向未访问资源移动
        - TRANSPORTER: 拾取资源 → 运到目标
        - BUILDER: 携带资源到目标 → 构建 (消耗)
        - LEADER: 协调其他智能体 (移动到低密度区域)
        """
        r, c = self.position

        # 角色特定行为
        if self.carrying is not None and self.role in (Role.TRANSPORTER, Role.BUILDER, Role.LEADER):
            # 携带资源 → 移向目标
            if perception["goal_visible"] or self._knows_goal_position():
                next_pos = self._step_toward(self.position, self.env.goal_pos)
                return {"name": "move", "pos": next_pos}
            else:
                # 不知道目标, 随机游走
                return self._random_move()
        elif self.carrying is None and self.role in (Role.TRANSPORTER, Role.BUILDER, Role.LEADER):
            # 未携带, 有已知资源 → 拾取最近的
            if self.known_resources:
                best = self._nearest_resource()
                if best is not None:
                    target_pos = self.known_resources[best]["pos"]
                    next_pos = self._step_toward(self.position, target_pos)
                    if next_pos == self.position:
                        # 已经在资源格子上
                        return {"name": "pickup", "resource_id": best}
                    return {"name": "move", "pos": next_pos}
                else:
                    return self._random_move()
            else:
                return self._random_move()
        else:
            # SCOUT: 探索 + 记录资源
            if perception["seen_resources"]:
                # 记录后继续探索
                return self._explore_move()
            return self._explore_move()

    def _knows_goal_position(self) -> bool:
        return True  # 所有智能体已知目标位置 (硬编码)

    def _nearest_resource(self) -> Optional[int]:
        if not self.known_resources:
            return None
        best_rid = None
        best_dist = float("inf")
        for rid, info in self.known_resources.items():
            r = self.env.resources[rid]
            if r["delivered"] or r["carried_by"] is not None:
                continue
            d = abs(self.position[0] - info["pos"][0]) + abs(self.position[1] - info["pos"][1])
            if d < best_dist:
                best_dist = d
                best_rid = rid
        return best_rid

    def _step_toward(self, start: Tuple[int, int], end: Tuple[int, int]) -> Tuple[int, int]:
        """Bresenham 一步: 向 end 方向移动 1 格 (避开障碍)"""
        dr = np.sign(end[0] - start[0])
        dc = np.sign(end[1] - start[1])

        # 尝试优先方向
        candidates = []
        if dr != 0 and dc != 0:
            candidates.append((start[0] + dr, start[1] + dc))
        if dr != 0:
            candidates.append((start[0] + dr, start[1]))
        if dc != 0:
            candidates.append((start[0], start[1] + dc))
        candidates.append(start)  # 兜底

        for cand in candidates:
            if not self.env.is_blocked(cand):
                return cand
        return start

    def _random_move(self) -> Dict:
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        random.shuffle(dirs)
        for dr, dc in dirs:
            cand = (self.position[0] + dr, self.position[1] + dc)
            if not self.env.is_blocked(cand):
                return {"name": "move", "pos": cand}
        return {"name": "move", "pos": self.position}

    def _explore_move(self) -> Dict:
        """Scout 探索: 朝最近未知区域移动"""
        # 简化: 选一个目标, 朝其移动
        if not self.known_resources:
            return self._random_move()

        # 寻找最远已知资源 (即探索方向)
        farthest = None
        max_d = -1
        for rid, info in self.known_resources.items():
            d = abs(self.position[0] - info["pos"][0]) + abs(self.position[1] - info["pos"][1])
            if d > max_d:
                max_d = d
                farthest = info["pos"]
        if farthest is None:
            return self._random_move()
        return {"name": "move", "pos": self._step_toward(self.position, farthest)}

    # ── 角色涌现 ──

    def evolve_role(self):
        """
        角色自适应: 基于波振幅 + 行为历史动态调整角色

        规则:
        - 高振幅 (信息量大) + 协作经验多 → LEADER
        - 高搬运率 → TRANSPORTER
        - 高探索率 (新发现多) → SCOUT
        - 在目标处多 → BUILDER
        """
        if self.env is None:
            return
        amp_mean = self.wave_state.amplitude.mean().item()
        # 简单启发: 振幅高且拥有最多资源知识 → 领导者
        if amp_mean > 0.8 and len(self.known_resources) >= self.env.n_resources * 0.6:
            self.role = Role.LEADER
        # 领导者角色可放下 (低能量)
        elif self.energy < 0.3 and self.role == Role.LEADER:
            self.role = Role.SCOUT
        # 能量随步衰减
        self.energy = max(0.0, self.energy - 0.001)

    # ── 表征 ──

    def __repr__(self):
        return f"Agent({self.agent_id}, role={self.role.value}, pos={self.position})"


# ============================================================
# 回合运行器
# ============================================================

class EpisodeRunner:
    """
    回合运行器: 运行 N 个回合, 追踪成功率、角色分布、通信成本

    输出指标:
    - success_rate: 资源完成率
    - role_distribution: 角色分布演化
    - communication_cost: 通信代价
    - episode_rewards: 每回合奖励
    - leader_emergence: 领导者涌现次数
    """

    def __init__(self,
                 n_episodes: int = 5,
                 max_steps_per_episode: int = 60,
                 n_agents: int = 6,
                 grid_size: int = 10,
                 n_resources: int = 6,
                 seed: Optional[int] = None):
        self.n_episodes = n_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.n_agents = n_agents
        self.grid_size = grid_size
        self.n_resources = n_resources
        self.seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def _build_env(self) -> CollaborationEnv:
        env = CollaborationEnv(
            grid_size=self.grid_size,
            n_resources=self.n_resources,
            n_obstacles=self.grid_size,
            seed=self.seed,
        )
        # 在 (0,0) 周围放置智能体
        positions = [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)]
        roles = [Role.SCOUT, Role.TRANSPORTER, Role.BUILDER, Role.SCOUT, Role.TRANSPORTER, Role.SCOUT]
        for i in range(self.n_agents):
            pos = positions[i % len(positions)]
            role = roles[i % len(roles)]
            agent = CollaborativeAgent(agent_id=i, role=role, start_pos=pos)
            env.add_agent(agent)
        return env

    def run(self, verbose: bool = True) -> Dict:
        """
        运行 N 个回合

        Returns:
            汇总统计字典
        """
        all_results = []
        role_history: List[Dict[str, int]] = []
        leader_episodes = 0
        total_comm = 0

        for ep in range(self.n_episodes):
            env = self._build_env()
            ep_reward = 0.0
            ep_comm = 0
            delivered_first_step = None

            for step in range(self.max_steps_per_episode):
                # 随机顺序执行
                agent_ids = list(env.agents.keys())
                random.shuffle(agent_ids)
                for aid in agent_ids:
                    agent = env.agents[aid]
                    info = env.step_agent(agent)
                    ep_comm += info["communicated"]

                    # 奖励: 资源到达目标
                    if info["delivered"] is not None:
                        rid = info["delivered"]
                        value = env.resources[rid]["value"]
                        ep_reward += value
                        if delivered_first_step is None:
                            delivered_first_step = step

                env.step_count += 1

            # 回合结果
            state = env.get_state()
            success = state["completion"] >= 0.5  # 完成 50% 即视为成功
            if success:
                pass

            # 角色分布
            rd = Counter(a.role.value for a in env.agents.values())
            role_history.append(dict(rd))

            # 领导者涌现检测
            if rd.get("leader", 0) > 0:
                leader_episodes += 1

            total_comm += ep_comm

            all_results.append({
                "episode": ep,
                "reward": ep_reward,
                "completion": state["completion"],
                "value_completion": state["value_completion"],
                "delivered": state["delivered"],
                "first_delivery_step": delivered_first_step,
                "n_steps_used": env.step_count,
                "communication": ep_comm,
                "success": success,
                "role_dist": dict(rd),
            })

            if verbose:
                print(f"  Episode {ep + 1}/{self.n_episodes}: "
                      f"reward={ep_reward:.2f}, completion={state['completion']:.0%}, "
                      f"success={success}, comm={ep_comm}, "
                      f"roles={dict(rd)}")

        # 汇总
        rewards = [r["reward"] for r in all_results]
        completions = [r["completion"] for r in all_results]
        successes = sum(1 for r in all_results if r["success"])
        avg_comm = total_comm / max(1, self.n_episodes)
        avg_role_dist = {
            r: float(np.mean([rd.get(r, 0) for rd in role_history]))
            for r in [role.value for role in Role]
        }

        summary = {
            "n_episodes": self.n_episodes,
            "success_rate": successes / max(1, self.n_episodes),
            "avg_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "avg_completion": float(np.mean(completions)),
            "avg_communication_cost": avg_comm,
            "leader_emergence_rate": leader_episodes / max(1, self.n_episodes),
            "role_distribution": avg_role_dist,
            "episodes": all_results,
        }
        return summary
