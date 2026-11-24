"""
波域调度器 — 全局资源调度

整合:
- Wave-MoE 域分配
- CPBL 中枢调度
- PCU 资源分配
- 负载均衡
"""

import math
import time
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

from wave_domain.core.config import SchedulerConfig


# ---------------------------------------------------------------------------
# Expert Domain Enum
# ---------------------------------------------------------------------------

class ExpertDomain(Enum):
    """Wave-MoE 专家域"""
    COGNITION = "cognition"
    EMOTION = "emotion"
    COMMUNICATION = "communication"
    PHYSICS = "physics"


# ---------------------------------------------------------------------------
# Oscillation Pattern Enum
# ---------------------------------------------------------------------------

class OscillationPattern(Enum):
    """CPBL 振荡模式"""
    ALPHA = "alpha"      # 8-12 Hz   — 放松/探索
    BETA = "beta"        # 13-30 Hz  — 活跃/执行
    GAMMA = "gamma"      # 30-70 Hz  — 高认知/涌现
    DELTA = "delta"      # 0.5-4 Hz  — 休眠/维护


# ---------------------------------------------------------------------------
# Scheduling Mode Enum
# ---------------------------------------------------------------------------

class SchedulingMode(Enum):
    """调度模式"""
    EXPLORE = "explore"
    EXECUTE = "execute"
    EMERGE = "emerge"
    MAINTAIN = "maintain"


# Pattern → SchedulingMode 映射
PATTERN_TO_MODE: Dict[OscillationPattern, SchedulingMode] = {
    OscillationPattern.ALPHA: SchedulingMode.EXPLORE,
    OscillationPattern.BETA: SchedulingMode.EXECUTE,
    OscillationPattern.GAMMA: SchedulingMode.EMERGE,
    OscillationPattern.DELTA: SchedulingMode.MAINTAIN,
}

# Pattern → Hz 范围
PATTERN_FREQ_RANGE: Dict[OscillationPattern, Tuple[float, float]] = {
    OscillationPattern.ALPHA: (8.0, 12.0),
    OscillationPattern.BETA: (13.0, 30.0),
    OscillationPattern.GAMMA: (30.0, 70.0),
    OscillationPattern.DELTA: (0.5, 4.0),
}


# ---------------------------------------------------------------------------
# ResourceAllocation (Enhanced)
# ---------------------------------------------------------------------------

@dataclass
class ResourceAllocation:
    """资源分配结果"""
    agent_id: int
    n_pcu: int
    priority: float
    allocation_type: str  # "cognition", "communication", "emergence"

    # Enhanced fields
    memory_budget: float = 0.0
    compute_budget: float = 0.0
    priority_decay: float = 0.0       # time-based priority decay rate
    creation_time: float = 0.0         # timestamp of allocation creation
    fairness_score: float = 1.0        # fairness score (1.0 = perfectly fair)

    def decay_priority(self, current_time: float) -> float:
        """Apply time-based priority decay.

        priority(t) = priority_0 * exp(-decay_rate * (t - t0))
        """
        if self.creation_time <= 0:
            return self.priority
        elapsed = max(0.0, current_time - self.creation_time)
        return self.priority * math.exp(-self.priority_decay * elapsed)

    def get_effective_priority(self, current_time: float) -> float:
        """Effective priority after decay applied."""
        return self.decay_priority(current_time)


# ---------------------------------------------------------------------------
# WaveMoE — Wave Mixture of Experts
# ---------------------------------------------------------------------------

@dataclass
class WaveFeatures:
    """波特征向量"""
    frequency: float = 0.0
    amplitude: float = 0.0
    phase: float = 0.0
    coherence: float = 0.0     # 波相干性
    energy: float = 0.0        # 波能量

    def to_vector(self) -> List[float]:
        return [self.frequency, self.amplitude, self.phase,
                self.coherence, self.energy]


class WaveMoE:
    """波混合专家路由器

    根据波特征（频率、振幅、相位模式）将波函数路由到专家域。
    - 4 个专家域: COGNITION, EMOTION, COMMUNICATION, PHYSICS
    - 门控网络: 波特征与专家原型的 softmax 相似度
    - Top-K 路由: 每个波路由到 top-2 专家
    """

    N_EXPERTS = 4
    FEATURE_DIM = 5  # frequency, amplitude, phase, coherence, energy

    # 每个专家域的波特征原型 (归一化后的理想特征向量)
    EXPERT_PROTOTYPES: Dict[ExpertDomain, List[float]] = {
        ExpertDomain.COGNITION:     [0.8, 0.7, 0.5, 0.9, 0.8],  # 高频、高相干、高能量
        ExpertDomain.EMOTION:       [0.3, 0.9, 0.7, 0.4, 0.6],  # 中低频、高振幅、中高相位
        ExpertDomain.COMMUNICATION: [0.6, 0.5, 0.3, 0.7, 0.5],  # 中频、中振幅、高相干
        ExpertDomain.PHYSICS:       [0.2, 0.4, 0.2, 0.3, 0.4],  # 低频、低振幅、低相干
    }

    def __init__(self, top_k: int = 2, temperature: float = 1.0):
        self.top_k = top_k
        self.temperature = temperature
        self.expert_usage: Dict[ExpertDomain, int] = {d: 0 for d in ExpertDomain}

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """计算两个向量的余弦相似度"""
        dot = sum(ai * bi for ai, bi in zip(a, b))
        norm_a = math.sqrt(sum(ai * ai for ai in a))
        norm_b = math.sqrt(sum(bi * bi for bi in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    @staticmethod
    def _softmax(scores: List[float]) -> List[float]:
        """Softmax with temperature"""
        max_score = max(scores)
        exps = [math.exp((s - max_score) / 1.0) for s in scores]  # temperature implicitly
        total = sum(exps)
        return [e / total for e in exps]

    def _gating(self, features: WaveFeatures) -> Dict[ExpertDomain, float]:
        """门控网络: 计算波特征与每个专家的相似度 → softmax"""
        fvec = features.to_vector()
        raw_scores = []
        domains = list(ExpertDomain)
        for domain in domains:
            proto = self.EXPERT_PROTOTYPES[domain]
            sim = self._cosine_similarity(fvec, proto)
            raw_scores.append(sim)

        probs = self._softmax(
            [s / max(1e-8, self.temperature) for s in raw_scores]
        )
        return {domains[i]: probs[i] for i in range(len(domains))}

    def route(self, features: WaveFeatures) -> List[Tuple[ExpertDomain, float]]:
        """Top-K 路由: 返回 top-K 专家及其权重

        Args:
            features: 波特征

        Returns:
            [(expert_domain, routing_weight), ...] 按权重降序排列
        """
        gating = self._gating(features)
        sorted_experts = sorted(gating.items(), key=lambda x: x[1], reverse=True)
        top = sorted_experts[:self.top_k]

        # Normalize top-K weights to sum to 1
        total_w = sum(w for _, w in top)
        if total_w > 0:
            top = [(d, w / total_w) for d, w in top]

        # Update usage stats
        for domain, _ in top:
            self.expert_usage[domain] += 1

        return top

    def get_expert_weights(self, features: WaveFeatures) -> Dict[ExpertDomain, float]:
        """获取所有专家的完整权重（用于精细分配）"""
        return self._gating(features)

    def get_usage_stats(self) -> Dict[str, int]:
        """获取专家使用统计"""
        return {d.value: self.expert_usage[d] for d in ExpertDomain}


# ---------------------------------------------------------------------------
# CPBLScheduler — Central Pattern Based Learning Scheduler
# ---------------------------------------------------------------------------

@dataclass
class OscillationState:
    """单个振荡器状态"""
    pattern: OscillationPattern
    freq_hz: float           # Hz
    amplitude: float         # 0.0 ~ 1.0
    phase: float             # 弧度 0 ~ 2π
    coupling_weight: float   # 与其他振荡器的耦合权重


class CPBLScheduler:
    """中枢模式生成器调度器 (Central Pattern Based Learning)

    实现基于节律的调度:
    - 4 种振荡模式: alpha (8-12Hz), beta (13-30Hz), gamma (30-70Hz), delta (0.5-4Hz)
    - 每种模式映射到不同的调度模式
    - 锁相环 (PLL) 同步系统时钟
    """

    def __init__(self, dt: float = 0.01):
        self.dt = dt
        self.t = 0.0  # 内部时间

        # 初始化 4 个振荡器
        self.oscillators: Dict[OscillationPattern, OscillationState] = {}
        defaults = [
            (OscillationPattern.ALPHA, 10.0, 0.7),
            (OscillationPattern.BETA, 20.0, 0.9),
            (OscillationPattern.GAMMA, 50.0, 0.6),
            (OscillationPattern.DELTA, 2.0, 0.4),
        ]
        for pattern, freq, amp in defaults:
            self.oscillators[pattern] = OscillationState(
                pattern=pattern,
                freq_hz=freq,
                amplitude=amp,
                phase=0.0,
                coupling_weight=0.3,
            )

        # PLL 参数
        self.pll_phase_error = 0.0
        self.pll_gain = 0.1       # PLL 增益
        self.pll_integrator = 0.0  # PLL 积分器

    def update_phase(self) -> Dict[OscillationPattern, float]:
        """更新所有振荡器相位（一步推进）"""
        phases: Dict[OscillationPattern, float] = {}

        for pattern, osc in self.oscillators.items():
            # 基础相位推进: Δφ = 2π * f * dt
            delta_phase = 2.0 * math.pi * osc.freq_hz * self.dt

            # 耦合项: 与其他振荡器的相位耦合
            coupling_sum = 0.0
            for other_pattern, other_osc in self.oscillators.items():
                if other_pattern is not pattern:
                    phase_diff = math.sin(other_osc.phase - osc.phase)
                    coupling_sum += phase_diff

            coupling_term = osc.coupling_weight * coupling_sum

            # PLL 校正
            pll_correction = self.pll_gain * self.pll_phase_error

            # 更新相位（带耦合和 PLL 校正）
            osc.phase = (osc.phase + delta_phase + coupling_term + pll_correction) % (2.0 * math.pi)
            phases[pattern] = osc.phase

        self.t += self.dt
        return phases

    def sync_with_clock(self, system_time: Optional[float] = None) -> None:
        """锁相环同步: 将内部振荡器与系统时钟同步

        使用 PLL 结构:
            phase_error = system_phase - internal_phase
            correction = Kp * error + Ki * ∫error
        """
        if system_time is None:
            system_time = time.time()

        # 以 alpha 振荡器为参考与系统时钟对齐
        alpha = self.oscillators[OscillationPattern.ALPHA]
        system_phase = (2.0 * math.pi * system_time * alpha.freq_hz) % (2.0 * math.pi)
        internal_phase = alpha.phase

        # 相位误差
        raw_error = system_phase - internal_phase
        # 将误差归一化到 [-π, π]
        self.pll_phase_error = math.atan2(
            math.sin(raw_error), math.cos(raw_error)
        )

        # PI 控制器
        self.pll_integrator += self.pll_phase_error * self.dt
        # 校正量将在下一次 update_phase 中应用

    def get_current_pattern(self) -> OscillationPattern:
        """获取当前主导振荡模式（振幅最大的模式）"""
        # 考虑当前相位下的实际振幅: amplitude * sin(phase)
        effective_amps = {}
        for pattern, osc in self.oscillators.items():
            effective_amps[pattern] = osc.amplitude * abs(math.sin(osc.phase))

        return max(effective_amps, key=effective_amps.get)

    def get_scheduling_mode(self) -> SchedulingMode:
        """根据当前主导振荡模式获取调度模式"""
        pattern = self.get_current_pattern()
        return PATTERN_TO_MODE[pattern]

    def get_all_phases(self) -> Dict[str, float]:
        """获取所有振荡器当前相位"""
        return {
            pat.value: math.degrees(osc.phase)
            for pat, osc in self.oscillators.items()
        }

    def set_coupling(self, pattern: OscillationPattern, weight: float) -> None:
        """设置指定振荡器的耦合权重"""
        if pattern in self.oscillators:
            self.oscillators[pattern].coupling_weight = max(0.0, min(1.0, weight))


# ---------------------------------------------------------------------------
# WaveDomainScheduler (Enhanced)
# ---------------------------------------------------------------------------

@dataclass
class AgentLoadInfo:
    """Agent 负载信息"""
    agent_id: int
    pcu_allocated: int
    pcu_used: int
    utilization: float
    effective_priority: float


class WaveDomainScheduler:
    """
    全域波域调度器

    职责:
    1. PCU资源分配
    2. 任务优先级调度
    3. 负载均衡
    4. 动态调整
    5. Wave-MoE 专家路由 (子模块)
    6. CPBL 节律调度 (子模块)
    """

    def __init__(self, cfg: SchedulerConfig):
        self.cfg = cfg
        self.n_pcu_total = 10000
        self.allocations: Dict[int, ResourceAllocation] = {}
        self.agent_usage: Dict[int, int] = {}  # agent_id → actual PCU used

        # 子模块
        self.moe = WaveMoE(top_k=2)
        self.cpbl = CPBLScheduler(dt=0.01)

        # 公平性追踪
        self.agent_allocation_history: Dict[int, List[float]] = {}
        self.start_time = time.time()

    # --- 原有方法 ---

    def adjust(self, system_state: Any) -> List[ResourceAllocation]:
        """
        动态调整资源分配

        Args:
            system_state: 系统当前状态

        Returns:
            新的资源分配列表
        """
        allocations = []

        # 获取metrics
        metrics = getattr(system_state, 'metrics', {})
        emergence_strength = metrics.get('emergence_strength', 0.5)
        sync_order = metrics.get('sync_order', 0.5)

        # 调整策略
        # 高涌现: 分配更多资源给认知
        # 低同步: 分配更多资源给通信
        if emergence_strength > 0.7:
            allocation_type = "cognition"
        elif sync_order < 0.5:
            allocation_type = "communication"
        else:
            allocation_type = "emergence"

        # 简化的分配
        now = time.time()
        new_alloc = ResourceAllocation(
            agent_id=-1,  # 全局
            n_pcu=min(self.n_pcu_total, int(self.n_pcu_total * self.cfg.target_utilization)),
            priority=1.0,
            allocation_type=allocation_type,
            creation_time=now,
        )
        allocations.append(new_alloc)

        return allocations

    def allocate_for_agent(self, agent_id: int,
                           priority: float = 0.5) -> ResourceAllocation:
        """为单个Agent分配资源"""
        n_pcu = max(
            self.cfg.min_pcu_per_task,
            min(self.cfg.max_pcu_per_task, int(self.n_pcu_total * priority / 100))
        )

        now = time.time()
        allocation = ResourceAllocation(
            agent_id=agent_id,
            n_pcu=n_pcu,
            priority=priority,
            allocation_type="cognition",
            memory_budget=n_pcu * 64.0,
            compute_budget=n_pcu * 10.0,
            priority_decay=0.01,
            creation_time=now,
        )
        self.allocations[agent_id] = allocation
        return allocation

    def get_statistics(self) -> Dict:
        """获取调度统计"""
        return {
            "n_allocations": len(self.allocations),
            "total_pcu_allocated": sum(a.n_pcu for a in self.allocations.values()),
        }

    # --- 新增方法 ---

    def schedule_batch(self,
                       agents: List[Tuple[int, float]],
                       wave_features: Optional[Dict[int, WaveFeatures]] = None
                       ) -> List[ResourceAllocation]:
        """批量调度多个 Agent

        Args:
            agents: [(agent_id, base_priority), ...]
            wave_features: {agent_id: WaveFeatures} 用于 WaveMoE 路由

        Returns:
            ResourceAllocation 列表
        """
        if not agents:
            return []

        # 1. CPBL 推进并以当前节律模式调整调度策略
        self.cpbl.update_phase()
        scheduling_mode = self.cpbl.get_scheduling_mode()

        # 模式 → 分配策略权重
        mode_weights = {
            SchedulingMode.EXPLORE:  {"cognition": 0.3, "emotion": 0.3, "communication": 0.3, "physics": 0.1},
            SchedulingMode.EXECUTE: {"cognition": 0.5, "emotion": 0.1, "communication": 0.2, "physics": 0.2},
            SchedulingMode.EMERGE:  {"cognition": 0.6, "emotion": 0.2, "communication": 0.1, "physics": 0.1},
            SchedulingMode.MAINTAIN: {"cognition": 0.1, "emotion": 0.1, "communication": 0.1, "physics": 0.7},
        }
        weights = mode_weights.get(scheduling_mode, mode_weights[SchedulingMode.EXECUTE])

        now = time.time()
        results: List[ResourceAllocation] = []
        total_pcu_available = self.n_pcu_total - sum(a.n_pcu for a in self.allocations.values())

        # 按基础优先级排序
        sorted_agents = sorted(agents, key=lambda x: x[1], reverse=True)

        for rank, (agent_id, base_priority) in enumerate(sorted_agents):
            # 2. WaveMoE 路由: 确定域名
            allocation_type = "cognition"
            if wave_features and agent_id in wave_features:
                feats = wave_features[agent_id]
                top_experts = self.moe.route(feats)
                if top_experts:
                    allocation_type = top_experts[0][0].value

            # 3. 根据节律模式修正优先级
            mode_bonus = {
                SchedulingMode.EXPLORE: 1.2,
                SchedulingMode.EXECUTE: 1.0,
                SchedulingMode.EMERGE: 1.5,
                SchedulingMode.MAINTAIN: 0.8,
            }
            effective_priority = base_priority * mode_bonus.get(scheduling_mode, 1.0)

            # 4. 公平性因子: 分配少的 agent 获得优先级提升
            fairness_factor = self._compute_fairness_factor(agent_id)
            effective_priority *= fairness_factor

            # 5. 计算 PCU 分配
            total_pcu = total_pcu_available if total_pcu_available > 0 else self.n_pcu_total
            n_pcu = max(
                self.cfg.min_pcu_per_task,
                min(self.cfg.max_pcu_per_task,
                    int(total_pcu * effective_priority / len(agents)))
            )

            # 按权重分配 memory / compute budget
            expert_weight = weights.get(allocation_type, 0.25)
            memory_budget = n_pcu * 64.0 * expert_weight
            compute_budget = n_pcu * 10.0 * expert_weight

            allocation = ResourceAllocation(
                agent_id=agent_id,
                n_pcu=n_pcu,
                priority=base_priority,
                allocation_type=allocation_type,
                memory_budget=memory_budget,
                compute_budget=compute_budget,
                priority_decay=0.005 if scheduling_mode == SchedulingMode.MAINTAIN else 0.01,
                creation_time=now,
                fairness_score=fairness_factor,
            )

            self.allocations[agent_id] = allocation
            self._record_allocation(agent_id, n_pcu)
            results.append(allocation)

        return results

    def rebalance(self) -> List[ResourceAllocation]:
        """根据实际使用情况重新分配资源

        将未使用的 PCU 从低利用率 Agent 重新分配给高利用率 Agent。
        确保没有 Agent 饥饿（allocation fairness）。
        """
        now = time.time()
        total_allocated = sum(a.n_pcu for a in self.allocations.values())
        total_used = sum(self.agent_usage.get(aid, 0) for aid in self.allocations)
        unused_pcu = total_allocated - total_used

        if len(self.allocations) == 0:
            return []

        # 分析每个 agent 的利用率
        load_info: List[AgentLoadInfo] = []
        for agent_id, alloc in self.allocations.items():
            used = self.agent_usage.get(agent_id, 0)
            util = used / max(1, alloc.n_pcu)
            eff_priority = alloc.get_effective_priority(now)
            load_info.append(AgentLoadInfo(
                agent_id=agent_id,
                pcu_allocated=alloc.n_pcu,
                pcu_used=used,
                utilization=util,
                effective_priority=eff_priority,
            ))

        # 找可释放资源的 agent（利用率 < 50%）
        donors = [li for li in load_info if li.utilization < 0.5]
        # 找需要更多资源的 agent（利用率 >= 80%）
        receivers = [li for li in load_info if li.utilization >= 0.8]

        if not donors or not receivers:
            return []

        # 从 donors 回收 - 对每个 donor，释放超出其使用的 PCU（但保留最小量）
        freed_pcu = 0
        for donor in donors:
            min_keep = max(self.cfg.min_pcu_per_task, donor.pcu_used + 1)
            reclaim = donor.pcu_allocated - min_keep
            if reclaim > 0:
                old_alloc = self.allocations[donor.agent_id]
                old_alloc.n_pcu = min_keep
                freed_pcu += reclaim

        # 分给 receivers（按有效优先级比例分配）
        recv_total_priority = sum(r.effective_priority for r in receivers)
        if recv_total_priority == 0:
            return list(self.allocations.values())

        for receiver in receivers:
            share = int(freed_pcu * receiver.effective_priority / recv_total_priority)
            if share > 0:
                old_alloc = self.allocations[receiver.agent_id]
                old_alloc.n_pcu = min(
                    old_alloc.n_pcu + share,
                    self.cfg.max_pcu_per_task
                )
                old_alloc.fairness_score = min(2.0, old_alloc.fairness_score + 0.1)

        return list(self.allocations.values())

    def get_load_distribution(self) -> Dict[str, Any]:
        """获取当前负载分布信息

        Returns:
            {
                "total_pcu": int,
                "allocated_pcu": int,
                "used_pcu": int,
                "utilization": float,
                "agents": [{agent_id, allocated, used, utilization}, ...],
                "expert_distribution": {...},
                "current_mode": str,
                "scheduling_mode": str,
            }
        """
        total_allocated = sum(a.n_pcu for a in self.allocations.values())
        total_used = sum(self.agent_usage.get(aid, 0) for aid in self.allocations)
        utilization = total_used / max(1, total_allocated)

        agents_detail = []
        for agent_id, alloc in self.allocations.items():
            used = self.agent_usage.get(agent_id, 0)
            agents_detail.append({
                "agent_id": agent_id,
                "allocated": alloc.n_pcu,
                "used": used,
                "utilization": used / max(1, alloc.n_pcu),
                "allocation_type": alloc.allocation_type,
                "fairness_score": alloc.fairness_score,
            })

        # 按类型统计
        type_distribution: Dict[str, int] = {}
        for alloc in self.allocations.values():
            t = alloc.allocation_type
            type_distribution[t] = type_distribution.get(t, 0) + alloc.n_pcu

        return {
            "total_pcu": self.n_pcu_total,
            "allocated_pcu": total_allocated,
            "used_pcu": total_used,
            "utilization": utilization,
            "agents": agents_detail,
            "expert_distribution": type_distribution,
            "expert_usage": self.moe.get_usage_stats(),
            "current_mode": self.cpbl.get_current_pattern().value,
            "scheduling_mode": self.cpbl.get_scheduling_mode().value,
            "cpbl_phases": self.cpbl.get_all_phases(),
        }

    def report_agent_usage(self, agent_id: int, pcu_used: int) -> None:
        """报告 Agent 实际 PCU 使用量"""
        self.agent_usage[agent_id] = pcu_used

    def step_cpbl(self) -> None:
        """推进 CPBL 一步并同步系统时钟"""
        self.cpbl.sync_with_clock()
        self.cpbl.update_phase()

    def route_with_moe(self, agent_id: int, features: WaveFeatures) -> ExpertDomain:
        """使用 WaveMoE 为 Agent 选择最佳专家域"""
        top_experts = self.moe.route(features)
        return top_experts[0][0] if top_experts else ExpertDomain.COGNITION

    # --- 内部辅助方法 ---

    def _compute_fairness_factor(self, agent_id: int) -> float:
        """计算公平性因子: 分配少的 agent 获得提升"""
        if agent_id not in self.agent_allocation_history:
            return 1.0

        history = self.agent_allocation_history[agent_id]
        if not history:
            return 1.0

        avg_alloc = sum(history) / len(history)
        # 全局平均
        all_allocs = [
            v for h in self.agent_allocation_history.values()
            for v in h
        ]
        if not all_allocs:
            return 1.0
        global_avg = sum(all_allocs) / len(all_allocs)

        if global_avg == 0:
            return 1.0

        ratio = avg_alloc / global_avg
        # ratio < 1 表示这个 agent 分配偏少 → 提升因子 > 1
        return max(0.5, min(2.0, 1.0 / max(0.1, ratio)))

    def _record_allocation(self, agent_id: int, n_pcu: int) -> None:
        """记录分配历史用于公平性计算"""
        if agent_id not in self.agent_allocation_history:
            self.agent_allocation_history[agent_id] = []
        self.agent_allocation_history[agent_id].append(n_pcu)
        # 只保留最近 100 条
        if len(self.agent_allocation_history[agent_id]) > 100:
            self.agent_allocation_history[agent_id] = \
                self.agent_allocation_history[agent_id][-100:]