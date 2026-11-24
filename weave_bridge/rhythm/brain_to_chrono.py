"""WP-5: 节律驱动调度 — RhythmDrivenScheduler

把 hierarchical_brain_phase3 (三层次认知) 的神经节律
注入到 weave_summer_os.kernel.chrono_scheduler (连续时间调度器)

数学基础:
- 脑节律 (theta 4-8Hz, alpha 8-13Hz, gamma 30-100Hz) 调制任务优先级
- 节律相位作为外部力注入 ChronoScheduler
- 任务周期 (period_s) 由节律频率决定: T = 1 / f_rhythm

工作流:
    tasks = [(pid, pcu_demand, period_s, ...), ...]
    rhythm = RhythmState(theta_phase, alpha_phase, gamma_phase)
    rds.schedule(tasks, rhythm)
"""
from __future__ import annotations

import math
import time
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field


def is_chrono_available() -> bool:
    """检查 weave_summer_os.kernel.chrono_scheduler 是否可用"""
    try:
        from weave_summer_os.kernel.chrono_scheduler import ChronoScheduler
        return True
    except Exception:
        return False


def is_brain_rhythm_available() -> bool:
    """检查 hierarchical_brain_phase3 是否可用"""
    try:
        from hierarchical_brain_phase3.three_level_cognition.temporal_dynamics import (
            TemporalEmotionDynamics,
        )
        return True
    except Exception:
        return False


# ============================================================
# 节律状态
# ============================================================
@dataclass
class RhythmState:
    """脑节律状态

    Attributes:
        theta_phase:  4-8 Hz 节律相位 (rad)
        alpha_phase:  8-13 Hz 节律相位
        gamma_phase:  30-100 Hz 节律相位
        theta_freq:   theta 频率 (Hz)
        alpha_freq:   alpha 频率 (Hz)
        gamma_freq:   gamma 频率 (Hz)
        arousal:      唤醒度 [0, 1]
        focus:        集中度 [0, 1]
        uncertainty:  不确定性 [0, 1]
        timestamp:    时间戳
    """
    theta_phase: float = 0.0
    alpha_phase: float = 0.0
    gamma_phase: float = 0.0
    theta_freq: float = 6.0
    alpha_freq: float = 10.0
    gamma_freq: float = 40.0
    arousal: float = 0.5
    focus: float = 0.5
    uncertainty: float = 0.5
    timestamp: float = 0.0

    def dominant_rhythm(self) -> str:
        """当前主导节律"""
        if self.arousal > 0.7 and self.focus > 0.7:
            return "gamma"  # 高唤醒高集中 → gamma (认知任务)
        elif self.uncertainty > 0.6:
            return "theta"  # 高不确定 → theta (探索/记忆)
        elif self.arousal < 0.4:
            return "alpha"  # 低唤醒 → alpha (放松/默认)
        return "alpha"

    def dominant_freq(self) -> float:
        """主导节律频率"""
        name = self.dominant_rhythm()
        return {
            "theta": self.theta_freq,
            "alpha": self.alpha_freq,
            "gamma": self.gamma_freq,
        }[name]

    def dominant_period_s(self) -> float:
        """主导节律周期 (秒)"""
        return 1.0 / max(self.dominant_freq(), 1e-6)


# ============================================================
# 节律源: 优先用 hierarchical_brain, 否则用合成节律
# ============================================================
class RhythmSource:
    """节律源 (包装 hierarchical_brain 或合成)"""

    def __init__(self, use_brain: bool = True):
        self.use_brain = use_brain
        self._t = 0.0
        self._avail = False
        self._brain_layer = None
        self._init_state = None

        if use_brain:
            try:
                # 尝试加载 hierarchical_brain 的时域情感/认知层
                from hierarchical_brain_phase3.three_level_cognition.temporal_dynamics import (
                    TemporalEmotionDynamics,
                )
                # 注: 该层需要 wave_dim=129 默认
                self._brain_layer = TemporalEmotionDynamics(wave_dim=129, emotion_dim=8)
                self._brain_layer.eval()
                self._avail = True
            except Exception:
                self._brain_layer = None
                self._avail = False

    @property
    def is_brain(self) -> bool:
        return self._avail

    def step(self, dt: float = 0.01, arousal: float = 0.5, focus: float = 0.5) -> RhythmState:
        """推进一步节律

        Args:
            dt: 时间步 (秒)
            arousal: 唤醒度
            focus: 集中度

        Returns:
            RhythmState
        """
        self._t += dt
        # 频率: 唤醒度高 → gamma 主导, 低 → alpha 主导
        if arousal > 0.7:
            theta_f = 6.0
            alpha_f = 10.0
            gamma_f = 40.0 + 20.0 * (arousal - 0.7) / 0.3
        elif arousal < 0.3:
            theta_f = 6.0
            alpha_f = 10.0
            gamma_f = 30.0
        else:
            theta_f = 6.0
            alpha_f = 10.0
            gamma_f = 30.0 + 50.0 * (arousal - 0.3) / 0.4

        # 相位累加
        state = RhythmState(
            theta_phase=(self._t * 2 * math.pi * theta_f) % (2 * math.pi),
            alpha_phase=(self._t * 2 * math.pi * alpha_f) % (2 * math.pi),
            gamma_phase=(self._t * 2 * math.pi * gamma_f) % (2 * math.pi),
            theta_freq=theta_f,
            alpha_freq=alpha_f,
            gamma_freq=gamma_f,
            arousal=arousal,
            focus=focus,
            uncertainty=max(0.0, 1.0 - focus),
            timestamp=self._t,
        )
        return state


# ============================================================
# 任务描述
# ============================================================
@dataclass
class RhythmTask:
    """节律感知任务

    Attributes:
        pid:           进程 ID
        pcu_demand:    PCU 需求
        base_period_s: 基础周期 (秒)
        rhythm_bias:   优先节律 ("theta"/"alpha"/"gamma"/"auto")
        priority:      优先级 (0-10)
        affinity:      亲缘 PID 列表
    """
    pid: int
    pcu_demand: int = 4
    base_period_s: Optional[float] = None
    rhythm_bias: str = "auto"
    priority: int = 0
    affinity: List[int] = field(default_factory=list)

    def effective_period(self, rhythm: RhythmState) -> float:
        """根据节律状态计算有效周期"""
        if self.base_period_s is not None:
            return self.base_period_s
        if self.rhythm_bias == "auto":
            return rhythm.dominant_period_s()
        bias_freq = {
            "theta": rhythm.theta_freq,
            "alpha": rhythm.alpha_freq,
            "gamma": rhythm.gamma_freq,
        }.get(self.rhythm_bias, rhythm.alpha_freq)
        return 1.0 / max(bias_freq, 1e-6)


# ============================================================
# RhythmDrivenScheduler
# ============================================================
class RhythmDrivenScheduler:
    """节律驱动调度器

    用法:
        rds = RhythmDrivenScheduler()
        tasks = [RhythmTask(pid=1, base_period_s=0.1, rhythm_bias="gamma"), ...]
        rds.register_tasks(tasks)
        rhythm = rhythm_source.step(arousal=0.8, focus=0.9)
        switches = rds.tick(dt=0.05, rhythm=rhythm)
    """

    def __init__(self, use_chrono: bool = True):
        """
        Args:
            use_chrono: 尝试用真实 ChronoScheduler
        """
        self.use_chrono = use_chrono
        self.scheduler = None
        self._avail = False

        if use_chrono:
            try:
                from weave_summer_os.kernel.chrono_scheduler import ChronoScheduler
                self.scheduler = ChronoScheduler(total_pcus=256, coupling_K=0.5)
                self._avail = True
            except Exception:
                self.scheduler = None
                self._avail = False

        # 内部状态 (当真实 scheduler 不可用时)
        self._task_periods: Dict[int, float] = {}
        self._task_omega: Dict[int, float] = {}
        self._task_phase: Dict[int, float] = {}
        self._switch_log: List[Tuple[float, int, int]] = []  # (t, old_pid, new_pid)
        self._current_t: float = 0.0
        self._current_pid: Optional[int] = None

        # 节律历史
        self._rhythm_history: List[RhythmState] = []
        self._latency_history: List[float] = []

    @property
    def is_chrono(self) -> bool:
        return self._avail

    def register_tasks(self, tasks: List[RhythmTask], rhythm: Optional[RhythmState] = None) -> None:
        """注册任务

        Args:
            tasks: 任务列表
            rhythm: 当前节律状态 (None 时用默认)
        """
        if rhythm is None:
            rhythm = RhythmState()

        for task in tasks:
            period = task.effective_period(rhythm)
            if self._avail:
                self.scheduler.register(
                    pid=task.pid,
                    pcu_demand=task.pcu_demand,
                    priority=task.priority,
                    affinity_pids=task.affinity,
                    period_s=period,
                )
            # 同步内部状态
            self._task_periods[task.pid] = period
            self._task_omega[task.pid] = 2 * math.pi / period
            self._task_phase[task.pid] = 0.0

    def tick(self, dt: float = 0.01, rhythm: Optional[RhythmState] = None) -> List[Tuple[int, int]]:
        """推进一个时间步, 返回上下文切换列表

        Args:
            dt: 推进时长 (秒)
            rhythm: 当前节律 (None 时用默认)

        Returns:
            [(old_pid, new_pid), ...] 切换列表
        """
        if rhythm is None:
            rhythm = RhythmState()

        self._rhythm_history.append(rhythm)
        t0 = time.perf_counter()

        if self._avail:
            # 注入节律相位作为外力
            for pid in self.scheduler._processes:
                # 节律相位 → 相位扰动力
                force = 0.1 * (
                    math.sin(rhythm.theta_phase) +
                    math.sin(rhythm.alpha_phase) +
                    math.sin(rhythm.gamma_phase)
                )
                self.scheduler.inject_external_force(
                    pid=pid,
                    force=force,
                    duration_s=dt,
                    t_start=self.scheduler._current_t,
                )
            switches = self.scheduler.advance(dt)
        else:
            # 简化调度: 找到最早到达 next_switch 的进程
            switches = self._advance_fallback(dt)

        latency_ms = (time.perf_counter() - t0) * 1000
        self._latency_history.append(latency_ms)
        return switches

    def _advance_fallback(self, dt: float) -> List[Tuple[int, int]]:
        """无 ChronoScheduler 时的简化推进"""
        switches = []
        t_end = self._current_t + dt
        for pid in list(self._task_phase.keys()):
            omega = self._task_omega[pid]
            new_phase = (self._task_phase[pid] + omega * dt) % (2 * math.pi)
            # 切换条件: 跨过 2π
            if self._task_phase[pid] > new_phase:  # wrap
                old_pid = self._current_pid
                self._current_pid = pid
                switches.append((old_pid if old_pid is not None else -1, pid))
            self._task_phase[pid] = new_phase
        self._current_t = t_end
        return switches

    def stats(self) -> Dict[str, Any]:
        """统计信息"""
        if not self._latency_history:
            return {"n_ticks": 0}
        latencies = np.array(self._latency_history)
        return {
            "n_ticks": len(self._latency_history),
            "latency_mean_ms": float(np.mean(latencies)),
            "latency_p99_ms": float(np.percentile(latencies, 99)),
            "latency_max_ms": float(np.max(latencies)),
            "n_registered": len(self._task_periods),
            "is_chrono": self._avail,
        }

    def get_phase_trajectory(self) -> List[Tuple[float, Dict[int, float]]]:
        """获取相位轨迹 (供 WavePacket 编码)"""
        traj = []
        for i, rhythm in enumerate(self._rhythm_history):
            t = rhythm.timestamp
            phases = {pid: self._task_phase.get(pid, 0.0) for pid in self._task_periods}
            traj.append((t, phases))
        return traj

    def summary(self) -> str:
        """可读摘要"""
        s = self.stats()
        if s.get("n_ticks", 0) == 0:
            return "RhythmDrivenScheduler: 暂无 tick 数据"
        lines = [
            "RhythmDrivenScheduler Summary:",
            f"  is_chrono:      {s['is_chrono']}",
            f"  n_ticks:        {s['n_ticks']}",
            f"  n_registered:   {s['n_registered']}",
            f"  latency mean:   {s['latency_mean_ms']:.3f}ms",
            f"  latency p99:    {s['latency_p99_ms']:.3f}ms",
            f"  latency max:    {s['latency_max_ms']:.3f}ms",
            f"  rhythm states:  {len(self._rhythm_history)}",
        ]
        if self._rhythm_history:
            r = self._rhythm_history[-1]
            lines.extend([
                f"  current rhythm: {r.dominant_rhythm()} ({r.dominant_freq():.1f}Hz)",
                f"  arousal:        {r.arousal:.2f}",
                f"  focus:          {r.focus:.2f}",
            ])
        return "\n".join(lines)
