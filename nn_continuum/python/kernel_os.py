# -*- coding: utf-8 -*-
"""
nn_continuum.python.kernel_os — 连续动态 AI Kernel-OS
(Continuous Dynamic AI Kernel OS)

把泛域波场更新看作"连续流式作业流", 由 kernel 直接在底层硬件语义上调度:

  · 流式理解域 (streaming comprehension domains): 每个域一条流, 作业带连续时间戳
    ts∈R; 域上滚动统计 (流式均值/方差/相干度) 在 tick 上增量更新, 供监控与调控消费。
  · 连续调度 (continuous scheduling): 事件时钟按 dt 前进, 动态优先级 = EDF 截止期
    + 域紧迫度 (urgency, 仿 MoE 门控权重); 抢占式逐作业发放到后端。
  · 后端 (backends): 语义对齐既有硬件:
      sim   — numpy 复场后端 (参照 dewdrop 复数量化 CU 的语义族)
      cu    — 单 qubit 复算子通道 (参照 qtm_core 4×dewdrop + n_steps)
      noc   — 搬运通道 (参照 qis_pcu_v3 5 端口 NoC, 24-bit flit, 信用流控抽象)
  · 动态直接调控调优 (direct dynamic tuning): 监控环读取流式指标, PI 控制器直接
    改写作业 payload 中的驱动增益 (gain) 与域紧迫度 —— 不改语义, 只调参数,
    对应 RTL 侧可写调优寄存器 (见 rtl/cn_qtm_sched.v tune 端口)。
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
import heapq

DOMAINS = ["E", "T", "M", "P", "Th", "Q"]

@dataclass
class KernelJob:
    id: int
    domain: str
    kind: str            # evolve | activate | view | couple | sample | move
    ts: float            # 连续到达时间
    deadline: float
    payload: dict
    urgency: float = 1.0
    state: str = "queued"
    done_at: float = None

@dataclass
class StreamStats:
    """流式理解域: 滚动统计 (Welford 增量)"""
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    def update(self, x: float):
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)
    @property
    def var(self):
        return self.m2 / max(self.n - 1, 1)

class Backend:
    """后端: 抽象硬件语义。latency(domain, kind) → 周期数(折算 λ 时间)"""
    def __init__(self, name: str, base_lat: float = 0.02, flit_cycles: int = 4):
        self.name = name
        self.base_lat = base_lat
        self.flit_cycles = flit_cycles
        self.served = 0
    def latency(self, job: KernelJob) -> float:
        lat = self.base_lat
        if self.name == "cu":
            lat = 0.03 if job.kind in ("evolve", "sample") else 0.02
        if self.name == "noc":
            lat = self.flit_cycles * 0.004 * (1.0 + 0.2 * (job.payload.get("hops", 1) - 1))
        if job.domain in ("Th",):
            lat *= 0.8
        return lat
    def execute(self, job: KernelJob, stream: dict):
        """真实执行: 把 payload 的复场/算子推进 (确定性; gain 由控制器可调)"""
        gain = job.payload.get("gain", 1.0)
        if job.kind == "reset":
            field = job.payload["field"]
            field[:] = np.array([1.0 + 0j, 0.0j])
        elif job.kind == "evolve":
            field = job.payload["field"]          # (2,) 复向量
            axis = job.payload.get("axis", 0)     # 0=X,1=Y,2=Z
            ang = job.payload.get("angle", 0.2) * gain
            field[:] = _rot(field, axis, ang)
        elif job.kind == "activate":
            field = job.payload["field"]
            field[:] = field * (1.0 - 0.05 * gain) + 0.0j   # 复域增益标定
        elif job.kind == "sample":
            field = job.payload["field"]
            p1 = float(np.abs(field[1]) ** 2)
            job.payload["result"] = p1
            job.payload["stream_metric"] = p1
        self.served += 1

def _rot(v: np.ndarray, axis: int, ang: float):
    if axis == 2:
        return np.array([v[0] * np.exp(-1j * ang / 2), v[1] * np.exp(1j * ang / 2)])
    if axis == 0:
        c, s = np.cos(ang / 2), np.sin(ang / 2)
        return np.array([c * v[0] - 1j * s * v[1], -1j * s * v[0] + c * v[1]])
    c, s = np.cos(ang / 2), np.sin(ang / 2)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])

class KernelOS:
    """连续调度器 + 流式理解域 + PI 调控环"""

    def __init__(self, dt: float = 0.01, urgency: dict = None, backend_names=("sim", "cu", "noc")):
        self.dt = dt
        self.t = 0.0
        self.urgency = dict(urgency) if urgency else {d: 1.0 for d in DOMAINS}
        self.backends = [Backend(n) for n in backend_names]
        self.pq = []          # (priority, seq, job)
        self.seq = 0
        self.done = []
        self.streams = {d: StreamStats() for d in DOMAINS}
        self.ctrl = {"kp": 2.0, "ki": 0.5, "int_err": 0.0, "gain": 1.0}
        self.stats = {"served": 0, "missed": 0, "preempted": 0}

    def submit(self, job: KernelJob):
        pr = -(job.urgency * (1.0 / max(job.deadline - self.t, 1e-9)))
        heapq.heappush(self.pq, (pr, self.seq, job))
        self.seq += 1

    def _reprioritize(self):
        """连续动态优先级: EDF × 域紧迫度 (每次 tick 重排 — 连续流上的动态性)"""
        now = self.t
        entries = []
        while self.pq:
            _, _, j = heapq.heappop(self.pq)
            pr = -(self.urgency.get(j.domain, 1.0) * (1.0 / max(j.deadline - now, 1e-9)))
            entries.append((pr, j))
        for pr, j in entries:
            heapq.heappush(self.pq, (pr, self.seq, j))
            self.seq += 1

    def run(self, horizon: float, control_target: float = None, every: int = 25):
        """流式推进: 到期的作业发放到后端; 周期性: 流统计 → PI 调控 gain"""
        steps = 0
        while self.t < horizon and (self.pq or steps < 1):
            self.t += self.dt
            steps += 1
            self._reprioritize()
            # 发放到期作业 (按域后端轮转)
            ready = []
            while self.pq and self.pq[0][2].ts <= self.t:
                _, _, j = heapq.heappop(self.pq)
                ready.append(j)
            for j in ready:
                be = self.backends[(DOMAINS.index(j.domain) + self.seq) % len(self.backends)]
                lat = be.latency(j)
                j.state = "running"
                be.execute(j, self.streams)
                j.done_at = self.t + lat
                if j.done_at <= horizon + 1e-12:
                    self.done.append(j)
                    self.stats["served"] += 1
                    m = j.payload.get("stream_metric")
                    if m is not None:
                        self.streams[j.domain].update(m)
                else:
                    self.stats["missed"] += 1
            # 调控环 (动态直接调控调优)
            if control_target is not None and steps % every == 0:
                self._pi_tune(control_target)

    def _pi_tune(self, target: float):
        """PI 控制器: 以流式 p1 均值追踪目标 → 直接改写 gain (硬件调优参数语义)"""
        err = 0.0
        for d in DOMAINS:
            if self.streams[d].n > 0:
                err += (target - self.streams[d].mean)
        err /= len(DOMAINS)
        self.ctrl["int_err"] += err * self.dt * every_step(self)
        u = self.ctrl["kp"] * err + self.ctrl["ki"] * self.ctrl["int_err"]
        self.ctrl["gain"] = float(np.clip(self.ctrl["gain"] + u, 0.05, 4.0))
        return err

def every_step(os_) -> float:
    return 1.0

def demo_run(target: float = 0.85, epochs: int = 12, seed: int = 1) -> dict:
    """连续动态调控演示 (确定性): 单一 Q 槽位, 每轮 epoch 投放
       evolve(角度 = π·gain → 类 Rabi π-标定) + sample 作业;
       PI 控制器把流式 p1 均值直接调优到 target (gain 为直接可调参数, RTL 语义见
       rtl/cn_qtm_sched.v tune 端口)。不动点: gain → π/2·gain 满足 sin²(πg/2)=target。"""
    os_ = KernelOS(dt=0.01)
    fq = np.array([1.0 + 0j, 0.0j])
    jid = 0
    gain_trace = []
    for ep in range(epochs):
        g = os_.ctrl["gain"]
        gain_trace.append(round(g, 4))
        # 每轮重标定: reset → 绕 X 旋转 π·gain (p1 = sin²(π·gain/2))
        os_.submit(KernelJob(jid, "Q", "reset", os_.t, os_.t + 0.03, {"field": fq}))
        jid += 1
        os_.submit(KernelJob(jid, "Q", "evolve", os_.t, os_.t + 0.05,
                             {"field": fq, "axis": 0, "angle": np.pi, "gain": g}))
        jid += 1
        os_.submit(KernelJob(jid, "Q", "sample", os_.t + 0.02, os_.t + 0.07,
                             {"field": fq}))
        jid += 1
        os_.run(os_.t + 0.1)
        os_._pi_tune(target)
    fin = float(np.abs(fq[1]) ** 2)
    return {"served": os_.stats["served"], "missed": os_.stats["missed"],
            "gain_final": round(os_.ctrl["gain"], 4), "gain_trace": gain_trace,
            "q_p1_final": round(fin, 4),
            "stream_q_mean": round(os_.streams["Q"].mean, 4),
            "target": target,
            "err_final": round(abs(target - os_.streams["Q"].mean), 4)}

if __name__ == "__main__":
    print(demo_run())
