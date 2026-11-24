# -*- coding: utf-8 -*-
"""
nn_continuum.python.pcu_virtual_env — 虚拟多域 PCU 环境 (压力 OS 剖面)

机器模型 (对齐 qis_pcu_v3 TASK_DOMAIN 域特异化 + qtm_* 域模块语义):
  · P 台共享 PCU, 每台有"家乡域" (home): 本域速度 1.0, 他域 0.35 (域特异加速);
  · 作业流由"OS 压力剖面"生成 (每域到达率模式 + 截止期松紧 + 热耦合强度 γ + 环境热浪);
  · 热模型: h_d(t+1) = h_d(1−κ) + ρ·load_d, 域 PCU 延迟乘子 = 1 + γ·h_d;
  · 调度器策略: 每 tick 给每个空闲 PCU 挑作业: 取所有队首中 slack/urgency 最小者
    (urgency 来自被调度的波网络; 基线 = 全 1 → 纯 EDF);
  · 推理节流: 平均利用率 > 0.75 时策略特征滞后 lag 拍 (复现"高压力下调度器自身
    加速受限"), lag 超限自动退化为 EDF (韧性的显式兜底)。

压力剖面 (确定性, 种子驱动):
    train: compute_burst / quantum_io / thermal_wave / photonic_stream / mixed
    test : stress_variance (随机游走到达 + 紧截止 + 强热耦合 — 训练未见)
"""
from __future__ import annotations
import numpy as np

DOMAINS = ["E", "T", "M", "P", "Th", "Q"]
D = len(DOMAINS)

# ---------------- 压力剖面规格 ----------------
# pattern: const | sin | onoff | spike | walk ; 每域 (base, amp, period)
def _sp(name, pattern, base, slack, gamma, ambient=0.0, amp=0.0, period=30.0, speed=1.0):
    return {"name": name, "pattern": pattern, "base": np.asarray(base, float),
            "amp": float(amp), "period": float(period), "slack": slack,
            "gamma": float(gamma), "ambient": float(ambient), "speed": float(speed)}

PROFILES = {
    # 计算突发: 电/隧穿/磁 突发 (onoff) — 中载, 给调度留余量 (顺序决定成败)
    "compute_burst": _sp("compute_burst", "onoff", [0.22, 0.13, 0.18, 0.04, 0.03, 0.06], 13, 0.35,
                          amp=0.25, period=26.0),
    # 量子 IO: Q/P 尖峰 + 紧截止 (P/Q 域溢价作业)
    "quantum_io": _sp("quantum_io", "spike", [0.05, 0.03, 0.04, 0.17, 0.03, 0.19], 9, 0.55,
                       amp=0.25, period=18.0),
    # 热浪: 全域中等 + Th 重载 + 强热耦合 + 环境热浪
    "thermal_wave": _sp("thermal_wave", "sin", [0.07, 0.06, 0.06, 0.08, 0.13, 0.06], 15, 1.30,
                         amp=0.10, period=24.0, ambient=0.45),
    # 光流: P 平稳流 + E 尖峰
    "photonic_stream": _sp("photonic_stream", "const", [0.09, 0.03, 0.04, 0.19, 0.04, 0.06], 11, 0.60,
                            amp=0.0, period=30.0),
    # 混合: 六域错相正弦
    "mixed": _sp("mixed", "sin", [0.10, 0.07, 0.07, 0.08, 0.06, 0.10], 12, 0.80,
                 amp=0.13, period=22.0),
    # 未见: 随机游走到达 + 紧截止 + 强热耦合 + 低速度 (压力 OS 测试剖面)
    "stress_variance": _sp("stress_variance", "walk", [0.11, 0.08, 0.08, 0.11, 0.08, 0.11], 8, 1.20,
                            amp=0.0, period=1.0, speed=0.8),
}
TRAIN_PROFILES = ["compute_burst", "quantum_io", "thermal_wave", "photonic_stream", "mixed"]
TEST_PROFILE = "stress_variance"

# ---------------- 虚拟环境 ----------------

class Job:
    """作业带价值 (P/Q 溢价域翻倍): 完成 +v / 错过 −4v → 调度顺序决定总回报"""
    __slots__ = ("dom", "arr", "slack", "work", "value", "started", "done")
    def __init__(self, dom, arr, slack, work, value):
        self.dom = dom; self.arr = arr; self.slack = slack
        self.work = work; self.value = value
        self.started = False; self.done = False
    @property
    def deadline(self):
        return self.arr + self.slack

class PCUVirtualEnv:
    """虚拟多域 PCU 环境。policy 为可调用: state → urgency (D,) 或 None(基线 EDF)。
    profile 可为 PROFILES 键名或直接给 spec dict; deep=True 时状态特征为全栈深度特征
    (F=12: 谱像/到达速度/流式理解域/队列压力弦长等, 见 _features_deep)。"""

    F_SHALLOW = 7
    F_DEEP = 12

    def __init__(self, profile="mixed", horizon: int = 120, n_pcu: int = 6,
                 seed: int = 0, home_domains=None, speed_off: float = 0.5,
                 decision_every: int = 1, throttle_on: bool = True, deep: bool = False,
                 wlen: int = 16):
        self.profile = profile if isinstance(profile, str) else profile.get("name", "spec")
        self.spec = PROFILES[profile] if isinstance(profile, str) and profile in PROFILES else dict(profile)
        spec = self.spec
        self.deep = bool(deep)
        self._wlen = int(wlen)
        self.H = int(horizon)
        self.rng = np.random.default_rng(seed)
        homes = home_domains if home_domains is not None else [0, 1, 2, 3, 4, 5]
        self.P = len(homes)
        self.home = np.asarray(homes, int)
        self.speed = np.full((self.P, D), speed_off)
        for p in range(self.P):
            self.speed[p, self.home[p]] = 1.0
        self.speed *= spec["speed"]
        self.decision_every = max(1, int(decision_every))
        self.throttle_on = throttle_on
        # 状态变量
        self.queues = [[] for _ in range(D)]
        self.busy_until = np.zeros(self.P)      # PCU 空闲时刻
        self.busy_dom = np.full(self.P, -1)     # PCU 当前作业域
        self.heat = np.zeros(D)
        self.arr_ema = np.zeros(D)
        self.miss_ema = np.zeros(D)
        self.t = 0
        self.completed = 0
        self.missed = 0
        self.throttled_decisions = 0
        self.walk_state = None
        # 深度特征状态 (deep=True 时启用): 滚动窗 / 分域 EMA / 分域 tick 计数
        self._arr_win = np.zeros((D, self._wlen))
        self._qlen_win = np.zeros((D, self._wlen))
        self._last_arr = np.zeros(D)
        self._arr_ema1 = np.zeros(D)
        self._arr_ema1_prev = np.zeros(D)
        self._comp_ema = np.zeros(D)
        self._miss_ema_d = np.zeros(D)
        self._comp_tick = np.zeros(D)
        self._miss_tick = np.zeros(D)
        # 特征环 (节流用)
        self._feat_ring = []

    # ---------- 到达生成 (确定性) ----------
    def _arrival_rates(self):
        t = self.t
        s = self.spec
        r = s["base"].copy()
        if s["pattern"] == "onoff":
            on = (t % s["period"]) < (s["period"] * 0.5)
            burst = 1.0 + (s["amp"] * 3.0 if on else -s["amp"] * 1.5)
            r[0:3] *= max(0.2, burst)
            r[3:6] *= (0.5 + s["amp"])
        elif s["pattern"] == "spike":
            r[3:6] *= (1.0 + s["amp"] * 6.0 * np.exp(-((t % s["period"]) - 2.0) ** 2 / 2.0))
            r[0:3] *= 0.6
        elif s["pattern"] == "sin":
            for d in range(D):
                ph = 2.0 * np.pi * (t / s["period"] + 0.15 * d)
                r[d] *= max(0.1, 1.0 + s["amp"] * np.sin(ph))
        elif s["pattern"] == "walk":
            if self.walk_state is None:
                self.walk_state = s["base"].copy()
            self.walk_state = np.clip(self.walk_state + self.rng.normal(0, 0.02, D), 0.02, 0.25)
            r = self.walk_state.copy()
        # 环境热浪 (ambient) 压制全域速率? 不: 热浪只抬温度
        return r

    def _ambient_heat(self):
        a = self.spec["ambient"]
        if a <= 0:
            return 0.0
        return a * (0.5 + 0.5 * np.sin(2.0 * np.pi * self.t / 20.0))

    # ---------- 特征场 (复域: 实部=值, 虚部=一阶差分) ----------
    # 浅特征 F=7: 调度原语;  深度特征 F=12: 全栈派生 (见 _features_deep 注释与 docs)
    def _features(self):
        if self.deep:
            return self._features_deep()
        feats = np.zeros((D, self.F_SHALLOW), dtype=float)
        for d in range(D):
            q = self.queues[d]
            qlen = len(q)
            head_slack = (q[0].deadline - self.t) / 20.0 if q else 0.0
            head_value = q[0].value / 4.0 if q else 0.0
            feats[d, 0] = qlen / 6.0
            feats[d, 1] = float(np.clip(head_slack, 0.0, 2.0))
            feats[d, 2] = float(np.mean(self.busy_dom == d)) / 1.0
            feats[d, 3] = self.heat[d] / 2.0
            feats[d, 4] = head_value
            feats[d, 5] = self.arr_ema[d] / 2.0
            feats[d, 6] = self.miss_ema[d]
        return feats

    def _features_deep(self):
        """全栈深度特征 (每域 12 维, 各层连续化语义的观测):
          ① 调度原语:  qlen | slack | load-util | head_value
          ② 弦/时间串: queue_arc = 队列压力串总变差 (弦长);  arr_vel (包络速度)
          ③ 唯象驱动:  arr_ema1 (到达包络), arr_vel, spectral_idx/strength (周期像)
          ④ 泛域多像:  spectral (rfft 像 = QFT 投影), load-util (相对负载像), heat
          ⑤ 流式理解域: reward_ema (comp_ema), miss_ema_d (分域丢单流统计)
          ⑥ 不定像元:  实部=当前值, 虚部=一阶差分 (state_field), 注意力焦点在网内
        """
        load = np.array([float(np.mean(self.busy_dom == d)) for d in range(D)])
        util = float(np.mean(self.busy_dom >= 0))
        ql = np.array([len(self.queues[d]) for d in range(D)], float)
        # 滚动窗更新 (谱像/弦长原料)
        self._arr_win = np.roll(self._arr_win, -1, axis=1)
        self._arr_win[:, -1] = np.clip(self._last_arr, 0.0, 4.0)
        self._qlen_win = np.roll(self._qlen_win, -1, axis=1)
        self._qlen_win[:, -1] = ql
        aw = self._arr_win
        # ④ 谱像: rfft 主频索引 + 周期性强度 (WPOOL/QFT 类像投影)
        sp = np.abs(np.fft.rfft(aw, axis=1))[:, 1:]
        ssum = sp.sum(axis=1) + 1e-9
        fidx = np.argmax(sp, axis=1) / max(sp.shape[1] - 1, 1)
        strength = np.max(sp, axis=1) / ssum
        # ②③ 到达包络与速度 (唯象驱动估计)
        arr1 = 0.7 * self._arr_ema1 + 0.3 * self._last_arr
        vel = arr1 - self._arr_ema1_prev
        self._arr_ema1 = arr1
        self._arr_ema1_prev = arr1.copy()
        # ② 弦长: 队列压力时间串总变差
        arc = np.abs(np.diff(self._qlen_win, axis=1)).sum(axis=1)
        # ⑤ 流式理解域 (分域)
        self._comp_ema = 0.8 * self._comp_ema + 0.2 * self._comp_tick
        self._miss_ema_d = 0.8 * self._miss_ema_d + 0.2 * self._miss_tick
        self._comp_tick[:] = 0
        self._miss_tick[:] = 0
        feats = np.zeros((D, self.F_DEEP), dtype=float)
        for d in range(D):
            q = self.queues[d]
            head_slack = (q[0].deadline - self.t) / 20.0 if q else 0.0
            head_value = q[0].value / 4.0 if q else 0.0
            feats[d, 0] = ql[d] / 6.0
            feats[d, 1] = float(np.clip(head_slack, 0.0, 2.0))
            feats[d, 2] = load[d] - util
            feats[d, 3] = self.heat[d] / 2.0
            feats[d, 4] = head_value
            feats[d, 5] = np.clip(arr1[d], 0.0, 1.5) / 1.5
            feats[d, 6] = float(np.clip(vel[d], -0.5, 0.5) * 2.0)
            feats[d, 7] = float(fidx[d])
            feats[d, 8] = float(strength[d])
            feats[d, 9] = np.clip(self._comp_ema[d], 0.0, 4.0) / 4.0
            feats[d, 10] = np.clip(arc[d], 0.0, 8.0) / 8.0
            feats[d, 11] = np.clip(self._miss_ema_d[d], 0.0, 1.0)
        return feats

    def state_field(self, lag: int = 0):
        """返回复域状态场 (D,F): 实部 = 当前特征(或滞后特征), 虚部 = 一阶差分"""
        if lag <= 0 or len(self._feat_ring) < lag + 1:
            cur = self._features()
            prev = self._feat_ring[0] if self._feat_ring else cur
        else:
            cur = self._feat_ring[-lag]
            prev = self._feat_ring[-lag - 1] if lag + 1 <= len(self._feat_ring) else cur
        return cur.astype(complex) + 1j * (cur - prev)

    # ---------- 主循环 ----------
    def run(self, policy=None, record: bool = False, trace: bool = False):
        """policy(state) → urgency (D,); None → 纯 EDF (基线)。
        trace=True 时返回 (stats, trace_list) — 每 tick 观测 {t, reward_tick, comp, miss,
        arr, qlen, mult, util, lag}; 默认 False 行为与旧版完全一致。"""
        # 初始特征环
        self._feat_ring = [self._features()]
        self.t = 0
        self.completed = 0; self.missed = 0; self.throttled_decisions = 0
        self.arrived = 0
        self.queues = [[] for _ in range(D)]
        self.busy_until = np.zeros(self.P)
        self.busy_dom = np.full(self.P, -1)
        self._last_val = np.zeros(self.P)
        self.reward_acc = 0.0
        self.heat = np.zeros(D)
        self.walk_state = None
        # 深度特征状态复位
        self._arr_win = np.zeros((D, self._wlen))
        self._qlen_win = np.zeros((D, self._wlen))
        self._last_arr = np.zeros(D)
        self._arr_ema1 = np.zeros(D)
        self._arr_ema1_prev = np.zeros(D)
        self._comp_ema = np.zeros(D)
        self._miss_ema_d = np.zeros(D)
        self._comp_tick = np.zeros(D)
        self._miss_tick = np.zeros(D)
        util_acc = 0.0
        mult = np.ones(D)
        tr = [] if trace else None
        while self.t < self.H:
            self._reward_tick = 0.0
            if tr is not None:
                tr.append({"lag": 0, "mult": mult.copy(), "reward_tick": 0.0})
            # 1) 到达
            lam = self._arrival_rates()
            for d in range(D):
                k = self.rng.poisson(lam[d])
                slack = self.spec["slack"] * (1.0 + 0.5 * self.rng.random())
                for _ in range(k):
                    # 价值分级: 基础 1..3; P/Q 溢价域 ×2 (上限 4)
                    v = int(self.rng.integers(1, 4))
                    if d in (3, 5):
                        v = min(4, v * 2)
                    self.queues[d].append(Job(d, self.t, int(slack) + 3,
                                              3 + int(self.rng.integers(0, 4)), v))
                    self.arrived += 1
            self._last_arr = lam.copy()
            self.arr_ema = 0.6 * self.arr_ema + 0.4 * lam
            # 2) 热 + 环境热浪
            load = np.array([np.mean(self.busy_dom == d) for d in range(D)], float)
            self.heat = self.heat * (1.0 - 0.10) + 0.10 * load * 1.0 + 0.05 * self._ambient_heat()
            # 3) 过期未启动 → 丢单
            for d in range(D):
                q = self.queues[d]
                while q and (q[0].deadline - self.t) <= 0:
                    j = q.pop(0)
                    self.missed += 1
                    self._miss_tick[d] += 1
                    self._reward_tick -= 4.0 * j.value
                    self.reward_acc -= 4.0 * j.value
            self.miss_ema = 0.7 * self.miss_ema + 0.3 * (1.0 if self.missed > 0 else 0.0)
            # 4) 决策 (推理节流: 高利用率 → 特征滞后; 滞后超限 → 显式 EDF 韧性兜底)
            lag = 0
            if self.t % self.decision_every == 0:
                mean_util = float(np.mean(self.busy_dom >= 0))
                lag = 0
                if self.throttle_on and mean_util > 0.85:
                    lag = int(min(6, (mean_util - 0.85) * 25))
                    if lag > 0:
                        self.throttled_decisions += 1
                mult = np.ones(D)
                if policy is not None and lag < 6:
                    mult = np.asarray(policy(self.state_field(lag)), float)
                    mult = np.clip(mult, 0.1, 10.0)
            # 5) 派发: 每个空闲 PCU 挑 score = (slack_rem+1)/mult_dom 最小者
            for p in range(self.P):
                if self.t < self.busy_until[p]:
                    continue
                if self.busy_dom[p] >= 0:
                    dom_fin = self.busy_dom[p]
                    self.busy_dom[p] = -1
                    self.completed += 1
                    self._comp_tick[dom_fin] += 1
                    self._reward_tick += self._last_val[p]
                    self.reward_acc += self._last_val[p]
                best = None; best_score = None
                for d in range(D):
                    if not self.queues[d]:
                        continue
                    j = self.queues[d][0]
                    # 亲和感知: 分数 = (截止余量/紧迫度)/PCU对域速度 → 倾向家乡域,
                    # NN 紧迫度可覆盖亲和 (紧急时接受低速溢出)
                    score = (j.deadline - self.t + 1) / max(mult[d], 0.05) / max(self.speed[p, d], 0.02)
                    if best_score is None or score < best_score:
                        best_score = score; best = (d, j)
                if best is not None:
                    d, j = best
                    self.queues[d].pop(0)
                    j.started = True
                    self.busy_dom[p] = d
                    self._last_val[p] = j.value
                    lat = (j.work + 1) / self.speed[p, d] * (1.0 + self.spec["gamma"] * self.heat[d])
                    self.busy_until[p] = self.t + lat
            util_acc += float(np.mean(self.busy_dom >= 0))
            if tr is not None:
                tr[-1]["reward_tick"] = self._reward_tick
                tr[-1]["mult"] = mult.copy()
                tr[-1]["util"] = float(np.mean(self.busy_dom >= 0))
                tr[-1]["comp"] = self._comp_tick.copy()
                tr[-1]["miss"] = self._miss_tick.copy()
                tr[-1]["arr"] = self._last_arr.copy()
                tr[-1]["qlen"] = np.array([len(self.queues[d]) for d in range(D)], float)
                tr[-1]["lag"] = lag
                tr[-1]["t"] = self.t
            self.t += 1
            # 特征环 (上限 12 拍)
            self._feat_ring.append(self._features())
            if len(self._feat_ring) > 12:
                self._feat_ring.pop(0)
        if tr is None:
            return self.stats(util_acc)
        return self.stats(util_acc), tr

    def stats(self, util_acc: float):
        arr = max(self.arrived, 1)
        return {
            "profile": self.profile,
            "t": self.t,
            "arrived": self.arrived,
            "completed": self.completed,
            "missed": self.missed,
            "miss_ratio": self.missed / arr,
            "reward": self.reward_acc,
            "util": util_acc / max(self.t, 1),
            "throttled": self.throttled_decisions,
        }

def make_env(profile: str, horizon: int = 120, seed: int = 0, n_pcu: int = 6, deep: bool = False):
    return PCUVirtualEnv(profile, horizon=horizon, seed=seed, n_pcu=n_pcu, deep=deep)


def make_env_spec(spec: dict, horizon: int = 120, seed: int = 0, deep: bool = False):
    """按 spec dict 直接建环境 (随机剖面/电池评测用)"""
    return PCUVirtualEnv(spec, horizon=horizon, seed=seed, deep=deep)


# ---------------- 剖面随机化 (泛化强化) ----------------
_RAND_PATTERNS = ["onoff", "spike", "sin", "const"]

def jitter_profile(rng, canon: str = None, extrapolate: bool = False):
    """在规范剖面附近抖动 (训练用); extrapolate=True 时放大抖动盒 (越界, 测试泛化)"""
    name = canon if canon is not None else TRAIN_PROFILES[int(rng.integers(0, len(TRAIN_PROFILES)))]
    s = dict(PROFILES[name])
    s["name"] = name + "_jit"
    if extrapolate:
        s["base"] = np.clip(s["base"] * rng.uniform(0.55, 1.6, D), 0.01, 0.6)
        s["slack"] = float(np.clip(s["slack"] * rng.uniform(0.7, 1.35), 5, 24))
        s["gamma"] = float(rng.uniform(0.4, 1.8))
        s["speed"] = float(rng.uniform(0.72, 1.05))
        s["amp"] = float(s["amp"] * rng.uniform(0.6, 1.6))
        s["period"] = float(s["period"] * rng.uniform(0.7, 1.4))
        s["ambient"] = float(s["ambient"] * rng.uniform(0.5, 1.8))
    else:
        s["base"] = np.clip(s["base"] * rng.uniform(0.8, 1.25, D), 0.01, 0.5)
        s["slack"] = float(np.clip(s["slack"] * rng.uniform(0.85, 1.15), 6, 20))
        s["gamma"] = float(s["gamma"] * rng.uniform(0.8, 1.3))
        s["speed"] = float(s["speed"] * rng.uniform(0.9, 1.05))
    return s


def random_spec(rng, pattern: str = None):
    """完全随机的新剖面形态 (训练未见形状: 模式×参数自由组合)"""
    pat = pattern if pattern is not None else _RAND_PATTERNS[int(rng.integers(0, len(_RAND_PATTERNS)))]
    base = rng.uniform(0.02, 0.30, D)
    base[3:6] *= rng.uniform(0.8, 1.6)          # P/Q/Th 加权
    return {
        "name": "rand_" + pat,
        "pattern": pat,
        "base": np.clip(base, 0.01, 0.45),
        "amp": float(rng.uniform(0.06, 0.30)),
        "period": float(rng.uniform(14.0, 40.0)),
        "slack": float(rng.integers(7, 19)),
        "gamma": float(rng.uniform(0.35, 1.7)),
        "ambient": float(rng.uniform(0.0, 0.5)),
        "speed": float(rng.uniform(0.8, 1.0)),
    }


def make_battery(rng_seed: int = 77, n: int = 8):
    """未见剖面电池: 越界抖动 + 完全随机形状 (确定性种子, 训练阶段不可见)。
    模式轮换保证形态多样 (onoff/spike/sin/const/walk 全出现)。"""
    rng = np.random.default_rng(rng_seed)
    cycle = ["spike", "walk", "sin", "onoff", "const"]
    out = []
    for i in range(n):
        if i % 2 == 0:
            out.append(jitter_profile(rng, extrapolate=True))
        else:
            out.append(random_spec(rng, pattern=cycle[(i // 2) % len(cycle)]))
    return out


def jitter_spec_pair(rng, canon_list=None, extrapolate: bool = False):
    """(spec, seed) 对 — 训练用随机剖面"""
    sp = jitter_profile(rng, extrapolate=extrapolate)
    return sp, int(rng.integers(0, 2000))

if __name__ == "__main__":
    e = make_env("mixed", horizon=80, seed=1)
    print("baseline:", e.run(None))
    e2 = make_env("mixed", horizon=80, seed=1)
    def pol(x):
        import numpy as _np
        return _np.ones(6)
    print("ones-policy:", e2.run(pol))