# -*- coding: utf-8 -*-
"""
nn_continuum.python.pcu_env_v2 — 环境 v2 (P2-C 轨): 依赖 DAG + 抢占 + PCU 拓扑

相对 v1 的三项升级 (v1 保持不变, 此文件独立):
  ① 作业依赖链: 到达 = 链(节点数 1..deps+1); 仅链头在队, 前驱完成后继才入队;
  ② 抢占: 运行中低价值作业可被"高价值×2 且 ≤4 tick 到期"的链头抢占 (进度损失 20%);
  ③ PCU 拓扑: PCU 置于 2D 网格, 派发付曼哈顿跳数成本 (NoC-mesh 语义);
  ④ 事件粒度 0.5 tick。
策略接口与 v1 相同: policy(state)->mult(D,) 或 None(基线 EDF+亲和)。
state_field: (D,F=10) 复场: qlen/slack/load-util/heat/head_value/arr_ema/ready_frac/chain_maxlen/comp_ema/miss_ema。
"""
from __future__ import annotations
import os, json
import numpy as np

import pcu_virtual_env as v1

D = 6

class JobV2:
    __slots__ = ("dom", "chain", "idx", "n_chain", "arr", "slack", "work", "value",
                 "started", "done", "progress", "missed")
    def __init__(self, dom, chain, idx, n_chain, arr, slack, work, value):
        self.dom = dom; self.chain = chain; self.idx = idx; self.n_chain = n_chain
        self.arr = arr; self.slack = slack; self.work = work; self.value = value
        self.started = False; self.done = False; self.progress = 0.0; self.missed = False
    @property
    def deadline(self):
        return self.arr + self.slack

class PCUVirtualEnvV2:
    """v2 虚拟环境。profile: v1.PROFILES 键名或 spec dict。cfg: deps(链上限) preempt grid hop_cost。"""

    def __init__(self, profile="mixed", horizon: int = 120, seed: int = 0,
                 deps: int = 2, preempt: bool = True, grid=(2, 3), hop_cost: float = 0.3,
                 n_pcu: int = 6, home_domains=None, speed_off: float = 0.5, wlen: int = 12,
                 load_scale: float = 1.0, slack_scale: float = 1.0):
        self.profile = profile if isinstance(profile, str) else profile.get("name", "spec")
        self.spec = dict(v1.PROFILES[profile] if isinstance(profile, str) and profile in v1.PROFILES else profile)
        self.spec["base"] = np.asarray(self.spec["base"], float) * load_scale
        self.spec["slack"] = float(self.spec["slack"]) * slack_scale
        self.H = int(horizon)
        self.rng = np.random.default_rng(seed)
        self.deps = int(deps)
        self.preempt = bool(preempt)
        self.wlen = int(wlen)
        homes = home_domains if home_domains is not None else list(range(min(6, n_pcu)))
        self.P = len(homes)
        self.home = np.asarray(homes, int)
        self.speed = np.full((self.P, D), speed_off)
        for p in range(self.P):
            self.speed[p, self.home[p]] = 1.0
        self.speed *= self.spec.get("speed", 1.0)
        nx, ny = grid
        self.pos = np.array([(i % nx, i // nx) for i in range(self.P)], float)
        self.home_pos = {}
        for d in range(D):
            for p in range(self.P):
                if self.home[p] == d:
                    self.home_pos[d] = self.pos[p].copy()
                    break
            else:
                self.home_pos[d] = self.pos[0].copy()
        self.hop_cost = float(hop_cost)
        self.subtick = 0.5
        self.t = 0.0
        self.completed = 0; self.missed = 0; self.preemptions = 0; self.hops = 0.0; self.arrived = 0
        self.reward_acc = 0.0
        self.queues = [[] for _ in range(D)]
        self.chain_pool = {}           # chain_id -> list[JobV2] 未释放节点
        self.busy_until = np.zeros(self.P)
        self.busy_job = [None] * self.P
        self.heat = np.zeros(D)
        self.arr_ema = np.zeros(D)
        self.comp_ema = np.zeros(D)
        self.miss_ema = np.zeros(D)
        self._feat_ring = []
        self._last_arr = np.zeros(D)
        self._walk = None
        self._next_chain = 0

    # ---------- 到达: 链头入队 ----------
    def _arrive(self):
        s = self.spec; t = self.t
        lam = s["base"].copy()
        if s["pattern"] == "onoff":
            on = (t % s["period"]) < (s["period"] * 0.5)
            burst = 1.0 + (s["amp"] * 3.0 if on else -s["amp"] * 1.5)
            lam[0:3] *= max(0.2, burst); lam[3:6] *= (0.5 + s["amp"])
        elif s["pattern"] == "spike":
            lam[3:6] *= (1.0 + s["amp"] * 6.0 * np.exp(-((t % s["period"]) - 2.0) ** 2 / 2.0))
            lam[0:3] *= 0.6
        elif s["pattern"] == "sin":
            for d in range(D):
                ph = 2.0 * np.pi * (t / s["period"] + 0.15 * d)
                lam[d] *= max(0.1, 1.0 + s["amp"] * np.sin(ph))
        elif s["pattern"] == "walk":
            if self._walk is None:
                self._walk = lam.copy()
            self._walk = np.clip(self._walk + self.rng.normal(0, 0.02, D), 0.02, 0.25)
            lam = self._walk.copy()
        self._last_arr = lam.copy()
        self.arr_ema = 0.6 * self.arr_ema + 0.4 * lam
        for d in range(D):
            k = int(self.rng.poisson(lam[d]))
            slack0 = s["slack"] * (1.0 + 0.5 * self.rng.random())
            for _ in range(k):
                v = int(self.rng.integers(1, 4))
                if d in (3, 5):
                    v = min(4, v * 2)
                ln = 1 if self.deps == 0 else int(self.rng.integers(1, self.deps + 1))
                cid = self._next_chain; self._next_chain += 1
                nodes = []
                for i in range(ln):
                    jj = JobV2(d, cid, i, ln, t, int(slack0) + 3 + i * 4,
                               3 + int(self.rng.integers(0, 4)), v)
                    nodes.append(jj)
                    self.arrived += 1
                self.chain_pool[cid] = nodes
                head = nodes[0]
                head.arr = t
                self.queues[d].append(head)   # 仅链头可派发

    # ---------- 链推进: 节点完成 → 后继入队 ----------
    def _release_successor(self, jj: JobV2):
        nodes = self.chain_pool.get(jj.chain)
        if nodes is None:
            return
        nxt = jj.idx + 1
        if nxt < len(nodes):
            succ = nodes[nxt]
            succ.arr = self.t
            self.queues[succ.dom].append(succ)
        else:
            self.chain_pool.pop(jj.chain, None)

    # ---------- 特征 (F=10) ----------
    def _features(self):
        feats = np.zeros((D, 10))
        _busy = [j for j in self.busy_job if j is not None]
        util = len(_busy) / self.P
        for d in range(D):
            q = self.queues[d]
            ql = len(q)
            head_slack = (q[0].deadline - self.t) / 20.0 if q else 0.0
            head_value = q[0].value / 4.0 if q else 0.0
            ready = sum(1 for jj in q if not jj.started) / max(len(q), 1)
            mx = max((jj.n_chain - jj.idx for jj in q), default=0)
            feats[d, 0] = ql / 8.0
            feats[d, 1] = float(np.clip(head_slack, 0, 2))
            feats[d, 2] = sum(1 for j in _busy if j.dom == d) / self.P - util
            feats[d, 3] = self.heat[d] / 2.0
            feats[d, 4] = head_value
            feats[d, 5] = np.clip(self.arr_ema[d], 0, 1.5) / 1.5
            feats[d, 6] = ready
            feats[d, 7] = np.clip(mx, 0, 4) / 4.0
            feats[d, 8] = np.clip(self.comp_ema[d], 0, 4) / 4.0
            feats[d, 9] = np.clip(self.miss_ema[d], 0, 1)
        return feats

    def state_field(self, lag: int = 0):
        if lag <= 0 or len(self._feat_ring) < lag + 1:
            cur = self._features(); prev = self._feat_ring[0] if self._feat_ring else cur
        else:
            cur = self._feat_ring[-lag]
            prev = self._feat_ring[-lag - 1] if lag + 1 <= len(self._feat_ring) else cur
        return cur.astype(complex) + 1j * (cur - prev)

    # ---------- 主循环 (0.5 粒度) ----------
    def run(self, policy=None):
        self.t = 0.0
        self.completed = 0; self.missed = 0; self.preemptions = 0; self.hops = 0.0; self.arrived = 0
        self.reward_acc = 0.0
        self.queues = [[] for _ in range(D)]
        self.chain_pool = {}
        self.busy_until = np.zeros(self.P)
        self.busy_job = [None] * self.P
        self.heat = np.zeros(D); self.arr_ema = np.zeros(D)
        self.comp_ema = np.zeros(D); self.miss_ema = np.zeros(D)
        self._feat_ring = [self._features()]
        self._last_arr = np.zeros(D); self._walk = None; self._next_chain = 0
        mult = np.ones(D)
        steps = int(self.H / self.subtick)
        util_acc = 0.0
        for _ in range(steps):
            if self.t >= self.H:
                break
            if abs(self.t - round(self.t)) < 1e-9:
                self._arrive()
            # 完成结算
            for p in range(self.P):
                jj = self.busy_job[p]
                if jj is not None and self.busy_until[p] <= self.t + 1e-9:
                    jj.done = True
                    self.completed += 1
                    self.reward_acc += jj.value
                    self.comp_ema[jj.dom] = 0.8 * self.comp_ema[jj.dom] + 0.2 * 1.0
                    self._release_successor(jj)
                    self.busy_job[p] = None
            # 运行中作业进度推进 (抢占恢复用)
            for p in range(self.P):
                jj = self.busy_job[p]
                if jj is not None and self.busy_until[p] > self.t + 1e-9:
                    jj.progress += self.subtick * self.speed[p, jj.dom] / (1.0 + self.spec["gamma"] * self.heat[jj.dom])
            # 热 (空忙列表保护: 无作业时 load=0, 防 NaN)
            load = np.zeros(D)
            for _p in range(self.P):
                _j = self.busy_job[_p]
                if _j is not None:
                    load[_j.dom] += 1.0
            load /= self.P
            amb = self.spec.get("ambient", 0.0)
            self.heat = self.heat * 0.9 + 0.1 * load + (0.05 * amb * (0.5 + 0.5 * np.sin(2 * np.pi * self.t / 20.0)) if amb else 0.0)
            # 到期丢单 (链头) — 连带整链作废
            for d in range(D):
                q = self.queues[d]
                while q and (q[0].deadline - self.t) <= 0:
                    jh = q.pop(0)
                    nodes = self.chain_pool.pop(jh.chain, [jh])
                    for rem in nodes:
                        if rem is jh or not rem.done:
                            rem.missed = True
                            self.missed += 1
                            self.reward_acc -= 4.0 * rem.value
                    self.miss_ema[d] = 0.8 * self.miss_ema[d] + 0.2 * 1.0
            # 决策
            if policy is not None:
                mult = np.clip(np.asarray(policy(self.state_field(0)), float), 0.1, 10.0)
            # 派发 + 抢占: 遍历 PCU, 空闲者选最优队首; 繁忙低价值者可被高价值紧急者抢占
            order = list(range(self.P))
            for p in order:
                jj = self.busy_job[p]
                can_preempt_self = False
                if jj is not None and self.preempt and jj.value <= 1:
                    # 找高价值紧急链头
                    for d in range(D):
                        if self.queues[d]:
                            jh = self.queues[d][0]
                            if (jh.deadline - self.t) <= 4 and jh.value >= 2 * jj.value + 1:
                                can_preempt_self = True
                                break
                if jj is not None and not can_preempt_self:
                    continue
                # 选作业 (含可能替换自身)
                best = None; best_score = None
                for d in range(D):
                    if not self.queues[d]:
                        continue
                    jh = self.queues[d][0]
                    hop = float(np.abs(self.pos[p, 0] - self.home_pos[d][0]) + np.abs(self.pos[p, 1] - self.home_pos[d][1]))
                    score = (jh.deadline - self.t + 1) / max(mult[d], 0.05) / max(self.speed[p, d], 0.02)
                    score += hop * self.hop_cost / max(mult[d], 0.05)
                    if best_score is None or score < best_score:
                        best_score = score; best = (d, jh, hop)
                if best is not None:
                    d, jh, hop = best
                    if jj is not None and jh is not jj:
                        # 抢占: 当前作业保留 80% 进度重新排队(放回队首? 放回队尾保序) → 简化: 直接返回队首
                        jj.started = False
                        jj.progress *= 0.8
                        self.queues[jj.dom].insert(0, jj)
                        self.preemptions += 1
                        self.reward_acc -= 1   # 抢占惩罚
                    self.queues[d].pop(0)
                    jh.started = True
                    self.busy_job[p] = jh
                    rem_work = max(jh.work - jh.progress, 0.5)
                    lat = (rem_work) / self.speed[p, d] * (1.0 + self.spec["gamma"] * self.heat[d])
                    self.busy_until[p] = self.t + lat * 2 * self.subtick / (2 * self.subtick) * 0.5 * 2 * self.subtick * 2
                    self.hops += hop
            util_acc += float(np.mean([j is not None for j in self.busy_job]))
            self.t += self.subtick
            self._feat_ring.append(self._features())
            if len(self._feat_ring) > 24:
                self._feat_ring.pop(0)
        return {
            "profile": self.profile, "t": self.t, "arrived": self.arrived,
            "completed": self.completed, "missed": self.missed,
            "miss_ratio": self.missed / max(self.arrived, 1),
            "reward": self.reward_acc, "util": util_acc / max(steps, 1),
            "preemptions": self.preemptions, "hops": self.hops,
        }

def suite(horizon: int = 90, seed: int = 3, out_json: str = None):
    """争用套件: load_scale 1.55 / slack_scale 0.8 制造压力, 展示 依赖链/抢占/拓扑 效应"""
    rows = []
    for profile in ("compute_burst", "quantum_io", "mixed"):
        for deps in (0, 2):
            for preempt in (False, True):
                e = PCUVirtualEnvV2(profile, horizon=horizon, seed=seed, deps=deps, preempt=preempt,
                                    load_scale=1.55, slack_scale=0.8)
                st = e.run(None)
                rows.append({"profile": profile, "deps": deps, "preempt": preempt, **st})
    if out_json is None:
        out_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "envv2_summary.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=1)
    return rows

if __name__ == "__main__":
    rows = suite()
    print("%-15s %4s %5s | %+7s %5s %7s %5s %6s %6s" % ("profile", "deps", "prem", "reward", "miss", "missR", "util", "prem#", "hops"))
    for r in rows:
        print("%-15s %4d %5s | %+7.1f %5d %7.3f %5.2f %6d %6.1f" % (
              r["profile"], r["deps"], str(r["preempt"]), r["reward"], r["missed"],
              r["miss_ratio"], r["util"], r["preemptions"], r["hops"]))
    print("envv2 suite -> python/weights/envv2_summary.json")