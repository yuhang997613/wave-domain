# -*- coding: utf-8 -*-
"""
nn_continuum.python.p1_rl — P1 轨: torch 梯度 RL (高斯 REINFORCE + PPO-lite) vs CEM
================================================================================
策略: 单帧观测 = env.state_field(lag) 复场 (D,F) 的实部/虚部拼接 → 实值 MLP
      (2·D·F → 32 tanh → D) → mult = 1 + softplus  (与 wave_net 输出同语义,
      且 param_vector/set_params/forward 接口兼容 WaveNetPolicy → 可直接喂给
      train_wave_scheduler.cem_train 做"同网络架构、同交互预算"的零阶对照)。

动作 = 确定性 mult + 高斯扰动: a = mu + sigma·eps, sigma 逐维可学 (exp(logsigma),
初值 0.05) 再乘全局退火尺度 (0.05 → 0.01, 线性退火)。log pi = 高斯对数似然
(REINFORCE score function 用固定样本 + 当前参数重算 logp, 无偏)。

奖励: env.run(policy_fn, trace=True) 的 trace 每 tick 有 reward_tick —— 每 tick 决策
后 (派发) 本 tick 的完成奖/丢单罚即该动作的即时奖励; 逐 tick 折现 γ=0.99 得
G_t; REINFORCE 用 G_t - per-tick-EMA baseline(指数移动平均回报族) 再 episode 内
白化 (减均值/除 std) 控梯度尺度; PPO-lite 用同折现 + GAE-lite(γ=0.99, λ=0.95)
+ 值头 (state→V MLP) + clip ε=0.2, 每批 1 局, 4 inner epochs, minibatch 32。

训练对: 复制 run_deep_pipeline 的 17 对构造 (规范10 + 抖动3 + 随机4, 种子 123
同逻辑) —— 与既有 CEM 深度管线同分布。快速预算: 与 CEM (pop14·epochs6·17对
≈1428 局 + 重评 119) 对齐到 ~1400 局; 可用环境变量裁剪。

运行: python p1_rl.py            (quick 完整对照)
      P1_SMOKE=1 python p1_rl.py (冒烟: 极小预算, 仅验代码路径)
产物: weights/p1_rl_raw.json (方法级结果供 p1_compare 汇总)
"""
from __future__ import annotations
import os, sys, json, time, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights")
SMOKE = os.environ.get("P1_SMOKE", "0") == "1"

import torch
import torch.nn as nn
torch.set_num_threads(int(os.environ.get("P1_TORCH_THREADS", "4")))

import pcu_virtual_env as ve
import train_wave_scheduler as tsw   # 只读复用 cem_train / _fixed_pairs / evaluate

HORIZON = 100
GAMMA = 0.99

# ---------------- 预算 (局 = env.run 一次) ----------------
# CEM(pop14·epochs6·17对) = 6·14·17=1428 局 + 末轮重评 7·17=119 → 1547
RL_EP_F12  = int(os.environ.get("P1_RL_EP",  "420" if SMOKE else "700"))  # REINFORCE F12
RL_EP_F7   = int(os.environ.get("P1_RL_EP7", "420" if SMOKE else "600"))  # REINFORCE F7
PPO_EP     = int(os.environ.get("P1_PPO_EP", "200" if SMOKE else "450"))   # PPO-lite F12
CEM_EPOCHS = {"F12": int(os.environ.get("P1_CEM_E12", "2" if SMOKE else "3")),
              "F7": int(os.environ.get("P1_CEM_E7",  "2" if SMOKE else "3"))}
CEM_POP    = 8 if SMOKE else 14


def build_train_pairs():
    """与 run_deep_pipeline 完全相同的 17 对 (确定性种子 123):
    规范10 (TRAIN_PROFILES × seeds 5,11) + 近域抖动 3 + 完全随机形态 4。"""
    canon_pairs = tsw._fixed_pairs(ve.TRAIN_PROFILES)          # 10
    rr = np.random.default_rng(123)
    jit_pairs = [ve.jitter_spec_pair(rr) for _ in range(3)]    # 3
    rand_cycle = ["onoff", "spike", "sin", "const", "walk"]
    rand_pairs = [(ve.random_spec(rr, pattern=rand_cycle[i % len(rand_cycle)]),
                   int(rr.integers(0, 2000))) for i in range(4)]  # 4
    return canon_pairs + jit_pairs + rand_pairs


def build_battery():
    return ve.make_battery(77, 8)


# ================= 实值 MLP 策略 (单帧观测) =================
class MuMLP(nn.Module):
    """确定性 mean-mult 网络。与 WaveNetPolicy 同接口 (n_params/param_vector/
    set_params/forward) → 可交给 cem_train 做同架构 CEM 对照。"""

    def __init__(self, D: int = 6, F: int = 12, hidden: int = 32, seed: int = 0):
        super().__init__()
        self.D, self.F, self.hidden = D, F, hidden
        self.inp = 2 * D * F
        g = torch.Generator(); g.manual_seed(int(seed))
        self.fc1 = nn.Linear(self.inp, hidden)
        self.fc2 = nn.Linear(hidden, D)
        nn.init.xavier_uniform_(self.fc1.weight, generator=g)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight, generator=g)
        nn.init.zeros_(self.fc2.bias)
        self.refresh_np()

    # --- torch 批量前向 (B,2DF) → mu (B,D) = 1+softplus ---
    def forward_t(self, x: torch.Tensor) -> torch.Tensor:
        return 1.0 + nn.functional.softplus(self.fc2(torch.tanh(self.fc1(x))))

    @staticmethod
    def feat_vec(state: np.ndarray) -> np.ndarray:
        s = np.asarray(state)
        return np.concatenate([s.real.ravel(), s.imag.ravel()]).astype(np.float32)

    # ---- numpy 前向 (每 tick 调用; torch 仅用于批量 logp/更新) ----
    def refresh_np(self):
        with torch.no_grad():
            self._W1 = self.fc1.weight.detach().numpy().astype(np.float64)  # (H, inp)
            self._b1 = self.fc1.bias.detach().numpy().astype(np.float64)
            self._W2 = self.fc2.weight.detach().numpy().astype(np.float64)  # (D, H)
            self._b2 = self.fc2.bias.detach().numpy().astype(np.float64)

    def np_forward(self, v: np.ndarray) -> np.ndarray:
        """v: (2DF,) → mu (D,) = 1+softplus。依赖 refresh_np 的缓存。"""
        h = np.tanh(v @ self._W1.T + self._b1)
        u = h @ self._W2.T + self._b2
        return 1.0 + np.log1p(np.exp(np.clip(u, -30.0, 30.0)))

    # --- numpy/env 接口: state 复场 (D,F) → mult (D,) ---
    def forward(self, state: np.ndarray) -> np.ndarray:
        return self.np_forward(self.feat_vec(state))

    @property
    def n_params(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def param_vector(self) -> np.ndarray:
        return np.concatenate([p.detach().numpy().ravel() for p in self.parameters()]).astype(np.float64)

    def set_params(self, theta: np.ndarray):
        th = torch.as_tensor(np.asarray(theta, np.float32))
        i = 0
        with torch.no_grad():
            for p in self.parameters():
                n = p.numel()
                p.copy_(th[i:i + n].reshape(p.shape)); i += n
        self.refresh_np()


class ValueMLP(nn.Module):
    """值头 (PPO-lite): state → V 标量。与 MuMLP 输入相同。"""

    def __init__(self, D: int = 6, F: int = 12, hidden: int = 32, seed: int = 0):
        super().__init__()
        inp = 2 * D * F
        g = torch.Generator(); g.manual_seed(int(seed) + 101)
        self.fc1 = nn.Linear(inp, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        nn.init.xavier_uniform_(self.fc1.weight, generator=g)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight, generator=g)
        nn.init.zeros_(self.fc2.bias)

    def forward_t(self, x: torch.Tensor) -> torch.Tensor:   # (B,2DF) → (B,)
        return self.fc2(torch.tanh(self.fc1(x)))[:, 0]


# ================= 高斯策略智能体 (REINFORCE / PPO 共享) =================
class GaussAgent:
    """单帧高斯策略: net (MuMLP) + 逐维 logσ。σ 有效值 = sched_scale(frac)·exp(logσ)。
    act/act_det/logp_and_entropy/reset 构成 RL 训练器通用接口 (p1_temporal 复用)。"""

    def __init__(self, net: MuMLP, sigma0: float = 0.05, sigma_end: float = 0.01,
                 rng_seed: int = 0):
        self.net = net
        self.D = net.D
        self.sigma0, self.sigma_end = sigma0, sigma_end
        self.logsigma = nn.Parameter(torch.full((self.D,), math.log(sigma0)))
        self.rng = np.random.default_rng(rng_seed)

    def sched_scale(self, frac: float) -> float:
        """退火乘子: frac∈[0,1] → scale 从 1 → sigma_end/sigma0 (=0.2), 对数线性。"""
        lo = self.sigma_end / self.sigma0
        return float(math.exp((1.0 - frac) * math.log(1.0) + frac * math.log(lo)))

    def eff_sigma(self, frac: float) -> torch.Tensor:
        return self.sched_scale(frac) * torch.exp(self.logsigma)

    # ---- rollout: 采样动作 (记录 state 向量) ----
    def prepare_rollout(self, frac: float):
        """每局开始: 缓存 np 权重与当前 σ (σ 有效值 = sched_scale·exp(logσ))。"""
        self.net.refresh_np()
        self._sig_np = self.eff_sigma(frac).detach().numpy()

    def act(self, state: np.ndarray, frac: float):
        v = self.net.feat_vec(state)
        mu = self.net.np_forward(v)
        a = mu + self._sig_np * self.rng.standard_normal(self.D)
        return a, v

    # ---- 确定性动作 (评估用) ----
    def act_det(self, state: np.ndarray) -> np.ndarray:
        self.net.refresh_np()
        return self.net.np_forward(self.net.feat_vec(state))

    # ---- 批量 log π(a|s) 与熵 (梯度流经 net 参数 与 logsigma) ----
    def logp_and_entropy(self, S: np.ndarray, A: np.ndarray, frac: float):
        S = torch.as_tensor(S, dtype=torch.float32)
        A = torch.as_tensor(A, dtype=torch.float32)
        mu = self.net.forward_t(S)                 # (B,D)
        sig = self.eff_sigma(frac)                 # (D,)
        z = (A - mu) / sig
        logdet = sig.log().sum()
        logp = -0.5 * (z * z).sum(dim=1) - logdet - 0.5 * self.D * math.log(2.0 * math.pi)
        ent = float(logdet.item()) + 0.5 * self.D * (1.0 + math.log(2.0 * math.pi))  # 每样本常数
        return logp, ent

    def reset(self):
        pass


# ================= 通用 REINFORCE 训练器 =================
def train_reinforce(agent, pairs, deep: bool, K: int = 1400, gamma: float = GAMMA,
                    lr: float = 3e-3, alpha_ent: float = 1e-3, horizon: int = HORIZON,
                    print_every: int = 25, eval_every: int = 100, rng_seed: int = 7):
    """episodic 高斯 REINFORCE。curve = (ep, return); periodic = (累计局数, 17对和)。"""
    t0 = time.perf_counter()
    opt = torch.optim.Adam([
        {"params": list(agent.net.parameters()), "lr": lr},
        {"params": [agent.logsigma], "lr": lr},
    ])
    np.random.seed(rng_seed)
    torch.manual_seed(rng_seed)
    n_pairs = len(pairs)
    b_t = None                       # per-tick EMA 基线 (指数移动平均回报族)
    ema_beta = 0.98
    curve, periodic = [], []
    total_runs = 0
    for ep in range(K):
        frac = float(ep) / max(K - 1, 1)
        spec, sd = pairs[ep % n_pairs]
        if isinstance(spec, str):
            env = ve.make_env(spec, horizon=horizon, seed=int(sd), deep=deep)
        else:
            env = ve.make_env_spec(spec, horizon=horizon, seed=int(sd), deep=deep)
        agent.reset()
        agent.prepare_rollout(frac)
        rec_s, rec_a = [], []
        def policy_fn(state):
            a, v = agent.act(state, frac)
            rec_s.append(v); rec_a.append(a)
            return a
        stats, tr = env.run(policy_fn, trace=True)
        r = np.asarray([e["reward_tick"] for e in tr], dtype=np.float64)
        Hh = len(r)
        # 折现回报 G_t
        G = np.zeros(Hh)
        acc = 0.0
        for t in range(Hh - 1, -1, -1):
            acc = r[t] + gamma * acc
            G[t] = acc
        # per-tick EMA 基线 + episode 内白化控梯度尺度
        if b_t is None or len(b_t) != Hh:
            b_t = np.zeros(Hh)
        A = G - b_t
        A = (A - A.mean()) / (A.std() + 1e-6)
        b_t = ema_beta * b_t + (1.0 - ema_beta) * G
        S = np.stack(rec_s).astype(np.float32)
        Ab = np.stack(rec_a).astype(np.float32)
        At = torch.as_tensor(A, dtype=torch.float32)
        opt.zero_grad()
        logp, ent = agent.logp_and_entropy(S, Ab, frac)
        loss = -(logp * At).mean() - alpha_ent * float(ent)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(agent.net.parameters()) + [agent.logsigma], max_norm=1.0)
        opt.step()
        total_runs += 1
        ret = float(stats["reward"])
        curve.append((ep, ret))
        # 周期确定性评估: 17 对和 (与 CEM epoch-best 可比)
        if (ep + 1) % eval_every == 0:
            s17 = eval_train17(agent, pairs, deep, horizon=horizon)
            total_runs += 17
            periodic.append([total_runs, s17])
        if (ep + 1) % print_every == 0:
            w = curve[-print_every:]
            mean25 = float(np.mean([c[1] for c in w]))
            print("  [reinforce] ep %4d  R25=mean %+8.2f  last %+8.2f  runs %d" %
                  (ep + 1, mean25, ret, total_runs), flush=True)
    return {"curve": curve, "periodic": periodic, "episodes": K,
            "total_runs": total_runs, "wall_s": time.perf_counter() - t0}


# ================= PPO-lite (GAE-lite + 值头 + clip) =================
def train_ppo(net, pairs, deep: bool = True, K: int = 800, gamma: float = GAMMA,
              lam: float = 0.95, clip_eps: float = 0.2, lr: float = 1e-3,
              inner_epochs: int = 4, minibatch: int = 32, alpha_ent: float = 1e-3,
              horizon: int = HORIZON, print_every: int = 25, eval_every: int = 50,
              sigma0: float = 0.05, sigma_end: float = 0.01, rng_seed: int = 11,
              agent_factory=None, value_fn=None):
    """PPO-lite (GAE γ=0.99 λ=0.95, clip ε=0.2, 4 inner epochs, minibatch 32, lr 1e-3)。
    通用化 (时序共享主干复用): net 实现 forward_t(S_batch)->mu (B,D) (MuMLP 或时序网);
    agent_factory(net)->agent (默认 GaussAgent; 时序需 TemporalAgent 维护帧 ring);
    value_fn: 具 forward_t(S)->V (B,) 的模块 (默认独立 ValueMLP; 共享主干时传值头适配器,
    optimizer 参数按 id 去重防重复注册)。"""
    t0 = time.perf_counter()
    agent = agent_factory(net) if agent_factory is not None else         GaussAgent(net, sigma0=sigma0, sigma_end=sigma_end, rng_seed=rng_seed)
    vnet = value_fn if value_fn is not None else ValueMLP(D=net.D, F=net.F, seed=rng_seed)
    pset = {}
    for p in net.parameters():
        pset[id(p)] = p
    pset[id(agent.logsigma)] = agent.logsigma
    for p in vnet.parameters():
        pset[id(p)] = p
    opt = torch.optim.Adam(list(pset.values()), lr=lr)
    np.random.seed(rng_seed); torch.manual_seed(rng_seed)
    shuffle_rng = np.random.default_rng(0)
    n_pairs = len(pairs)
    curve, periodic = [], []
    total_runs = 0
    for ep in range(K):
        frac = float(ep) / max(K - 1, 1)
        spec, sd = pairs[ep % n_pairs]
        if isinstance(spec, str):
            env = ve.make_env(spec, horizon=horizon, seed=int(sd), deep=deep)
        else:
            env = ve.make_env_spec(spec, horizon=horizon, seed=int(sd), deep=deep)
        agent.reset()
        agent.prepare_rollout(frac)
        rec_s, rec_a = [], []
        def policy_fn(state):
            a, v = agent.act(state, frac)
            rec_s.append(v); rec_a.append(a)
            return a
        stats, tr = env.run(policy_fn, trace=True)
        r = np.asarray([e["reward_tick"] for e in tr], dtype=np.float32)
        Hh = len(r)
        S = np.stack(rec_s).astype(np.float32)
        Ab = np.stack(rec_a).astype(np.float32)
        # GAE-lite
        with torch.no_grad():
            V = vnet.forward_t(torch.as_tensor(S)).numpy()
        Vnext = np.concatenate([V[1:], np.zeros(1)])
        delta = r + gamma * Vnext - V
        A = np.zeros(Hh)
        acc = 0.0
        for t in range(Hh - 1, -1, -1):
            acc = delta[t] + gamma * lam * acc
            A[t] = acc
        Gt = A + V                                   # 值目标
        At = torch.as_tensor(A, dtype=torch.float32)
        Gt_t = torch.as_tensor(Gt, dtype=torch.float32)
        with torch.no_grad():
            logp_old, _ent_old = agent.logp_and_entropy(S, Ab, frac)
        idx = np.arange(Hh)
        for _ in range(inner_epochs):
            shuffle_rng.shuffle(idx)
            for j in range(0, Hh, minibatch):
                mb = idx[j:j + minibatch]
                Sb = torch.as_tensor(S[mb]); Ab_t = torch.as_tensor(Ab[mb])
                mbA = At[mb].clone()
                mbA = (mbA - mbA.mean()) / (mbA.std() + 1e-6)
                logp_new, ent = agent.logp_and_entropy(Sb.numpy(), Ab_t.numpy(), frac)
                ent = float(ent)
                ratio = torch.exp(logp_new - logp_old[mb])
                surr1 = ratio * mbA
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mbA
                loss_p = -torch.min(surr1, surr2).mean()
                vpred = vnet.forward_t(Sb)
                loss_v = ((vpred - Gt_t[mb]) ** 2).mean()
                loss = loss_p + 0.5 * loss_v - alpha_ent * float(ent)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(pset.values()), max_norm=1.0)
                opt.step()
        total_runs += 1
        ret = float(stats["reward"])
        curve.append((ep, ret))
        if (ep + 1) % eval_every == 0:
            s17 = eval_train17(agent, pairs, deep, horizon=horizon)
            total_runs += 17
            periodic.append([total_runs, s17])
        if (ep + 1) % print_every == 0:
            w = curve[-print_every:]
            mean25 = float(np.mean([c[1] for c in w]))
            print("  [ppo]       ep %4d  R25=mean %+8.2f  last %+8.2f  runs %d" %
                  (ep + 1, mean25, ret, total_runs), flush=True)
    return {"curve": curve, "periodic": periodic, "episodes": K,
            "total_runs": total_runs, "wall_s": time.perf_counter() - t0}


# ================= 确定性评估 =================
def _run_det(agent, env):
    agent.reset()
    return env.run(lambda s: np.asarray(agent.act_det(s), dtype=float))


def eval_train17(agent, pairs, deep: bool, horizon: int = HORIZON):
    tot = 0.0
    for spec, sd in pairs:
        if isinstance(spec, str):
            env = ve.make_env(spec, horizon=horizon, seed=int(sd), deep=deep)
        else:
            env = ve.make_env_spec(spec, horizon=horizon, seed=int(sd), deep=deep)
        tot += _run_det(agent, env)["reward"]
    return float(tot)


def full_eval(agent, deep: bool, horizon: int = HORIZON, seeds=(0, 1, 2)):
    """电池零样本 + stress_variance + canon + 17对和。
    电池定义与 run_deep_pipeline 一致: make_battery(77,8) × seeds 0..2。"""
    battery = build_battery()
    # 电池: 与 tsw.evaluate 同语义 (按 profile name 分组取均值, 同名覆盖) → 与
    # weights/deep_summary.json 基线可比 (make_battery 会产出同名 profile)。
    per_name_r = {}
    per_name_m = {}
    for prof in battery:
        rr = []; mm = []
        for sd in seeds:
            env = ve.make_env_spec(prof, horizon=horizon, seed=int(sd), deep=deep)
            st = _run_det(agent, env)
            rr.append(st["reward"]); mm.append(st["missed"])
        key = prof.get("name", "spec")
        per_name_r[key] = float(np.mean(rr))
        per_name_m[key] = float(np.mean(mm))
    b_r = list(per_name_r.values()); b_m = list(per_name_m.values())
    st_r, st_m, st_ratio = [], [], []
    for sd in seeds:
        env = ve.make_env(ve.TEST_PROFILE, horizon=horizon, seed=int(sd), deep=deep)
        st = _run_det(agent, env)
        st_r.append(st["reward"]); st_m.append(st["missed"]); st_ratio.append(st["miss_ratio"])
    canon_rewards = {}
    for prof in ve.TRAIN_PROFILES:
        rr = []
        for sd in seeds:
            env = ve.make_env(prof, horizon=horizon, seed=int(sd), deep=deep)
            rr.append(_run_det(agent, env)["reward"])
        canon_rewards[prof] = float(np.mean(rr))
    return {
        "battery_reward": float(np.mean(b_r)),
        "battery_missed": float(np.mean(b_m)),
        "stress_reward": float(np.mean(st_r)),
        "stress_missed": float(np.mean(st_m)),
        "stress_miss_ratio": float(np.mean(st_ratio)),
        "canon_mean": float(np.mean(list(canon_rewards.values()))),
        "canon": canon_rewards,
        "train17_sum": eval_train17(agent, build_train_pairs(), deep, horizon=horizon),
    }


# ================= 同架构 CEM 对照 =================
def cem_on_mlp(net: MuMLP, deep: bool, epochs: int = 6, pop: int = 14,
               rng_seed: int = 41, horizon: int = HORIZON):
    """train_wave_scheduler.cem_train 在 17 对上训练同一个 MuMLP (零阶, 同架构同预算)。"""
    pairs = build_train_pairs()
    res = tsw.cem_train(net, ve.TRAIN_PROFILES, pop=pop, epochs=epochs,
                        pairs=pairs, rng_seed=rng_seed, horizon=horizon, deep=deep)
    net.set_params(res["theta"])
    return res


def edf_baseline(horizon: int = HORIZON, seeds=(0, 1, 2)):
    """EDF 基线, 与 run_deep_pipeline 完全同语义 (tsw.evaluate: 电池按 name 分组)。"""
    battery = build_battery()
    ev = tsw.evaluate(None, battery, seeds=seeds, horizon=horizon)
    st = tsw.evaluate(None, [ve.TEST_PROFILE], seeds=seeds, horizon=horizon,
                      deep=True)[ve.TEST_PROFILE]
    return {"battery_reward": float(tsw.mean_over(ev)), "stress_reward": st["reward"],
            "stress_missed": st["missed"]}


# ================= 主流程 =================
def main():
    print("== p1_rl (torch gradient RL vs CEM) ==", flush=True)
    t_start = time.perf_counter()
    pairs = build_train_pairs()
    battery = build_battery()
    assert len(pairs) == 17 and len(battery) == 8
    print("train pairs: %d  battery: %d  torch %s  smoke=%s" %
          (len(pairs), len(battery), torch.__version__, SMOKE), flush=True)

    base = edf_baseline()
    print("EDF baseline: battery R=%.2f  stress R=%.2f miss=%.1f"
          % (base["battery_reward"], base["stress_reward"], base["stress_missed"]), flush=True)

    results = {"baseline_edf": base, "meta": {"horizon": HORIZON, "gamma": GAMMA}}

    print("\n-- REINFORCE F12 (%d episodes) --  [%.0f s elapsed]" % (RL_EP_F12, time.perf_counter() - t_start), flush=True)
    net12 = MuMLP(D=6, F=12, hidden=32, seed=0)
    ag12 = GaussAgent(net12, rng_seed=0)
    rl12 = train_reinforce(ag12, pairs, deep=True, K=RL_EP_F12)
    ev12 = full_eval(ag12, deep=True)
    rl12.update(ev12); rl12["method"] = "reinforce_f12"
    results["reinforce_f12"] = rl12
    print("  F12 final: train17=%.1f battery=%.2f stress=%.2f (miss %.1f) canon=%.2f" %
          (ev12["train17_sum"], ev12["battery_reward"], ev12["stress_reward"],
           ev12["stress_missed"], ev12["canon_mean"]), flush=True)

    print("\n-- REINFORCE F7 (%d episodes) --  [%.0f s elapsed]" % (RL_EP_F7, time.perf_counter() - t_start), flush=True)
    net7 = MuMLP(D=6, F=7, hidden=32, seed=0)
    ag7 = GaussAgent(net7, rng_seed=0)
    rl7 = train_reinforce(ag7, pairs, deep=False, K=RL_EP_F7)
    ev7 = full_eval(ag7, deep=False)
    rl7.update(ev7); rl7["method"] = "reinforce_f7"
    results["reinforce_f7"] = rl7
    print("  F7 final: train17=%.1f battery=%.2f stress=%.2f (miss %.1f) canon=%.2f" %
          (ev7["train17_sum"], ev7["battery_reward"], ev7["stress_reward"],
           ev7["stress_missed"], ev7["canon_mean"]), flush=True)

    print("\n-- PPO-lite F12 (%d episodes) --  [%.0f s elapsed]" % (PPO_EP, time.perf_counter() - t_start), flush=True)
    net12p = MuMLP(D=6, F=12, hidden=32, seed=0)
    pp = train_ppo(net12p, pairs, deep=True, K=PPO_EP, eval_every=100)
    agp = GaussAgent(net12p, rng_seed=0)
    evp = full_eval(agp, deep=True)
    pp.update(evp); pp["method"] = "ppo_f12"
    results["ppo_f12"] = pp
    print("  PPO final: train17=%.1f battery=%.2f stress=%.2f (miss %.1f) canon=%.2f" %
          (evp["train17_sum"], evp["battery_reward"], evp["stress_reward"],
           evp["stress_missed"], evp["canon_mean"]), flush=True)

    print("\n-- CEM on same MLP F12 (pop%d epochs%d) --  [%.0f s elapsed]" % (CEM_POP, CEM_EPOCHS["F12"], time.perf_counter() - t_start), flush=True)
    t0 = time.perf_counter()
    netc12 = MuMLP(D=6, F=12, hidden=32, seed=0)
    cem12 = cem_on_mlp(netc12, deep=True, epochs=CEM_EPOCHS["F12"], pop=CEM_POP)
    agc12 = GaussAgent(netc12, rng_seed=0)
    evc12 = full_eval(agc12, deep=True)
    runs12 = CEM_EPOCHS["F12"] * CEM_POP * 17 + (CEM_EPOCHS["F12"] + 1) * 17
    cem12.update(evc12)
    cem12.pop("theta", None); cem12.pop("pairs", None)
    cem12["method"] = "cem_mlp_f12"; cem12["episodes"] = runs12
    cem12["total_runs"] = runs12; cem12["wall_s"] = time.perf_counter() - t0
    results["cem_mlp_f12"] = cem12
    print("  CEM-F12 final: train17=%.1f battery=%.2f stress=%.2f (miss %.1f) canon=%.2f  runs=%d" %
          (evc12["train17_sum"], evc12["battery_reward"], evc12["stress_reward"],
           evc12["stress_missed"], evc12["canon_mean"], runs12), flush=True)

    print("\n-- CEM on same MLP F7 (pop%d epochs%d) --  [%.0f s elapsed]" % (CEM_POP, CEM_EPOCHS["F7"], time.perf_counter() - t_start), flush=True)
    t0 = time.perf_counter()
    netc7 = MuMLP(D=6, F=7, hidden=32, seed=0)
    cem7 = cem_on_mlp(netc7, deep=False, epochs=CEM_EPOCHS["F7"], pop=CEM_POP)
    agc7 = GaussAgent(netc7, rng_seed=0)
    evc7 = full_eval(agc7, deep=False)
    runs7 = CEM_EPOCHS["F7"] * CEM_POP * 17 + (CEM_EPOCHS["F7"] + 1) * 17
    cem7.update(evc7)
    cem7.pop("theta", None); cem7.pop("pairs", None)
    cem7["method"] = "cem_mlp_f7"; cem7["episodes"] = runs7
    cem7["total_runs"] = runs7; cem7["wall_s"] = time.perf_counter() - t0
    results["cem_mlp_f7"] = cem7
    print("  CEM-F7 final: train17=%.1f battery=%.2f stress=%.2f (miss %.1f) canon=%.2f  runs=%d" %
          (evc7["train17_sum"], evc7["battery_reward"], evc7["stress_reward"],
           evc7["stress_missed"], evc7["canon_mean"], runs7), flush=True)

    os.makedirs(WEIGHTS, exist_ok=True)
    out = os.path.join(WEIGHTS, "p1_rl_raw.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    print("\n== p1_rl done in %.1f s -> %s ==" % (time.perf_counter() - t_start, out), flush=True)


if __name__ == "__main__":
    main()
    sys.exit(0)
