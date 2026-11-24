# -*- coding: utf-8 -*-
"""
nn_continuum.python.p1_temporal — P1/T3 轨: 时序编码 (T=16 帧) × REINFORCE 与 PPO-lite
================================================================================
观测: env.run 内部每 tick (policy 每 tick 被调用一次) 我们拿到 state_field 的实部
= 当前特征帧 (D,F)。策略包装器在自身 deque 里维护"最近 T=16 帧"(右对齐, 不足补零),
输入 = (D, F, T) 帧张量 → 每域独立 1D 卷积 (kernel 3, F→C=8, groups=D, 即 per-domain
独立卷积) → 时间均值池化 → tanh → 特征 (D*C)。
帧布局: 通道序 domain-major (d*F+f), 卷积分组 D → 每域独立参数。

两种变体 (同一 conv 主干):
  A. REINFORCE (temporal_f12):  复用 p1_rl 高斯 REINFORCE; 仅策略头 (head_mu)。
  B. PPO-lite (temporal_ppo_f12): 同主干 + value 头 (head_v) 共享 conv 特征并出,
     用 p1_rl.train_ppo 的 PPO-lite 优化器 (GAE γ=0.99 λ=0.95, clip 0.2,
     4 inner epochs, minibatch 32, lr 1e-3; agent_factory=TemporalAgent,
     value_fn=_VAdapter 共享主干)。预算 450 局 (与 PPO-lite-F12 450 局同口径)。

运行: python p1_temporal.py          (quick: REINFORCE 400 局 + temporal-PPO 450 局)
      P1_SMOKE=1 python p1_temporal.py
产物: weights/p1_temporal_raw.json  {temporal_f12, temporal_ppo_f12} (p1_compare 汇总)
"""
from __future__ import annotations
import os, sys, json, time, math, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights")
SMOKE = os.environ.get("P1_SMOKE", "0") == "1"
TP_EP    = int(os.environ.get("P1_TP_EP",    "60" if SMOKE else "400"))  # REINFORCE
TP_PPO_EP = int(os.environ.get("P1_TP_PPO_EP", "60" if SMOKE else "450"))  # PPO-lite

import torch
import torch.nn as nn
torch.set_num_threads(int(os.environ.get("P1_TORCH_THREADS", "4")))

import pcu_virtual_env as ve
import p1_rl as P                       # 只读复用 (自身轨文件): 训练器/评估器/17对

T_WIN = 16                              # 时序窗长 (tick)
CONV_C = 8


class TemporalConvNet(nn.Module):
    """帧张量 (D,F,T) → per-domain 独立 1D conv (groups=D) → 时间池化 → tanh 特征。
    forward_t: 特征 → head_mu → mult=1+softplus;   forward_v_t: 特征 → head_v → V。
    value 头与策略头共享同一 conv 主干 (T3: 同主干并出)。"""

    def __init__(self, D: int = 6, F: int = 12, T: int = 16, C: int = 8, seed: int = 0):
        super().__init__()
        self.D, self.F, self.T, self.C = D, F, T, C
        self.inp = D * F * T
        g = torch.Generator(); g.manual_seed(int(seed))
        self.conv = nn.Conv1d(in_channels=D * F, out_channels=D * C,
                              kernel_size=3, groups=D)          # 每域独立 F→C
        self.head_mu = nn.Linear(D * C, D)                      # 策略头
        self.head_v = nn.Linear(D * C, 1)                       # value 头 (共享主干)
        nn.init.xavier_uniform_(self.conv.weight, generator=g)
        nn.init.zeros_(self.conv.bias)
        nn.init.xavier_uniform_(self.head_mu.weight, generator=g)
        nn.init.zeros_(self.head_mu.bias)
        nn.init.xavier_uniform_(self.head_v.weight, generator=g)
        nn.init.zeros_(self.head_v.bias)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D*F*T) → (B, D, F, T) → 通道序 domain-major (B, D*F, T) → conv
        B = x.shape[0]
        xb = x.view(B, self.D, self.F, self.T).reshape(B, self.D * self.F, self.T)
        h = self.conv(xb)                    # (B, D*C, T-2)
        h = h.mean(dim=2)                    # 时间均值池化 (B, D*C)
        return torch.tanh(h)

    def forward_t(self, x: torch.Tensor) -> torch.Tensor:
        """(B, D*F*T) → mult (B,D) = 1 + softplus(head_mu(features))。"""
        return 1.0 + nn.functional.softplus(self.head_mu(self._features(x)))

    def forward_v_t(self, x: torch.Tensor) -> torch.Tensor:
        """(B, D*F*T) → V (B,) (value 头, 与策略共享主干)。"""
        return self.head_v(self._features(x))[:, 0]

    def forward(self, state):
        raise NotImplementedError("temporal net 只能经 TemporalAgent 运行")


class TemporalAgent(P.GaussAgent):
    """高斯策略 + 16 帧 ring: act/act_det 内部维护 deque 并给出帧张量平铺 piece。"""

    def __init__(self, net: TemporalConvNet, sigma0: float = 0.05,
                 sigma_end: float = 0.01, rng_seed: int = 0):
        super().__init__(net, sigma0=sigma0, sigma_end=sigma_end, rng_seed=rng_seed)
        self.dq = collections.deque(maxlen=net.T)

    def reset(self):
        self.dq.clear()

    def prepare_rollout(self, frac: float):
        # 时序网用 torch 前向 (帧→conv), 只需缓存当前 σ (np 权重缓存不适用)
        self._sig_np = self.eff_sigma(frac).detach().numpy()

    def _stack(self, state) -> np.ndarray:
        """决策 tick: 推入当前帧 (state 实部), 右对齐最近 T 帧 (不足补零) → 平铺。"""
        frame = np.asarray(state).real.astype(np.float32)   # (D,F)
        self.dq.append(frame)
        D, F = frame.shape
        T = self.dq.maxlen
        tensor = np.zeros((D, F, T), dtype=np.float32)
        off = T - len(self.dq)
        for k, fr in enumerate(self.dq):
            tensor[:, :, off + k] = fr
        return tensor.reshape(-1)                            # (D*F*T,)

    def act(self, state, frac):
        v = self._stack(state)
        with torch.no_grad():
            mu = self.net.forward_t(torch.from_numpy(v[None]))[0].numpy()
            sig = self.eff_sigma(frac).detach().numpy()
            a = mu + sig * self.rng.standard_normal(self.D)
        return a, v

    def act_det(self, state) -> np.ndarray:
        v = self._stack(state)
        with torch.no_grad():
            return self.net.forward_t(torch.from_numpy(v[None]))[0].numpy()


class _VAdapter(nn.Module):
    """value 头适配器: 包装共享主干 net 的 forward_v_t, 使 PPO 值函数与策略同主干。
    (自身无参数; optimizer 经 p1_rl.train_ppo 的按-id 去重只注册主干参数一次。)"""

    def __init__(self, net: TemporalConvNet):
        super().__init__()
        self.net = net

    def forward_t(self, x: torch.Tensor) -> torch.Tensor:
        return self.net.forward_v_t(x)


def main():
    print("== p1_temporal (16-tick ring conv; REINFORCE + PPO-lite) ==", flush=True)
    t0 = time.perf_counter()
    pairs = P.build_train_pairs()
    assert len(pairs) == 17
    D = len(ve.DOMAINS); F = ve.PCUVirtualEnv.F_DEEP
    out = os.path.join(WEIGHTS, "p1_temporal_raw.json")
    results = {}

    # ---- A. REINFORCE (400 局, 复现既有行) ----
    print("\n-- temporal REINFORCE (%d episodes) --" % TP_EP, flush=True)
    net1 = TemporalConvNet(D=D, F=F, T=T_WIN, C=CONV_C, seed=0)
    ag1 = TemporalAgent(net1, rng_seed=0)
    res1 = P.train_reinforce(ag1, pairs, deep=True, K=TP_EP, print_every=25, eval_every=100)
    ev1 = P.full_eval(ag1, deep=True)
    res1.update(ev1); res1["method"] = "temporal_f12"
    res1["F"] = F; res1["T"] = T_WIN; res1["C"] = CONV_C
    results["temporal_f12"] = res1
    print("  final: train17=%.1f battery=%.2f stress=%.2f (miss %.1f) canon=%.2f  runs=%d  [%.0f s]" %
          (ev1["train17_sum"], ev1["battery_reward"], ev1["stress_reward"],
           ev1["stress_missed"], ev1["canon_mean"], res1["total_runs"], res1["wall_s"]), flush=True)

    # ---- B. PPO-lite (450 局): 同 conv 主干, value 头并出, 复用 p1_rl.train_ppo ----
    print("\n-- temporal PPO-lite (%d episodes, shared conv backbone + value head) --" % TP_PPO_EP,
          flush=True)
    net2 = TemporalConvNet(D=D, F=F, T=T_WIN, C=CONV_C, seed=0)
    vnet = _VAdapter(net2)
    res2 = P.train_ppo(net2, pairs, deep=True, K=TP_PPO_EP, eval_every=100,
                       agent_factory=lambda n: TemporalAgent(n, rng_seed=0),
                       value_fn=vnet)
    ag2 = TemporalAgent(net2, rng_seed=0)
    ev2 = P.full_eval(ag2, deep=True)
    res2.update(ev2); res2["method"] = "temporal_ppo_f12"
    res2["F"] = F; res2["T"] = T_WIN; res2["C"] = CONV_C
    results["temporal_ppo_f12"] = res2
    print("  final: train17=%.1f battery=%.2f stress=%.2f (miss %.1f) canon=%.2f  runs=%d  [%.0f s]" %
          (ev2["train17_sum"], ev2["battery_reward"], ev2["stress_reward"],
           ev2["stress_missed"], ev2["canon_mean"], res2["total_runs"], res2["wall_s"]), flush=True)

    os.makedirs(WEIGHTS, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=1)
    print("== p1_temporal done in %.1f s -> %s ==" % (time.perf_counter() - t0, out), flush=True)


if __name__ == "__main__":
    main()
    sys.exit(0)
