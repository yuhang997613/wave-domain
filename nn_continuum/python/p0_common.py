# -*- coding: utf-8 -*-
"""
nn_continuum.python.p0_common — P0 共享工具 (统计化/消融/基线)

既有 train_wave_scheduler.run_deep_pipeline 无 seed 参数且结果被 _CACHE2 缓存
(多 seed 重跑会取到同一份缓存), 因此这里复制其函数体并参数化:
  · CEM rng 种子 (shallow 基 31 / deep 基 41 / adapt 基 99 各自偏移);
  · 训练剖面随机化种子 (默认 123), 电池种子 (默认 77), 评估/护栏种子;
  · 预算 (quick 降档: horizon=80, pop=10, epochs=5, adapt_epochs=3);
  · 消融: 深度策略 forward 前把 state_field 指定列族置零 (ColZeroPolicy, 不动 env)。

只读 import 既有模块, 不改任何既有文件。本文件仅定义可复用函数 (自身可被 -h 导入检查)。
"""
from __future__ import annotations
import os
import numpy as np

import wave_net as wn
import pcu_virtual_env as ve
import train_wave_scheduler as tws

HERE = os.path.dirname(os.path.abspath(__file__))


class ColZeroPolicy:
    """包装 WaveNetPolicy: forward 时把复状态场的指定列 (特征族) 实/虚部置零,
    使网络在训练与评估中都无法读到该特征族 (不动 env / state_field 本体)。"""

    def __init__(self, policy, cols):
        self.policy = policy
        self.cols = np.asarray(cols, int)
        self.calls = 0          # 记录 forward 被调用次数 (证明掩码路径在训练/评估中被执行)
        self.last_orig = None   # 最近一次输入原样副本 (非掩码, 验证不改 env 状态)
        self.last_zeroed = None # 传给内层 policy 的置零副本

    def set_params(self, theta):
        self.policy.set_params(theta)

    @property
    def n_params(self):
        return self.policy.n_params

    def forward(self, x):
        self.calls += 1
        self.last_orig = np.array(x, dtype=complex, copy=True)
        xc = np.array(x, dtype=complex, copy=True)
        if len(self.cols):
            xc[:, self.cols] = 0.0
        self.last_zeroed = xc
        return self.policy.forward(xc)

    def assert_mask_integrity(self):
        """自检: 掩码机制确实把目标列置零后传给内层 policy, 且不改动原输入。

        1) forward 被调用过 (掩码在训练/评估中实际执行, 非死代码);
        2) 内层收到的副本在特征族列上精确为 0;
        3) 非族列与原输入一致 (只删该族信息, 不动其它列);
        4) 原输入对象未被修改 (不污染 env / state_field)。"""
        assert self.calls > 0, "ColZeroPolicy.forward never invoked"
        assert self.last_zeroed is not None and self.last_orig is not None
        assert np.all(self.last_zeroed[:, self.cols] == 0.0),             "masked columns not zero in inner-policy input"
        keep = np.ones(self.last_orig.shape[1], bool)
        keep[self.cols] = False
        assert np.allclose(self.last_zeroed[:, keep], self.last_orig[:, keep]),             "non-family columns altered by masking"
        return {"calls": int(self.calls), "cols": [int(c) for c in self.cols]}


def _fixed_pairs(profiles, seeds=(5, 11)):
    return tws._fixed_pairs(profiles, seeds)


def _run_pair(spec, sd, deep, horizon, policy):
    """按 (剖面名|spec, seed) 跑一局; policy None = 基线 EDF"""
    if isinstance(spec, str):
        env = ve.make_env(spec, horizon=horizon, seed=sd, deep=deep)
    else:
        env = ve.make_env_spec(spec, horizon=horizon, seed=sd, deep=deep)
    if policy is None:
        return env.run(None)
    return env.run(lambda x: policy.forward(x))


def eval_flat(policy, specs, seeds=(0, 1, 2), horizon=100, deep=False):
    """逐 (spec, seed) 评估 → [stats...]; 避免 evaluate() 里按 spec_name 做 dict 键
    时同名剖面互相覆盖而丢样本 (电池里多个 *_jit / 同 pattern 随机剖面会撞名)。"""
    out = []
    for si, spec in enumerate(specs):
        for sd in seeds:
            st = dict(_run_pair(spec, sd, deep, horizon, policy))
            st["spec_idx"] = si
            st["spec_name"] = spec.get("name", "spec") if isinstance(spec, dict) else spec
            out.append(st)
    return out


def mean_key(stats, key="reward"):
    if not stats:
        return float("nan")
    return float(np.mean([s[key] for s in stats]))


def _build_policy(prog, n_features, seed):
    return wn.build_from_program(prog, n_features=n_features, seed=seed)[0]


def _load_prog():
    import toolchain as tc
    src = open(os.path.join(HERE, "..", "examples", "wave_policy.nnqs"), encoding="utf-8").read()
    prog = tc.Parser(tc.lex(src)).parse()
    assert not tc.cross_check(prog), tc.cross_check(prog)
    return prog


def param_deep_pipeline(offset=0, horizon=80, pop=10, epochs_sh=5, epochs_dp=5,
                        adapt_epochs=3, n_jit=3, n_rand=4,
                        cem_sh_base=31, cem_dp_base=41, cem_ad_base=99,
                        prof_seed=123, battery_seed=77, battery_n=8,
                        eval_seeds=(0, 1, 2), guard_seeds=(5, 11, 0, 2),
                        deep_cols=None, prog=None, seed_bias=0,
                        with_adapt=True, return_policy=False):
    """run_deep_pipeline 的参数化副本 (quick 降档预算, 不用 _CACHE2)。

    参数化:
      offset      : 加到 shallow/deep/adapt CEM 基种子上的偏移 (p0_stats 8 组偏移)
      seed_bias   : 额外独立种子偏移 (消融: 每族 = 族索引 + 12345, 避免同轨迹)
      deep_cols   : 深度策略置零的特征列族 (ColZeroPolicy, 训练+评估同构)
      with_adapt  : 是否跑 stress 在线自适应 (消融只需 pre-adapt 的 stress_pre)
      return_policy: True 时返回 (summary, dp_policy) — 便于对训练后 θ 做自检
      prof_seed/battery_seed/eval_seeds/guard_seeds: 随机化/评估种子 (默认与既有管线一致)

    返回 summary (键对齐既有 deep_summary.json 命名 + 详细逐样本表):
      baseline_battery / shallow_battery / deep_battery   电池均 reward (24 样本均值)
      shallow_canon / deep_canon                           规范 5 剖面 (15 样本均值)
      baseline_test / shallow_stress / unseen_before_adapt(pre) / unseen_after_adapt(post)
      battery_detail: {deep:[{spec_idx,reward,...}], shallow:[...], baseline:[...]}
      deltas 同既有管线
    """
    cfg = dict(horizon=horizon, pop=pop, epochs_sh=epochs_sh, epochs_dp=epochs_dp,
               adapt_epochs=adapt_epochs, n_jit=n_jit, n_rand=n_rand,
               cem_sh=cem_sh_base + offset + seed_bias,
               cem_dp=cem_dp_base + offset + seed_bias,
               cem_ad=cem_ad_base + offset + seed_bias,
               prof_seed=prof_seed, battery_seed=battery_seed, battery_n=battery_n,
               seed_bias=seed_bias, with_adapt=bool(with_adapt))
    canon = ve.TRAIN_PROFILES
    test_profile = ve.TEST_PROFILE

    # --- 训练剖面随机化 (确定性种子 prof_seed) ---
    rr = np.random.default_rng(prof_seed)
    jit_pairs = [ve.jitter_spec_pair(rr) for _ in range(cfg["n_jit"])]
    rand_cycle = ["onoff", "spike", "sin", "const", "walk"]
    rand_pairs = [(ve.random_spec(rr, pattern=rand_cycle[i % len(rand_cycle)]),
                   int(rr.integers(0, 2000))) for i in range(cfg["n_rand"])]
    canon_pairs = _fixed_pairs(canon)
    train_pairs = canon_pairs + jit_pairs + rand_pairs

    battery = ve.make_battery(cfg["battery_seed"], cfg["battery_n"])
    p = prog if prog is not None else _load_prog()

    # ---- 基线 (EDF) ----
    base_stats = eval_flat(None, battery, seeds=eval_seeds, horizon=horizon, deep=False)
    base_battery = mean_key(base_stats)
    base_test = mean_key(eval_flat(None, [test_profile], seeds=eval_seeds,
                                   horizon=horizon, deep=False))

    # ---- 浅特征对照 (同预算同随机化) ----
    sh = _build_policy(p, n_features=ve.PCUVirtualEnv.F_SHALLOW, seed=1)
    res_sh = tws.cem_train(sh, canon, pop=cfg["pop"], epochs=cfg["epochs_sh"],
                           pairs=train_pairs, horizon=horizon, deep=False,
                           rng_seed=cfg["cem_sh"])
    sh.set_params(res_sh["theta"])
    sh_battery = mean_key(eval_flat(sh, battery, seeds=eval_seeds,
                                    horizon=horizon, deep=False))
    sh_canon = mean_key(eval_flat(sh, canon, seeds=eval_seeds,
                                  horizon=horizon, deep=False))
    sh_stress = mean_key(eval_flat(sh, [test_profile], seeds=eval_seeds,
                                   horizon=horizon, deep=False))

    # ---- 深度策略 (浅层零填充热启动) ----
    dp_raw = _build_policy(p, n_features=ve.PCUVirtualEnv.F_DEEP, seed=2)
    if deep_cols is not None and len(deep_cols):
        dp = ColZeroPolicy(dp_raw, deep_cols)
    else:
        dp = dp_raw
    theta_dp0 = np.zeros(dp.n_params)
    theta_dp0[:len(res_sh["theta"])] = res_sh["theta"]
    res_dp = tws.cem_train(dp, canon, pop=cfg["pop"], epochs=cfg["epochs_dp"],
                           pairs=train_pairs, horizon=horizon, deep=True,
                           rng_seed=cfg["cem_dp"], mu0=theta_dp0)
    dp.set_params(res_dp["theta"])
    dp_battery_stats = eval_flat(dp, battery, seeds=eval_seeds, horizon=horizon, deep=True)
    dp_battery = mean_key(dp_battery_stats)
    dp_canon = mean_key(eval_flat(dp, canon, seeds=eval_seeds,
                                  horizon=horizon, deep=True))

    # ---- stress_variance: 泛化 (pre) [+ 在线自适应 when with_adapt] ----
    pre = mean_key(eval_flat(dp, [test_profile], seeds=eval_seeds,
                             horizon=horizon, deep=True))
    if with_adapt:
        guard_pairs = [(test_profile, s) for s in guard_seeds]
        adapt = tws.cem_train(dp, [test_profile], pop=cfg["pop"], epochs=cfg["adapt_epochs"],
                              horizon=horizon, mu0=res_dp["theta"], sigma0=0.3,
                              pairs=guard_pairs, rng_seed=cfg["cem_ad"], deep=True)
        theta_adapted = adapt["theta"]
        fit_adapted = sum(_run_pair(p_, s_, True, horizon, dp)["reward"] for (p_, s_) in guard_pairs)
        dp.set_params(res_dp["theta"])
        fit_base = sum(_run_pair(p_, s_, True, horizon, dp)["reward"] for (p_, s_) in guard_pairs)
        guard_used = fit_adapted >= fit_base
        dp.set_params(theta_adapted if guard_used else res_dp["theta"])
        post = mean_key(eval_flat(dp, [test_profile], seeds=eval_seeds,
                                  horizon=horizon, deep=True))
        adapt_curve = adapt["curve"]
    else:
        guard_used = None
        post = pre          # 无自适应 → post=pre (ablation 只报告 stress_pre)
        adapt_curve = []

    summary = {
        "offset": int(offset), "cfg": cfg,
        "deep_cols": None if deep_cols is None else [int(c) for c in deep_cols],
        "n_params_shallow": int(sh.n_params), "n_params_deep": int(dp.n_params),
        "train_pairs": len(train_pairs), "battery_n": len(battery),
        "baseline_battery": float(base_battery), "baseline_test": float(base_test),
        "shallow_battery": float(sh_battery), "shallow_canon": float(sh_canon),
        "shallow_stress": float(sh_stress),
        "deep_battery": float(dp_battery), "deep_canon": float(dp_canon),
        "unseen_before_adapt": float(pre), "unseen_after_adapt": float(post),
        "adapt_guard_used": guard_used,
        "adapt_curve": adapt_curve,
        "shallow_curve": res_sh["curve"], "deep_curve": res_dp["curve"],
        "battery_detail": {
            "baseline": [{"spec_idx": s["spec_idx"], "spec_name": s["spec_name"],
                          "reward": s["reward"], "missed": s["missed"],
                          "miss_ratio": s["miss_ratio"], "util": s["util"]} for s in base_stats],
            "shallow": [{"spec_idx": s["spec_idx"], "spec_name": s["spec_name"],
                         "reward": s["reward"], "missed": s["missed"],
                         "miss_ratio": s["miss_ratio"], "util": s["util"]} for s in
                        eval_flat(sh, battery, seeds=eval_seeds, horizon=horizon, deep=False)],
            "deep": [{"spec_idx": s["spec_idx"], "spec_name": s["spec_name"],
                      "reward": s["reward"], "missed": s["missed"],
                      "miss_ratio": s["miss_ratio"], "util": s["util"]} for s in dp_battery_stats],
        },
        "deltas": {
            "deep_vs_baseline_battery": round(dp_battery - base_battery, 3),
            "deep_vs_shallow_battery": round(dp_battery - sh_battery, 3),
            "shallow_vs_baseline_battery": round(sh_battery - base_battery, 3),
            "deep_gap": round(dp_canon - dp_battery, 3),
            "shallow_gap": round(sh_canon - sh_battery, 3),
            "adapt_gain": round(post - pre, 3),
        },
    }
    if return_policy:
        return summary, dp
    return summary
