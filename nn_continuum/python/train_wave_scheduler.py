# -*- coding: utf-8 -*-
"""
nn_continuum.python.train_wave_scheduler — 复域波网络调度策略训练 (qsl 自建 → 虚拟多域 PCU)

训练算法: CEM (Cross-Entropy Method, 进化搜索) — 在波网络复参数的实/虚部空间搜索,
          零梯度依赖, 确定性种子可复现; 亦可用梯度优化器替换 (权重可导出)。
评估协议 (降低噪声): 每个候选个体在同一组固定 (剖面, 种子) 对上评估取和 —
          同一起跑线; 每轮保留精英更新 μ; 结束后对每轮最优 θ 重评选最终冠军。
协议:
   1) 离线多任务: TRAIN_PROFILES (5 类压力 OS 剖面) 固定对训练;
   2) 基线对照: 同一虚拟环境纯 EDF (urgency=1, 亲和感知);
   3) 未见剖面在线自适应: TEST_PROFILE (stress_variance) 上先评测(泛化),
      再 CEM 微调(自适应), 量化适应收益。
运行: python train_wave_scheduler.py --quick | --full
产物: weights/wave_policy_<tag>.npz + weights/train_summary.json
"""
from __future__ import annotations
import os, json, argparse
import numpy as np

import wave_net as wn
import pcu_virtual_env as ve

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights")

# 争用剖面 (训练收益的主要可学习信号: 高价值作业保护 + 突发不丢单)
CONTENTION_PROFILES = ["compute_burst", "quantum_io"]

# ---------------- 评估 ----------------

def evaluate(policy, profiles, seeds=(0, 1, 2), horizon: int = 100, deep: bool = False):
    """固定种子评估 (profiles 可为名字或 spec dict); 返回 {profile: stats}"""
    out = {}
    for prof in profiles:
        key = prof if isinstance(prof, str) else prof.get("name", "spec")
        rs = []
        for sd in seeds:
            rs.append(_run_pair(prof, sd, deep, horizon, policy))
        out[key] = {
            "reward": float(np.mean([r["reward"] for r in rs])),
            "missed": float(np.mean([r["missed"] for r in rs])),
            "miss_ratio": float(np.mean([r["miss_ratio"] for r in rs])),
            "completed": float(np.mean([r["completed"] for r in rs])),
            "util": float(np.mean([r["util"] for r in rs])),
            "throttled": float(np.mean([r["throttled"] for r in rs])),
        }
    return out

def mean_over(out: dict, key: str = "reward"):
    return float(np.mean([v[key] for v in out.values()]))

def _fixed_pairs(profiles, seeds=(5, 11)):
    """固定评估对 (确定性, 同起跑线)"""
    return [(p, int(s)) for p in profiles for s in seeds]

# ---------------- CEM 训练 ----------------

def _run_pair(spec, sd, deep, horizon, policy):
    """按 (剖面名|spec, seed) 跑一局; policy None = 基线 EDF"""
    if isinstance(spec, str):
        env = ve.make_env(spec, horizon=horizon, seed=sd, deep=deep)
    else:
        env = ve.make_env_spec(spec, horizon=horizon, seed=sd, deep=deep)
    if policy is None:
        return env.run(None)
    return env.run(lambda x: policy.forward(x))

def cem_train(policy, profiles, pop: int = 12, epochs: int = 6,
              elite_frac: float = 0.25, sigma0: float = 0.6, sigma_min: float = 0.05,
              decay: float = 0.88, pairs=None, rng_seed: int = 7,
              horizon: int = 100, mu0=None, deep: bool = False, val_pairs=None,
              w_val: float = 1.0):
    """固定对 CEM (对 = (剖面名|spec, 种子), deep 开关匹配策略特征维度)。
    val_pairs: 可选 held-out 形状验证对 — 冠军选择按 (训练对和 + w_val·验证对和) 排序,
    显式引导"可泛化"的解 (抗训练分布过拟合)。
    返回 {curve, theta, best_fit} (theta 为最终重评冠军)。"""
    rng = np.random.default_rng(rng_seed)
    pairs = pairs if pairs is not None else _fixed_pairs(profiles)
    val_pairs = val_pairs or []
    n = policy.n_params
    mu = np.zeros(n) if mu0 is None else np.array(mu0, float)
    sigma = sigma0
    epoch_best = []      # (fit, theta)
    curve = []
    def eval_theta(th):
        policy.set_params(th)
        tot = 0.0
        for (spec, sd) in pairs:
            tot += _run_pair(spec, sd, deep, horizon, policy)["reward"]
        if val_pairs:
            vt = 0.0
            for (spec, sd) in val_pairs:
                vt += _run_pair(spec, sd, deep, horizon, policy)["reward"]
            tot += w_val * vt
        return tot
    for ep in range(epochs):
        cands = mu + sigma * rng.normal(size=(pop, n))
        fits = np.array([eval_theta(c) for c in cands])
        order = np.argsort(fits)[::-1]
        k = max(1, int(pop * elite_frac))
        elite = cands[order[:k]]
        mu = elite.mean(axis=0)
        sigma = max(sigma_min, sigma * decay)
        epoch_best.append((float(fits[order[0]]), cands[order[0]].copy()))
        curve.append({"epoch": ep + 1, "best": float(fits[order[0]]),
                      "mean": float(fits.mean()), "sigma": float(sigma)})
    # 最终重评: 各轮冠军 + 末轮 μ, 按 (训练+验证) 综合分取冠军 (泛化导向)
    cands_final = [th for (_, th) in epoch_best] + [mu]
    fits_final = [eval_theta(c) for c in cands_final]
    j = int(np.argmax(fits_final))
    return {"curve": curve, "theta": cands_final[j], "best_fit": fits_final[j],
            "pairs": [(p, s) for (p, s) in pairs]}

# ---------------- 主流程 (带结果缓存, verify 复用) ----------------
_CACHE = {}

def run_pipeline(quick: bool = True, out_json: str = None, _tag: str = "pipeline", cfg_override: dict = None):
    key = ("quick" if quick else "full") + ":" + _tag + (":" + str(sorted((cfg_override or {}).items())) if cfg_override else "")
    if key in _CACHE:
        return _CACHE[key]
    cfg = dict(horizon=100, pop=14, epochs=6, adapt_epochs=5) if quick else dict(horizon=140, pop=28, epochs=14, adapt_epochs=8)
    if cfg_override: cfg.update(cfg_override)
    horizon = cfg["horizon"]; pop = cfg["pop"]; epochs = cfg["epochs"]; adapt_epochs = cfg["adapt_epochs"]
    train_profiles, test_profile = ve.TRAIN_PROFILES, ve.TEST_PROFILE

    base = evaluate(None, train_profiles, horizon=horizon)
    base_test = evaluate(None, [test_profile], horizon=horizon)[test_profile]
    # 争用子集 (V12 度量)
    base_cont = evaluate(None, CONTENTION_PROFILES, seeds=(5, 11), horizon=horizon)

    import toolchain as tc
    src = open(os.path.join(HERE, "..", "examples", "wave_policy.nnqs"), encoding="utf-8").read()
    prog = tc.Parser(tc.lex(src)).parse()
    errs = tc.cross_check(prog)
    assert not errs, errs
    policy, net_name = wn.build_from_program(prog, seed=3)
    res = cem_train(policy, train_profiles, pop=pop, epochs=epochs, horizon=horizon)
    policy.set_params(res["theta"])
    trained = evaluate(policy, train_profiles, horizon=horizon)
    trained_cont = evaluate(policy, CONTENTION_PROFILES, seeds=(5, 11), horizon=horizon)

    before = evaluate(policy, [test_profile], horizon=horizon)[test_profile]
    adapt = cem_train(policy, [test_profile], pop=pop, epochs=adapt_epochs,
                      horizon=horizon, mu0=res["theta"], sigma0=0.3, rng_seed=99)
    policy.set_params(adapt["theta"])
    after = evaluate(policy, [test_profile], horizon=horizon)[test_profile]

    summary = {
        "cfg": cfg, "net": net_name, "n_params": policy.n_params,
        "baseline_train": base, "trained_train": trained,
        "baseline_test": base_test, "unseen_before_adapt": before, "unseen_after_adapt": after,
        "baseline_contention": base_cont, "trained_contention": trained_cont,
        "train_curve": res["curve"], "adapt_curve": adapt["curve"],
        "deltas": {
            "train_reward_gain": round(mean_over(trained) - mean_over(base), 3),
            "train_miss_delta": round(mean_over(base, "missed") - mean_over(trained, "missed"), 3),
            "contention_reward_gain": round(mean_over(trained_cont) - mean_over(base_cont), 3),
            "contention_miss_delta": round(mean_over(base_cont, "missed") - mean_over(trained_cont, "missed"), 3),
            "test_reward_gain_pre": round(before["reward"] - base_test["reward"], 3),
            "adapt_gain": round(after["reward"] - before["reward"], 3),
        },
    }
    os.makedirs(WEIGHTS, exist_ok=True)
    tag = "quick" if quick else "full"
    np.savez(os.path.join(WEIGHTS, "wave_policy_" + tag + ".npz"), theta=res["theta"], theta_adapted=adapt["theta"])
    if out_json is None:
        out_json = os.path.join(WEIGHTS, "train_summary.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    _CACHE[key] = summary
    return summary

def _fmt(d):
    return ("R=" + format(d["reward"], "+.1f") + " miss=" + format(d["missed"], ".1f")
            + " util=" + format(d["util"], ".2f"))


# ================= 深度接入: 全栈特征 + 剖面随机化 → 泛化强化 =================
_CACHE2 = {}

def _build_policy(prog, n_features: int, seed: int = 3):
    p, name = wn.build_from_program(prog, n_features=n_features, seed=seed)
    return p, name

def run_deep_pipeline(quick: bool = True, out_json: str = None, cfg_override: dict = None):
    """深度接入管线: 同一 CEM 预算下训练 浅特征(F7) vs 全栈深度特征(F12) 两策略,
    都加剖面随机化 (规范 10 对 + 抖动 6 对); 零样本电池 (8 未见剖面) + stress_variance 自适应。"""
    key = ("quick" if quick else "full") + (":" + str(sorted((cfg_override or {}).items())) if cfg_override else "")
    if key in _CACHE2:
        return _CACHE2[key]
    cfg = dict(horizon=100, pop=14, epochs_sh=6, epochs_dp=6, adapt_epochs=4, n_jit=3, n_rand=4) if quick else dict(horizon=140, pop=26, epochs_sh=12, epochs_dp=14, adapt_epochs=8, n_jit=8, n_rand=12)
    if cfg_override: cfg.update(cfg_override)
    horizon = cfg["horizon"]; pop = cfg["pop"]
    epochs_sh = cfg["epochs_sh"]; epochs_dp = cfg["epochs_dp"]; adapt_epochs = cfg["adapt_epochs"]
    canon = ve.TRAIN_PROFILES
    test_profile = ve.TEST_PROFILE
    # 训练剖面随机化 (确定性种子 123): 规范对 + 近域抖动 + 完全随机形态
    #   → 训练分布覆盖测试电池所在的形态空间, 大幅强化泛化
    rr = np.random.default_rng(123)
    jit_pairs = [ve.jitter_spec_pair(rr) for _ in range(cfg["n_jit"])]
    rand_cycle = ["onoff", "spike", "sin", "const", "walk"]
    rand_pairs = [(ve.random_spec(rr, pattern=rand_cycle[i % len(rand_cycle)]),
                   int(rr.integers(0, 2000))) for i in range(cfg["n_rand"])]
    canon_pairs = _fixed_pairs(canon)
    train_pairs = canon_pairs + jit_pairs + rand_pairs
    # 未见电池 (形态空间中的新抽样 — 与训练对不相交的确定性种子 77)
    battery = ve.make_battery(77, 8)

    import toolchain as tc
    src = open(os.path.join(HERE, "..", "examples", "wave_policy.nnqs"), encoding="utf-8").read()
    prog = tc.Parser(tc.lex(src)).parse()
    assert not tc.cross_check(prog), tc.cross_check(prog)

    # ---- 基线 (EDF) 电池 -
    base_battery = mean_over(evaluate(None, battery, horizon=horizon))
    base_stress = evaluate(None, [test_profile], horizon=horizon)[test_profile]

    # ---- 浅特征对照 (同预算, 同随机化) ----
    sh, _ = _build_policy(prog, n_features=ve.PCUVirtualEnv.F_SHALLOW, seed=1)
    res_sh = cem_train(sh, canon, pop=pop, epochs=epochs_sh, pairs=train_pairs,
                       horizon=horizon, deep=False, rng_seed=31)
    sh.set_params(res_sh["theta"])
    sh_battery = mean_over(evaluate(sh, battery, horizon=horizon, deep=False))
    sh_canon = mean_over(evaluate(sh, canon, horizon=horizon, deep=False))
    sh_stress = evaluate(sh, [test_profile], horizon=horizon, deep=False)[test_profile]

    # ---- 深度特征策略 (从浅层解零填充热启动: 深度 = 浅层 + 全栈特征增量) ----
    dp, _ = _build_policy(prog, n_features=ve.PCUVirtualEnv.F_DEEP, seed=2)
    theta_dp0 = np.zeros(dp.n_params)
    theta_dp0[:len(res_sh["theta"])] = res_sh["theta"]
    res_dp = cem_train(dp, canon, pop=pop, epochs=epochs_dp, pairs=train_pairs,
                       horizon=horizon, deep=True, rng_seed=41, mu0=theta_dp0)
    dp.set_params(res_dp["theta"])
    dp_battery = mean_over(evaluate(dp, battery, horizon=horizon, deep=True))
    dp_canon = mean_over(evaluate(dp, canon, horizon=horizon, deep=True))

    # ---- stress_variance: 深度策略泛化 + 在线自适应 (4 种子 + 保底护栏) ----
    pre = evaluate(dp, [test_profile], horizon=horizon, deep=True)[test_profile]
    guard_seeds = (5, 11, 0, 2)
    guard_pairs = [(test_profile, s) for s in guard_seeds]
    adapt = cem_train(dp, [test_profile], pop=pop, epochs=adapt_epochs,
                      horizon=horizon, mu0=res_dp["theta"], sigma0=0.3,
                      pairs=guard_pairs, rng_seed=99, deep=True)
    # 护栏: 自适应冠军 vs 微调前 θ 在护栏种子集上重评, 取更优 (防过拟合单种子)
    theta_adapted = adapt["theta"]
    fit_adapted = sum(_run_pair(p, s, True, horizon, dp)["reward"] for (p, s) in guard_pairs)
    dp.set_params(res_dp["theta"])
    fit_base = sum(_run_pair(p, s, True, horizon, dp)["reward"] for (p, s) in guard_pairs)
    guard_used = fit_adapted >= fit_base
    dp.set_params(theta_adapted if guard_used else res_dp["theta"])
    post = evaluate(dp, [test_profile], horizon=horizon, deep=True)[test_profile]

    summary = {
        "cfg": cfg, "n_params_shallow": sh.n_params, "n_params_deep": dp.n_params,
        "train_pairs": len(train_pairs), "battery_n": len(battery),
        "baseline_battery": base_battery, "baseline_test": base_stress,
        "shallow_battery": sh_battery, "shallow_canon": sh_canon,
        "shallow_stress": sh_stress,
        "deep_battery": dp_battery, "deep_canon": dp_canon,
        "unseen_before_adapt": pre, "unseen_after_adapt": post, "adapt_guard_used": bool(guard_used),
        "shallow_curve": res_sh["curve"], "deep_curve": res_dp["curve"],
        "deltas": {
            "deep_vs_baseline_battery": round(dp_battery - base_battery, 3),
            "deep_vs_shallow_battery": round(dp_battery - sh_battery, 3),
            "shallow_vs_baseline_battery": round(sh_battery - base_battery, 3),
            "deep_gap": round(dp_canon - dp_battery, 3),
            "shallow_gap": round(sh_canon - sh_battery, 3),
            "adapt_gain": round(post["reward"] - pre["reward"], 3),
        },
    }
    os.makedirs(WEIGHTS, exist_ok=True)
    tag = "quick" if quick else "full"
    np.savez(os.path.join(WEIGHTS, "wave_policy_deep_" + tag + ".npz"), theta=res_dp["theta"],
             theta_shallow=res_sh["theta"], theta_adapted=(theta_adapted if guard_used else res_dp["theta"]))
    if out_json is None:
        out_json = os.path.join(WEIGHTS, "deep_summary.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    _CACHE2[key] = summary
    return summary
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--deep", action="store_true")
    a = ap.parse_args()
    s = run_pipeline(quick=not a.full)
    print("== 基线 (train profiles) ==")
    for p, d in s["baseline_train"].items():
        print("  " + p.ljust(18) + " " + _fmt(d))
    print("== 训练后 (train profiles) ==")
    for p, d in s["trained_train"].items():
        print("  " + p.ljust(18) + " " + _fmt(d))
    dl = s["deltas"]
    print("train gain: %+.2f  miss delta: %+.2f" % (dl["train_reward_gain"], dl["train_miss_delta"]))
    print("contention(compute_burst/quantum_io): baseline R=%+.1f miss=%.1f | trained R=%+.1f miss=%.1f" % (
          mean_over(s["baseline_contention"]), mean_over(s["baseline_contention"], "missed"),
          mean_over(s["trained_contention"]), mean_over(s["trained_contention"], "missed")))
    print("  contention_gain: %+.2f  miss_delta: %+.2f" % (dl["contention_reward_gain"], dl["contention_miss_delta"]))
    print("== 未见剖面 stress_variance ==")
    print("  基线         " + _fmt(s["baseline_test"]))
    print("  训练后(泛化) " + _fmt(s["unseen_before_adapt"]) + "  (vs 基线 %+.2f)" % dl["test_reward_gain_pre"])
    print("  自适应后     " + _fmt(s["unseen_after_adapt"]) + "  (adapt gain %+.2f)" % dl["adapt_gain"])
    print("summary -> " + os.path.join(WEIGHTS, "train_summary.json"))
    if a.deep:
        print()
        print("===== 深度接入 (全栈特征 + 剖面随机化) =====")
        d = run_deep_pipeline(quick=not a.full)
        dl2 = d["deltas"]
        print("零样本电池 (8 未见剖面):")
        print("  基线      R=%+.1f" % d["baseline_battery"])
        print("  浅特征    R=%+.1f  (vs 基线 %+.2f, gap %+.2f)" % (d["shallow_battery"], dl2["shallow_vs_baseline_battery"], dl2["shallow_gap"]))
        print("  深度特征  R=%+.1f  (vs 基线 %+.2f, vs 浅特征 %+.2f, gap %+.2f)" % (
            d["deep_battery"], dl2["deep_vs_baseline_battery"], dl2["deep_vs_shallow_battery"], dl2["deep_gap"]))
        print("stress_variance: 基线 R=%+.1f | 浅层泛化 R=%+.1f | 深度泛化 R=%+.1f | 深度自适应后 R=%+.1f (adapt %+.2f)" % (
            d["baseline_test"]["reward"], d["shallow_stress"]["reward"],
            d["unseen_before_adapt"]["reward"], d["unseen_after_adapt"]["reward"], dl2["adapt_gain"]))
        print("deep summary -> " + os.path.join(WEIGHTS, "deep_summary.json"))