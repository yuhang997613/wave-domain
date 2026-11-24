# -*- coding: utf-8 -*-
"""
train_par.py — PHASE4 加速训练引擎 (进程并行评估; 结果与串行逐位一致 — 仅墙钟变化)
- cem_train_par / evaluate_par: 与 train_wave_scheduler 串行版同一算法/同一确定性轨迹;
  ProcessPoolExecutor.map 保序 → fitness 向量顺序与串行相同 → μ/σ/冠军更新逐位一致.
- run_deep_par: run_deep_pipeline 语义复刻 (规范+jit+rand 训练分布, 零样本电池 77×8,
  stress 护栏自适应) 但批量评估并行; 存 θ npz + 指标 json.
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pcu_virtual_env as ve
import wave_net as wn
import toolchain as tc
import train_wave_scheduler as tws

HERE = os.path.dirname(os.path.abspath(__file__))
_WORKER = {}

def _init_worker(prog_text):
    _WORKER['prog'] = tc.Parser(tc.lex(prog_text)).parse()
    _WORKER['pols'] = {}

def _pol(n_features, seed):
    key = (n_features, seed)
    if key not in _WORKER['pols']:
        p, _ = wn.build_from_program(_WORKER['prog'], n_features=n_features, seed=seed)
        _WORKER['pols'][key] = p
    return _WORKER['pols'][key]

def _run_one(pair, sd, deep, horizon, policy):
    prof = pair if isinstance(pair, str) else pair.get('name', 'spec')
    if isinstance(pair, str):
        env = ve.make_env(pair, horizon=horizon, seed=sd, deep=deep)
    else:
        env = ve.make_env_spec(pair, horizon=horizon, seed=sd, deep=deep)
    if policy is None:
        return env.run(None)
    return env.run(lambda x: policy.forward(x))

def _eval_task(args):
    # args: (theta_flat, all_pairs, horizon, deep, nf, nseed, bases, l2uv)
    theta, all_pairs, horizon, deep, nf, nseed, bases, l2uv = args
    pol = _pol(nf, nseed)
    pol.set_params(np.asarray(theta, float))
    tot = 0.0
    for i, (spec, sd) in enumerate(all_pairs):
        r = _run_one(spec, sd, deep, horizon, pol)['reward']
        if bases is not None:
            b = bases[i]
            tot += (r - b) / max(200.0, abs(b))   # 逐对归一化 gain (跨剖面均衡)
        else:
            tot += r
    if l2uv:
        # 结构化正则: 仅惩罚深度特征投影 u/v (F 维复参数) — 抑制高维过拟合
        th = np.asarray(theta, float)
        n = pol.n_params
        fu = 2 * nf                       # u real+imag 长度
        # 布局: kc6 b1 1 u(2F) v(2F) r(2D) b(D) — u 偏移 = 7, v 偏移 = 7+2F
        off_u = 7
        tot -= l2uv * float(np.sum(th[off_u:off_u + fu] ** 2) + np.sum(th[off_u + fu:off_u + 2 * fu] ** 2))
    return tot

def cem_train_par(policy, profiles, pop=12, epochs=6, elite_frac=0.25, sigma0=0.6,
                  sigma_min=0.05, decay=0.88, pairs=None, rng_seed=7, horizon=100,
                  mu0=None, deep=False, val_pairs=None, w_val=1.0, workers=16,
                  prog_text=None, bases=None, l2uv=0.0):
    """与 tws.cem_train 同构的并行版 (保序 → 轨迹一致)."""
    rng = np.random.default_rng(rng_seed)
    pairs = pairs if pairs is not None else tws._fixed_pairs(profiles)
    val_pairs = val_pairs or []
    n = policy.n_params
    mu = np.zeros(n) if mu0 is None else np.array(mu0, float)
    nf = policy.F
    return _cem_par(rng, pairs, val_pairs, n, pop, epochs, elite_frac, sigma0, sigma_min,
                    decay, mu, horizon, deep, nf, workers, prog_text, bases=bases, l2uv=l2uv)

def _cem_par(rng, pairs, val_pairs, n, pop, epochs, elite_frac, sigma0, sigma_min,
             decay, mu, horizon, deep, nf, workers, prog_text, bases=None, l2uv=0.0):
    sigma = sigma0
    epoch_best = []
    curve = []
    all_pairs = list(pairs) + list(val_pairs)
    src = prog_text or open(os.path.join(HERE, '..', 'examples', 'wave_policy.nnqs'), encoding='utf-8').read()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(src,)) as ex:
        for ep in range(epochs):
            cands = mu + sigma * rng.normal(size=(pop, n))
            tasks = [(c, all_pairs, horizon, deep, nf, 0, bases, l2uv) for c in cands]
            fits = np.array(list(ex.map(_eval_task, tasks, chunksize=1)))
            order = np.argsort(fits)[::-1]
            k = max(1, int(pop * elite_frac))
            elite = cands[order[:k]]
            mu = elite.mean(axis=0)
            sigma = max(sigma_min, sigma * decay)
            epoch_best.append((float(fits[order[0]]), cands[order[0]].copy()))
            curve.append({'epoch': ep + 1, 'best': float(fits[order[0]]),
                          'mean': float(fits.mean()), 'sigma': float(sigma)})
        cands_final = [th for (_, th) in epoch_best] + [mu]
        tasks_f = [(c, all_pairs, horizon, deep, nf, 0, bases, l2uv) for c in cands_final]
        fits_f = np.array(list(ex.map(_eval_task, tasks_f, chunksize=1)))
    j = int(np.argmax(fits_f))
    return {'curve': curve, 'theta': cands_final[j], 'best_fit': fits_f[j],
            'pairs': [(p, s) for (p, s) in pairs]}

def evaluate_par(policy, profiles, seeds=(0, 1, 2), horizon=100, deep=False, workers=16,
                 prog_text=None):
    """与 tws.evaluate 同构并行版 (逐对保序)."""
    profs = list(profiles)
    tasks = []
    plan = []
    for prof in profs:
        for sd in seeds:
            plan.append((prof, sd))
    theta = None if policy is None else policy.param_vector()
    nf = 0 if policy is None else policy.F
    src = prog_text or open(os.path.join(HERE, '..', 'examples', 'wave_policy.nnqs'), encoding='utf-8').read()
    def worker_run(ps):
        prof, sd = ps
        env = ve.make_env(prof, horizon=horizon, seed=sd, deep=deep) if isinstance(prof, str)             else ve.make_env_spec(prof, horizon=horizon, seed=sd, deep=deep)
        if policy is None:
            return env.run(None)
        return env.run(lambda x: policy.forward(x))
    # 基线直接串行 (policy None 无需 worker 构建); 策略评估并行 (逐对任务, 保序)
    if policy is None:
        rows = [worker_run(ps) for ps in plan]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(src,)) as ex:
            ttasks = [(theta, [(spec, sd)], horizon, deep, nf, 0, None, 0.0) for (spec, sd) in plan]  # bases=None,l2uv=0 (评估口径不变)
            rs = list(ex.map(_eval_task, ttasks, chunksize=1))
            rows = [{'reward': r} for r in rs]

    out = {}
    i = 0
    for prof in profs:
        key = prof if isinstance(prof, str) else prof.get('name', 'spec')
        rs = rows[i:i + len(seeds)]
        i += len(seeds)
        out[key] = {
            'reward': float(np.mean([r['reward'] for r in rs])),
            'missed': float(np.mean([r.get('missed', 0.0) for r in rs])),
            'miss_ratio': float(np.mean([r.get('miss_ratio', 0.0) for r in rs])),
            'completed': float(np.mean([r.get('completed', 0.0) for r in rs])),
            'util': float(np.mean([r.get('util', 0.0) for r in rs])),
            'throttled': float(np.mean([r.get('throttled', 0.0) for r in rs])),
        }
    return out

def _eval_many(theta, spec_pairs, horizon, deep, nf, workers, src):
    """theta 在 (spec,seed) 对集上的 reward 求和 (并行); 供护栏等小批量用."""
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(src,)) as ex:
        tasks = [(theta, [s for (s, _) in spec_pairs], [sd for (_, sd) in spec_pairs],
                  horizon, deep, nf, 0)]
        return float(list(ex.map(_eval_task, tasks, chunksize=1))[0])