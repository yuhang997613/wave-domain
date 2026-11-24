# -*- coding: utf-8 -*-
"""
nn_continuum.python.ucmw — Unified Continuous Manifold Wave-field HyperNet (UCMW)
真实栈适配 (PCU 调度域, CEM 进化训练, 无自动微分):
  - 连续深度流形: 深度 = 深特征语义前缀 p∈[0,12], 连续门 w_j(t)=clip(12t-j,0,1);
    离散部署深度 t_d = ψ(d) = PREFIXES[d]/12 (本实现 PREFIXES=[4,6,8,10,12]).
  - 教师 HyperNetwork: 锚点分段线性 g_φ(t) (φ = 5×73 锚向量);
    训练收敛后固定为具体矩阵 (不再用超网在线生成) — S4.
  - 波场化: 剖面×种子系综 (15 项) 统计优化 (mean − λvar·std − λd·cost).
  - PI 闭环: e = F_target − F̄ → u = Kp·e + Ki·∫e → σ_scale=exp(0.4u), λd 反调.
  - 鲁棒 (S3): 复权噪声域 {幅度, 相位, 频谱漂移(谱像列 7,8), 串扰(锚邻混)}
    → 各域 fitness 高阶矩 m2/m3/m4 诊断 + 鲁棒 fitness.
  - 往返 (S4): ψ⁻¹(θ) = 最近锚检索 + 内部点功能一致性 + 固定=教师逐位一致.
  - 在线 (S5): 冻结矩阵 + EWMA/PI 深度选择 (轻量路由), 无参数更新 (防遗忘=冻结).
权重向量布局 (F=12,D=6, 总 73): kc re3|im3, b1 1, u re F|im F, v re F|im F,
r re D|im D, b D; 谱像列 SPC={7,8}.
"""
from __future__ import annotations
import numpy as np

F = 12
D = 6
N_PARAMS = 25 + 4 * F                      # 73
PREFIXES = [4, 6, 8, 10, 12]               # 离散部署深度 (特征前缀)
TS = [p / F for p in PREFIXES]             # t_d = ψ(d)
K = len(PREFIXES)
SPC = [7, 8]                               # 谱像列 (freq-drift 噪声域)
N_ANCHOR = K * N_PARAMS                    # 365

# ---------------- 连续门 / 教师 ----------------
def gate_scale(t: float, F: int = F):
    """连续特征前缀门: p=12t; w_j = clip(p - j, 0, 1) (p 整数时 = 精确前缀掩码)"""
    p = float(t) * F
    return np.clip(p - np.arange(F), 0.0, 1.0)

def lerp_theta(anchors: np.ndarray, t: float):
    """教师 g_φ(t): 锚点分段线性 (anchors: (K,73) 平铺 365)"""
    a = anchors.reshape(K, N_PARAMS)
    ts = np.asarray(TS, float)
    if t <= ts[0]:
        return a[0].copy()
    if t >= ts[-1]:
        return a[-1].copy()
    i = int(np.searchsorted(ts, t)) - 1
    i = max(0, min(i, K - 2))
    u = (t - ts[i]) / (ts[i + 1] - ts[i])
    return (1 - u) * a[i] + u * a[i + 1]

def nearest_depth(theta: np.ndarray, anchors: np.ndarray):
    """ψ⁻¹: 最近离散锚 (往返检索)"""
    a = anchors.reshape(K, N_PARAMS)
    d = np.argmin(np.sum((a - theta) ** 2, axis=1))
    return d, TS[d]

# ---------------- 复权噪声域 (S3) ----------------
def _pair_idxs(F: int = F):
    """返回 u/v 每个特征列 j 的 (re,im) 平铺索引列表; 及 r 对索引"""
    u = [(7 + j, 7 + F + j) for j in range(F)]
    v = [(7 + 2 * F + j, 7 + 3 * F + j) for j in range(F)]
    r = [(7 + 4 * F + j, 7 + 4 * F + D + j) for j in range(D)]
    return u, v, r

_U, _V, _R = _pair_idxs()

def _rot(theta, idx, ang):
    th = theta.copy()
    for (i, j) in idx:
        re, im = th[i], th[j]
        th[i] = re * np.cos(ang) - im * np.sin(ang)
        th[j] = re * np.sin(ang) + im * np.cos(ang)
    return th

def noise_apply(theta: np.ndarray, domain: str, rng, ref: np.ndarray = None, scale: float = 1.0):
    """返回加噪 θ 副本. domain: amp|phase|freq|xtalk|clean; scale=噪声幅度级上探因子"""
    if domain == "clean":
        return theta.copy()
    if domain == "amp":
        eps = rng.normal(0.0, 0.05 * scale)
        return theta * (1.0 + eps)
    if domain == "phase":
        ang = rng.normal(0.0, 0.10 * scale)
        out = _rot(theta, _U, ang)
        out = _rot(out, _V, ang)
        return _rot(out, _R, ang)
    if domain == "freq":
        ang = rng.normal(0.0, 0.25 * scale)
        idx = [_U[j] for j in SPC] + [_V[j] for j in SPC]
        return _rot(theta, idx, ang)
    if domain == "xtalk":
        eps = rng.uniform(0.0, min(1.0, 0.25 * scale))
        return (1.0 - eps) * theta + eps * ref
    raise ValueError(domain)

# ---------------- 高阶矩 ----------------
def moments(x: np.ndarray):
    x = np.asarray(x, float)
    m = float(x.mean())
    s = float(x.std())
    sk = float(np.mean((x - m) ** 3) / (s ** 3 + 1e-12)) if s > 1e-9 else 0.0
    ku = float(np.mean((x - m) ** 4) / (s ** 4 + 1e-12)) if s > 1e-9 else 0.0
    return dict(m1=m, m2=s * s, m3=sk, m4=ku)

# ---------------- PI 控制器 ----------------
class PIController:
    def __init__(self, kp=1.0, ki=0.3, target=0.05, clamp=(-1.0, 1.0), integ_clamp=3.0):
        self.kp, self.ki = kp, ki
        self.target = target
        self.u = 0.0
        self.integ = 0.0
        self.clamp = clamp
        self.ic = integ_clamp
        self.log = []

    def update(self, fit: float):
        e = self.target - fit
        self.integ = float(np.clip(self.integ + e, -self.ic, self.ic))
        u = float(np.clip(self.kp * e + self.ki * self.integ, self.clamp[0], self.clamp[1]))
        self.u = u
        self.log.append(dict(epoch=len(self.log) + 1, e=round(e, 4), u=round(u, 4),
                             integ=round(self.integ, 3)))
        return u

    def sigma_scale(self):
        return float(np.exp(0.4 * self.u))

    def lambda_depth(self, base=0.012, spread=0.008):
        return float(np.clip(base - spread * self.u, 0.0, base + spread))


# ---------------- 并行波场评估池 (spawn 安全: 驱动须 __main__ 守卫) ----------------
_W = {}

def _init_worker(prog_text):
    import toolchain as tc
    import wave_net as wn
    _W['prog'] = tc.Parser(tc.lex(prog_text)).parse()
    _W['pol'] = None

def _worker_task(task):
    # task: (kind, vec, extra, prof, sd, horizon)
    import numpy as np
    import pcu_virtual_env as ve
    kind, vec, extra, prof, sd, horizon = task
    if kind == 'base':
        env = _env_of(prof, sd, horizon)
        return float(env.run(None)['reward'])
    if _W['pol'] is None:
        import wave_net as wn
        _W['pol'], _ = wn.build_from_program(_W['prog'], n_features=F, seed=0)
    pref = int(extra)
    if kind == 'teacher':
        th = lerp_theta(np.asarray(vec, float), pref / F)
    else:
        th = np.asarray(vec, float)
    _W['pol'].set_params(th)
    if pref >= F:
        pol = lambda x: _W['pol'].forward(x)
    else:
        w = gate_scale(pref / F)
        pol = lambda x: _W['pol'].forward(x * w[None, :])
    env = _env_of(prof, sd, horizon)
    return float(env.run(pol)['reward'])

def _env_of(prof, sd, horizon):
    import pcu_virtual_env as ve
    if isinstance(prof, str):
        return ve.make_env(prof, horizon=horizon, seed=sd, deep=True)
    return ve.make_env_spec(prof, horizon=horizon, seed=sd, deep=True)

class FieldPool:
    """波场评估池: 批量 (θ, 前缀/深度, 剖面, 种子) → reward 数组 (保序, 确定性)。"""
    def __init__(self, prog_text, workers=16):
        from concurrent.futures import ProcessPoolExecutor
        self._ex = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                       initargs=(prog_text,))

    def close(self):
        self._ex.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def _run(self, tasks):
        import numpy as np
        return np.asarray(list(self._ex.map(_worker_task, tasks, chunksize=1)), float)

    def base(self, pairs, horizon=120):
        tasks = [('base', None, None, p, sd, horizon) for (p, sd) in pairs]
        return self._run(tasks)

    def flat(self, theta73, prefix, pairs, horizon=120):
        tasks = [('flat', theta73, prefix, p, sd, horizon) for (p, sd) in pairs]
        return self._run(tasks)

    def teacher(self, theta365, prefix, pairs, horizon=120):
        tasks = [('teacher', theta365, prefix, p, sd, horizon) for (p, sd) in pairs]
        return self._run(tasks)
