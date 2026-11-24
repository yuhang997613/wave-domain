# -*- coding: utf-8 -*-
"""
nn_continuum.python.bloch_string — 弦/布洛赫球连续化 (String Continuization on the Bloch Sphere)

把"离散门序列"提升为布洛赫球上的一条连续弦 (string):
    gate list  →  waypoints {|ψ_k⟩}  →  弦 q(λ): [0,1] → S²
   弦(采样)   →  逐段最短测地旋转 {R_k}  →  unitary token 序列 (可再离散化为 QIS 门/QQ 旋转)

不动点性质:  gate_list → 弦 → 采样 → gate_list' 满足 |⟨ψ_final'|ψ_final⟩|² ≥ 1-ε (ε 由采样密度控制)
即离散与连续两套解释在测量统计上互通 (互通互译的依据, 对应 QTM 双解释桥)。

全部为纯 numpy 实现。
"""
from __future__ import annotations
import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = {"I": I2, "X": X, "Y": Y, "Z": Z}

# ---------- 基础表示 ----------

def normalize(psi: np.ndarray) -> np.ndarray:
    psi = np.asarray(psi, dtype=complex).reshape(-1)
    n = np.sqrt(np.sum(np.abs(psi) ** 2))
    return psi / n if n > 0 else psi

def state_to_bloch(psi: np.ndarray):
    """|ψ⟩=(a,b) → (θ, φ) ∈ [0,π]×[0,2π)"""
    a, b = normalize(psi)
    th = 2.0 * np.arctan2(np.abs(b), np.abs(a) + 1e-300)
    ph = np.angle(b) - np.angle(a) if np.abs(b) > 1e-12 else 0.0
    return float(th % np.pi), float(ph % (2.0 * np.pi))

def bloch_to_state(th: float, ph: float) -> np.ndarray:
    th = float(th) % np.pi
    ph = float(ph) % (2.0 * np.pi)
    return np.array([np.cos(th / 2.0), np.exp(1j * ph) * np.sin(th / 2.0)], dtype=complex)

def bloch_to_vec(th: float, ph: float) -> np.ndarray:
    """布洛赫球上的单位 3-向量 (弦的几何载体)"""
    th = float(th) % np.pi
    ph = float(ph) % (2.0 * np.pi)
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])

def vec_to_bloch(v: np.ndarray) -> tuple:
    v = np.asarray(v, float)
    v = v / (np.linalg.norm(v) + 1e-300)
    th = np.arccos(np.clip(v[2], -1.0, 1.0))
    ph = np.arctan2(v[1], v[0]) % (2.0 * np.pi)
    return float(th), float(ph)

def geodesic_vec(v0: np.ndarray, v1: np.ndarray, t: float) -> np.ndarray:
    """S² 上最短测地 (球面 slerp): v(t) = [sin((1-t)ω) v0 + sin(tω) v1] / sin ω"""
    v0 = v0 / (np.linalg.norm(v0) + 1e-300)
    v1 = v1 / (np.linalg.norm(v1) + 1e-300)
    c = float(np.clip(np.dot(v0, v1), -1.0, 1.0))
    w = np.arccos(c)
    if w < 1e-12:
        return v0.copy()
    s = np.sin(w)
    if s < 1e-12:   # 对跖退化: 取过 v0 的子午线 (绕 û = v0×ref)
        ref = np.array([1.0, 0.0, 0.0]) if abs(v0[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(v0, ref)
        u = u / (np.linalg.norm(u) + 1e-300)
        return np.cos(np.pi * t) * v0 + np.sin(np.pi * t) * u
    return (np.sin((1.0 - t) * w) * v0 + np.sin(t * w) * v1) / s

def axis_angle_to_unitary(axis: np.ndarray, ang: float) -> np.ndarray:
    """R = cos(α/2)·I − i·sin(α/2)·(n̂·σ)  (绕 n̂ 转 α, SU(2))"""
    n = np.asarray(axis, float)
    n = n / (np.linalg.norm(n) + 1e-300)
    nx, ny, nz = n
    return (np.cos(ang / 2.0) * I2
            - 1j * np.sin(ang / 2.0) * (nx * X + ny * Y + nz * Z))

def unitary_between(v0: np.ndarray, v1: np.ndarray):
    """两布洛赫点之间的最短旋转: 轴 = v0×v1, 角 = ∠(v0,v1)"""
    v0 = v0 / (np.linalg.norm(v0) + 1e-300)
    v1 = v1 / (np.linalg.norm(v1) + 1e-300)
    axis = np.cross(v0, v1)
    an = np.linalg.norm(axis)
    c = float(np.clip(np.dot(v0, v1), -1.0, 1.0))
    w = np.arccos(c)
    if an < 1e-9:
        if w < 1e-9:
            return np.array([0.0, 0.0, 1.0]), 0.0, I2   # 同点: 恒等
        # 对跖退化 (w≈π): 选一条子午线 (垂直于 v0 的轴) 作为最短路径约定
        ref = np.array([1.0, 0.0, 0.0]) if abs(v0[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(v0, ref)
        an2 = np.linalg.norm(axis)
        axis = axis / an2 if an2 > 1e-9 else np.array([1.0, 0.0, 0.0])
    else:
        axis = axis / an
    return axis, w, axis_angle_to_unitary(axis, w)

# ---------- 弦 (String) ----------

class BlochString:
    """一条布洛赫弦: 弦上点 = 状态序列 (θ,φ) 或 3-向量; λ∈[0,1] 连续参数化。"""

    def __init__(self, vecs):
        self.vecs = [v / (np.linalg.norm(v) + 1e-300) for v in vecs]
        self.n_pts = len(vecs)

    @classmethod
    def from_states(cls, states) -> "BlochString":
        vecs = [bloch_to_vec(*state_to_bloch(s)) for s in states]
        return cls(vecs)

    @classmethod
    def from_gates(cls, gates, psi0=None) -> "BlochString":
        """离散门序列 → 弦: 逐门作用后取弦上点 (含初态), 相邻点间以测地补全 → 弦连续。"""
        psi = normalize(psi0 if psi0 is not None else np.array([1.0, 0.0]))
        vecs = [bloch_to_vec(*state_to_bloch(psi))]
        for U in gates:
            psi = normalize(U @ psi)
            vecs.append(bloch_to_vec(*state_to_bloch(psi)))
        return cls(vecs)

    def eval_vec(self, lam: float) -> np.ndarray:
        """连续求值: 逐段测地插值, λ∈[0,1]"""
        lam = float(np.clip(lam, 0.0, 1.0))
        if self.n_pts == 1:
            return self.vecs[0].copy()
        x = lam * (self.n_pts - 1)
        i = min(int(np.floor(x)), self.n_pts - 2)
        t = x - i
        return geodesic_vec(self.vecs[i], self.vecs[i + 1], t)

    def eval_state(self, lam: float) -> np.ndarray:
        v = self.eval_vec(lam)
        return bloch_to_state(*vec_to_bloch(v))

    def waypoints(self):
        return [(vec_to_bloch(v)) for v in self.vecs]

    def length(self) -> float:
        """弦弧长 (总旋转角, 弧度) — 采样密度预算依据"""
        tot = 0.0
        for i in range(self.n_pts - 1):
            c = float(np.clip(np.dot(self.vecs[i], self.vecs[i + 1]), -1.0, 1.0))
            tot += np.arccos(c)
        return float(tot)

    def uniform_samples(self, n_seg: int):
        """弦 → n_seg+1 个等弧长采样点 (自适应弦离散化)"""
        lam = np.linspace(0.0, 1.0, n_seg + 1)
        return [self.eval_vec(float(l)) for l in lam]

    def to_gate_tokens(self, n_seg: int):
        """弦 → 逐段测地旋转 unitary token 序列 (离散解释的原料)"""
        pts = self.uniform_samples(n_seg)
        toks = []
        for i in range(len(pts) - 1):
            axis, ang, U = unitary_between(pts[i], pts[i + 1])
            toks.append({"axis": axis, "angle": ang, "U": U})
        return toks

# ---------- 高层: 离散 ↔ 连续 ↔ 离散 往返 ----------

def gates_to_tokens(gates, n_seg: int):
    """门序列 → 弦 → 采样门序列 (全部保持 |0⟩ 出发的末态保真度)"""
    s = BlochString.from_gates(gates)
    return s, s.to_gate_tokens(n_seg)

def apply_tokens(tokens, psi0=None) -> np.ndarray:
    psi = normalize(psi0 if psi0 is not None else np.array([1.0, 0.0]))
    for t in tokens:
        psi = normalize(t["U"] @ psi)
    return psi

def roundtrip_fidelity(gates, n_seg: int = 24, tol: float = 1e-6):
    """验证不动点: gates → 弦 → tokens → 末态 与 原门序列末态 的保真度"""
    psi_ref = normalize(np.array([1.0, 0.0]))
    for U in gates:
        psi_ref = normalize(U @ psi_ref)
    s, tokens = gates_to_tokens(gates, n_seg)
    psi_rt = apply_tokens(tokens)
    fid = float(np.abs(np.vdot(psi_ref, psi_rt)) ** 2)
    return {"fidelity": fid, "arc_len": s.length(), "n_tokens": len(tokens), "ok": fid >= 1.0 - tol}

def demo_gates(seed: int = 7):
    """示例门序列: H · Rz(1.1) · X · Ry(0.6) · Rz(0.9)"""
    rng = np.random.default_rng(seed)
    def rz(a): return axis_angle_to_unitary(np.array([0., 0., 1.]), a)
    def ry(a): return axis_angle_to_unitary(np.array([0., 1., 0.]), a)
    H = (X + Z) / np.sqrt(2.0)
    return [H, rz(1.1), X, ry(0.6), rz(0.9), H]

if __name__ == "__main__":
    r = roundtrip_fidelity(demo_gates())
    print("roundtrip:", r)
