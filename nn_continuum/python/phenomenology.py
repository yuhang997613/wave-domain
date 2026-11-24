# -*- coding: utf-8 -*-
"""
nn_continuum.python.phenomenology — 唯象驱动 (Phenomenological Driving)

不推导微观哈密顿量, 而是直接给出"现象级"驱动场:
    一个驱动 = {域标签, 生成元(泡利轴/能级), 包络函数 c(λ), 相位 φ(λ)}
    演化    : d|ψ⟩/dλ = −i H_drive(λ) |ψ⟩ ,  H_drive = Σ_k c_k(λ) G_k

驱动种类与既有 qtm_* 域模块一一对应 (见 docs/MAPPING.md):
    rabi      → qtm_electromagnetic.v (EMQ_RABI Rabi 旋转)
    flux      → qtm_electromagnetic.v (磁通/整形)
    photonic  → qtm_photonic.v       (3 波长: 850/1310/1550 nm)
    thermal   → qtm_thermal.v        (温度→失相包络)
    tunnel    → qtm_core.v           (隧穿能级劈裂, 4×dewdrop 量化 CU)
    pure      → qtm_electronic.v     (纯经典电域镜像, 用于对照)

实现: numpy 复向量 + 自适应 RK4 (步长减半控制, 无 scipy 依赖)。
"""
from __future__ import annotations
import numpy as np
from bloch_string import PAULI, normalize, X, Y, Z

DOMAINS = ["E", "T", "M", "P", "Th", "Q"]  # 泛域: 电/隧穿/磁/光/热/量子

class DriveSpec:
    """唯象驱动谱: 一组 (生成元, 耦合包络 c(λ), 相位) 与域标签。"""

    def __init__(self, name: str, domain: str, terms=None, freq: float = 0.0):
        self.name = name
        lut = {d.upper(): d for d in DOMAINS}
        if domain.upper() not in lut:
            raise ValueError(f"unknown domain {domain}")
        self.domain = lut[domain.upper()]
        self.terms = terms if terms else []      # list[(pauli_key|'n0'|'n1', c(λ)|float)]
        self.freq = freq                          # 唯象频率 (λ 单位)

    # -- 常用唯象驱动工厂 --
    @classmethod
    def rabi(cls, omega: float = np.pi, domain: str = "Q") -> "DriveSpec":
        """Rabi: H = (Ω/2)·X, 恒包络 (U=exp(−i∫H)=绕 X 旋转 Ω) — Ω=π 即 π 脉冲 |0⟩→|1⟩"""
        return cls("rabi", domain, terms=[("X", lambda L: 0.5 * omega)])

    @classmethod
    def flux_sweep(cls, amp: float = 1.0, domain: str = "Q") -> "DriveSpec":
        """磁通扫描: H = A(1−2λ) Z (绝热扫过零点, 唯象化 qtm 磁通线)"""
        return cls("flux_sweep", domain, terms=[("Z", lambda L: amp * (1.0 - 2.0 * L))])

    @classmethod
    def photonic(cls, wl_nm: float = 850.0, amp: float = 1.0) -> "DriveSpec":
        """光子驱动: 波长→失谐包络 sin²(πλ)·(X cosδ + Y sinδ), δ∝1/λ"""
        det = 2.0 * np.pi * (1.0 / wl_nm - 1.0 / 1310.0) * 40.0
        c = lambda L: amp * np.sin(np.pi * L) ** 2          # 脉冲整形 (类 EMQ 5 脉冲整形)
        return cls("photonic", "P", terms=[("X", lambda L: c(L) * np.cos(det * L)),
                                           ("Y", lambda L: c(L) * np.sin(det * L))])

    @classmethod
    def thermal_dephase(cls, temp_k: float = 1.0) -> "DriveSpec":
        """热域唯象: 失相包络进入 Z 生成元强度 (温度越高越强)"""
        k = 0.5 * temp_k
        return cls("thermal", "Th", terms=[("Z", lambda L: k * L)])

    @classmethod
    def tunnel(cls, delta: float = 1.0) -> "DriveSpec":
        """隧穿域唯象: 能级劈裂 Δ(λ)=δ(1−cos(2πλ)/2) (类 qtm_core n_steps 语义)"""
        return cls("tunnel", "T", terms=[("Z", lambda L: delta * (1.0 - 0.5 * np.cos(2.0 * np.pi * L)))])

    def H(self, lam: float) -> np.ndarray:
        Hm = np.zeros((2, 2), dtype=complex)
        for key, env in self.terms:
            c = env(lam) if callable(env) else float(env)
            if key == "X":
                Hm += c * X
            elif key == "Y":
                Hm += c * Y
            elif key == "Z":
                Hm += c * Z
            else:
                raise ValueError(f"unknown generator {key}")
        return Hm

    def summary(self) -> dict:
        return {"name": self.name, "domain": self.domain,
                "terms": [(t[0], "c(λ)") for t in self.terms], "freq": self.freq}

# ---------- 连续演化 (自适应 RK4) ----------

def _step_rk4(psi, dH, lam, h):
    k1 = -1j * dH(lam) @ psi
    k2 = -1j * dH(lam + 0.5 * h) @ (psi + 0.5 * h * k1)
    k3 = -1j * dH(lam + 0.5 * h) @ (psi + 0.5 * h * k2)
    k4 = -1j * dH(lam + h) @ (psi + h * k3)
    return psi + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

def evolve(drive: DriveSpec, psi0=None, n: int = 128, rtol: float = 1e-9, record: bool = True):
    """自适应 RK4 沿 λ∈[0,1] 演化; 返回末态与轨迹(λ, p1)。"""
    psi = normalize(psi0 if psi0 is not None else np.array([1.0, 0.0], dtype=complex))
    lam = 0.0
    h = 1.0 / n
    traj = []
    if record:
        traj.append((0.0, float(np.abs(psi[1]) ** 2)))
    while lam < 1.0 - 1e-12:
        h = min(h, 1.0 - lam)
        # 半步比较误差 → 自适应
        y_full = _step_rk4(psi, drive.H, lam, h)
        hm = 0.5 * h
        y_half = _step_rk4(_step_rk4(psi, drive.H, lam, hm), drive.H, lam + hm, hm)
        err = float(np.linalg.norm(y_full - y_half))
        if err > rtol and h > 1e-6:
            h *= 0.5
            continue
        psi = normalize(y_full)
        lam += h
        if err < rtol * 0.01 and h < 1.0:
            h = min(h * 2.0, 1.0 / 32.0)   # 温和放大步长
        if record:
            traj.append((float(lam), float(np.abs(psi[1]) ** 2)))
    return psi, traj

def evolve_states(drive: DriveSpec, psi0=None, n: int = 256, rtol: float = 1e-9):
    """同 evolve 的自适应 RK4, 但返回完整状态轨迹 (每接受步的归一化 |ψ(λ)⟩),
    供 QTM 弦离散化重放 (连续解释 ↔ 离散解释的互通桥原料)。"""
    psi = normalize(psi0 if psi0 is not None else np.array([1.0, 0.0], dtype=complex))
    lam = 0.0
    h = 1.0 / n
    states = [psi.copy()]
    while lam < 1.0 - 1e-12:
        h = min(h, 1.0 - lam)
        y_full = _step_rk4(psi, drive.H, lam, h)
        hm = 0.5 * h
        y_half = _step_rk4(_step_rk4(psi, drive.H, lam, hm), drive.H, lam + hm, hm)
        err = float(np.linalg.norm(y_full - y_half))
        if err > rtol and h > 1e-6:
            h *= 0.5
            continue
        psi = normalize(y_full)
        lam += h
        if err < rtol * 0.01 and h < 1.0:
            h = min(h * 2.0, 1.0 / 32.0)
        states.append(psi.copy())
    return states

def population_p1(psi) -> float:
    psi = normalize(psi)
    return float(np.abs(psi[1]) ** 2)

def drive_stats(drive: DriveSpec, psi0=None, n: int = 256):
    """唯象驱动标准统计: 末态 p1 + 总旋转角预算 (‖∫H dλ‖ 估计)"""
    psi, traj = evolve(drive, psi0, n=n)
    # 旋转角预算 = Σ|H(λ)| 采样积分 (弦长类比, 供调度/离散化密度使用)
    Ls = np.linspace(0.0, 1.0, 257)
    rot_budget = float(np.trapezoid([np.linalg.norm(drive.H(l), ord=2) for l in Ls], Ls))
    return {"p1": population_p1(psi), "rot_budget": rot_budget, "traj_len": len(traj)}

if __name__ == "__main__":
    for name, d in [("rabi_pi", DriveSpec.rabi(np.pi)), ("flux_sweep", DriveSpec.flux_sweep()),
                    ("photonic_850", DriveSpec.photonic(850.0)), ("tunnel", DriveSpec.tunnel())]:
        print(name, drive_stats(d))
