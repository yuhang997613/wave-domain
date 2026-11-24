# -*- coding: utf-8 -*-
"""
nn_continuum.python.wavefield — 多维多像泛域波场建模 (Pan-Domain Wave Field)

一个"泛域波场" = 复张量 Ψ[域 D][空间网格]:
    shape (D, Ny, Nx),  D ∈ {E,T,M,P,Th,Q} 六域
每个域持有同一物理量的不同"像"投影 (多像):
    amplitude / phase / real / imag / spectral(FFT2) / energy-moment

域间耦合链取自既有 qis_pcu_v3.v 五域反馈链 (docs/MAPPING.md):
    P → E → M → Q → Th → M (光子→电→磁→量子→热→磁回环), 外加隧穿域 T 作为能级通道。
耦合算符 = 混合矩阵 C[D×D] (每域复耦合系数), 演化步:
    Ψ ← (1−dt·κ) Ψ + dt · C ⊛ Ψ  (范数守恒由 κ = 对角泄漏平衡)
"""
from __future__ import annotations
import numpy as np

DOMAINS = ["E", "T", "M", "P", "Th", "Q"]
D = len(DOMAINS)
# qis_pcu_v3 反馈链: P→E, E→M, M→Q, Q→Th, Th→M
FEEDBACK_CHAIN = [("P", "E"), ("E", "M"), ("M", "Q"), ("Q", "Th"), ("Th", "M")]

_DOMAIN_LUT = {d.upper(): d for d in DOMAINS}

def domain_index(name: str) -> int:
    return DOMAINS.index(_DOMAIN_LUT[name.upper()])

class FieldCube:
    """泛域波场立方体: psi[domain, y, x] ∈ C, 复域动态。"""

    def __init__(self, psi: np.ndarray):
        psi = np.asarray(psi, dtype=complex)
        if psi.ndim == 2:
            psi = psi[None, ...]
        assert psi.ndim == 3 and psi.shape[0] == D
        self.psi = psi
        self.Ny, self.Nx = psi.shape[1:]

    # ---------- 工厂: 每域高斯瓣 + 相位螺旋, 确定性 ----------
    @classmethod
    def seeded(cls, Ny: int = 48, Nx: int = 48, seed: int = 3) -> "FieldCube":
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:Ny, 0:Nx].astype(float) / max(Ny, Nx)
        psi = np.zeros((D, Ny, Nx), dtype=complex)
        centers = [(0.30, 0.30), (0.70, 0.30), (0.30, 0.70), (0.70, 0.70), (0.50, 0.50), (0.15, 0.85)]
        for k in range(D):
            cy, cx = centers[k % len(centers)]
            g = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 0.06 ** 2))
            phase = np.exp(1j * (2.0 * np.pi * (3.0 * xx + 1.7 * yy) + 0.31 * k))
            amp = 0.5 + 0.5 * rng.random((Ny, Nx)) if k > 0 else 1.0
            psi[k] = amp * g * phase
        return cls(psi).normed()

    def normed(self) -> "FieldCube":
        n = float(np.sqrt(np.sum(np.abs(self.psi) ** 2))) + 1e-300
        return FieldCube(self.psi / n)

    # ---------- 多像投影 (每域多像泛域视图) ----------
    def views(self, domain: str | int = None):
        """返回该域 (或全体) 的像字典: amp/phase/real/imag/spectrum/energy"""
        idxs = range(D) if domain is None else [domain_index(domain)]
        out = {}
        for k in idxs:
            z = self.psi[k]
            dname = DOMAINS[k]
            out[dname] = {
                "amp": np.abs(z),
                "phase": np.angle(z),
                "real": z.real,
                "imag": z.imag,
                "spectrum": np.fft.fftshift(np.abs(np.fft.fft2(z))),
                "energy": float(np.sum(np.abs(z) ** 2)),
            }
        return out

    def energy_total(self) -> float:
        return float(np.sum(np.abs(self.psi) ** 2))

    def project(self, domain: str) -> np.ndarray:
        return self.psi[domain_index(domain)]

    # ---------- 泛域耦合演化 ----------
    def coupling_matrix(self, strength: float = 0.08, seed: int = 11) -> np.ndarray:
        """域间耦合: 反馈链邻接 + 对角退化; 复耦合系数。"""
        C = np.zeros((D, D), dtype=complex)
        for (a, b) in FEEDBACK_CHAIN:
            i, j = domain_index(a), domain_index(b)
            C[j, i] = strength * np.exp(1j * 0.5)
            C[i, j] = strength * np.exp(-1j * 0.5) * 0.4   # 反向弱耦合
        C[domain_index("T"), domain_index("Q")] = strength * 0.5   # 隧穿↔量子能级通道
        C[domain_index("Q"), domain_index("T")] = strength * 0.5
        np.fill_diagonal(C, 1.0 - strength * 0.6)
        return C

    def evolve(self, dt: float = 0.05, strength: float = 0.08, steps: int = 10,
               seed: int = 11) -> "FieldCube":
        """泛域场演化: 线性耦合混合 + 复域动态增益 (模长归一保持)。"""
        C = self.coupling_matrix(strength, seed)
        psi = self.psi.copy()
        for _ in range(steps):
            psi = psi + dt * np.einsum("ab,bij->aij", C - np.eye(D), psi)
            psi = psi / (np.sqrt(np.sum(np.abs(psi) ** 2)) + 1e-300)
        return FieldCube(psi)

    def cross_domain_coherence(self) -> float:
        """域间相干度: 平均两域内积模 (多域交叉度量, 供 kernel/编译器域校验参考)"""
        tot, cnt = 0.0, 0
        for i in range(D):
            for j in range(i + 1, D):
                tot += float(np.abs(np.vdot(self.psi[i].ravel(), self.psi[j].ravel())))
                cnt += 1
        return tot / cnt

def wave_pipeline_demo(Ny: int = 40, Nx: int = 40, seed: int = 3) -> dict:
    """标准验证场景: 建场 → 多像 → 耦合演化 → 像再投影"""
    f0 = FieldCube.seeded(Ny, Nx, seed)
    e0 = f0.energy_total()
    f1 = f0.evolve(dt=0.05, steps=8)
    v = f1.views("Q")
    return {
        "energy0": e0,
        "energy1": f1.energy_total(),
        "q_amp_peak": float(v["Q"]["amp"].max()),
        "q_spectrum_peak": float(v["Q"]["spectrum"].max()),
        "coherence": f1.cross_domain_coherence(),
        "shape": f1.psi.shape,
    }

if __name__ == "__main__":
    print(wave_pipeline_demo())
