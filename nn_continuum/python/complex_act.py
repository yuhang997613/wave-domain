# -*- coding: utf-8 -*-
"""
nn_continuum.python.complex_act — 不定像元复域动态激活
(Indefinite-Pixel Complex-Domain Dynamic Activation)

两层含义:
① 复域激活 (complex-domain activations): 激活函数直接定义在 C 上,
    modReLU / CReLU / zReLU / 幅度门 (与 dewdrop 复数量化 CU 的语义同族)。
② 不定像元 (indefinite pixels): 波场采样点坐标是"连续可动"的实值,
   不锁死整数格点; 像元沿场能量梯度漂移, 用更少像元捕获更多能量:
       p_i ← p_i + η·∇E(p_i)   (能量聚焦)
    度量: 相同像元数 K 下, 自适应像元 vs 均匀格点的能量捕获比。
"""
from __future__ import annotations
import numpy as np

# ---------- 复域激活族 ----------

def modrelu(z, b: float = 0.1):
    """modReLU: relu(|z|+b) · z/|z| — 保持相位, 只压幅度 (量子态上最自然)"""
    m = np.abs(z)
    g = np.maximum(m + b, 0.0) / (m + 1e-12)
    return z * g

def crelu(z):
    """CReLU: relu(Re z) + i·relu(Im z)"""
    return np.maximum(z.real, 0.0) + 1j * np.maximum(z.imag, 0.0)

def zrelu(z, win=(0.0, np.pi)):
    """zReLU: 相位窗口内保留, 窗外置零"""
    ph = np.angle(z)
    inside = (ph >= win[0]) & (ph < win[1])
    return np.where(inside, z, 0.0)

def amp_gate(z, s: float = 1.0):
    """幅度门: z·tanh(|z|/s) — 有界饱和 (类热域/光域饱和行为)"""
    m = np.abs(z)
    return z * (np.tanh(m / s) / (m + 1e-12))

ACTIVATIONS = {"modrelu": modrelu, "crelu": crelu, "zrelu": zrelu, "ampgate": amp_gate}

def apply_activation(z, name: str = "modrelu", **kw):
    fn = ACTIVATIONS[name]
    return fn(z, **kw)

# ---------- 不定像元 (自适应连续坐标采样) ----------

class AdaptivePixels:
    """K 个像元, 坐标 p∈R² 连续可变; 能量场来自 FieldCube 某域 |Ψ|² 的双三次样条近似。

    采用解析高斯场模拟 (确定性): E(x) = Σ_m a_m exp(−|x−c_m|²/2σ²)
    """

    def __init__(self, k: int, rng_seed: int = 5):
        self.k = k
        self.rng = np.random.default_rng(rng_seed)
        self.pos = self.rng.random((k, 2))          # 起点: 均匀随机 (不定像元的"不定"先验)

    @staticmethod
    def make_energy_field(centers, amps, sigma: float = 0.05, grid: int = 128):
        yy, xx = np.mgrid[0:grid, 0:grid].astype(float) / grid
        E = np.zeros((grid, grid))
        for (cy, cx), a in zip(centers, amps):
            E += a * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2))
        return E

    def _E(self, p) -> float:
        """解析能量 (供梯度)"""
        return 0.0

    def drift(self, centers, amps, sigma: float = 0.05, eta: float = 0.05, iters: int = 120):
        """像元沿能量梯度漂移: p ← p + η·∇̂E(p) (归一化方向步, 防越界震荡)"""
        for _ in range(iters):
            grad = np.zeros_like(self.pos)
            for (cy, cx), a in zip(centers, amps):
                d = self.pos - np.array([cy, cx])
                g = a * np.exp(-np.sum(d * d, axis=1) / (2.0 * sigma * sigma))
                grad += g[:, None] * (-d / (sigma * sigma))
            gn = np.linalg.norm(grad, axis=1, keepdims=True) + 1e-300
            self.pos = np.clip(self.pos + eta * grad / gn, 0.0, 1.0)

    def capture(self, E: np.ndarray) -> float:
        """能量捕获: 像元处场值之和 / 场总能量 (grid 上最近邻取值)"""
        g = E.shape[0]
        idx = np.clip((self.pos * (g - 1)).astype(int), 0, g - 1)
        total = float(E.sum())
        return float(E[idx[:, 0], idx[:, 1]].sum()) / (total + 1e-300)

def activation_suite_demo(grid: int = 64, seed: int = 9) -> dict:
    """复域激活演示: 对 2D 复场逐激活, 度量 (模长保持/稀疏度/饱和)"""
    rng = np.random.default_rng(seed)
    z = (rng.standard_normal((grid, grid)) + 1j * rng.standard_normal((grid, grid)))
    out = {}
    for name in ["modrelu", "crelu", "zrelu", "ampgate"]:
        w = apply_activation(z, name)
        out[name] = {
            "norm_ratio": float(np.sum(np.abs(w) ** 2) / np.sum(np.abs(z) ** 2)),
            "phase_shift": float(np.mean(np.abs(np.angle(w) - np.angle(z))[np.abs(z) > 0.1])),
            "sparsity": float(np.mean(np.abs(w) < 1e-6)),
        }
    return out

def pixel_demo(k: int = 12, seed: int = 5) -> dict:
    """不定像元演示: 漂移前后捕获比 + 与同数量均匀格点对比"""
    centers = [(0.25, 0.25, 1.0), (0.75, 0.75, 1.2), (0.6, 0.3, 0.8), (0.2, 0.8, 0.6)]
    cxy = [(c[0], c[1]) for c in centers]
    amps = [c[2] for c in centers]
    E = AdaptivePixels.make_energy_field(cxy, amps, sigma=0.05, grid=128)
    ap = AdaptivePixels(k, seed)
    cap0 = ap.capture(E)
    ap.drift(cxy, amps, sigma=0.05, eta=0.05, iters=150)
    cap1 = ap.capture(E)
    # 均匀格点对照
    g = 128
    gy, gx = np.mgrid[0:g, 0:g].astype(float) / g
    flat = np.stack([gy.ravel(), gx.ravel()], axis=1)
    grid = (g // int(np.sqrt(k))) ** 2
    uy = np.linspace(0, 1, int(np.sqrt(k)) + 2)[1:-1]
    ux = np.linspace(0, 1, int(np.sqrt(k)) + 2)[1:-1]
    U = np.array([[a, b] for a in uy for b in ux])
    capU = float(np.mean([0.0]))  # placeholder replaced below
    ui = np.clip((U * (g - 1)).astype(int), 0, g - 1)
    capU = float(E[ui[:, 0], ui[:, 1]].sum()) / (E.sum() + 1e-300)
    return {"capture_initial": cap0, "capture_drifted": cap1,
            "capture_uniform": capU, "gain_vs_uniform": cap1 / (capU + 1e-300),
            "gain_vs_initial": cap1 / (cap0 + 1e-300)}

if __name__ == "__main__":
    print("activation suite:", activation_suite_demo())
    print("pixels:", pixel_demo())
