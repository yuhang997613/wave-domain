"""8 个核心算子 — 跨子系统波操作

算子:
1. encode(obj, target)    - 任意表示 → WavePacket
2. decode(wp, target)     - WavePacket → 目标表示
3. propagate(wp, t)       - 时间演化
4. synchronize({wp_i}, K)  - Kuramoto 同步
5. fuse({wp_i})           - 概率融合
6. entropy(wp)            - Shannon 熵
7. uncompute(wp)          - Bennett 反算
8. embed(input)           - 任意模态 → 波
"""
from __future__ import annotations

import numpy as np
import math
from typing import List, Dict, Any, Union, Optional
from .wave_packet import WavePacket
from .registry import registry


class WaveOperatorError(Exception):
    """算子执行错误"""
    pass


# ============================================================
# 算子 1: encode
# ============================================================
def encode(obj: Any, target: str = "auto") -> WavePacket:
    """把任意表示编码为 WavePacket。

    Args:
        obj: 任意子系统的对象
        target: 目标子系统名, "auto" = 自动检测

    Returns:
        WavePacket
    """
    if isinstance(obj, WavePacket):
        return obj

    if target == "auto":
        target = _auto_detect(obj)

    if target not in registry:
        # 兜底: 当作 numpy 数组处理
        return _encode_fallback(obj, target)

    entry = registry.get(target)
    try:
        return entry.encode(obj)
    except Exception as e:
        raise WaveOperatorError(f"encode 失败: subsystem={target}, error={e}")


# ============================================================
# 算子 2: decode
# ============================================================
def decode(wp: WavePacket, target: str) -> Any:
    """把 WavePacket 解码为目标子系统的表示。

    Args:
        wp: WavePacket
        target: 目标子系统名

    Returns:
        目标子系统的原生对象
    """
    if target not in registry:
        return _decode_fallback(wp, target)

    entry = registry.get(target)
    try:
        return entry.decode(wp)
    except Exception as e:
        raise WaveOperatorError(f"decode 失败: subsystem={target}, error={e}")


# ============================================================
# 算子 3: propagate (时间演化)
# ============================================================
def propagate(wp: WavePacket, t: float, hamiltonian: Optional[np.ndarray] = None) -> WavePacket:
    """时间演化: ψ(t) = exp(-iHt) ψ(0)

    Args:
        wp: 初始 WavePacket
        t: 演化时间
        hamiltonian: 哈密顿量 (默认用 frequency 构造)

    Returns:
        演化后的 WavePacket
    """
    psi = wp.psi
    n = psi.shape[0] if psi.ndim >= 1 else 1

    if hamiltonian is None:
        # 用 frequency 构造对角哈密顿量
        omega = wp.frequency
        if omega == 0:
            # 无演化
            phases = np.zeros(n)
        else:
            phases = omega * t * np.ones(n)
    else:
        # 矩阵指数演化 (简化版: 假设对角)
        if hamiltonian.ndim == 1:
            phases = hamiltonian * t
        else:
            # 完整矩阵指数 (用 eigh + exp)
            try:
                eigvals, eigvecs = np.linalg.eigh(hamiltonian)
                phases = eigvals * t
            except np.linalg.LinAlgError:
                # 失败时回退到对角
                phases = np.diag(hamiltonian).real * t

    # 应用相位旋转
    phase_factor = np.exp(-1j * phases)
    if psi.ndim == 1:
        new_psi = psi * phase_factor
    else:
        new_psi = psi * phase_factor.reshape((-1,) + (1,) * (psi.ndim - 1))

    return WavePacket(
        psi=new_psi,
        origin=wp.origin,
        domain=wp.domain,
        frequency=wp.frequency,
        phase=wp.phase + wp.frequency * t,
        amplitude=wp.amplitude,
        entropy=wp.entropy,
        timestamp=wp.timestamp + t,
        metadata=dict(wp.metadata),
    )


# ============================================================
# 算子 4: synchronize (Kuramoto 同步)
# ============================================================
def synchronize(wps: List[WavePacket], K: float = 1.0, dt: float = 0.01,
                steps: int = 100) -> List[WavePacket]:
    """Kuramoto 同步: dθ_i/dt = ω_i + (K/N) Σ sin(θ_j - θ_i)

    Args:
        wps: WavePacket 列表
        K: 耦合强度
        dt: 时间步
        steps: 迭代步数

    Returns:
        同步后的 WavePacket 列表
    """
    if not wps:
        return []

    n = len(wps)
    phases = np.array([wp.phase for wp in wps])
    freqs = np.array([wp.frequency for wp in wps])

    for _ in range(steps):
        # Kuramoto 动力学
        sin_diff = np.sin(phases[None, :] - phases[:, None])
        coupling = (K / n) * np.sum(sin_diff, axis=1)
        dphase = freqs + coupling
        phases = phases + dphase * dt
        # 角度归一化到 [-π, π]
        phases = np.mod(phases + np.pi, 2 * np.pi) - np.pi

    # 计算序参量
    r = float(np.abs(np.mean(np.exp(1j * phases))))

    result = []
    for i, wp in enumerate(wps):
        new_wp = WavePacket(
            psi=wp.psi,
            origin=wp.origin,
            domain=wp.domain,
            frequency=wp.frequency,
            phase=float(phases[i]),
            amplitude=wp.amplitude,
            entropy=wp.entropy,
            timestamp=wp.timestamp + dt * steps,
            metadata={**wp.metadata, "order_parameter": r},
        )
        result.append(new_wp)
    return result


# ============================================================
# 算子 5: fuse (概率融合)
# ============================================================
def fuse(wps: List[WavePacket], method: str = "geometric_mean") -> WavePacket:
    """概率融合: 把多个波融合为一个

    Args:
        wps: WavePacket 列表
        method: 融合方法
            - "geometric_mean": 几何平均 (KL 最小)
            - "arithmetic_mean": 算术平均
            - "max": 取最大概率

    Returns:
        融合后的 WavePacket
    """
    if not wps:
        raise WaveOperatorError("fuse: 空 WavePacket 列表")

    if len(wps) == 1:
        return wps[0]

    probs = np.array([wp.probability for wp in wps])

    if method == "geometric_mean":
        # 几何平均: 避免零
        eps = 1e-12
        log_probs = np.log(probs + eps)
        mean_log = np.mean(log_probs, axis=0)
        merged_p = np.exp(mean_log)
        merged_p = merged_p / np.sum(merged_p)
    elif method == "arithmetic_mean":
        merged_p = np.mean(probs, axis=0)
        merged_p = merged_p / np.sum(merged_p)
    elif method == "max":
        merged_p = np.max(probs, axis=0)
        merged_p = merged_p / np.sum(merged_p)
    else:
        raise WaveOperatorError(f"fuse: 未知方法 {method!r}")

    # 从概率反推 psi (取相位为平均相位)
    avg_phase = np.mean([wp.phase for wp in wps])
    merged_psi = np.sqrt(merged_p) * np.exp(1j * avg_phase)

    return WavePacket(
        psi=merged_psi,
        origin="fused",
        domain="merged",
        frequency=float(np.mean([wp.frequency for wp in wps])),
        phase=float(avg_phase),
        amplitude=float(np.mean([wp.amplitude for wp in wps])),
        entropy=float(-np.sum(merged_p[merged_p > 0] * np.log(merged_p[merged_p > 0]))),
        timestamp=float(np.max([wp.timestamp for wp in wps])),
        metadata={"fuse_method": method, "n_sources": len(wps)},
    )


# ============================================================
# 算子 6: entropy
# ============================================================
def entropy(wp: WavePacket) -> float:
    """Shannon 熵: S = -Σ p_i log p_i

    Args:
        wp: WavePacket

    Returns:
        熵值 (nats)
    """
    p = wp.probability.flatten()
    p = p[p > 1e-12]
    if len(p) == 0:
        return 0.0
    return float(-np.sum(p * np.log(p)))


# ============================================================
# 算子 7: uncompute (Bennett 反算)
# ============================================================
def uncompute(wp: WavePacket) -> WavePacket:
    """Bennett 反算: 释放临时变量, 保留最终结果

    在波域: 反转相位 + 时间反向

    Args:
        wp: WavePacket

    Returns:
        反算后的 WavePacket
    """
    # Bennett 反算: ψ → ψ* (复共轭)
    new_psi = np.conj(wp.psi)
    return WavePacket(
        psi=new_psi,
        origin=wp.origin,
        domain=wp.domain,
        frequency=wp.frequency,
        phase=-wp.phase,
        amplitude=wp.amplitude,
        entropy=wp.entropy,
        timestamp=wp.timestamp,
        metadata={**wp.metadata, "uncomputed": True},
    )


# ============================================================
# 算子 8: embed
# ============================================================
def embed(input_data: Any, dim: int = 64) -> WavePacket:
    """把任意输入嵌入为波。

    Args:
        input_data: str / np.ndarray / list / int
        dim: 目标维度

    Returns:
        WavePacket
    """
    if isinstance(input_data, WavePacket):
        return input_data

    if isinstance(input_data, str):
        # 字符串 → 哈希 → 复数张量
        psi = _embed_string(input_data, dim)
        return WavePacket(psi=psi, origin="text", domain="embedding")

    if isinstance(input_data, np.ndarray):
        if input_data.ndim == 0:
            input_data = input_data.reshape(1)
        psi = _embed_array(input_data, dim)
        return WavePacket(psi=psi, origin="array", domain="embedding")

    if isinstance(input_data, (list, tuple)):
        psi = _embed_array(np.asarray(input_data), dim)
        return WavePacket(psi=psi, origin="list", domain="embedding")

    if isinstance(input_data, (int, float)):
        # 标量 → one-hot-like 编码
        psi = np.zeros(dim, dtype=np.complex128)
        idx = int(input_data) % dim
        psi[idx] = 1.0
        return WavePacket(psi=psi, origin="scalar", domain="embedding")

    raise WaveOperatorError(f"embed: 不支持的输入类型 {type(input_data).__name__}")


# ============================================================
# 内部辅助
# ============================================================
def _auto_detect(obj: Any) -> str:
    """根据对象类型自动检测子系统"""
    if isinstance(obj, WavePacket):
        return obj.origin
    type_name = type(obj).__name__
    type_module = type(obj).__module__ or ""
    # 启发式检测
    if "calabi" in type_module.lower() or "CalabiYau" in type_name:
        return "string_world"
    if "QuantumState" in type_name or "quantum" in type_module.lower():
        return "string_world"
    if "Papercrane" in type_name or "papercrane" in type_module.lower():
        return "papercrane"
    if "MetaCrane" in type_name:
        return "papercrane"
    if "Distribution" in type_name or "qsl" in type_module.lower():
        return "weave_summer_os"
    return "unknown"


def _encode_fallback(obj: Any, target: str) -> WavePacket:
    """兜底编码: 任意对象 → WavePacket"""
    if isinstance(obj, np.ndarray):
        psi = obj.astype(np.complex128).flatten()
        return WavePacket(psi=psi, origin=target, domain="fallback")
    if isinstance(obj, (list, tuple)):
        psi = np.asarray(obj, dtype=np.complex128).flatten()
        return WavePacket(psi=psi, origin=target, domain="fallback")
    if isinstance(obj, (int, float)):
        psi = np.array([complex(obj)], dtype=np.complex128)
        return WavePacket(psi=psi, origin=target, domain="fallback")
    raise WaveOperatorError(f"encode: 无法编码类型 {type(obj).__name__}")


def _decode_fallback(wp: WavePacket, target: str) -> np.ndarray:
    """兜底解码: WavePacket → numpy 数组"""
    return wp.psi


def _embed_string(s: str, dim: int) -> np.ndarray:
    """字符串 → 复数张量 (哈希 + FFT)"""
    # 字符哈希
    h = abs(hash(s)) % (2 ** 32)
    np.random.seed(h)
    base = np.random.randn(dim).astype(np.float64)
    # 归一化
    base = base / (np.linalg.norm(base) + 1e-12)
    # 加相位
    phase = (h % 1000) / 1000.0 * 2 * np.pi
    return base * np.exp(1j * phase)


def _embed_array(arr: np.ndarray, dim: int) -> np.ndarray:
    """数组 → 复数张量 (填充/截断到 dim)"""
    flat = arr.flatten().astype(np.float64)
    if len(flat) < dim:
        # 用零填充
        padded = np.zeros(dim)
        padded[:len(flat)] = flat
        flat = padded
    elif len(flat) > dim:
        # 截断
        flat = flat[:dim]
    # 归一化
    n = np.linalg.norm(flat)
    if n > 0:
        flat = flat / n
    return flat.astype(np.complex128)
