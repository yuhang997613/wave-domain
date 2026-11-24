"""真实 weave_summer_os 集成 — 不只是 mock

注册 Distribution (ProbOS) 作为子系统, 让 QuantumState 和 Distribution 互转。
"""
from __future__ import annotations

import numpy as np
from typing import Optional, Any, TYPE_CHECKING
from ..core.wave_packet import WavePacket
from ..core.registry import register_subsystem

if TYPE_CHECKING:
    from weave_summer_os.qsl.prob_executor import Distribution


def _distribution_encode(obj) -> WavePacket:
    """Distribution → WavePacket"""
    if hasattr(obj, 'psi'):
        psi = np.asarray(obj.psi, dtype=np.complex128).flatten()
    elif hasattr(obj, 'probabilities'):
        # 从概率反推 psi (取相位为 0)
        p = np.asarray(obj.probabilities, dtype=np.float64).flatten()
        p = p / (p.sum() + 1e-12)
        psi = np.sqrt(p).astype(np.complex128)
    else:
        psi = np.asarray(obj, dtype=np.complex128).flatten()

    # 归一化
    n = np.linalg.norm(psi)
    if n > 0:
        psi = psi / n

    return WavePacket(psi=psi, origin="weave_summer_os", domain="prob_native")


def _distribution_decode(wp: WavePacket):
    """WavePacket → Distribution"""
    try:
        from weave_summer_os.qsl.prob_executor import Distribution
        return Distribution(psi=wp.psi)
    except ImportError:
        return wp.psi


try:
    register_subsystem(
        name="weave_summer_os",
        encode_fn=_distribution_encode,
        decode_fn=_distribution_decode,
        native_type=None,
        version="1.0",
    )
except Exception:
    pass


def is_wos_available() -> bool:
    """检查 weave_summer_os.qsl 是否可用"""
    try:
        from weave_summer_os.qsl.prob_executor import Distribution
        return True
    except ImportError:
        return False


def encode_distribution(dist) -> WavePacket:
    """便捷编码: Distribution → WavePacket"""
    return _distribution_encode(dist)


def decode_to_distribution(wp: WavePacket):
    """便捷解码: WavePacket → Distribution"""
    return _distribution_decode(wp)
