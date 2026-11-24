"""WP-3: Kuramoto 共享引擎

把 agent_sync.synchronization.kuramoto 和 papercrane.meta_crane 的 Kuramoto
实现统一为单一引擎, 让多个客户端 (MetaCrane / agent_sync 群体) 共享同一
序参量计算和相位动力学。

关键: 提供 attach() 接口, 让不同子系统把它的相位数组注册到共享引擎。
"""
from __future__ import annotations

import numpy as np
import math
from typing import List, Dict, Optional, Any
from ..core.wave_packet import WavePacket


class SharedKuramotoEngine:
    """共享 Kuramoto 引擎

    支持多客户端:
        - MetaCrane (papercrane)
        - agent_sync 群体
        - 任何有 phase 数组的对象
    """

    def __init__(self, K: float = 1.0, dt: float = 0.01, seed: Optional[int] = None):
        self.K = K
        self.dt = dt
        self.rng = np.random.default_rng(seed)

        # 客户端相位数组
        self._clients: Dict[str, np.ndarray] = {}
        self._natural_freqs: Dict[str, np.ndarray] = {}
        self._timestamps: Dict[str, float] = {}

    def attach(self, name: str, phases: np.ndarray, natural_freqs: Optional[np.ndarray] = None) -> None:
        """附加一个客户端

        Args:
            name: 客户端名 (如 "meta_crane" / "agent_swarm")
            phases: 初始相位数组
            natural_freqs: 自然频率 (默认高斯分布 N(0, 0.1))
        """
        self._clients[name] = np.asarray(phases, dtype=np.float64).copy()
        if natural_freqs is None:
            self._natural_freqs[name] = self.rng.normal(0, 0.1, size=len(phases))
        else:
            self._natural_freqs[name] = np.asarray(natural_freqs, dtype=np.float64)
        self._timestamps[name] = 0.0

    def detach(self, name: str) -> None:
        if name in self._clients:
            del self._clients[name]
            del self._natural_freqs[name]
            del self._timestamps[name]

    def step(self, steps: int = 1) -> Dict[str, float]:
        """推进动力学

        关键: 所有客户端的相位一起演化, 实现"跨客户端同步"。
        序参量 r = |⟨e^{iθ}⟩| 衡量整体同步度。

        Returns:
            每个客户端的 r 值
        """
        if not self._clients:
            return {}

        # 收集所有相位
        all_phases = np.concatenate([p for p in self._clients.values()])
        all_freqs = np.concatenate([f for f in self._natural_freqs.values()])
        N = len(all_phases)

        for _ in range(steps):
            # Kuramoto: dθ_i/dt = ω_i + (K/N) Σ sin(θ_j - θ_i)
            sin_diff = np.sin(all_phases[None, :] - all_phases[:, None])
            coupling = (self.K / N) * np.sum(sin_diff, axis=1)
            dphase = all_freqs + coupling
            all_phases = all_phases + dphase * self.dt
            all_phases = np.mod(all_phases + np.pi, 2 * np.pi) - np.pi

        # 写回客户端
        offset = 0
        for name in list(self._clients.keys()):
            n = len(self._clients[name])
            self._clients[name] = all_phases[offset:offset + n]
            self._timestamps[name] += self.dt * steps
            offset += n

        # 计算每个客户端的 r
        result = {}
        for name, phases in self._clients.items():
            r = float(np.abs(np.mean(np.exp(1j * phases))))
            result[name] = r
        return result

    def order_parameter(self) -> float:
        """全局序参量 r"""
        if not self._clients:
            return 0.0
        all_phases = np.concatenate([p for p in self._clients.values()])
        return float(np.abs(np.mean(np.exp(1j * all_phases))))

    def get_phases(self, name: str) -> np.ndarray:
        return self._clients.get(name, np.array([]))

    def set_phases(self, name: str, phases: np.ndarray) -> None:
        if name in self._clients:
            self._clients[name] = np.asarray(phases, dtype=np.float64).copy()

    def get_clients(self) -> List[str]:
        return list(self._clients.keys())

    # ==========================================================
    # 桥接到 papercrane.MetaCrane
    # ==========================================================
    def attach_meta_crane(self, meta_crane: Any) -> None:
        """附加一个 MetaCrane 客户端"""
        try:
            # MetaCrane 的 _last_phases 字段
            if hasattr(meta_crane, '_last_phases') and meta_crane._last_phases is not None:
                phases = meta_crane._last_phases
            elif hasattr(meta_crane, 'crane_phases'):
                phases = meta_crane.crane_phases
            else:
                # 从 cranes 提取
                phases = np.array([getattr(c, '_phase', 0.0) for c in meta_crane.cranes])
            self.attach("meta_crane", phases)
        except Exception as e:
            # 失败时用零相位
            n = len(getattr(meta_crane, 'cranes', [1]))
            self.attach("meta_crane", np.zeros(n))

    def push_to_meta_crane(self, meta_crane: Any) -> None:
        """把共享相位推回 MetaCrane"""
        if "meta_crane" not in self._clients:
            return
        phases = self._clients["meta_crane"]
        try:
            if hasattr(meta_crane, 'crane_phases'):
                meta_crane.crane_phases = phases.copy()
            else:
                for i, c in enumerate(getattr(meta_crane, 'cranes', [])):
                    if i < len(phases):
                        if hasattr(c, '_phase'):
                            c._phase = float(phases[i])
        except Exception:
            pass

    # ==========================================================
    # 桥接到 agent_sync
    # ==========================================================
    def attach_agent_sync(self, name: str, agents: Any) -> None:
        """附加 agent_sync 客户端"""
        try:
            if hasattr(agents, 'phases'):
                phases = agents.phases
            elif isinstance(agents, (list, np.ndarray)):
                phases = np.asarray(agents)
            else:
                phases = np.array([getattr(a, 'phase', 0.0) for a in agents])
            self.attach(name, phases)
        except Exception:
            n = len(agents) if hasattr(agents, '__len__') else 1
            self.attach(name, np.zeros(n))

    def to_wave_packets(self, name: str, base_psi: Optional[np.ndarray] = None) -> List[WavePacket]:
        """把客户端相位转 WavePacket 列表"""
        if name not in self._clients:
            return []
        phases = self._clients[name]
        freqs = self._natural_freqs[name]
        n = len(phases)
        if base_psi is None:
            base_psi = np.ones(n, dtype=np.complex128) / np.sqrt(n)
        result = []
        for i in range(n):
            wp = WavePacket(
                psi=base_psi,
                origin=name,
                domain="kuramoto",
                frequency=float(freqs[i]),
                phase=float(phases[i]),
                amplitude=1.0,
                timestamp=float(self._timestamps[name]),
            )
            result.append(wp)
        return result

    def __repr__(self) -> str:
        return (
            f"SharedKuramotoEngine(clients={list(self._clients.keys())}, "
            f"K={self.K}, r={self.order_parameter():.4f})"
        )
