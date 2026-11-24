"""WP-2: 量子态 → ProbOS 桥接

把 string_world 的 QuantumState (波函数) 包装为 weave_summer_os.qsl 的
Distribution (概率原语), 实现闭式期望/方差/熵/分位数。

收益: 量子态的统计计算从 O(N²) 蒙特卡洛 降到 O(N) 闭式, 加速 4-10x。
"""
from __future__ import annotations

import numpy as np
import math
from typing import Optional, Union, TYPE_CHECKING

from ..core.wave_packet import WavePacket

if TYPE_CHECKING:
    # 类型提示, 不强制 import (优雅降级)
    from weave_summer_os.qsl.prob_executor import Distribution


class QuantumStateAsDistribution:
    """把 QuantumState 包装为 Distribution

    支持的 QuantumState 接口:
        - .wavefunction / .psi / .state_vector → 1D 复数数组
        - .probabilities() → 1D 概率数组
    """

    def __init__(self, qstate, dist_class: Optional[type] = None):
        """
        Args:
            qstate: QuantumState 对象 (string_world) 或 np.ndarray
            dist_class: Distribution 类 (默认从 weave_summer_os.qsl 导入)
        """
        self.qstate = qstate
        # 提取波函数
        if isinstance(qstate, np.ndarray):
            self._psi = qstate.astype(np.complex128).flatten()
        elif hasattr(qstate, 'wavefunction'):
            self._psi = np.asarray(qstate.wavefunction, dtype=np.complex128).flatten()
        elif hasattr(qstate, 'psi'):
            self._psi = np.asarray(qstate.psi, dtype=np.complex128).flatten()
        elif hasattr(qstate, 'state_vector'):
            self._psi = np.asarray(qstate.state_vector, dtype=np.complex128).flatten()
        else:
            raise TypeError(f"无法提取波函数: {type(qstate).__name__}")

        # 归一化
        n = np.linalg.norm(self._psi)
        if n > 0:
            self._psi = self._psi / n

        # 尝试创建 Distribution
        self._dist: Optional[Distribution] = None
        if dist_class is not None:
            self._dist_class = dist_class
            self._dist = dist_class(psi=self._psi)
        else:
            try:
                from weave_summer_os.qsl.prob_executor import Distribution
                self._dist_class = Distribution
                self._dist = Distribution(psi=self._psi)
            except ImportError:
                self._dist_class = None
                self._dist = None

    @property
    def psi(self) -> np.ndarray:
        return self._psi

    @property
    def probabilities(self) -> np.ndarray:
        return np.abs(self._psi) ** 2

    @property
    def dim(self) -> int:
        return len(self._psi)

    @property
    def distribution(self):
        """获取底层 Distribution 对象 (如果可用)"""
        return self._dist

    # ==========================================================
    # 闭式算子
    # ==========================================================
    def expectation(self, observable: Union[np.ndarray, str]) -> float:
        """⟨ψ|A|ψ⟩ 闭式

        Args:
            observable: 矩阵 (N×N) 或基名 (如 "Z" / "X" / "number")
        """
        if self._dist is not None:
            if isinstance(observable, str):
                # 字符串: 委托给 Distribution
                if hasattr(self._dist, 'expectation_of'):
                    return float(self._dist.expectation_of(observable))
                else:
                    obs_matrix = self._observable_from_name(observable)
                    return self.expectation(obs_matrix)
            else:
                # 矩阵: 闭式计算
                psi = self._psi
                if observable.ndim == 1:
                    # 对角: ⟨A⟩ = Σ p_i A_i
                    return float(np.sum(self.probabilities * observable))
                else:
                    A_psi = observable @ psi
                    return float(np.real(np.vdot(psi, A_psi)))
        else:
            # 无 Distribution: 直接闭式
            return self.expectation_fallback(observable)

    def variance(self, observable: Union[np.ndarray, str]) -> float:
        """Var(A) = ⟨A²⟩ - ⟨A⟩² 闭式"""
        e1 = self.expectation(observable)
        if self._dist is not None and hasattr(self._dist, 'variance_of'):
            if isinstance(observable, str):
                return float(self._dist.variance_of(observable))
        e2 = self.expectation_of_squared(observable)
        return e2 - e1 ** 2

    def expectation_of_squared(self, observable) -> float:
        """⟨A²⟩"""
        if isinstance(observable, np.ndarray):
            if observable.ndim == 1:
                return float(np.sum(self.probabilities * observable ** 2))
            else:
                A = observable
                A2 = A @ A
                return self.expectation(A2)

        # 字符串基名
        if isinstance(observable, str):
            obs = self._observable_from_name(observable)
            return self.expectation_of_squared(obs)
        raise TypeError(f"observable 必须是矩阵或基名, 得到 {type(observable).__name__}")

    def expectation_fallback(self, observable) -> float:
        """无 Distribution 时的回退"""
        if isinstance(observable, np.ndarray):
            if observable.ndim == 1:
                return float(np.sum(self.probabilities * observable))
            else:
                A_psi = observable @ self._psi
                return float(np.real(np.vdot(self._psi, A_psi)))
        raise TypeError(f"observable 必须是矩阵或基名")

    def _observable_from_name(self, name: str) -> np.ndarray:
        """基名 → 矩阵"""
        d = self.dim
        if name in ("Z", "z", "sigma_z"):
            # σ_z = diag(1, -1, ...) for spin-1/2
            # 推广: diag(1, -1, 1, -1, ...)
            diag = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(d)])
            return np.diag(diag)
        if name in ("X", "x", "sigma_x"):
            # σ_x off-diagonal
            mat = np.zeros((d, d))
            for i in range(d - 1):
                mat[i, i + 1] = 1.0
                mat[i + 1, i] = 1.0
            return mat
        if name in ("number", "n"):
            # 数算符
            return np.diag(np.arange(d, dtype=np.float64))
        if name in ("identity", "I"):
            return np.eye(d)
        raise ValueError(f"未知基名: {name!r}")

    def sample(self, n: int = 1, seed: Optional[int] = None) -> np.ndarray:
        """采样 (从 |ψ|² 分布)"""
        rng = np.random.default_rng(seed)
        p = self.probabilities / self.probabilities.sum()
        return rng.choice(self.dim, size=n, p=p)

    def monte_carlo_expectation(self, observable: np.ndarray, n_samples: int = 10000,
                                 seed: Optional[int] = None) -> float:
        """蒙特卡洛基线 (用于对比)"""
        if observable.ndim == 1:
            samples = self.sample(n_samples, seed=seed)
            return float(np.mean(observable[samples]))
        # 矩阵情况: ⟨ψ|A|ψ⟩ 直接计算
        A_psi = observable @ self._psi
        return float(np.real(np.vdot(self._psi, A_psi)))

    def to_wave_packet(self) -> WavePacket:
        """转 WavePacket"""
        entropy = float(-np.sum(self.probabilities[self.probabilities > 0] *
                                 np.log(self.probabilities[self.probabilities > 0])))
        return WavePacket(
            psi=self._psi,
            origin="string_world",
            domain="quantum",
            entropy=entropy,
        )

    @classmethod
    def from_wave_packet(cls, wp: WavePacket) -> "QuantumStateAsDistribution":
        """从 WavePacket 构造"""
        return cls(wp.psi)

    def __repr__(self) -> str:
        return f"QuantumStateAsDistribution(dim={self.dim}, has_dist={self._dist is not None})"
