"""WavePacket — 跨子系统的统一波表示

定义: 一个跨子系统的"波"对象。
所有子系统都使用这个对象作为输入/输出。

字段:
- psi: 复数波函数 (N 维复张量)
- origin: 哪个子系统产生
- domain: 波的物理域
- frequency, phase, amplitude: 物理量
- entropy: Shannon 熵
- timestamp: 连续时间戳
- encoders, decoders: 编/解码钩子
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Dict, Callable, Optional, Any
import json
import math


@dataclass
class WavePacket:
    """跨子系统的统一波表示。

    设计原则:
    1. 不可变: 关键字段 (psi, origin, domain) 在创建后不应被修改
    2. 可序列化: 支持 JSON / bytes 双向
    3. 可计算: 提供 norm/entropy/inner_product 等基本算子
    4. 可追溯: 保留 origin 和 domain 字段
    """

    # 核心: 复数波函数
    psi: np.ndarray

    # 上下文
    origin: str = "unknown"      # 哪个子系统产生
    domain: str = "generic"      # 物理域

    # 物理量
    frequency: float = 0.0       # ω
    phase: float = 0.0           # θ
    amplitude: float = 1.0       # A
    entropy: float = 0.0         # S

    # 时间
    timestamp: float = 0.0       # t (秒)

    # 元数据
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """确保 psi 是复数张量"""
        if not isinstance(self.psi, np.ndarray):
            self.psi = np.asarray(self.psi, dtype=np.complex128)
        elif self.psi.dtype not in (np.complex64, np.complex128):
            # 如果是实数，转换为复数
            self.psi = self.psi.astype(np.complex128)

    @property
    def norm(self) -> float:
        """L2 范数"""
        return float(np.linalg.norm(self.psi))

    @property
    def probability(self) -> np.ndarray:
        """Born 规则: P = |ψ|²"""
        return np.abs(self.psi) ** 2

    @property
    def is_normalized(self) -> bool:
        """是否归一化 (||ψ|| = 1)"""
        return abs(self.norm - 1.0) < 1e-9

    def normalize(self) -> "WavePacket":
        """返回归一化副本"""
        n = self.norm
        if n == 0:
            return self
        return WavePacket(
            psi=self.psi / n,
            origin=self.origin,
            domain=self.domain,
            frequency=self.frequency,
            phase=self.phase,
            amplitude=self.amplitude,
            entropy=self.entropy,
            timestamp=self.timestamp,
            metadata=dict(self.metadata),
        )

    def inner_product(self, other: "WavePacket") -> complex:
        """⟨self|other⟩ — 支持不同尺寸, 用零填充"""
        a = self.psi.flatten()
        b = other.psi.flatten()
        n = max(len(a), len(b))
        if len(a) < n:
            a = np.concatenate([a, np.zeros(n - len(a), dtype=np.complex128)])
        if len(b) < n:
            b = np.concatenate([b, np.zeros(n - len(b), dtype=np.complex128)])
        return complex(np.vdot(a, b))

    def fidelity(self, other: "WavePacket") -> float:
        """F = |⟨self|other⟩|²"""
        return float(abs(self.inner_product(other)) ** 2)

    def compute_entropy(self) -> float:
        """Shannon 熵: S = -Σ p_i log p_i"""
        p = self.probability.flatten()
        p = p[p > 1e-12]
        if len(p) == 0:
            return 0.0
        return float(-np.sum(p * np.log(p)))

    def to_dict(self) -> Dict[str, Any]:
        """序列化为字典 (psi 转 list)"""
        return {
            "psi": _psi_to_jsonable(self.psi),
            "origin": self.origin,
            "domain": self.domain,
            "frequency": self.frequency,
            "phase": self.phase,
            "amplitude": self.amplitude,
            "entropy": self.entropy,
            "timestamp": self.timestamp,
            "metadata": _jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WavePacket":
        """从字典反序列化"""
        psi_data = d["psi"]
        if isinstance(psi_data, list) and len(psi_data) > 0 and isinstance(psi_data[0], dict):
            # JSON 格式: list of {re, im}
            psi = np.array([complex(x.get("re", 0), x.get("im", 0))
                            for x in psi_data], dtype=np.complex128)
        else:
            psi = np.array(psi_data, dtype=np.complex128)
        return cls(
            psi=psi,
            origin=d.get("origin", "unknown"),
            domain=d.get("domain", "generic"),
            frequency=d.get("frequency", 0.0),
            phase=d.get("phase", 0.0),
            amplitude=d.get("amplitude", 1.0),
            entropy=d.get("entropy", 0.0),
            timestamp=d.get("timestamp", 0.0),
            metadata=d.get("metadata", {}),
        )

    def to_json(self) -> str:
        """JSON 字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "WavePacket":
        """从 JSON 字符串反序列化"""
        return cls.from_dict(json.loads(s))

    def __repr__(self) -> str:
        return (
            f"WavePacket(origin={self.origin!r}, domain={self.domain!r}, "
            f"shape={self.psi.shape}, norm={self.norm:.4f}, "
            f"freq={self.frequency:.3f}, phase={self.phase:.3f})"
        )


def _jsonable(obj: Any) -> Any:
    """递归转换为 JSON 可序列化类型"""
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.complexfloating,)):
        return {"re": float(obj.real), "im": float(obj.imag)}
    return obj


def _psi_to_jsonable(psi: np.ndarray) -> list:
    """psi → JSON 友好格式 (复数 → {re, im})"""
    flat = psi.flatten()
    return [{"re": float(z.real), "im": float(z.imag)} for z in flat]
