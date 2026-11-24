"""
baselines.py — WaveDomain 性能对比基线框架

为不同深度学习框架提供等价的 wave_domain 操作实现:
- NumpyBaseline:        纯 numpy 参考实现（必定可用）
- PyTorchBaseline:      PyTorch 复数张量实现
- TensorFlowBaseline:   TF 复数张量实现 (可选)
- JAXBaseline:          JAX 复数张量实现 (可选)
- WaveDomainBaseline:   wave_domain 自身的 ComplexWaveTensor 实现

所有基线实现统一接口 `BaselineInterface`:
    - setup(problem_size): 准备张量、初始化工作空间
    - run(steps):           执行若干步基准操作
    - teardown():           释放资源

返回的 `BaselineResult` 包含:
    - init_time / step_time / throughput / memory
    - backend / problem_size / steps

工作负载:
    模拟 wave_domain 中的核心运算:
    1) 复数矩阵乘法 (A·exp(iφ) @ B·exp(iψ))
    2) 批量前向传播 (batch matmul + 激活)
    3) allgather 风格的相位同步 (跨设备聚合)
"""

from __future__ import annotations

import abc
import math
import os
import time
import tracemalloc
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

import numpy as np

# ───────── 可选依赖 ─────────
try:
    import torch  # type: ignore
    _HAS_TORCH = True
except Exception:
    torch = None  # type: ignore
    _HAS_TORCH = False

try:
    import tensorflow as tf  # type: ignore
    _HAS_TF = True
except Exception:
    tf = None  # type: ignore
    _HAS_TF = False

try:
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore
    _HAS_JAX = True
except Exception:
    jax = None  # type: ignore
    jnp = None  # type: ignore
    _HAS_JAX = False

# 固定随机种子，保证可重复
DEFAULT_SEED = 20260615


@dataclass
class BaselineResult:
    """单次基准执行结果"""
    backend: str
    problem_size: int
    steps: int
    init_time: float           # 秒
    step_time: float           # 秒（平均每步）
    total_time: float          # 秒
    memory_bytes: int          # 估算内存占用
    throughput: float          # 元素/秒
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BaselineInterface(abc.ABC):
    """
    统一基线接口
    - backend: 框架名（PyTorch / TF / JAX / numpy / wave_domain）
    - available: 当前环境是否可运行
    """

    backend: str = "abstract"
    available: bool = True

    @abc.abstractmethod
    def setup(self, problem_size: int, seed: int = DEFAULT_SEED) -> None: ...

    @abc.abstractmethod
    def run(self, steps: int) -> None: ...

    @abc.abstractmethod
    def teardown(self) -> None: ...

    # ───── 复数域等价操作（子类按各自后端实现） ─────
    @abc.abstractmethod
    def complex_matmul(self) -> Any: ...

    @abc.abstractmethod
    def batched_forward(self) -> Any: ...

    @abc.abstractmethod
    def allgather_phase(self) -> Any: ...

    # ───── 默认流程 ─────
    def benchmark(
        self,
        problem_size: int = 256,
        steps: int = 5,
        seed: int = DEFAULT_SEED,
    ) -> BaselineResult:
        tracemalloc.start()
        t0 = time.perf_counter()
        self.setup(problem_size, seed)
        t1 = time.perf_counter()
        for _ in range(steps):
            self.run(steps=1)
        t2 = time.perf_counter()
        self.teardown()
        t3 = time.perf_counter()

        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        step_time = (t2 - t1) / max(steps, 1)
        total_time = (t2 - t1) + (t3 - t2)
        throughput = (problem_size * problem_size * steps) / max(total_time, 1e-9)

        return BaselineResult(
            backend=self.backend,
            problem_size=problem_size,
            steps=steps,
            init_time=t1 - t0,
            step_time=step_time,
            total_time=total_time,
            memory_bytes=peak,
            throughput=throughput,
            extras={"tracemalloc_peak": peak, "teardown_time": t3 - t2},
        )


# ───────── numpy 参考实现 ─────────
class NumpyBaseline(BaselineInterface):
    """纯 numpy 复数张量基线。保证可运行。"""

    backend = "numpy"
    available = True

    def __init__(self) -> None:
        self.A: Optional[np.ndarray] = None
        self.B: Optional[np.ndarray] = None
        self.batch: Optional[np.ndarray] = None
        self._buffers: List[np.ndarray] = []

    def setup(self, problem_size: int, seed: int = DEFAULT_SEED) -> None:
        rng = np.random.default_rng(seed)
        # A·exp(iφ)
        self.A = (rng.standard_normal((problem_size, problem_size))
                  + 1j * rng.standard_normal((problem_size, problem_size))).astype(np.complex64)
        self.B = (rng.standard_normal((problem_size, problem_size))
                  + 1j * rng.standard_normal((problem_size, problem_size))).astype(np.complex64)
        self.batch = (rng.standard_normal((8, problem_size, problem_size))
                      + 1j * rng.standard_normal((8, problem_size, problem_size))).astype(np.complex64)

    def run(self, steps: int) -> None:
        # 调用各操作，记录最后一次的输出
        for _ in range(steps):
            self._last = self.complex_matmul()
            self._last_b = self.batched_forward()
            self._last_g = self.allgather_phase()

    def teardown(self) -> None:
        self.A = None
        self.B = None
        self.batch = None
        self._buffers.clear()

    def complex_matmul(self):
        assert self.A is not None and self.B is not None
        return self.A @ self.B

    def batched_forward(self):
        assert self.batch is not None
        # 复数线性 + tanh
        out = np.tanh(np.matmul(self.batch, self.A).real)
        return out

    def allgather_phase(self):
        # 模拟 allgather：跨 4 个分片的相位聚合
        rng = np.random.default_rng(0)
        n = self.A.shape[0]
        shards = [rng.standard_normal(n) + 1j * rng.standard_normal(n) for _ in range(4)]
        return np.concatenate(shards, axis=0)


# ───────── PyTorch 基线 ─────────
class PyTorchBaseline(BaselineInterface):
    backend = "pytorch"
    available = _HAS_TORCH

    def __init__(self, device: str = "cpu") -> None:
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch not available")
        self.device = torch.device(device)
        self.A = None
        self.B = None
        self.batch = None
        self._outputs: List[Any] = []

    def setup(self, problem_size: int, seed: int = DEFAULT_SEED) -> None:
        g = torch.Generator(device="cpu").manual_seed(seed)
        # 直接以 float 形式构造 A_real/A_imag，组合复数
        A_real = torch.randn(problem_size, problem_size, generator=g, dtype=torch.float32)
        A_imag = torch.randn(problem_size, problem_size, generator=g, dtype=torch.float32)
        B_real = torch.randn(problem_size, problem_size, generator=g, dtype=torch.float32)
        B_imag = torch.randn(problem_size, problem_size, generator=g, dtype=torch.float32)
        self.A = torch.complex(A_real, A_imag).to(self.device)
        self.B = torch.complex(B_real, B_imag).to(self.device)
        b_r = torch.randn(8, problem_size, problem_size, generator=g, dtype=torch.float32)
        b_i = torch.randn(8, problem_size, problem_size, generator=g, dtype=torch.float32)
        self.batch = torch.complex(b_r, b_i).to(self.device)

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self._outputs = [self.complex_matmul(), self.batched_forward(), self.allgather_phase()]

    def teardown(self) -> None:
        self.A = None
        self.B = None
        self.batch = None
        self._outputs = []

    def complex_matmul(self):
        return torch.matmul(self.A, self.B)

    def batched_forward(self):
        # bmm + 复数 tanh 近似 (用 real 通道)
        out = torch.matmul(self.batch, self.A)
        return torch.tanh(out.real)

    def allgather_phase(self):
        # 跨 4 个分片 concat，模拟 allgather
        chunks = [self.A[: self.A.shape[0] // 4] for _ in range(4)]
        return torch.cat(chunks, dim=0)


# ───────── TensorFlow 基线 ─────────
class TensorFlowBaseline(BaselineInterface):
    backend = "tensorflow"
    available = _HAS_TF

    def __init__(self) -> None:
        if not _HAS_TF:
            raise RuntimeError("TensorFlow not available")
        self.A = None
        self.B = None
        self.batch = None

    def setup(self, problem_size: int, seed: int = DEFAULT_SEED) -> None:
        tf.random.set_seed(seed)
        n = problem_size
        Ar = tf.random.normal((n, n), dtype=tf.float32)
        Ai = tf.random.normal((n, n), dtype=tf.float32)
        Br = tf.random.normal((n, n), dtype=tf.float32)
        Bi = tf.random.normal((n, n), dtype=tf.float32)
        self.A = tf.complex(Ar, Ai)
        self.B = tf.complex(Br, Bi)
        br = tf.random.normal((8, n, n), dtype=tf.float32)
        bi = tf.random.normal((8, n, n), dtype=tf.float32)
        self.batch = tf.complex(br, bi)

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self._ = self.complex_matmul()
            self.__ = self.batched_forward()
            self.___ = self.allgather_phase()

    def teardown(self) -> None:
        self.A = None
        self.B = None
        self.batch = None

    def complex_matmul(self):
        return tf.linalg.matmul(self.A, self.B)

    def batched_forward(self):
        out = tf.linalg.matmul(self.batch, self.A)
        return tf.math.tanh(tf.math.real(out))

    def allgather_phase(self):
        n = tf.cast(tf.shape(self.A)[0], tf.int32)
        s = n // 4
        chunks = [self.A[:s] for _ in range(4)]
        return tf.concat(chunks, axis=0)


# ───────── JAX 基线 ─────────
class JAXBaseline(BaselineInterface):
    backend = "jax"
    available = _HAS_JAX

    def __init__(self) -> None:
        if not _HAS_JAX:
            raise RuntimeError("JAX not available")
        self.A = None
        self.B = None
        self.batch = None

    def setup(self, problem_size: int, seed: int = DEFAULT_SEED) -> None:
        rng = jax.random.PRNGKey(seed)
        k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(rng, 8)
        n = problem_size
        Ar = jax.random.normal(k1, (n, n), dtype=jnp.float32)
        Ai = jax.random.normal(k2, (n, n), dtype=jnp.float32)
        Br = jax.random.normal(k3, (n, n), dtype=jnp.float32)
        Bi = jax.random.normal(k4, (n, n), dtype=jnp.float32)
        self.A = Ar + 1j * Ai
        self.B = Br + 1j * Bi
        br = jax.random.normal(k5, (8, n, n), dtype=jnp.float32)
        bi = jax.random.normal(k6, (8, n, n), dtype=jnp.float32)
        self.batch = br + 1j * bi

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self._ = self.complex_matmul()
            self.__ = self.batched_forward()
            self.___ = self.allgather_phase()

    def teardown(self) -> None:
        self.A = None
        self.B = None
        self.batch = None

    def complex_matmul(self):
        return jnp.matmul(self.A, self.B)

    def batched_forward(self):
        out = jnp.matmul(self.batch, self.A)
        return jnp.tanh(out.real)

    def allgather_phase(self):
        s = self.A.shape[0] // 4
        chunks = [self.A[:s] for _ in range(4)]
        return jnp.concatenate(chunks, axis=0)


# ───────── wave_domain 自身基线 ─────────
class WaveDomainBaseline(BaselineInterface):
    """使用 wave_domain 的 ComplexWaveTensor 完成等价工作负载"""

    backend = "wave_domain"
    available = True

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.wave_A = None
        self.wave_B = None
        self.wave_batch = None

    def setup(self, problem_size: int, seed: int = DEFAULT_SEED) -> None:
        # 延迟导入以避免循环
        from wave_domain.core.wave_tensor import ComplexWaveTensor
        torch.manual_seed(seed)
        self.wave_A = ComplexWaveTensor.random((problem_size, problem_size), device=self.device)
        self.wave_B = ComplexWaveTensor.random((problem_size, problem_size), device=self.device)
        # 批次
        waves = [ComplexWaveTensor.random((problem_size, problem_size), device=self.device)
                 for _ in range(8)]
        self.wave_batch = ComplexWaveTensor.batch_stack(waves)

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self._ = self.complex_matmul()
            self.__ = self.batched_forward()
            self.___ = self.allgather_phase()

    def teardown(self) -> None:
        self.wave_A = None
        self.wave_B = None
        self.wave_batch = None

    def complex_matmul(self):
        # 用复数域等价: matmul(real) 与 imag 分别
        Ac = self.wave_A.complex_data
        Bc = self.wave_B.complex_data
        return torch.matmul(Ac, Bc)

    def batched_forward(self):
        Bc = self.wave_batch.complex_data
        Ac = self.wave_A.complex_data
        out = torch.matmul(Bc, Ac)
        return torch.tanh(out.real)

    def allgather_phase(self):
        # 拼接 4 个相位切片
        n = self.wave_A.phase.shape[0]
        s = n // 4
        chunks = [self.wave_A.phase[:s] for _ in range(4)]
        return torch.cat(chunks, dim=0)


# ───────── 便捷运行器 ─────────
def list_available_baselines() -> List[str]:
    """列出当前环境下所有可用的基线"""
    out = ["numpy", "wave_domain"]
    if _HAS_TORCH:
        out.append("pytorch")
    if _HAS_TF:
        out.append("tensorflow")
    if _HAS_JAX:
        out.append("jax")
    return out


def make_baseline(name: str) -> BaselineInterface:
    factory = {
        "numpy": NumpyBaseline,
        "pytorch": PyTorchBaseline,
        "tensorflow": TensorFlowBaseline,
        "jax": JAXBaseline,
        "wave_domain": WaveDomainBaseline,
    }
    if name not in factory:
        raise KeyError(f"Unknown baseline: {name}")
    if name not in list_available_baselines():
        raise RuntimeError(f"Baseline {name} is not available in this environment")
    return factory[name]()


def run_all_baselines(
    problem_size: int = 256,
    steps: int = 3,
) -> Dict[str, BaselineResult]:
    """
    运行当前环境下所有可用的基线，返回 {name: BaselineResult}
    """
    results: Dict[str, BaselineResult] = {}
    for name in list_available_baselines():
        baseline = make_baseline(name)
        results[name] = baseline.benchmark(problem_size=problem_size, steps=steps)
    return results
