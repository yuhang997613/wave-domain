"""
cuda_validator.py — CUDA/GPU 可用性检测与基准对比

提供:
- CudaDetector:    多路检测 torch / nvidia-smi / cupy
- GPUBenchmark:    在检测到的 GPU 设备上运行 wave_domain 风格的合成工作负载
- CPUvsGPUResult:  CPU/GPU 对比结果（加速比、效率）
- run_cpu_vs_gpu:  统一入口

工作负载 (WAVEDOMAIN-QIS):
    1) 复数平面波初始化 Ψ = A·exp(i·φ)
    2) 复数矩阵乘法 (B = Ψ @ Ψ)
    3) 振幅/相位张量更新
    4) 局部相位同步 (Kuramoto 风格)

所有操作在 CPU 上必定可运行；GPU 不可用时优雅降级。
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import time
import tracemalloc
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ───────── 可选依赖 ─────────
try:
    import torch  # type: ignore
    _HAS_TORCH = True
except Exception:
    torch = None  # type: ignore
    _HAS_TORCH = False

try:
    import cupy as cp  # type: ignore
    _HAS_CUPY = True
except Exception:
    cp = None  # type: ignore
    _HAS_CUPY = False


DEFAULT_SEED = 20260615


# ───────── 检测器 ─────────
@dataclass
class CudaInfo:
    """CUDA 检测结果"""
    torch_cuda_available: bool = False
    torch_device_count: int = 0
    torch_device_names: List[str] = field(default_factory=list)
    torch_cuda_version: Optional[str] = None
    nvidia_smi_available: bool = False
    nvidia_smi_output: Optional[str] = None
    cupy_available: bool = False
    cupy_devices: int = 0
    overall_available: bool = False
    diagnostics: List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"torch.cuda.is_available() = {self.torch_cuda_available}",
            f"torch.cuda.device_count   = {self.torch_device_count}",
            f"nvidia-smi                 = {self.nvidia_smi_available}",
            f"cupy available             = {self.cupy_available}",
            f"overall CUDA available     = {self.overall_available}",
        ]
        if self.diagnostics:
            lines.append("diagnostics:")
            for d in self.diagnostics:
                lines.append(f"  - {d}")
        return "\n".join(lines)


class CudaDetector:
    """
    多路检测 CUDA 可用性。
    判定 overall_available = 至少 torch.cuda 或 nvidia-smi 通过。
    """

    def detect(self) -> CudaInfo:
        info = CudaInfo()

        # 1) torch
        if _HAS_TORCH:
            try:
                info.torch_cuda_available = bool(torch.cuda.is_available())
                info.torch_device_count = int(torch.cuda.device_count())
                if info.torch_device_count > 0:
                    info.torch_device_names = [
                        torch.cuda.get_device_name(i)
                        for i in range(info.torch_device_count)
                    ]
                info.torch_cuda_version = torch.version.cuda
            except Exception as e:  # pragma: no cover
                info.diagnostics.append(f"torch detection error: {e}")

        # 2) nvidia-smi
        smi = shutil.which("nvidia-smi")
        if smi is not None:
            try:
                out = subprocess.run(
                    [smi, "--query-gpu=name,driver_version,memory.total,utilization.gpu",
                     "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=5
                )
                if out.returncode == 0:
                    info.nvidia_smi_available = True
                    info.nvidia_smi_output = out.stdout.strip()
            except Exception as e:
                info.diagnostics.append(f"nvidia-smi error: {e}")
        else:
            info.diagnostics.append("nvidia-smi not on PATH")

        # 3) cupy
        if _HAS_CUPY:
            try:
                info.cupy_devices = int(cp.cuda.runtime.getDeviceCount())
                info.cupy_available = info.cupy_devices > 0
            except Exception as e:
                info.diagnostics.append(f"cupy error: {e}")
        else:
            info.diagnostics.append("cupy not installed")

        info.overall_available = (
            info.torch_cuda_available
            or info.nvidia_smi_available
            or info.cupy_available
        )
        return info


# ───────── 合成工作负载 ─────────
def _wave_domain_workload(
    A_real: Any, A_imag: Any, B_real: Any, B_imag: Any,
) -> Tuple[Any, Any, Any, Any]:
    """
    等价 wave_domain 工作负载 (复数矩阵乘 + 振幅/相位更新)
    接受 numpy.ndarray / torch.Tensor / cupy.ndarray。
    """
    # Ψ_A = A_real + i*A_imag, Ψ_B = B_real + i*B_imag
    # Ψ_out = Ψ_A @ Ψ_B
    real_part = A_real @ B_real - A_imag @ B_imag
    imag_part = A_real @ B_imag + A_imag @ B_real

    # 振幅 / 相位
    amplitude = (real_part * real_part + imag_part * imag_part).sqrt() \
        if hasattr(real_part, "sqrt") else np.sqrt(real_part ** 2 + imag_part ** 2)
    if hasattr(amplitude, "atan2"):
        phase = (imag_part).atan2(real_part)
    else:
        phase = np.arctan2(imag_part, real_part)
    return real_part, imag_part, amplitude, phase


def _kuramoto_step(phase: Any, coupling: float = 0.5) -> Any:
    """一阶 Kuramoto 风格同步：phi_{t+1} = phi_t + coupling * mean(sin(other - phi))"""
    if hasattr(phase, "mean"):
        m = phase.mean()
        if hasattr(phase, "sin"):
            return phase + coupling * (m - phase)
    mean_p = float(np.mean(phase))
    return phase + coupling * (mean_p - phase)


# ───────── 基准对象 ─────────
@dataclass
class CPUvsGPUResult:
    """CPU 与 GPU 基准对比结果"""
    problem_size: int
    steps: int
    cpu_time: float
    gpu_time: Optional[float]
    speedup: Optional[float]                 # cpu_time / gpu_time, None 表示 GPU 不可用
    efficiency: Optional[float]              # speedup / theoretical_max_speedup
    cpu_memory_bytes: int
    gpu_memory_bytes: Optional[int]
    gpu_device_name: Optional[str]
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def report(self) -> str:
        if self.gpu_time is None or self.speedup is None:
            return (
                f"[CPU vs GPU] size={self.problem_size} steps={self.steps}\n"
                f"  CPU time        = {self.cpu_time*1000:.2f} ms\n"
                f"  GPU time        = N/A (CUDA not available)\n"
                f"  CPU memory      = {self.cpu_memory_bytes/1024/1024:.2f} MB\n"
            )
        return (
            f"[CPU vs GPU] size={self.problem_size} steps={self.steps}\n"
            f"  CPU time        = {self.cpu_time*1000:.2f} ms\n"
            f"  GPU time        = {self.gpu_time*1000:.2f} ms  ({self.gpu_device_name})\n"
            f"  Speedup         = {self.speedup:.2f}x\n"
            f"  Efficiency      = {(self.efficiency or 0)*100:.1f}%\n"
            f"  CPU memory      = {self.cpu_memory_bytes/1024/1024:.2f} MB\n"
            f"  GPU memory      = {(self.gpu_memory_bytes or 0)/1024/1024:.2f} MB\n"
        )


class GPUBenchmark:
    """
    加载与运行 wave_domain 风格的合成工作负载，并测量 CPU/GPU 时间与内存。
    """

    def __init__(self) -> None:
        self.detector = CudaDetector()
        self.info: CudaInfo = self.detector.detect()

    # ── 设备判定 ──
    @property
    def torch_device(self) -> Any:
        if _HAS_TORCH and self.info.torch_cuda_available:
            return torch.device("cuda:0")
        return torch.device("cpu")

    def _resolve_torch_device(self) -> Tuple[Any, Optional[str]]:
        if _HAS_TORCH and self.info.torch_cuda_available:
            return torch.device("cuda:0"), self.info.torch_device_names[0]
        return torch.device("cpu"), None

    # ── CPU 路径 ──
    def _run_cpu(self, problem_size: int, steps: int) -> Tuple[float, int]:
        tracemalloc.start()
        rng = np.random.default_rng(DEFAULT_SEED)
        A_real = rng.standard_normal((problem_size, problem_size)).astype(np.float32)
        A_imag = rng.standard_normal((problem_size, problem_size)).astype(np.float32)
        B_real = rng.standard_normal((problem_size, problem_size)).astype(np.float32)
        B_imag = rng.standard_normal((problem_size, problem_size)).astype(np.float32)

        t0 = time.perf_counter()
        for _ in range(steps):
            real, imag, amp, phase = _wave_domain_workload(A_real, A_imag, B_real, B_imag)
            phase = _kuramoto_step(phase, coupling=0.3)
        t1 = time.perf_counter()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return t1 - t0, peak

    # ── PyTorch 路径 ──
    def _run_torch(self, problem_size: int, steps: int, device: Any) -> Tuple[float, int, int]:
        assert _HAS_TORCH
        # generator 必须与目标 device 一致
        gen_device = "cuda" if device.type == "cuda" else "cpu"
        g = torch.Generator(device=gen_device).manual_seed(DEFAULT_SEED)
        A_real = torch.randn(problem_size, problem_size, generator=g, dtype=torch.float32, device=device)
        A_imag = torch.randn(problem_size, problem_size, generator=g, dtype=torch.float32, device=device)
        B_real = torch.randn(problem_size, problem_size, generator=g, dtype=torch.float32, device=device)
        B_imag = torch.randn(problem_size, problem_size, generator=g, dtype=torch.float32, device=device)

        # 预热
        _ = _wave_domain_workload(A_real, A_imag, B_real, B_imag)

        if device.type == "cuda":
            torch.cuda.synchronize()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            for _ in range(steps):
                _, _, _, phase = _wave_domain_workload(A_real, A_imag, B_real, B_imag)
                phase = _kuramoto_step(phase, coupling=0.3)
            end_event.record()
            torch.cuda.synchronize()
            elapsed = start_event.elapsed_time(end_event) / 1000.0
            mem = int(torch.cuda.max_memory_allocated(device))
        else:
            t0 = time.perf_counter()
            for _ in range(steps):
                _, _, _, phase = _wave_domain_workload(A_real, A_imag, B_real, B_imag)
                phase = _kuramoto_step(phase, coupling=0.3)
            elapsed = time.perf_counter() - t0
            mem = 0
        return elapsed, mem, A_real.element_size() * A_real.numel() * 4

    # ── 对比入口 ──
    def compare(
        self,
        problem_size: int = 256,
        steps: int = 5,
    ) -> CPUvsGPUResult:
        # CPU (numpy)
        cpu_time, cpu_mem = self._run_cpu(problem_size, steps)

        # PyTorch 路径（CPU 始终可用，GPU 仅在可用时使用）
        torch_device, device_name = self._resolve_torch_device()
        torch_time, gpu_mem_bytes, _elem_bytes = self._run_torch(
            problem_size, steps, torch_device
        )

        # 取 CPU 中较慢者作为对比基准
        cpu_baseline = max(cpu_time, torch_time if torch_device.type == "cpu" else 0.0)

        if self.info.torch_cuda_available and torch_device.type == "cuda":
            gpu_time = torch_time
            speedup = cpu_baseline / max(gpu_time, 1e-9)
            # 经验上限 = log2(N) 量级
            theoretical_max = max(1.0, math.log2(max(problem_size, 2)))
            efficiency = min(1.0, speedup / theoretical_max)
            result = CPUvsGPUResult(
                problem_size=problem_size,
                steps=steps,
                cpu_time=cpu_baseline,
                gpu_time=gpu_time,
                speedup=speedup,
                efficiency=efficiency,
                cpu_memory_bytes=cpu_mem,
                gpu_memory_bytes=gpu_mem_bytes,
                gpu_device_name=device_name,
                extras={
                    "torch_device": str(torch_device),
                    "theoretical_max_speedup": theoretical_max,
                    "cuda_info": self.info.summary(),
                },
            )
        else:
            result = CPUvsGPUResult(
                problem_size=problem_size,
                steps=steps,
                cpu_time=cpu_baseline,
                gpu_time=None,
                speedup=None,
                efficiency=None,
                cpu_memory_bytes=cpu_mem,
                gpu_memory_bytes=None,
                gpu_device_name=None,
                extras={"cuda_info": self.info.summary()},
            )
        return result


def run_cpu_vs_gpu(problem_size: int = 256, steps: int = 5) -> CPUvsGPUResult:
    """便捷函数：运行 CPU vs GPU 对比"""
    return GPUBenchmark().compare(problem_size=problem_size, steps=steps)
