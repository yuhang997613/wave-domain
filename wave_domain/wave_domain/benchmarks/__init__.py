"""
wave_domain.benchmarks — 性能基准测试与对比

提供:
- baselines:        PyTorch / TensorFlow / JAX 等基线实现
- cuda_validator:   CUDA/GPU 可用性检测与对比
- hardware_compare: TPU / FPGA / ASIC 硬件估计
- comparison_report: 统一报告生成器 (Markdown / 图表)

所有基线在缺失相应依赖时退化为纯 numpy 实现，保证 CPU-only 环境可运行。
"""

from wave_domain.benchmarks.baselines import (
    BaselineInterface,
    PyTorchBaseline,
    TensorFlowBaseline,
    JAXBaseline,
    NumpyBaseline,
    WaveDomainBaseline,
)
from wave_domain.benchmarks.cuda_validator import (
    CudaDetector,
    GPUBenchmark,
    CPUvsGPUResult,
)
from wave_domain.benchmarks.hardware_compare import (
    WorkloadSpec,
    TPUEstimate,
    FPGASim,
    ASICEstimate,
    HardwareComparison,
)
from wave_domain.benchmarks.comparison_report import (
    BenchmarkReport,
    ChartGenerator,
)

__all__ = [
    "BaselineInterface",
    "PyTorchBaseline",
    "TensorFlowBaseline",
    "JAXBaseline",
    "NumpyBaseline",
    "WaveDomainBaseline",
    "CudaDetector",
    "GPUBenchmark",
    "CPUvsGPUResult",
    "WorkloadSpec",
    "TPUEstimate",
    "FPGASim",
    "ASICEstimate",
    "HardwareComparison",
    "BenchmarkReport",
    "ChartGenerator",
]
