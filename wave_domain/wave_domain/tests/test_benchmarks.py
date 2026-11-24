"""
test_benchmarks.py — wave_domain.benchmarks 测试

覆盖:
- test_pytorch_baseline_runs        PyTorch 基线可运行
- test_pytorch_vs_wave_domain       PyTorch vs wave_domain (信息性)
- test_tensorflow_baseline           TF 基线 (若未安装则 skip)
- test_jax_baseline                  JAX 基线 (若未安装则 skip)
- test_cuda_detection               CUDA 检测
- test_cpu_vs_gpu_workload          CPU 与 GPU 均可运行（GPU 缺失时不失败）
- test_tpu_estimate                 TPU 估算合理
- test_fpga_sim                     FPGA 仿真可运行
- test_asic_estimate                ASIC 估算可运行
- test_comparison_table             生成完整对比报告

所有测试自包含，不要求 GPU，不要求 torch 之外的深度学习框架。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

# ───────── 路径设置 ─────────
THIS_DIR = Path(__file__).resolve().parent
WAVE_DOMAIN_DIR = THIS_DIR.parent
PROJECT_ROOT = WAVE_DOMAIN_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wave_domain.benchmarks.baselines import (  # noqa: E402
    BaselineInterface,
    BaselineResult,
    JAXBaseline,
    NumpyBaseline,
    PyTorchBaseline,
    TensorFlowBaseline,
    WaveDomainBaseline,
    list_available_baselines,
    make_baseline,
    run_all_baselines,
    _HAS_JAX,
    _HAS_TF,
    _HAS_TORCH,
)
from wave_domain.benchmarks.cuda_validator import (  # noqa: E402
    CPUvsGPUResult,
    CudaDetector,
    GPUBenchmark,
    run_cpu_vs_gpu,
)
from wave_domain.benchmarks.hardware_compare import (  # noqa: E402
    ASICConfig,
    ASICEstimate,
    FPGAConfig,
    FPGASim,
    HardwareComparison,
    TPUConfig,
    TPUEstimate,
    WorkloadSpec,
)
from wave_domain.benchmarks.comparison_report import (  # noqa: E402
    BenchmarkReport,
    ChartGenerator,
)


# ───────── Baseline ─────────
class TestBaselines:
    def test_numpy_baseline_runs(self) -> None:
        baseline = NumpyBaseline()
        result = baseline.benchmark(problem_size=64, steps=2)
        assert isinstance(result, BaselineResult)
        assert result.backend == "numpy"
        assert result.steps == 2
        assert result.total_time > 0

    def test_pytorch_baseline_runs(self) -> None:
        if not _HAS_TORCH:
            pytest.skip("PyTorch not installed")
        baseline = PyTorchBaseline()
        result = baseline.benchmark(problem_size=64, steps=2)
        assert result.backend == "pytorch"
        assert result.total_time > 0
        assert result.step_time > 0

    def test_pytorch_vs_wave_domain(self) -> None:
        """信息性对比：仅记录不强制"""
        if not _HAS_TORCH:
            pytest.skip("PyTorch not installed")
        torch_r = PyTorchBaseline().benchmark(problem_size=64, steps=2)
        wave_r = WaveDomainBaseline().benchmark(problem_size=64, steps=2)
        # wave_domain 应当能跑通，时间 > 0
        assert wave_r.total_time > 0
        # 至少 1 个 backend 跑通
        assert {torch_r.backend, wave_r.backend} == {"pytorch", "wave_domain"}

    def test_tensorflow_baseline(self) -> None:
        if not _HAS_TF:
            pytest.skip("TensorFlow not installed")
        baseline = TensorFlowBaseline()
        result = baseline.benchmark(problem_size=64, steps=2)
        assert result.backend == "tensorflow"
        assert result.total_time > 0

    def test_jax_baseline(self) -> None:
        if not _HAS_JAX:
            pytest.skip("JAX not installed")
        baseline = JAXBaseline()
        result = baseline.benchmark(problem_size=64, steps=2)
        assert result.backend == "jax"
        assert result.total_time > 0

    def test_wave_domain_baseline_runs(self) -> None:
        baseline = WaveDomainBaseline()
        result = baseline.benchmark(problem_size=32, steps=2)
        assert result.backend == "wave_domain"
        assert result.total_time > 0

    def test_run_all_baselines(self) -> None:
        results = run_all_baselines(problem_size=32, steps=2)
        # 至少有 numpy + wave_domain
        assert "numpy" in results
        assert "wave_domain" in results
        for name, r in results.items():
            assert r.total_time > 0

    def test_make_baseline_dispatch(self) -> None:
        b = make_baseline("numpy")
        assert isinstance(b, NumpyBaseline)
        if _HAS_TORCH:
            assert isinstance(make_baseline("pytorch"), PyTorchBaseline)


# ───────── CUDA ─────────
class TestCuda:
    def test_cuda_detection(self) -> None:
        info = CudaDetector().detect()
        # 字段必存在
        assert isinstance(info.torch_cuda_available, bool)
        assert isinstance(info.nvidia_smi_available, bool)
        assert isinstance(info.cupy_available, bool)
        assert isinstance(info.overall_available, bool)
        # summary 应能生成
        s = info.summary()
        assert "torch.cuda.is_available()" in s

    def test_cpu_vs_gpu_workload(self) -> None:
        """CPU 必定跑通；GPU 不可用时不失败"""
        result = run_cpu_vs_gpu(problem_size=64, steps=2)
        assert isinstance(result, CPUvsGPUResult)
        assert result.cpu_time > 0
        # GPU 不可用时 gpu_time 是 None
        if result.gpu_time is not None:
            assert result.gpu_time > 0
            assert result.speedup is not None
            assert result.speedup > 0
        else:
            assert result.speedup is None
        # 报告生成
        text = result.report()
        assert "CPU vs GPU" in text

    def test_gpu_benchmark_construct(self) -> None:
        bench = GPUBenchmark()
        assert bench.info is not None


# ───────── Hardware Compare ─────────
class TestHardware:
    def test_tpu_estimate(self) -> None:
        spec = WorkloadSpec(problem_size=128).compute()
        tpu = TPUEstimate()
        out = tpu.estimate(spec)
        assert out["hardware"] == "TPU"
        assert out["latency_s"] > 0
        assert out["throughput_flops"] > 0
        assert out["power_w"] > 0
        assert out["perf_per_w"] > 0
        # 合理范围：perf_per_w 通常 < 1e13 GFLOPS/W 这种荒唐值
        assert out["perf_per_w"] < 1e16

    def test_fpga_sim(self) -> None:
        spec = WorkloadSpec(problem_size=128).compute()
        fpga = FPGASim(FPGAConfig())
        out = fpga.estimate(spec)
        assert out["hardware"] == "FPGA"
        assert out["latency_s"] > 0
        assert out["cycles_total"] > 0
        assert out["throughput_flops"] > 0
        assert out["perf_per_w"] > 0

    def test_asic_estimate(self) -> None:
        spec = WorkloadSpec(problem_size=128).compute()
        asic = ASICEstimate(ASICConfig())
        out = asic.estimate(spec)
        assert out["hardware"] == "ASIC"
        assert out["latency_s"] > 0
        assert out["throughput_flops"] > 0
        assert out["perf_per_w"] > 0

    def test_hardware_comparison_table(self) -> None:
        cmp = HardwareComparison(spec=WorkloadSpec(problem_size=128))
        results = cmp.run()
        assert set(results.keys()) == {"TPU", "FPGA", "ASIC"}
        table = HardwareComparison.to_table(results)
        assert "TPU" in table
        assert "FPGA" in table
        assert "ASIC" in table
        assert "GFLOPS" in table

    def test_workload_spec_compute(self) -> None:
        spec = WorkloadSpec(problem_size=64).compute()
        assert spec.flops_per_step > 0
        assert spec.memory_per_step > 0


# ───────── Comparison Report ─────────
class TestComparisonReport:
    def _make_report(self) -> BenchmarkReport:
        report = BenchmarkReport(title="Test Report")
        # 1) baseline
        for name in ("numpy", "pytorch", "wave_domain"):
            try:
                b = make_baseline(name)
                report.add_baseline_result(b.benchmark(problem_size=32, steps=2))
            except Exception:
                continue
        # 2) cpu vs gpu
        report.add_gpu_result(run_cpu_vs_gpu(problem_size=32, steps=2))
        # 3) hardware
        cmp = HardwareComparison(spec=WorkloadSpec(problem_size=64))
        for hw_name, hw_dict in cmp.run().items():
            report.add_hardware_result(hw_name, hw_dict)
        return report

    def test_comparison_table(self) -> None:
        report = self._make_report()
        table = report.generate_table()
        assert "name" in table
        assert "numpy" in table or "pytorch" in table

    def test_full_report(self) -> None:
        report = self._make_report()
        text = report.generate_full_report()
        assert "# Test Report" in text
        assert "Baseline Frameworks" in text
        assert "CPU vs GPU" in text
        assert "Hardware Comparison" in text
        # 应有 ASCII 柱状图
        assert "Speedup" in text

    def test_export_to_file(self, tmp_path) -> None:
        report = self._make_report()
        out_path = tmp_path / "report.md"
        report.export_to_file(str(out_path))
        assert out_path.exists()
        content = out_path.read_text(encoding="utf-8")
        assert "# Test Report" in content

    def test_export_default(self) -> None:
        report = self._make_report()
        base = str(WAVE_DOMAIN_DIR / "benchmarks")
        # 确保目录存在
        os.makedirs(base, exist_ok=True)
        md_path, js_path = report.export_default(base)
        assert os.path.exists(md_path), md_path
        assert os.path.exists(js_path), js_path

    def test_chart_bar(self) -> None:
        text = ChartGenerator.bar(["a", "b"], [1.0, 2.5], title="t")
        assert "t" in text
        assert "a" in text and "b" in text

    def test_chart_line(self) -> None:
        text = ChartGenerator.line(
            [32, 64, 128],
            {"a": [0.1, 0.4, 1.6], "b": [0.2, 0.5, 1.8]},
        )
        assert "Line" in text
        assert "legend" in text

    def test_chart_radar(self) -> None:
        text = ChartGenerator.radar(
            axes=["T", "P"],
            series={"x": [0.5, 0.8], "y": [0.7, 0.3]},
        )
        assert "svg" in text
        assert "polygon" in text


# ───────── 入口 ─────────
if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
