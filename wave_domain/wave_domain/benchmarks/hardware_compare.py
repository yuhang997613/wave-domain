"""
hardware_compare.py — TPU / FPGA / ASIC 硬件估算

⚠️ 本模块提供的是基于公开硬件参数与简单性能模型的 ESTIMATE，
   并非真实硬件运行结果。供 WaveDomain 跨平台决策参考。

工作负载规范 WorkloadSpec (WAVEDOMAIN-QIS):
    复数矩阵乘 C(N×N) = A(N×N) · B(N×N)
    ＋ 一阶 Kuramoto 相位同步
    ＋ 振幅/相位更新 (memory bound)

硬件模型:
- TPUEstimate:  脉动阵列 (MXU) + HBM 带宽
- FPGASim:      LUT/BRAM/DSP 资源 → cycles
- ASICEstimate: 固定频率 + 并行单元数 (1 GHz, 1024 MAC units)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


# ───────── 工作负载规范 ─────────
@dataclass
class WorkloadSpec:
    """WAVEDOMAIN-QIS 工作负载规范"""
    name: str = "WAVEDOMAIN-QIS"
    problem_size: int = 256           # N (方阵维度)
    batch: int = 1
    flops_per_step: int = 0           # 估算
    memory_per_step: int = 0          # 估算 (bytes)
    description: str = "Complex matmul + Kuramoto sync + amplitude/phase update"

    def compute(self) -> "WorkloadSpec":
        """依据 problem_size 估算 flops 与 memory"""
        N = self.problem_size
        # 复数矩阵乘 = 8·N³ (4 实数矩阵乘 + 减/加)
        matmul_flops = 8 * (N ** 3) * max(self.batch, 1)
        # Kuramoto: O(N²)
        sync_flops = 2 * (N ** 2) * max(self.batch, 1)
        self.flops_per_step = matmul_flops + sync_flops
        # 4 个实数矩阵 (A_real, A_imag, B_real, B_imag) ＋ 输出 ＋ 振幅/相位
        n_floats = 4 * (N * N) + 2 * (N * N) + 2 * (N * N)
        self.memory_per_step = n_floats * 4  # float32
        return self


# ───────── TPU 估算 ─────────
@dataclass
class TPUConfig:
    """典型 TPU 参数"""
    name: str = "TPU-v4-like"
    mxu_size: int = 128                # 128×128 MXU
    mxu_count: int = 4                 # 4 个 MXU / chip
    mxu_frequency_ghz: float = 1.05
    hbm_bandwidth_gbs: float = 1200.0  # GB/s
    hbm_capacity_gb: float = 32.0
    power_w: float = 170.0


class TPUEstimate:
    """基于 MXU + HBM 的 TPU 性能估算"""

    def __init__(self, config: Optional[TPUConfig] = None) -> None:
        self.config = config or TPUConfig()

    def estimate(self, spec: WorkloadSpec) -> Dict[str, Any]:
        spec.compute()
        cfg = self.config
        # 每次 MXU 周期可执行 2·mxu_size³ MAC = 2·m³ FLOP
        m = cfg.mxu_size
        flops_per_cycle = 2 * (m ** 3) * cfg.mxu_count  # BF16
        # 复杂矩阵乘需要 4 个实数矩阵乘 + 减/加 → 4× 实数工作
        # 简化：直接用 FLOPs / 峰值 FLOPS
        peak_flops = flops_per_cycle * cfg.mxu_frequency_ghz * 1e9
        # 假设 BF16 算力 50% 可用
        effective_flops = peak_flops * 0.5
        compute_time = spec.flops_per_step / max(effective_flops, 1.0)

        # 内存瓶颈
        mem_time = spec.memory_per_step / (cfg.hbm_bandwidth_gbs * 1e9)

        # 取较大者
        latency = max(compute_time, mem_time)
        throughput = spec.flops_per_step / max(latency, 1e-12)
        perf_per_w = throughput / cfg.power_w

        return {
            "hardware": "TPU",
            "config": cfg.name,
            "peak_flops": peak_flops,
            "effective_flops": effective_flops,
            "compute_time_s": compute_time,
            "memory_time_s": mem_time,
            "latency_s": latency,
            "throughput_flops": throughput,
            "power_w": cfg.power_w,
            "perf_per_w": perf_per_w,
            "hbm_bandwidth_gbs": cfg.hbm_bandwidth_gbs,
            "compute_bound": compute_time > mem_time,
        }


# ───────── FPGA 仿真 ─────────
@dataclass
class FPGAConfig:
    """典型 FPGA 资源 (Versal / Stratix-10 级别)"""
    name: str = "FPGA-Versal-like"
    luts: int = 1_000_000
    dsps: int = 3_000
    bram_mb: float = 100.0
    frequency_mhz: float = 300.0
    power_w: float = 75.0
    macs_per_cycle: int = 3_000      # 与 DSP 数量对齐


class FPGASim:
    """FPGA 资源 → cycles 仿真"""

    def __init__(self, config: Optional[FPGAConfig] = None) -> None:
        self.config = config or FPGAConfig()

    def estimate(self, spec: WorkloadSpec) -> Dict[str, Any]:
        spec.compute()
        cfg = self.config
        N = spec.problem_size

        # 复数矩阵乘: 4 个实数矩阵乘 + 减/加
        # 简化：8·N³ FLOP
        # FPGA MAC/DSP 资源约束
        macs = cfg.macs_per_cycle
        # 块状脉动阵列：tile 维度 = sqrt(macs)
        tile = max(1, int(math.isqrt(macs)))

        # N×N @ N×N 拆分到 tile 上，每个 tile 完成 (N/tile)² 块
        # 每次 tile 内部需要 tile³ FLOP 完成 tile×tile 矩阵乘
        if N <= tile:
            cycles_compute = (8 * (N ** 3)) // max(macs, 1)
        else:
            blocks = (N // tile) ** 2
            cycles_compute = blocks * (8 * (tile ** 3)) // max(macs, 1)

        # 内存加载/存储：粗略用 BRAM 容量与带宽
        # 假设 1 个 256-bit 内存端口 @ 频率 / 2
        mem_bus_bytes_per_cycle = 32
        mem_cycles = spec.memory_per_step // mem_bus_bytes_per_cycle
        cycles_total = cycles_compute + mem_cycles
        latency = cycles_total / (cfg.frequency_mhz * 1e6)
        throughput = spec.flops_per_step / max(latency, 1e-12)
        perf_per_w = throughput / cfg.power_w

        return {
            "hardware": "FPGA",
            "config": cfg.name,
            "luts": cfg.luts,
            "dsps": cfg.dsps,
            "bram_mb": cfg.bram_mb,
            "frequency_mhz": cfg.frequency_mhz,
            "macs_per_cycle": macs,
            "tile_size": tile,
            "cycles_compute": cycles_compute,
            "cycles_memory": mem_cycles,
            "cycles_total": cycles_total,
            "latency_s": latency,
            "throughput_flops": throughput,
            "power_w": cfg.power_w,
            "perf_per_w": perf_per_w,
        }


# ───────── ASIC 估算 ─────────
@dataclass
class ASICConfig:
    """定制 ASIC (WeaveSummer-like)"""
    name: str = "ASIC-WeaveSummer"
    parallel_units: int = 1024        # 1024 MAC units
    frequency_ghz: float = 1.0
    on_chip_memory_mb: float = 64.0
    off_chip_bandwidth_gbs: float = 500.0
    power_w: float = 60.0


class ASICEstimate:
    """定制 ASIC 性能估算"""

    def __init__(self, config: Optional[ASICConfig] = None) -> None:
        self.config = config or ASICConfig()

    def estimate(self, spec: WorkloadSpec) -> Dict[str, Any]:
        spec.compute()
        cfg = self.config
        # peak FLOPs = units · freq · 2 (mul+add)
        peak_flops = cfg.parallel_units * cfg.frequency_ghz * 1e9 * 2
        # 复杂矩阵乘需 4× 实数 → 25% 利用率
        effective_flops = peak_flops * 0.25
        compute_time = spec.flops_per_step / max(effective_flops, 1.0)

        mem_time = spec.memory_per_step / (cfg.off_chip_bandwidth_gbs * 1e9)
        latency = max(compute_time, mem_time)
        throughput = spec.flops_per_step / max(latency, 1e-12)
        perf_per_w = throughput / cfg.power_w

        return {
            "hardware": "ASIC",
            "config": cfg.name,
            "parallel_units": cfg.parallel_units,
            "frequency_ghz": cfg.frequency_ghz,
            "peak_flops": peak_flops,
            "effective_flops": effective_flops,
            "compute_time_s": compute_time,
            "memory_time_s": mem_time,
            "latency_s": latency,
            "throughput_flops": throughput,
            "power_w": cfg.power_w,
            "perf_per_w": perf_per_w,
            "on_chip_memory_mb": cfg.on_chip_memory_mb,
            "compute_bound": compute_time > mem_time,
        }


# ───────── 综合对比 ─────────
class HardwareComparison:
    """汇总 TPU / FPGA / ASIC 估算结果并生成对比表"""

    def __init__(
        self,
        spec: Optional[WorkloadSpec] = None,
        tpu: Optional[TPUEstimate] = None,
        fpga: Optional[FPGASim] = None,
        asic: Optional[ASICEstimate] = None,
    ) -> None:
        self.spec = (spec or WorkloadSpec()).compute()
        self.tpu = tpu or TPUEstimate()
        self.fpga = fpga or FPGASim()
        self.asic = asic or ASICEstimate()

    def run(self) -> Dict[str, Dict[str, Any]]:
        return {
            "TPU": self.tpu.estimate(self.spec),
            "FPGA": self.fpga.estimate(self.spec),
            "ASIC": self.asic.estimate(self.spec),
        }

    @staticmethod
    def to_table(results: Dict[str, Dict[str, Any]]) -> str:
        """生成 Markdown 表格"""
        header = (
            "| Hardware | Latency (ms) | Throughput (GFLOPS) | Power (W) | Perf/W (GFLOPS/W) | Bound |\n"
            "|----------|-------------:|--------------------:|----------:|------------------:|-------|\n"
        )
        rows = []
        for name, r in results.items():
            lat_ms = r["latency_s"] * 1000
            tflops = r["throughput_flops"] / 1e9
            perf_w = r["perf_per_w"] / 1e9
            bound = r.get("compute_bound", None)
            bound_s = "compute" if bound is True else ("memory" if bound is False else "—")
            rows.append(
                f"| {name} | {lat_ms:.3f} | {tflops:.2f} | {r['power_w']:.1f} | {perf_w:.2f} | {bound_s} |"
            )
        return header + "\n".join(rows) + "\n"

    def report(self) -> str:
        results = self.run()
        table = self.to_table(results)
        return f"# Workload: {self.spec.name} (N={self.spec.problem_size})\n\n" + table
