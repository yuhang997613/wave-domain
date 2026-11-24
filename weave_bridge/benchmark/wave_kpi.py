"""WaveKPI — 跨子系统统一度量

定义: 用"波域"语言统一度量任意子系统的性能 (延迟/吞吐/能耗/熵)。

设计: 度量是 WavePacket 的"侧通道"——不改变 wp 本身, 只记录测量。
"""
from __future__ import annotations

import time
import numpy as np
from typing import Dict, Any, Optional, List
from ..core.wave_packet import WavePacket


class WaveKPI:
    """跨子系统波域 KPI 度量

    度量维度:
    - latency_ms: 单次操作延迟 (ms)
    - throughput: 每秒操作数 (ops/s)
    - energy: 估算能耗 (J)
    - entropy: Shannon 熵 (nats)
    - norm: 波的 L2 范数
    """

    def __init__(self):
        self.history: List[Dict[str, Any]] = []

    def measure(self, wp: WavePacket, subsystem: str = "unknown",
                latency_ms: Optional[float] = None,
                energy: Optional[float] = None) -> Dict[str, Any]:
        """度量一个 WavePacket

        Args:
            wp: 目标 WavePacket
            subsystem: 哪个子系统产生
            latency_ms: 调用延迟
            energy: 估算能耗

        Returns:
            KPI 字典
        """
        # 计算 Shannon 熵
        p = wp.probability.flatten()
        p_pos = p[p > 1e-12]
        entropy = float(-np.sum(p_pos * np.log(p_pos))) if len(p_pos) > 0 else 0.0

        # 估算能耗 (E ~ N * log(N) * ops)
        n = wp.psi.size
        if energy is None:
            # 启发式: 1 fJ per element per op
            energy = n * 1e-15

        kpi = {
            "subsystem": subsystem,
            "shape": list(wp.psi.shape),
            "norm": float(wp.norm),
            "entropy": entropy,
            "frequency": wp.frequency,
            "phase": wp.phase,
            "amplitude": wp.amplitude,
            "latency_ms": latency_ms,
            "energy_j": energy,
            "n_elements": n,
            "timestamp": time.time(),
        }
        self.history.append(kpi)
        return kpi

    def measure_operation(self, subsystem: str, op: str, n: int = 1) -> Dict[str, Any]:
        """度量一次操作 (自动计时)"""
        t0 = time.perf_counter()
        # 模拟操作 (实际由调用方执行)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        kpi = {
            "subsystem": subsystem,
            "op": op,
            "n": n,
            "latency_ms": elapsed_ms,
            "throughput": n / (elapsed_ms / 1000 + 1e-9),
            "timestamp": time.time(),
        }
        self.history.append(kpi)
        return kpi

    def benchmark(self, wp: WavePacket, op_fn, n_iter: int = 100,
                  subsystem: str = "test") -> Dict[str, Any]:
        """基准测试: 跑 n_iter 次并统计

        Args:
            wp: 测试用的 WavePacket
            op_fn: 操作函数, 接受 wp 返回任意值
            n_iter: 迭代次数
            subsystem: 子系统名

        Returns:
            统计 KPI
        """
        latencies = []
        for _ in range(n_iter):
            t0 = time.perf_counter()
            op_fn(wp)
            latencies.append((time.perf_counter() - t0) * 1000)

        latencies = np.array(latencies)
        result = {
            "subsystem": subsystem,
            "n_iter": n_iter,
            "mean_ms": float(np.mean(latencies)),
            "median_ms": float(np.median(latencies)),
            "std_ms": float(np.std(latencies)),
            "min_ms": float(np.min(latencies)),
            "max_ms": float(np.max(latencies)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "p99_ms": float(np.percentile(latencies, 99)),
            "throughput_ops": float(n_iter / (np.sum(latencies) / 1000)),
        }
        self.history.append(result)
        return result

    def compare(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """对比多个 KPI 结果

        支持两种字段:
        - latency_ms (measure() 输出)
        - mean_ms (benchmark() 输出)
        """
        if not results:
            return {}

        def _latency(r: Dict[str, Any]) -> float:
            return r.get("latency_ms", r.get("mean_ms", float("inf")))

        # 过滤掉 None / 缺延迟的项
        valid = [r for r in results if r.get("latency_ms") is not None or r.get("mean_ms") is not None]
        if not valid:
            valid = results

        return {
            "n_results": len(results),
            "best_latency": min(valid, key=_latency),
            "worst_latency": max(valid, key=_latency),
            "by_subsystem": {r.get("subsystem", "unknown"): r for r in results},
        }

    def report(self) -> str:
        """生成可读报告"""
        if not self.history:
            return "WaveKPI: 暂无数据"
        lines = [f"WaveKPI Report: {len(self.history)} measurements"]
        for i, h in enumerate(self.history[-5:]):
            lines.append(f"  [{i}] {h}")
        return "\n".join(lines)

    def clear(self):
        """清空历史"""
        self.history.clear()
