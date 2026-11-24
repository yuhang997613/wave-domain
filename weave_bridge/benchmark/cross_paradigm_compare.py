"""WP-6: 跨子系统基准 — CrossSubsystemBenchmark

在多个子系统 (string_world, papercrane, weave_summer_os, agent_sync, ...) 上
跑同一 workload, 用 WaveKPI 收集度量, 生成 Markdown 对比报告。

数学基础:
- 标准 workload: embed(s, dim) → propagate(t) → fuse(wps) → synchronize(steps)
- 每个子系统跑 n_iter 次, 统计 mean/median/p99 latency
- 计算相对加速比 (以 numpy 为基准)

输出:
- 内存: CrossParadigmResult 对象
- 磁盘: wave_domain/results/cross_paradigm/{timestamp}.md
"""
from __future__ import annotations

import os
import time
import json
import math
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional, Callable
from datetime import datetime

from ..core.wave_packet import WavePacket
from .wave_kpi import WaveKPI


# ============================================================
# 标准 workload
# ============================================================
def standard_workload(dim: int = 16, n_packets: int = 4, t: float = 0.1, sync_steps: int = 20):
    """生成标准 workload 参数

    Returns:
        dict: {
            "embed_inputs": [str, ...],
            "dim": int,
            "propagate_t": float,
            "fuse_n": int,
            "sync_steps": int,
        }
    """
    return {
        "embed_inputs": [f"benchmark_{i}" for i in range(n_packets)],
        "dim": dim,
        "propagate_t": t,
        "fuse_n": n_packets,
        "sync_steps": sync_steps,
    }


# ============================================================
# 子系统 adapter: 把 workload 跑在每个子系统上
# ============================================================
class SubsystemAdapter:
    """子系统适配器基类"""

    name: str = "unknown"
    available: bool = False

    def run_workload(self, wl: Dict[str, Any]) -> Dict[str, float]:
        """跑 workload, 返回度量

        Returns:
            {phase: latency_ms}
        """
        raise NotImplementedError

    def is_available(self) -> bool:
        return self.available


class NumPyAdapter(SubsystemAdapter):
    """NumPy 参考实现 (基准)"""

    name = "numpy"
    available = True

    def run_workload(self, wl: Dict[str, Any]) -> Dict[str, float]:
        from ..core.operators import embed, propagate, fuse, synchronize
        timings = {}

        # embed
        t0 = time.perf_counter()
        wps = [embed(s, dim=wl["dim"]) for s in wl["embed_inputs"]]
        timings["embed"] = (time.perf_counter() - t0) * 1000

        # propagate
        t0 = time.perf_counter()
        wps_p = [propagate(wp, wl["propagate_t"]) for wp in wps]
        timings["propagate"] = (time.perf_counter() - t0) * 1000

        # fuse
        t0 = time.perf_counter()
        wp_f = fuse(wps_p)
        timings["fuse"] = (time.perf_counter() - t0) * 1000

        # synchronize
        t0 = time.perf_counter()
        wps_s = synchronize(wps_p, K=1.0, steps=wl["sync_steps"])
        timings["synchronize"] = (time.perf_counter() - t0) * 1000

        # total
        timings["total"] = sum(timings.values())
        return timings


class StringWorldAdapter(SubsystemAdapter):
    """string_world (量子态) 适配器"""

    name = "string_world"

    def __init__(self):
        try:
            from string_world.src.quantum import QuantumState  # noqa
            self.available = True
        except Exception:
            self.available = False

    def run_workload(self, wl: Dict[str, Any]) -> Dict[str, float]:
        if not self.available:
            return {"total": 0.0, "skipped": 1.0}
        from ..quantum.prob_native_bridge import QuantumStateAsDistribution
        timings = {}
        n = wl["dim"]

        # embed: 用量子态
        t0 = time.perf_counter()
        states = []
        for s in wl["embed_inputs"]:
            psi = np.zeros(n, dtype=np.complex128)
            psi[hash(s) % n] = 1.0
            states.append(QuantumStateAsDistribution(psi))
        timings["embed"] = (time.perf_counter() - t0) * 1000

        # propagate: 时域演化
        t0 = time.perf_counter()
        from ..core.operators import propagate
        wps = [s.to_wave_packet(origin="string_world") for s in states]
        propagated = [propagate(wp, wl["propagate_t"]) for wp in wps]
        timings["propagate"] = (time.perf_counter() - t0) * 1000

        # fuse: 概率融合
        t0 = time.perf_counter()
        from ..core.operators import fuse
        wp_f = fuse(propagated)
        timings["fuse"] = (time.perf_counter() - t0) * 1000

        # synchronize
        t0 = time.perf_counter()
        from ..core.operators import synchronize
        wps_s = synchronize(propagated, K=1.0, steps=wl["sync_steps"])
        timings["synchronize"] = (time.perf_counter() - t0) * 1000

        timings["total"] = sum(timings.values())
        return timings


class PapercraneAdapter(SubsystemAdapter):
    """papercrane 适配器"""

    name = "papercrane"

    def __init__(self):
        try:
            from papercrane.papercrane import Papercrane  # noqa
            self.available = True
        except Exception:
            self.available = False

    def run_workload(self, wl: Dict[str, Any]) -> Dict[str, float]:
        if not self.available:
            return {"total": 0.0, "skipped": 1.0}
        from ..integrations.papercrane_real import encode_papercrane, decode_to_papercrane
        from ..core.operators import propagate, fuse, synchronize
        timings = {}

        # embed: encode
        t0 = time.perf_counter()
        wps = [encode_papercrane(self._make_mock_paper(s, wl["dim"])) for s in wl["embed_inputs"]]
        timings["embed"] = (time.perf_counter() - t0) * 1000

        # propagate
        t0 = time.perf_counter()
        wps_p = [propagate(wp, wl["propagate_t"]) for wp in wps]
        timings["propagate"] = (time.perf_counter() - t0) * 1000

        # fuse
        t0 = time.perf_counter()
        wp_f = fuse(wps_p)
        timings["fuse"] = (time.perf_counter() - t0) * 1000

        # synchronize
        t0 = time.perf_counter()
        wps_s = synchronize(wps_p, K=1.0, steps=wl["sync_steps"])
        timings["synchronize"] = (time.perf_counter() - t0) * 1000

        timings["total"] = sum(timings.values())
        return timings

    def _make_mock_paper(self, s: str, dim: int):
        """生成一个简单的 mock papercrane-like 对象"""
        class MockPaper:
            _output_history = [np.zeros(dim, dtype=np.complex128)]
        return MockPaper()


class WeaveSummerOSAdapter(SubsystemAdapter):
    """weave_summer_os (Distribution) 适配器"""

    name = "weave_summer_os"

    def __init__(self):
        try:
            from weave_summer_os.qsl.prob_executor import Distribution  # noqa
            self.available = True
        except Exception:
            self.available = False

    def run_workload(self, wl: Dict[str, Any]) -> Dict[str, float]:
        if not self.available:
            return {"total": 0.0, "skipped": 1.0}
        from ..integrations.wos_real import encode_distribution
        from ..core.operators import propagate, fuse, synchronize
        timings = {}

        # embed: encode Distribution → WavePacket
        t0 = time.perf_counter()
        wps = []
        for s in wl["embed_inputs"]:
            n = wl["dim"]
            p = np.random.default_rng(hash(s) % (2**31)).dirichlet(np.ones(n))
            psi = np.sqrt(p).astype(np.complex128)
            psi /= np.linalg.norm(psi)
            # 用 mock Distribution
            class MockDist:
                pass
            d = MockDist()
            d.psi = psi
            wps.append(encode_distribution(d))
        timings["embed"] = (time.perf_counter() - t0) * 1000

        # propagate
        t0 = time.perf_counter()
        wps_p = [propagate(wp, wl["propagate_t"]) for wp in wps]
        timings["propagate"] = (time.perf_counter() - t0) * 1000

        # fuse
        t0 = time.perf_counter()
        wp_f = fuse(wps_p)
        timings["fuse"] = (time.perf_counter() - t0) * 1000

        # synchronize
        t0 = time.perf_counter()
        wps_s = synchronize(wps_p, K=1.0, steps=wl["sync_steps"])
        timings["synchronize"] = (time.perf_counter() - t0) * 1000

        timings["total"] = sum(timings.values())
        return timings


class AgentSyncAdapter(SubsystemAdapter):
    """agent_sync 适配器"""

    name = "agent_sync"

    def __init__(self):
        try:
            from agent_sync.synchronization.kuramoto import KuramotoModel  # noqa
            self.available = True
        except Exception:
            self.available = False

    def run_workload(self, wl: Dict[str, Any]) -> Dict[str, float]:
        if not self.available:
            return {"total": 0.0, "skipped": 1.0}
        from ..sync.kuramoto_shared import SharedKuramotoEngine
        from ..core.operators import propagate, fuse
        timings = {}

        n_packets = wl["fuse_n"]
        n_each = wl["dim"] // n_packets

        # embed: 直接构造相位
        t0 = time.perf_counter()
        engine = SharedKuramotoEngine(K=1.0)
        for i, s in enumerate(wl["embed_inputs"]):
            phases = np.linspace(0, 2 * np.pi, n_each, endpoint=False) + i * 0.1
            engine.attach(f"client_{i}", phases)
        timings["embed"] = (time.perf_counter() - t0) * 1000

        # propagate (Kuramoto 推进)
        t0 = time.perf_counter()
        engine.step(steps=int(wl["propagate_t"] * 100))
        timings["propagate"] = (time.perf_counter() - t0) * 1000

        # fuse
        t0 = time.perf_counter()
        from ..core.operators import synchronize
        wps = engine.to_wave_packets(list(engine.get_clients())[0])
        wp_f = fuse(wps)
        timings["fuse"] = (time.perf_counter() - t0) * 1000

        # synchronize
        t0 = time.perf_counter()
        engine.step(steps=wl["sync_steps"])
        timings["synchronize"] = (time.perf_counter() - t0) * 1000

        timings["total"] = sum(timings.values())
        return timings


# ============================================================
# 跨子系统基准
# ============================================================
@dataclass
class SubsystemResult:
    """单个子系统的基准结果"""
    name: str
    available: bool
    n_iter: int
    timings_per_iter: Dict[str, List[float]]  # phase -> [ms, ms, ...]
    mean_ms: Dict[str, float] = field(default_factory=dict)
    median_ms: Dict[str, float] = field(default_factory=dict)
    p99_ms: Dict[str, float] = field(default_factory=dict)
    speedup_vs_numpy: Dict[str, float] = field(default_factory=dict)


@dataclass
class CrossParadigmResult:
    """跨子系统基准汇总"""
    timestamp: str
    workload: Dict[str, Any]
    n_iter: int
    results: List[SubsystemResult]
    best_subsystem: Optional[str] = None
    summary: Dict[str, Any] = field(default_factory=dict)


class CrossSubsystemBenchmark:
    """跨子系统基准

    用法:
        bench = CrossSubsystemBenchmark()
        result = bench.run(n_iter=20, dim=16)
        bench.report(result, output_dir="wave_domain/results/cross_paradigm")
    """

    # 标准子系统列表
    DEFAULT_ADAPTERS = [
        NumPyAdapter,
        StringWorldAdapter,
        PapercraneAdapter,
        WeaveSummerOSAdapter,
        AgentSyncAdapter,
    ]

    def __init__(self, adapters: Optional[List[SubsystemAdapter]] = None):
        """
        Args:
            adapters: 子系统适配器列表 (None 时用默认)
        """
        if adapters is None:
            self.adapters: List[SubsystemAdapter] = [A() for A in self.DEFAULT_ADAPTERS]
        else:
            self.adapters = adapters
        self.kpi = WaveKPI()

    def run(
        self,
        n_iter: int = 10,
        dim: int = 16,
        n_packets: int = 4,
        propagate_t: float = 0.1,
        sync_steps: int = 20,
    ) -> CrossParadigmResult:
        """跑基准

        Args:
            n_iter: 每个子系统迭代次数
            dim: WavePacket 维度
            n_packets: 同步包数
            propagate_t: 传播时间
            sync_steps: 同步步数

        Returns:
            CrossParadigmResult
        """
        wl = standard_workload(dim=dim, n_packets=n_packets, t=propagate_t, sync_steps=sync_steps)
        results: List[SubsystemResult] = []

        for adapter in self.adapters:
            avail = adapter.is_available()
            timings_per_iter: Dict[str, List[float]] = {
                "embed": [], "propagate": [], "fuse": [], "synchronize": [], "total": []
            }

            if not avail:
                # 不可用, 记录 skipped
                results.append(SubsystemResult(
                    name=adapter.name, available=False, n_iter=0,
                    timings_per_iter=timings_per_iter,
                ))
                continue

            for i in range(n_iter):
                try:
                    t = adapter.run_workload(wl)
                    for k, v in t.items():
                        if k in timings_per_iter:
                            timings_per_iter[k].append(v)
                except Exception as e:
                    # 单次失败: 跳过
                    pass

            # 统计
            sr = SubsystemResult(
                name=adapter.name,
                available=avail,
                n_iter=n_iter,
                timings_per_iter=timings_per_iter,
            )
            for phase, vals in timings_per_iter.items():
                if vals:
                    arr = np.array(vals)
                    sr.mean_ms[phase] = float(np.mean(arr))
                    sr.median_ms[phase] = float(np.median(arr))
                    sr.p99_ms[phase] = float(np.percentile(arr, 99))
            results.append(sr)

        # 计算相对 numpy 加速比
        np_result = next((r for r in results if r.name == "numpy" and r.available), None)
        if np_result:
            for r in results:
                if r.name == "numpy" or not r.available:
                    continue
                for phase in ["embed", "propagate", "fuse", "synchronize", "total"]:
                    if phase in np_result.mean_ms and phase in r.mean_ms:
                        denom = max(np_result.mean_ms[phase], 1e-9)
                        r.speedup_vs_numpy[phase] = denom / max(r.mean_ms[phase], 1e-9)

        # 找最优
        best_name = None
        best_total = float("inf")
        for r in results:
            if r.available and r.mean_ms.get("total", float("inf")) < best_total:
                best_total = r.mean_ms["total"]
                best_name = r.name

        timestamp = datetime.now().isoformat()
        cpr = CrossParadigmResult(
            timestamp=timestamp,
            workload=wl,
            n_iter=n_iter,
            results=results,
            best_subsystem=best_name,
        )
        cpr.summary = {
            "n_subsystems": len(results),
            "n_available": sum(1 for r in results if r.available),
            "n_skipped": sum(1 for r in results if not r.available),
            "best_total_ms": best_total if best_name else None,
        }
        return cpr

    def report(self, result: CrossParadigmResult, output_dir: Optional[str] = None) -> str:
        """生成 Markdown 报告

        Args:
            result: CrossParadigmResult
            output_dir: 输出目录 (None 时只返回字符串)

        Returns:
            Markdown 文本
        """
        lines = [
            f"# 跨子系统基准报告",
            f"",
            f"**时间**: {result.timestamp}  ",
            f"**迭代**: {result.n_iter} 次  ",
            f"**Workload**: dim={result.workload['dim']}, n_packets={result.workload['fuse_n']}, "
            f"t={result.workload['propagate_t']}, sync_steps={result.workload['sync_steps']}  ",
            f"**子系统**: {result.summary['n_available']}/{result.summary['n_subsystems']} 可用  ",
            f"**最优**: {result.best_subsystem or 'N/A'} "
            f"({result.summary.get('best_total_ms', 0):.3f}ms 总延迟)",
            f"",
            f"## Mean Latency (ms)",
            f"",
            f"| Subsystem | Embed | Propagate | Fuse | Synchronize | Total |",
            f"|-----------|-------|-----------|------|-------------|-------|",
        ]
        for r in result.results:
            if not r.available:
                lines.append(f"| {r.name} | _skipped_ | | | | |")
                continue
            lines.append(
                f"| {r.name} | "
                f"{r.mean_ms.get('embed', 0):.3f} | "
                f"{r.mean_ms.get('propagate', 0):.3f} | "
                f"{r.mean_ms.get('fuse', 0):.3f} | "
                f"{r.mean_ms.get('synchronize', 0):.3f} | "
                f"{r.mean_ms.get('total', 0):.3f} |"
            )

        lines.extend([
            f"",
            f"## P99 Latency (ms)",
            f"",
            f"| Subsystem | Embed | Propagate | Fuse | Synchronize | Total |",
            f"|-----------|-------|-----------|------|-------------|-------|",
        ])
        for r in result.results:
            if not r.available:
                lines.append(f"| {r.name} | _skipped_ | | | | |")
                continue
            lines.append(
                f"| {r.name} | "
                f"{r.p99_ms.get('embed', 0):.3f} | "
                f"{r.p99_ms.get('propagate', 0):.3f} | "
                f"{r.p99_ms.get('fuse', 0):.3f} | "
                f"{r.p99_ms.get('synchronize', 0):.3f} | "
                f"{r.p99_ms.get('total', 0):.3f} |"
            )

        # 加速比
        lines.extend([
            f"",
            f"## Speedup vs NumPy (基准)",
            f"",
            f"| Subsystem | Embed | Propagate | Fuse | Synchronize | Total |",
            f"|-----------|-------|-----------|------|-------------|-------|",
        ])
        for r in result.results:
            if r.name == "numpy" or not r.available:
                if r.name == "numpy":
                    lines.append(f"| {r.name} | 1.00x | 1.00x | 1.00x | 1.00x | 1.00x |")
                else:
                    lines.append(f"| {r.name} | _skipped_ | | | | |")
                continue
            lines.append(
                f"| {r.name} | "
                f"{r.speedup_vs_numpy.get('embed', 0):.2f}x | "
                f"{r.speedup_vs_numpy.get('propagate', 0):.2f}x | "
                f"{r.speedup_vs_numpy.get('fuse', 0):.2f}x | "
                f"{r.speedup_vs_numpy.get('synchronize', 0):.2f}x | "
                f"{r.speedup_vs_numpy.get('total', 0):.2f}x |"
            )

        # 总结
        lines.extend([
            f"",
            f"## 总结",
            f"",
            f"- **可用子系统**: {result.summary['n_available']}/{result.summary['n_subsystems']}",
            f"- **跳过**: {result.summary['n_skipped']}",
            f"- **最优**: {result.best_subsystem}",
            f"- **可用性检查**:",
        ])
        for r in result.results:
            status = "✅" if r.available else "⏭️ skipped"
            lines.append(f"  - {r.name}: {status}")

        text = "\n".join(lines)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = os.path.join(output_dir, f"benchmark_{ts}.md")
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            # 同时保存 JSON
            json_path = path.replace(".md", ".json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump({
                    "timestamp": result.timestamp,
                    "workload": result.workload,
                    "n_iter": result.n_iter,
                    "summary": result.summary,
                    "best_subsystem": result.best_subsystem,
                    "results": [
                        {
                            "name": r.name,
                            "available": r.available,
                            "n_iter": r.n_iter,
                            "mean_ms": r.mean_ms,
                            "median_ms": r.median_ms,
                            "p99_ms": r.p99_ms,
                            "speedup_vs_numpy": r.speedup_vs_numpy,
                        }
                        for r in result.results
                    ],
                }, f, indent=2, ensure_ascii=False)
            text += f"\n\n*报告已保存: {path}*\n"
            text += f"*JSON 已保存: {json_path}*\n"

        return text
