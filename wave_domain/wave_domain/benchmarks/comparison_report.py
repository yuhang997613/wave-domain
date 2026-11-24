"""
comparison_report.py — 基准测试对比报告生成器

提供:
- BenchmarkReport: 收集所有测量，生成 Markdown 报告
- ChartGenerator:  生成 ASCII / SVG 风格图表（无 matplotlib 也能跑）
  * bar:   加速比柱状图
  * line:  规模缩放折线
  * radar: 硬件多维雷达图（输出 SVG 字符串）

报告输出:
    wave_domain/benchmarks/results/comparison_report.md
"""

from __future__ import annotations

import json
import math
import os
import statistics
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from wave_domain.benchmarks.baselines import BaselineResult
from wave_domain.benchmarks.cuda_validator import CPUvsGPUResult


# ───────── 报告收集器 ─────────
@dataclass
class ComparisonEntry:
    """单条对比记录"""
    name: str
    category: str                      # 'baseline' / 'gpu' / 'hardware'
    metrics: Dict[str, Any]
    extras: Dict[str, Any] = field(default_factory=dict)


class BenchmarkReport:
    """
    收集基准结果，提供：
    - add_result(name, category, metrics, extras)
    - add_baseline_result(BaselineResult)
    - add_gpu_result(CPUvsGPUResult)
    - add_hardware_result(name, hardware_dict)
    - generate_table(category=None)    -> Markdown 表格
    - generate_full_report()           -> 完整 Markdown 报告
    - export_to_file(path)             -> 写文件
    """

    def __init__(self, title: str = "WaveDomain Benchmark Report") -> None:
        self.title = title
        self.entries: List[ComparisonEntry] = []
        self.created_at = datetime.now().isoformat(timespec="seconds")

    # ── 添加条目 ──
    def add_result(
        self,
        name: str,
        category: str,
        metrics: Dict[str, Any],
        extras: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.entries.append(
            ComparisonEntry(
                name=name,
                category=category,
                metrics=metrics,
                extras=extras or {},
            )
        )

    def add_baseline_result(self, result: BaselineResult) -> None:
        self.add_result(
            name=result.backend,
            category="baseline",
            metrics={
                "init_time_s": result.init_time,
                "step_time_s": result.step_time,
                "total_time_s": result.total_time,
                "memory_bytes": result.memory_bytes,
                "throughput_eps": result.throughput,
                "problem_size": result.problem_size,
                "steps": result.steps,
            },
            extras=result.extras,
        )

    def add_gpu_result(self, result: CPUvsGPUResult) -> None:
        self.add_result(
            name="cpu_vs_gpu",
            category="gpu",
            metrics={
                "cpu_time_s": result.cpu_time,
                "gpu_time_s": result.gpu_time,
                "speedup": result.speedup,
                "efficiency": result.efficiency,
                "cpu_memory_bytes": result.cpu_memory_bytes,
                "gpu_memory_bytes": result.gpu_memory_bytes,
                "gpu_device": result.gpu_device_name,
                "problem_size": result.problem_size,
                "steps": result.steps,
            },
            extras=result.extras,
        )

    def add_hardware_result(self, name: str, hardware_dict: Dict[str, Any]) -> None:
        self.add_result(
            name=name,
            category="hardware",
            metrics=hardware_dict,
        )

    # ── 过滤 ──
    def _filter(self, category: Optional[str] = None) -> List[ComparisonEntry]:
        if category is None:
            return list(self.entries)
        return [e for e in self.entries if e.category == category]

    # ── 表格生成 ──
    @staticmethod
    def _row_format(values: Sequence[str], widths: Sequence[int]) -> str:
        cells = [str(v).ljust(w) for v, w in zip(values, widths)]
        return "| " + " | ".join(cells) + " |"

    def generate_table(self, category: Optional[str] = None) -> str:
        entries = self._filter(category)
        if not entries:
            return "_No entries in this category._\n"

        # 决定列：name + 所有出现过的 metrics key
        keys: List[str] = []
        for e in entries:
            for k in e.metrics.keys():
                if k not in keys:
                    keys.append(k)

        headers = ["name"] + keys
        widths = [max(len(h), 4) for h in headers]
        for e in entries:
            widths[0] = max(widths[0], len(e.name))
            for i, k in enumerate(keys, start=1):
                v = e.metrics.get(k, "—")
                if isinstance(v, float):
                    vs = f"{v:.4g}"
                else:
                    vs = str(v)
                widths[i] = max(widths[i], len(vs))

        sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
        lines = [self._row_format(headers, widths), sep]
        for e in entries:
            row = [e.name]
            for k in keys:
                v = e.metrics.get(k, "—")
                if isinstance(v, float):
                    row.append(f"{v:.4g}")
                elif v is None:
                    row.append("—")
                else:
                    row.append(str(v))
            lines.append(self._row_format(row, widths))
        return "\n".join(lines) + "\n"

    # ── 缩放 / 加速比数据收集 ──
    def baseline_speedups(self) -> Tuple[List[str], List[float]]:
        """相对 numpy 基线的加速比（step_time 视角）"""
        baselines = self._filter("baseline")
        ref = next((b for b in baselines if b.name == "numpy"), None)
        if ref is None:
            return [], []
        ref_t = ref.metrics.get("step_time_s", 0.0) or 0.0
        if ref_t <= 0:
            return [], []
        names, speedups = [], []
        for b in baselines:
            t = b.metrics.get("step_time_s", 0.0) or 0.0
            if t > 0:
                names.append(b.name)
                speedups.append(ref_t / t)
        return names, speedups

    def scaling_data(self) -> Tuple[List[int], Dict[str, List[float]]]:
        """按 problem_size 聚合的基线时间（用于折线图）"""
        baselines = self._filter("baseline")
        sizes = sorted({int(b.metrics.get("problem_size", 0)) for b in baselines if b.metrics.get("problem_size")})
        series: Dict[str, List[float]] = {}
        for b in baselines:
            series.setdefault(b.name, [])
            # 对齐索引
        result_series: Dict[str, List[float]] = {}
        for name in {b.name for b in baselines}:
            result_series[name] = []
            for s in sizes:
                match = [b for b in baselines if b.name == name and int(b.metrics.get("problem_size", 0)) == s]
                if match:
                    result_series[name].append(match[0].metrics.get("step_time_s", 0.0))
                else:
                    result_series[name].append(0.0)
        return sizes, result_series

    def hardware_radar_axes(self) -> Tuple[List[str], Dict[str, List[float]]]:
        """硬件多维雷达：latency (反), throughput, perf/W, on-chip memory (归一)"""
        axes = ["Throughput", "Perf/W", "Low Latency", "Memory Capacity"]
        hw = self._filter("hardware")
        if not hw:
            return axes, {}

        # 归一化
        def safe_max(values, default=1.0):
            m = max(values) if values else default
            return m if m > 0 else default

        thr = [e.metrics.get("throughput_flops", 0.0) or 0.0 for e in hw]
        ptw = [e.metrics.get("perf_per_w", 0.0) or 0.0 for e in hw]
        lat = [e.metrics.get("latency_s", 0.0) or 0.0 for e in hw]
        mem = [e.metrics.get("hbm_bandwidth_gbs", 0.0)
               or e.metrics.get("bram_mb", 0.0)
               or e.metrics.get("on_chip_memory_mb", 0.0)
               for e in hw]

        thr_max = safe_max(thr)
        ptw_max = safe_max(ptw)
        lat_min = min((x for x in lat if x > 0), default=1.0)
        mem_max = safe_max(mem)

        series: Dict[str, List[float]] = {}
        for e, t, p, l, m in zip(hw, thr, ptw, lat, mem):
            series[e.name] = [
                t / thr_max,
                p / ptw_max,
                (lat_min / l) if l > 0 else 0.0,
                m / mem_max,
            ]
        return axes, series

    # ── 完整报告 ──
    def generate_full_report(self) -> str:
        out: List[str] = []
        out.append(f"# {self.title}")
        out.append("")
        out.append(f"_Generated at {self.created_at}_")
        out.append("")

        # 1) baseline
        out.append("## 1. Baseline Frameworks")
        out.append(self.generate_table("baseline"))
        names, speedups = self.baseline_speedups()
        if names:
            out.append("\n### Speedup vs NumPy (step_time)\n")
            out.append(ChartGenerator.bar(names, speedups, title="Speedup (×)"))
        sizes, series = self.scaling_data()
        if sizes:
            out.append("\n### Scaling (step_time vs problem_size)\n")
            out.append(ChartGenerator.line(sizes, series, xlabel="problem_size", ylabel="step_time (s)"))
        out.append("")

        # 2) CPU vs GPU
        out.append("## 2. CPU vs GPU")
        out.append(self.generate_table("gpu"))
        out.append("")

        # 3) Hardware
        out.append("## 3. Hardware Comparison (TPU / FPGA / ASIC)")
        out.append(self.generate_table("hardware"))
        axes, radar = self.hardware_radar_axes()
        if radar:
            out.append("\n### Hardware Radar (normalized)\n")
            out.append(ChartGenerator.radar(axes, radar))
        out.append("")

        return "\n".join(out)

    # ── 导出 ──
    def export_to_file(self, path: str) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        report = self.generate_full_report()
        with open(path, "w", encoding="utf-8") as f:
            f.write(report)
        return path

    def export_json(self, path: str) -> str:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "title": self.title,
            "created_at": self.created_at,
            "entries": [
                {
                    "name": e.name,
                    "category": e.category,
                    "metrics": e.metrics,
                    "extras": e.extras,
                }
                for e in self.entries
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        return path

    # ── 默认导出路径 ──
    def export_default(self, base_dir: str) -> Tuple[str, str]:
        """导出到 <base_dir>/results/comparison_report.{md,json}"""
        results_dir = os.path.join(base_dir, "results")
        os.makedirs(results_dir, exist_ok=True)
        md_path = os.path.join(results_dir, "comparison_report.md")
        js_path = os.path.join(results_dir, "comparison_report.json")
        self.export_to_file(md_path)
        self.export_json(js_path)
        return md_path, js_path


# ───────── 图表生成器 ─────────
class ChartGenerator:
    """
    无 matplotlib 也能用的图表生成器。
    - bar:   ASCII 柱状图 (在 Markdown 表格中显示)
    - line:  ASCII 折线图
    - radar: SVG 雷达图（适合浏览器渲染）
    """

    # ── 柱状图 ──
    @staticmethod
    def bar(labels: Sequence[str], values: Sequence[float], title: str = "", width: int = 40) -> str:
        if not labels or not values:
            return "_(no data)_\n"
        vmax = max(values) or 1.0
        out = [f"### {title}" if title else "### Bar", ""]
        out.append("| label | value | bar |")
        out.append("|-------|------:|-----|")
        for lab, v in zip(labels, values):
            bar_len = int(round((v / vmax) * width))
            bar = "█" * max(bar_len, 1)
            out.append(f"| {lab} | {v:.3f} | {bar} |")
        return "\n".join(out) + "\n"

    # ── 折线图 ──
    @staticmethod
    def line(xs: Sequence[int], series: Dict[str, Sequence[float]],
             xlabel: str = "x", ylabel: str = "y", height: int = 15, width: int = 60) -> str:
        if not xs or not series:
            return "_(no data)_\n"
        # 收集 y 值
        all_y: List[float] = []
        for ys in series.values():
            all_y.extend([v for v in ys if v is not None])
        if not all_y:
            return "_(no data)_\n"
        y_min, y_max = min(all_y), max(all_y)
        if y_max == y_min:
            y_max = y_min + 1.0

        x_min, x_max = min(xs), max(xs)
        x_span = max(x_max - x_min, 1)

        # 网格
        grid = [[" "] * width for _ in range(height)]
        # y 轴
        for r in range(height):
            grid[r][0] = "|"
        # x 轴
        for c in range(width):
            grid[height - 1][c] = "-"
        grid[height - 1][0] = "+"

        markers = "o*x+#@"
        out_lines: List[str] = [f"### Line: {ylabel} vs {xlabel}", "```"]
        for i, (name, ys) in enumerate(series.items()):
            marker = markers[i % len(markers)]
            for x, y in zip(xs, ys):
                if y is None:
                    continue
                cx = int(round((x - x_min) / x_span * (width - 2))) + 1
                cy = height - 2 - int(round((y - y_min) / (y_max - y_min) * (height - 2)))
                cx = max(1, min(width - 1, cx))
                cy = max(0, min(height - 2, cy))
                grid[cy][cx] = marker

        for row in grid:
            out_lines.append("".join(row))
        out_lines.append(" " * (width // 2 - len(xlabel) // 2) + xlabel)
        out_lines.append(f"y-axis: {ylabel}  range=[{y_min:.4g}, {y_max:.4g}]")
        out_lines.append("legend: " + " ".join(f"{n}={markers[i % len(markers)]}" for i, n in enumerate(series.keys())))
        out_lines.append("```")
        return "\n".join(out_lines) + "\n"

    # ── 雷达图 (SVG) ──
    @staticmethod
    def radar(axes: Sequence[str], series: Dict[str, Sequence[float]],
              size: int = 360) -> str:
        if not axes or not series:
            return "_(no data)_\n"
        n = len(axes)
        cx = cy = size // 2
        r_max = size // 2 - 30
        # 角度 (从顶部开始顺时针)
        angles = [-math.pi / 2 + 2 * math.pi * i / n for i in range(n)]

        def to_xy(value: float, angle: float) -> Tuple[float, float]:
            r = max(0.0, min(1.0, value)) * r_max
            return cx + r * math.cos(angle), cy + r * math.sin(angle)

        parts: List[str] = []
        parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">')
        parts.append(f'<rect width="{size}" height="{size}" fill="white"/>')
        # 同心圆
        for ratio in (0.25, 0.5, 0.75, 1.0):
            pts = []
            for a in angles:
                x, y = to_xy(ratio, a)
                pts.append(f"{x:.1f},{y:.1f}")
            parts.append(
                f'<polygon points="{" ".join(pts)}" fill="none" stroke="#ddd"/>'
            )
        # 轴线
        for a in angles:
            x, y = to_xy(1.0, a)
            parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="#ccc"/>')
        # 标签
        for a, lab in zip(angles, axes):
            x, y = to_xy(1.15, a)
            parts.append(
                f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="middle" '
                f'font-size="12" fill="#333">{lab}</text>'
            )
        # 数据
        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        for i, (name, values) in enumerate(series.items()):
            color = colors[i % len(colors)]
            pts = []
            for v, a in zip(values, angles):
                x, y = to_xy(v, a)
                pts.append(f"{x:.1f},{y:.1f}")
            parts.append(
                f'<polygon points="{" ".join(pts)}" fill="{color}" '
                f'fill-opacity="0.15" stroke="{color}" stroke-width="2"/>'
            )
            for v, a in zip(values, angles):
                x, y = to_xy(v, a)
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')
            parts.append(
                f'<text x="{size - 10}" y="{20 + i * 18}" text-anchor="end" '
                f'font-size="12" fill="{color}">■ {name}</text>'
            )
        parts.append('</svg>')
        return "```svg\n" + "\n".join(parts) + "\n```\n"
