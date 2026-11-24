"""
timing_optimizer.py — 时序约束与优化

组件:
  - TimingReport:        WNS / TNS / Fmax 报告
  - PipelineInsertion:   在长组合路径上插入流水线
  - Retiming:            移动寄存器以平衡路径
  - FanoutOptimization:  复制高扇出网络
  - Constrain:           时钟/IO/伪路径/多周期路径约束
  - MultiClockDomain:    多时钟域 + CDC FIFO 插入
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ═══════════════════════════════════════════════════════
# 时序报告
# ═══════════════════════════════════════════════════════

@dataclass
class PathSlack:
    """单条路径的 slack 信息"""
    name: str
    required_ns: float
    arrival_ns: float
    slack_ns: float  # = required - arrival

    @property
    def is_violated(self) -> bool:
        return self.slack_ns < 0


@dataclass
class TimingReport:
    """时序报告 (WNS / TNS / Fmax)"""
    clk_period_ns: float
    paths: List[PathSlack] = field(default_factory=list)

    @property
    def wns_ns(self) -> float:
        """Worst Negative Slack (WNS), 单位 ns"""
        if not self.paths:
            return 0.0
        return min(p.slack_ns for p in self.paths)

    @property
    def tns_ns(self) -> float:
        """Total Negative Slack (TNS)"""
        return sum(p.slack_ns for p in self.paths if p.slack_ns < 0)

    @property
    def failing_paths(self) -> int:
        return sum(1 for p in self.paths if p.is_violated)

    @property
    def fmax_mhz(self) -> float:
        """最大可达频率 (基于 WNS)

        Fmax = 1000 / max(arrival_ns)
        - 若无违例, 等于 1/period
        - 若有违例, 由最慢路径决定
        """
        if not self.paths:
            return 1000.0 / self.clk_period_ns
        worst_arrival = max(p.arrival_ns for p in self.paths)
        if worst_arrival <= 0:
            return 1000.0 / self.clk_period_ns
        return 1000.0 / worst_arrival

    def add_path(self, name: str, arrival_ns: float,
                 required_ns: Optional[float] = None) -> None:
        req = required_ns if required_ns is not None else self.clk_period_ns
        slack = req - arrival_ns
        self.paths.append(PathSlack(name=name, required_ns=req,
                                    arrival_ns=arrival_ns, slack_ns=slack))

    def summary(self) -> str:
        return (f"Clock period: {self.clk_period_ns} ns, "
                f"WNS: {self.wns_ns:.2f} ns, TNS: {self.tns_ns:.2f} ns, "
                f"Fmax: {self.fmax_mhz:.1f} MHz, "
                f"Failing paths: {self.failing_paths}/{len(self.paths)}")


# ═══════════════════════════════════════════════════════
# 流水线插入
# ═══════════════════════════════════════════════════════

@dataclass
class PipelineStage:
    """流水线级描述"""
    name: str
    inputs: List[str] = field(default_factory=list)
    outputs: List[str] = field(default_factory=list)
    logic_levels: int = 0


class PipelineInsertion:
    """
    PipelineInsertion — 在长组合路径中插入寄存器

    给定一个逻辑表达式 / 路径名, 切分为 N 级, 插入 always_ff 寄存器。
    """

    def __init__(self, max_logic_levels_per_stage: int = 6) -> None:
        self.max_levels = max_logic_levels_per_stage
        self.stages: List[PipelineStage] = []

    def insert(self, path_name: str, total_levels: int,
               signal_names: List[str]) -> List[PipelineStage]:
        """
        在路径 path_name 上插入流水线, signal_names 为待插入寄存器的信号名列表。
        返回: 流水线级列表。
        """
        self.stages = []
        if total_levels <= 0:
            return self.stages
        n_stages = max(1, (total_levels + self.max_levels - 1) // self.max_levels)
        per_stage = total_levels // n_stages
        remaining = total_levels - per_stage * n_stages
        for i in range(n_stages):
            levels = per_stage + (1 if i < remaining else 0)
            sig_in = signal_names + [f"{path_name}_s{i}_v"]
            sig_out = [f"{path_name}_s{i + 1}_v"] if i + 1 < n_stages else [f"{path_name}_out"]
            self.stages.append(PipelineStage(
                name=f"{path_name}_stage{i}",
                inputs=sig_in,
                outputs=sig_out,
                logic_levels=levels,
            ))
        return self.stages

    def render(self, path_name: str) -> str:
        """渲染插入流水线的 Verilog 片段"""
        if not self.stages:
            return ""
        lines: List[str] = []
        lines.append(f"// Pipeline for {path_name} ({len(self.stages)} stages)")
        # 中间信号声明
        for s in self.stages[:-1]:
            for sig in s.outputs:
                lines.append(f"  reg [{len(s.inputs) - 1}:0] {sig};")
        lines.append("")

        # 第一级
        first = self.stages[0]
        for sig in first.outputs:
            lines.append(f"  always_ff @(posedge clk or negedge rst_n) begin")
            lines.append("    if (!rst_n)")
            lines.append(f"      {sig} <= 0;")
            lines.append("    else")
            # 简化为: 串接输入
            lines.append(f"      {sig} <= {first.inputs[0]};")
            lines.append("  end")
            lines.append("")

        # 中间级
        for i, s in enumerate(self.stages[1:-1] if len(self.stages) > 1 else []):
            for sig in s.outputs:
                lines.append(f"  always_ff @(posedge clk or negedge rst_n) begin")
                lines.append("    if (!rst_n)")
                lines.append(f"      {sig} <= 0;")
                lines.append("    else")
                lines.append(f"      {sig} <= {s.inputs[0]};")
                lines.append("  end")
                lines.append("")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════
# 寄存器重定时 (Retiming)
# ═══════════════════════════════════════════════════════

class Retiming:
    """
    Retiming — 移动寄存器以平衡路径

    算法 (Leiserson-Saxe 简化):
      - 输入: 一组节点 + 每边权重 (逻辑级数)
      - 计算每个节点的 delay(W(r))
      - 移动寄存器, 使最大路径最小化
    """

    def __init__(self) -> None:
        self.nodes: Dict[str, int] = {}  # 节点名 -> 权重
        self.edges: List[Tuple[str, str]] = []  # 节点对 (u, v)
        self.regs: Dict[str, int] = {}  # 节点后寄存器数

    def add_node(self, name: str, weight: int) -> None:
        self.nodes[name] = weight

    def add_edge(self, src: str, dst: str) -> None:
        self.edges.append((src, dst))
        if src not in self.regs:
            self.regs[src] = 0
        if dst not in self.regs:
            self.regs[dst] = 0

    def max_path_delay(self) -> int:
        """计算当前最大路径 delay"""
        # 简单拓扑序: 按节点添加顺序
        succ: Dict[str, List[str]] = {n: [] for n in self.nodes}
        for u, v in self.edges:
            succ[u].append(v)
        dist: Dict[str, int] = {n: self.nodes[n] for n in self.nodes}
        for _ in range(len(self.nodes)):
            updated = False
            for u in self.nodes:
                for v in succ[u]:
                    if dist[u] + self.nodes[v] > dist[v]:
                        dist[v] = dist[u] + self.nodes[v]
                        updated = True
            if not updated:
                break
        return max(dist.values()) if dist else 0

    def balance(self, target_delay: int) -> int:
        """
        通过向前/向后移动寄存器, 使最大路径 delay 接近 target_delay。
        返回: 移动的寄存器数。
        """
        moved = 0
        if not self.nodes:
            return 0
        # 简化策略: 沿最长路径均匀分配
        succ: Dict[str, List[str]] = {n: [] for n in self.nodes}
        pred: Dict[str, List[str]] = {n: [] for n in self.nodes}
        for u, v in self.edges:
            succ[u].append(v)
            pred[v].append(u)
        for n in self.nodes:
            d = self.nodes[n]
            if d > target_delay:
                # 把部分权重前移/后移到寄存器
                delta = d - target_delay
                self.regs[n] = self.regs.get(n, 0) + 1
                self.nodes[n] = d - delta
                moved += 1
        return moved


# ═══════════════════════════════════════════════════════
# 扇出优化
# ═══════════════════════════════════════════════════════

@dataclass
class FanoutNet:
    """高扇出网络描述"""
    name: str
    fanout: int
    threshold: int = 32  # 超过此值需要复制
    copies: int = 0  # 已复制次数

    def needs_replication(self) -> bool:
        return self.fanout > self.threshold

    def suggest_copies(self, max_fanout_per_copy: int = 24) -> int:
        if not self.needs_replication():
            return 0
        n = (self.fanout + max_fanout_per_copy - 1) // max_fanout_per_copy
        self.copies = n
        return n

    def render(self) -> str:
        if not self.needs_replication():
            return f"// Net {self.name} fanout {self.fanout}: no replication needed"
        n = self.suggest_copies()
        lines: List[str] = []
        lines.append(f"// Net {self.name} fanout {self.fanout}: replicate into {n} copies")
        for i in range(n):
            lines.append(f"  assign {self.name}_copy{i} = {self.name};")
        return "\n".join(lines)


class FanoutOptimization:
    """
    FanoutOptimization — 高扇出网络优化

    策略:
      - 复制驱动寄存器
      - 引入缓冲器层级
    """

    def __init__(self, threshold: int = 32, max_per_copy: int = 24) -> None:
        self.threshold = threshold
        self.max_per_copy = max_per_copy
        self.nets: List[FanoutNet] = []

    def add_net(self, name: str, fanout: int) -> FanoutNet:
        net = FanoutNet(name=name, fanout=fanout, threshold=self.threshold)
        self.nets.append(net)
        return net

    def optimize_all(self) -> int:
        total_copies = 0
        for net in self.nets:
            total_copies += net.suggest_copies(self.max_per_copy)
        return total_copies

    def render(self) -> str:
        parts: List[str] = []
        for net in self.nets:
            parts.append(net.render())
            parts.append("")
        return "\n".join(parts)


# ═══════════════════════════════════════════════════════
# 约束
# ═══════════════════════════════════════════════════════

class Constrain:
    """
    Constrain — 时序约束的便捷构建器

    提供方法链:
      .clock(period, name).input_delay(...).output_delay(...).false_path(...).multi_cycle(...)
    """

    def __init__(self, clk_period_ns: float = 10.0, clk_name: str = "clk") -> None:
        self.clk_period_ns = clk_period_ns
        self.clk_name = clk_name
        self.input_delay_ns: float = 2.0
        self.output_delay_ns: float = 2.0
        self.false_paths: List[str] = []
        self.multi_cycle_paths: List[Tuple[str, int]] = []

    def clock(self, period_ns: float, name: str = "clk") -> "Constrain":
        self.clk_period_ns = period_ns
        self.clk_name = name
        return self

    def input_delay(self, ns: float) -> "Constrain":
        self.input_delay_ns = ns
        return self

    def output_delay(self, ns: float) -> "Constrain":
        self.output_delay_ns = ns
        return self

    def false_path(self, path: str) -> "Constrain":
        self.false_paths.append(path)
        return self

    def multi_cycle(self, path: str, n_cycles: int) -> "Constrain":
        self.multi_cycle_paths.append((path, n_cycles))
        return self

    def to_xdc(self) -> str:
        lines: List[str] = []
        lines.append(f"create_clock -name {self.clk_name} -period {self.clk_period_ns} "
                     f"[get_ports {self.clk_name}]")
        lines.append(f"set_input_delay -clock {self.clk_name} {self.input_delay_ns} [all_inputs]")
        lines.append(f"set_output_delay -clock {self.clk_name} {self.output_delay_ns} [all_outputs]")
        for p in self.false_paths:
            lines.append(f"set_false_path {p}")
        for path, n in self.multi_cycle_paths:
            lines.append(f"set_multicycle_path -setup {n} {path}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════
# 多时钟域 & CDC
# ═══════════════════════════════════════════════════════

@dataclass
class ClockDomain:
    """单个时钟域"""
    name: str
    period_ns: float
    phase_deg: float = 0.0
    is_reset: bool = True
    signals: List[str] = field(default_factory=list)


class MultiClockDomain:
    """
    MultiClockDomain — 多时钟域管理

    - 注册多个时钟域
    - 自动生成 CDC FIFO 模板 (Gray-coded 指针)
    - 生成 XDC 时钟约束
    """

    def __init__(self) -> None:
        self.domains: Dict[str, ClockDomain] = {}
        self.cdc_edges: List[Tuple[str, str]] = []  # (src, dst) 时钟域对

    def add_domain(self, name: str, period_ns: float,
                   phase_deg: float = 0.0) -> ClockDomain:
        d = ClockDomain(name=name, period_ns=period_ns, phase_deg=phase_deg)
        self.domains[name] = d
        return d

    def connect(self, src: str, dst: str) -> None:
        if src not in self.domains or dst not in self.domains:
            raise ValueError(f"Unknown clock domain: {src} or {dst}")
        self.cdc_edges.append((src, dst))

    def render_cdc_fifo(self, src: str, dst: str, width: int = 32, depth: int = 8) -> str:
        """生成 CDC FIFO 模板 (Gray 码指针)"""
        if src not in self.domains or dst not in self.domains:
            raise ValueError(f"Unknown clock domain: {src} or {dst}")
        aw = max(1, (depth - 1).bit_length()) if depth > 1 else 1
        lines: List[str] = []
        name = f"cdc_fifo_{src}_to_{dst}"
        lines.append(f"// CDC FIFO from {src} to {dst}, width={width}, depth={depth}")
        lines.append("`timescale 1ns/1ps")
        lines.append("")
        lines.append(f"module {name} (")
        lines.append("  input  logic clk_src, rst_src_n,")
        lines.append("  input  logic clk_dst, rst_dst_n,")
        lines.append(f"  input  logic [{width - 1}:0] wdata,")
        lines.append("  input  logic wvalid, wready,")
        lines.append(f"  output logic [{width - 1}:0] rdata,")
        lines.append("  output logic rvalid, rready,")
        lines.append(f"  output logic [{aw}:0] count_out")
        lines.append(");")
        lines.append("")
        lines.append(f"  localparam ADDR_W = {aw};")
        lines.append("")
        lines.append(f"  logic [{width - 1}:0] mem [0:{depth - 1}];")
        lines.append(f"  logic [ADDR_W:0] wr_ptr_bin, rd_ptr_bin;")
        lines.append(f"  logic [ADDR_W:0] wr_ptr_gray, rd_ptr_gray;")
        lines.append(f"  logic [ADDR_W:0] wr_ptr_gray_sync [0:1];")
        lines.append(f"  logic [ADDR_W:0] rd_ptr_gray_sync [0:1];")
        lines.append("  logic full, empty;")
        lines.append("")
        # Gray 转换函数
        lines.append("  function automatic logic [ADDR_W:0] bin2gray(input logic [ADDR_W:0] b);")
        lines.append("    return b ^ (b >> 1);")
        lines.append("  endfunction")
        lines.append("")
        # 写指针
        lines.append("  // Write pointer (src clock)")
        lines.append("  always_ff @(posedge clk_src or negedge rst_src_n) begin")
        lines.append("    if (!rst_src_n) wr_ptr_bin <= 0;")
        lines.append("    else if (wvalid && !full) wr_ptr_bin <= wr_ptr_bin + 1;")
        lines.append("  end")
        lines.append("  assign wr_ptr_gray = bin2gray(wr_ptr_bin);")
        lines.append("")
        # 读指针
        lines.append("  // Read pointer (dst clock)")
        lines.append("  always_ff @(posedge clk_dst or negedge rst_dst_n) begin")
        lines.append("    if (!rst_dst_n) rd_ptr_bin <= 0;")
        lines.append("    else if (rvalid && rready && !empty) rd_ptr_bin <= rd_ptr_bin + 1;")
        lines.append("  end")
        lines.append("  assign rd_ptr_gray = bin2gray(rd_ptr_bin);")
        lines.append("")
        # 跨域同步
        lines.append("  // CDC sync")
        lines.append("  always_ff @(posedge clk_dst or negedge rst_dst_n) begin")
        lines.append("    if (!rst_dst_n) begin")
        lines.append("      wr_ptr_gray_sync[0] <= 0; wr_ptr_gray_sync[1] <= 0;")
        lines.append("    end else begin")
        lines.append("      wr_ptr_gray_sync[0] <= wr_ptr_gray;")
        lines.append("      wr_ptr_gray_sync[1] <= wr_ptr_gray_sync[0];")
        lines.append("    end")
        lines.append("  end")
        lines.append("  always_ff @(posedge clk_src or negedge rst_src_n) begin")
        lines.append("    if (!rst_src_n) begin")
        lines.append("      rd_ptr_gray_sync[0] <= 0; rd_ptr_gray_sync[1] <= 0;")
        lines.append("    end else begin")
        lines.append("      rd_ptr_gray_sync[0] <= rd_ptr_gray;")
        lines.append("      rd_ptr_gray_sync[1] <= rd_ptr_gray_sync[0];")
        lines.append("    end")
        lines.append("  end")
        lines.append("")
        # empty/full
        lines.append("  assign empty = (wr_ptr_gray == rd_ptr_gray_sync[1]);")
        lines.append("  assign full  = (wr_ptr_gray == {~rd_ptr_gray_sync[1][ADDR_W:ADDR_W-1], "
                     "rd_ptr_gray_sync[1][ADDR_W-2:0]});")
        lines.append("")
        # 数据读写
        lines.append("  always_ff @(posedge clk_src) begin")
        lines.append("    if (wvalid && !full) mem[wr_ptr_bin[ADDR_W-1:0]] <= wdata;")
        lines.append("  end")
        lines.append("  assign rdata = mem[rd_ptr_bin[ADDR_W-1:0]];")
        lines.append("  assign count_out = wr_ptr_bin - rd_ptr_bin;")
        lines.append("")
        lines.append(f"endmodule : {name}")
        return "\n".join(lines)

    def render_cdc_fifos(self) -> Dict[Tuple[str, str], str]:
        """为所有 CDC 边生成 FIFO"""
        result: Dict[Tuple[str, str], str] = {}
        for src, dst in self.cdc_edges:
            result[(src, dst)] = self.render_cdc_fifo(src, dst)
        return result

    def render_xdc(self) -> str:
        """生成多时钟 XDC 约束"""
        lines: List[str] = []
        for name, d in self.domains.items():
            lines.append(f"create_clock -name {name} -period {d.period_ns} "
                         f"[get_ports {name}]")
        return "\n".join(lines)
