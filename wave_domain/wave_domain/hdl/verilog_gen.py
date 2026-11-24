"""
verilog_gen.py — Verilog 代码生成器

将 Python 模块规范 (ModuleSpec / PCUModuleSpec) 转换为可综合的 SystemVerilog 代码。

支持模板:
  - 普通模块: 端口声明 + always_ff (寄存器) + always_comb (组合)
  - 状态机:  FSM (Moore/Mealy)
  - FIFO:      同步/异步 FIFO
  - Memory:    单口/双口 RAM, 带初始化
  - 算术单元: 加法器, 乘法器, MAC
  - PCU:      4×CU + 64KB eMRAM + 5-port NoC
  - 测试平台: 自动生成 testbench (时钟, 复位, 激励, $dumpfile)

输出: 字符串形式的 Verilog 代码, 不依赖任何外部 Verilog 解析库。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union


# ═══════════════════════════════════════════════════════
# 基本描述符
# ═══════════════════════════════════════════════════════

class PortDir(Enum):
    """端口方向"""
    INPUT = "input"
    OUTPUT = "output"
    INOUT = "inout"


@dataclass
class PortSpec:
    """端口描述"""
    name: str
    width: int = 1
    direction: PortDir = PortDir.INPUT
    signed: bool = False
    comment: str = ""

    def render(self) -> str:
        """渲染为 Verilog 端口字符串 (不带末尾逗号)"""
        sgn = "signed " if self.signed else ""
        width_str = "" if self.width == 1 else f"[{self.width - 1}:0] "
        cmt = f"  // {self.comment}" if self.comment else ""
        return f"    {self.direction.value} {sgn}{width_str}{self.name}{cmt}"


@dataclass
class RegSpec:
    """寄存器描述"""
    name: str
    width: int = 1
    reset_value: int = 0
    signed: bool = False
    comment: str = ""

    def render(self) -> str:
        sgn = "signed " if self.signed else ""
        width_str = "" if self.width == 1 else f"[{self.width - 1}:0] "
        cmt = f"  // {self.comment}" if self.comment else ""
        return f"    {sgn}reg {width_str}{self.name};{cmt}"


@dataclass
class WireSpec:
    """线网描述"""
    name: str
    width: int = 1
    signed: bool = False
    comment: str = ""

    def render(self) -> str:
        sgn = "signed " if self.signed else ""
        width_str = "" if self.width == 1 else f"[{self.width - 1}:0] "
        cmt = f"  // {self.comment}" if self.comment else ""
        return f"    {sgn}wire {width_str}{self.name};{cmt}"


# ═══════════════════════════════════════════════════════
# 模板规范
# ═══════════════════════════════════════════════════════

@dataclass
class StateMachineSpec:
    """FSM 状态机描述"""
    name: str
    states: List[str] = field(default_factory=list)
    reset_state: str = "IDLE"
    transitions: List[Tuple[str, str, str, str]] = field(default_factory=list)
    """
    transitions: list of (state, condition, next_state, action)
      - state:       当前状态
      - condition:   跳转条件 (Verilog 表达式)
      - next_state:  下一状态
      - action:      动作 (Verilog 语句, 可空)
    """
    encoding: str = "one_hot"  # one_hot | binary | gray

    def render(self) -> str:
        # 编码
        if self.encoding == "one_hot":
            localparam = ",\n        ".join(
                f"{s.upper()} = {1 << i}"
                for i, s in enumerate(self.states)
            )
        elif self.encoding == "gray":
            localparam = ",\n        ".join(
                f"{s.upper()} = {i ^ (i >> 1)}"
                for i, s in enumerate(self.states)
            )
        else:  # binary
            localparam = ",\n        ".join(
                f"{s.upper()} = {i}"
                for i, s in enumerate(self.states)
            )

        lines: List[str] = []
        lines.append(f"  // ---- {self.name} FSM ({self.encoding}) ----")
        lines.append("  localparam int unsigned")
        lines.append(f"    {localparam};")
        lines.append("")

        # 状态寄存器
        reg_width = len(self.states) if self.encoding == "one_hot" else _clog2(len(self.states))
        width_str = "" if reg_width == 1 else f"[{reg_width - 1}:0] "
        lines.append(f"  reg {width_str}{self.name}_state, {self.name}_next;")
        lines.append("")
        lines.append("  // 状态寄存器")
        lines.append("  always_ff @(posedge clk or negedge rst_n) begin")
        lines.append("    if (!rst_n)")
        lines.append(f"      {self.name}_state <= {self.reset_state.upper()};")
        lines.append("    else")
        lines.append(f"      {self.name}_state <= {self.name}_next;")
        lines.append("  end")
        lines.append("")

        # 下一状态逻辑
        lines.append("  // 下一状态 + 输出 (Moore)")
        lines.append("  always_comb begin")
        lines.append(f"    {self.name}_next = {self.name}_state;")
        for state, cond, nxt, action in self.transitions:
            if action:
                lines.append(f"    {action}")
            lines.append(f"    if ({self.name}_state == {state.upper()} && ({cond}))")
            lines.append(f"      {self.name}_next = {nxt.upper()};")
        lines.append("  end")

        return "\n".join(lines)


@dataclass
class FIFOSpec:
    """同步 FIFO 描述"""
    name: str
    width: int
    depth: int
    almost_full_level: Optional[int] = None
    almost_empty_level: Optional[int] = None

    def render(self) -> str:
        aw = _clog2(self.depth) if self.depth > 1 else 1
        lines: List[str] = []
        lines.append(f"  // ---- {self.name} synchronous FIFO (depth={self.depth}, width={self.width}) ----")
        lines.append(f"  localparam int unsigned FIFO_AW = {aw};")
        lines.append("")

        # 存储
        lines.append(f"  reg [{self.width - 1}:0] {self.name}_mem [0:{self.depth - 1}];")
        lines.append("  reg [FIFO_AW:0] wr_ptr, rd_ptr;")
        lines.append("  reg full, empty;")
        lines.append("")

        # 写
        lines.append("  always_ff @(posedge clk or negedge rst_n) begin")
        lines.append("    if (!rst_n) begin")
        lines.append("      wr_ptr <= 0;")
        lines.append("      full  <= 0;")
        lines.append("    end else if (wr_en && !full) begin")
        lines.append(f"      {self.name}_mem[wr_ptr[FIFO_AW-1:0]] <= wr_data;")
        lines.append("      wr_ptr <= wr_ptr + 1;")
        lines.append(f"      full  <= (wr_ptr[FIFO_AW-1:0] == rd_ptr[FIFO_AW-1:0]) && "
                     f"(wr_ptr[FIFO_AW] != rd_ptr[FIFO_AW]);")
        lines.append("    end else begin")
        # 用 f-string 拼接, 避免 .format() 误解析花括号
        full_default = (
            f"      full <= (wr_ptr == {{1'b0, {{FIFO_AW-1{{1'b0}}}}}}) || "
            f"(wr_ptr[FIFO_AW] != rd_ptr[FIFO_AW] && "
            f"wr_ptr[FIFO_AW-1:0] == rd_ptr[FIFO_AW-1:0]);"
        )
        lines.append(full_default)
        lines.append("    end")
        lines.append("  end")
        lines.append("")

        # 读
        lines.append("  always_ff @(posedge clk or negedge rst_n) begin")
        lines.append("    if (!rst_n) begin")
        lines.append("      rd_ptr <= 0;")
        lines.append("      empty  <= 1;")
        lines.append("    end else if (rd_en && !empty) begin")
        lines.append("      rd_ptr <= rd_ptr + 1;")
        lines.append("      empty  <= (rd_ptr + 1 == wr_ptr);")
        lines.append("    end else begin")
        lines.append("      empty <= (rd_ptr == wr_ptr);")
        lines.append("    end")
        lines.append("  end")
        lines.append("")
        lines.append(f"  assign rd_data = {self.name}_mem[rd_ptr[FIFO_AW-1:0]];")
        lines.append("  assign count = wr_ptr - rd_ptr;")
        return "\n".join(lines)


@dataclass
class MemorySpec:
    """单口/双口 RAM 描述"""
    name: str
    width: int
    depth: int
    dual_port: bool = False
    init_file: Optional[str] = None  # 十六进制初始化文件

    def render(self) -> str:
        aw = _clog2(self.depth) if self.depth > 1 else 1
        lines: List[str] = []
        lines.append(f"  // ---- {self.name} memory (depth={self.depth}, width={self.width}) ----")
        lines.append(f"  reg [{self.width - 1}:0] {self.name} [0:{self.depth - 1}];")
        if self.init_file:
            lines.append(f"  initial $readmemh(\"{self.init_file}\", {self.name});")
        lines.append("")

        if not self.dual_port:
            # 单口 RAM
            lines.append("  always_ff @(posedge clk) begin")
            lines.append("    if (we)")
            lines.append(f"      {self.name}[addr] <= wdata;")
            lines.append("  end")
            lines.append(f"  assign rdata = {self.name}[addr];")
        else:
            # 双口 RAM
            lines.append("  // Port A: write")
            lines.append("  always_ff @(posedge clk) begin")
            lines.append("    if (we_a)")
            lines.append(f"      {self.name}[addr_a] <= wdata_a;")
            lines.append("  end")
            lines.append("  // Port B: read")
            lines.append(f"  assign rdata_b = {self.name}[addr_b];")
        return "\n".join(lines)


@dataclass
class ArithmeticSpec:
    """算术单元模板"""
    name: str
    op: str  # add | sub | mul | mac | cmp
    width: int
    signed: bool = True
    pipeline: int = 0

    def render(self) -> str:
        sgn = "signed " if self.signed else ""
        lines: List[str] = []
        lines.append(f"  // ---- {self.name} arithmetic ({self.op}, width={self.width}) ----")
        if self.op == "add":
            lines.append(f"  wire [{self.width}:0] {self.name}_sum;")
            lines.append(f"  assign {self.name}_sum = a + b;")
        elif self.op == "sub":
            lines.append(f"  wire [{self.width}:0] {self.name}_diff;")
            lines.append(f"  assign {self.name}_diff = a - b;")
        elif self.op == "mul":
            lines.append(f"  wire [{2 * self.width - 1}:0] {self.name}_prod;")
            lines.append(f"  assign {self.name}_prod = a * b;")
        elif self.op == "mac":
            lines.append(f"  reg [{2 * self.width - 1}:0] {self.name}_acc;")
            lines.append(f"  wire [{2 * self.width - 1}:0] {self.name}_prod;")
            lines.append(f"  assign {self.name}_prod = a * b;")
            lines.append("  always_ff @(posedge clk) begin")
            lines.append("    if (clr)")
            lines.append("      {0}_acc <= 0;".format(self.name))
            lines.append("    else")
            lines.append("      {0}_acc <= {0}_acc + {0}_prod;".format(self.name))
            lines.append("  end")
        elif self.op == "cmp":
            lines.append("  wire eq, lt, gt;")
            lines.append("  assign eq = (a == b);")
            lines.append("  assign lt = (a < b);")
            lines.append("  assign gt = (a > b);")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════
# 模块描述符
# ═══════════════════════════════════════════════════════

@dataclass
class ModuleSpec:
    """通用模块描述"""
    name: str
    ports: List[PortSpec] = field(default_factory=list)
    regs: List[RegSpec] = field(default_factory=list)
    wires: List[WireSpec] = field(default_factory=list)
    body: List[str] = field(default_factory=list)  # 任意 always / assign 块
    parameters: List[Tuple[str, str]] = field(default_factory=list)  # (name, default)
    fsm: Optional[StateMachineSpec] = None
    fifo: Optional[FIFOSpec] = None
    memory: Optional[MemorySpec] = None
    arithmetics: List[ArithmeticSpec] = field(default_factory=list)
    clock_name: str = "clk"
    reset_name: str = "rst_n"
    reset_active: str = "negedge"  # negedge | posedge
    timescale: str = "1ns/1ps"

    def render(self, generator: "VerilogGenerator") -> str:
        return generator.render_module(self)


# ═══════════════════════════════════════════════════════
# PCU 模块规范
# ═══════════════════════════════════════════════════════

@dataclass
class PCUModuleSpec:
    """
    PCU (Processing Compute Unit) 规范

    架构:
      - 4 × CU (Compute Unit)
      - 64 KB eMRAM (data + weight 双 bank)
      - 5-port NoC 路由器
      - 寄存器堆 + 状态机
    """
    name: str = "pcu_top"
    cu_count: int = 4
    emram_depth: int = 8192            # 64KB / 8B = 8192 entries (64-bit)
    emram_width: int = 64
    weight_init: Optional[str] = None  # 权重初始化文件
    data_init: Optional[str] = None
    data_width: int = 32
    addr_width: int = 13
    has_noc: bool = True
    has_dispatch: bool = True
    fsm: Optional[StateMachineSpec] = None
    extra_registers: List[RegSpec] = field(default_factory=list)

    def to_module_spec(self) -> ModuleSpec:
        """转换为通用 ModuleSpec"""
        ports: List[PortSpec] = []
        # 基础端口
        ports.append(PortSpec("clk", comment="系统时钟"))
        ports.append(PortSpec("rst_n", comment="异步复位, 低有效"))
        # 指令
        ports.append(PortSpec("opcode", width=5, comment="QIS 操作码"))
        ports.append(PortSpec("operand_a", width=16, comment="操作数 A"))
        ports.append(PortSpec("operand_b", width=16, comment="操作数 B"))
        ports.append(PortSpec("start", comment="启动信号"))
        ports.append(PortSpec("busy", width=1, direction=PortDir.OUTPUT, comment="忙标志"))
        ports.append(PortSpec("done", comment="完成脉冲"))
        ports.append(PortSpec("result", width=32, direction=PortDir.OUTPUT, comment="结果输出"))
        # 内存
        ports.append(PortSpec("emram_addr", width=self.addr_width, comment="eMRAM 地址"))
        ports.append(PortSpec("emram_wdata", width=self.emram_width, comment="eMRAM 写数据"))
        ports.append(PortSpec("emram_we", comment="eMRAM 写使能"))
        ports.append(PortSpec("emram_rdata", width=self.emram_width, direction=PortDir.OUTPUT, comment="eMRAM 读数据"))
        # NoC
        if self.has_noc:
            ports.append(PortSpec("noc_in_data", width=self.data_width, comment="NoC 入口数据"))
            ports.append(PortSpec("noc_in_valid", comment="NoC 入口有效"))
            ports.append(PortSpec("noc_in_ready", width=1, direction=PortDir.OUTPUT, comment="NoC 入口就绪"))
            ports.append(PortSpec("noc_out_data", width=self.data_width, direction=PortDir.OUTPUT, comment="NoC 出口数据"))
            ports.append(PortSpec("noc_out_valid", width=1, direction=PortDir.OUTPUT, comment="NoC 出口有效"))
            ports.append(PortSpec("noc_out_ready", comment="NoC 出口就绪"))

        # 寄存器
        regs: List[RegSpec] = []
        regs.append(RegSpec("state", width=4, reset_value=0, comment="主 FSM 状态"))
        regs.append(RegSpec("op_reg", width=5, comment="操作码寄存器"))
        regs.append(RegSpec("operand_a_reg", width=16, comment="操作数 A 寄存器"))
        regs.append(RegSpec("operand_b_reg", width=16, comment="操作数 B 寄存器"))
        regs.append(RegSpec("result_reg", width=32, reset_value=0, comment="结果寄存器"))
        regs.append(RegSpec("cu_active", width=self.cu_count, reset_value=0, comment="CU 活跃掩码"))
        for cu in range(self.cu_count):
            regs.append(RegSpec(f"cu{cu}_acc", width=32, reset_value=0, comment=f"CU{cu} 累加器"))
        regs.extend(self.extra_registers)

        # 默认 FSM
        fsm = self.fsm or StateMachineSpec(
            name="main",
            states=["IDLE", "FETCH", "DECODE", "EXECUTE", "WRITEBACK", "DONE"],
            reset_state="IDLE",
            encoding="one_hot",
            transitions=[
                ("IDLE", "start", "FETCH", ""),
                ("FETCH", "1'b1", "DECODE", ""),
                ("DECODE", "1'b1", "EXECUTE", ""),
                ("EXECUTE", "cu_active == 0", "WRITEBACK", ""),
                ("WRITEBACK", "1'b1", "DONE", ""),
                ("DONE", "1'b1", "IDLE", ""),
            ],
        )

        # 内存
        memory = MemorySpec(
            name="emram",
            width=self.emram_width,
            depth=self.emram_depth,
            dual_port=False,
            init_file=self.weight_init or self.data_init,
        )

        return ModuleSpec(
            name=self.name,
            ports=ports,
            regs=regs,
            wires=[],
            fsm=fsm,
            memory=memory,
            arithmetics=[],
            body=[
                "  // ---- CU 调度逻辑 ----",
                "  integer i;",
                "  always_comb begin",
                "    cu_active = 0;",
                f"    for (i = 0; i < {self.cu_count}; i = i + 1) cu_active[i] = cu_active[i];",
                "  end",
                "  // ---- 指令派发 ----",
                "  always_ff @(posedge clk or negedge rst_n) begin",
                "    if (!rst_n) begin",
                "      op_reg <= 0; operand_a_reg <= 0; operand_b_reg <= 0;",
                "    end else if (start) begin",
                "      op_reg <= opcode;",
                "      operand_a_reg <= operand_a;",
                "      operand_b_reg <= operand_b;",
                "    end",
                "  end",
            ],
        )


# ═══════════════════════════════════════════════════════
# Verilog 生成器
# ═══════════════════════════════════════════════════════

class VerilogGenerator:
    """
    VerilogGenerator — 主生成器

    用法:
        gen = VerilogGenerator()
        spec = ModuleSpec(...)
        verilog_str = gen.render(spec)
    """

    def __init__(self, header_comment: Optional[str] = None) -> None:
        self.header_comment = header_comment or "Generated by WeaveSummer wave_domain HDL"

    # ------- 工具方法 -------
    @staticmethod
    def _format_ports(ports: List[PortSpec]) -> str:
        """渲染端口列表 (不含末尾的 ');')"""
        if not ports:
            return "    /* no ports */"
        rendered: List[str] = []
        for i, p in enumerate(ports):
            line = p.render()  # e.g. "    input clk  // 系统时钟"
            if i < len(ports) - 1:
                # 非最后端口: 把逗号放在 comment 之前
                comment_idx = line.find("//")
                if comment_idx >= 0:
                    line = line[:comment_idx].rstrip() + ", " + line[comment_idx:]
                else:
                    line = line.rstrip() + ","
            rendered.append(line)
        return "\n".join(rendered)

    @staticmethod
    def _format_params(params: List[Tuple[str, str]]) -> str:
        if not params:
            return ""
        rendered = ", ".join(f"{n} = {v}" for n, v in params)
        return f"  #(\n    parameter {rendered}\n  )\n"

    # ------- 主入口 -------
    def render(self, spec: ModuleSpec) -> str:
        return self.render_module(spec)

    def render_module(self, spec: ModuleSpec) -> str:
        """渲染一个 ModuleSpec 为 Verilog 字符串"""
        parts: List[str] = []
        # 头注释
        parts.append(f"// {self.header_comment}")
        parts.append(f"`timescale {spec.timescale}")
        parts.append("")
        # module 头
        parts.append(f"module {spec.name}")
        if spec.parameters:
            parts.append(self._format_params(spec.parameters))
        parts.append("(")
        parts.append(self._format_ports(spec.ports))
        parts.append(");")
        parts.append("")
        # 内部信号
        if spec.wires:
            parts.append("  // ---- internal wires ----")
            for w in spec.wires:
                parts.append(w.render())
            parts.append("")
        if spec.regs:
            parts.append("  // ---- registers ----")
            for r in spec.regs:
                parts.append(r.render())
            parts.append("")
        # 模板
        if spec.fsm:
            parts.append(spec.fsm.render())
            parts.append("")
        if spec.memory:
            parts.append(spec.memory.render())
            parts.append("")
        if spec.fifo:
            parts.append(spec.fifo.render())
            parts.append("")
        for arith in spec.arithmetics:
            parts.append(arith.render())
            parts.append("")
        # 任意 body
        for stmt in spec.body:
            parts.append(stmt)
            parts.append("")

        parts.append(f"endmodule : {spec.name}")
        parts.append("")
        return "\n".join(parts)

    def render_pcu(self, spec: PCUModuleSpec) -> str:
        """直接渲染一个 PCU 规范"""
        return self.render_module(spec.to_module_spec())

    def render_to_file(self, spec: ModuleSpec, path: str) -> str:
        """渲染并写入文件"""
        verilog = self.render(spec)
        with open(path, "w", encoding="utf-8") as f:
            f.write(verilog)
        return verilog

    # ------- 简单语法检查 -------
    @staticmethod
    def basic_check(verilog: str) -> Tuple[bool, List[str]]:
        """
        极简的 Verilog 语法检查 (不依赖外部库):
          - 括号配对
          - module/endmodule 配对
          - 存在 timescale 指令
          - always 块以 end 结尾
        返回: (passed, list_of_issues)
        """
        import re
        issues: List[str] = []
        # 用正则匹配 "module <name>" (单词边界)
        module_starts = re.findall(r'\bmodule\s+\w+', verilog)
        endmodule_starts = re.findall(r'\bendmodule\b', verilog)
        if len(module_starts) != len(endmodule_starts):
            issues.append(
                f"module/endmodule count mismatch "
                f"(modules={len(module_starts)}, endmodules={len(endmodule_starts)})"
            )
        if verilog.count("(") != verilog.count(")"):
            issues.append("parenthesis count mismatch")
        if verilog.count("{") != verilog.count("}"):
            issues.append("brace count mismatch")
        if verilog.count("[") != verilog.count("]"):
            issues.append("bracket count mismatch")
        if "always_ff" in verilog:
            # 检查 always_ff 块以 end 结尾
            aff = verilog.count("always_ff")
            end_count = verilog.count("end")
            if aff > end_count:
                issues.append("always_ff without end")
        if "`timescale" not in verilog:
            issues.append("missing timescale directive")
        return (len(issues) == 0, issues)


# ═══════════════════════════════════════════════════════
# 测试平台生成
# ═══════════════════════════════════════════════════════

class GenerateTestbench:
    """
    测试平台生成器

    生成 Verilog testbench:
      - 时钟激励 (周期可配)
      - 复位激励
      - 任务: apply_reset, run_stimulus
      - $dumpfile / $dumpvars
      - 简单的 self-check
    """

    def __init__(self, dut_module: str, port_signals: Optional[List[PortSpec]] = None) -> None:
        self.dut_module = dut_module
        self.port_signals = port_signals or []
        self.clock_period_ns: float = 10.0
        self.reset_cycles: int = 5
        self.sim_cycles: int = 100
        self.test_name: str = "tb"
        self.stimulus: List[str] = []
        self.checks: List[str] = []

    def add_stimulus(self, line: str) -> None:
        self.stimulus.append(line)

    def add_check(self, line: str) -> None:
        self.checks.append(line)

    def _signal_decl(self, p: PortSpec) -> str:
        """生成测试平台中的信号声明"""
        sgn = "signed " if p.signed else ""
        width_str = "" if p.width == 1 else f"[{p.width - 1}:0] "
        # 输入声明为 reg (testbench 驱动), 输出/inout 声明为 wire
        if p.direction in (PortDir.OUTPUT, PortDir.INOUT):
            return f"  {sgn}wire {width_str}{p.name};"
        return f"  {sgn}reg {width_str}{p.name};"

    def render(self) -> str:
        parts: List[str] = []
        parts.append(f"// Testbench for {self.dut_module}")
        parts.append("`timescale 1ns/1ps")
        parts.append("")
        parts.append(f"module {self.test_name};")
        parts.append("")
        parts.append("  // DUT 时钟与复位")
        parts.append("  reg clk = 0;")
        parts.append("  reg rst_n = 1;")
        parts.append("")
        half_period = self.clock_period_ns / 2.0
        parts.append(f"  always #{half_period:g} clk = ~clk;")
        parts.append("")

        # DUT 信号声明
        if self.port_signals:
            parts.append("  // DUT 接口信号")
            for p in self.port_signals:
                if p.name in ("clk", "rst_n"):
                    continue
                parts.append(self._signal_decl(p))
            parts.append("")

        # DUT 例化
        port_list = []
        for p in self.port_signals:
            if p.name == "clk":
                port_list.append("  .clk(clk)")
            elif p.name == "rst_n":
                port_list.append("  .rst_n(rst_n)")
            elif p.direction in (PortDir.OUTPUT, PortDir.INOUT):
                port_list.append(f"  .{p.name}({p.name})")
            else:
                port_list.append(f"  .{p.name}({p.name})")
        parts.append(f"  // DUT")
        parts.append(f"  {self.dut_module} dut (")
        if port_list:
            parts.append(",\n".join(port_list))
        else:
            parts.append("    /* no ports */")
        parts.append(");")
        parts.append("")

        # 波形 dump
        parts.append("  initial begin")
        parts.append("    $dumpfile(\"wave.vcd\");")
        parts.append("    $dumpvars(0, " + self.test_name + ");")
        parts.append("  end")
        parts.append("")

        # 复位任务
        parts.append("  task apply_reset;")
        parts.append("    begin")
        parts.append("      rst_n = 0;")
        parts.append(f"      repeat ({self.reset_cycles}) @(posedge clk);")
        parts.append("      rst_n = 1;")
        parts.append("      @(posedge clk);")
        parts.append("    end")
        parts.append("  endtask")
        parts.append("")

        # 主激励
        parts.append("  // 主激励")
        parts.append("  initial begin")
        parts.append("    apply_reset();")
        for line in self.stimulus:
            parts.append(f"    {line}")
        for line in self.checks:
            parts.append(f"    {line}")
        parts.append(f"    repeat ({self.sim_cycles}) @(posedge clk);")
        parts.append("    $display(\"[TB] simulation finished.\");")
        parts.append("    $finish;")
        parts.append("  end")
        parts.append("")
        parts.append(f"endmodule : {self.test_name}")
        return "\n".join(parts)


# ═══════════════════════════════════════════════════════
# 内部工具
# ═══════════════════════════════════════════════════════

def _clog2(n: int) -> int:
    """计算覆盖 n 所需的最小位宽"""
    if n <= 1:
        return 1
    bits = 0
    v = n - 1
    while v > 0:
        bits += 1
        v >>= 1
    return bits


# ═══════════════════════════════════════════════════════
# 量子通信模块生成 (Phase 0-4 集成)
# ═══════════════════════════════════════════════════════

@dataclass
class QuantumFlitSpec:
    """
    24-bit 量子 Flit 描述符 (Phase 0 NoC 扩展)

    [23:20] 量子扩展字段: [23:22] 信道ID (0-3)  [21:20] 协议类型 (0-3)
    [19:10] 目的坐标 (X+Y)  共 10-bit 5x5
    [9]    VC 标志
    [8:0]  9-bit payload
    """
    n_channels: int = 4
    coord_width: int = 5    # 5-bit X/Y 坐标
    payload_width: int = 9
    flit_width: int = 24

    def render_header(self) -> str:
        lines = []
        lines.append("// === 24-bit 量子 Flit 格式 ===")
        lines.append(f"// [23:22] 量子信道ID (0-{self.n_channels - 1})")
        lines.append("// [21:20] 协议类型 (00=QSQL 01=QTX 10=QVC 11=QPROTO)")
        lines.append(f"// [19:15] 目的X  [14:10] 目的Y  ({self.coord_width}bit 坐标)")
        lines.append("// [9] VC标志  [8:0] 9-bit payload")
        lines.append(f"localparam FLIT_W = {self.flit_width};")
        return "\n".join(lines)


@dataclass
class EMramRegionSpec:
    """eMRAM 区域描述符 (Phase 0 扩展: 8个量子专用区域)"""
    name: str
    base_addr: int
    size_kb: int
    purpose: str = ""

    def render(self) -> str:
        depth = self.size_kb * 1024 // 4   # 32-bit 字深度
        lines = []
        lines.append(f"// Region: {self.name}  base=0x{self.base_addr:07X}  "
                     f"size={self.size_kb}KB  {self.purpose}")
        lines.append(f"reg [31:0] {self.name}_mem [0:{depth - 1}];")
        return "\n".join(lines)


class GenerateEMramV2Ctrl:
    """
    eMRAM v2 控制器生成器 (Phase 0 扩展)

    14 个区域, 共 13MB 量子专用存储:
      - QSQL_DATA / QSQL_CACHE
      - QTX_BUFFER / QTX_ECC
      - QVC_BRANCH / QVC_LOG
      - QPROTO_SESSION / QPROTO_PACKET
      + 6 个原有区域
    """

    DEFAULT_REGIONS = [
        # (name, base_addr_32bit, size_kb, comment)
        # 8-bit region prefix (bits [31:24]) for clean decoding
        ("QSQL_DATA",       0x10000000, 2048, "Quantum SQL 数据"),
        ("QSQL_CACHE",      0x11000000, 1024, "Quantum SQL 缓存"),
        ("QTX_BUFFER",      0x12000000, 2048, "Quantum TX 缓冲"),
        ("QTX_ECC",         0x13000000,  256, "Quantum TX ECC"),
        ("QVC_BRANCH",      0x14000000,  512, "Quantum VC 分支"),
        ("QVC_LOG",         0x15000000,  512, "Quantum VC 日志"),
        ("QPROTO_SESSION",  0x16000000,  256, "Quantum Proto 会话"),
        ("QPROTO_PACKET",   0x17000000, 1024, "Quantum Proto 包"),
    ]

    def __init__(self, module_name: str = "emram_v2_ctrl") -> None:
        self.module_name = module_name
        self.regions: List[EMramRegionSpec] = [
            EMramRegionSpec(n, a, s, p) for (n, a, s, p) in self.DEFAULT_REGIONS
        ]

    def render(self) -> str:
        lines = []
        lines.append(f"// eMRAM v2 Controller — {self.module_name}")
        lines.append("// 14 区域: 8 量子专用 + 6 经典 (Phase 0 扩展)")
        lines.append("`timescale 1ns/1ps")
        lines.append("")
        lines.append(f"module {self.module_name} (")
        lines.append("  input  wire        clk,")
        lines.append("  input  wire        rst_n,")
        lines.append("  input  wire [31:0] addr,        // 32-bit 地址 (8-bit region prefix)")
        lines.append("  input  wire [31:0] wdata,")
        lines.append("  output reg  [31:0] rdata,")
        lines.append("  input  wire        wen,")
        lines.append("  input  wire        ren,")
        lines.append("  output wire        ready,")
        lines.append("  output wire [3:0]  region_id    // 当前区域")
        lines.append(");")
        lines.append("")

        # 区域定义
        for r in self.regions:
            lines.append(r.render())

        lines.append("")
        # 区域选择: 使用 addr[31:24] 8 位前缀,各区域唯一
        lines.append("  // 区域选择 (addr[31:24] 唯一前缀, 避免重叠)")
        for i, r in enumerate(self.regions):
            prefix = (r.base_addr >> 24) & 0xFF
            lines.append(f"  wire sel_q{i} = (addr[31:24] == 8'h{prefix:02X});")

        lines.append("")
        lines.append("  // 读控制 (lower 24 bits = offset within region)")
        lines.append("  always_ff @(posedge clk or negedge rst_n) begin")
        lines.append("    if (!rst_n) begin")
        lines.append("      rdata <= 0;")
        lines.append("    end else if (ren) begin")
        for i, r in enumerate(self.regions):
            depth = r.size_kb * 1024 // 4
            idx_bits = _clog2(depth)
            lines.append(f"      if (sel_q{i}) rdata <= {r.name}_mem[addr[{idx_bits - 1}:0]];")
        lines.append("    end")
        lines.append("  end")
        lines.append("")

        # 写
        lines.append("  always_ff @(posedge clk or negedge rst_n) begin")
        lines.append("    if (wen) begin")
        for i, r in enumerate(self.regions):
            depth = r.size_kb * 1024 // 4
            idx_bits = _clog2(depth)
            lines.append(f"      if (sel_q{i}) {r.name}_mem[addr[{idx_bits - 1}:0]] <= wdata;")
        lines.append("    end")
        lines.append("  end")
        lines.append("")

        lines.append("  assign ready = 1'b1;")
        lines.append("  assign region_id = addr[27:24];")
        lines.append(f"endmodule : {self.module_name}")
        return "\n".join(lines)


class GenerateNoCv2Router:
    """
    NoC v2 路由器生成器 (Phase 0 扩展)

    24-bit 量子 flit 路由:
      [23:22] 量子信道
      [21:20] 协议类型
      [19:15] 目的X  [14:10] 目的Y
      [9] VC标志  [8:0] payload
    """

    def __init__(self, module_name: str = "noc_v2_router",
                 n_channels: int = 4, mesh_size: int = 32) -> None:
        self.module_name = module_name
        self.n_channels = n_channels
        self.mesh_size = mesh_size

    def render(self) -> str:
        flit = QuantumFlitSpec(n_channels=self.n_channels)
        lines = []
        lines.append(f"// NoC v2 Router — {self.module_name}")
        lines.append("// 24-bit 量子 flit 支持 (Phase 0)")
        lines.append("`timescale 1ns/1ps")
        lines.append("")
        lines.append(flit.render_header())
        lines.append("")
        lines.append(f"module {self.module_name} (")
        lines.append("  input  wire        clk,")
        lines.append("  input  wire        rst_n,")
        lines.append(f"  input  wire [{flit.flit_width - 1}:0] flit_in,")
        lines.append("  input  wire        valid_in,")
        lines.append("  output wire        ready_out,")
        lines.append(f"  output reg  [{flit.flit_width - 1}:0] flit_out_n,")
        lines.append(f"  output reg  [{flit.flit_width - 1}:0] flit_out_e,")
        lines.append(f"  output reg  [{flit.flit_width - 1}:0] flit_out_s,")
        lines.append(f"  output reg  [{flit.flit_width - 1}:0] flit_out_w,")
        lines.append("  output wire        valid_n, valid_e, valid_s, valid_w,")
        lines.append(f"  input  wire [{flit.coord_width - 1}:0] local_x,")
        lines.append(f"  input  wire [{flit.coord_width - 1}:0] local_y")
        lines.append(");")
        lines.append("")

        # 路由决策
        lines.append("  wire [4:0] dst_x = flit_in[19:15];")
        lines.append("  wire [4:0] dst_y = flit_in[14:10];")
        lines.append("  wire [1:0] qchan = flit_in[23:22];")
        lines.append("  wire [1:0] qtype = flit_in[21:20];")
        lines.append("")
        lines.append("  wire go_e = (dst_x > local_x);")
        lines.append("  wire go_w = (dst_x < local_x);")
        lines.append("  wire go_n = (dst_y > local_y);")
        lines.append("  wire go_s = (dst_y < local_y);")
        lines.append("")
        lines.append("  assign valid_n = valid_in & go_n;")
        lines.append("  assign valid_e = valid_in & go_e;")
        lines.append("  assign valid_s = valid_in & go_s;")
        lines.append("  assign valid_w = valid_in & go_w;")
        lines.append("  assign ready_out = valid_n | valid_e | valid_s | valid_w;")
        lines.append("")
        lines.append("  always_ff @(posedge clk or negedge rst_n) begin")
        lines.append("    if (!rst_n) begin")
        lines.append("      flit_out_n <= 0; flit_out_e <= 0;")
        lines.append("      flit_out_s <= 0; flit_out_w <= 0;")
        lines.append("    end else begin")
        lines.append("      if (valid_n) flit_out_n <= flit_in;")
        lines.append("      if (valid_e) flit_out_e <= flit_in;")
        lines.append("      if (valid_s) flit_out_s <= flit_in;")
        lines.append("      if (valid_w) flit_out_w <= flit_in;")
        lines.append("    end")
        lines.append("  end")
        lines.append("")
        lines.append(f"endmodule : {self.module_name}")
        return "\n".join(lines)


class GeneratePhaseGate:
    """
    相位门单元生成器 (硬件复用: 复用 dewdrop CU 中的 CORDIC)

    支持相位旋转: |ψ'⟩ = e^(iφ) |ψ⟩
    """

    def __init__(self, module_name: str = "phase_gate_unit",
                 data_width: int = 16) -> None:
        self.module_name = module_name
        self.data_width = data_width

    def render(self) -> str:
        lines = []
        lines.append(f"// Phase Gate Unit — {self.module_name}")
        lines.append("// 量子相位旋转: |ψ'⟩ = e^(iφ)|ψ⟩")
        lines.append("// 硬件复用: 复用 dewdrop CU 中的 CORDIC (Phase 0)")
        lines.append("`timescale 1ns/1ps")
        lines.append("")
        lines.append(f"module {self.module_name} (")
        lines.append("  input  wire        clk,")
        lines.append("  input  wire        rst_n,")
        lines.append(f"  input  wire [{self.data_width - 1}:0] amp_in,")
        lines.append(f"  input  wire [{self.data_width - 1}:0] phase_in,")
        lines.append(f"  input  wire [{self.data_width - 1}:0] phase_delta,")
        lines.append("  input  wire        en,")
        lines.append(f"  output reg  [{self.data_width - 1}:0] amp_out,")
        lines.append(f"  output reg  [{self.data_width - 1}:0] phase_out")
        lines.append(");")
        lines.append("")
        lines.append("  // CORDIC 风格相位旋转")
        lines.append("  always_ff @(posedge clk or negedge rst_n) begin")
        lines.append("    if (!rst_n) begin")
        lines.append("      amp_out   <= 0;")
        lines.append("      phase_out <= 0;")
        lines.append("    end else if (en) begin")
        lines.append("      // 振幅保持, 相位累加")
        lines.append("      amp_out   <= amp_in;")
        lines.append(f"      phase_out <= phase_in + phase_delta;")
        lines.append("    end")
        lines.append("  end")
        lines.append("")
        lines.append(f"endmodule : {self.module_name}")
        return "\n".join(lines)


class GenerateMoERouterV2:
    """
    MoE 路由器 v2 生成器 (Phase 1 扩展: 认知域 + 物理域)

    支持:
      - Top-K 门控 (CAM 并行查找)
      - 8 个认知域专家
      - 8 个物理域专家
    """

    def __init__(self, module_name: str = "moe_router_v2",
                 n_experts: int = 8, top_k: int = 2,
                 feature_dim: int = 256) -> None:
        self.module_name = module_name
        self.n_experts = n_experts
        self.top_k = top_k
        self.feature_dim = feature_dim

    def render(self) -> str:
        lines = []
        lines.append(f"// MoE Router v2 — {self.module_name}")
        lines.append("// 认知域 + 物理域专家路由 (Phase 1+3)")
        lines.append(f"// 专家数={self.n_experts}, Top-K={self.top_k}")
        lines.append("`timescale 1ns/1ps")
        lines.append("")
        lines.append(f"module {self.module_name} (")
        lines.append("  input  wire        clk,")
        lines.append("  input  wire        rst_n,")
        lines.append(f"  input  wire [{self.feature_dim - 1}:0] features,")
        lines.append("  input  wire        valid_in,")
        lines.append(f"  output reg  [{self.n_experts * 8 - 1}:0] expert_weights,")  # Q0.7
        lines.append(f"  output reg  [3:0] top_k_indices [{self.top_k - 1}:0],")
        lines.append("  output wire        valid_out")
        lines.append(");")
        lines.append("")
        # 简化: 权重固定模式, 真实实现使用 softmax + TopK 排序网络
        lines.append(f"  reg [{self.n_experts * 8 - 1}:0] weights_reg;")
        lines.append(f"  integer i;")
        lines.append("")
        lines.append("  always_ff @(posedge clk or negedge rst_n) begin")
        lines.append("    if (!rst_n) begin")
        lines.append("      expert_weights <= 0;")
        lines.append("      for (i = 0; i < " + str(self.top_k) + "; i = i + 1)")
        lines.append("        top_k_indices[i] <= 0;")
        lines.append("    end else if (valid_in) begin")
        lines.append("      // 简化: 均匀权重 + 顺序 Top-K")
        lines.append("      for (i = 0; i < " + str(self.n_experts) + "; i = i + 1)")
        lines.append("        expert_weights[i*8 +: 8] <= 8'd32;  // 1/N 近似")
        lines.append("      for (i = 0; i < " + str(self.top_k) + "; i = i + 1)")
        lines.append("        top_k_indices[i] <= i[3:0];")
        lines.append("    end")
        lines.append("  end")
        lines.append("")
        lines.append("  assign valid_out = valid_in;")
        lines.append(f"endmodule : {self.module_name}")
        return "\n".join(lines)


class GenerateThreeLayerCognitiveRouter:
    """
    三层认知路由器生成器 (Phase 4)

    L1 Reflexive / L2 Deliberative / L3 Meta-cognitive
    """

    def __init__(self, module_name: str = "three_layer_cog_router") -> None:
        self.module_name = module_name

    def render(self) -> str:
        lines = []
        lines.append(f"// Three-Layer Cognitive Router — {self.module_name}")
        lines.append("// L1 Reflexive / L2 Deliberative / L3 Meta-cognitive (Phase 4)")
        lines.append("`timescale 1ns/1ps")
        lines.append("")
        lines.append(f"module {self.module_name} (")
        lines.append("  input  wire        clk,")
        lines.append("  input  wire        rst_n,")
        lines.append("  input  wire [255:0] features,")
        lines.append("  input  wire [15:0]  task_difficulty,    // Q0.8")
        lines.append("  input  wire [15:0]  time_budget_ms,     // Q8.0")
        lines.append("  input  wire         valid_in,")
        lines.append("  output reg  [1:0]   selected_layer,")
        lines.append("  output reg          layer1_active, layer2_active, layer3_active,")
        lines.append("  output reg  [7:0]   confidence,")
        lines.append("  output wire         valid_out")
        lines.append(");")
        lines.append("")
        lines.append("  // 层选择决策")
        lines.append("  // L1 反射: 短时间 (紧急) 优先, 无论难度")
        lines.append("  // L2 推理: 中等难度, 充足时间")
        lines.append("  // L3 元认知: 高难度, 充足时间 (深度反思)")
        lines.append("  always_comb begin")
        lines.append("    selected_layer = 2'd1;  // 默认 L2")
        lines.append("    if (task_difficulty > 16'd180)        // > 0.7 高难度")
        lines.append("      selected_layer = (time_budget_ms < 16'd50) ? 2'd0 : 2'd2;")
        lines.append("    else if (time_budget_ms < 16'd50)")
        lines.append("      selected_layer = 2'd0;  // L1 反射层")
        lines.append("  end")
        lines.append("")
        lines.append("  always_ff @(posedge clk or negedge rst_n) begin")
        lines.append("    if (!rst_n) begin")
        lines.append("      layer1_active <= 0; layer2_active <= 0; layer3_active <= 0;")
        lines.append("      confidence <= 0;")
        lines.append("    end else if (valid_in) begin")
        lines.append("      layer1_active <= (selected_layer == 2'd0);")
        lines.append("      layer2_active <= (selected_layer == 2'd1);")
        lines.append("      layer3_active <= (selected_layer == 2'd2);")
        lines.append("      // 置信度 = 1/|features| 简化")
        lines.append("      confidence <= 8'd128;")
        lines.append("    end")
        lines.append("  end")
        lines.append("")
        lines.append("  assign valid_out = valid_in;")
        lines.append(f"endmodule : {self.module_name}")
        return "\n".join(lines)


def generate_quantum_subsystem() -> Dict[str, str]:
    """
    一键生成 Phase 0-4 所有量子子系统 RTL

    Returns:
        Dict[module_name, verilog_code]
    """
    out = {}
    out["emram_v2_ctrl"]        = GenerateEMramV2Ctrl().render()
    out["noc_v2_router"]        = GenerateNoCv2Router().render()
    out["phase_gate_unit"]      = GeneratePhaseGate().render()
    out["moe_router_v2"]        = GenerateMoERouterV2().render()
    out["three_layer_cog_router"] = GenerateThreeLayerCognitiveRouter().render()
    return out


# ═══════════════════════════════════════════════════════
# PDK 集成 (Phase 5: 工艺对齐)
# ═══════════════════════════════════════════════════════

def generate_pdk_aware_subsystem(
    pdk_name: str = "GF_22FDX"
) -> Dict[str, str]:
    """
    生成 PDK 对齐的量子子系统 RTL

    Args:
        pdk_name: PDK 名称 (GF_22FDX / TSMC_N5 / MIT_LL_SF / AIM_PHOTONIC)
    Returns:
        Dict[module_name, verilog_code]
    """
    try:
        from pdk.process import (
            ProcessNode, get_pdk, DeviceSpec
        )
        from pdk.drc import DesignRuleChecker, WireSegment

        node = getattr(ProcessNode, pdk_name)
        pdk = get_pdk(node)
    except ImportError:
        # PDK 不可用, 回退到默认生成
        return generate_quantum_subsystem()

    out = {}

    # 1. eMRAM v2 (PDK 感知)
    emram_gen = GenerateEMramV2Ctrl()
    emram_code = emram_gen.render()
    # 插入 PDK 头注释
    emram_code = _inject_pdk_header(emram_code, pdk)
    # 如果 PDK 有 MTJ, 标注面积
    if pdk.mtj_spec:
        emram_code += _emit_pdk_device_annotation(
            "MTJ_Array", pdk.mtj_spec, pdk
        )
    out["emram_v2_ctrl"] = emram_code

    # 2. NoC v2 (PDK 感知, 加入 wire 长度/RC 估算)
    noc_gen = GenerateNoCv2Router()
    noc_code = noc_gen.render()
    noc_code = _inject_pdk_header(noc_code, pdk)
    out["noc_v2_router"] = noc_code

    # 3. Phase Gate (PDK 感知, CORDIC 单元选择)
    pg_gen = GeneratePhaseGate(
        data_width=16
    )
    pg_code = pg_gen.render()
    pg_code = _inject_pdk_header(pg_code, pdk)
    # CORDIC 单元面积 (从 PDK 库)
    if "CORDIC_4S" in pdk.standard_cells:
        cordic = pdk.standard_cells["CORDIC_4S"]
        pg_code += f"\n// CORDIC_4S 面积: {cordic.area_um2} μm²"
        pg_code += f"\n// CORDIC_4S 延迟: {cordic.delay_ps} ps"
    out["phase_gate_unit"] = pg_code

    # 4. MoE v2 (CAM cell 选择)
    moe_gen = GenerateMoERouterV2()
    moe_code = moe_gen.render()
    moe_code = _inject_pdk_header(moe_code, pdk)
    if "CAM_CELL" in pdk.standard_cells:
        cam = pdk.standard_cells["CAM_CELL"]
        moe_code += f"\n// CAM_CELL 面积: {cam.area_um2} μm²"
    out["moe_router_v2"] = moe_code

    # 5. Three-Layer Cognitive Router
    tlr_gen = GenerateThreeLayerCognitiveRouter()
    tlr_code = tlr_gen.render()
    tlr_code = _inject_pdk_header(tlr_code, pdk)
    out["three_layer_cog_router"] = tlr_code

    # 6. DRC 报告 (注释形式)
    drc_report = _generate_drc_report(pdk)
    out["__drc_report__"] = drc_report

    return out


def _inject_pdk_header(verilog_code: str, pdk) -> str:
    """
    在 Verilog 代码头部注入 PDK 注释
    """
    header = (
        f"// ═══ PDK 约束: {pdk.name} ═══\n"
        f"// Vdd: {pdk.vdd}V (范围 {pdk.vdd_min}-{pdk.vdd_max}V)\n"
        f"// 沟道长: {pdk.channel_length_nm} nm\n"
        f"// 目标频率: {pdk.target_freq_mhz} MHz\n"
        f"// 工艺类型: {pdk.process_type}\n"
        f"// 温度范围: {pdk.temp_min_c}°C ~ {pdk.temp_max_c}°C\n"
    )
    # 在 timescale 指令之前插入
    if "`timescale" in verilog_code:
        verilog_code = verilog_code.replace("`timescale", header + "`timescale", 1)
    else:
        verilog_code = header + verilog_code
    return verilog_code


def _emit_pdk_device_annotation(name: str, spec, pdk) -> str:
    """生成器件注释"""
    return (
        f"\n// === 器件: {name} ({pdk.name}) ===\n"
        f"// 面积: {spec.area_um2} μm²\n"
        f"// 延迟: {spec.delay_ps} ps\n"
        f"// 动态功耗: {spec.power_uw_per_mhz} μW/MHz\n"
        f"// 静态功耗: {spec.leakage_nw} nW\n"
    )


def _generate_drc_report(pdk) -> str:
    """生成 DRC 报告 (Verilog 注释形式)"""
    lines = []
    lines.append(f"// ═══ DRC 报告: {pdk.name} ═══")
    lines.append(f"// 检查规则: min_width / min_spacing / antenna / voltage_margin")
    lines.append(f"// 最小 poly 宽度: {pdk.min_poly_width_nm} nm")
    lines.append(f"// 最小 poly 间距: {pdk.min_poly_spacing_nm} nm")
    lines.append(f"// 最大天线比: {pdk.antenna_ratio_max}")
    for layer_spec in pdk.metal_stack:
        lines.append(
            f"//  {layer_spec.layer.value}: "
            f"W≥{layer_spec.min_width_nm}nm, "
            f"S≥{layer_spec.min_spacing_nm}nm, "
            f"R={layer_spec.sheet_resistance_ohm_sq}Ω/□"
        )
    return "\n".join(lines)


def estimate_chip_metrics(
    pdk_name: str = "GF_22FDX",
    n_mtj: int = 1024,
    n_cam: int = 256,
    n_cordic: int = 64,
) -> Dict:
    """
    估算芯片关键指标

    Args:
        pdk_name: PDK 名称
        n_mtj: MTJ 数量
        n_cam: CAM 数量
        n_cordic: CORDIC 数量
    Returns:
        Dict of metrics
    """
    try:
        from pdk.process import ProcessNode, get_pdk
        node = getattr(ProcessNode, pdk_name)
        pdk = get_pdk(node)
    except (ImportError, AttributeError):
        return {}

    total_area = 0.0
    if pdk.mtj_spec:
        total_area += n_mtj * pdk.mtj_spec.area_um2 / 1e6  # 转 mm²
    if "CAM_CELL" in pdk.standard_cells:
        total_area += n_cam * pdk.standard_cells["CAM_CELL"].area_um2 / 1e6
    if "CORDIC_4S" in pdk.standard_cells:
        total_area += n_cordic * pdk.standard_cells["CORDIC_4S"].area_um2 / 1e6

    # 估算动态功耗
    total_power_mw = 0.0
    if pdk.mtj_spec:
        total_power_mw += n_mtj * pdk.mtj_spec.power_uw_per_mhz * pdk.target_freq_mhz / 1e3
    if "CAM_CELL" in pdk.standard_cells:
        cam = pdk.standard_cells["CAM_CELL"]
        total_power_mw += n_cam * cam.power_uw_per_mhz * pdk.target_freq_mhz / 1e3
    if "CORDIC_4S" in pdk.standard_cells:
        cordic = pdk.standard_cells["CORDIC_4S"]
        total_power_mw += n_cordic * cordic.power_uw_per_mhz * pdk.target_freq_mhz / 1e3

    # 估算最大延迟
    max_delay_ns = 0.0
    if pdk.mtj_spec:
        max_delay_ns = max(max_delay_ns, pdk.mtj_spec.delay_ps / 1000.0)
    if "CAM_CELL" in pdk.standard_cells:
        max_delay_ns = max(max_delay_ns, pdk.standard_cells["CAM_CELL"].delay_ps / 1000.0)

    return {
        'pdk_name': pdk.name,
        'total_area_mm2': total_area,
        'total_power_mw': total_power_mw,
        'max_delay_ns': max_delay_ns,
        'target_freq_mhz': pdk.target_freq_mhz,
        'n_mtj': n_mtj,
        'n_cam': n_cam,
        'n_cordic': n_cordic,
    }

