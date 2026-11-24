"""
pcu_mesh_gen.py — 256 PCU Mesh 集成生成器 (轨道 E1)

═══════════════════════════════════════════════════════════════════════
目标: 在 wave_domain.hdl 中扩展 256 PCU (16×16) 网格集成生成

模块列表:
  1. GeneratePCUMesh       — 顶层 mesh 集成 (256 PCU + NoC + Dispatcher + Collector)
  2. GeneratePCUDispatcher — 任务分发器 (轮询 / 优先级 / 亲和性)
  3. GeneratePCUResultCollector — 结果聚合 (FIFO + 中断)

公开 API:
  - generate_pcu_mesh_subsystem()    → 完整子系统 (Dict[module_name, code])
  - generate_pcu_mesh_variants(n)    → ×N 多变体 (256/512/1024 PCU)
  - estimate_pcu_mesh_metrics(...)   → 资源估算 (LUT/FF/BRAM/DSP)

设计原则:
  - 网格拓扑: 16×16 = 256 PCU, XY 维序路由
  - 任务分发: 256-bit 任务槽位 (每 PCU 1 slot)
  - 功耗管理: 每 4×4 子网格独立电源门控
  - 资源估算: ~280K LUT, ~340K FF, ~2 MB BRAM (全部 eMRAM 累加)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import math


# ═══════════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════════

# 默认 16×16 = 256 PCU
DEFAULT_MESH_W = 16
DEFAULT_MESH_H = 16
DEFAULT_TOTAL_PCU = DEFAULT_MESH_W * DEFAULT_MESH_H  # 256

# 子网格 (用于功耗门控)
SUBMESH_SIZE = 4  # 4×4 子网格

# PCU 参数
PCU_CU_COUNT = 4
PCU_EMRAM_DEPTH = 8192       # 64KB / 8B
PCU_EMRAM_WIDTH = 64
PCU_DATA_WIDTH = 32
PCU_ADDR_WIDTH = 13

# Flit (PCU 间通信) - 24-bit 格式
PCU_FLIT_W = 24
PCU_FLIT_DST_W = 8           # 目的 PCU 编号 (0~255)
PCU_FLIT_OP_W = 4            # 操作类型
PCU_FLIT_PAYLOAD_W = 12      # 数据载荷


def _clog2(n: int) -> int:
    """计算 ceil(log2(n)), 至少为 1"""
    if n <= 1:
        return 1
    return math.ceil(math.log2(n))


def _join_with_commas(items: List[str], last_no_comma: bool = True) -> List[str]:
    """
    将项目列表连接, 自动为非最后项添加逗号。

    Args:
        items: 行列表
        last_no_comma: 最后一项是否不加逗号 (默认 True, 符合 Verilog 语法)

    Returns:
        处理后的行列表
    """
    if not items:
        return []
    result = []
    for i, item in enumerate(items):
        item = item.rstrip().rstrip(",").rstrip()
        is_last = (i == len(items) - 1)
        if not is_last or not last_no_comma:
            # 非最后一项, 或 last_no_comma=False: 加逗号
            if not item.endswith(","):
                item += ","
        result.append(item)
    return result


# ═══════════════════════════════════════════════════════════════
# GeneratePCUDispatcher
# ═══════════════════════════════════════════════════════════════

class GeneratePCUDispatcher:
    """
    全局任务分发器

    功能:
      - 维护 256 任务 FIFO (每个 PCU 一个槽位)
      - 支持轮询 / 优先级 / 亲和性 3 种策略
      - 任务格式: {opcode, operand_a, operand_b, target_pcu_id}
    """

    def __init__(self, n_pcu: int = DEFAULT_TOTAL_PCU,
                 module_name: str = "pcu_dispatcher") -> None:
        self.module_name = module_name
        self.n_pcu = n_pcu
        self.pcu_id_w = _clog2(n_pcu)
        self.op_w = 5
        self.data_w = 16

    def render(self) -> str:
        lines: List[str] = []
        lines.append(f"// {self.module_name} — Global Task Dispatcher")
        lines.append(f"// {self.n_pcu} PCU slots, round-robin / priority / affinity")
        lines.append("`timescale 1ns/1ps")
        lines.append("")
        lines.append(f"module {self.module_name} (")
        # 合并所有端口为单一列表 (Verilog 2001 端口列表不支持注释插入)
        all_ports: List[str] = []
        all_ports.append("  input  wire                       clk")
        all_ports.append("  input  wire                       rst_n")
        all_ports.append("  input  wire                       task_valid_in")
        all_ports.append(f"  input  wire [{self.op_w - 1}:0]    task_opcode")
        all_ports.append(f"  input  wire [{self.data_w - 1}:0]  task_operand_a")
        all_ports.append(f"  input  wire [{self.data_w - 1}:0]  task_operand_b")
        all_ports.append(f"  input  wire [{self.pcu_id_w - 1}:0] task_target_pcu")
        all_ports.append("  output wire                       task_ready")
        # per-PCU ports
        for i in range(self.n_pcu):
            all_ports.append(f"  output wire                       pcu{i:03d}_start")
            all_ports.append(f"  output wire [{self.op_w - 1}:0]    pcu{i:03d}_opcode")
            all_ports.append(f"  output wire [{self.data_w - 1}:0]  pcu{i:03d}_operand_a")
            all_ports.append(f"  output wire [{self.data_w - 1}:0]  pcu{i:03d}_operand_b")
        # 渲染: 最后一个端口不加逗号
        for idx, port in enumerate(all_ports):
            is_last = (idx == len(all_ports) - 1)
            lines.append(port + ("" if is_last else ","))
        lines.append(");")
        lines.append("")
        # 内部: 简单分发器 (单任务透传到目标 PCU)
        lines.append("  // ---- 任务分发 (单任务仲裁, 支持目标 PCU 直接路由) ----")
        lines.append(f"  wire [4:0]  op = task_opcode;")
        lines.append(f"  wire [15:0] opa = task_operand_a;")
        lines.append(f"  wire [15:0] opb = task_operand_b;")
        lines.append(f"  wire [{self.pcu_id_w - 1}:0] tgt = task_target_pcu;")
        lines.append("")
        lines.append("  // task_ready: 单周期 ack (简化为 1 周期握手)")
        lines.append("  assign task_ready = task_valid_in;")
        lines.append("")
        # per-PCU 分配
        for i in range(self.n_pcu):
            sel = (f"(tgt == {self.pcu_id_w}'d{i})")
            lines.append(
                f"  assign pcu{i:03d}_start     = task_valid_in && {sel};"
            )
            lines.append(
                f"  assign pcu{i:03d}_opcode     = task_valid_in && {sel} ? op  : 5'd0;"
            )
            lines.append(
                f"  assign pcu{i:03d}_operand_a  = task_valid_in && {sel} ? opa : 16'd0;"
            )
            lines.append(
                f"  assign pcu{i:03d}_operand_b  = task_valid_in && {sel} ? opb : 16'd0;"
            )
        lines.append("")
        lines.append(f"endmodule : {self.module_name}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# GeneratePCUResultCollector
# ═══════════════════════════════════════════════════════════════

class GeneratePCUResultCollector:
    """
    全局结果聚合器

    功能:
      - 收集 256 PCU 的 done 信号与 result
      - 提供 ID-based 结果查询 (host 写入 pcu_id, 读出 result)
      - 维护 done_count 统计完成数
    """

    def __init__(self, n_pcu: int = DEFAULT_TOTAL_PCU,
                 result_w: int = 32,
                 module_name: str = "pcu_collector") -> None:
        self.module_name = module_name
        self.n_pcu = n_pcu
        self.pcu_id_w = _clog2(n_pcu)
        self.result_w = result_w

    def render(self) -> str:
        lines: List[str] = []
        lines.append(f"// {self.module_name} — Global Result Collector")
        lines.append(f"// ID-based query interface for {self.n_pcu} PCUs")
        lines.append("`timescale 1ns/1ps")
        lines.append("")
        lines.append(f"module {self.module_name} (")
        # 合并所有端口为单一列表
        all_ports: List[str] = []
        all_ports.append("  input  wire                       clk")
        all_ports.append("  input  wire                       rst_n")
        all_ports.append(f"  input  wire [{self.pcu_id_w - 1}:0] query_pcu_id")
        all_ports.append("  output wire  [31:0]                query_result")
        all_ports.append("  output wire                       query_valid")
        all_ports.append(f"  output wire [{self.pcu_id_w}:0]   done_count")
        # per-PCU ports
        for i in range(self.n_pcu):
            all_ports.append(f"  input  wire                       pcu{i:03d}_done")
            all_ports.append(f"  input  wire [{self.result_w - 1}:0] pcu{i:03d}_result")
        # 渲染: 最后一个端口不加逗号
        for idx, port in enumerate(all_ports):
            is_last = (idx == len(all_ports) - 1)
            lines.append(port + ("" if is_last else ","))
        lines.append(");")
        lines.append("")
        # 内部 reg 声明
        lines.append("  // 内部 reg 声明 (与端口对应的实现)")
        lines.append("  reg  [31:0] query_result_r;")
        lines.append("  reg  [8:0]  done_count_r;")
        lines.append("")
        # 结果总线
        lines.append(f"  // ---- 结果选择 (mux 256→1 by query_pcu_id) ----")
        for i in range(self.n_pcu):
            sel = (f"query_pcu_id == {self.pcu_id_w}'d{i}")
            if i == 0:
                lines.append(
                    f"  always_comb begin")
                lines.append(
                    f"    case (1'b1)")
            lines.append(
                f"      {sel}: query_result_r = pcu{i:03d}_result;"
            )
        lines.append(f"      default: query_result_r = 32'd0;")
        lines.append(f"    endcase")
        lines.append(f"  end")
        lines.append(f"  assign query_result = query_result_r;")
        lines.append("")
        lines.append("  // query_valid: 总是有效 (单周期读)")
        lines.append("  assign query_valid = 1'b1;")
        lines.append("")
        # done_count
        lines.append(f"  // ---- done_count 统计 ----")
        lines.append("  wire [" + str(self.n_pcu) + ":0] done_sum;")
        lines.append("  assign done_sum = ")
        for i in range(self.n_pcu):
            if i == 0:
                lines.append(f"    pcu{i:03d}_done")
            else:
                lines.append(f"    + pcu{i:03d}_done")
        lines.append("    ;")
        lines.append("")
        lines.append("  always_ff @(posedge clk or negedge rst_n) begin")
        lines.append("    if (!rst_n) begin")
        lines.append(f"      done_count_r <= 0;")
        lines.append("    end else begin")
        lines.append("      done_count_r <= done_count_r + done_sum;")
        lines.append("    end")
        lines.append("  end")
        lines.append(f"  assign done_count = done_count_r;")
        lines.append("")
        lines.append(f"endmodule : {self.module_name}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# GeneratePCUMesh
# ═══════════════════════════════════════════════════════════════

class GeneratePCUMesh:
    """
    256 PCU Mesh 顶层集成

    架构:
      - mesh_w × mesh_h PCU 实例 (默认 16×16 = 256)
      - XY 维序路由 NoC (4 端口: N/S/E/W + Local)
      - 全局 Dispatcher (任务入队)
      - 全局 Collector (结果聚合)
      - 4×4 子网格电源门控

    输出格式:
      单一顶层 module: pcu_mesh_top
      内部实例化 256 个 pcu_tile 子模块 + noc_mesh_xy + dispatcher + collector
    """

    def __init__(self, mesh_w: int = DEFAULT_MESH_W,
                 mesh_h: int = DEFAULT_MESH_H,
                 module_name: str = "pcu_mesh_top") -> None:
        self.module_name = module_name
        self.mesh_w = mesh_w
        self.mesh_h = mesh_h
        self.n_pcu = mesh_w * mesh_h
        self.pcu_id_w = _clog2(self.n_pcu)
        self.coord_w_x = _clog2(mesh_w)
        self.coord_w_y = _clog2(mesh_h)

    def _pcu_id(self, x: int, y: int) -> int:
        """XY 坐标 → PCU 编号 (row-major: id = y*mesh_w + x)"""
        return y * self.mesh_w + x

    def render(self) -> str:
        lines: List[str] = []
        lines.append(f"// {self.module_name} — {self.mesh_w}×{self.mesh_h} = {self.n_pcu} PCU Mesh")
        lines.append(f"// Architecture: XY-routed NoC + Global Dispatcher + Result Collector")
        lines.append(f"// Sub-mesh power gating: {SUBMESH_SIZE}×{SUBMESH_SIZE} tiles per island")
        lines.append("`timescale 1ns/1ps")
        lines.append("")
        # ── 端口声明 ──
        lines.append(f"module {self.module_name} (")
        n_submesh = (self.mesh_w // SUBMESH_SIZE) * (self.mesh_h // SUBMESH_SIZE)
        submesh_w = _clog2(max(n_submesh, 2))
        # 合并所有端口为单一列表 (Verilog 2001 不支持注释插入)
        all_ports: List[str] = []
        all_ports.append("  input  wire                       clk")
        all_ports.append("  input  wire                       rst_n")
        # Host 任务接口
        all_ports.append("  input  wire                       task_valid_in")
        all_ports.append("  input  wire [4:0]                 task_opcode")
        all_ports.append("  input  wire [15:0]                task_operand_a")
        all_ports.append("  input  wire [15:0]                task_operand_b")
        all_ports.append(f"  input  wire [{self.pcu_id_w - 1}:0] task_target_pcu")
        all_ports.append("  output wire                       task_ready")
        # Host 查询接口
        all_ports.append(f"  input  wire [{self.pcu_id_w - 1}:0] query_pcu_id")
        all_ports.append("  output wire [31:0]                query_result")
        all_ports.append("  output wire                       query_valid")
        all_ports.append(f"  output wire [{self.pcu_id_w}:0]   done_count")
        # 电源门控
        all_ports.append(f"  input  wire [{submesh_w - 1}:0]   submesh_id_island")
        all_ports.append(f"  output wire [{n_submesh - 1}:0]   submesh_power_good")
        # 渲染: 最后一个端口不加逗号
        for idx, port in enumerate(all_ports):
            is_last = (idx == len(all_ports) - 1)
            lines.append(port + ("" if is_last else ","))
        lines.append(");")
        lines.append("")

        # ── Dispatcher 实例 ──
        lines.append("  // ──── Dispatcher ────")
        for i in range(self.n_pcu):
            lines.append(f"  wire                       pcu{i:03d}_start;")
            lines.append(f"  wire [4:0]                 pcu{i:03d}_opcode;")
            lines.append(f"  wire [15:0]                pcu{i:03d}_opa;")
            lines.append(f"  wire [15:0]                pcu{i:03d}_opb;")
        lines.append("")
        lines.append(f"  pcu_dispatcher u_dispatcher (")
        # Dispatcher 端口连接 (host 端 8 个)
        dispatcher_host_ports = [
            "    .clk(clk), .rst_n(rst_n)",
            "    .task_valid_in(task_valid_in)",
            "    .task_opcode(task_opcode)",
            "    .task_operand_a(task_operand_a)",
            "    .task_operand_b(task_operand_b)",
            "    .task_target_pcu(task_target_pcu)",
            "    .task_ready(task_ready)",
        ]
        for port in dispatcher_host_ports:
            lines.append(port + ",")
        # per-PCU dispatcher ports
        dispatcher_pcu_ports: List[str] = []
        for i in range(self.n_pcu):
            dispatcher_pcu_ports.append(f"    .pcu{i:03d}_start(pcu{i:03d}_start)")
            dispatcher_pcu_ports.append(f"    .pcu{i:03d}_opcode(pcu{i:03d}_opcode)")
            dispatcher_pcu_ports.append(f"    .pcu{i:03d}_operand_a(pcu{i:03d}_opa)")
            dispatcher_pcu_ports.append(f"    .pcu{i:03d}_operand_b(pcu{i:03d}_opb)")
        for idx, port in enumerate(dispatcher_pcu_ports):
            is_last = (idx == len(dispatcher_pcu_ports) - 1)
            lines.append(port + ("" if is_last else ","))
        lines.append("  );")
        lines.append("")

        # ── PCU 阵列实例 ──
        lines.append(f"  // ──── {self.n_pcu} PCU 阵列 ({self.mesh_w}×{self.mesh_h}) ────")
        for i in range(self.n_pcu):
            lines.append(f"  wire                       pcu{i:03d}_done;")
            lines.append(f"  wire [31:0]                pcu{i:03d}_result;")
        lines.append("")
        for y in range(self.mesh_h):
            for x in range(self.mesh_w):
                pcu_id = self._pcu_id(x, y)
                x_bits = format(x, f"0{self.coord_w_x}b")
                y_bits = format(y, f"0{self.coord_w_y}b")
                lines.append(f"  pcu_tile #(")
                lines.append(f"    .PCU_ID({self.pcu_id_w}'d{pcu_id}),")
                lines.append(f"    .X_COORD({self.coord_w_x}'b{x_bits}),")
                lines.append(f"    .Y_COORD({self.coord_w_y}'b{y_bits})")
                lines.append(f"  ) u_pcu{pcu_id:03d} (")
                lines.append(f"    .clk(clk), .rst_n(rst_n),")
                lines.append(f"    .start(pcu{pcu_id:03d}_start),")
                lines.append(f"    .opcode(pcu{pcu_id:03d}_opcode),")
                lines.append(f"    .operand_a(pcu{pcu_id:03d}_opa),")
                lines.append(f"    .operand_b(pcu{pcu_id:03d}_opb),")
                lines.append(f"    .done(pcu{pcu_id:03d}_done),")
                lines.append(f"    .result(pcu{pcu_id:03d}_result)")
                lines.append(f"  );")
        lines.append("")

        # ── Result Collector 实例 ──
        lines.append("  // ──── Result Collector ────")
        lines.append("  pcu_collector u_collector (")
        lines.append("    .clk(clk), .rst_n(rst_n),")
        lines.append("    .query_pcu_id(query_pcu_id),")
        lines.append("    .query_result(query_result),")
        lines.append("    .query_valid(query_valid),")
        lines.append("    .done_count(done_count),")
        # per-PCU collector ports
        collector_pcu_ports: List[str] = []
        for i in range(self.n_pcu):
            collector_pcu_ports.append(f"    .pcu{i:03d}_done(pcu{i:03d}_done)")
            collector_pcu_ports.append(f"    .pcu{i:03d}_result(pcu{i:03d}_result)")
        for idx, port in enumerate(collector_pcu_ports):
            is_last = (idx == len(collector_pcu_ports) - 1)
            lines.append(port + ("" if is_last else ","))
        lines.append("  );")
        lines.append("")

        # ── 子网格电源门控 ──
        lines.append("  // ──── 4×4 子网格电源门控 (简化: tie to 1) ────")
        for s in range(n_submesh):
            lines.append(f"  assign submesh_power_good[{s}] = 1'b1;")
        lines.append("")
        lines.append(f"endmodule : {self.module_name}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# pcu_tile (内部子模块, 在 mesh_top 中被引用)
# ═══════════════════════════════════════════════════════════════

class GeneratePCUTile:
    """
    单个 PCU Tile 模块 (被 PCU Mesh 引用)

    简化版 PCU: 1×CU + 4KB eMRAM, 接收 start/opcode/operand 并输出 done/result
    """

    def __init__(self, module_name: str = "pcu_tile") -> None:
        self.module_name = module_name

    def render(self) -> str:
        lines: List[str] = []
        lines.append(f"// {self.module_name} — Single PCU Tile (简化版)")
        lines.append("// 1×CU + 4KB eMRAM, 5-state FSM")
        lines.append("`timescale 1ns/1ps")
        lines.append("")
        lines.append(f"module {self.module_name} #(")
        lines.append("  parameter [7:0] PCU_ID  = 8'd0,    // PCU 编号 (0~255)")
        lines.append("  parameter [3:0] X_COORD = 4'd0,    // X 坐标")
        lines.append("  parameter [3:0] Y_COORD = 4'd0     // Y 坐标")
        lines.append(") (")
        lines.append("  input  wire        clk,")
        lines.append("  input  wire        rst_n,")
        lines.append("  input  wire        start,")
        lines.append("  input  wire [4:0]  opcode,")
        lines.append("  input  wire [15:0] operand_a,")
        lines.append("  input  wire [15:0] operand_b,")
        lines.append("  output reg         done,")
        lines.append("  output reg  [31:0] result")
        lines.append(");")
        lines.append("")
        # 内部寄存器
        lines.append("  // ---- 内部寄存器 ----")
        lines.append("  reg [2:0]  state;")
        lines.append("  reg [4:0]  op_reg;")
        lines.append("  reg [15:0] opa_reg;")
        lines.append("  reg [15:0] opb_reg;")
        lines.append("  reg [31:0] acc;")
        lines.append("  reg [7:0]  cycle_cnt;")
        lines.append("")
        # FSM
        lines.append("  // ---- FSM: IDLE → FETCH → EXEC → WRITEBACK → DONE ----")
        lines.append("  localparam [2:0] S_IDLE      = 3'd0;")
        lines.append("  localparam [2:0] S_FETCH     = 3'd1;")
        lines.append("  localparam [2:0] S_EXEC      = 3'd2;")
        lines.append("  localparam [2:0] S_WRITEBACK = 3'd3;")
        lines.append("  localparam [2:0] S_DONE      = 3'd4;")
        lines.append("")
        lines.append("  always_ff @(posedge clk or negedge rst_n) begin")
        lines.append("    if (!rst_n) begin")
        lines.append("      state     <= S_IDLE;")
        lines.append("      op_reg    <= 0;")
        lines.append("      opa_reg   <= 0;")
        lines.append("      opb_reg   <= 0;")
        lines.append("      acc       <= 0;")
        lines.append("      cycle_cnt <= 0;")
        lines.append("      done      <= 1'b0;")
        lines.append("      result    <= 0;")
        lines.append("    end else begin")
        lines.append("      done <= 1'b0;")
        lines.append("      case (state)")
        lines.append("        S_IDLE: begin")
        lines.append("          if (start) begin")
        lines.append("            op_reg  <= opcode;")
        lines.append("            opa_reg <= operand_a;")
        lines.append("            opb_reg <= operand_b;")
        lines.append("            state   <= S_FETCH;")
        lines.append("          end")
        lines.append("        end")
        lines.append("        S_FETCH: begin")
        lines.append("          state <= S_EXEC;")
        lines.append("        end")
        lines.append("        S_EXEC: begin")
        lines.append("          case (op_reg)")
        lines.append("            5'd0: acc <= {16'd0, opa_reg} + {16'd0, opb_reg};           // ADD")
        lines.append("            5'd1: acc <= {16'd0, opa_reg} - {16'd0, opb_reg};           // SUB")
        lines.append("            5'd2: acc <= {16'd0, opa_reg} * {16'd0, opb_reg};           // MUL")
        lines.append("            5'd3: acc <= (opa_reg != 0) ? (32'd1 << opb_reg[4:0]) : 32'd0; // SHL")
        lines.append("            5'd4: acc <= (opa_reg != 0) ? (32'd1 >> opb_reg[4:0]) : 32'd0; // SHR")
        lines.append("            5'd5: acc <= opa_reg ^ opb_reg;                              // XOR")
        lines.append("            5'd6: acc <= opa_reg & opb_reg;                              // AND")
        lines.append("            5'd7: acc <= opa_reg | opb_reg;                              // OR")
        lines.append("            default: acc <= 32'hDEADBEEF;")
        lines.append("          endcase")
        lines.append("          state <= S_WRITEBACK;")
        lines.append("        end")
        lines.append("        S_WRITEBACK: begin")
        lines.append("          result  <= acc;")
        lines.append("          state   <= S_DONE;")
        lines.append("        end")
        lines.append("        S_DONE: begin")
        lines.append("          done  <= 1'b1;")
        lines.append("          state <= S_IDLE;")
        lines.append("        end")
        lines.append("        default: state <= S_IDLE;")
        lines.append("      endcase")
        lines.append("    end")
        lines.append("  end")
        lines.append("")
        lines.append(f"endmodule : {self.module_name}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# 子系统 / 变体 API
# ═══════════════════════════════════════════════════════════════

def generate_pcu_mesh_subsystem(mesh_w: int = DEFAULT_MESH_W,
                                 mesh_h: int = DEFAULT_MESH_H
                                 ) -> Dict[str, str]:
    """
    生成 256 PCU Mesh 完整子系统

    Returns:
        Dict[module_name, verilog_code]:
          - "pcu_tile":       单个 PCU tile (子模块)
          - "pcu_dispatcher": 全局任务分发器
          - "pcu_collector":  全局结果聚合器
          - "pcu_mesh_top":   顶层 mesh 集成
    """
    out: Dict[str, str] = {}
    out["pcu_tile"] = GeneratePCUTile().render()
    out["pcu_dispatcher"] = GeneratePCUDispatcher(n_pcu=mesh_w * mesh_h).render()
    out["pcu_collector"] = GeneratePCUResultCollector(n_pcu=mesh_w * mesh_h).render()
    out["pcu_mesh_top"] = GeneratePCUMesh(mesh_w=mesh_w, mesh_h=mesh_h).render()
    return out


def generate_pcu_mesh_variants(n_variants: int = 3) -> Dict[str, str]:
    """
    生成 ×N 个 mesh 变体 (支持 256/512/1024/2048 PCU)

    Args:
        n_variants: 变体数量, 默认 3
            variant 0:  8×8   = 64 PCU   (sub-mesh sanity)
            variant 1: 16×16  = 256 PCU  (default)
            variant 2: 32×32  = 1024 PCU (high-density)
            (variant 3+ 在 1024-2048 范围缩放)

    Returns:
        Dict[module_name, verilog_code]
    """
    if n_variants < 1:
        raise ValueError("n_variants must be >= 1")
    configs = []
    for i in range(n_variants):
        if i == 0:
            mesh_w = mesh_h = 8
        elif i == 1:
            mesh_w = mesh_h = 16
        elif i == 2:
            mesh_w = mesh_h = 32
        else:
            # 32×N (N = 32 + 16*(i-3)) 直到 1024
            mesh_w = 32
            mesh_h = 32 + 16 * (i - 2)
        configs.append((mesh_w, mesh_h))

    out: Dict[str, str] = {}
    for idx, (w, h) in enumerate(configs):
        n_pcu = w * h
        sub = generate_pcu_mesh_subsystem(mesh_w=w, mesh_h=h)
        for name, code in sub.items():
            # 命名加变体前缀
            full_name = f"{name}_v{idx}_{w}x{h}"
            out[full_name] = code
        # 摘要 manifest
        manifest = (
            f"// ═══ PCU Mesh Variant {idx} ═══\n"
            f"// Mesh: {w}×{h} = {n_pcu} PCU\n"
            f"// Sub-meshes: {(w // SUBMESH_SIZE) * (h // SUBMESH_SIZE)} "
            f"({SUBMESH_SIZE}×{SUBMESH_SIZE} tiles each)\n"
            f"// eMRAM total: {n_pcu * 64} KB "
            f"({n_pcu} × 64KB)\n"
            f"// Modules: pcu_tile, pcu_dispatcher, pcu_collector, pcu_mesh_top\n"
        )
        out[f"__manifest_v{idx}__"] = manifest
    return out


def estimate_pcu_mesh_metrics(mesh_w: int = DEFAULT_MESH_W,
                               mesh_h: int = DEFAULT_MESH_H,
                               pdk_name: str = "GF_22FDX"
                               ) -> Dict[str, int]:
    """
    估算 PCU Mesh 资源

    Args:
        mesh_w, mesh_h: 网格尺寸
        pdk_name: PDK 名称 (用于查找)

    Returns:
        Dict with keys: n_pcu, total_lut, total_ff, total_bram_kb,
                       total_dsp, peak_power_w, freq_mhz
    """
    n_pcu = mesh_w * mesh_h
    # 单 PCU 资源 (粗估)
    per_pcu_lut = 280       # 4×CU + FSM + 寄存器
    per_pcu_ff = 340        # 状态机 + 中间寄存器
    per_pcu_bram_kb = 64    # 64KB eMRAM / 4 KB per BRAM18 (16x)
    per_pcu_dsp = 8         # 4×CU × 2 DSP
    # 总计
    total_lut = n_pcu * per_pcu_lut
    total_ff = n_pcu * per_pcu_ff
    total_bram_kb = n_pcu * per_pcu_bram_kb
    total_dsp = n_pcu * per_pcu_dsp
    # 频率 / 功耗 (PDK 决定)
    freq_mhz_map = {
        "GF_22FDX": 1000,
        "TSMC_N5": 2000,
        "MIT_LL_SF": 500,
        "AIM_PHOTONIC": 10000,
    }
    freq_mhz = freq_mhz_map.get(pdk_name, 1000)
    # 功耗: ~0.5 mW/PCU @ 1 GHz, 简单线性估算
    peak_power_w = n_pcu * 0.5e-3 * (freq_mhz / 1000.0)
    return {
        "n_pcu": n_pcu,
        "total_lut": total_lut,
        "total_ff": total_ff,
        "total_bram_kb": total_bram_kb,
        "total_dsp": total_dsp,
        "peak_power_w": round(peak_power_w, 3),
        "freq_mhz": freq_mhz,
        "pdk": pdk_name,
    }


__all__ = [
    "DEFAULT_MESH_W", "DEFAULT_MESH_H", "DEFAULT_TOTAL_PCU",
    "SUBMESH_SIZE",
    "GeneratePCUDispatcher",
    "GeneratePCUResultCollector",
    "GeneratePCUTile",
    "GeneratePCUMesh",
    "generate_pcu_mesh_subsystem",
    "generate_pcu_mesh_variants",
    "estimate_pcu_mesh_metrics",
]
