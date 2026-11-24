"""
test_hdl.py — WeaveSummer wave_domain HDL 综合模块单元测试

运行: python -m pytest wave_domain/wave_domain/tests/test_hdl.py -v -s
"""

import os
import re
import sys
import tempfile
import pytest

# 让 wave_domain 包可被 import
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WAVE_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
if WAVE_ROOT not in sys.path:
    sys.path.insert(0, WAVE_ROOT)

from wave_domain.hdl import (
    VerilogGenerator,
    PCUModuleSpec,
    GenerateTestbench,
    ModuleSpec,
    PortSpec,
    PortDir,
    RegSpec,
    WireSpec,
    StateMachineSpec,
    FIFOSpec,
    MemorySpec,
    ArithmeticSpec,
    XilinxProject,
    TimingConstraints,
    ResourceEstimation,
    PowerEstimation,
    FmaxEstimation,
    FPGA_TARGETS,
    TimingReport,
    PipelineInsertion,
    Retiming,
    FanoutOptimization,
    Constrain,
    MultiClockDomain,
)


# ═══════════════════════════════════════════════════════
# 1. test_verilog_module_generation
# ═══════════════════════════════════════════════════════

def test_verilog_module_generation(capsys):
    """测试基本模块生成"""
    spec = ModuleSpec(
        name="simple_alu",
        ports=[
            PortSpec("clk"),
            PortSpec("rst_n"),
            PortSpec("a", width=8),
            PortSpec("b", width=8),
            PortSpec("op", width=3),
            PortSpec("y", width=8, direction=PortDir.OUTPUT),
        ],
        regs=[
            RegSpec("acc", width=8, reset_value=0),
        ],
        body=[
            "  // 简单 ALU",
            "  always_comb begin",
            "    case (op)",
            "      3'd0: y = a + b;",
            "      3'd1: y = a - b;",
            "      3'd2: y = a & b;",
            "      3'd3: y = a | b;",
            "      default: y = 0;",
            "    endcase",
            "  end",
        ],
    )
    gen = VerilogGenerator()
    verilog = gen.render(spec)
    print("\n=== Generated simple_alu ===")
    print(verilog)
    # 基本检查
    assert "module simple_alu" in verilog
    assert "endmodule" in verilog
    assert "input  clk" in verilog or "input clk" in verilog
    assert "output [7:0] y" in verilog
    assert "always_comb" in verilog
    assert "always_ff" not in verilog  # 本测试无时钟进程
    # 语法检查
    ok, issues = VerilogGenerator.basic_check(verilog)
    assert ok, f"Syntax check failed: {issues}"
    print("OK: simple_alu generated and syntax-checked.")


# ═══════════════════════════════════════════════════════
# 2. test_pcu_verilog_generation
# ═══════════════════════════════════════════════════════

def test_pcu_verilog_generation(capsys):
    """测试 PCU RTL 生成"""
    pcu = PCUModuleSpec(
        name="pcu_top",
        cu_count=4,
        emram_depth=8192,
        emram_width=64,
        weight_init="watt_h4.hex",
    )
    gen = VerilogGenerator()
    verilog = gen.render_pcu(pcu)
    print("\n=== Generated PCU (first 60 lines) ===")
    for line in verilog.splitlines()[:60]:
        print(line)
    # 断言
    assert "module pcu_top" in verilog
    assert "opcode" in verilog
    assert "emram" in verilog
    assert "state" in verilog
    assert "main_state" in verilog or "main_state," in verilog
    assert "FSM" in verilog or "fsm" in verilog.lower() or "main_state" in verilog
    assert "$readmemh" in verilog  # 权重初始化
    assert "watt_h4.hex" in verilog
    ok, issues = VerilogGenerator.basic_check(verilog)
    assert ok, f"PCU syntax check failed: {issues}"
    print("OK: PCU Verilog generated.")


# ═══════════════════════════════════════════════════════
# 3. test_emram_verilog
# ═══════════════════════════════════════════════════════

def test_emram_verilog(capsys):
    """测试 eMRAM 模块生成 (带 init)"""
    emram = MemorySpec(
        name="emram",
        width=64,
        depth=8192,
        init_file="emram_init.hex",
    )
    spec = ModuleSpec(
        name="emram_wrapper",
        ports=[
            PortSpec("clk"),
            PortSpec("addr", width=13),
            PortSpec("wdata", width=64),
            PortSpec("we"),
            PortSpec("rdata", width=64, direction=PortDir.OUTPUT),
        ],
        memory=emram,
    )
    gen = VerilogGenerator()
    verilog = gen.render(spec)
    print("\n=== eMRAM wrapper ===")
    print(verilog)
    assert "module emram_wrapper" in verilog
    assert "reg [63:0] emram" in verilog
    assert "$readmemh" in verilog
    assert "emram_init.hex" in verilog
    assert "[12:0] addr" in verilog or "addr" in verilog
    print("OK: eMRAM module generated with init file.")


# ═══════════════════════════════════════════════════════
# 4. test_testbench_generation
# ═══════════════════════════════════════════════════════

def test_testbench_generation(capsys):
    """测试 testbench 生成"""
    dut_ports = [
        PortSpec("clk"),
        PortSpec("rst_n"),
        PortSpec("start"),
        PortSpec("a", width=8),
        PortSpec("b", width=8),
        PortSpec("y", width=8, direction=PortDir.OUTPUT),
    ]
    tb = GenerateTestbench("simple_alu", dut_ports)
    tb.clock_period_ns = 10.0
    tb.reset_cycles = 4
    tb.sim_cycles = 50
    tb.add_stimulus("a = 8'h05; b = 8'h03; start = 1; #20; start = 0;")
    tb.add_stimulus("a = 8'h0A; b = 8'h02; start = 1; #20; start = 0;")
    tb.add_check("if (y !== 8'h08) $display(\"[TB] CHECK FAILED y=%h\", y);")
    tb.add_check("else $display(\"[TB] check ok\");")
    verilog = tb.render()
    print("\n=== Testbench ===")
    print(verilog)
    assert "module tb" in verilog
    assert "endmodule" in verilog
    assert "always #5 clk = ~clk" in verilog
    assert "$dumpfile" in verilog
    assert "$dumpvars" in verilog
    assert "apply_reset" in verilog
    assert "start = 1" in verilog
    assert "simple_alu dut" in verilog
    ok, _ = VerilogGenerator.basic_check(verilog)
    assert ok
    print("OK: testbench generated.")


# ═══════════════════════════════════════════════════════
# 5. test_xilinx_project
# ═══════════════════════════════════════════════════════

def test_xilinx_project(capsys):
    """测试 Vivado 工程文件生成"""
    proj = XilinxProject(
        project_name="wave_pcu_proto",
        target="zynq-7020",
        top_module="pcu_top",
    )
    proj.add_source("pcu_top.v")
    proj.add_source("emram_wrapper.v")
    proj.add_include("include/")
    proj.constraints.false_paths.append("-from [get_pins pcu_top/state_reg[3]]")
    proj.constraints.multi_cycle_paths.append(("-from [get_pins pcu_top/cu0_acc_reg]", 2))
    xpr = proj.render_xpr()
    xdc = proj.render_xdc()
    print("\n=== .xpr ===")
    print(xpr)
    print("\n=== .xdc ===")
    print(xdc)
    assert "xc7z020clg400-1" in xpr
    assert "pcu_top" in xpr
    assert "pcu_top.v" in xpr
    assert "wave_pcu_proto" in xpr
    assert "create_clock" in xdc
    assert "set_false_path" in xdc
    assert "set_multicycle_path" in xdc

    # 实际写入临时目录
    with tempfile.TemporaryDirectory() as td:
        xpr_p, xdc_p = proj.write_project(td)
        assert os.path.exists(xpr_p)
        assert os.path.exists(xdc_p)
        print(f"OK: project files written to {td}")
    print("OK: Vivado project generated.")


# ═══════════════════════════════════════════════════════
# 6. test_resource_estimation
# ═══════════════════════════════════════════════════════

def test_resource_estimation(capsys):
    """测试资源估算"""
    rep = ResourceEstimation.estimate_from_pcu(cu_count=4, emram_kb=64)
    print("\n=== Resource report (PCU 4×CU + 64KB eMRAM) ===")
    print(rep.to_dict())
    util = rep.utilization(FPGA_TARGETS["zynq-7020"])
    print("Utilization on Zynq-7020:", util)
    assert rep.luts > 0
    assert rep.flip_flops > 0
    assert rep.bram_36k >= 2  # 64KB = ~2 BRAM_36K
    assert rep.dsps == 4 * 4   # cu_count * mul_per_cu
    assert util["LUT_pct"] < 100.0
    print("OK: resource estimation.")


# ═══════════════════════════════════════════════════════
# 7. test_power_estimation
# ═══════════════════════════════════════════════════════

def test_power_estimation(capsys):
    """测试功耗估算"""
    res = ResourceEstimation.estimate_from_pcu(cu_count=4, emram_kb=64)
    target = FPGA_TARGETS["zynq-7020"]
    rep = PowerEstimation.estimate(res, target, activity_factor=0.15, freq_mhz=200.0)
    print("\n=== Power report ===")
    print(rep.breakdown())
    assert rep.static_mw > 0
    assert rep.dynamic_mw > 0
    assert rep.total_mw > rep.static_mw
    # 频率加倍 -> 动态功耗加倍
    rep2 = PowerEstimation.estimate(res, target, activity_factor=0.15, freq_mhz=400.0)
    assert rep2.dynamic_mw > rep.dynamic_mw
    print("OK: power estimation.")


# ═══════════════════════════════════════════════════════
# 8. test_timing_report
# ═══════════════════════════════════════════════════════

def test_timing_report(capsys):
    """测试 WNS / TNS / Fmax 计算"""
    rep = TimingReport(clk_period_ns=10.0)
    rep.add_path("pcu/state->emram/addr", arrival_ns=4.5)
    rep.add_path("pcu/cu0/alu->result", arrival_ns=11.0)  # 违例
    rep.add_path("pcu/cu1/alu->result", arrival_ns=9.0)
    rep.add_path("pcu/done->output", arrival_ns=8.0)
    print("\n=== Timing report ===")
    print(rep.summary())
    print("Paths:")
    for p in rep.paths:
        print(f"  {p.name}: arrival={p.arrival_ns} ns, slack={p.slack_ns} ns, "
              f"violated={p.is_violated}")
    # WNS = min slack = 11 - 10 = -1.0
    assert rep.wns_ns == pytest.approx(-1.0)
    # TNS = -1.0 (只有一条违例路径)
    assert rep.tns_ns == pytest.approx(-1.0)
    # 1 条违例
    assert rep.failing_paths == 1
    # Fmax < 100 MHz
    assert rep.fmax_mhz < 100.0
    print("OK: timing report.")


# ═══════════════════════════════════════════════════════
# 9. test_pipeline_insertion
# ═══════════════════════════════════════════════════════

def test_pipeline_insertion(capsys):
    """测试流水线插入"""
    ins = PipelineInsertion(max_logic_levels_per_stage=6)
    stages = ins.insert("wave_path", total_levels=18,
                        signal_names=["data_in"])
    print("\n=== Pipeline stages ===")
    for s in stages:
        print(f"  {s.name}: levels={s.logic_levels}")
    # 18 逻辑级 / 6 = 3 级
    assert len(stages) == 3
    assert all(s.logic_levels <= 6 for s in stages)

    verilog = ins.render("wave_path")
    print(verilog)
    assert "always_ff" in verilog
    assert "Pipeline" in verilog
    print("OK: pipeline insertion.")


# ═══════════════════════════════════════════════════════
# 10. test_multi_clock_cdc
# ═══════════════════════════════════════════════════════

def test_multi_clock_cdc(capsys):
    """测试多时钟域 + CDC FIFO 插入"""
    mcd = MultiClockDomain()
    mcd.add_domain("clk_core", period_ns=10.0)
    mcd.add_domain("clk_noc", period_ns=20.0)
    mcd.add_domain("clk_io", period_ns=40.0)
    mcd.connect("clk_core", "clk_noc")
    mcd.connect("clk_noc", "clk_io")

    cdc = mcd.render_cdc_fifo("clk_core", "clk_noc", width=32, depth=8)
    print("\n=== CDC FIFO (core->noc) ===")
    print(cdc)
    assert "module cdc_fifo_clk_core_to_clk_noc" in cdc
    assert "wr_ptr_gray" in cdc
    assert "rd_ptr_gray" in cdc
    assert "bin2gray" in cdc
    assert "endmodule" in cdc
    ok, issues = VerilogGenerator.basic_check(cdc)
    assert ok, f"CDC FIFO syntax check failed: {issues}"

    # XDC
    xdc = mcd.render_xdc()
    print("\n=== Multi-clock XDC ===")
    print(xdc)
    assert "clk_core" in xdc
    assert "clk_noc" in xdc
    assert "clk_io" in xdc
    assert xdc.count("create_clock") == 3

    # 批量生成
    all_fifos = mcd.render_cdc_fifos()
    assert len(all_fifos) == 2
    print("OK: multi-clock CDC FIFO.")


# ═══════════════════════════════════════════════════════
# 额外: 一些集成 / 边界测试
# ═══════════════════════════════════════════════════════

def test_retiming_basic():
    """测试 retiming 移动寄存器"""
    rt = Retiming()
    rt.add_node("a", weight=8)
    rt.add_node("b", weight=6)
    rt.add_node("c", weight=10)
    rt.add_edge("a", "b")
    rt.add_edge("b", "c")
    orig = rt.max_path_delay()
    moved = rt.balance(target_delay=8)
    new = rt.max_path_delay()
    assert new <= orig
    print(f"\nRetiming: orig={orig}, after balance={new}, moved={moved}")


def test_fanout_optimization():
    """测试高扇出优化"""
    fo = FanoutOptimization(threshold=16, max_per_copy=12)
    fo.add_net("ctrl_en", fanout=64)
    fo.add_net("rst", fanout=8)
    copies = fo.optimize_all()
    print(f"\nFanout copies total: {copies}")
    # 64 / 12 = 6 copies for ctrl_en
    assert copies >= 6
    out = fo.render()
    assert "ctrl_en_copy0" in out
    # rst 不需要复制
    assert "no replication needed" in out


def test_constrain_builder():
    """测试 Constrain 链式构建"""
    c = (Constrain(clk_period_ns=8.0, clk_name="sys_clk")
         .input_delay(1.5)
         .output_delay(2.0)
         .false_path("-from [get_clocks dbg_clk]")
         .multi_cycle("-from [get_pins mul/acc_reg]", 3))
    xdc = c.to_xdc()
    print("\n" + xdc)
    assert "create_clock -name sys_clk -period 8.0" in xdc
    assert "set_input_delay" in xdc
    assert "set_false_path" in xdc
    assert "set_multicycle_path -setup 3" in xdc


def test_fmax_estimation():
    """测试 Fmax 估算"""
    rep = FmaxEstimation.estimate(logic_levels=20, lut_delay_ns=0.5, net_delay_ns=0.3)
    print("\n" + rep.summary())
    assert rep.critical_path_ns == pytest.approx(20 * 0.8)
    assert rep.fmax_mhz == pytest.approx(1000.0 / 16.0)


def test_state_machine_template():
    """测试 FSM 模板生成"""
    fsm = StateMachineSpec(
        name="fsm",
        states=["S0", "S1", "S2"],
        reset_state="S0",
        encoding="gray",
        transitions=[
            ("S0", "start", "S1", ""),
            ("S1", "ready", "S2", "irq <= 1;"),
            ("S2", "1'b1", "S0", "irq <= 0;"),
        ],
    )
    spec = ModuleSpec(name="fsm_test", ports=[PortSpec("clk"), PortSpec("rst_n")],
                      fsm=fsm)
    gen = VerilogGenerator()
    v = gen.render(spec)
    print("\n=== FSM (Gray) ===")
    print(v)
    assert "fsm_state" in v
    assert "fsm_next" in v
    assert "S0 = 0" in v
    assert "S1 = 1" in v
    assert "S2 = 3" in v  # 0b10 ^ 0b01 = 0b11
    assert "irq <= 1" in v


def test_fifo_template():
    """测试 FIFO 模板"""
    fifo = FIFOSpec(name="data_fifo", width=16, depth=16)
    spec = ModuleSpec(
        name="fifo_test",
        ports=[PortSpec("clk"), PortSpec("rst_n"),
               PortSpec("wr_en"), PortSpec("wr_data", width=16),
               PortSpec("rd_en"), PortSpec("rd_data", width=16,
                                            direction=PortDir.OUTPUT),
               PortSpec("full", direction=PortDir.OUTPUT),
               PortSpec("empty", direction=PortDir.OUTPUT),
               PortSpec("count", width=5, direction=PortDir.OUTPUT)],
        fifo=fifo,
    )
    gen = VerilogGenerator()
    v = gen.render(spec)
    print("\n=== FIFO (first 30 lines) ===")
    for line in v.splitlines()[:30]:
        print(line)
    assert "FIFO_AW" in v
    assert "data_fifo_mem" in v
    assert "wr_ptr" in v
    assert "rd_ptr" in v


def test_arithmetic_mac():
    """测试 MAC 算术模板"""
    spec = ModuleSpec(
        name="mac_test",
        ports=[PortSpec("clk"), PortSpec("rst_n"),
               PortSpec("a", width=8), PortSpec("b", width=8),
               PortSpec("clr"),
               PortSpec("acc", width=16, direction=PortDir.OUTPUT)],
        arithmetics=[ArithmeticSpec(name="mac", op="mac", width=8)],
    )
    gen = VerilogGenerator()
    v = gen.render(spec)
    assert "mac_acc" in v
    assert "mac_prod" in v
    ok, _ = VerilogGenerator.basic_check(v)
    assert ok


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
