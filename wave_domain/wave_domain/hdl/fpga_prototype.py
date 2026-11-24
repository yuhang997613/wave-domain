"""
fpga_prototype.py — FPGA 原型验证

生成 Vivado 工程文件 (.xpr) 与约束文件 (.xdc), 估算资源/功耗/频率。

组件:
  - XilinxProject:    生成 .xpr + .xdc
  - TimingConstraints: 时钟/IO 延迟/伪路径/多周期路径
  - ResourceEstimation: LUT / FF / BRAM / DSP 估算
  - PowerEstimation:   静态 + 动态功耗 (基于活动因子)
  - FmaxEstimation:    关键路径延迟估算
  - FPGA_TARGETS:     Zynq-7020 / Zynq-7045 / Kintex-7 / Artix-7 预设
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ═══════════════════════════════════════════════════════
# FPGA 目标预设
# ═══════════════════════════════════════════════════════

@dataclass
class FPGATarget:
    """FPGA 目标器件预设"""
    name: str
    family: str
    part: str
    logic_cells: int
    luts: int
    flip_flops: int
    bram_36k: int
    bram_18k: int
    dsps: int
    max_freq_mhz: float
    io_pins: int
    static_power_mw: float  # 静态功耗 (mW)


FPGA_TARGETS: Dict[str, FPGATarget] = {
    "zynq-7020": FPGATarget(
        name="Zynq-7020",
        family="zynq-7000",
        part="xc7z020clg400-1",
        logic_cells=85_000,
        luts=53_200,
        flip_flops=106_400,
        bram_36k=140,
        bram_18k=280,
        dsps=220,
        max_freq_mhz=400.0,
        io_pins=200,
        static_power_mw=120.0,
    ),
    "zynq-7045": FPGATarget(
        name="Zynq-7045",
        family="zynq-7000",
        part="xc7z045ffg900-1",
        logic_cells=350_000,
        luts=218_600,
        flip_flops=437_200,
        bram_36k=545,
        bram_18k=1_090,
        dsps=900,
        max_freq_mhz=500.0,
        io_pins=362,
        static_power_mw=250.0,
    ),
    "kintex-7": FPGATarget(
        name="Kintex-7",
        family="kintex-7",
        part="xc7k325tffg900-1",
        logic_cells=326_080,
        luts=203_800,
        flip_flops=407_600,
        bram_36k=445,
        bram_18k=890,
        dsps=840,
        max_freq_mhz=600.0,
        io_pins=500,
        static_power_mw=300.0,
    ),
    "artix-7": FPGATarget(
        name="Artix-7",
        family="artix-7",
        part="xc7a100tcsg324-1",
        logic_cells=101_440,
        luts=63_400,
        flip_flops=126_800,
        bram_36k=135,
        bram_18k=270,
        dsps=240,
        max_freq_mhz=450.0,
        io_pins=210,
        static_power_mw=80.0,
    ),
}


# ═══════════════════════════════════════════════════════
# 时序约束
# ═══════════════════════════════════════════════════════

@dataclass
class TimingConstraints:
    """时序约束集"""
    clk_period_ns: float = 10.0
    clk_name: str = "clk"
    clk_port: str = "clk"
    input_delay_ns: float = 2.0
    output_delay_ns: float = 2.0
    false_paths: List[str] = field(default_factory=list)
    multi_cycle_paths: List[Tuple[str, int]] = field(default_factory=list)
    io_standard: str = "LVCMOS33"
    pin_assignments: Dict[str, str] = field(default_factory=dict)

    def to_xdc(self) -> str:
        """生成 Vivado XDC 约束字符串"""
        lines: List[str] = []
        lines.append("# Auto-generated XDC for WeaveSummer")
        lines.append("# Time constraints")
        lines.append(f"create_clock -name {self.clk_name} -period {self.clk_period_ns} "
                     f"[get_ports {self.clk_port}]")
        lines.append("")
        lines.append("# IO delay constraints")
        lines.append(f"set_input_delay -clock {self.clk_name} {self.input_delay_ns} "
                     "[all_inputs]")
        lines.append(f"set_output_delay -clock {self.clk_name} {self.output_delay_ns} "
                     "[all_outputs]")
        lines.append("")
        lines.append("# IO standard")
        lines.append(f"set_property IOSTANDARD {self.io_standard} [all_ports]")
        lines.append("")
        if self.false_paths:
            lines.append("# False paths")
            for p in self.false_paths:
                lines.append(f"set_false_path {p}")
            lines.append("")
        if self.multi_cycle_paths:
            lines.append("# Multi-cycle paths")
            for path, n in self.multi_cycle_paths:
                lines.append(f"set_multicycle_path -setup {n} {path}")
            lines.append("")
        if self.pin_assignments:
            lines.append("# Pin assignments")
            for sig, pin in self.pin_assignments.items():
                lines.append(f"set_property PACKAGE_PIN {pin} [get_ports {{{sig}}}]")
            lines.append("")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════
# 资源估算
# ═══════════════════════════════════════════════════════

@dataclass
class ResourceReport:
    """FPGA 资源报告"""
    luts: int
    flip_flops: int
    bram_36k: int
    bram_18k: int
    dsps: int
    io: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "LUT": self.luts,
            "FF": self.flip_flops,
            "BRAM_36K": self.bram_36k,
            "BRAM_18K": self.bram_18k,
            "DSP": self.dsps,
            "IO": self.io,
        }

    def utilization(self, target: FPGATarget) -> Dict[str, float]:
        """计算利用率 (% 0-100)"""
        return {
            "LUT_pct": 100.0 * self.luts / max(target.luts, 1),
            "FF_pct": 100.0 * self.flip_flops / max(target.flip_flops, 1),
            "BRAM_36K_pct": 100.0 * self.bram_36k / max(target.bram_36k, 1),
            "DSP_pct": 100.0 * self.dsps / max(target.dsps, 1),
        }


class ResourceEstimation:
    """
    ResourceEstimation — 基于设计规格的 FPGA 资源估算

    公式来源 (经验估值, Xilinx 7-series):
      - 每 bit 寄存器 ≈ 1 FF
      - 每 4-LUT 逻辑 ≈ 1 LUT (粗估)
      - 32KB Block RAM ≈ 1 BRAM_36K
      - 每 18x18 乘法器 ≈ 1 DSP
    """

    @staticmethod
    def estimate(num_regs: int, num_combinational: int, mem_bits: int,
                 num_multipliers: int, num_ios: int = 0) -> ResourceReport:
        luts = max(1, (num_combinational + 3) // 4)
        bram_36k = max(0, (mem_bits + 36 * 1024 - 1) // (36 * 1024))
        bram_18k = bram_36k * 2
        return ResourceReport(
            luts=luts,
            flip_flops=num_regs,
            bram_36k=bram_36k,
            bram_18k=bram_18k,
            dsps=num_multipliers,
            io=num_ios,
        )

    @staticmethod
    def estimate_from_pcu(cu_count: int = 4, emram_kb: int = 64,
                          reg_per_cu: int = 64, alu_per_cu: int = 8,
                          mul_per_cu: int = 4) -> ResourceReport:
        """根据 PCU 配置估算资源"""
        regs = cu_count * reg_per_cu
        comb = cu_count * (alu_per_cu * 5)
        mem_bits = emram_kb * 1024
        muls = cu_count * mul_per_cu
        return ResourceEstimation.estimate(regs, comb, mem_bits, muls,
                                           num_ios=128)


# ═══════════════════════════════════════════════════════
# 功耗估算
# ═══════════════════════════════════════════════════════

@dataclass
class PowerReport:
    """功耗报告 (mW)"""
    static_mw: float
    dynamic_mw: float
    total_mw: float
    activity_factor: float
    voltage_v: float = 1.0
    freq_mhz: float = 100.0

    def breakdown(self) -> Dict[str, float]:
        return {
            "static_mw": self.static_mw,
            "dynamic_mw": self.dynamic_mw,
            "total_mw": self.total_mw,
        }


class PowerEstimation:
    """
    PowerEstimation — 静态 + 动态功耗估算

    公式:
      P_dynamic = α · C · V^2 · f
      P_total    = P_static + P_dynamic
    """

    @staticmethod
    def estimate(resources: ResourceReport, target: FPGATarget,
                 activity_factor: float = 0.10,
                 freq_mhz: float = 100.0,
                 voltage_v: float = 1.0) -> PowerReport:
        # 动态功耗: 0.5 mW / MHz / 1K LUT 估算 (Xilinx 7-series 典型)
        # 活动因子 α 缩放
        dyn_per_lut_mw = 0.05  # 每千 LUT 每 MHz 消耗 0.05 mW
        dyn = (resources.luts / 1000.0) * freq_mhz * dyn_per_lut_mw * activity_factor
        # 加上 BRAM 动态
        dyn += resources.bram_36k * freq_mhz * 0.005 * activity_factor
        # DSP 动态
        dyn += resources.dsps * freq_mhz * 0.05 * activity_factor
        return PowerReport(
            static_mw=target.static_power_mw,
            dynamic_mw=dyn,
            total_mw=target.static_power_mw + dyn,
            activity_factor=activity_factor,
            voltage_v=voltage_v,
            freq_mhz=freq_mhz,
        )


# ═══════════════════════════════════════════════════════
# Fmax 估算
# ═══════════════════════════════════════════════════════

@dataclass
class FmaxReport:
    """最大频率估算报告"""
    critical_path_ns: float
    fmax_mhz: float
    logic_levels: int
    lut_delay_ns: float
    net_delay_ns: float

    def summary(self) -> str:
        return (f"Critical path: {self.critical_path_ns:.2f} ns, "
                f"Fmax: {self.fmax_mhz:.1f} MHz, "
                f"Logic levels: {self.logic_levels}")


class FmaxEstimation:
    """
    FmaxEstimation — 关键路径延迟 / Fmax 估算

    简单模型: T_crit = N_levels * (T_LUT + T_net)
    """

    @staticmethod
    def estimate(logic_levels: int, lut_delay_ns: float = 0.5,
                 net_delay_ns: float = 0.3) -> FmaxReport:
        crit = logic_levels * (lut_delay_ns + net_delay_ns)
        fmax = 1000.0 / crit if crit > 0 else 0.0
        return FmaxReport(
            critical_path_ns=crit,
            fmax_mhz=fmax,
            logic_levels=logic_levels,
            lut_delay_ns=lut_delay_ns,
            net_delay_ns=net_delay_ns,
        )


# ═══════════════════════════════════════════════════════
# Vivado 工程生成
# ═══════════════════════════════════════════════════════

class XilinxProject:
    """
    XilinxProject — Vivado 工程文件生成

    生成:
      - .xpr  (Vivado project file)
      - .xdc  (constraints file)
    """

    def __init__(self, project_name: str = "wave_domain_pcu",
                 target: str = "zynq-7020",
                 top_module: str = "pcu_top") -> None:
        self.project_name = project_name
        self.target = target
        self.top_module = top_module
        if target not in FPGA_TARGETS:
            raise ValueError(f"Unknown target: {target}, choose from {list(FPGA_TARGETS.keys())}")
        self.tgt: FPGATarget = FPGA_TARGETS[target]
        self.constraints = TimingConstraints()
        self.source_files: List[str] = []
        self.include_dirs: List[str] = []

    def add_source(self, verilog_path: str) -> None:
        self.source_files.append(verilog_path)

    def add_include(self, path: str) -> None:
        self.include_dirs.append(path)

    def render_xpr(self) -> str:
        """生成 Vivado .xpr 文本"""
        lines: List[str] = []
        lines.append('<?xml version="1.0" encoding="UTF-8"?>')
        lines.append('<!-- Vivado project file generated by WeaveSummer HDL -->')
        lines.append('<Project ProductVersion="2023.2" Name="' + self.project_name + '">')
        lines.append('  <Description>WeaveSummer wave_domain PCU prototype</Description>')
        lines.append(f'  <DefaultLanguage>verilog</DefaultLanguage>')
        lines.append(f'  <TopModule>{self.top_module}</TopModule>')
        lines.append(f'  <Part>{self.tgt.part}</Part>')
        lines.append('  <Files>')
        for src in self.source_files:
            lines.append(f'    <File Path="{src}">')
            lines.append('      <FileInfo>')
            lines.append('        <Type>Verilog</Type>')
            lines.append('      </FileInfo>')
            lines.append('    </File>')
        lines.append('  </Files>')
        if self.include_dirs:
            lines.append('  <IncludeDirs>')
            for d in self.include_dirs:
                lines.append(f'    <Dir Path="{d}"/>')
            lines.append('  </IncludeDirs>')
        lines.append('</Project>')
        return "\n".join(lines)

    def render_xdc(self) -> str:
        return self.constraints.to_xdc()

    def write_project(self, output_dir: str) -> Tuple[str, str]:
        """将工程写入目录, 返回 (xpr_path, xdc_path)"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        xpr_path = os.path.join(output_dir, self.project_name + ".xpr")
        xdc_path = os.path.join(output_dir, self.project_name + ".xdc")
        with open(xpr_path, "w", encoding="utf-8") as f:
            f.write(self.render_xpr())
        with open(xdc_path, "w", encoding="utf-8") as f:
            f.write(self.render_xdc())
        return xpr_path, xdc_path
