"""
wave_domain.hdl — 硬件 RTL 综合与 FPGA 原型验证模块

将 WeaveSummer 波域系统的 PCU、eMRAM、NoC 等硬件原语综合为可综合的 Verilog，
生成 Vivado 工程，估算资源/功耗/时序，并对生成代码进行时序优化。

组件:
  - verilog_gen:    Verilog 代码生成 (VerilogGenerator, PCUModuleSpec, GenerateTestbench)
  - fpga_prototype: Vivado 工程生成与资源/功耗/频率估算
  - timing_optimizer: 时序约束、流水线插入、CDC 处理
"""

from wave_domain.hdl.verilog_gen import (
    VerilogGenerator,
    PCUModuleSpec,
    GenerateTestbench,
    PortDir,
    PortSpec,
    RegSpec,
    WireSpec,
    ModuleSpec,
    StateMachineSpec,
    FIFOSpec,
    MemorySpec,
    ArithmeticSpec,
)

from wave_domain.hdl.fpga_prototype import (
    XilinxProject,
    TimingConstraints,
    ResourceEstimation,
    PowerEstimation,
    FmaxEstimation,
    FPGA_TARGETS,
)

from wave_domain.hdl.timing_optimizer import (
    TimingReport,
    PipelineInsertion,
    Retiming,
    FanoutOptimization,
    Constrain,
    MultiClockDomain,
)

from wave_domain.hdl.pcu_mesh_gen import (
    DEFAULT_MESH_W,
    DEFAULT_MESH_H,
    DEFAULT_TOTAL_PCU,
    SUBMESH_SIZE,
    GeneratePCUDispatcher,
    GeneratePCUResultCollector,
    GeneratePCUTile,
    GeneratePCUMesh,
    generate_pcu_mesh_subsystem,
    generate_pcu_mesh_variants,
    estimate_pcu_mesh_metrics,
)

__all__ = [
    # verilog_gen
    "VerilogGenerator",
    "PCUModuleSpec",
    "GenerateTestbench",
    "PortDir",
    "PortSpec",
    "RegSpec",
    "WireSpec",
    "ModuleSpec",
    "StateMachineSpec",
    "FIFOSpec",
    "MemorySpec",
    "ArithmeticSpec",
    # fpga_prototype
    "XilinxProject",
    "TimingConstraints",
    "ResourceEstimation",
    "PowerEstimation",
    "FmaxEstimation",
    "FPGA_TARGETS",
    # timing_optimizer
    "TimingReport",
    "PipelineInsertion",
    "Retiming",
    "FanoutOptimization",
    "Constrain",
    "MultiClockDomain",
]
