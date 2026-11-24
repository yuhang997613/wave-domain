# nn_continuum ↔ 既有资产映射 (MAPPING)

> 全部对接**只读**。自动核对: `python/weave_check.py` (20/20 PASS)。路径相对 WeaveSummer 根。

## 1. RTL 资产

| 既有资产 | 关键符号 | nn_continuum 对接点 |
|----------|----------|---------------------|
| qtm_gates.v | module qtm_gates; Q1.7 2×2 复门 ROM; gate_sel: 0=I 1=H 2=X 3=Y 4=Z… | cn_gate_lane.v **实例化** (u_rom); Q1.7 格式/门索引逐位一致; T1 实测 p1=0.500 |
| qtm_core.v | module qtm_core; 4×dewdrop 复数量化 CU; n_steps; MoE 门控 | 定点复乘累加语义镜像 (Q2.14 单次舍入); 唯象 tunnel 驱动对应其能级劈裂语义 |
| qtm_electronic.v | 电域 | 域标签 E; pure 驱动 |
| qtm_magnetic.v | 磁域 MTJ | 域标签 M |
| qtm_photonic.v | 光域 3 波长 (850/1310/1550nm) | 域标签 P; photonic 驱动波长→失谐包络 |
| qtm_thermal.v | 热域 | 域标签 Th; thermal 失相包络 |
| qtm_electromagnetic.v | 电磁域 EMQ_RABI/CPMG | 域标签 Q 相邻; rabi 驱动 = EMQ_RABI 的连续形式 |
| qis_pcu_v3.v | module qis_pcu_v3; IRAM+decoder+ALU+FSM_5D; 5 端口 NoC; 7 任务域 | FSM_5D 反馈链 P→E→M→Q→Th→M 直接作为 wavefield 耦合链; TASK_DOMAIN 概念 ↔ 域标签 |
| qis_rtl/qis_pkg.vh (SSOT) | EMQ_RABI/TTQ/BARRIER/HLT… | toolchain QIS_TABLE 编码来源 (29 条子集); RTL 无直接引用 |
| qis_pkg_v3.vh | 兼容转发头 (include qis_pkg.vh) | weave_check 核对存在性 |

## 2. 规范/文档资产

| 既有 | nn_continuum 引用 |
|------|------------------|
| docs/QIS_ISA_SPEC.md | 指令族编码表 (QOP 0x00…SYS 0xF0) → toolchain QIS_TABLE 与 rust QIS 常量; 寄存器模型 (GPR/PSI/ACC) 语境 |
| qis_spec/QIS-1_v1.0_spec.md | QIS-1 术语; GRAMMAR.md 对照 |

## 3. 编译器资产 (qslc)

| qslc 文件 | 职责 | nn_continuum 对应 |
|-----------|------|------------------|
| src/token.rs | 词法 | nnqs lexer (toolchain.py / rust dsl.rs) |
| src/ast.rs / hir.rs | 语法/高层 IR | nnqs parser → IR (Stmt) |
| src/mir.rs / lir.rs | 中层/低层 IR | 深后端 pass (量化/窥孔) 概念对应 |
| src/sim.rs | 仿真器 | interpret() 借助 QTM 双解释执行 |
| demo.qs | QSL 源码样例 (fn main/let psi: wave/wconv/watt/…/barrier/return) | toolchain _emit_qsl 输出风格同族 |

## 4. 后端/分发资产

| 既有 | nn_continuum 角色 |
|------|------------------|
| gcc_qis_backend / llvm_qis_backend / qis_pytorch_backend | QIS 多后端生态; nnqs QIS 目标可再落入这些后端 (映射表标注, 未改动) |
| gds_tapeout/dist/SMIC_22FDX_MPW_v1.0/rtl/qis_pcu_v3.v 等 | 物理分发 RTL; 域模块族与根目录一致 |
| quantum_rtl / sim_brh / wave_domain | 姊妹实现区 (本工程不依赖其内部, 仅引用语义术语) |

## 5. 接口协议语义 (对接时逐条对应)

| 协议 | 离散侧 (既有) | 连续侧 (nn_continuum) |
|------|--------------|----------------------|
| 态编码 | PSI 寄存器 16-bit (8re+8im) / Q1.7 8-bit 门 | 复对 (a,b) ∈ C²; 布洛赫 (θ,φ) |
| 门语义 | gate_sel ROM 单发 | 弦采样微旋转流 (每 token = 测地分段) |
| 驱动语义 | EMQ_RABI 0x50 (imm 定点振幅) | rabi drive (Ω/2 约定, Ω=π 即 π 脉冲) |
| 读出 | TTQ 0x38 隧穿读出 | 归一化概率 p1 (重归一) |
| 同步 | BARRIER 0xF0 | nnqs barrier; kernel-OS 屏障作业 |
| 调优 | (建议映射 qis_pcu_v3 调优寄存器域) | cn_qtm_sched.tune_delta / kernel_os gain |

## 6. 六域 ↔ 物理模块总表

| 域 | 物理 | 既有模块 | nn_continuum 用途 |
|----|------|----------|-------------------|
| E 电 | CMOS 电流 | qtm_electronic.v | 波场通道 0 |
| T 隧穿 | 隧穿电流级 | qtm_core.v (dewdrop) | 波场通道 1; tunnel 驱动 |
| M 磁 | MTJ P/AP | qtm_magnetic.v | 波场通道 2 |
| P 光 | 片上 3 波长 | qtm_photonic.v | 波场通道 3; photonic 驱动 |
| Th 热 | 温度 | qtm_thermal.v | 波场通道 4; thermal 驱动 |
| Q 量子 | qubit 态 | qtm_gates.v / qtm_electromagnetic.v | 波场通道 5; rabi/flux 驱动; QTM 槽位 |

## 7. 波网络加速映射 (虚拟训练环境 ↔ 既有体系)

| nnqs 层 | QIS 指令 | 虚拟 PCU 域 (家乡域特异化) | 既有语义参照 |
|---------|---------|------------------------------|--------------|
| wconv | WCONV 0x10 | E (电域) | 数字波卷积 |
| watt | WATT 0x14 | P (光域) | 光子注意力 |
| wpool | WPOOL 0x18 | M (磁域) | 幅度池化 |
| wnorm | WNORM 0x1C | Q | 波归一 |
| act (modReLU) | ACT_CU 0x2E 提案伪指令 | T (dewdrop 复数量化 CU) | qtm_core.v 4×dewdrop |
| readout | MRT 0x24 | 调度器寄存器 | MoE 路由 (demo.qs: pool = mrt(attn)) |

虚拟环境机器模型 = qis_pcu_v3 TASK_DOMAIN 域特异化的抽象: 每 PCU 家乡域速度 1.0, 他域 0.5;
压力 OS 剖面 = 到达过程/截止期/热耦合 γ 的确定性组合 (见 docs/WAVE_NN_SCHEDULER.md §2)。