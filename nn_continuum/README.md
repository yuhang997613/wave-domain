# nn_continuum — NN 连续化创构

> **弦/布洛赫球连续化 × 唯象驱动 × 多维多像泛域波场 × 不定像元复域动态激活 × 连续动态 AI kernel-OS × QTM 双解释 × nnqs 连续化工具链 × 复域波网络调度器训练 (虚拟多域 PCU × 压力 OS)**
>
> 定位：WeaveSummer **既有离散栈的连续化伴侣层** —— 只读参照既有 RTL/规范/编译器，不改动任何既有文件；
> 本目录自成体系（Python + Rust + SystemVerilog 三实现），附全套验证。

## 1. 一句话

现有体系（`qslc` QSL→QIS 编译器 → `qis_pcu_v3.v`/`qtm_*.v` 五域 RTL → NoC/PCU 阵列）把一切都表达为**离散 token 流**；
`nn_continuum` 为同一套物理与语义提供**连续解释**：量子态先"弦化"到布洛赫球上的连续轨迹，再经唯象驱动场演化，
落到多维多像泛域波场上做复域动态激活——并由一个连续动态 kernel-OS 直接在硬件语义上流式调度；
`qtm` 作为独立 qubit 调度器持有**离散/连续两套解耦解释**并在测量层互通；
`nnqs` 专属解释器/编译器对以 **QSL 与 QIS 为双后端实例**，其语法词法是"连续化"的（区间数、流段、域标签、多域交叉），
并满足**自我指涉内部解耦**（自描述规格自解析不动点，执行层引用图无环）。

## 2. 目录

```
nn_continuum/
├─ README.md                  ← 本文档
├─ docs/
│  ├─ ARCHITECTURE.md         分层全景 + 数据流 + 契约
│  ├─ MAPPING.md              与既有 RTL/QSL/QIS/后端/规范 资产映射表 (只读核对 20/20)
│  ├─ GRAMMAR.md              nnqs 连续化语法词法 + 双后端发射
│  └─ SELF_REFERENCE.md       自我指涉内部解耦论证
├─ python/                    numpy 完整实现
│  ├─ bloch_string.py         弦/布洛赫球连续化
│  ├─ phenomenology.py        唯象驱动 (自适应 RK4)
│  ├─ wavefield.py            多维多像泛域波场 (六域复张量 + 反馈链耦合)
│  ├─ complex_act.py          不定像元复域动态激活 (复激活族 + 能量漂移像元)
│  ├─ kernel_os.py            连续动态 AI kernel-OS (流式调度 + PI 直接调控)
│  ├─ qtm_dual.py             QTM 独立 qubit 调度 (离散 Q1.7 / 连续弦 双解释解耦与互通)
│  ├─ toolchain.py            nnqs 专属解释器/编译器 (连续化词法/多域交叉/深后端 QSL·QIS 双目标)
│  ├─ selfref.py              自我指涉验证 (自解析不动点 / 模块图 DAG)
│  ├─ weave_check.py          既有资产耦合核对 (只读)
│  ├─ wave_net.py             复域波网络策略 (qsl/nnqs 自建, QIS 波算子族语义)
│  ├─ pcu_virtual_env.py      虚拟多域 PCU 环境 + 6+1 压力 OS 剖面
│  ├─ train_wave_scheduler.py 固定对 CEM 训练 / 基线 / 未见剖面在线自适应
│  └─ verify.py               V1..V13 全套验证
├─ rust/                      完整 Rust 实现 (零依赖, cargo build/test/run)
│  └─ src/{lib,bloch,phenom,qtm,dsl,field,kernel,main}.rs
├─ rtl/                       Verilog-2001/SystemVerilog 兼容骨架 (iverilog 12 实测)
│  ├─ cn_pkg.vh / cn_gate_lane.v / cn_cont_lane.v / cn_qtm_sched.v / tb_cn.v
│  └─ (cn_gate_lane 真实实例化既有 qtm_gates.v — 只读复用)
├─ sim/                       仿真产物
└─ run_verify.ps1             一键三语言验证
```

## 3. 快速验证 (三语言)

```powershell
# 一键: Rust 自检 → Python V1..V10 → iverilog T1..T4
powershell -File nn_continuum/run_verify.ps1

# 分步
cd rust; cargo test --offline; cargo run --offline     # 10/10 tests; 产出 rust_out.json
cd python; python verify.py                            # V1..V15 (numpy; V12..V15 含快速训练)
cd rtl;  iverilog -g2012 -o ../sim/cn_tb.vvp tb_cn.v cn_qtm_sched.v cn_gate_lane.v cn_cont_lane.v ../../qtm_gates.v
        vvp ../sim/cn_tb.vvp                           # T1..T4
```

## 4. 验证结果（本机实测）

### Python V1..V15 — 15/15 PASS

| # | 验证 | 结果 |
|---|------|------|
| V1 | 弦/布洛赫球连续化：门→弦→采样门 往返不动点 | PASS fidelity=1.00000000 arc=8.155 tokens=32 |
| V2 | 唯象驱动：Rabi π 脉冲 + 磁通/光子/隧穿 | PASS rabi_p1=1.000000 flux=0 photonic=0.2298 tunnel=0 |
| V3 | 多维多像泛域波场：六域复张量 + 反馈链耦合 | PASS E=1.000000 shape=(6,40,40) coh=0.0034 |
| V4 | 复域激活 + 不定像元能量漂移 | PASS 捕获增益 vs 均匀格点 3.45× |
| V5 | 连续动态 kernel-OS：流式调度 + PI 调控 | PASS served=36 missed=0 gain 1.0→0.64 err=0.010 |
| V6 | QTM 双解释解耦与互通 | PASS H: p1d=0.5000 p1c=0.5000 fid=1.0000 \| Xπ: p1d=0.9807 p1c=1.0000 |
| V7 | nnqs→QSL/QIS 专属工具链 | PASS 4 指令 [0x50,0x38,0xf0,0xff] + QSL 源 |
| V8 | 自我指涉内部解耦 | PASS meta=14 fixed_point=True acyclic=True |
| V9 | 既有资产耦合核对（只读） | PASS 20/20 项存在且含关键符号 |
| V10 | Rust↔Python 跨语言一致性 | PASS py_p1=1.000000 rs_p1=1.000000 diff≈0 |
| V11 | 虚拟多域 PCU 环境/压力剖面健全 | PASS 6+1 剖面可运行且可区分 (miss 0.00~0.29) |
| V12 | 复域波网络训练收益 (争用剖面) | PASS gain=+7.75 miss_delta=+0.50 epoch 952→956 |
| V13 | 未见压力剖面在线自适应 | PASS 基线 −152.7 → 泛化 −147.0 → 自适应 −108.7 (adapt +38.33) |
| V14 | 全栈深度特征健全 (深度接入) | PASS deep F=12 (6×12) · shallow F=7 · ring_var=0.345 |
| V15 | 泛化强化: 随机化训练 + 深度接入 | PASS 电池: 基线 −80.4 → 深度 −73.5 (深>浅>基线) · stress −152.7→−94.0→**−87.7** |

### Rust — cargo test 10/10 + 自检 all_ok=true

```
[1] 弦往返      fidelity=1.000000000 arc=8.1545 tokens=32
[2] Rabi pi 脉冲 p1=1.0000000
[3] QTM 双解释  H: p1d=0.5000 p1c=0.5000 fid=1.0000 ok=true | Xpi: p1d=0.9999 p1c=1.0000 ok=true
[4] kernel-OS  gain=0.7430 mean=0.8609 ok=true
[5] nnqs->QIS   ins=4 last=HLT self_parse_ok=true
[6] 总体        ok=true
```

### RTL — iverilog 12.0, 真实集成 qtm_gates.v, 5/5 PASS

| # | 实验 | 结果 |
|---|------|------|
| T1 | 离散 H（QIS 语义, Q1.7 定点） | PASS p1=0.500 (精确) |
| T2 | 连续 π/2（32 微步 = 弦采样） | PASS p1=0.471 |
| T3 | 连续 π（64 微步） | PASS p1=0.990 |
| T4 | 调优旋钮 −16 步（动态直接调控） | PASS p1=0.800 (旋钮生效) |
| — | QTM 调度 4 实验无死锁 | PASS slots_served=4 |

## 5. 三实现同构关系

| 层 | Python | Rust | RTL |
|----|--------|------|-----|
| 弦/布洛赫连续化 | bloch_string.py | src/bloch.rs | — (语义: 微旋转流) |
| 唯象驱动 | phenomenology.py | src/phenom.rs | cn_cont_lane.v (微步积分) |
| 泛域波场 | wavefield.py | src/field.rs | — |
| 连续 kernel-OS | kernel_os.py | src/kernel.rs | cn_qtm_sched.v (tune 端口) |
| QTM 双解释 | qtm_dual.py | src/qtm.rs | cn_gate_lane + cn_cont_lane |
| nnqs 工具链 | toolchain.py | src/dsl.rs | — (发射 QIS 语义) |
| 复域波网络策略 | wave_net.py | — (权重可导出) | — (WCONV/WATT/WPOOL/WNORM + ACT_CU 提案) |
| 虚拟 PCU 环境 | pcu_virtual_env.py | — | — (TASK_DOMAIN 域特异化抽象) |
| 训练/自适应 | train_wave_scheduler.py | — | — |
| 自我指涉 | selfref.py | dsl::self_parse_fixed_point | — |

Rust↔Python 数值一致性由 V10 保证（同一 Rabi π 实验 diff≈0）；RTL 与两者的桥接语义见 docs/MAPPING.md。

## 6. 复域波网络训练：虚拟多域 PCU 调度 × 压力 OS 环境

调度策略 = **qsl/nnqs 自建的复域波网络**（`examples/wave_policy.nnqs`：net/layer/readout 语句，
层算子 = QIS 波算子族 WCONV/WATT/WPOOL/WNORM + 复域激活(ACT_CU 提案)，readout→MRT），
在 `pcu_virtual_env.py` 的**虚拟多域 PCU 环境**（6 台域特异 PCU = qis_pcu_v3 TASK_DOMAIN 抽象；
亲和感知派发、热耦合、推理节流）中按**固定对 CEM** 训练（`train_wave_scheduler.py`），
并在 6+1 个压力 OS 剖面（onoff 突发/spike/sin/const/随机游走 × 截止期 × γ）下验证：

| 指标 | 结果 |
|------|------|
| 训练收益 (争用剖面 compute_burst/quantum_io) | reward **+7.75**，miss −0.4/剖面 (V12) |
| 未见剖面在线自适应 | reward **−152.7 → −108.7**，adapt_gain **+38.33** (V13) |

### 6bis 深度接入 NN 训练 — 大幅加强泛化 (V14/V15)

策略状态 = **全栈深度特征复场** C^(6×12)：弦连续化(队列压力弦长) × 唯象驱动(到达包络/速度) ×
泛域波场多像(谱像主频/周期性强度/相对负载/热像) × kernel-OS 流式理解域(完成流/丢单 EMA) × 调度原语；
复域编码 (值+i·差分) + 网内 modReLU/注意力 = 不定像元复域动态激活的连续采样语义。

训练协议 = **剖面随机化**（规范 10 对 + 近域抖动 + 完全随机形态 onoff/spike/sin/const/walk）
+ 同预算浅(F=7)/深(F=12)对照 + 零样本电池 (8 未见剖面) + 4 种子保底护栏在线自适应。

| 指标 (零样本) | 基线 EDF | 浅特征 | **全栈深度** |
|------|---------|--------|------------|
| 电池 (8 未见剖面) | −80.4 | −75.2 | **−73.5** (+6.9 vs 基线) |
| stress_variance | −152.7 | −101.7 | **−94.0** |
| 域内保留 (训练剖面) | +108.6 | +104.2 | **+110.5** |
| stress_variance 在线自适应 | −152.7 | — | **−87.7** (+65) |

上一版 (仅规范剖面训练) stress 零样本 −147 → 随机化+深度接入后 **−94**；
深度 vs 浅层在电池零样本与域内保留均为正 (V15 15/15 全绿)。

详细架构/协议/复现：`docs/WAVE_NN_SCHEDULER.md` §7/§8；nnqs 语法扩展：`docs/GRAMMAR.md` §8。

## 7. 既有资产对接（只读）

- `cn_gate_lane.v` 实例化 **既有 `qtm_gates.v`**（Q1.7 2×2 复门 ROM）——真实 RTL 集成点；
- Q1.7 定点格式、gate_sel 索引与 qtm_gates.v 逐位一致；EMQ_RABI/TTQ/BARRIER/HLT 编码与 QIS-1 v3.0 / qis_pkg.vh 一致；
- 六域标签 E/T/M/P/Th/Q 与 qtm_electronic/magnetic/photonic/thermal/electromagnetic 及 qis_pcu_v3.v FSM_5D 反馈链 P→E→M→Q→Th→M 对齐；
- nnqs 的 wave 流语句发射为 QSL 风格源码（对照 qslc/demo.qs: fn main / let psi: wave / wconv/watt/wpool/mrt / barrier）；
- 完整映射与核对表：docs/MAPPING.md；自动核对：python/weave_check.py（20/20）。

## 8. P0–P3 全轨研究 (完成)
| 轨 | 关键结论 | 报告 |
|---|---|---|
| P0 统计化 | 8 种子: quick 预算下 deep−shallow 不显著 (p≥0.2, 单次正值为分布极值); 自适应 +12.6±8 稳健; value-aware/深度 > EDF (+6.9/+7.7); 消融: 读出口信息瓶颈 (列std 诊断佐证) | RESEARCH_P0.md |
| P1 梯度 RL | PPO-lite-F12 最优 (battery −74.7, stress −94.3 vs EDF −80.4/−152.7, 450局≈CEM 1547局); REINFORCE 不稳; 时序16帧 > 单帧 | RESEARCH_P1.md |
| P2 环境/闭环 | env v2 基线表; cosim 60决策→QIS→iverilog 回放 PASS; 噪声破裂 κ*=0.04 (Δ 判据未破); wave_accel 4/4; ACT_CU 提案 | RESEARCH_P2.md / PROPOSAL_ACT_CU.md |
| P3 形式化 | 测地精确 1e-16; Q1.7 器件 (N·2.7e-3)²; 主轴QQ失效; 弦长亏包络 assert 全 N; A1/A2/A3 穷举 + .smv | RESEARCH_P3.md / P3_SAMPLING_BOUND_DERIVATION.md |

整合报告: docs/TECH_REPORT.md；执行契约与文件主权: docs/ROADMAP_P0P3.md。

## 9. 术语速查

- **弦 (String)**：布洛赫球上的连续轨迹 q(λ):[0,1]→S²；离散门序列 ↔ 弦 ↔ 微旋转 token 流，往返保真度=不动点契约。
- **唯象驱动**：不推微观哈密顿量，直接给出 (域, 生成元, 包络 c(λ)) 的现象级驱动场。
- **泛域波场**：六域复张量 Ψ[D][y][x]，域间按既有五域反馈链耦合；每域可投影多"像"（幅度/相位/频谱/能量…）。
- **不定像元**：采样点坐标为连续可变实值，沿场能量梯度漂移，以更少像元捕获更多能量；激活直接定义在复域。
- **连续动态 kernel-OS**：带连续时间戳的流式作业 + EDF×域紧迫度动态优先级 + 监控流统计 + PI 直接改写驱动增益。
- **QTM 双解释**：同一逻辑 qubit 由两个解耦解释器各自持有状态（离散 Q1.7 指令语义 / 连续弦-驱动语义），仅经 continuize/discretize 双桥互通，测量统计一致。
- **nnqs**：连续化方言——区间数字面量、`..` 流段、`@D` 域标签、`->` 读出桥；多域交叉检查在解析后立即执行；深后端含 Q1.7 量化 pass。
- **自我指涉内部解耦**：自我指涉只发生在描述层（自描述规格 self_spec.nnqs 由同一工具链解析 → 自解析不动点）；执行层模块引用图是 DAG（运行期零环）。
- **复域波网络策略**：调度策略 = C^{6×7} 状态复场上的 qsl/nnqs 自建波网络（wconv/watt/wpool/wnorm/act/readout → WCONV/WATT/WPOOL/WNORM/ACT_CU/MRT），输出每域紧迫度乘子。
- **压力 OS 剖面**：虚拟环境里确定性到达过程（onoff/spike/sin/const/随机游走）× 截止期 × 热耦合 γ 的组合，训练 5 类 + 未见 1 类。
- **固定对 CEM 训练**：候选个体在同一组 (剖面,种子) 对上评估取和 → 精英更新 → 冠军重评；未见剖面上 σ 小步继续微调 = 在线自适应。