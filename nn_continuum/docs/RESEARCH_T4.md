# RESEARCH_T4 — cosim 内环: 加速器执行策略的定点波层

> 状态: quick (编译+仿真秒级)。新增 RTL 仅作功能模型, 未综合。与 P2 cosim
> (python/p2_cosim.py, 决策微批每 5 tick) 同源闭环; 只读既有文件, 新文件清单见 §5。

## 1. 内环定义

策略 = WaveNetPolicy(F=12) 复域波网络 (wave_net.py 管线
`wconv → act → watt → wpool → wnorm → readout`)。T4 内环把 **策略波层中可由
cn_wave_accel 执行的子链** 交给 12-lane 硬件定点执行:

| wave_net 层 | QIS 语义 | accel12 mode | 本内环 | 备注 |
|---|---|---|---|---|
| wconv   | WCONV 0x10 | mode0 | ✅ 硬件 | 3 抽头实核复卷积 (kc.re Q1.7) |
| act     | modReLU / **ACT_CU 0x2E 提案** | **mode3 (新增)** | ✅ 硬件 | 见 §2, 对齐 PROPOSAL_ACT_CU.md |
| wpool   | WPOOL 0x18 | mode1 | ✅ 硬件 | 逐像幅度 (6×12 场) |
| wnorm   | WNORM 0x1C | mode2 | ✅ 硬件 | 逐域除域均幅 ×128 |
| watt    | WATT 0x14 | — | ❌ 软件 | 跨域注意力仍由软件 (局限 §4) |
| readout | MRT 0x24 | — | ❌ 软件 | 紧迫度路由仍由软件 |

内环帧 = 决策微批平均 (每微批 = 5 tick) 的 (6,12) **实帧**: 只取策略决策时
state_field 的实部, 虚部 = 0 (简化, §4)。参数 kc/b 亦只取实部量化 Q1.7
(kc.im 贡献与 watt/readout 一样留在软件侧)。

### 1.1 定点执行链 (每微批)
```
帧(6,12,实, Q1.7) ─mode0 WCONV→ ─mode3 ACT_CU→ ─mode1 WPOOL→ ─mode2 WNORM→ 输出(6,12)
```
tb_p2_inner.v 中后一级输入 = 前一级 **RTL 真实输出** (真硬件闭环, 不回灌软件)。

## 2. cn_wave_accel12 (F=12) 与新增 mode3 ACT_CU

- 复制 cn_wave_accel.v 语义 (r17/amag/fdiv, Q1.7, 域 lane = d·12+f), 总线 6×12×8=576 bit;
- **mode3 = ACT_CU (modReLU, 偏置 cfg_b Q1.7)**:
  `out = (|z|+b > 0 && |z| > 0) ? z·(|z|+b)/|z| : 0`, |z| 用 max+3/8·min 近似;
  - 相位保持: re/im 乘**同一**正增益; 幅度门: |z|+b ≤ 0 或 z=0 → 0;
  - 定点: 单次 32-bit `z·(|z|+b)·128/|z|` 后接 r17 舍入+饱和 (无预截断, 增益可 >1);
  - 除法全符号化 (cu_r17div/fdiv), 规避 iverilog 无符号除法陷阱;
  - 例: z=64+0i, b=16 → 80; z=−64,b=16 → −80; z=16,b=16 → 32 (2× 放大);
    z=16,b=−24 (|z|<|b|) → 0。
- 与 PROPOSAL_ACT_CU.md 对齐: mode0 modReLU 语义 / bias Q1.7 / 幅度
  max+3/8·min 单周期近似, 与本功能模型一致。

### 2.1 tb_wave_accel12.v — 4 模式单元验证 (全 PASS)
判据 (k=(32,64,32)=Q1.7(0.25,0.5,0.25), xi=0):

| 检查 | 激励 | 判据 (lane) | 结果 |
|---|---|---|---|
| mode0 WCONV 直流 | d0 全 64 | r17((.25+.5+.25)·64)=**64** | PASS (64) |
| mode0 WCONV 斜坡 | d1 = 8·f | f=3: .25·16+.5·24+.25·32=**24** | PASS (24) |
| mode1 WPOOL | d0=64, d1 斜坡 | d0[0]=64, d1[0]=0, d1[11]=88 | PASS |
| mode2 WNORM | d1 均幅 44 | f0=0, f3=68, f11=88·128/45→饱和 127 | PASS |
| mode3 ACT_CU b=+16 | z∈{64,−64,16} | 80 / −80 / 32 (相位保持+增益) | PASS |
| mode3 ACT_CU b=−24 | z∈{64,−64,16} | 40 / −40 / **0** (|z|<b 门) | PASS |

汇总: `==== cn_wave_accel12 (F=12): modes 0/1/2/3 -> 4 PASS / 0 FAIL ====`。

## 3. 内环闭环与对照

源: weights/wave_policy_deep_quick.npz θ (73, F=12) → PCUVirtualEnv mixed/seed0/60tick
(reward=75.0, missed=0, util=0.931, 60 次决策)。量化参数:
kc.re → kq = [−45, −116, −86]; b1=−0.1964 → bq = −25 (Q1.7)。

帧: 每 tick 决策点 state_field 实部; 微批 b = 5 tick 平均; 帧 Q1.7 量化 → frames.mem。
期望 = **定点镜像** (python/t4_inner.py 逐 bit 复刻 RTL r17/amag/fdiv/cu_r17div 整数语义)
链式输出 → exp_s1..s4.mem; tb_p2_inner.v 硬件链与期望逐 stage 比较。

### 3.1 RTL 硬件链 vs 定点镜像 (±2 LSB)
```
t4 inner: cfg k0=-45 k1=-116 k2=-86 b=-25
PASS micro-batch 1: wconv/act/pool/norm all 72 lanes within ±2 LSB
PASS micro-batch 2: wconv/act/pool/norm all 72 lanes within ±2 LSB
==== tb_p2_inner: 2/2 micro-batches PASS (per-stage tolerance ±2 LSB) ====
T4 INNER LOOP PASSED
```
以容差 0 重跑同样全 PASS ⇒ 硬件 4 级链与定点镜像**逐位一致** (镜像即 RTL 语义模型)。

### 3.2 定点 vs 浮点参考 (每微批最大偏差, LSB)
浮点参考 = 同结构精确算术 (k/b 同为量化值; 中间值按 8-bit lane 表示性裁剪);
floatRaw = 原始帧×128 连续输入, floatQ = 量化帧输入:

| stage | batch1 max|Δ| (Raw / Q) | batch2 max|Δ| (Raw / Q) |
|---|---|---|
| s1 WCONV | 0.97 / 0.50 | 0.96 / 0.50 |
| s2 ACT_CU | 0.68 / 0.48 | 0.96 / 0.50 |
| s3 WPOOL | 0.68 / 0.48 | 0.96 / 0.50 |
| s4 WNORM (最终) | **34.64** / 37.47 | **25.93** / 26.75 |

s4 偏差定位: batch1 域均幅 (ACT 后) = [1.83, 3.25, 1.92, 1.92, 1.83, **1.5**] counts,
逐域 max dev = [0, 4.5, 0, 0, 0, **34.6**] (超差 2 LSB 仅 T:1 + Q:1 lane);
batch2 域均幅 = [4.92, 6.5, 7.33, 7.17, 9.58, 7.17], 超差 lane 共 9/72。

**解读**: 前三级 (conv/act/pool) 定点 vs 浮点 ≤ ~1 LSB。WNORM 的
`×128/(mean+1)` 在 ACT(b=−25) 已把多数像门置零、域均幅只剩 1.5–9.6 counts 时是
**~20–85× 高增益**: 上游 ±1 LSB 的舍入/门边界差异被放大到数十 LSB。这是该层拓扑
在“近空域”上的真实量化敏感度 (定点语义本身仍与镜像逐位一致), 提示后续可加
WNORM 增益上限/空域旁路 (见局限)。

### 3.3 调度上下文参考 (mult, 软件全链)
trace 微批平均 mult / policy.forward (含 watt/readout, 软件) 两微批:
[1.8195, 1.2196, 1.4599, 1.861, 1.1364, 1.9262] 与 [1.8195, 1.2196, 1.4599, 1.861,
1.1364, 1.9858] — 加速器定点波层是其前置子链的硬件化, 调度读出不在此环。

## 4. 局限
- **watt / readout 仍在软件**: 加速器只执行 wconv→act→wpool→wnorm 波层子链;
  完整“波层→紧迫度 mult”映射需 WATT+MRT 硬件或软硬接力;
- **虚部=0 简化**: 帧与参数均只走实部 (kc.im、state_field 虚部差分未进硬件);
- ACT_CU 偏置为全局 cfg_b (单 bias), 未按 PROPOSAL 的 imm 域标签/多模式扩展;
- WNORM 对近空域高增益放大定点偏差 (见 §3.2); 功能模型每模式单拍, 未综合/未流水;
- 决策特征捕获用 policy 包装器 (env._feat_ring 上限 12 拍, 早期帧被覆盖)。

## 5. 复现与文件清单 (全部为新文件, 未改既有)
```
cd rtl
iverilog -g2012 -o ../sim/t4_unit.vvp  cn_wave_accel12.v tb_wave_accel12.v && vvp ../sim/t4_unit.vvp
cd ../python && python t4_inner.py          # 生成 python/t4_out/*.mem + 期望/对照
cd ../rtl
iverilog -g2012 -o ../sim/t4_inner.vvp cn_wave_accel12.v tb_p2_inner.v && vvp ../sim/t4_inner.vvp
```
- rtl/cn_wave_accel12.v — 12 像/域 × 6 域 (576 bit) + mode3 ACT_CU (cfg_b)
- rtl/tb_wave_accel12.v — mode0/1/2/3 单元验证 (4 PASS)
- rtl/tb_p2_inner.v — 内环: 2 微批硬件链 vs 镜像 ±2 LSB (2/2 PASS)
- python/t4_inner.py — 帧捕获/量化/镜像/浮点参考/.mem 与期望生成
- python/t4_out/ — frames.mem, cfg.mem, exp_s1..s4.mem (+ 运行中间物)
- python/weights/t4_report_quick.json — 结构化报告
