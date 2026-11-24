# RESEARCH_P0 — 统计化 / 消融 / 基线 (nn_continuum · P0)

> 轨道 owner: p0_*。只读 import 既有模块；未改动任何既有文件（verify.py /
> train_wave_scheduler.py / pcu_virtual_env.py / wave_net.py / toolchain.py / docs 既有 md /
> rtl / rust 均保持原样）。本轨新建文件：
> python/p0_common.py（参数化 run_deep_pipeline 副本 + 特征列置零包装）、
> python/p0_stats.py、python/p0_ablation.py、python/p0_baselines.py、
> python/p0_primitives_seeds.py（primitives 族 8 种子确认, §2.4）、
> weights/p0_report_quick.json、本文档。
>
> 运行环境：Anaconda Python 3.13.5 / numpy 2.1.3 / scipy 1.15.3（P0 未用 torch），32 CPU。
> 三脚本实际运行时长：p0_stats 137 s、p0_ablation v2 89 s、p0_baselines 6 s（每轨 quick ≤ 8 min，均退出码 0）。

---

## 0. 方法与全局约定

既有 train_wave_scheduler.run_deep_pipeline 无 seed 参数且被 _CACHE2 缓存 —— 多种子
重跑必须复制函数体并参数化（铁律要求新文件内复制，不依赖缓存）。p0_common.param_deep_pipeline
即其副本，参数化项：

- **CEM rng 种子**：shallow 基 31、deep 基 41、adapt 基 99，各 + 偏移/seed_bias；
- 训练剖面随机化种子固定 **123**（规范 10 对 + 抖动 3 + 随机 4，共 17 训练对）；
- 电池种子固定 **77**（make_battery(77, 8)，训练阶段不可见）；评估种子固定 (0,1,2)；
- 护栏种子固定 (5,11,0,2)；quick 预算：p0_stats 用 h80/p10/e5/a3，p0_ablation v2 用 h80/p8/e4/a0
  （消融只要 pre-adapt 的 stress_pre，故 with_adapt=False 省时）；p0_baselines 用 h100。

评估改进：既有 evaluate() 按 spec_name 作 dict 键会把同名电池剖面折叠丢样本（本次电池 8 个剖面中
quantum_io_jit 出现 2 次，后者覆盖前者，导致原电池均值系统性偏低约 20 分，如 EDF h100 折叠 −80.4 vs
平铺 −60.0）。本轨统一用 eval_flat() 逐 (spec_idx, seed) 评估，8 spec × 3 seed = 24 样本全计入。

---

## 1. 多种子统计（p0_stats.py）

8 组 CEM 种子偏移（每组完整跑 shallow CEM → deep F12 热启动 CEM → stress 自适应）复现一次
“run_deep_pipeline 级”训练。每量 mean±std（n=8），reward 为虚拟 PCU 环境累计回报。

| 指标 | mean | std | min | max |
|---|---|---|---|---|
| baseline_battery（EDF） | −9.17 | 0.00（确定性） | −9.17 | −9.17 |
| shallow_battery | −11.77 | 2.52 | −15.62 | −8.17 |
| deep_battery | −14.47 | 4.30 | −18.92 | −8.79 |
| deep_canon | +88.38 | 1.47 | +85.33 | +90.20 |
| shallow_canon | +88.37 | 1.13 | +86.93 | +90.33 |
| baseline_test（EDF @ stress） | −90.33 | 0.00 | −90.33 | −90.33 |
| stress_pre（deep 泛化，未自适应） | −70.12 | 14.55 | −101.67 | −51.00 |
| stress_post（护栏自适应后） | −57.50 | 8.26 | −69.33 | −41.33 |

关键差异量（每 run 电池均 reward 差）：

- deep − baseline：均值 −5.31（区间 +0.38 … −9.75；8 次中仅 2 次 deep>EDF）；
- deep − shallow：均值 **−2.70 ± 5.37**（区间 −8.67 … +5.96）；
- adapt_gain（post − pre）：均值 **+12.62**（区间 0 … +42.33；8 次中 6 次 >0，2 次护栏弃用=0）。

**deep-vs-shallow 电池差配对检验**（scipy.stats；方向 = deep − shallow）：

| 测度 | n | wilcoxon p | ttest_rel p | cohen d |
|---|---|---|---|---|
| 每 run 电池均 reward | 8 | 0.250 | 0.198 | −0.503 |
| 每 spec 3-seed 均值（run×spec） | 64 | 0.0969 | 0.159 | −0.178 |

**结论（诚实陈述）**：该 quick 预算（h80/p10/e5/a3）下 deep(F12) vs shallow(F7) 电池差**不显著**
（n=8 层面 p≥0.20；n=64 层面趋向为负但不显著 p≥0.097），点估计为负（deep 略差，效应量小到中）。
自适应收益 adapt_gain 为正且方差大。

### 1.1 与既有“单次原 quick”数字对照（抽样波动）

| 量 | 原 quick（deep_summary.json） | 本次 offset0（同种子，降档预算） | 本次 8-run 均值 |
|---|---|---|---|
| baseline_battery | −80.38（折叠评估） | −9.17（平铺评估） | −9.17 |
| shallow_battery | −75.24 | −12.75 | −11.77 |
| deep_battery | −73.48 | −8.79 | −14.47 |
| deep − shallow | **+1.76** | **+3.96** | **−2.70** |
| stress_pre / post | −94.0 / −87.67 | −66.67 / −60.33 | −70.12 / −57.50 |

不可直接对齐的三处原因：(a) 原 quick 预算大（h100/p14/e6/a4 vs 本 h80/p10/e5/a3）→ 绝对值整体更负；
(b) 原评估折叠同名剖面 → 电池均值系统性更低；(c) 单次冠军选择噪声大 —— **offset0 单次 deep−shallow = +3.96
是 8 次分布中的正向极值，8 次均值反而为 −2.70**：“deep 优于 shallow”这类单次结论在抽样层面不稳健。
stress 自适应收益（+12.6 均值）与深层相对 EDF −90.33 的泛化提升（pre ≈ −70）在 8 次中稳健出现。

---

## 2. 特征族消融（p0_ablation.py，中期评审后 v2）

F12 列族（state_field 复场列 = real 特征值）：primitives{0,1,2,3}｜value{4}｜envelope{5,6}｜
spectral{7,8}｜stream_ema{9,11}｜arc{10}。

### 2.0 v2 协议（修复评审问题）
(1) **硬自检 (a) 掩码机制**：ColZeroPolicy 必须把目标列在传给内层 policy 的状态中**精确置零**、非族列不变、
不改动原输入，且 forward 在训练/评估中被真实调用（计数器>0）。
(2) **硬自检 (b) 输出耦合**：对冠军 θ 用“放大探针状态”（只有族列携带信号、其余列全 0），
置零该族必须改变 forward 输出（max|Δ|>1e-6）。
(3) **独立种子**：每族 seed_bias = 族索引 + 12345（控制与置零共种子），消除与 full 运行同轨迹。
(4) **同种子自身对照**：Δ 相对该族自己的 full-feature 控制（同 seed），不再引用全局 offset0。
(5) 预算减至 pop8/epochs4/h80、with_adapt=False（只需 pre-adapt stress_pre）。
(6) 诊断：control-vs-ablated 的 deep CEM 曲线比对 + 训练后 θ 在真实轨迹上的掩码前向差 + 训练期掩码调用计数。

### 2.1 自检结果
- (a) 掩码机制：**PASS**（6 族各 5 次调用；内层收到的状态在族列精确为 0，非族列逐位相等，原输入未被修改）；
- (b) 输出耦合：**PASS**（放大探针下每族置零都改变输出，max|Δ|=0.3268，来自 wpool/wnorm 简并翻转）。
- (c) 探针状态自检（终审新增）：重采状态集（冠军 θ 驱动，6 剖面 mixed/compute_burst/thermal_wave/quantum_io/
  photonic_stream/stress_variance × seeds 0..2 × horizon 60 = **1080 帧**）上 12 列 real/imag std 均 > 1e-9
  （非零方差列数 = 12/12，**PASS**），并逐列报告 std 与非零帧占比（见 2.2b），不再有未解释的 0。

### 2.2 每族结果（同种子自身对照；Δ = control − ablated）

| 族 | cols | seed_bias | ctl.battery | abl.battery | Δbattery | Δstress_pre | Δcanon | 曲线相同? | 训练后前向Δ |
|---|---|---|---|---|---|---|---|---|---|
| primitives | 0-3 | 12345 | −15.25 | −21.67 | **+6.42** | −14.33 | +0.13 | 否(轨迹分歧) | 0.473 |
| value | 4 | 12346 | −11.12 | −11.12 | 0.000 | 0.000 | 0.000 | 否(惰性分歧) | 0.000 |
| envelope | 5-6 | 12347 | −15.50 | −15.50 | 0.000 | 0.000 | 0.000 | 是 | 0.000 |
| spectral | 7-8 | 12348 | −16.17 | −16.17 | 0.000 | 0.000 | 0.000 | 是 | 0.000 |
| stream_ema | 9,11 | 12349 | −8.92 | −8.92 | 0.000 | 0.000 | 0.000 | 是 | 0.000 |
| arc | 10 | 12350 | −9.21 | −9.21 | 0.000 | 0.000 | 0.000 | 否(惰性分歧) | 0.000 |

种子地板：6 个 control 的 battery 均 −12.69 ± 3.33（min −16.17，max −8.92）。
掩码调用计数：每族训练+评估全程 53,740 次 forward 均经掩码包装（证明掩码不是死代码）。

**L1 结论的适用范围（明确声明）**：本节“quick 预算下 6 族置零重训 Δ≈0 / 同种子全同”的结论**仅对该预算**
（p0_ablation v2 重训对照 pop8/epochs4/h80；p0_stats 的 pop10/epochs5/h80 多偏移同族证据）成立 —— 该预算下
CEM 收敛到**输入不敏感静态解**（读出口偏置主导），训练适应度对任何特征列掩码不变。更大预算（如原 quick
h100/p14/e6）或修改读出口后，F12 特征的可学性与消融边际需重测，**不得外推**。

**full/ablated 同种子重训在 6 族上全同 = 解空间退化**：同种子 + 输入不敏感解 ⇒ 每个采样候选在掩码前后的
适应度逐位相等 ⇒ CEM 轨迹逐 epoch 相同（envelope/spectral/stream_ema 曲线全等已实证；value/arc 仅在惰性
参数方向分歧、指标仍相等）。这不是缓存复用/掩码失效——自检 (a)(b) 与 53,740 次经掩码的 forward 调用已排除
代码路径问题，并由 2.2b/2.3 的 L2 冠军 θ 探针佐证（读出口实值塌缩、1080 帧中 98.1% 输出 = 静态基线）。

**读数**：
- primitives 是唯一在训练层面被掩码改变结果的族（单种子轨迹分歧 + Δ≠0）：v2 的 seed_bias=12345 下移除它使
电池 −15.25→−21.67（Δ +6.42），stress_pre −97.0→−82.7（Δ −14.33，反方向），canon +0.13 微降；训练后 θ 在真实
轨迹上仍有 0.47 的前向耦合。**但 T1 多种子确认（§2.4，8 个 seed_bias = 12345+k·1000）判定该效应不可靠**：Δbattery
mean +2.61 ± 5.27、符号不一致（5 正 / 2 负 / 1 零）、wilcoxon p=0.172 / ttest p=0.204 —— v2 的 +6.42 是单种子
（其 control 落在种子地板端）的抽样幸运值，不构成稳健消融证据。
- 其余 5 族 Δ 全为 0.000：envelope/spectral/stream_ema 的 control 与 ablated **CEM 曲线逐 epoch 相同**
（解空间退化 → 轨迹相同 → 结果相同）；value/arc 曲线虽因惰性参数方向而分歧，最终指标也相等。
其训练后 θ 在真实轨迹上前向差为 0（对这些族输入在输出上不可观测）。

### 2.2b L2 特征足迹探针 v2（冠军 θ；状态重采后列级判别）

探针 = 原大预算冠军 θ（weights/wave_policy_deep_quick.npz），状态集为上述 1080 帧繁忙轨迹（终审前仅
20-tick 短窗口，多数列在空队/早期≈0，现已修正为冠军 θ 驱动的 6 剖面 h60 采集）。逐列置零 → max|Δmult|；
每列附 real_std 与 real 非零帧占比（自检见 2.1c），零 Δ 列一律给出判别，不留未解释 0：

| col(语义) | 列族 | Δ(前向) | real_std | nz_frac | |u| | |v| | 判别 |
|---|---|---|---|---|---|---|---|---|
| 0 qlen | primitives | 0.0000 | 0.134 | 0.214 | 0.64 | 0.73 | 有信号但读出口不传递 |
| 1 slack | primitives | 0.0000 | 0.277 | 0.212 | 1.06 | 0.75 | 有信号但读出口不传递 |
| 2 load-util | primitives | **0.3268** | 0.291 | 0.950 | 1.38 | 0.97 | 有信号且耦合(翻转) |
| 3 heat | primitives | **0.3268** | 0.066 | 0.789 | 0.48 | 0.74 | 有信号且耦合(翻转) |
| 4 head_value | value | 0.0000 | 0.271 | 0.214 | 2.73 | 0.76 | 有信号但读出口不传递 |
| 5 arr_ema1 | envelope | 0.0000 | 0.049 | 1.000 | 0.50 | 2.61 | 有信号但读出口不传递 |
| 6 vel | envelope | **0.2982** | 0.021 | 0.869 | 0.56 | 1.69 | 有信号且耦合(翻转) |
| 7 spectral_idx | spectral | **0.3268** | 0.078 | 0.044 | 0.75 | 1.35 | 有信号且耦合(翻转) |
| 8 spectral_str | spectral | **0.3268** | 0.201 | 0.712 | 2.25 | 2.16 | 有信号且耦合(翻转) |
| 9 comp_ema | stream_ema | 0.0000 | 0.022 | 0.609 | 0.87 | 0.55 | 有信号但读出口不传递 |
| 10 arc | arc | **0.3268** | 0.259 | 0.557 | 1.73 | 1.19 | 有信号且耦合(翻转) |
| 11 miss_ema | stream_ema | 0.0000 | 0.026 | 0.024 | 0.74 | 0.36 | 有信号但读出口不传递 |

耦合列 {2,3,6,7,8,10}（相对负载/热/包络速度/谱像/弦长）在 1080 帧真实状态下可触发离散翻转；零 Δ 的 6 列
{0,1,4,5,9,11} 均带非零方差（qlen/slack 方差 0.13–0.28、value 的 |u|=2.73、arr_ema1 的 |v|=2.61），判别为
“**有信号但读出口不传递**”：这些列与同域其它列共存（如 value 与 qlen/slack 同现），单列置零不会把整行压到
精确 0，故不触发翻转 → Δ=0 是翻转机制的构造性结果，而非特征在采集中无信号（列 std 表佐证）。

**判别规则与结论修正（列 std 判别证据）**：上表 real_std 是每列实部在全部 1080 个采集帧上的标准差 ——
任何一列的 Δ=0 结论**只在采集中该列被真实激励（real_std 显著 > 0）时才成立**；若某列 std≈0
（如空队/早期队列下 head_value/arc/comp_ema/miss_ema 可能恒近零），其 Δ=0 只能归因于“**特征近零、未激励**”，
**不能**归因于“读出口挤压”。据此修正：
- 终审前 20-tick 弱采集下 col 4/5/9/11 等 std≈0，彼时这些列**不可判别**（保守结论仅为“非零列 {2,7,8} 上测得
  敏感度”，其余列需含负载时段的长 trace 才能判别）；
- 本版已改用含负载长采集（冠军 θ 驱动，6 剖面 × seeds 0..2 × h60 = 1080 帧），**12 列 real_std 全部 > 0.02**
  （min col6=0.021, col9=0.022），故上表 12 列均可判别：敏感列 {2,3,6,7,8,10}（Δ>0）与零 Δ 列 {0,1,4,5,9,11}
  （std>0 但读出口不传递）都建立在被激励的列上；
- 因此“读出口信息瓶颈/挤压”结论只对 **std>0 的列** 声明；复现或改用其它采集时须先核对列 std（见 JSON
  champion_theta_probe.col_std），std≈0 的列一律标“不可判别”，不作 Δ 归因。

### 2.3 根因 —— 波网络读出口的输入不变性（架构级发现）

分层追踪（wave_net.py 只读）显示：watt 把每域压成单个复标量并沿特征轴广播 → wpool 取 |·| 均值得实值 →
wnorm 除以其自身模长 → z[:,0] = +1（除精确退化帧为 0）→ readout u = Re(r·z[:,0]) + b ∈ {Re(r)+b, b}。
即 **mult 是每域常量 1+softplus(Re(r)+b)，仅在 wconv/act 整行恰好归零的测度零帧上离散翻转到 1+softplus(b)**。
验证（v2 繁忙状态集）：冠军 θ 在 1080 个真实状态帧上 **1060 帧 (98.1%) 输出恰等于静态基线**，仅 20 帧出现
max 0.327 的离散翻转。后果：任意输入特征列几乎不改变输出 → 特征族在训练/评估中基本不可观测 → (i) deep F12
≈ shallow F7（§1 不显著）；(ii) L1 同种子重训全同是**解空间退化**（静态解 + 适应度对掩码不变）——架构使然，
不是掩码失效或缓存复用（自检 a/b/c + 列 std 表佐证）。

消融排名（v2 单种子对照，按 |Δbattery|）：primitives(6.42) > value = envelope = spectral = stream_ema = arc(0.00)。
冠军 θ 前向耦合列扩为 {2,3,6,7,8,10}（见 2.2b），但 **T1 多种子（§2.4）判 primitives 的训练层效应不可靠**
（8 种子 Δbattery mean +2.61 ± 5.27，符号不一致，p≥0.17），故 primitives 在排名中居首只是单种子幸运值，不构成
稳健证据；谱像/envelope/arc 在冠军 θ 上虽有前向耦合，quick 预算的静态解并未学会利用。要兑现 F12 特征栈价值，
需改读出口（去掉 wpool→wnorm 的实值塌缩、保留相位/列间结构）。

### 2.4 primitives 族多种子确认（T1，python/p0_primitives_seeds.py）

对 primitives (cols [0,1,2,3]) 的 control/ablated 对照扩到 8 个种子偏移：
seed_bias = 12345 + k·1000 (k=0..7)，预算与 v2 相同（pop8/e4/h80、with_adapt=False）。k=0 与 v2 原行逐位一致
（ctl −15.25 / abl −21.67）→ 复现校验通过。逐种子 Δ = control − ablated（>0 表示移除 primitives 使 abl 更差）：

| k | bias | ctl.battery | abl.battery | Δbattery | ctl.stress_pre | abl.stress_pre | Δstress_pre |
|---|---|---|---|---|---|---|---|
| 0 | 12345 | −15.25 | −21.67 | +6.42 | −97.00 | −82.67 | −14.33 |
| 1 | 13345 | −13.96 | −20.25 | +6.29 | −58.33 | −63.00 | +4.67 |
| 2 | 14345 | −16.62 | −13.00 | −3.63 | −62.33 | −71.67 | +9.33 |
| 3 | 15345 | −13.58 | −20.04 | +6.46 | −73.33 | −77.33 | +4.00 |
| 4 | 16345 | −9.33 | −16.50 | +7.17 | −48.00 | −44.67 | −3.33 |
| 5 | 17345 | −14.62 | −19.21 | +4.58 | −69.00 | −70.00 | +1.00 |
| 6 | 18345 | −17.29 | −10.88 | −6.42 | −41.33 | −62.33 | +21.00 |
| 7 | 19345 | −14.79 | −14.79 | 0.00 | −61.33 | −61.33 | 0.00 |

Δbattery mean +2.61 ± 5.27（min −6.42，max +7.17）；Δstress_pre mean +2.79 ± 10.15；Δcanon mean +0.18 ± 1.44。
配对检验（n=8）：battery wilcoxon p=0.172 / ttest p=0.204 / cohen d=+0.50；stress_pre wilcoxon p=0.375 / ttest p=0.462。
定级：**unreliable** —— 符号不一致（5 正 / 2 负 / 1 零），p≥0.1；v2 中 primitives 的 +6.42 标注已按此改写为
“不可靠的单种子抽样值”。注意 k=7 时 ctl≡abl（Δ=0.00）是该种子解空间退化的体现（输入不敏感解，掩码无效果）。

---

## 3. 基线表（p0_baselines.py）

评估网格：电池 make_battery(77, 24) × seeds(0,1,2)、规范 5 剖面 × seeds 0..4，horizon=100。
策略全部只输出 mult(D,)：EDF(env.run(None))；value-EDF(mult=1+0.5·(4·feat4+1)，feat4=state 实部[d,4]=队首价值/4)；
LPT-近似(mult=1+0.3·qlen，qlen=6·feat0，**诚实代理**：队首 work 不在 state_field 观测中，用队深代理)；
随机 urgency(固定 rng, U[0.6,2.6])；均匀 2.0；deep_ref=F12 冠军 θ（原大预算，零样本）。

| policy | battery R | battery miss | battery util | canon R | canon miss | canon util |
|---|---|---|---|---|---|---|
| edf | −71.07 | 0.181 | 0.928 | +107.52 | 0.010 | 0.865 |
| value_edf | **−64.19** | 0.188 | 0.928 | +106.12 | 0.011 | 0.873 |
| lpt_proxy | −90.64 | 0.198 | 0.929 | +103.16 | 0.014 | 0.869 |
| random_urgen | −93.26 | 0.202 | 0.930 | +97.12 | 0.023 | 0.873 |
| uniform2 | −71.07 | 0.181 | 0.928 | +107.52 | 0.010 | 0.865 |
| deep_ref | **−63.36** | 0.188 | 0.927 | **+108.36** | 0.009 | 0.867 |

电池难度分层（24 spec 按 EDF miss_ratio 三分位：easy≤0.062, mid≤0.237, hard>0.237）各策略均 reward：

| policy | easy | mid | hard |
|---|---|---|---|
| edf | +91.08 | +3.54 | −307.83 |
| value_edf | +89.33 | +2.58 | −284.50 |
| lpt_proxy | +90.12 | −16.42 | −345.62 |
| random_urgen | +77.04 | −14.96 | −341.88 |
| uniform2 | +91.08 | +3.54 | −307.83 |
| deep_ref | **+93.62** | +1.38 | **−285.08** |

读数：

1. **value-aware 有真实收益**：value_edf 电池较 EDF **+6.88**（主要来自 hard 层 −284.5 vs −307.8），
   canon 基本持平；miss 略升而 reward 升 → 以牺牲低价值作业换高价值完成（P/Q 溢价域保护）成立。
2. **deep_ref（训练波网络）最佳**：电池 −63.36（较 EDF +7.71）、canon +108.36（+0.84），hard 层 −285.08
   与 value_edf 并列最优、easy 层最高 → 其“策略”等价于每域常量 urgency（见 §2.3）+ 少量离散翻转，
   恰好学到 value-aware 型的静态优先级，故表现接近 value_edf。
3. **均匀 2.0 ≡ EDF（完全一致）**——常量 urgency 不改变 argmin 次序，作内部健全性校验通过。
4. **LPT-代理/随机劣于 EDF**：队深代理无 work 信息且放大长队（hot-domain 抢先）→ hard 层大幅恶化；
   随机策略证明排序质量（不只是速率）决定回报。

---

## 4. 产出与复现

- python/p0_common.py：param_deep_pipeline(offset, seed_bias, with_adapt, return_policy, …)
  （run_deep_pipeline 副本，参数化种子/预算/列置零）、带计数与断言自检的 ColZeroPolicy、eval_flat。
- python/p0_stats.py → 报告 §1（8 偏移并行，137 s）。
- python/p0_ablation.py → 报告 §2（v2：同种子自身对照 × 6 族 + 硬自检，89 s；L2 探针 v2 用
  --probe-only 重采繁忙状态 + 列 std 诊断，1.4 s；python p0_ablation.py --probe-only 可单独复现）。
- python/p0_baselines.py → 报告 §3（电池 n=24 + 规范 + 难度分层，6 s）。
- python/p0_primitives_seeds.py → 报告 §2.4（primitives 族 8 种子确认，101 s）。
- weights/p0_report_quick.json：顶层 {multi_seed, ablation, baselines, primitives_multiseed}；multi_seed 段
  未经消融重跑改动；ablation 段含 self_checks(a/b/c)/per_family(各族 control/ablated/Δ/曲线相同/训练后前向Δ/
  掩码调用数)/ranking_by_abs_delta_battery/seed_floor/champion_theta_probe(collection 1080 帧 + per_column 含
  real_std/nz_frac/|u|/|v|/diagnosis + col_std + nonzero_coupling_cols + 自检)/architecture_note；
  primitives_multiseed 段含 per_seed/summary/paired_tests/grade。全部确定性种子，重跑即复现。
- 未触碰任何既有文件。

### 局限
1. 绝对值受 horizon/预算影响大（h80 与 h100 电池回报不可直接比）；跨预算只比较相对差（§1.1 已注明）。
2. quick 预算（p10/e5/h80 与消融 p8/e4/h80）偏小；primitives 族已由 T1 多种子（§2.4, n=8）定级为效应不可靠
   （符号不一致, p≥0.17）；若要在更大预算下复核其特征边际需另行扩大预算。
3. §2.3 输入不变性是 wave_net.py 读出口的既有架构性质（wpool→wnorm 实值塌缩）；消融结论针对该架构，
   不改读出口则 F12 特征族几乎不可学。
4. 电池回报被少量灾难性 spec（rand_sin/rand_onoff）主导，均值易受长尾影响；per-spec 明细在
   p0_report_quick.json 各段可查，以备分位数再分析。