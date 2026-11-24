# RESEARCH P2 — Cosim 闭环 + 噪声鲁棒性 (owner: p2_*)

> 轨 P2 (C2a cosim 闭环 / C2b 噪声鲁棒). 全部新文件带 `p2_` 前缀; 既有文件只读。
> quick 预算内完成: 两个 python 脚本 + iverilog RTL 回放全绿, 自检退出码 0。

## 1. C2a — cosim 闭环: python 决策轨迹 → QIS-1 流 → RTL 回放

### 1.1 闭环定义
- 决策源: `weights/wave_policy_deep_quick.npz['theta']` (73 参, 深 F=12 策略)
  → `wave_net.WaveNetPolicy(n_features=12).set_params` 复现;
- 环境: `PCUVirtualEnv("mixed", seed=0, horizon=60, deep=True)` + `trace=True`,
  每 tick 记录调度决策 `mult ∈ R^6` (域通道 E/T/M/P/Th/Q 的紧迫度乘子, env 已 clip 到 [0.1,10]);
- QIS-1 指令流: 每 **5 tick 一个微批** = 波网络策略一次前向 pass; 六条指令
  `WCONV/WATT/WPOOL/WNORM/ACT_CU(0x2E)/MRT` 的 `imm` 分别携带六条 lane 的紧迫度
  (Q1.6 量化 `int(mult*64)`), 波寄存器 rd=2, MRT rd=0 把紧迫度读给调度器, `HLT` 收尾;
- RTL 回放: 决策轨迹写成只读 ROM (`p2_replay.mem`, 每行 `tick<<2 | exp_sel`),
  新测试平台 `rtl/tb_p2_replay.v` 实例化既有 `cn_qtm_sched` (未改任何既有 rtl),
  按 ROM 串行触发 `go`, 逐条回放 qubit 实验并累计 `done`, 结束打印 `replayed=ROM长度`。

`exp_sel` 语义: 2-bit 脉冲面积档 — 把每 tick 全域峰紧迫度 `max_d mult_d` 线性归一化到
trace 内 `[min,max]` 后取 `round(3·x)`:`0`=离散 H(低紧迫/EDF 快路径,离散通道),
`1/2/3`=连续 π/2 / π / π+tune(连续通道,高紧迫 = 更大脉冲面积)。
因此回放同时锻炼**离散门通道与连续微旋转通道**两条 lane。

### 1.2 观测结果 (60 tick, mixed/seed0)
| 量 | 值 | 备注 |
|---|---|---|
| trace 决策数 | 60 | `policy_trace.csv` 60 行 (t,mult0..5) |
| QIS-1 指令行 | 73 | 12 微批 × 6 + HLT; opcode 全过 `toolchain.QIS_TABLE` 校验 |
| 运行奖励 | +75.0 | completed=31 missed=0 util=0.931 |
| 决策节流 | throttled=52 | 高利用 (mean_util>0.85) → 特征滞后 lag≤3, 策略仍被调用 |
| exp_sel 直方 | {0:1, 3:59} | t0 低谷 → 离散 H; t≥1 峰紧迫 → 连续 π(满功率) |
| RTL 回放 | `replayed=60 slots_served=60 cont_ticks_total=3776` | **PASS**, 无死锁 |

观测到的策略行为: 深策略在 60 tick 窗口内学习到一个**近静态**紧迫度剖面
(E/T/M/P/Th ≈ const; Q 域在 t≥1 升到 1.986 满乘子) — 高压力饱和段策略主要靠
静态剖面 + 节流兜底, 动态差异集中在少数 tick。这是 2-bit 档位化后直方集中于 {0,3} 的原因。

### 1.3 产物与复现
```text
python/p2_cosim.py             # 生成 trace.csv / trace.qis2 / p2_replay.mem / 报告(json)
python/p2_out/policy_trace.csv# 每行 t,mult0..5 (60 决策)
python/p2_out/trace.qis2      # QIS-1 流 (73 指令行, hexdump 风格 + 注释)
python/p2_out/p2_replay.mem   # RTL ROM (60 行 tick+exp_sel)
rtl/tb_p2_replay.v            # 新 tb (只实例化既有 cn_qtm_sched)
python/weights/p2_report_quick.json
```
复现 (需 iverilog):
```bash
cd python && python p2_cosim.py
cd ../rtl
iverilog -g2012 -o ../sim/p2_replay.vvp tb_p2_replay.v cn_qtm_sched.v cn_gate_lane.v cn_cont_lane.v ../../qtm_gates.v
vvp ../sim/p2_replay.vvp   # -> replayed=60 ... P2 COSIM REPLAY PASSED
```

## 2. C2b — 噪声鲁棒性: 双解释一致性契约的破裂边界

### 2.1 方法 (纯 numpy; 只读 import qtm_dual / bloch_string)
- 实验 A: H 门 (复制 `qtm_dual.experiment_h` 逻辑) — 理想 p1 = 0.5;
- 实验 B: Rabi π (复制 `qtm_dual.experiment_x_pi` 逻辑: ODE 轨迹→弦→128 段 QQ token 在
  `DiscreteInterp` 上 Q1.7 重放) — 理想 p1 = 1.0;
- 测量前施加 (两解释器各自末态, 先归一化):
  * 去极化 λ: `ρ → (1−λ)ρ + λ·I/2`;
  * 振幅阻尼 κ: Kraus `K0=diag(1,√(1−κ))`, `K1=√κ·|0⟩⟨1|` (对 |1⟩ 幅 √(1−κ));
- 网格 λ,κ ∈ 0..0.2, 步 0.02 (11×11, 两噪声同时施加, 先去极化后阻尼);
- 契约: `Δ=|p1d−p1c| ≤ 0.03` **且** 两解释 `|p1−p1_ideal| ≤ 0.05`;
  破裂点 = 扫描序 (λ 外层升序, κ 内层升序) 首个违规网格点。

### 2.2 破裂边界数值

| 实验 | 基线 p1d/p1c (无噪) | 首个破裂点 (λ*,κ*) | 破裂量 | 主导判据 |
|---|---|---|---|---|
| A: H 门 | 0.5000 / 0.5000 | **(0.00, 0.12)** | Δ=0.000 dev=0.060 | 偏离理想 (κ) |
| B: Rabi π | 0.9807 / 1.0000 | **(0.00, 0.04)** | Δ=0.0186 dev=0.0586 | 偏离理想 (κ) |

联合(两实验任一先破)边界: **(λ*=0.00, κ*=0.04)**。

解释: 两实验的破裂都由**振幅阻尼 κ** 主导而非去极化 λ —— 因为两个观测点恰好是
去极化不变点 (p1=0.5 时 `(1−λ)·0.5+λ/2 = 0.5` 恒定; p1=1 时 `(1−λ/2)` 变化较缓,
λ=0.1 才到 dev=0.05), 而阻尼直接线性拉低 p1 (B: p1→(1−κ)·p1)。
Δ 判据在整表从未触发 (两种解释的态几乎同向被压, 差被共同因子缩放);
B 的离散侧因 Q1.7/弦段重放有 ~0.019 的基线差, 使破裂点比 A 提前 (0.04 vs 0.12)。

`Δ≤0.03` 的**离散-连续一致契约本身**在 0..0.2 噪声区间全程未破裂
(B 最大 Δ≈0.019 < 0.03): C2 双解释一致性在低噪声区是稳健的; 首先消耗的是
对理想末态的保真预算 (`|p1−p1_ideal|≤0.05`)。

### 2.3 产物
- `python/p2_out/noise_table.csv`: 242 行 (2 实验 × 121 网格点), 列 exp/lam/kappa/p1_ideal/p1d/p1c/delta/dev_ideal_d/dev_ideal_c/viol;
- `python/p2_out/noise_report.json` + `weights/p2_report_quick.json['noise']`。

## 3. 交付检查
- 新文件: `python/p2_cosim.py`, `python/p2_noise.py`, `rtl/tb_p2_replay.v`,
  `python/p2_out/{policy_trace.csv,trace.qis2,p2_replay.mem,noise_table.csv,noise_report.json}`,
  `docs/RESEARCH_P2.md`, `python/weights/p2_report_quick.json`;
- 未触碰任何既有文件 (仅 `weights/p2_report_quick.json` 为新报告文件, 前缀轨归属);
- quick 墙钟: 两脚本 + iverilog/vvp 回放合计远小于 8 分钟; 全程退出码 0。

## 4. 局限与下一步
- 60 tick 窗口内深策略近静态 (节流主导), 决策档位集中在 {0,3}: 更长 horizon / 低载剖面
  能展示更丰富的 4 档轨迹 (可复用 `p2_cosim.py` 的 `exp_sel_map` 归一化);
- QIS 流把六 lane 紧迫度打包进六条指令的 imm, 属本轨自定义编码 (注释中已声明),
  与 toolchain SSOT 的 opcode 语义一致但 imm 含义扩展;
- 噪声仅在 p1 层面测契约; 若加状态保真度判据 (fid ≥ 0.97) 破裂点会更早 (去极化也伤 fid),
  可作为 env v2 / TECH_REPORT 的补充测量。
