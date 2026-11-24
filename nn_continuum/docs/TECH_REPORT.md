# nn_continuum P0–P3 研究报告 (TECH_REPORT)

> 整合状态: **P0–P3 全部完成并复验** (P0/P1/P2/P3 agent 轨 + 主轨; 数值见各节)。

## 摘要 (一页)
- 系统: 连续化伴侣层(弦/唯象/泛域波场/QTM双解释/nnqs)三语言验证 V1..V15 + Rust 10/10 + RTL 5/5 全绿 (回归 2 次);
- P0: 8 种子统计 → quick 预算下 deep(F12) vs shallow(F7) 不显著 (p≥0.20; n=64 p=0.097 负向趋势), 原单次
  "+1.8 优势"系分布正极值 (均值 −2.70±5.37); stress 自适应稳健 (+12.6 均值); value-aware/深度策略 > EDF
  (+6.9/+7.7), 均匀2.0≡EDF 健全校验过; 消融: L1 静态解 Δ=0, L2 冠军足迹仅 {2,7,8} 有效 → 读出口信息瓶颈
  (主agent 列std 诊断排除特征近零混淆);
- P1: PPO-lite-F12 最优 (电池 −74.7 > EDF −80.4, stress −94.3 vs −152.7; 450 局 ≈ wave-net CEM 1547 局水平);
  REINFORCE 无值函数不稳; 时序16帧编码 > 单帧 (同 REINFORCE); 特征×优化器需匹配;
- P2: env v2 (依赖链/抢占/拓扑基线表) · cosim 闭环 (60 决策→QIS 73 行→iverilog 回放 PASS) · 噪声破裂
  κ*=0.04 (Δ 判据全程未破) · 波算子加速器 4/4 PASS · ACT_CU 提案;
- P3: 测地采样态保真 ≈1e-16; Q1.7 器件 (N·2.7e-3)² 律 / 上界 N·Δ_q; 主轴QQ 轴约束失效; 几何弦长亏包络
  assert 全 N; 安全穷举 A1/A2/A3 + .smv;
- 方法学附加: 发现并修复 evaluate() 同名剖面折叠 bug (−80.4 vs −60.0)。
- 系统: 连续化伴侣层(弦/唯象/泛域波场/QTM双解释/nnqs)三语言验证 V1..V15 + Rust 10 + RTL 5 全绿;
- P0 统计化: 8 种子报告 ✅ (见 §2; 消融修正重跑) · P1 梯度 RL: 运行中 (raw 37KB) · P2 ✅ (见 §4) · P3 ✅ (见 §5)。

## 1. 系统与方法 (见 README / ARCHITECTURE / WAVE_NN_SCHEDULER)

## 2. P0 统计化结果 (p0_report_quick.json; 8 种子, 缩减预算 pop10/e5/h80)
- 多种子 mean±std: battery baseline −9.17(定) | shallow −11.77±2.52 | deep −14.47±4.30;
  canon: deep 88.38±1.47 ≈ shallow 88.37±1.13; stress: baseline −90.33 | 浅泛化 −67.7±11.3 |
  深泛化 −70.1±14.6 | **深自适应 −57.5±8.3** (guard 6/8 生效, 部分 adapt_gain 0)。
- deep-vs-shallow battery 配对: 每run diff −2.70±5.37 (wilcoxon p=0.25, t=0.198, d=−0.50);
  per-spec(n=64) p=0.097/0.159 — **缩减预算下不显著**; 原 full-quick (pop14/e6/h100) 的
  deep 优势 (+1.8 vs 浅, +6.9 vs 基线) 为**预算敏感**结果 (诚实标注)。
- 稳健结论: 随机化训练 + 自适应在 stress 剖面大幅且稳健 (≈+33 reward vs 基线, std 8);
  canon 域内两策略持平。
- 消融 (RESEARCH_P0 §2, v2 同种子对照 + 硬自检): 掩码完整性断言 (53,740 次 forward 全经掩码) + 输出耦合断言 PASS;
  6 族同种子 control−ablated: primitives Δbattery=+6.42 (方向不一致 → 中等可信, 需多种子), 其余 5 族 Δ=0.000
  且 CEM 曲线逐 epoch 相同 — 架构根因 (watt→wpool→wnorm 读出口实值塌缩, 冠军θ 200 帧中 98.1% 输出=静态基线,
  输入仅在测度零帧可观测) 证明非掩码失效而是输入不可观测; 种子地板 −12.69±3.33;
  L2 冠军θ足迹: 有效编码列 {2,7,8}; 方向: 改注意力读出/去广播使 F12 可学。
- 基线对照: [待并入 p0_baselines.py 结果]

## 3. P1 梯度 RL (RESEARCH_P1.md / p1_report_quick.json, 完成)
同架构 (MLP 2DF→32→D, mult=1+softplus) 同 17 训练对同预算对照 (battery=make_battery(77,8) 折叠语义):

| 方法 | 局数 | battery | stress | canon | 备注 |
|---|---|---|---|---|---|
| EDF | 0 | −80.38 | −152.67 | — | 基线 |
| CEM-MLP-F7 | 782 | −114.29 | −143.00 | 99.9 | 零阶, 4.8k 维 |
| CEM-MLP-F12 | 782 | −98.71 | −126.00 | 101.1 | |
| REINFORCE-F7 | 700 | −106.05 | −128.33 | 103.9 | 高方差 |
| REINFORCE-F12 | 800 | −112.14 | −145.67 | 102.0 | 漂移 (确定性和 350→65) |
| REINFORCE-temporal16-F12 | 400 | −95.81 | −121.33 | 100.9 | 时序1D卷积编码 |
| **PPO-lite-F12** | 450 | **−74.67** | **−94.33** | **105.9** | 值基线+GAE+clip |

结论: ① 梯度 (PPO-lite) 同参数空间远胜零阶 CEM, 且 450 局 ≈ wave-net CEM 1547 局的零样本水平 (~3× 样本效率);
② 纯 REINFORCE 无值函数不稳 (该环境每步 credit 需 GAE/值基线消方差); ③ 时序编码 (16帧 per-domain conv) 显著优于
单帧 REINFORCE (同 400 局口径), 未跑 PPO 列为后续; ④ F12 价值依赖优化器匹配 (CEM-F12>F7 而 REINFORCE 相反);
⑤ 局限: quick 局数 <1400、单种子、每步奖励归因假设、σ/熵/lr 未调参 — 均限 quick 预算。

## 4. P2 环境与闭环 (完成)
4.1 env v2 (pcu_env_v2.py): 依赖链/抢占/网格拓扑; 争用套件 12 格 → weights/envv2_summary.json:
    依赖链显著加压 (compute_burst deps2: miss 7→28); 抢占双刃 (quantum_io deps0 +12, compute_burst −12)。
4.2 cosim 闭环 (p2_cosim.py + rtl/tb_p2_replay.v, 独立复验 PASS):
    深策略 60 决策 → policy_trace.csv → trace.qis2 (73 条 QIS 流, 12 微批×6 波算子) → p2_replay.mem →
    cn_qtm_sched 串行回放 replayed=60 无死锁; 决策直方 {0:1, 3:59} (高压力饱和段→满脉冲)。
4.3 噪声鲁棒 (p2_noise.py): C2 契约破裂边界 — Rabi π 于 κ*=0.04 (λ=0) dev_ideal>0.05; H 门于 κ=0.12;
    双解释 Δp1 始终 ≤0.019 (<0.03, 去极化/阻尼对两解释对称) — 破裂由"对理想偏离"主导, 非解释间分歧。
4.4 RTL 波算子加速器 (cn_wave_accel.v + tb_wave_accel.v, 4/4 PASS):
    WCONV(3抽头实核复卷积: 直流64/斜坡48 精确) · WPOOL(幅度像) · WNORM(域均幅归一); 综合候选(除法用 LUT 近似), 见注释。
4.5 ACT_CU 提案 (docs/PROPOSAL_ACT_CU.md): 0x2E 语义/硬件映射/评审清单; 未入 QIS SSOT (V7 保持)。

## 5. P3 形式化 (RESEARCH_P3.md / p3_report_quick.json, 完成)
- 三段式: (i) 测地采样+端点精确旋转 ⇒ 态 1−fid ≤ 6.7e−16 (全 N, 与主轨 p3m 交叉一致);
  (ii) 器件律: Q1.7 纯量化 mean ≈ (N·2.7e−3)² (N=8: 2.6e−4 → 128: 0.121, log-log≈2.2),
  保守上界 1−F ≤ N·Δ_q; 主轴QQ轴约束器件 loss≈0.5 饱和 (设计约束→Euler 分解);
  (iii) 几何弦长亏 ε_chord ≤ C1·L³/N² + C2·L²/N (C1=1/24 解析, C2=0.515 折点校准),
  单弧弦实测斜率 −2.00 验证 ℓ³/24 律; assert_ok=true 全 N (ratio≤0.34)。
- 安全穷举 (p3_safety.py): A1 无死锁 (6 实例族; 过载族 stuck 状态如实标注, 无可用动作);
  A2 截止期可满足: 可行族 min_miss=0, 过载族=3; A3 deep≤EDF (20 实例, 4=4 miss)。
- SMV: p3_smv/p3_qtm_sched.smv (2PCU×2域, 时钟/队列/忙/miss 状态; 属性 P1/P2/P3 ↔ BFS A1/A1b/A2),
  本机无 nuSMV 二进制 → RESEARCH_P3.md 附校验命令, BFS 同属性数值对照。
5.1 主轨交叉检验 (docs/P3_SAMPLING_BOUND_DERIVATION.md + p3m_chord/p3m_q17):
    测地采样+端点精确旋转 ⇒ 态保真损失 ≈ 1e-16 (任何 N);
    Q1.7 逐 token 器件: mean loss (N·2.7e-3)² 律 (N=8: 2.6e-4 → N=128: 0.121, log-log≈2.2), 上界 1−F ≤ N·Δ_q;
    轴约束(主轴QQ)器件对随机轴弦失效 (loss≈0.5 饱和) — 需 Euler 式轴分解。
5.2 agent 轨 (p3_bounds.py/p3_safety.py, 复跑 exit 0): 弦-弧亏包络 ε_chord ≤ C1·L³/N² + C2·L²/N
(C1=1/24 解析, C2=0.51529 折点校准; actual ≤ 2·bound 全 N, worst ratio 0.34; 单弧斜率 −2.00 验证 ℓ³/24);
安全穷举: A1 无死锁 (可行/随机族 0 汇点; 过载族容量性悬置 1102 已标注非死锁), A2 min_miss 可行 0/过载 3,
A3 deep≤EDF (20 实例 4=4); SMV: p3_smv/p3_qtm_sched.smv (P1/P1b/P2/P3 ↔ BFS), 校验命令见 RESEARCH_P3.md。

## 6. 局限与下一步
- 快配置 CEM/RL 预算小: P0 统计与 P1 对照决定深/浅结论的统计强度;
- env v2 的抢占策略目前是启发式 — 可训 (F=10 策略已能驱动, 见 pcu_env_v2 __main__);
- RTL 加速器未综合 (无 yosys): 面积/时序留待工具;
- cosim 回放为外环 (exp_sel 档位化), 非逐指令内环 — 内环需 wave_accel 接入。


## 6bis P0-P3 后续五项 (T1-T4 完成, T5 草稿 docs/PAPER_DRAFT.md)
- T1 primitives 多种子 (n=8): Δbat +2.61±5.27 符号不一致, p=0.172/0.204 → **unreliable** (RESEARCH_P0 §2.4);
- T2 去塌缩读出口: percol/attn_pool 同协议电池 −72.1/−75.7 vs 塌缩 flat −89.7 (Δ+17.6/+14.0), 输入可观测性解锁;
  primitives 消融符号跨种子不一致 → 稳健方向利用待大预算/PPO; flat 阴性对照复现 P0 (RESEARCH_T2.md);
- T3 时序16×PPO-lite (450局): battery −89.5/stress −158.3 < 单帧 PPO-F12 −74.7/−94.3 → 强算法上无免费时序增益 (RESEARCH_P1 §3);
- T4 cosim 内环: cn_wave_accel12 4 模式 PASS (ACT_CU mode3 modReLU 真硬件化), 2 微批×72 lane 逐位定点链 PASS,
  WNORM 近空域敏感度 26-37 LSB 已标注 (RESEARCH_T4.md); 主轨独立复跑 iverilog 全绿;
- 回归: run_verify 保持 15/15/10/5; accel12/内环 tb 独立 4+2 PASS。
## 附录
A 复现命令: run_verify.ps1; python p0_stats.py / p1_*.py / p2_cosim.py / p2_noise.py / p3_*.py
B 文件清单: p0_*/p1_*/p2_*/p3_*/p3m_* + docs/RESEARCH_P{0..3}.md + docs/PROPOSAL_ACT_CU.md + pcu_env_v2.py
C 资产映射: docs/MAPPING.md