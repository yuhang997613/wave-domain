# ROADMAP P0–P3 — nn_continuum 全轨研究执行契约

> 总纲: 全部产出落盘 `nn_continuum/`；**禁改**既有文件(尤其 verify.py / train_wave_scheduler.py / pcu_virtual_env.py / toolchain.py / wave_net.py / docs 既有 md / rtl 既有 .v / rust)，只读 import；
> 新文件统一前缀: `p0_*` `p1_*` `p2_*` `p3_*`(python/) 与 `docs/RESEARCH_P*.md`；
> quick 模式单轨运行 ≤ 8 分钟、确定性种子、产出 `python/weights/<轨>_report_quick.json`；
> 结束时: run_verify 全绿(15/15/10/5) + 整合 TECH_REPORT。
> **状态 (终)**: P0 ✅ (8种子统计+双层消融+基线, 列std 诊断闭环) · P1 ✅ (PPO-lite-F12 最优, REINFORCE/temporal/CEM 对照) ·
> P2 ✅ (env v2 + cosim 回放 PASS + 噪声 κ*=0.04 + wave_accel 4/4 + ACT_CU 提案) · P3 ✅ (三段式界 assert 全 N + A1/A2/A3 + .smv) ·
> 主轨 ✅ (轨迹钩子/env v2/P3-A 交叉检验/回归 15/15/10/5 保持)。整合: docs/TECH_REPORT.md。

## P0 统计化 (owner: subagent-0 / p0_*)
文件: python/p0_stats.py(主脚本) p0_ablation.py p0_baselines.py；docs/RESEARCH_P0.md；weights/p0_report_quick.json
- 多种子: ≥8 rng_seed 重跑 run_deep_pipeline 级训练(quick 参数同 train_wave_scheduler 默认 quick: pop14/epochs6/…)，报告 mean±std；deep-vs-shallow 电池差做配对检验(scipy.stats.wilcoxon/ttest_rel)。注意 run_deep_pipeline 内 _CACHE2 — 多进程时各自进程内缓存, 脚本内每 seed 前清 _CACHE2(import 后 t._CACHE2.clear())。
- 消融: 特征族分 5 组(谱像 idx7-8 / 流式EMA idx9,11 / 弦长 idx10 / 包络速度 idx5-6 / 基线原语 idx0-4)逐组置零重训(同预算同 seed 1 个或 3 个)报告边际 Δbattery。
- 电池扩容: make_battery(seed, n) 直接 n=24; 另造难度分层(易/中/难按基线 miss_ratio 分桶)统计。
- 标准基线: EDF / value-aware-EDF(score=deadline/value)/ LPT-ish(大 work 优先)/ 随机策略 / 均匀 urgency；电池与 canon 上对比表。
验收: 报告含效应量+检验 p 值+每特征族边际; json schema {seeds: [...], ablation: {...}, baselines: {...}, battery: {...}}。

## P1 梯度 RL (owner: subagent-1 / p1_*)
文件: python/p1_rl.py(REINFORCE+PPO-lite, torch 2.11) p1_temporal.py(16-tick ring → 1D 复卷积/注意力编码) p1_compare.py；docs/RESEARCH_P1.md；weights/p1_report_quick.json
- 策略接口复用 wave_net.WaveNetPolicy 的参数量化(把参数映射到 torch 张量, 前向等价)或独立实现同等 F7/F12 实参数 MLP(读 env.state_field 实虚拼平 2·D·F)。action = urgency mult(softplus), 调度由 env 内部执行(env.run(policy) 已支持)。
- REINFORCE w/ baseline; PPO-lite: clip surrogate, minibatch 2, GAE-lite(γ=0.99 λ=0.95 over reward_acc 差分? env 只给总 reward → 用每 tick 奖励近似: 需给 env 打补丁? 禁改 → 用 episode return 的 REINFORCE + 内部每步奖励不可得时, 用"完成数差分"代理: 见 p1_rl.py 实现说明)。若难以获得每步奖励, 就做 episodic REINFORCE 与 CEM 同预算样本效率对照 (明确说明假设)。
- 时序编码: 直接消费 env._feat_ring 最近 16 帧 (state_tensor (D,F,T)) 的 1D 复线性/卷积 → 池化 → urgency; 与手工统计特征策略对照。
- 对照指标: 同 17 训练对/同 5000 次 env 交互预算下的 训练期 reward 曲线 + 电池零样本 + stress 泛化。
验收: 三策略(REINFORCE/PPO-lite/CEM)同预算曲线图(数值表即可, 无图也行)与电池表; 报告明确每步奖励假设。

## P2 环境/闭环 (owner: subagent-2 / p2_*; 部分主agent自做 env_v2)
文件: python/p2_cosim.py p2_noise.py p2_envv2_demo.py；docs/RESEARCH_P2.md；weights/p2_report_quick.json
C2a cosim 闭环: 读 weights/wave_policy_deep_quick.npz θ → 生成等价 nnqs net 常量程序(把 θ 写作 layer 参数? nnqs 词法不支持数组 → 诚实路径: 策略决策回放) → 输出 (t, urgency) 决策轨迹 → 生成 QIS 波算子流(WCONV/WATT/WPOOL/WNORM/ACT_CU/MRT + 每决策 EMQ 式紧迫度写) → 用 toolchain.hexdump 出 .qis2 文本 + 生成 iverilog tb 变体(把决策轨迹做成只读 ROM 输入给 cn_qtm_sched 驱动, 验证硬件可回放同一调度轨迹)。可运行 demo + 文档化。
C2b 噪声鲁棒: qtm_dual 实验加去极化/振幅阻尼噪声通道(纯 numpy), 扫噪声率 0..0.2, 测 C2 契约(双解释 Δp1≤0.03 & fid≥0.97)破裂点; 报告破裂边界与带噪双解释偏差表。
C2c env v2 (主agent 自做 python/pcu_env_v2.py): 作业依赖 DAG(就绪集/传递闭包 deadline)、抢占(高价值可抢占低价值)、PCU 拓扑可配置(mesh 行/列 邻近惩罚)、事件粒度 0.5 tick。p2_envv2_demo.py 演示 + 基线表。
验收: cosim 生成文件可运行(iverilog 通过), 噪声破裂边界数值, envv2 基线表。

## P3 形式化 (owner: subagent-3 / p3_*)
文件: python/p3_bounds.py p3_safety.py；p3_qtm_sched.smv(放 p3_/ 或根下 p3_smv/); docs/RESEARCH_P3.md
- 采样界: 弦→N 段微旋转的末态保真度上界 ε(N) 推导(分段旋转乘积误差, 用算子范数/二阶估计), p3_bounds.py 用随机门序列数值验证界(报告 max 实际误差 vs 界, N=8..256 表)。
- 安全属性: 小型化调度模型(≤6 PCU/≤3 域/≤24 tick)穷举状态空间(纯 python BFS)验证: 无死锁(可达状态必可推进或终止)、EDF 可满足性(给定负载是否存在使 miss=0 的派发序列=上限检查)、策略占优性(deep 策略 miss ≤ EDF miss 全状态)。
- .smv: 交付 p3_qtm_sched.smv(用仓库 nusmv/ 既有 .smv 风格, 属性 LTL/CTL 注释), 因本机无 nusmv 二进制, 提供"如何用 nuSMV 校验"说明与穷举 python 同属性对照。
验收: 界表+验证脚本绿; 穷举结果表; .smv 语法尽量规范。

## 集成 (主 agent 最后做)
- docs/TECH_REPORT.md: 一页摘要表 + 各轨数字 + 局限 + 下一步; README 增补一行 P0-P3 章节指针; 全量回归 run_verify.ps1。