# RESEARCH P1 — torch 梯度 RL (REINFORCE / PPO-lite) + 时序编码 vs CEM

> 轨 owner: subagent-1 (p1_*) · quick 预算 ≤8 分钟 · 禁改既有文件 (只读 import)
> 运行: `python p1_rl.py` → `python p1_temporal.py` → `python p1_compare.py` (全 exit 0)
> 汇总: `python/weights/p1_report_quick.json` (由 p1_compare 归并);
> 中间产物 `python/weights/p1_rl_raw.json` / `p1_temporal_raw.json`。
> T3 更新 (同轨 p1_*): `p1_temporal.py` 增补 **时序16帧 × PPO-lite** 变体
> (共享 conv 主干 + value 头并出, 450 局, 与 PPO-lite-F12 同口径); 见 §3/§4。
> 上下文参考: `weights/deep_summary.json` = run_deep_pipeline quick 的 wave-net CEM F12
> (pop14·epochs6·17 对 ≈1547 局) —— 本报告只读引用, 未重跑。

## 1. 方法

### 1.1 环境与每步奖励来源 (假设明确)
- 环境: `pcu_virtual_env.PCUVirtualEnv` 虚拟多域 PCU (6 域 E/T/M/P/Th/Q, 6 PCU,
  域亲和 speed + 热耦合 γ + 高负载推理节流 lag)。策略接口
  `policy(state_field 复场 (D,F)) -> mult (D,)≥0.1`, env 内部
  `score=(slack_rem+1)/mult_dom/亲和速度` 派发; `mult=1` ⇔ 纯 EDF 基线。
- **每步奖励**: `env.run(policy_fn, trace=True)` 的 trace 每 tick 提供 `reward_tick`
  = 本 tick 派发动作的完成奖 `+v` 与丢单罚 `-4v` (v=1..4, P/Q 溢价域×2)。
  因此 **不需要 reward_acc 差分代理**; REINFORCE / PPO 均按 γ=0.99 逐 tick 折现
  `G_t` 作 credit。**假设**: 单 tick 奖励记给"该 tick 生效的 mult" (即上一决策
  tick 的动作)。tick 与决策 1:1 (decision_every=1, 节流 lag≤3<6 从不跳过策略), 自检
  Σ reward_tick == stats.reward。

### 1.2 策略网络 (RL 与 CEM 同一网络)
- 观测 = `state_field` 复场实/虚部拼接 → 2·D·F 实值 MLP (32 tanh) → `mult=1+softplus`。
  F=7 (浅特征, env deep=False) 与 F=12 (深度特征, deep=True) 两版; 参数 ~4.8k (F12)。
- `MuMLP` 实现 `WaveNetPolicy` 接口 (param_vector/set_params/forward) → 同一网络可
  同时喂给 (a) 高斯 REINFORCE / PPO-lite (torch 梯度), (b) `train_wave_scheduler.cem_train`
  (零阶 CEM, 同架构同预算对照)。每 tick 前向用缓存 numpy 权重 (torch 仅用于每局批量
  logp/更新), 保证梯度训练与 CEM 候选评估同速。

### 1.3 高斯 REINFORCE (episodic, γ=0.99, EMA 基线)
- 动作 `a = μ(s) + σ·ε`; σ 逐维可学 `exp(logσ)` (初值 0.05, 熵正则 1e-3 时有效)
  × 全局 log 线性退火乘子 0.05→0.01 (随局数)。logπ = 高斯对数似然; score function
  用 rollout 固定样本在参数更新前重算 (无偏)。梯度 = `-mean(logπ·A) - α·H`,
  A = G_t - per-tick-EMA 回报基线 (指数移动平均回报族, β=0.98) 后 episode 内白化
  (减均值/除 std, 控梯度尺度); Adam lr 3e-3; grad-norm ≤1。每 100 局确定性 17 对和
  作曲线 (与 CEM epoch-best 同量纲)。

### 1.4 PPO-lite (同策略 + 值头 + GAE-lite + clip)
- 值头 `ValueMLP(2DF→32→1)`; 每局 = 1 批 rollout, GAE-lite (γ=0.99, λ=0.95),
  值目标 = 折现回报; 4 inner epochs × minibatch 32; clip ε=0.2; lr 1e-3;
  损失 = clip surrogate + 0.5·MSE(V) - α·H。实现完整 (未退化为纯 REINFORCE)。

### 1.5 时序编码 (p1_temporal.py)
- 输入: 最近 T=16 帧 `(D,F,16)`, 帧 = 每决策 tick 读到 state_field 的实部 (与 tick
  对齐, 右对齐, 不足补零)。编码: per-domain 独立 1D 卷积 (`Conv1d(groups=D)`,
  kernel 3, F=12→C=8) → 时间均值池化 → tanh 特征 → 头 (参数 conv 1776 + 头 294+6)。
- A. REINFORCE (temporal_f12, 400 局): 特征 → head_mu → mult=1+softplus。
- B. PPO-lite (temporal_ppo_f12, 450 局, T3): 同一 conv 主干上 **value 头 (head_v)
  与策略头并出** (共享池化特征), 用 p1_rl.train_ppo 的 PPO-lite 优化器 (GAE
  γ=0.99 λ=0.95, clip 0.2, 4 inner epochs, minibatch 32, lr 1e-3; agent_factory=
  TemporalAgent, value_fn=value-头适配器, optimizer 按参数 id 去重)。
- 假设/局限: 节流时观测 `state_field(lag)` (lag≤3) 帧陈旧 ≤3 tick; 帧为派发前快照。

### 1.6 CEM 与预算
- 同架构 CEM: pop14, elite 0.25, σ0 0.6→0.05 decay 0.88, 17 训练对 (规范10+抖动3+
  随机4, 种子123 与 run_deep_pipeline 相同), rng_seed 41。每方法局数 = env.run 次数。

## 2. 超参表
| 参数 | REINFORCE | PPO-lite | 说明 |
|---|---|---|---|
| γ | 0.99 | 0.99 | 逐 tick 折现 |
| λ (GAE) | — | 0.95 | |
| lr | 3e-3 | 1e-3 | Adam |
| 熵正则 | 1e-3 | 1e-3 | |
| σ 退火 | 0.05→0.01 | 0.05→0.01 | log 线性 |
| inner epochs / minibatch | 1 / 全批 | 4 / 32 | |
| clip ε | — | 0.2 | |
| 隐藏层 | 32 | 32 (+值头 32) | |
| 训练对 | 17 (种子123) | 17 (种子123) | canon 种子 (5,11) |

## 3. 结果 (p1_compare 汇总 → weights/p1_report_quick.json)
> battery = make_battery(77,8) × seeds 0..2 (按 name 分组取均值, 与 deep_summary 同语义,
> 同名 profile 覆盖); stress = stress_variance × seeds 0..2; final_train_reward = 确定性
> 17 训练对 reward 之和; canon = TRAIN_PROFILES × seeds 0..2 均值。局数 = 训练 env.run 次数。

| 方法 | 局数 | 电池 R | 电池 miss | stress R | stress miss | canon R | train17 |
|---|---|---|---|---|---|---|---|
| EDF-baseline | 0 | **−80.38** | — | −152.67 | 22.7 | — | — |
| CEM-MLP-F7 (同架构, 782局) | 782 | −114.29 | 23.7 | −143.00 | 23.7 | 99.93 | 343.0 |
| CEM-MLP-F12 (同架构, 782局) | 782 | −98.71 | 22.4 | −126.00 | 23.0 | 101.13 | 314.0 |
| REINFORCE-F7 (700局) | 700 | −106.05 | 23.9 | −128.33 | 23.7 | 103.93 | 263.0 |
| REINFORCE-F12 (800局) | 800 | −112.14 | 24.1 | −145.67 | 25.3 | 102.00 | 65.0 |
| REINFORCE-时序16-F12 (400局) | 400 | −95.81 | 23.2 | −121.33 | 22.3 | 100.93 | 117.0 |
| PPO-时序16-F12 (450局, T3) | 450 | −89.48 | 21.1 | −158.33 | 23.0 | 106.00 | 178.0 |
| **PPO-lite-F12 (450局)** | 450 | **−74.67** | **20.7** | **−94.33** | 21.0 | 105.87 | **438.0** |

上下文参考 (deep_summary.json, 同 battery 语义): wave-net CEM F12 (73 参数, pop14·epochs6,
≈1547 局): deep_battery **−73.48**, deep_canon 110.53, stress 泛化(未自适应) −94.0/miss 21.0,
自适应后 −87.67。EDF 电池 −80.38 与本表一致 (语义对齐校验通过)。

### 学习曲线里程碑 (确定性 17 对和; 局数 = 含周期评估的累计 runs)
- REINFORCE-F12: runs 117→354, 234→194, 351→340, 468→118, 585→267, 702→178, 819→109, 936→**65**
- REINFORCE-F7:  117→250, 234→290, 351→357, 468→248, 585→307, 702→120, 819→263
- PPO-lite-F12:  117→496, 234→508, 351→393, 468→345 (终评 450局 train17=438)
- PPO-时序16-F12 (T3): 117→318, 234→245, 351→118, 468→285 (终评 450局 train17=178)
- CEM-MLP-F12 epoch best: 294 → 271 → 314;  CEM-MLP-F7: 278 → 197 → 343
- 时序16-F12:     117→289, 234→184, 351→238, 468→117

## 4. 结论

1. **RL vs CEM 样本效率 (同网络架构、同交互预算)**: PPO-lite (450 局) 零样本电池
   −74.67 / stress −94.33, 而同架构 CEM (782 局, 4.8k 维参数零阶搜索) 只有 −98.71 /
   −126.0 (均劣于 EDF)。**梯度方法在同参数空间上远胜零阶 CEM**; CEM 仅在参数量很小
   (wave-net F12 73 参数) 时具竞争力 —— 既有 wave-net CEM (1547 局) 达 −73.48 /
   stress −94.0, 与本表 PPO-lite 450 局的零样本相当 (≈3× 交互数; 架构不同, 结论标注
   此 caveat)。
2. **REINFORCE vs PPO**: 无值函数的 REINFORCE (EMA 基线 + 白化) 高方差且漂移 ——
   F12 确定性和从 ~350 跌到 65, 零样本电池 −112 (劣于 EDF), F7 −106。PPO-lite
   (值基线 + GAE + clip) 稳定学出可用策略 (train17 438, 电池/stress 均优于 EDF)。
   结论: 此环境的每步 credit 需要值函数/GAE 消方差, 纯 REINFORCE 不足。
3. **时序编码 vs 手工单帧**:
   - REINFORCE 下 (算法脆弱): 时序16 (400 局) 电池 −95.81 / stress −121.33 明显优于
     单帧 F12 REINFORCE 800 局的 −112.14/−145.67 —— 多帧上下文让 REINFORCE 学到破坏
     更小的策略。
   - **PPO-lite 下 (T3, 同 450 局口径)**: 时序16×PPO (电池 −89.48 / stress −158.33 /
     canon 106.0 / train17 178) **未超过** 单帧 PPO-F12 (−74.67 / −94.33 / 105.9 / 438):
     电池略优于 REINFORCE-时序 (−95.81) 但 stress 明显退化 (−158.3 vs −121.3), 整体
     差于单帧 PPO。⇒ 时序上下文对"已具备值基线+GAE"的 PPO 在 quick 预算内**无增益**
     (conv 主干优化负担更大, 且 value 头与策略共享主干带来额外不稳定; train17 摆动
     318→245→118→285)。修正上一版 "时序+PPO 列为后续": 已执行, 但 quick 预算下
     时序×PPO 不敌 PPO-F12 —— 需要更长预算/调参方可判定时序在强算法上的真正价值。
4. **F12 vs F7 特征**: CEM-F12 > CEM-F7 (深度特征信息量大, 同 wave-net 深浅对照);
   但 REINFORCE-F7 > REINFORCE-F12 (脆弱优化器 + 更高维 → 更大方差)。PPO-F12 (单帧)
   仍为全表最优零样本 ⇒ 特征与优化器需匹配; 时序编码在此环境是"弱算法的救星",
   而非强算法的免费增益。
5. **诚实局限**: ① 局数 < ROADMAP 1400 局目标 (quick: REINFORCE 700–800, PPO 450);
   ② 单种子; ③ 每步奖励归因假设 (tick 奖励 → 生效 mult); ④ σ 退火/熵/lr 未网格调参;
   ⑤ CEM 用 pop14/4.8k 维属苛刻但对称 (同预算同网络) 的对照; ⑥ 时序版本因 torch
   逐 tick 卷积较慢, 局数更少; ⑦ 全部结论仅限 quick 预算, 不推断长预算外推性。
