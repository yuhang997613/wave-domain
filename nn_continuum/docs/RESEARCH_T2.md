# RESEARCH T2 — 去塌缩读出口变体 + F12 消融复测（quick）

工作区: nn_continuum（python/t2_wavenet_v2.py + python/t2_exp.py + 本报告 + python/weights/t2_report_quick.json）。
只读 import 既有模块；未修改任何既有文件（wave_net.py / pcu_virtual_env.py / train_wave_scheduler.py / toolchain.py / verify.py 及 docs、rtl、rust 均未触碰）。

## 0. 问题与协议

P0 §2.3 根因：wave_net.WaveNetPolicy 读出口链 watt(每域广播 β·h)→wpool(|·|均值→(D,1))→wnorm(除以自身模长→z≈+1) 使 readout u=Re(r·z[:,0])+b 成为**每域常量**（仅整行精确归零的测度零帧翻转到 b），输入特征列在训练/评估中几乎不可观测 → F12 深度特征边际无法在 CEM 层解锁。

T2 构造 WaveNetPolicyV2（接口兼容 wave_net: param_vector/set_params/forward/n_params，复参数实→虚部平铺同 wave_net 风格）：固定前级 wconv(3 抽头,同 wave_net._wconv)→act(modReLU, b 可学)，之后按 readout_mode 分支：
- **flat**：完整复刻塌缩路径（watt 广播→wpool|均值|→wnorm→readout），同参数布局同公式 → 与 wave_net.WaveNetPolicy 逐位一致（自检 EXACT，F12 n_params=73）；作架构内参照。
- **percol**：去掉 watt/wpool/wnorm；保 (D,F) 复张量；u_d=Re(Σ_f conj(w_df)·z_df)+b_d，w 复 (D,F) 可学。
- **attn_pool**：列注意力池化 α_df=softmax_f(Re(conj(a_f)·z_df))，u_d=Re(Σ_f α_df·conj(v_f)·z_df)+b_d。

协议（全确定性）：17 训练对同 run_deep_pipeline（规范 10 + 抖动 3 + 随机 4，种子 123）；三 mode 各 quick 预算 CEM（pop14/epochs6/horizon100，cem_seed=41，零冷启动，deep=True）直接喂 train_wave_scheduler.cem_train；评估 h100：电池 make_battery(77,8)×seeds0..2（按 spec name 分组 = deep_summary 折叠语义）/ stress_variance ×seeds0..2（stress_pre，无自适应）/ 规范 5 剖面 ×seeds0..2（canon）。消融（最有希望 mode + flat 阴性对照）：primitives 族 cols[0,1,2,3] control vs 置零（ColZeroPolicy 掩码包装，不动 env），seed 偏移 0/1/2（control 与置零同种子），pop8/epochs4/h80、with_adapt=False。总耗时 327 s。

## 1. 三 mode 对照表（quick CEM，17 对，h100，零样本）

| mode | battery | stress_pre | canon | n_params | train17_sum | 耗时 s |
|---|---:|---:|---:|---:|---:|---:|
| EDF 基线 | −80.38 | −152.67 | +108.60 | — | — | — |
| **flat（塌缩复刻）** | **−89.71** | −115.00 | +108.93 | 73 | 505.0 | 153 |
| **percol** | **−72.10** | −113.00 | +107.53 | 157 | 498.0 | 149 |
| **attn_pool** | **−75.67** | **−99.00** | +107.93 | 61 | 531.0 | 155 |
| 既有 flat 参考（deep_summary，浅层热启动冠军） | −73.48 | −94.00 | +110.53 | 73 | — | — |

读数：
1. **同协议下去塌缩明显优于塌缩 flat**：battery percol −72.10 / attn_pool −75.67 vs flat −89.71（Δ **+17.62** / **+14.04**）；percol 亦反超 EDF 基线 +8.29，attn_pool +4.71，而 cold flat 反而 −9.33。
2. percol −72.10 与既有“浅层热启动 flat 冠军”参考 −73.48 基本持平（微 +1.38）；attn_pool −75.67 接近（−2.19）。注意既有参考带热启动且为单次冠军，本表三 mode 均零冷启动同协议，可比性在相对差。
3. stress_pre：attn_pool −99.0 最好（61 参数，低维更易搜），percol −113.0 ≈ flat −115.0；都优于 EDF −152.67 但未达既有参考 −94.0。canon 三者基本一致 ≈ +108（≈ 既有参考 +110.5，≈ EDF +108.6）。
4. 分 spec 电池增益（percol − flat，折叠后 7 个唯一名）：compute_burst_jit −38.7→−7.0、rand_spike −149.7→−109.3、rand_onoff −262.0→−235.7、rand_walk +46.7→+62.7、quantum_io_jit +39.7→+44.7、thermal_wave_jit ≈85、rand_sin −349→−345（见 JSON battery_detail）。灾难性长尾 spec 仍是主导项。

**选择**：percol 与 attn_pool 均优于 flat（battery），取更优 percol 作消融对象。

## 2. F12 primitives 消融复测（去塌缩后边际是否解锁）

protocol 同 P0 v2：每 offset 的 control 与置零共 CEM 种子（41+offset），掩码在 ColZeroPolicy 包装层（forward 调用 53,680 次/变体，掩码在训练+评估中真实执行），pop8/e4/h80、with_adapt=False。

### 2.1 winner = percol（去塌缩逐列内积读出）

| offset | ctl bat/pre/can | abl bat/pre/can | Δbat | Δpre | Δcan | 轨迹 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | −26.52 / −66.67 / 89.87 | −31.43 / −74.00 / 91.13 | **+4.91** | **+7.33** | −1.27 | 分歧 |
| 1 | −32.29 / −80.33 / 89.33 | −29.91 / −51.00 / 91.00 | **−2.38** | **−29.33** | −1.67 | 分歧 |
| 2 | −25.24 / −56.00 / 91.60 | −28.05 / −64.67 / 89.33 | **+2.81** | **+8.67** | +2.27 | 分歧 |

Δ 符号：battery [+,−,+]、stress_pre [+,−,+] —— **跨 offset 不一致**；|Δ| 明显非零（battery ≤4.9、stress ≤29.3），且每次 control/置零的 CEM 轨迹都分歧（与 P0 塌缩架构下 envelope/spectral/stream_ema 的“逐 epoch 全同曲线”形成对照）。

### 2.2 阴性对照 = flat（塌缩复刻，同协议）

| offset | ctl bat/pre/can | abl bat/pre/can | Δbat | Δpre | Δcan | 轨迹 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | −27.43 / −70.00 / 89.27 | −27.76 / −41.00 / 87.60 | +0.33 | −29.00 | +1.67 | 分歧 |
| 1 | −25.00 / −72.67 / 89.33 | −21.57 / −48.67 / 89.53 | −3.43 | −24.00 | −0.20 | 分歧 |
| 2 | −32.67 / −82.33 / 89.93 | −25.95 / −44.67 / 90.00 | −6.71 | −37.67 | −0.07 | 分歧 |

flat 阴性对照**复现 P0 primitives 读数**：primitives 含仅有的两个翻转耦合列 {2 load-util, 3 heat}，整行精确归零的测度零帧仍可翻转 readout → 掩码改变训练轨迹与结果（P0 §2.2：同族 Δbattery +6.42、Δstress −14.33，方向不一致）；此处 stress Δ 三次全负（置零反而 stress_pre 更好），battery Δ [+,−,−] 不一致 —— 并非“输入敏感学习”，而是翻转机制使然。此阴性对照同时验证了本协议掩码机制有效（非死代码、非缓存复用）。

## 3. 结论（一句话）

**去塌缩读出口（percol/attn_pool）使 F12 特征重新对训练可见——同预算零样本电池明显优于塌缩 flat（Δ+14~+18）且消融下 control/置零轨迹不再全同、Δ 非零（输入不变性被打破）；但 quick-CEM 预算下 primitives 边际符号跨种子不一致，稳健的方向性利用尚未解锁，需更大搜索预算或 PPO 梯度。**

更精确的分层结论：
- (i) **读出口改造解锁了“可观测性”**（P0 输入不变性被消除）：percol/attn_pool 在塌缩架构对输入不敏感的同协议下取得 +14~+18 的电池优势，且消融掩码从“对训练几乎不可见/仅翻转帧可见”变为“直接改变每候选适应度”（percol 每个 offset 的 ctl/abl 轨迹均分歧）。
- (ii) **“可用且方向稳健的边际”未在本 quick 预算解锁**：percol 的 Δbattery/Δstress 符号跨 3 offset 不一致，不能据此断言 primitives（或任意 F12 列族）存在稳定可利用的调度价值。
- (iii) 不夸大：flat cold 单次 −89.71 弱于既有 warm-start 参考 −73.48（冠军选择抽样噪声，P0 §1.1 已示单次结论不可靠）；三 mode 均为单次冠军，需多种子（如 P0 §1 的 8-offset 统计）才能把 +14~+18 从抽样噪声分离。

## 4. 产出与复现

- python/t2_wavenet_v2.py：WaveNetPolicyV2（flat/percol/attn_pool，接口兼容，实/虚平铺；flat 与 wave_net.WaveNetPolicy 逐位一致自检通过）。
- python/t2_exp.py：三 mode quick CEM + 评估 + 消融（winner + flat 阴性对照 × 3 offset），并行度 ≤4；输出 weights/t2_report_quick.json（含全部明细表）。运行：python t2_exp.py（--serial 可串行）。
- python/weights/t2_report_quick.json：config / baseline_edf / deep_summary 参考 / modes（含 curve、battery_detail 逐 spec）/ mode_table / selection / ablation{winner, flat_negative_control}（per-offset control/ablated/Δ/轨迹相等/掩码调用数 + 符号一致性）。
- 未触碰任何既有文件；总耗时 327 s（< 10 min）。

### 局限
1. 三 mode 各单次冠军（同 P0 §1.1 教训），绝对差受抽样噪声影响；percol/attn 相对 cold flat 的 +14~+18 与 percol ≥ 既有 −73.48 参考是同协议下的最直接证据，但仍建议按 P0 §1 做 8-offset 多种子统计确认。
2. percol 157 维在 pop14/e6 的 CEM 中搜索强度有限（attn_pool 61 维更易搜、stress 更好）——梯度法（PPO/torch 优化器）是自然后续，可能是“可观测性→稳健边际”缺环的主因。
3. 消融预算 p8/e4/h80 偏小、h80 与 h100 绝对值不可直接比；Δ 符号一致性是该预算下的读数。

