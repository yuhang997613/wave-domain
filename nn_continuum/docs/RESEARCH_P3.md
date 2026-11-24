# RESEARCH_P3 — 形式化: 采样界(三段论) + 调度安全穷举 + SMV (owner: p3_*)

> 产出: python/p3_bounds.py · python/p3_safety.py · p3_smv/p3_qtm_sched.smv ·
> python/weights/p3_bounds.json · python/weights/p3_report_quick.json
> 只读 import 既有模块 (bloch_string/wave_net/qtm_dual); 未改动任何既有文件;
> 主agent交叉检验: docs/P3_SAMPLING_BOUND_DERIVATION.md · python/p3m_chord_check.py
> · python/p3m_q17_check.py (本轨以其 json 为只读引用)。
> 自检: p3_bounds.py exit 0 (断言 (i) state 1-fid ≤ 1e-9 & (iii) actual ≤ 2·bound, 全 N PASS);
> p3_safety.py exit 0 (A1/A2 断言 OK)。

---

## 1. 采样界 ε(N): 三段式结论 (评审修正版)

### 结论 (i) — 测地(弧)采样 + 端点精确最短旋转 ⇒ 态保真度损失 ≈ 0 (头条)
采样点落在弦 (逐段测地) 上; 相邻采样态 s_k→s_{k+1} 的最短旋转 R_k 精确映射
|s_k⟩→|s_{k+1}⟩ (纯态精确; 全局相位不影响保真度), 且 uniform_samples 端点恒为末
折点 ⇒ 沿 |0⟩ 轨道逐段复合构造性精确: 50 条随机门弦 × N∈{8..256} 实测
1 − fid ≤ 7e−16 (机器精度 0)。与主agent python/p3m_chord_check.py (弦中点二分重放,
1 − fid ≤ 6.7e−16) 交叉一致。**采样密度 N 在理想算术下不引入任何态误差**; 误差
只能来自 (ii) 器件量化 / 轴约束, 或 (iii) 用欧氏直线弦替换弧时的纯几何亏。

### 结论 (ii) — 器件律 (Q1.7 逐 token 量化; 轴约束器件) ← 实际主导的 ε(N)
引用主agent python/p3m_q17_check.py 数值 (weights/p3m_q17.json, 30 随机弦, N=8..128):

| N  | 器件A 纯 Q1.7 量化 mean 1−F | 器件B 主轴QQ mean 1−F |
|----|------------------------------|------------------------|
| 8  | 2.61e−04                     | 4.92e−01               |
| 16 | 1.31e−03                     | 4.99e−01               |
| 32 | 4.46e−03                     | 4.82e−01               |
| 64 | 2.23e−02                     | 5.09e−01               |
| 128| 1.21e−01                     | 4.45e−01               |

- **器件A (逐 token 独立 Q1.7 量化, 精确轴角)**: 链式保守上界 1−F ≤ 2·ε ≤ N·Δ_q
  (绕同轴角差 Δ 时 ‖R(Δ)−I‖₂ = 2|sin(Δ/4)| ≤ Δ/2; Δ_q≈0.011/段量级), 松散;
  实测 mean loss 超线性: log-log 斜率 ≈ 2.2 (随机相位游走), **mean loss ≈ (N·Δ_eff)²**,
  Δ_eff ≈ 2.7e−3/段 (N=128: (0.346)² ≈ 0.119 vs 实测 0.121)。工程含义: 定点器件
  目标 1−F ≤ δ ⇒ N ≤ δ/Δ_q, 倾向『少而准』的分段; 归一化读出 (dewdrop 语义) 吸收
  幅度衰减 — 与 V6/RTL 归一化读出设计一致。
- **器件B (轴约束, 仅主轴 QQ)**: 随机轴弦被强行绕坐标主轴分解, 每段方向误差不可忽略,
  loss ≈ 0.45–0.51 **与 N 无关地饱和** — 属器件设计约束而非采样密度问题: 弦需先做
  轴对齐/Euler 式分解 (指向 cn_cont_lane 微旋转的轴选择原则), 否则任何 N 都无效。

### 结论 (iii) — 纯几何『弦长亏』(本轨数值; 显式区分于态保真度)
定义 ε_chord(N) := L − Σ_k ‖p_{k−1} − p_k‖ (弦总弧长 L 减采样折线的欧氏直线弦长;
非态保真度量 — 态误差由 (i)/(ii) 决定)。解析: 光滑(无折点)弦逐段
ℓ_k − 2sin(ℓ_k/2) = ℓ_k³/24 + O(ℓ⁵) ⇒ Σ ≤ L³/(24N²) (log-log 斜率 −2);
真实门弦带 m 个折点, 跨折点段贡献 ~O(L²/N)·sharpness (折角项, 斜率 −1) — 对
m∈{3..6} 的门弦该折点项主导, 故斜率 ≈ −1.1 而非 −2 (度量无偏, 是弦的分段测地
结构使然; 无折点的单弧弦实测斜率 −2.0 验证解析律)。

**上界族 (包络, 断言对象)**: ε_chord(N) ≤ C1·L³/N² + C2·L²/N, C1 = 1/24 (解析,
光滑项), C2 = 0.51529 (折点项, 前 20 条校准)。50 条随机门弦 (len 3..6, 种子
20240313), 后 30 条留出断言:

| N  | actual ε_chord max | 实测 max(1−fid_state) | bound max | ratio |
|----|--------------------|------------------------|-----------|-------|
| 8  | 1.620e+00          | 6.66e−16               | 5.102e+00 | 0.318 |
| 16 | 8.328e−01          | 6.66e−16               | 2.450e+00 | 0.340 |
| 32 | 3.852e−01          | 2.22e−16               | 1.200e+00 | 0.321 |
| 64 | 1.996e−01          | 6.66e−16               | 5.934e−01 | 0.336 |
| 128| 9.377e−02          | 6.66e−16               | 2.951e−01 | 0.318 |
| 256| 4.921e−02          | 2.22e−16               | 1.472e−01 | 0.334 |

中位斜率 −1.135 (tail 128..256: −1.056, 折点项主导); 单弧 (m=1, 无折点) 弦斜率
−2.00, 数值验证 C1·L³/N² 律 (逐段 ℓ−2sin(ℓ/2) ≈ ℓ³/24)。
**断言: (i) 态 1−fid ≤ 1e−9 全 N ✓; (iii) actual ≤ 2·bound 全 N ✓ (最差 ratio**
**0.340 ≪ 2), assert_ok = true, 退出码 0。** (评审第 1 版单段 L³/N² 界在 N=128/256
破裂 ratio 1.45/3.72 — 因折点主导项未纳入; 本版以 C1+C2 两段包络重标定, 全 N 成立;
且几何亏已显式标注为非态保真度量。)

---

## 2. 调度安全穷举 (p3_safety.py, 纯 python BFS)

小模型: 3 域 {E,T,Q} × 3 PCU (各 1 home, off-speed 0.5; home 处理 (work+1) tick,
off 2·(work+1) tick, 对齐 pcu_virtual_env latency gamma=0); 确定性到达, 每域 ≤ 2
作业 (slack 3..6, work 1..4, value 1..4), horizon H=12。状态 = (t, busy_until×3,
每域按 deadline 有序队列, miss); 动作: 空闲 PCU 选域派发队首 (或空转); 转移严格
逐 tick, 无 0 时长环 → 自然终止。

### A1 无死锁 (推进性)
全可达图断言: (i) t<H 每个可达节点 ≥1 出边 (时间必可推进); (ii) 有未过期队首且有
空闲 PCU ⇒ 下一拍必有派发动作; (iii) A1b: 无『未过期作业悬置 + 全部 PCU 忙到
horizon 后』卡死节点。结果: 6 实例 **a1a 无动作汇点 = 0** (deadlock_free true);
可行/随机实例 A1b_stuck = 0; overload_C 的 1102 悬置节点属负载超容量 (min_miss>0
的真实反映, 不违反无死锁)。

### A2 存在 miss=0 的派发序列吗 (上限可达性, DP min-miss)
| 实例 | 作业 | 可达状态数 | min_miss | 存在 miss=0 序列 |
|------|------|-----------|----------|------------------|
| feasible_A | 5 (E×2,T,Q×2) | 5293  | 0 | 是 |
| feasible_B | 6 (E×2,T×2,Q×2) | 6444 | 0 | 是 |
| overload_C | 6 (三域 0/2 双爆) | 21029 | 3 | 否 |
| rand_D0..D2 | 3/4/4 随机 | 1799/4471/1194 | 0 | 是 (3/3) |

EDF 滚动同实现对照: feasible_A/B miss=0, overload_C miss=3 — 与 A2 符号一致
(overload_C min_miss=3 即 EDF 亦最优, 无 0-miss 解)。

### A3 策略对比: deep 波网络 θ vs EDF (20 随机小实例, H=14)
读 weights/wave_policy_deep_quick.npz 'theta' (D6×F12), 与 env 深度特征同构的
小型近似特征 (qlen/slack/head-value/load/heat-EMA/到达谱像/队列弦长等 12 列) 前向
得 urgency mult (clip 0.1..10), 依 env score=(deadline−t+1)/mult/speed 派发; EDF =
mult≡1。结果: **EDF 总 miss = 4, deep 总 miss = 4** (逐实例一致; 仅 4 个过载实例
各 1 miss 且 EDF 已最优)。**声称 deep ≤ EDF: 成立** (无反例)。诚实标注: 玩具负载
偏易 (A2 显示多可 0-miss), 此对照验证管线正确性与占优性不破, 非 θ 增益强证据。

---

## 3. p3_smv/p3_qtm_sched.smv 与 nuSMV 校验方法

文件: p3_smv/p3_qtm_sched.smv (2 PCU × 2 域简化 QTM 调度器; 风格参照仓库 nusmv/
既有 .smv: MODULE main + VAR/ASSIGN/DEFINE + CTLSPEC, 注释式设计说明)。

模型状态: clock 0..16; qA/qB 0..2; dlA/dlB 0..3 (队首 deadline 倒计时); b0/b1
0..4 (PCU 剩余忙 tick); miss 0..8; 自由 (非确定) 调度选择 dsp ∈ {0 wait, 1 A, 2 B}。
转移 = 1 tick: 确定性到达 (A: t=0,3; B: t=1,4, 队列上限 2) → 队首倒计时到 0 未派发
则过期 (miss++) → dsp 派发 (空闲 PCU 取所选非空域队首, busy:=3, 新队首倒计时重置
3) → busy/倒计时递减。dsp 无 next 赋值 = 每步自由选择, 非法选择退化为 wait ⇒ 遍历
全部调度路径 (与 BFS 上限可达语义一致)。

属性 (CTL) 与 BFS 数值对应:
- P1  AG ( (clock < 16) -> EX (clock = clock + 1) )        ⇔ BFS A1 时间可推进
- P1b AG ( (anypend & anyidle & clock < 16) -> EX (dspA|dspB) )  ⇔ BFS A1a
- P2  AG ( clock < 16 -> (anypend -> EF anyidle) )         ⇔ BFS A1b (可行调度应真)
- P3  EF ( clock = 16 & miss = 0 & qA = 0 & qB = 0 & b0 = 0 & b1 = 0 )  ⇔ BFS A2
文件尾部注释过载变体 (B 改 t=0,2) 的 P3 期望 FALSE (BFS overload_C min_miss=3)。

### 本机 nuSMV 校验方法 (命令节)
本机无 nusmv 二进制; 同属性已由 python 穷举对照。有 nuSMV 的机器:

    nusmv -int p3_qtm_sched.smv
      read_model -i p3_qtm_sched.smv
      flatten; encode_variables; build_model
      check_ctlspec            # 全部 CTLSPEC (期望 P1/P1b/P2/P3 真)
      go_bmc                   # 可选有界模型检查 (k=16 覆盖 clock 上限)

单条: check_ctlspec -p "AG ((clock < 16) -> EX (clock = clock + 1))"
期望 ↔ BFS: P1/P1b/P2 真 ↔ a1a 汇点 0 & (可行实例) a1b 卡死 0; P3 真 ↔ min_miss = 0。

---

## 4. 局限与下一步
- 采样界: 态保真度在理想测地采样下构造性精确 (1e-16); 物理上界由器件量化决定
  (mean ≈ (N·2.7e-3)², 链式 1−F ≤ N·Δ_q); 几何弦长亏的 C2 折点项为数值校正常数
  (可解析化: ~m·(L/N)·(1−cos(Δ/2)))。轴约束器件需 Euler/轴对齐分解 (设计约束)。
- BFS: 服务时间整数化 (与 env ceil 语义一致); A3 玩具负载偏易, 对 θ 占优为弱检验。
- SMV: 已按 BFS 语义建模, 建议在装有 nuSMV 的环境复核 P1–P3 并与 overload_C 变体对照。
