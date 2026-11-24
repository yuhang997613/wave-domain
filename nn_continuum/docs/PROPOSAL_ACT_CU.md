# ACT_CU 提案 (0x2E) — 复数量化 CU 激活指令

> 状态: **提案** (Pseudo)。未进入 QIS SSOT (toolchain.QIS_TABLE / qis_pkg.vh / QIS_ISA_SPEC.md 均未改动)。
> 目的: 为复域波网络 (nn_continuum) 的 modReLU/幅度门等复域激活提供指令面; 语义对齐 qtm_core.v 的 dewdrop 复数量化 CU。

## 1. 编码与语义
```
ACT_CU  rd, rs1, rs2, imm12        op8 = 0x2E (族: QOP 与 WOP 之间保留隙, 不与 SSOT 冲突)
语义:  rd = act_cu(rs1, mode=imm&0xF, bias=Q1.7(imm>>4))
  mode 0 modReLU:  z → relu(|z|+b)·z/|z|        (相位保持, 幅度压缩)
  mode 1 CReLU:    z → relu(Re z) + i·relu(Im z)
  mode 2 幅度门:    z → z·tanh(|z|/s)            (有界饱和)
  mode 3 zReLU:    相位窗口外置零
延迟: 3 周期 (dewdrop CU 流水); 定点: 输入/输出 PSI 复寄存器 (8re+8im), 中间 32-bit 累加。
```

## 2. 硬件映射 (提案)
- 执行单元: qtm_core.v 的 dewdrop 复数量化 CU (其 op 选择字扩展 1 bit 到 0x2E 语义);
- 幅度计算: |z| = max(|re|,|im|) + 3/8·min(|re|,|im|) 定点近似 (单周期);
- bias b: imm 高 8 位 Q1.7, 与 qtm_gates.v 定点格式一致;
- 归一化读出 (dewdrop 输出归一) 与 V6/RTL T1 语义一致。

## 3. 与现有指令表的关系
| 项 | 现状 | 提案后 |
|----|------|--------|
| QIS SSOT (qis_pkg.vh / QIS_ISA_SPEC.md) | 未含 ACT_CU | 评审后作为"复域激活族"新增 (族编码建议 0x2E 或 EMQ 扩展) |
| toolchain.QIS_TABLE | 未含 (V7 断言保持) | 提案落地前不变; nnqs act 层发射伪指令带 pseudo 标记 |
| nn_continuum wave_net | act 层 = Python/Rust 直接执行 | 与 ACT_CU 语义表逐条对齐 (modReLU 等已在 complex_act.py) |
| RTL cn_* | 无 | cn_wave_accel.v (提案配套功能模型) 提供 mode0 参考实现 |

## 4. 评审清单 (未来接入 qis_spec 时逐项回答)
1. 与 QOP.QQ 旋转/PSI 寄存器的数据流冲突检查;
2. dewdrop CU 面积/时序增量 (综合待工具);
3. 与 POP/EMQ 族的多域语义 (P 域激活 vs Q 域激活) 是否需 mode 域标签;
4. 归一化语义与 TTQ 读出的组合 (测量前是否强制 ACT 归一)。