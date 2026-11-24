# 自我指涉内部解耦 (SELF_REFERENCE)

## 1. 问题

"连续化工具链"要能描述自己（语法、词法、后端表都应是语言内对象），但自我指涉若发生在**执行层**会形成
运行回路（解释器执行解释器执行解释器…）——不可停机、不可验证。

## 2. 解法: 描述层/执行层分离

```
┌─ 描述层 (数据, 可自指) ──────────────────────────────┐
│  self_spec.nnqs: 用 nnqs 的 meta 语句书写自身的      │
│   · token 名单        meta token id num tag …;       │
│   · 语法产生式        meta prod qubit ::= qubit …;   │
│   · 后端编码表        meta backend qis table QQ …;   │
│   · 连续性类          meta continuity cont drive;    │
│  自解析不动点: canon(parse(spec)) == spec  (V8 ✓)    │
└──────────────────────────────────────────────────────┘
          ▲ 单向引用 (只读规格数据)
          │
┌─ 执行层 (代码, 无自指) ──────────────────────────────┐
│  lexer → parser → cross_check → lower → emit         │
│  (工具链核心不自指; 它解析的"自己"只是字符串数据)    │
└──────────────────────────────────────────────────────┘
```

**内部解耦**：描述层与执行层之间只有"规格数据→解析器"的单向依赖；执行层内部三张表
（词法表 / 语法产生式 / QIS 编码表）互相独立可替换，仅经稳定接口（token 流、IR、指令字）。

## 3. 运行期引用图为 DAG (验证 V8)

```
selfref ──> toolchain ──> qtm_dual ──> phenomenology ──> bloch_string
                          └─────────> phenomenology ────┘
kernel_os / wavefield / complex_act   (叶, 无出边)
拓扑序: bloch_string → kernel_os → wavefield → complex_act → phenomenology
        → qtm_dual → toolchain → selfref        (Kahn: acyclic=True)
```

## 4. 为什么"自指"仍然成立（不自欺）

1. **可解析**：同一 lexer/parser 确实解析了描述自身语法的文本（不是假字符串匹配——meta 语句走完整语句管线）。
2. **可验证**：自解析不动点 canon(parse(spec)) == canon(parse(canon(parse(spec)))) (V8 fixed_point=True);
   Rust 侧 dsl::self_parse_fixed_point 同构 (cargo test ✓)。
3. **无环执行**：自指发生在编译期数据上；运行期每一条调用链都是有限 DAG——停机性由结构保证。
4. **规格子集 ⊆ 内建表**：self_spec 中的 QIS 条目 (5) 是内建 QIS_TABLE (29) 的**子集**——
   描述层不能引入执行层不认识的语义 (V8: spec_qis=5/29, subset ✓)。

## 5. 三方实现对照

| 属性 | python/selfref.py | rust/src/dsl.rs | 说明 |
|------|-------------------|-----------------|------|
| 自描述规格 | SELF_SPEC (14 条 meta) | SELF_SPEC (10 条 meta) | 同一记法 |
| 自解析不动点 | self_parse_roundtrip() | self_parse_fixed_point() | 两次 canon 相等 |
| 执行层无环 | module_dep_graph() (Kahn) | 模块静态边界 (rust 编译期) | DAG |
| 规格⊆内建 | meta_program_run() | qis_code() 查找 | 一致性 |
| 验证 | V8 (verify.py) | cargo test self_ref_fixed_point | 全绿 |

## 6. 更广视角: 自我指涉的"内部解耦"作为架构风格

- 编译器描述编译器 = 语言是自托管的**前提**，但自托管 ≠ 自执行回路；本工程把自托管限制为"自解析规格"。
- 与 QTM 双解释同构: 离散/连续两套解释也靠"语义表互相独立 + 显式桥"实现解耦——同一原则在语言层与调度层复用。
- 扩展路径: 若未来让 nnqs 编译自身编译器 (bootstrapping), 只需保持"ground 核心不动、反射表外置"的约定,
  即本文 C6 契约 (docs/ARCHITECTURE.md §3)。