# nnqs — 连续化方言语法/词法 (GRAMMAR)

## 1. 设计意图

nnqs = nn-continuum quantum source。三处"连续化"在语言中的体现:
1. **词法连续化**: 数字字面量可携带区间 [lo,hi] (不定像元的语言镜像); `..` 为流段算子; `@D` 为域标签 (E/T/M/P/Th/Q)。
2. **语法连续化**: 语句即流段——`drive` 声明一段唯象驱动, `field` 声明一段泛域场; 语句自带 (域集合, 连续性类)。
3. **多域交叉**: 交叉检查在 parse 后立即执行: 驱动-域一致性、measure 目标声明、view 目标必须是 field。

## 2. 词法 (Lexical)

```
token      :=  ws | comment | number | interval | tag | id | arrow | flow | op
ws         :=  [ \t\r\n]+
comment    :=  "//"[^\n]* | "#"[^\n]*
number     :=  [-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?
interval   :=  "[" number "," number "]"          // 不定像元: 区间字面量
tag        :=  "@" [A-Za-z]+                       // 域标签 @E @T @M @P @Th @Q
arrow      :=  "->"                                 // 读出桥 (离散⇄连续互通点)
flow       :=  ".."                                 // 流段算子 (连续流声明)
id         :=  [A-Za-z_][A-Za-z0-9_]*
op         :=  "=" ";" "," "(" ")" "{" "}" "*" "+" "/"
```

## 3. 语法 (Grammar, BNF 核心)

```
program    :=  statement*
statement  :=  qubit_decl | drive_decl | field_decl | view_decl | measure | barrier | meta
qubit_decl :=  "qubit" id tag* ";";
drive_decl :=  "drive" id id ("amp" number)? ("dur" number)? ("domain" tag)? ";";
field_decl :=  "field" id tag* ("grid" number)? ";";
view_decl  :=  "view" id id ";";                       // id2 ∈ amp|phase|spectrum|energy (像)
measure    :=  "measure" id "->" id ";";               // 读出桥: qubit -> 经典目标
barrier    :=  "barrier" ";";
meta       :=  "meta" id (id|number|tag|"="|"::"…)* ";";   // 自我指涉描述语句
```

## 4. 类型: (域集合 × 连续性类)

| 语句 | 域 | 连续性类 | 说明 |
|------|----|---------|------|
| qubit | @Q (可显式) | cont | 连续态对象 |
| drive | 由驱动名决定 (rabi/flux→Q, photonic→P, thermal→Th, tunnel→T, pure→E) | cont | 唯象驱动段 |
| field | 显式 @D | cont | 泛域波场段 |
| view | 继承 field | cont | 像投影 |
| measure | Q | disc | 读出(离散化事件) |
| barrier | 全域 | mixed | 同步点 |

交叉违规示例 (工具链会拒绝): `drive q0 photonic …` 而 q0 未声明、`view` 指向非 field、`measure` 指向未声明 qubit。

## 5. 示例程序

### rabi_pulse.nnqs (→ QIS 后端)
```
// nnqs: 唯象 Rabi π 脉冲 (连续) → 离散 QIS 后端 (对照示例)
qubit q0 @Q;
drive q0 rabi amp 3.14159265 dur 1.0;
measure q0 -> c0;
barrier;
```
发射 (QIS-1 v3.0 编码, 32-bit):
```
 0  0x0501F001  EMQ_RABI   rd=1 rs1=1 rs2=0 imm=402   (amp→Q1.7×π 量化)
 1  0x381F1000  TTQ        rd=15 rs1=1 rs2=0 imm=0    (读出桥)
 2  0xF0000000  BARRIER    rd=0  rs1=0 rs2=0 imm=0
 3  0xFF000000  HLT        rd=0  rs1=0 rs2=0 imm=0    (窥孔收尾)
```

### wave_pipe.nnqs (→ QSL 后端)
```
// nnqs: 泛域波场流水 (多像投影) → QSL 后端 (对照 qslc/demo.qs)
qubit q0 @Q;
field psi @P grid 64;
field attn @Q grid 64;
view psi amp;
view attn spectrum;
measure q0 -> c0;
barrier;
```
发射 (QSL 同族源码, 对照 qslc/demo.qs 的 fn main / let psi: wave / wconv/watt/wpool/mrt):
```
fn main() {
    let psi: wave;
    psi = wconv(4);       // view psi amp (波卷积, WCONV 语义)
    attn = watt(attn, 8); // view attn spectrum (波注意力, WATT/QFT 语义)
    let c0: wave;
    c0 = mrt(q0);         // measure q0 -> c0 (MoE 路由读出)
    barrier;
    return psi;
}
```

## 6. 深后端 Pass 管线 (QIS 目标)

```
nnqs 源码 → lex(连续化词法) → parse → IR(Stmt 列表)
   → 多域交叉检查 (立即报错)
   → 寄存器分配 (qubit/field → rd, 单调)
   → 量化 pass (float amp → Q1.7 imm, 12-bit 饱和)
   → 窥孔 (收尾 HLT; 连续 measure 折叠语义标注)
   → 32-bit 编码: imm12[31:20] | rs2[19:16] | rs1[15:12] | rd[11:8] | op8[7:0]
   → 双目标发射: QSL 文本 与/或 QIS hexdump
```

## 7. 自我描述 (meta 语句)

编译器自身的词法表/产生式/后端编码表可用 meta 语句书写 (见 self_spec.nnqs 与 docs/SELF_REFERENCE.md):
```
meta token id num interval tag arrow flow semi;
meta prod qubit ::= qubit id tag star semi;
meta backend qis table EMQ_RABI 0x50 EMQ 5;
meta continuity cont drive;
```

## 8. 波网络语句 (net/layer/readout — 调度策略自建)

```
net_stmt    :=  "net" id tag* ";";                          // 复域波网络声明
layer_stmt  :=  "layer" id op params* ";";                  // op ∈ wconv|watt|wpool|wnorm|act
readout     :=  "readout" id num ";";                       // 每域紧迫度读出 (收尾)
params      :=  id (num|interval|id);                       // kernel 3 | heads 1 | name modrelu | b 0.05 …
```

发射映射 (QIS 目标): wconv→WCONV 0x10 · watt→WATT 0x14 · wpool→WPOOL 0x18 · wnorm→WNORM 0x1C ·
act→ACT_CU 0x2E (提案伪指令: 复数量化 CU, 不入 QIS SSOT) · readout→MRT 0x24 (紧迫度路由)。
QSL 目标: 生成同族 `fn policy()` — psi = wconv/watt/wpool/wnorm/act_cu 管线 + u = mrt(psi)。
完整示例见 examples/wave_policy.nnqs 与 docs/WAVE_NN_SCHEDULER.md。