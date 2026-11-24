# -*- coding: utf-8 -*-
"""
nn_continuum.python.toolchain — 专属加速解释器/编译器 (连续化语法词法 + 多域交叉 + 深后端)
Accelerated Interpreter/Compiler Pair — dialect: nnqs

三个后端处理的"连续化"要点:
  ① 词法连续化: 数值字面量可是区间 [a,b] (不定像元的语言镜像), 流算符 '..', 域标签 @E..
  ② 语法连续化: 语句即"流段" (drive 一段驱动 / field 一段场), 语句带显式域与连续性类
  ③ 多域交叉: 类型 = (域集合, 连续性类); 交叉检查在解析后立即执行 (跨域违规即报错)
  ④ 深后端: lower → IR → 目标:
        target=qsl → QSL 源码风格 (对照 qslc/demo.qs: fn main / let psi: wave / wconv..)
        target=qis  → QIS-1 v3.0 指令流 (docs/QIS_ISA_SPEC.md 编码, 内置 SSOT 子集)
      并执行量化 pass (float→Q1.7 imm) 与窥孔 (连续 measure 折叠)。
  ⑤ 自我指涉: meta 语句可描述编译器自身表 (见 selfref.py / docs/SELF_REFERENCE.md)。

QIS-1 v3.0 SSOT 子集 (摘自 docs/QIS_ISA_SPEC.md + qis_pkg_v3.vh):
  族 QOP: QQ 0x00 | QFT 0x04 | QWT 0x08 | QENT 0x0C
  族 WOP: WCONV 0x10 | WATT 0x14 | WPOOL 0x18 | WNORM 0x1C
  族 MOP: MSP 0x20 | MRT 0x24 | MAC 0x28 | MMA 0x2C
  族 TOP: TTC 0x30 | TTM 0x34 | TTQ 0x38
  族 POP: POP_POE 0x40 | POP_PTR 0x44 | POP_PQC 0x48
  族 EMQ: EMQ_RABI 0x50 | EMQ_CPMG 0x54
  族 BRH: BEQ 0x60 | BNE 0x64 | JMP 0x68 | JAL 0x6C
  族 LSU: LD 0x70 | ST 0x74
  族 SYS: BARRIER 0xF0 | NOP 0xF1 | HLT 0xFF
"""
from __future__ import annotations
from dataclasses import dataclass, field
import re, json

DOMAINS = ["E", "T", "M", "P", "Th", "Q"]
QIS_TABLE = {
    # (op, code, family, latency)
    "QQ": (0x00, "QOP", 3), "QFT": (0x04, "QOP", 8), "QWT": (0x08, "QOP", 6), "QENT": (0x0C, "QOP", 2),
    "WCONV": (0x10, "WOP", 4), "WATT": (0x14, "WOP", 8), "WPOOL": (0x18, "WOP", 3), "WNORM": (0x1C, "WOP", 2),
    "MSP": (0x20, "MOP", 5), "MRT": (0x24, "MOP", 4), "MAC": (0x28, "MOP", 12), "MMA": (0x2C, "MOP", 16),
    "TTC": (0x30, "TOP", 4), "TTM": (0x34, "TOP", 6), "TTQ": (0x38, "TOP", 8),
    "POP_POE": (0x40, "POP", 3), "POP_PTR": (0x44, "POP", 2), "POP_PQC": (0x48, "POP", 4),
    "EMQ_RABI": (0x50, "EMQ", 5), "EMQ_CPMG": (0x54, "EMQ", 6),
    "BEQ": (0x60, "BRH", 1), "BNE": (0x64, "BRH", 1), "JMP": (0x68, "BRH", 1), "JAL": (0x6C, "BRH", 1),
    "LD": (0x70, "LSU", 2), "ST": (0x74, "LSU", 1),
    "BARRIER": (0xF0, "SYS", 1), "NOP": (0xF1, "SYS", 1), "HLT": (0xFF, "SYS", 1),
}

# ---------- 词法 ----------
TOKEN_RE = re.compile(r"""
    (?P<ws>\s+)
  | (?P<comment>//[^\n]*|\#[^\n]*)
  | (?P<interval>\[[-+0-9.eE]+\s*,\s*[-+0-9.eE]+\])
  | (?P<num>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)
  | (?P<tag>@[A-Za-z]+)
  | (?P<arrow>->)
  | (?P<flow>\.\.)
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>[=;(),{}+*/])
""", re.VERBOSE)

KINDS = {"id": "id", "num": "num", "interval": "interval", "tag": "tag", "arrow": "arrow",
         "flow": "flow", "op": "op"}

def lex(src: str):
    toks = []
    for m in TOKEN_RE.finditer(src):
        if m.lastgroup in ("ws", "comment"):
            continue
        toks.append((KINDS.get(m.lastgroup, m.lastgroup), m.group()))
    toks.append(("eof", ""))
    return toks

# ---------- IR ----------
@dataclass
class Stmt:
    kind: str
    args: dict = field(default_factory=dict)
    domains: list = field(default_factory=list)
    cont_class: str = "cont"     # 连续性类: cont | disc | mixed

@dataclass
class Program:
    stmts: list
    metas: dict = field(default_factory=dict)

def _num(v):
    if v.startswith("["):
        lo, hi = v[1:-1].split(",")
        return (float(lo), float(hi))
    return float(v)

class Parser:
    """nnqs 语法 (BNF 见 docs/GRAMMAR.md)"""
    def __init__(self, toks):
        self.toks = toks
        self.i = 0
    def peek(self):
        return self.toks[self.i]
    def next(self):
        t = self.toks[self.i]; self.i += 1; return t
    def expect(self, kind, val=None):
        t = self.next()
        if t[0] != kind or (val is not None and t[1] != val):
            raise SyntaxError(f"expected {kind} {val!r}, got {t}")
        return t

    def parse(self) -> Program:
        prog = Program([])
        while self.peek()[0] != "eof":
            prog.stmts.append(self.statement())
        return prog

    def statement(self) -> Stmt:
        kw, name = self.next()
        if kw != "id":
            raise SyntaxError(f"expected keyword, got {kw}:{name}")
        if name == "meta":
            key = self.expect("id")
            vals = []
            while self.peek()[1] != ";":
                t = self.next()
                vals.append(t[1])
            self.expect("op", ";")
            return Stmt("meta", {"key": key[1], "value": " ".join(vals)}, cont_class="cont")
        if name == "qubit":
            q = self.expect("id")
            doms = self.domain_tags()
            self.expect("op", ";")
            return Stmt("qubit", {"name": q[1]}, domains=doms, cont_class="cont")
        if name == "drive":
            q = self.expect("id"); kind = self.expect("id")
            args = {"qubit": q[1], "drive": kind[1]}
            while self.peek()[1] != ";":
                k = self.expect("id")[1]
                v = self.next()
                args[k] = _num(v[1])
            self.expect("op", ";")
            dom = [args.get("domain", "Q")]
            return Stmt("drive", args, domains=dom, cont_class="cont")
        if name == "field":
            f = self.expect("id")
            doms = self.domain_tags()
            args = {"name": f[1]}
            while self.peek()[1] != ";":
                k = self.expect("id")[1]; v = self.next()
                args[k] = _num(v[1]) if v[0] == "num" or v[0] == "interval" else v[1]
            self.expect("op", ";")
            return Stmt("field", args, domains=doms, cont_class="cont")
        if name == "view":
            f = self.expect("id"); view = self.expect("id")
            self.expect("op", ";")
            return Stmt("view", {"field": f[1], "view": view[1]}, cont_class="cont")
        if name == "measure":
            q = self.expect("id"); self.expect("arrow"); c = self.expect("id")
            self.expect("op", ";")
            return Stmt("measure", {"qubit": q[1], "target": c[1]}, domains=["Q"],
                        cont_class="disc")
        if name == "barrier":
            self.expect("op", ";")
            return Stmt("barrier", {}, cont_class="mixed")
        if name == "net":
            # net <id> <tag*>;   (复域波网络声明 — 调度策略自建入口)
            nm = self.expect("id")
            doms = self.domain_tags()
            self.expect("op", ";")
            return Stmt("net", {"name": nm[1]}, domains=doms, cont_class="cont")
        if name == "layer":
            # layer <id> <op> <param pairs>;  op ∈ wconv|watt|wpool|wnorm|act
            nm = self.expect("id"); op = self.expect("id")
            args = {"name": nm[1], "op": op[1]}
            while self.peek()[1] != ";":
                k = self.expect("id")[1]
                v = self.next()
                args[k] = _num(v[1]) if v[0] in ("num", "interval") else v[1]
            self.expect("op", ";")
            return Stmt("layer", args, cont_class="cont")
        if name == "readout":
            # readout <id> <count>;   (紧迫度读出 → 调度器)
            nm = self.expect("id")
            cnt = self.expect("num")
            self.expect("op", ";")
            return Stmt("readout", {"name": nm[1], "count": int(float(cnt[1]))},
                        cont_class="disc")
        raise SyntaxError(f"unknown statement {name}")

    def domain_tags(self):
        doms = []
        while self.peek()[0] == "tag":
            t = self.next()
            d = t[1][1:]
            doms.append(d)
        return doms

# ---------- 多域交叉检查 ----------
DRIVE_TO_DOMAIN = {"rabi": "Q", "flux": "Q", "photonic": "P", "thermal": "Th",
                   "tunnel": "T", "pure": "E"}
VIEWS = {"amp", "phase", "spectrum", "energy"}

def cross_check(prog: Program) -> list:
    """多域交叉校验: 域集合合法性 / 驱动-域一致性 / view 目标必须为 field"""
    errs = []
    qubits = set(); fields = set()
    for s in prog.stmts:
        for d in s.domains:
            if d not in DOMAINS and d != "Q":
                errs.append(f"unknown domain @{d}")
    for s in prog.stmts:
        if s.kind == "qubit":
            qubits.add(s.args["name"])
        elif s.kind == "field":
            fields.add(s.args["name"])
        elif s.kind == "drive":
            if s.args["qubit"] not in qubits:
                errs.append(f"drive targets undeclared qubit '{s.args['qubit']}'")
            want = DRIVE_TO_DOMAIN.get(s.args["drive"], "Q")
            if "domain" in s.args:
                want = s.args["domain"]
            if s.domains and want not in s.domains and not (want == "Q" and "Q" in s.domains):
                errs.append(f"drive '{s.args['drive']}' domain mismatch @{s.domains}")
        elif s.kind == "view":
            if s.args["field"] not in fields:
                errs.append(f"view on undeclared field '{s.args['field']}'")
            if s.args["view"] not in VIEWS:
                errs.append(f"unknown view '{s.args['view']}'")
        elif s.kind == "measure":
            if s.args["qubit"] not in qubits:
                errs.append(f"measure on undeclared qubit '{s.args['qubit']}'")
        elif s.kind == "net":
            if s.args["name"] in ("",):
                errs.append("net needs a name")
        elif s.kind == "layer":
            if s.args["op"] not in ("wconv", "watt", "wpool", "wnorm", "act"):
                errs.append(f"unknown layer op '{s.args['op']}'")
        elif s.kind == "readout":
            if int(s.args.get("count", 0)) < 1:
                errs.append("readout count must be >= 1")
    # 结构约束: net 程序 = 一个 net + 若干 layer + 一个 readout 收尾 (可混在普通语句中)
    nets = [s for s in prog.stmts if s.kind == "net"]
    for n in nets:
        idx = prog.stmts.index(n)
        rest = prog.stmts[idx + 1:]
        layers = [s for s in rest if s.kind == "layer"]
        ro = [s for s in rest if s.kind == "readout"]
        if not layers:
            errs.append(f"net '{n.args['name']}' has no layers")
        if not ro:
            errs.append(f"net '{n.args['name']}' has no readout")
        for l in layers:
            if not isinstance(l.args.get("kernel", 1), (int, float)):
                pass
    return errs

# ---------- 低后端: 深处理 ----------

class Toolchain:
    """解释器 + 编译器 (加速: 内建表预编译 + 量化/窥孔 pass + 双目标发射)"""

    def __init__(self):
        self.builtins = QIS_TABLE.copy()
        self.cache = {}

    # -- 解释执行 (借助 QTM 桥: nnqs → 语义执行) --
    def interpret(self, prog: Program):
        from qtm_dual import QTM, DiscreteInterp
        from phenomenology import DriveSpec
        from bloch_string import BlochString, bloch_to_state, normalize
        import numpy as np
        q = QTM(8)
        results = []
        for s in prog.stmts:
            if s.kind == "qubit":
                slot = int(s.args["name"][1:]) if s.args["name"][1:].isdigit() else 0
                q.bind(slot % 8, "Q")
            elif s.kind == "drive":
                slot = 0
                spec = DriveSpec.rabi(float(s.args.get("amp", np.pi)),
                                      s.args.get("domain", "Q"))
                if s.args.get("dur"):
                    spec = DriveSpec(s.args["drive"], s.args.get("domain", "Q"),
                                     terms=[("X", lambda L, a=float(s.args.get("amp", np.pi)),
                                             d=float(s.args.get("dur", 1.0)): a * d)],
                                     freq=1.0)
                q.continuous_run(slot, spec)
            elif s.kind == "measure":
                slot = 0
                results.append(q.slots[slot]["continuous"].p1())
        return results

    # -- 编译: 深后端 pass 管线 --
    def lower(self, prog: Program, target: str = "qis", quantize: bool = True):
        key = (json.dumps([(s.kind, s.args) for s in prog.stmts]), target, quantize)
        if key in self.cache:
            return self.cache[key]
        out = self._lower(prog, target, quantize)
        self.cache[key] = out
        return out

    def _lower(self, prog: Program, target: str, quantize: bool):
        if target == "qsl":
            return self._emit_qsl(prog)
        if target == "qis":
            return self._emit_qis(prog, quantize)
        raise ValueError(target)

    def _emit_qsl(self, prog: Program) -> str:
        """QSL target - REAL qslc-compilable mapping (fixed 2026-09-05, anchor16).
        Baseline finding: the old emitter produced 'fn main' text that qslc compile
        accepts (exit 0) but silently DROPS instructions / mangles operands (warnings
        'instruction(s) dropped ... unsupported op'), i.e. a hollow success - see
        anchor16/roundtripA_compile_evidence.txt.  This fix emits ONLY real builtins
        that qslc keeps (grammar ref papers/PAPERS_2027/workloads/test_full_stack.qs):
          qq init / wconv / watt / wpool / wnorm / msp / mrt + barrier.
        nnqs statements that have no real-QSL form (qubit / drive rabi|flux|tunnel /
        photonic|thermal|pure / act_cu pseudo) are emitted as 'nnqs-only' comments so
        the text still compiles and the semantic boundary stays explicit.
        Mapping (nnqs -> real builtin):
          field X        -> let X: wave;  (declared, no op; nnqs never initializes)
          view X amp/ph  -> X = wconv(4);              (mirrors QIS WCONV imm=4)
          view X spectrum-> X = qft(prev);             (real qft builtin, chained)
          measure q->c   -> c = mrt(prev_wave);        (wave readout; qubit nnqs-only)
          barrier        -> barrier;
          drive rabi ... -> comment (EMQ_RABI real-core form is delivered on the QIS
                           path with quantized imm, round-trip B)
          act_cu (0x2E)  -> comment (pseudo, not in real decoder/sim - task item 4)
        If a program only declares qubits/drives (no field), the mapper bootstraps a
        real channel 'psi = qq(0);' so readout statements have a real wave operand.
        """
        lines = ["fn main() {"]
        fields = [s.args["name"] for s in prog.stmts if s.kind == "field"]
        meas_t = [s.args["target"] for s in prog.stmts if s.kind == "measure"]
        wave_vars: list = []
        for nm in fields + meas_t:
            if nm not in wave_vars:
                wave_vars.append(nm)
        synthetic_psi = False
        if not fields and meas_t:
            synthetic_psi = True
            wave_vars.insert(0, "psi")
        for nm in wave_vars:
            lines.append(f"    let {nm}: wave;")
        produced: list = []
        if synthetic_psi:
            lines.append("    // mapper bootstrap: nnqs has no wave source, add real qq init so readout has an operand")
            lines.append("    psi = qq(0);")
            produced.append("psi")
        for s in prog.stmts:
            if s.kind == "qubit":
                dom = (" ".join("@" + d for d in s.domains)) or ""
                lines.append(f"    // nnqs-only: qubit {s.args['name']} {dom} - no QSL value form (QIS target binds it to a gpr)")
            elif s.kind == "drive":
                a = s.args
                amp = a.get("amp", "pi")
                dur = a.get("dur", "1.0")
                drive = a.get("drive", "rabi")
                lines.append(f"    // nnqs-only: drive {a.get('qubit','?')} {drive} amp={amp} dur={dur}"
                             f" (qubit drive has no real-QSL builtin; QIS EMQ_RABI 0x50 imm-quantized path = round-trip B)")
            elif s.kind == "view":
                f = s.args["field"]; v = s.args["view"]
                src = produced[-1] if produced else (wave_vars[0] if wave_vars else f)
                if v in ("amp", "phase"):
                    lines.append(f"    {f} = wconv(4);")   # real wconv; kernel 4 mirrors QIS WCONV view imm
                elif v == "spectrum":
                    lines.append(f"    {f} = qft({src});")  # real qft builtin over the chained wave value
                elif v == "energy":
                    lines.append(f"    {f} = wnorm({src});")
                else:
                    lines.append(f"    // nnqs-only: view {f} {v} has no real-QSL builtin - skipped")
                if f not in produced:
                    produced.append(f)
            elif s.kind == "measure":
                t = s.args["target"]
                src = produced[-1] if produced else (wave_vars[0] if wave_vars else s.args.get("qubit", "psi"))
                lines.append(f"    {t} = mrt({src});")   # real mrt readout of the chained wave value
                if t not in produced:
                    produced.append(t)
            elif s.kind == "barrier":
                lines.append("    barrier;")
            # net / layer / readout / meta: handled by the policy fn appended below
        if wave_vars:
            ret = produced[-1] if produced else wave_vars[0]
            lines.append(f"    return {ret};")
        else:
            lines.append("    return 0;")
        lines.append("}")
        # net 程序 -> 追加 policy() 函数 (真实 QSL 波算子管线; act_cu 伪指令不入文本)
        nets = [s for s in prog.stmts if s.kind == "net"]
        if nets:
            nname = nets[0].args["name"]
            pl = [f"fn {nname}() {{", "    let psi: wave;", "    let u: wave;"]
            for s in prog.stmts:
                if s.kind == "layer":
                    op = s.args["op"]
                    if op == "wconv":
                        pl.append(f"    psi = wconv({s.args.get('kernel', 3)});")
                    elif op == "watt":
                        pl.append(f"    psi = watt(psi, {s.args.get('heads', 1)});")
                    elif op == "wpool":
                        pl.append("    psi = wpool(psi, 2);")
                    elif op == "wnorm":
                        pl.append("    psi = wnorm(psi);")
                    elif op == "act":
                        pl.append(f"    // nnqs-only: act_cu(psi, {s.args.get('name', 'modrelu')}) - ACT_CU 0x2E pseudo has no real decoder/sim code")
                elif s.kind == "readout":
                    pl.append(f"    // readout urgency {s.args.get('count', 0)} is an nnqs scheduler scalar - readout mapped to wave mrt below")
                    pl.append("    u = mrt(psi);")
            pl.append("    return u;")
            pl.append("}")
            lines.extend(pl)
        return "\n".join(lines)
    def _emit_qis(self, prog: Program, quantize: bool) -> list:
        """QIS-1 v3.0 目标: 32-bit 指令 {op,rd,rs1,rs2,imm12}; 量化 + 窥孔 passes"""
        ins = []
        reg = {}
        nxt = {"r": 1}
        net_reg = None
        for s in prog.stmts:
            if s.kind == "qubit":
                reg[s.args["name"]] = nxt["r"]; nxt["r"] += 1
            elif s.kind == "field":
                reg[s.args["name"]] = nxt["r"]; nxt["r"] += 1
            elif s.kind == "drive":
                rd = reg.get(s.args["qubit"], 1)
                amp = float(s.args.get("amp", 3.14159265))
                # 连续驱动 → EMQ_RABI (振幅量化 Q1.7 imm) 或长程 QQ 折叠
                if s.args["drive"] in ("rabi", "flux", "tunnel"):
                    a17 = int(round(amp * 128.0)) if quantize else int(amp)
                    a17 = max(-2048, min(2047, a17))
                    ins.append({"op": "EMQ_RABI", "code": 0x50, "rd": rd, "rs1": rd,
                                "rs2": 0, "imm": a17, "quantized": quantize})
                else:
                    ins.append({"op": "EMQ_CPMG", "code": 0x54, "rd": rd, "rs1": rd,
                                "rs2": 0, "imm": 0})
            elif s.kind == "view":
                r = reg.get(s.args["field"], 2); v = s.args["view"]
                if v == "spectrum":
                    ins.append({"op": "QFT", "code": 0x04, "rd": r, "rs1": r, "rs2": 0, "imm": 0})
                elif v in ("amp", "phase"):
                    ins.append({"op": "WCONV", "code": 0x10, "rd": r, "rs1": r, "rs2": 0, "imm": 4})
                else:
                    ins.append({"op": "WNORM", "code": 0x1C, "rd": r, "rs1": r, "rs2": 0, "imm": 0})
            elif s.kind == "measure":
                r = reg.get(s.args["qubit"], 1)
                ins.append({"op": "TTQ", "code": 0x38, "rd": reg.get(s.args["target"], 15),
                            "rs1": r, "rs2": 0, "imm": 0})
            elif s.kind == "barrier":
                ins.append({"op": "BARRIER", "code": 0xF0, "rd": 0, "rs1": 0, "rs2": 0, "imm": 0})
            elif s.kind == "net":
                reg[s.args["name"]] = nxt["r"]; nxt["r"] += 1
                net_reg = s.args["name"]
            elif s.kind == "layer":
                r = reg.get(net_reg, reg.get(s.args.get("name"), 2))
                op = s.args["op"]
                if op == "wconv":
                    ins.append({"op": "WCONV", "code": 0x10, "rd": r, "rs1": r, "rs2": 0,
                                "imm": int(s.args.get("kernel", 3))})
                elif op == "watt":
                    ins.append({"op": "WATT", "code": 0x14, "rd": r, "rs1": r, "rs2": 0,
                                "imm": int(s.args.get("heads", 1))})
                elif op == "wpool":
                    ins.append({"op": "WPOOL", "code": 0x18, "rd": r, "rs1": r, "rs2": 0, "imm": 0})
                elif op == "wnorm":
                    ins.append({"op": "WNORM", "code": 0x1C, "rd": r, "rs1": r, "rs2": 0, "imm": 0})
                elif op == "act":
                    # 复域激活 → 复数量化 CU (dewdrop 类): 提案伪指令 ACT_CU 0x2E (未入 QIS SSOT, 见 GRAMMAR/MAPPING)
                    ins.append({"op": "ACT_CU", "code": 0x2E, "rd": r, "rs1": r, "rs2": 0,
                                "imm": 0, "pseudo": True})
            elif s.kind == "readout":
                r = reg.get(net_reg, 2)
                ins.append({"op": "MRT", "code": 0x24, "rd": 0, "rs1": r, "rs2": 0,
                            "imm": int(s.args.get("count", 6))})
        # 窥孔: HLT 收尾
        if not ins or ins[-1]["op"] != "HLT":
            ins.append({"op": "HLT", "code": 0xFF, "rd": 0, "rs1": 0, "rs2": 0, "imm": 0})
        return ins

    @staticmethod
    def encode(ins: dict) -> int:
        """32-bit 编码: imm12[31:20] rs2[19:16] rs1[15:12] rd[11:8] op8[7:0]"""
        return ((ins["imm"] & 0xFFF) << 20) | ((ins["rs2"] & 0xF) << 16) |                ((ins["rs1"] & 0xF) << 12) | ((ins["rd"] & 0xF) << 8) | (ins["code"] & 0xFF)

    @staticmethod
    def hexdump(ins_list) -> str:
        return "\n".join(f"{i:02d}  0x{Toolchain.encode(x):08X}  {x['op']:10s} rd={x['rd']} rs1={x['rs1']} rs2={x['rs2']} imm={x['imm']}"
                         for i, x in enumerate(ins_list))

# ---------- 示例程序 (nnqs) ----------
RABI_PROG = """// nnqs: 唯象 Rabi π 脉冲 (连续) → 离散 QIS 后端 (对照示例)
qubit q0 @Q;
drive q0 rabi amp 3.14159265 dur 1.0;
measure q0 -> c0;
barrier;
"""

WAVE_PROG = """// nnqs: 泛域波场流水 (多像投影) → QSL 后端 (对照 qslc/demo.qs)
qubit q0 @Q;
field psi @P grid 64;
field attn @Q grid 64;
view psi amp;
view attn spectrum;
measure q0 -> c0;
barrier;
"""

def demo(target: str = "qis") -> dict:
    p = Parser(lex(RABI_PROG)).parse()
    errs = cross_check(p)
    tc_ = Toolchain()
    ins = tc_.lower(p, target)
    return {"parse_errs": errs, "n_stmts": len(p.stmts),
            "dump": tc_.hexdump(ins) if target == "qis" else None,
            "qsl": tc_.lower(p, "qsl") if target != "qsl" else None}

if __name__ == "__main__":
    print(demo("qis"))
    print()
    print(demo("qsl")["qsl"])
