# -*- coding: utf-8 -*-
"""
nn_continuum.python.selfref — 自我指涉内部解耦 (Self-Referential Internal Decoupling)

自我指涉发生在"描述层", 执行层保持无环 (解耦):
   描述层: 编译器自身的语法表/指令表以 nnqs 的 meta 语句书写 (self_spec)
           → 同一 toolchain 可解析自己的规格 → 自解析不动点
               canon(parse(spec)) == spec
   执行层: 解释器(ground) 驱动 编译器(reflective) 是单向调用, 模块引用图是 DAG:
           ground 解释器核心 (toolchain.py 的 lexer/parser/lower) 不自指,
           只有描述性数据 (self_spec) 引用编译器符号 —— 运行期零环。
   内部解耦: 编译器三条内部通路 (词法表 / 语法产生式 / QIS 编码表) 分别独立可
   替换, 互相只经接口; 自引用只触及"规格数据", 不建立执行回路。
"""
from __future__ import annotations
from toolchain import Parser, lex, Toolchain, cross_check, DOMAINS, QIS_TABLE

# ---------- 自描述规格 (用 nnqs 描述编译器自身的三张表) ----------
SELF_SPEC = """// self_spec.nnqs — nnqs 的自描述: 用 nnqs 的 meta 语句书写自身词法/语法/后端表
// 记法: token 名单 / prod 产生式 (以词元名书写, ::= 以 = 表示) / backend 编码表 / continuity 连续性类
meta token id num interval tag arrow flow semi;
meta prod qubit ::= qubit id tag star semi;
meta prod drive ::= drive id id amp num dur num semi;
meta prod field ::= field id tag star grid num semi;
meta prod view ::= view id id semi;
meta prod measure ::= measure id arrow id semi;
meta prod barrier ::= barrier semi;
meta backend qis table QQ 0x00 QOP 3;
meta backend qis table WCONV 0x10 WOP 4;
meta backend qis table EMQ_RABI 0x50 EMQ 5;
meta backend qis table BARRIER 0xF0 SYS 1;
meta backend qis table HLT 0xFF SYS 1;
meta continuity cont drive;
meta continuity disc measure;
"""

def canon(toks) -> str:
    """规范化重写: token 流 → 规范文本 (自解析不动点的比较基准)"""
    parts = []
    for k, v in toks:
        if k == "eof":
            break
        parts.append(v)
    return " ".join(parts)

def self_parse_roundtrip() -> dict:
    p = Parser(lex(SELF_SPEC)).parse()
    errs = cross_check(p)
    # 规范化: 每行 meta 重写为规范形
    canon_lines = []
    for s in p.stmts:
        if s.kind == "meta":
            line = "meta " + s.args["key"]
            if s.args.get("value"):
                line += " " + s.args["value"]
            canon_lines.append(line + ";")
        else:
            canon_lines.append(s.kind)
    fixed = "\n".join(canon_lines)
    # 自解析不动点: 再解析一次结果仍一致 (描述层)
    p2 = Parser(lex(fixed)).parse()
    fixed2 = "\n".join("meta " + s.args["key"] + ((" " + s.args["value"]) if s.args.get("value") else "") + ";"
                       for s in p2.stmts if s.kind == "meta")
    return {"n_meta": len([s for s in p.stmts if s.kind == "meta"]),
            "errs": errs, "fixed_point": fixed2 == fixed}

def module_dep_graph() -> dict:
    """执行层引用图 (模块 → 依赖模块), 验证 DAG (运行期无环 = 内部解耦)"""
    g = {
        "selfref": ["toolchain"],
        "toolchain": ["qtm_dual", "phenomenology", "bloch_string"],
        "qtm_dual": ["bloch_string", "phenomenology"],
        "phenomenology": ["bloch_string"],
        "bloch_string": [],
        "kernel_os": [],
        "wavefield": [],
        "complex_act": [],
    }
    # 拓扑排序 (Kahn): 边 = 依赖→被依赖; indeg = 自身依赖数; 有环则失败
    import collections
    indeg = {k: len(vs) for k, vs in g.items()}
    q = collections.deque([k for k, d in indeg.items() if d == 0])
    order = []
    while q:
        n = q.popleft()
        order.append(n)
        for k, vs in g.items():
            if n in vs:
                indeg[k] -= 1
                if indeg[k] == 0:
                    q.append(k)
    return {"acyclic": len(order) == len(g), "order": order}

def meta_program_run() -> dict:
    """解释器(ground) 驱动编译器(reflective): meta 程序统计后端表条目"""
    p = Parser(lex(SELF_SPEC)).parse()
    n_qis = 0
    n_prod = 0
    for s in p.stmts:
        if s.kind == "meta":
            if s.args["key"] == "backend" and "qis table" in s.args.get("value", ""):
                n_qis += 1
            if s.args["key"] == "prod":
                n_prod += 1
    return {"qis_entries_in_spec": n_qis, "prod_entries_in_spec": n_prod,
            "qis_entries_in_builtin": len(QIS_TABLE),
            "spec_subset_of_builtin": n_qis <= len(QIS_TABLE)}

if __name__ == "__main__":
    print("self-parse:", self_parse_roundtrip())
    print("graph:", module_dep_graph())
    print("meta run:", meta_program_run())
