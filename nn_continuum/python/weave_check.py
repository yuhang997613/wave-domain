# -*- coding: utf-8 -*-
"""
nn_continuum.python.weave_check — 既有资产耦合检查 (Weave Check)
只读核对 nn_continuum 的对接点与既有 RTL/规范/编译器资产一一存在,
不改动任何既有文件。条目 = (相对 WeaveSummer 根路径, 应含文本, 说明)。
"""
from __future__ import annotations
import os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

ASSETS = [
    # RTL — QTM 域模块族
    ("qtm_core.v", "module qtm_core", "QTM 隧穿核心 (4×dewdrop 量化 CU + MoE 门控)"),
    ("qtm_gates.v", "module qtm_gates", "2×2 复门 ROM (Q1.7 定点) — cn_gate_lane 直连"),
    ("qtm_electronic.v", "module qtm_electronic", "电域模块"),
    ("qtm_magnetic.v", "module qtm_magnetic", "磁域模块"),
    ("qtm_photonic.v", "module qtm_photonic", "光域模块 (3 波长)"),
    ("qtm_thermal.v", "module qtm_thermal", "热域模块"),
    ("qtm_electromagnetic.v", "module qtm_electromagnetic", "电磁域模块 (EMQ_RABI/CPMG)"),
    ("qis_pcu_v3.v", "module qis_pcu_v3", "5 域标准 PCU (IRAM+decoder+ALU+FSM_5D+NoC)"),
    ("qis_rtl/qis_pkg.vh", "EMQ_RABI", "qis_pkg.vh SSOT 头 (指令族, qis_pcu_v3 实际 include)"),
    ("qis_pkg_v3.vh", "qis_pkg.vh", "qis_pkg_v3.vh 兼容转发头 (仅 include 转发)"),
    # 规范/文档
    ("docs/QIS_ISA_SPEC.md", "EMQ_RABI", "QIS-1 v3.0 ISA 规范"),
    ("docs/QIS_ISA_SPEC.md", "0x50", "EMQ_RABI 编码"),
    ("qis_spec/QIS-1_v1.0_spec.md", "QIS-1", "QIS-1 标准规范 v1.0"),
    # 编译器
    ("qslc/src/token.rs", "pub", "qslc 词法器 (Rust)"),
    ("qslc/src/ast.rs", "pub", "qslc AST"),
    ("qslc/src/lir.rs", "pub", "qslc LIR (低层 IR)"),
    ("qslc/src/sim.rs", "pub", "qslc 仿真器"),
    # 后端/分发
    ("gds_tapeout/dist/SMIC_22FDX_MPW_v1.0/rtl/qis_pcu_v3.v", "module qis_pcu_v3", "MPW 分发 RTL"),
    ("qis_pytorch_backend", None, "QIS PyTorch 后端目录"),
    ("llvm_qis_backend", None, "QIS LLVM 后端目录"),
]

def check_all() -> dict:
    rows = []
    ok = True
    for rel, needle, note in ASSETS:
        p = os.path.join(ROOT, rel)
        if not os.path.exists(p):
            rows.append({"asset": rel, "note": note, "ok": False, "why": "missing"})
            ok = False
            continue
        if needle is None:
            rows.append({"asset": rel, "note": note, "ok": True, "why": "dir exists"})
            continue
        try:
            with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read()
            found = needle in text
            rows.append({"asset": rel, "needle": needle, "note": note,
                         "ok": found, "why": "found" if found else "needle absent"})
            ok = ok and found
        except Exception as e:  # noqa
            rows.append({"asset": rel, "note": note, "ok": False, "why": str(e)})
            ok = False
    return {"ok": ok, "rows": rows, "total": len(rows), "passed": sum(r["ok"] for r in rows)}

if __name__ == "__main__":
    import json
    res = check_all()
    for r in res["rows"]:
        print(("PASS" if r["ok"] else "FAIL"), r["asset"], "|", r["note"], "|", r.get("why", ""))
    print("summary:", res["passed"], "/", res["total"], "ok =", res["ok"])
    sys.exit(0 if res["ok"] else 1)
