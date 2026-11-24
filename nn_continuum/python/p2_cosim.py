# -*- coding: utf-8 -*-
"""
nn_continuum.python.p2_cosim - P2 C2a: cosim closed loop (decision trace -> QIS stream -> RTL replay)
================================================================================================
Closed-loop pipeline (read-only imports of existing modules; writes only p2_out/ + weights):
  1. load deep policy weights weights/wave_policy_deep_quick.npz["theta"] (73 params, F=12),
     reconstruct the deep WaveNetPolicy(n_features=12) with set_params;
  2. run PCUVirtualEnv("mixed", seed=0, horizon=60, deep=True) with trace=True and collect
     per-tick scheduling decisions (mult urgency multiplier, D=6) -> p2_out/policy_trace.csv
  3. every 5 ticks form one micro-batch = one wave-net policy forward pass: emit QIS-1 stream
     WCONV/WATT/WPOOL/WNORM/ACT_CU(0x2E)/MRT in toolchain hexdump style
     (imm = lane urgency Q1.6 quantization int(mult*64)), HLT terminated -> p2_out/trace.qis2
  4. decision trace -> RTL read-only ROM (.mem each line tick+exp_sel): urgency normalised to
     a 4-level pulse-area knob (0=discrete-H fast path 1=pi/2 2=pi 3=pi+tune) for
     rtl/tb_p2_replay.v to replay serially with the existing cn_qtm_sched -> p2_out/p2_replay.mem
iverilog compile + vvp replay run separately (pwsh, workdir rtl); exit 0 == self-check ok.
"""
from __future__ import annotations
import csv, json, os, sys
import numpy as np
import wave_net
import pcu_virtual_env as pv
from toolchain import Toolchain, QIS_TABLE

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'p2_out')
WEIGHTS = os.path.join(HERE, 'weights')
os.makedirs(OUT, exist_ok=True)

# QIS-1 wave-op 6-step policy pass (net: wconv -> act(ACT_CU) -> watt -> wpool -> wnorm -> mrt readout)
PIPE_OPS = [("WCONV", 0x10), ("WATT", 0x14), ("WPOOL", 0x18),
            ("WNORM", 0x1C), ("ACT_CU", 0x2E), ("MRT", 0x24)]
D = 6
BATCH = 5

def load_policy(theta_path):
    d = np.load(theta_path)
    pol = wave_net.WaveNetPolicy(n_features=pv.PCUVirtualEnv.F_DEEP, seed=0)
    pol.set_params(d["theta"])
    return pol

def run_trace(pol, horizon=60):
    """mixed(seed0, deep, 60 ticks): per-tick decision mult from trace entries"""
    env = pv.PCUVirtualEnv('mixed', horizon=horizon, seed=0, deep=True)
    stats, tr = env.run(lambda x: pol.forward(x), trace=True)
    rows = []
    for e in tr:
        rows.append({"t": int(e["t"]), "mult": np.asarray(e["mult"], float)})
    return env, stats, rows

def batch_imms(rows):
    """5-tick batches -> per-lane mean urgency -> Q1.6 imm int(mult*64) (imm12-safe)"""
    out = []
    for t0 in range(0, len(rows), BATCH):
        grp = rows[t0:t0 + BATCH]
        u = np.mean([r["mult"] for r in grp], axis=0)
        imms = [max(0, min(4095, int(round(float(v) * 64.0)))) for v in u]
        out.append({"t0": t0, "t1": t0 + len(grp) - 1, "u": u, "imms": imms})
    return out

def check_opcode(op, code):
    """validate opcode against toolchain.QIS_TABLE (SSOT subset); ACT_CU 0x2E is the pseudo
    instruction emitted by toolchain._emit_qis (proposed in docs/MAPPING.md)"""
    if op in QIS_TABLE:
        exp = QIS_TABLE[op][0]
        assert code == exp, "%s: qis table %#x != emitted %#x" % (op, exp, code)
    else:
        assert op == "ACT_CU" and code == 0x2E, "unexpected op %s %#x" % (op, code)

def hexline(i, op, code, rd, rs1, rs2, imm):
    ins = {"op": op, "code": code, "rd": rd, "rs1": rs1, "rs2": rs2, "imm": imm}
    w = Toolchain.encode(ins)
    return "%02d  0x%08X  %-10s rd=%d rs1=%d rs2=%d imm=%d" % (i, w, op, rd, rs1, rs2, imm)

def build_qis2(batches):
    """trace.qis2 text: one micro-batch (6 instructions) per 5 ticks; each instruction imm =
    that lane urgency (int(mult*64), mult = batch mean); wave register rd=2 (net psi),
    MRT reads urgency out to scheduler; HLT terminates. Returns (text, instr line count)."""
    L = []
    L.append("// nn_continuum P2 C2a cosim - QIS-1 v3.0 wave-op urgency stream (trace.qis2)")
    L.append("// source: weights/wave_policy_deep_quick.npz theta -> mixed(seed0,60tick) decision trace")
    L.append("// encoding: one micro-batch per 5 ticks = one wave-net policy forward pass;")
    L.append("//   each instruction imm = lane urgency Q1.6 (int(mult*64), mult = batch mean);")
    L.append("//   rd=2 = wave register psi (net program); MRT rd=0 reads urgency to scheduler")
    L.append("// opcode check: WCONV/WATT/WPOOL/WNORM/MRT/HLT in toolchain.QIS_TABLE;")
    L.append("//   ACT_CU 0x2E = complex-quantized CU proposed pseudo instr (toolchain._emit_qis)")
    L.append('')
    n = 0
    for b in batches:
        q = ["imm=%d" % v for v in b["imms"]]
        L.append("// batch t=%d..%d (5 ticks)  avg_mult=%s"
                % (b["t0"], b["t1"], np.round(b["u"], 4).tolist()))
        L.append("//   lane imms %s  <-- per-lane urgency Q1.6 quantization" % q)
        for lane, (op, code) in enumerate(PIPE_OPS):
            rd, rs1 = (2, 2) if op != "MRT" else (0, 2)
            imm = b["imms"][lane]
            check_opcode(op, code)
            L.append(hexline(n, op, code, rd, rs1, 0, imm))
            n += 1
    check_opcode("HLT", 0xFF)
    L.append(hexline(n, "HLT", 0xFF, 0, 0, 0, 0))
    n += 1
    return "\n".join(L) + "\n", n

def exp_sel_map(rows):
    """2-bit pulse-area level 0..3 from per-tick peak urgency (max over lanes), linearly
    normalised over trace [min,max] -> round(3*x): 0=discrete-H fast path (low urgency,
    EDF-like), 1=pi/2, 2=pi, 3=pi+tune (full-power pulse)."""
    pk = np.array([float(r["mult"].max()) for r in rows])
    lo, hi = float(pk.min()), float(pk.max())
    span = max(hi - lo, 1e-12)
    sels = np.clip(np.round(3.0 * (pk - lo) / span), 0, 3).astype(int)
    return sels, lo, hi

def write_mem(rows):
    sels, lo, hi = exp_sel_map(rows)
    mem = []
    for r, s in zip(rows, sels):
        word = (int(r["t"]) << 2) | int(s)
        mem.append("%02X  // tick=%d exp_sel=%d" % (word, int(r["t"]), int(s)))
    with open(os.path.join(OUT, "p2_replay.mem"), "w", encoding="utf-8") as f:
        f.write("\n".join(mem) + "\n")
    return mem, sels

def main():
    report = {}
    pol = load_policy(os.path.join(WEIGHTS, "wave_policy_deep_quick.npz"))
    env, stats, rows = run_trace(pol)
    tr_len = len(rows)
    print("[p2_cosim] policy run mixed/seed0/%dtick: reward=%.1f missed=%d util=%.3f"
          % (tr_len, stats["reward"], stats["missed"], stats["util"]))
    csv_path = os.path.join(OUT, "policy_trace.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t"] + ["mult%d" % d for d in range(D)])
        for r in rows:
            w.writerow([r["t"]] + ["%.6f" % float(v) for v in r["mult"]])
    print("[p2_cosim] policy_trace.csv: %d rows -> %s" % (tr_len, csv_path))
    batches = batch_imms(rows)
    qis_txt, qis_lines = build_qis2(batches)
    qis_path = os.path.join(OUT, "trace.qis2")
    with open(qis_path, "w", encoding="utf-8") as f:
        f.write(qis_txt)
    print("[p2_cosim] trace.qis2: %d instruction lines (%d batches)" % (qis_lines, len(batches)))
    mem, sels = write_mem(rows)
    hist = {int(k): int(v) for k, v in zip(*np.unique(sels, return_counts=True))}
    print("[p2_cosim] p2_replay.mem: %d entries, exp_sel hist=%s" % (len(mem), hist))
    report["cosim"] = {"trace_len": tr_len, "qis_lines": qis_lines, "replay_pass": os.environ.get("P2_REPLAY_PASS", "0") == "1",
                       "mem_entries": len(mem), "exp_sel_hist": hist,
                       "stats": {"reward": float(stats["reward"]), "missed": int(stats["missed"]),
                                 "completed": int(stats["completed"]), "util": float(stats["util"]),
                                 "throttled": int(stats["throttled"]), "arrived": int(stats["arrived"])}}
    rj = os.path.join(WEIGHTS, "p2_report_quick.json")
    merged = {}
    if os.path.exists(rj):
        with open(rj, "r", encoding="utf-8") as f:
            try:
                merged = json.load(f)
            except Exception:
                merged = {}
    merged["cosim"] = report["cosim"]
    with open(rj, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=1)
    print("[p2_cosim] partial report ->", rj)
    return 0

if __name__ == "__main__":
    sys.exit(main())