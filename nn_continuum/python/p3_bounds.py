# -*- coding: utf-8 -*-
"""
p3_bounds.py (track P3, owner p3_*) — 采样界数值验证 (rev.2, 评审修正版)
NEW files only; imports existing modules read-only (bloch_string).

三段式结论 (详见 docs/RESEARCH_P3.md 与主agent docs/P3_SAMPLING_BOUND_DERIVATION.md):
  (i)  测地(弧)采样 + 端点精确最短旋转 ⇒ 态保真度损失≈0 (构造性精确; 数值 ~1e-16,
       与主agent python/p3m_chord_check.py 交叉一致)。采样本身不产生态误差。
  (ii) 器件/量化律 (Q1.7 逐 token, deviceA): mean 1-F ≈ (N*Delta_eff)^2, Delta_eff~2.7e-3;
       链式保守上界 1-F <= N*Delta_q。轴约束器件(主轴QQ, deviceB)对随机轴弦 loss≈0.5 饱和。
  (iii)纯几何"弦长亏" ε_chord(N)=L - sum_k ||p_{k-1}-p_k|| (欧氏直线弦 vs 弧长) 是本轨
       测量的采样几何量: 光滑(无折点)弦给出 L^3/(24N^2) (斜率 -2); 真实门弦带 m 个折点,
       跨折点段贡献 ~O(L^2/N) (斜率 ~-1, 见数值) —— 该量为几何/弦代弧量, 不解释为态保真度
       (态保真度的 N 依赖由 (ii) 器件律主导)。
assert: (i) 态 1-fid <= 1e-9 (全 N); (iii) actual_chord <= 2*bound(全 N, C1=1/24 解析 +
       C2 校准折点项)。
"""
from __future__ import annotations
import numpy as np, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bloch_string as bs

RNG_SEED = 20240313
N_STRINGS = 50
N_CAL = 20
N_GRID = [8, 16, 32, 64, 128, 256]

def rand_gate(rng, kind=None):
    a = float(rng.uniform(0.25, 2.6))
    if kind is None:
        kind = int(rng.integers(0, 10))
    if kind < 8:
        n = rng.normal(size=3); n = n / (np.linalg.norm(n) + 1e-300)
        return bs.axis_angle_to_unitary(n, a)
    if kind < 9:
        return bs.axis_angle_to_unitary(np.array([0.0, 0.0, 1.0]), a)
    return bs.axis_angle_to_unitary(np.array([0.0, 1.0, 0.0]), a)

def run():
    rng = np.random.default_rng(RNG_SEED)
    strings = []
    for _ in range(N_STRINGS):
        m = int(rng.integers(3, 7))
        gs = [rand_gate(rng) for _ in range(m)]
        L = bs.BlochString.from_gates(gs).length()
        strings.append({"m": m, "L": float(L), "gates": gs})
    rec = {N: {"chord": [], "state": []} for N in N_GRID}
    for st in strings:
        s0 = bs.BlochString.from_gates(st["gates"])
        for N in N_GRID:
            pts = s0.uniform_samples(N)
            e_chord = float(max(0.0, st["L"] - sum(np.linalg.norm(pts[k] - pts[k + 1])
                                                   for k in range(len(pts) - 1))))
            rf = bs.roundtrip_fidelity(st["gates"], n_seg=N)
            rec[N]["chord"].append(e_chord)
            rec[N]["state"].append(float(max(0.0, 1.0 - rf["fidelity"])))
    # ---- (iii) two-term envelope: C1 analytic smooth floor + C2 corner term ----
    C1 = 1.0 / 24.0
    C2 = 0.0
    for N in (8, 16):
        for i in range(N_CAL):
            L = strings[i]["L"]
            rem = max(0.0, rec[N]["chord"][i] - C1 * L ** 3 / N ** 2)
            C2 = max(C2, rem / max(L ** 2 / N, 1e-300))
    worst = 0.0
    viol = []
    table = []
    for N in N_GRID:
        a = [rec[N]["chord"][i] for i in range(N_CAL, N_STRINGS)]
        s = [rec[N]["state"][i] for i in range(N_CAL, N_STRINGS)]
        Ls = [strings[i]["L"] for i in range(N_CAL, N_STRINGS)]
        bnds = [C1 * L ** 3 / N ** 2 + C2 * L ** 2 / N for L in Ls]
        amax, bmax, smax = float(max(a)), float(max(bnds)), float(max(s))
        ratio = amax / max(bmax, 1e-300)
        worst = max(worst, ratio)
        if amax > 2.0 * bmax + 1e-15:
            viol.append(N)
        if smax > 1e-9:
            viol.append(("state", N))
        table.append({"N": N, "actual_chord_max": amax, "actual_state_infid_max": smax,
                      "bound_max": bmax, "ratio": ratio})
    xs = np.log(np.array(N_GRID, float))
    meds = [np.median(rec[N]["chord"]) for N in N_GRID]
    slope = float(np.polyfit(xs, np.log(np.array(meds) + 1e-12), 1)[0])
    tail_slope = float(np.polyfit(np.log(np.array(N_GRID[-3:], float)),
                                  np.log(np.array(meds[-3:]) + 1e-12), 1)[0])
    # ---- single-arc (corner-free) demonstration of the clean L^3/(24N^2) law ----
    gs1 = [bs.axis_angle_to_unitary(np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0), 2.4)]
    s1 = bs.BlochString.from_gates(gs1)
    L1 = float(s1.length())
    m1 = {}
    for N in (8, 16, 32, 64, 128, 256):
        pts = s1.uniform_samples(N)
        m1[N] = float(L1 - sum(np.linalg.norm(pts[k] - pts[k + 1]) for k in range(len(pts) - 1)))
    slope1 = float(np.polyfit(np.log(np.array(N_GRID, float)),
                              np.log(np.array([m1[N] for N in N_GRID]) + 1e-12), 1)[0])
    # ---- device rows: cite main-agent cross checks (read-only) ----
    wdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
    dev = {}
    for key, fname in (("q17", "p3m_q17.json"), ("chord_check", "p3m_chord.json")):
        p = os.path.join(wdir, fname)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                dev[key] = json.load(fh)
    print("C1 =", C1, "| C2 (corner, cal) =", round(C2, 5))
    print("median chord-deficit slope =", round(slope, 3), "| tail(128..256) =", round(tail_slope, 3))
    print("single-arc (m=1) slope =", round(slope1, 3), " (expect ~ -2; per-piece ell-arc vs 2sin law)")
    hdr = f"{'N':>5} {'actual_chord_max':>16} {'state_1fid_max':>15} {'bound_max':>14} {'ratio':>7}"
    print(hdr)
    for t in table:
        print(f"{t['N']:>5} {t['actual_chord_max']:>16.3e} {t['actual_state_infid_max']:>15.2e} "
              f"{t['bound_max']:>14.3e} {t['ratio']:>7.3f}")
    if dev.get("q17"):
        print("deviceA Q1.7 mean loss (p3m):", {k: "%.2e" % v for k, v in dev["q17"]["deviceA_quantize_mean_loss"].items()})
        print("deviceB axisQQ mean loss (p3m):", {k: "%.2e" % v for k, v in dev["q17"]["deviceB_axisQQ_mean_loss"].items()})
    ok = len(viol) == 0 and worst <= 2.0
    print("assert (i) state<=1e-9 & (iii) actual<=2*bound ->", "PASS" if ok else "FAIL", viol,
          "| worst ratio:", round(worst, 4))
    out = {"C1_smooth_analytic": C1, "C2_corner_calibrated": C2,
           "obs_slope": slope, "tail_slope": tail_slope,
           "single_arc_m1_slope": slope1,
           "bounds": {str(t["N"]): [t["actual_chord_max"], t["actual_state_infid_max"], t["bound_max"]]
                      for t in table},
           "deviceA_q17": dev.get("q17", {}).get("deviceA_quantize_mean_loss"),
           "deviceB_axisQQ": dev.get("q17", {}).get("deviceB_axisQQ_mean_loss"),
           "chord_check_max_loss": dev.get("chord_check", {}).get("max_loss"),
           "assert_ok": bool(ok)}
    os.makedirs(wdir, exist_ok=True)
    with open(os.path.join(wdir, "p3_bounds.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(run())
