# -*- coding: utf-8 -*-
"""
nn_continuum.python.p2_noise - P2 C2b: noise robustness (dual-interpreter consistency break)
================================================================================
Pure-numpy noise study (read-only imports of qtm_dual and bloch_string; only p2_out/ written):
  Experiment A: H gate (replicates qtm_dual.experiment_h logic)      ideal p1 = 0.5
  Experiment B: Rabi pi pulse (replicates qtm_dual.experiment_x_pi)  ideal p1 = 1.0
Noise channels applied before measurement (same noise, both interpreters):
  - depolarizing lambda: rho -> (1-lambda)rho + lambda*I/2   (pure: amplitude shrink+mix)
  - amplitude damping kappa: K0=diag(1,sqrt(1-k)), K1=sqrt(k)|0><1|  (|1> amp sqrt(1-k))
Discrete side: normalize DiscreteInterp fixed-point state_f, apply noise, take p1;
continuous side: normalize analytic/ODE final state, apply same noise, take p1.
Sweep lambda,kappa in 0..0.2 step 0.02 (11x11 grid, both applied: depol then damping).
Break boundary: first (lam*,kap*) with |p1d-p1c|>0.03 OR deviation-from-ideal>0.05.
Output: p2_out/noise_table.csv + p2_out/noise_report.json + merged weights report.
"""
from __future__ import annotations
import csv, json, os, sys
import numpy as np
import qtm_dual as qd      # read-only: DiscreteInterp / GATE_ROM / phenomenology handle
import bloch_string as bs  # read-only: normalize + BlochString discretization

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'p2_out')
os.makedirs(OUT, exist_ok=True)

LAMS = [round(0.02 * i, 2) for i in range(11)]     # 0 .. 0.2
KAPS = [round(0.02 * i, 2) for i in range(11)]     # 0 .. 0.2
I2 = np.eye(2, dtype=complex)

def apply_noise_p1(psi_norm, lam, kap):
    """normalized pure state -> depolarizing(lam) -> amplitude damping(kap) -> p1"""
    rho = np.outer(psi_norm, psi_norm.conj())
    if lam > 0.0:
        rho = (1.0 - lam) * rho + lam * I2 / 2.0
    if kap > 0.0:
        s = np.sqrt(max(0.0, 1.0 - kap))
        K0 = np.array([[1.0, 0.0], [0.0, s]], dtype=complex)
        K1 = np.array([[0.0, np.sqrt(kap)], [0.0, 0.0]], dtype=complex)
        rho = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    return float(np.real(rho[1, 1]))

def state_h_discrete():
    """exp A discrete side: H through DiscreteInterp (Q1.7), normalized fixed-point state"""
    di = qd.DiscreteInterp()
    di.reset()
    di.apply({"op": "gate", "name": "H"})
    return bs.normalize(di.state_f())

def exp_a_states():
    """exp A: H|0> both interpreters (discrete = Q1.7 H replay; continuous = analytic (1,1)/sqrt2)"""
    psi_d = state_h_discrete()
    U = qd.GATE_ROM["H"]
    psi_c = bs.normalize(U @ np.array([1.0 + 0j, 0.0j]))
    return psi_d, psi_c, 0.5

def exp_b_states(n_seg=128, n_ode=512):
    """exp B (replicates experiment_x_pi): Rabi pi ODE states -> string -> QQ token replay.
    continuous = qd.ph.evolve_states(DriveSpec.rabi(pi)) final state;
    discrete = geodesic n_seg tokens (axis argmax) replayed on DiscreteInterp (Q1.7)."""
    spec = qd.ph.DriveSpec.rabi(np.pi)
    sts = qd.ph.evolve_states(spec, n=n_ode)
    psi_c = bs.normalize(sts[-1])
    s = bs.BlochString.from_states(sts)
    toks = s.to_gate_tokens(n_seg)
    di = qd.DiscreteInterp()
    di.reset()
    for t in toks:
        dom = int(np.argmax(np.abs(t["axis"])))
        di.apply({"op": "qq", "axis": dom, "angle": float(t["angle"])})
    psi_d = bs.normalize(di.state_f())
    return psi_d, psi_c, 1.0

def sweep(psi_d, psi_c, p1_ideal, exp_name):
    """grid sweep lam outer asc, kap inner asc; returns (rows, breakpoint)"""
    rows = []
    bp = None
    for lam in LAMS:
        for kap in KAPS:
            p1d = apply_noise_p1(psi_d, lam, kap)
            p1c = apply_noise_p1(psi_c, lam, kap)
            delta = abs(p1d - p1c)
            dev_d = abs(p1d - p1_ideal)
            dev_c = abs(p1c - p1_ideal)
            dev_max = max(dev_d, dev_c)
            viol = (delta > 0.03) or (dev_max > 0.05)
            rows.append({"exp": exp_name, "lam": lam, "kap": kap,
                         "p1d": p1d, "p1c": p1c, "delta": delta,
                         "dev_d": dev_d, "dev_c": dev_c, "viol": viol})
            if bp is None and viol:
                bp = {"lam": lam, "kap": kap, "delta": round(delta, 5),
                      "dev_max": round(dev_max, 5),
                      "reason": ("delta" if delta > 0.03 else "dev_ideal")}
    return rows, bp

def main():
    report = {}
    all_rows = []
    summary = {}
    for exp_name, builder in (("A_H", exp_a_states), ("B_RabiPi", exp_b_states)):
        psi_d, psi_c, p1_ideal = builder()
        base_d = apply_noise_p1(psi_d, 0.0, 0.0)
        base_c = apply_noise_p1(psi_c, 0.0, 0.0)
        rows, bp = sweep(psi_d, psi_c, p1_ideal, exp_name)
        all_rows += rows
        summary[exp_name] = {"p1_ideal": p1_ideal, "base_p1d": round(base_d, 5),
                            "base_p1c": round(base_c, 5), "breakpoint": bp,
                            "viol_rows": sum(1 for r in rows if r["viol"])}
        print('[p2_noise] %s: base p1d=%.4f p1c=%.4f breakpoint=%s' % (exp_name, base_d, base_c, bp))
    csv_path = os.path.join(OUT, 'noise_table.csv')
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["exp", "lam", "kappa", "p1_ideal", "p1d", "p1c", "delta", "dev_ideal_d", "dev_ideal_c", "viol"])
        for r in all_rows:
            w.writerow([r["exp"], r["lam"], r["kap"], summary[r["exp"]]["p1_ideal"],
                        round(r["p1d"], 6), round(r["p1c"], 6), round(r["delta"], 6),
                        round(r["dev_d"], 6), round(r["dev_c"], 6), int(r["viol"])])
    bpA = summary["A_H"]["breakpoint"]; bpB = summary["B_RabiPi"]["breakpoint"]
    bps = {"A_H": bpA, "B_RabiPi": bpB}
    cands = [b for b in (bpA, bpB) if b is not None]
    joint = min(cands, key=lambda b: (b['lam'], b['kap'])) if cands else None
    report["noise"] = {"breakpoint": joint, "per_exp": bps,
                       "grid": {"lam_max": 0.2, "kap_max": 0.2, "step": 0.02},
                       "criteria": {"delta": 0.03, "dev_ideal": 0.05},
                       "table_rows": len(all_rows)}
    npath = os.path.join(OUT, "noise_report.json")
    with open(npath, "w", encoding="utf-8") as f:
        json.dump(report["noise"], f, ensure_ascii=False, indent=1)
    rj = os.path.join(HERE, "weights", "p2_report_quick.json")
    merged = {}
    if os.path.exists(rj):
        with open(rj, "r", encoding="utf-8") as f:
            try:
                merged = json.load(f)
            except Exception:
                merged = {}
    merged["noise"] = report["noise"]
    with open(rj, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=1)
    print('[p2_noise] noise_table.csv rows:', len(all_rows), '->', csv_path)
    print('[p2_noise] merged weights report ->', rj)
    return 0

if __name__ == "__main__":
    sys.exit(main())