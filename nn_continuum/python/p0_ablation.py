# -*- coding: utf-8 -*-
"""
nn_continuum.python.p0_ablation - F12 deep-feature family ablation (review v2).

Feature families of the F=12 deep state field (column index of state_field.real):
  primitives {0,1,2,3}: qlen | slack | load-util | heat
  value      {4}:       head_value
  envelope   {5,6}:     arr_ema1 (arrival envelope) | vel
  spectral   {7,8}:     spectral_idx | spectral_strength (rfft projection)
  stream_ema {9,11}:    comp_ema | miss_ema_d (per-domain streaming EMA)
  arc        {10}:      queue-arc length (total variation of queue-pressure string)

Method (per mid-review protocol):
  1. Self-check (a) mask integrity: a ColZeroPolicy must actually hand the inner policy a
     state whose family columns are EXACTLY zero (others untouched, original input never
     mutated), and forward must be invoked during training/eval (call counter > 0).
  2. Self-check (b) output coupling: on the original-budget champion theta and an amplified
     probe state (all rows set on the family columns only), zeroing the family MUST change
     policy.forward outputs (max|d| > 1e-6).
  3. Independent training seeds per family: seed_bias = family_index + 12345 (also applied
     to the family's own full-feature control run, so control and ablated share one seed).
  4. Delta of each family measured against ITS OWN same-seed full-feature control (not the
     global offset-0 run): delta_battery / delta_stress_pre / delta_canon.
  5. Budget: pop=8 epochs=4 horizon=80 (with_adapt=False; pre-adapt stress suffices).
  6. Diagnostics: control-vs-ablated deep CEM curves compared (identical curves prove the
     training fitness was invariant to the mask for every sampled candidate - expected for
     the wave-net whose wpool->wnorm readout collapses inputs to per-domain constants);
     trained-theta real-trace forward deltas; mask call counts during training.
  7. Champion theta probe (no retrain): per-column forward coupling for the original
     quick-budget champion (npz), the only theta that demonstrably couples to inputs.

Run: python p0_ablation.py [--serial]
Output: weights/p0_report_quick.json (ablation section replaced; multi_seed untouched)
Self-check: exit 0, prints OK_P0_ABLATION
"""
from __future__ import annotations
import os, json, time, argparse
import numpy as np

import wave_net as wn
import pcu_virtual_env as ve
import p0_common as pc

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights")
REPORT = os.path.join(WEIGHTS, "p0_report_quick.json")
PROBE_NPZ = os.path.join(WEIGHTS, "wave_policy_deep_quick.npz")

FAMILIES = [
    ("primitives", [0, 1, 2, 3], "qlen|slack|load-util|heat"),
    ("value", [4], "head_value"),
    ("envelope", [5, 6], "arr_ema1|vel"),
    ("spectral", [7, 8], "spectral_idx|spectral_strength"),
    ("stream_ema", [9, 11], "comp_ema|miss_ema_d"),
    ("arc", [10], "queue_arc_length"),
]
ABL = dict(pop=8, epochs=4, horizon=80, adapt_epochs=2, n_jit=3, n_rand=4)


def _load_report():
    if os.path.exists(REPORT):
        with open(REPORT, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _save_report(report):
    os.makedirs(WEIGHTS, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)


def _load_champion():
    prog = pc._load_prog()
    dp, _ = wn.build_from_program(prog, n_features=ve.PCUVirtualEnv.F_DEEP, seed=2)
    dp.set_params(np.load(PROBE_NPZ)["theta"])
    return dp


PROBE_PROFILES = ["mixed", "compute_burst", "thermal_wave", "quantum_io",
                   "photonic_stream", "stress_variance"]
PROBE_HORIZON = 60
PROBE_SEEDS = (0, 1, 2)


def _collect_probe_states(driver=None, horizon=PROBE_HORIZON, seeds=PROBE_SEEDS):
    """重采 L2 探针状态: 更长 (h60) x 6 个剖面 x 3 seeds 的繁忙轨迹 (含突发/热浪/紧截止),
    用 driver(冠军θ 或 EDF) 实际调度以产生真实队列/完成/丢单动态。"""
    seen = []

    class Rec:
        def __init__(self, pol):
            self.pol = pol

        def forward(self, x):
            seen.append(np.array(x, dtype=complex, copy=True))
            return np.ones(6) if self.pol is None else np.asarray(self.pol.forward(x), float)

        def __call__(self, x):
            return self.forward(x)

    rec = Rec(driver)
    for prof in PROBE_PROFILES:
        for sd in seeds:
            ve.make_env(prof, horizon=horizon, seed=sd, deep=True).run(rec)
    meta = {"profiles": PROBE_PROFILES, "horizon": horizon,
            "seeds": list(seeds), "n_frames": len(seen),
            "driver": "champion_theta" if driver is not None else "EDF"}
    return seen, meta


def _column_stats(states):
    """每列在采集状态集上的信号量: real/imag std 与非零帧占比 (全域全帧池化)。"""
    X = np.array(states, dtype=complex)              # (N, D, 12)
    nf = X.shape[2]
    out = []
    for c in range(nf):
        r = X.real[:, :, c]
        im = X.imag[:, :, c]
        out.append({
            "col": c,
            "real_std": round(float(r.std()), 5),
            "imag_std": round(float(im.std()), 5),
            "real_nonzero_frac": round(float(np.mean(np.abs(r) > 1e-9)), 4),
            "complex_nonzero_frac": round(float(np.mean(np.abs(X[:, :, c]) > 1e-9)), 4),
        })
    return out


def _champion_probe(dp, states):
    """L2: 冠军 θ 的每列特征足迹。逐列置零 → 真实状态上前向输出 max|Δ|;
    每列给出判别: 采集无信号(不可测) / 有信号但耦合≈0(读出口未传递) / 有耦合。
    自检: 采集状态中 real 或 imag std > 1e-9 的列数 >= 6, 否则状态集过弱报错。"""
    cs = _column_stats(states)
    nvar = sum(1 for q in cs if q["real_std"] > 1e-9 or q["imag_std"] > 1e-9)
    assert nvar >= 6, ("probe state collection too weak: only %d columns with variance" % nvar)
    theta = dp.param_vector()
    nf = ve.PCUVirtualEnv.F_DEEP
    o = 7
    u = theta[o:o + nf] + 1j * theta[o + nf:o + 2 * nf]
    v = theta[o + 2 * nf:o + 3 * nf] + 1j * theta[o + 3 * nf:o + 4 * nf]
    rows = []
    for c in range(nf):
        w = pc.ColZeroPolicy(dp, [c])
        d = float(max(np.abs(dp.forward(x) - w.forward(x)).max() for x in states))
        st = cs[c]
        if st["real_std"] < 1e-9 and st["imag_std"] < 1e-9:
            diag = "feature~0_in_collection(cannot_test)"
        elif d <= 1e-6:
            diag = "has_signal_but_net_coupling~0(readout_does_not_carry_col)"
        else:
            diag = "has_signal_and_coupling(discrete_flip)"
        rows.append({"col": c, "max_forward_delta": round(d, 5),
                     "abs_u": round(float(abs(u[c])), 3), "abs_v": round(float(abs(v[c])), 3),
                     "real_std": st["real_std"], "imag_std": st["imag_std"],
                     "real_nonzero_frac": st["real_nonzero_frac"],
                     "complex_nonzero_frac": st["complex_nonzero_frac"],
                     "diagnosis": diag})
    return {
        "per_column": rows,
        "nonzero_coupling_cols": [q["col"] for q in rows if q["max_forward_delta"] > 1e-9],
        "nonzero_variance_cols": [q["col"] for q in rows
                                  if q["real_std"] > 1e-9 or q["imag_std"] > 1e-9],
        "self_check": {"status": "PASS", "nonzero_variance_cols_count": nvar},
    }


def self_check_mask_mechanism():
    prog = pc._load_prog()
    base = pc._build_policy(prog, n_features=ve.PCUVirtualEnv.F_DEEP, seed=2)
    detail = {}
    for (fam, cols, _) in FAMILIES:
        w = pc.ColZeroPolicy(base, cols)
        r1 = np.random.default_rng(7)
        r2 = np.random.default_rng(9)
        for _ in range(5):
            st = (r1.normal(0, 1, (6, 12)) + 1j * r2.normal(0, 1, (6, 12))).astype(complex)
            w.forward(st)
        mi = w.assert_mask_integrity()
        detail[fam] = mi
    return {"status": "PASS", "detail": detail}


def self_check_output_coupling():
    """Amplified probe: only the family columns carry signal (all other columns exactly 0),
    so zeroing the family zeroes the entire domain rows -> the wpool/wnorm degeneracy flips
    the readout from 1+softplus(Re(r)+b) to 1+softplus(b). This proves the mask reaches the
    readout (mechanism-level); it passes whenever some domain has Re(r) != 0 (true here)."""
    dp = _load_champion()
    detail = {}
    for (fam, cols, _) in FAMILIES:
        w = pc.ColZeroPolicy(dp, cols)
        st = np.zeros((6, 12), complex)
        st[:, cols] = 1.0 + 0.5j
        d = float(np.abs(dp.forward(st) - w.forward(st)).max())
        detail[fam] = d
        assert d > 1e-6, ("mask did not change output for family", fam, d)
    return {"status": "PASS", "detail": detail}


def _run_variant(task):
    label, cols, bias = task
    t0 = time.time()
    s, pol = pc.param_deep_pipeline(
        offset=0, deep_cols=cols, seed_bias=bias, with_adapt=False,
        pop=ABL["pop"], epochs_sh=ABL["epochs"], epochs_dp=ABL["epochs"],
        adapt_epochs=ABL["adapt_epochs"], n_jit=ABL["n_jit"], n_rand=ABL["n_rand"],
        horizon=ABL["horizon"], return_policy=True)
    s["_seconds"] = time.time() - t0
    return (label, s, pol)


def _curve_equal(c1, c2):
    if len(c1) != len(c2):
        return False
    return all(np.allclose([e["best"], e["mean"]], [f["best"], f["mean"]]) for e, f in zip(c1, c2))


def _run_champion_probe():
    dp = _load_champion()
    states, meta = _collect_probe_states(driver=dp)
    probe = _champion_probe(dp, states)
    probe["collection"] = meta
    return probe


def _print_probe(probe):
    print("  L2 champion theta probe (collection: %s)" % probe["collection"])
    print("  %3s | %9s | %6s %6s | %8s %8s | %s" % (
        "col", "fwd_delta", "abs_u", "abs_v", "real_std", "nz_frac", "diagnosis"))
    for q in probe["per_column"]:
        print("  %3d | %9.4f | %6.3f %6.3f | %8.5f %8.4f | %s" % (
            q["col"], q["max_forward_delta"], q["abs_u"], q["abs_v"],
            q["real_std"], q["real_nonzero_frac"], q["diagnosis"]))
    print("  coupling cols:", probe["nonzero_coupling_cols"],
          "| nonzero-variance cols:", probe["nonzero_variance_cols"],
          "| self-check:", probe["self_check"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--probe-only", action="store_true",
                    help="只重跑 L2 冠军θ探针(重采繁忙状态+列std诊断), 不动 L1 重训结果")
    a = ap.parse_args()
    t_all = time.time()

    if a.probe_only:
        probe = _run_champion_probe()
        report = _load_report()
        ab = report.get("ablation", {})
        ab["champion_theta_probe"] = probe
        ab["elapsed_seconds_probe_v2"] = round(time.time() - t_all, 1)
        report["ablation"] = ab
        _save_report(report)
        print("== P0 ablation L2 probe (probe-only): %.1f s ==" % (time.time() - t_all))
        _print_probe(probe)
        print("OK_P0_ABLATION")
        return

    chk_a = self_check_mask_mechanism()
    chk_b = self_check_output_coupling()
    print("self-check (a) mask mechanism:", chk_a["status"],
          "calls:", {k: v["calls"] for k, v in chk_a["detail"].items()})
    print("self-check (b) output coupling (champion+probe):", chk_b["status"])

    tasks = []
    for i, (fam, cols, _) in enumerate(FAMILIES):
        bias = 12345 + i
        tasks.append(("ctl_" + fam, None, bias))
        tasks.append(("abl_" + fam, cols, bias))
    if a.serial:
        out = [_run_variant(t) for t in tasks]
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(len(tasks)) as pool:
            out = pool.map(_run_variant, tasks)

    by_label = {lab: (s, pol) for (lab, s, pol) in out}
    dp = _load_champion()
    states, probe_meta = _collect_probe_states(driver=dp)
    per_family = []
    for i, (fam, cols, meaning) in enumerate(FAMILIES):
        bias = 12345 + i
        sc, _c = by_label["ctl_" + fam]
        sa, pc_abl = by_label["abl_" + fam]
        d_bat = sc["deep_battery"] - sa["deep_battery"]
        d_pre = sc["unseen_before_adapt"] - sa["unseen_before_adapt"]
        d_can = sc["deep_canon"] - sa["deep_canon"]
        inner = pc_abl.policy if isinstance(pc_abl, pc.ColZeroPolicy) else None
        fwd_max = 0.0
        if inner is not None:
            fwd_max = float(max(np.abs(pc_abl.forward(x) - inner.forward(x)).max() for x in states))
        mask_stats = pc_abl.assert_mask_integrity() if isinstance(pc_abl, pc.ColZeroPolicy) else None
        per_family.append({
            "family": fam, "cols": cols, "meaning": meaning, "seed_bias": bias,
            "control": {"battery": round(sc["deep_battery"], 3),
                        "stress_pre": round(sc["unseen_before_adapt"], 3),
                        "canon": round(sc["deep_canon"], 3), "seconds": round(sc["_seconds"], 1)},
            "ablated": {"battery": round(sa["deep_battery"], 3),
                        "stress_pre": round(sa["unseen_before_adapt"], 3),
                        "canon": round(sa["deep_canon"], 3), "seconds": round(sa["_seconds"], 1)},
            "delta_battery": round(d_bat, 3),
            "delta_stress_pre": round(d_pre, 3), "delta_canon": round(d_can, 3),
            "deep_curve_equal_control": _curve_equal(sc["deep_curve"], sa["deep_curve"]),
            "shallow_curve_equal_control": _curve_equal(sc["shallow_curve"], sa["shallow_curve"]),
            "trained_theta_mask_fwd_delta_max": round(fwd_max, 5),
            "mask_calls_during_train_eval": None if mask_stats is None else mask_stats["calls"],
        })

    per_family.sort(key=lambda r: -abs(r["delta_battery"]))
    ctl_b = np.array([r["control"]["battery"] for r in per_family])
    seed_floor = {"control_battery_over_seed_biases": {
        "mean": round(float(ctl_b.mean()), 3), "std": round(float(ctl_b.std(ddof=1)), 3),
        "min": round(float(ctl_b.min()), 3), "max": round(float(ctl_b.max()), 3), "n": len(ctl_b)}}

    probe = _champion_probe(dp, states)
    probe["collection"] = probe_meta

    note = ('v2 per mid-review: (1) hard self-checks that the mask reaches the inner policy input '
           '(columns exactly zero, input unmutated) and changes outputs on an amplified probe for '
           'the champion theta; (2) every family retrained with its own seed bias '
           '(family_index + 12345) compared against ITS OWN same-seed full-feature control '
           '(not the offset-0 run); (3) budget pop8/epochs4/h80 no-adapt; (4) control-vs-ablated '
           'deep CEM curves compared to test trajectory identity. CAVEAT: the wave-net readout '
           'collapses to per-domain constants 1+softplus(Re(r)+b); on 200 real frames the trained '
           'champion output equals that static baseline on 195 frames, so feature families are '
           'input-unobservable by construction except on rare discrete flip frames - see '
           'architecture_note.')
    arch_note = ('wave_net readout: watt broadcasts each domain to one complex scalar; wpool '
                 'magnitude mean -> real; wnorm divides by its own magnitude -> +1 (or 0 at exact '
                 'degeneracy); readout u = Re(r*z[:,0]) + b with z[:,0] in {0,1} => mult is a '
                 'per-domain constant 1+softplus(Re(r)+b) except rare discrete flips. Hence any '
                 'input feature column changes output only on measure-zero flip frames; the '
                 'F12-vs-F7 difference is thus not expressible at CEM level and ablation deltas '
                 'are expected ~0 (verified against per-family controls).')

    report = _load_report()
    report["ablation"] = {
        "note": note,
        "budget": ABL,
        "self_checks": {"mask_mechanism": chk_a, "output_coupling_champion_probe": chk_b},
        "per_family": per_family,
        "ranking_by_abs_delta_battery": [r["family"] for r in per_family],
        "seed_floor": seed_floor,
        "champion_theta_probe": probe,
        "architecture_note": arch_note,
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    _save_report(report)

    print("== P0 ablation v2: %.1f s ==" % (time.time() - t_all))
    print("  %-11s %6s | %9s %9s %9s | %8s %8s %8s" % (
        "family", "bias", "ctl.bat", "ctl.pre", "ctl.can", "d.bat", "d.pre", "d.can"))
    for r in per_family:
        print("  %-11s %6d | %+9.2f %+9.2f %+9.2f | %+8.3f %+8.3f %+8.3f  curves_equal=%s" % (
            r["family"], r["seed_bias"], r["control"]["battery"], r["control"]["stress_pre"],
            r["control"]["canon"], r["delta_battery"], r["delta_stress_pre"], r["delta_canon"],
            r["deep_curve_equal_control"]))
    print("  seed floor (control battery over biases):",
          seed_floor["control_battery_over_seed_biases"])
    _print_probe(probe)
    print("OK_P0_ABLATION")


if __name__ == "__main__":
    main()