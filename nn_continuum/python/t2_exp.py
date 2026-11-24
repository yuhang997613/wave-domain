# -*- coding: utf-8 -*-
"""
nn_continuum.python.t2_exp - T2 experiment: decorrelated-readout variants + F12 ablation retest.

1) Three WaveNetPolicyV2 readout modes (flat / percol / attn_pool) trained with the SAME
   quick CEM budget over the SAME 17 training pairs as run_deep_pipeline (canon 10 + jitter 3
   + random 4, prof_seed 123), evaluated zero-shot on battery make_battery(77,8) x seeds 0..2
   (name-grouped, deep_summary semantics) / stress_variance x seeds 0..2 / canon 5 x seeds 0..2.
2) Ablation of the most promising mode: primitives family cols [0,1,2,3] control vs zeroed
   (mask in a ColZeroPolicy wrapper, p0_common), 3 CEM seed offsets with the SAME seed for
   control and ablated, budget pop8/epochs4/h80, no adaptation; deltas battery/stress_pre/canon
   sign consistency across offsets = test whether decorrelation unlocked the F12 feature margin.
   flat is also ablated as an architecture-level negative control (expect ~0 deltas, P0 finding).

Read-only imports only; no existing file modified. Output: weights/t2_report_quick.json.
Run: python t2_exp.py            (parallel pools <= 4)
     python t2_exp.py --serial   (sequential, debugging)
"""
from __future__ import annotations
import os, json, time, argparse
import numpy as np

import pcu_virtual_env as ve
import train_wave_scheduler as tws
import p0_common as pc
import t2_wavenet_v2 as t2

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights")
REPORT = os.path.join(WEIGHTS, "t2_report_quick.json")

MODES = ["flat", "percol", "attn_pool"]
FAMILY = ("primitives", [0, 1, 2, 3])
MAIN = dict(pop=14, epochs=6, horizon=100)
ABL = dict(pop=8, epochs=4, horizon=80)
EVAL_SEEDS = (0, 1, 2)


def build_train_pairs(prof_seed=123, n_jit=3, n_rand=4):
    """17 deterministic training pairs, identical construction to run_deep_pipeline quick."""
    rr = np.random.default_rng(prof_seed)
    jit = [ve.jitter_spec_pair(rr) for _ in range(n_jit)]
    rc = ["onoff", "spike", "sin", "const", "walk"]
    rnd = [(ve.random_spec(rr, pattern=rc[i % len(rc)]), int(rr.integers(0, 2000)))
           for i in range(n_rand)]
    return tws._fixed_pairs(ve.TRAIN_PROFILES) + jit + rnd


TRAIN_PAIRS = build_train_pairs()


def _grouped(policy, specs, horizon, deep, seeds=EVAL_SEEDS, key=None):
    """evaluate() semantics: per-spec within-seed mean, then dict keyed by spec name.
    (deep_summary name-grouping: later same-name specs overwrite earlier = folded mean)."""
    d = tws.evaluate(policy, specs, seeds=seeds, horizon=horizon, deep=deep)
    if key is not None:
        return d[key]
    return d


def eval_metrics(policy, horizon, deep, seeds=EVAL_SEEDS):
    """battery (name-grouped mean) / stress (reward mean over seeds) / canon (mean over 5)."""
    battery = ve.make_battery(77, 8)
    bdict = tws.evaluate(policy, battery, seeds=seeds, horizon=horizon, deep=deep)
    sdict = tws.evaluate(policy, [ve.TEST_PROFILE], seeds=seeds, horizon=horizon, deep=deep)
    cdict = tws.evaluate(policy, ve.TRAIN_PROFILES, seeds=seeds, horizon=horizon, deep=deep)
    return {
        "battery": float(np.mean([v["reward"] for v in bdict.values()])),
        "battery_names": sorted(bdict.keys()),
        "battery_detail": {k: {"reward": v["reward"], "missed": v["missed"],
                              "miss_ratio": v["miss_ratio"], "util": v["util"]}
                           for k, v in bdict.items()},
        "stress_pre": float(sdict[ve.TEST_PROFILE]["reward"]),
        "canon": float(np.mean([v["reward"] for v in cdict.values()])),
        "canon_detail": {k: v["reward"] for k, v in cdict.items()},
    }


def run_mode(mode, pop=MAIN["pop"], epochs=MAIN["epochs"], horizon=MAIN["horizon"],
             cem_seed=41):
    """Train one readout mode with the quick CEM budget on the 17 pairs; evaluate zero-shot."""
    t0 = time.time()
    pol = t2.WaveNetPolicyV2(n_domains=6, n_features=ve.PCUVirtualEnv.F_DEEP,
                             readout_mode=mode, seed=2)
    res = tws.cem_train(pol, ve.TRAIN_PROFILES, pop=pop, epochs=epochs, horizon=horizon,
                        pairs=TRAIN_PAIRS, deep=True, rng_seed=cem_seed)
    pol.set_params(res["theta"])
    m = eval_metrics(pol, horizon, deep=True)
    m.update({
        "mode": mode,
        "n_params": int(pol.n_params),
        "train17_sum": float(res["best_fit"]),
        "curve": res["curve"],
        "seconds": round(time.time() - t0, 1),
        "cem_seed": cem_seed,
    })
    return m


def run_abl_variant(task):
    """Ablation variant: (mode, cols, offset, is_control). Same CEM seed per offset for the
    control/ablated pair; budget ABL; deep=True; no adaptation (stress_pre suffices)."""
    mode, cols, offset, is_control = task
    t0 = time.time()
    pol = t2.WaveNetPolicyV2(n_domains=6, n_features=ve.PCUVirtualEnv.F_DEEP,
                             readout_mode=mode, seed=2)
    if not is_control:
        pol = pc.ColZeroPolicy(pol, cols)
    cem_seed = 41 + offset
    res = tws.cem_train(pol, ve.TRAIN_PROFILES, pop=ABL["pop"], epochs=ABL["epochs"],
                        horizon=ABL["horizon"], pairs=TRAIN_PAIRS, deep=True,
                        rng_seed=cem_seed)
    pol.set_params(res["theta"])
    m = eval_metrics(pol, ABL["horizon"], deep=True)
    calls = pol.calls if (not is_control and isinstance(pol, pc.ColZeroPolicy)) else None
    m.update({
        "mode": mode, "offset": int(offset), "is_control": bool(is_control),
        "cols": [int(c) for c in cols] if cols else None,
        "n_params": int(pol.n_params), "train_sum": float(res["best_fit"]),
        "curve": res["curve"], "mask_forward_calls": calls,
        "seconds": round(time.time() - t0, 1),
    })
    return m


def curve_equal(c1, c2):
    if len(c1) != len(c2):
        return False
    return all(np.allclose([e["best"], e["mean"]], [f["best"], f["mean"]])
               for e, f in zip(c1, c2))


def pick_winner(modes_res):
    """Select the ablation target: best of percol/attn_pool; prefer it only when it beats flat
    on battery, otherwise take the better reworked mode anyway (honest marginal retest)."""
    bat = {m["mode"]: m["battery"] for m in modes_res}
    flat = bat["flat"]
    cand = [m for m in ("percol", "attn_pool") if bat[m] >= flat - 1e-9]
    pool = sorted(cand, key=lambda mm: -bat[mm]) if cand else sorted(("percol", "attn_pool"),
                                                                    key=lambda mm: -bat[mm])
    winner = pool[0]
    beats = bat[winner] >= flat - 1e-9
    return {
        "winner": winner, "beats_flat": bool(beats),
        "battery": {"flat": round(flat, 3), "percol": round(bat["percol"], 3),
                    "attn_pool": round(bat["attn_pool"], 3)},
        "note": ("chose %s: reworked readout %s flat on battery -> ablation tests the unlock" %
                 (winner, "beats" if beats else "does NOT beat"))}


def abl_summary(rows, mode):
    """rows: list of variant dicts for one mode -> per-offset control/ablated + deltas."""
    fam_name, cols = FAMILY
    offs = sorted(set(r["offset"] for r in rows))
    per = []
    for off in offs:
        ctl = [r for r in rows if r["offset"] == off and r["is_control"]][0]
        abl = [r for r in rows if r["offset"] == off and not r["is_control"]][0]
        per.append({
            "offset": off,
            "control": {"battery": round(ctl["battery"], 3),
                        "stress_pre": round(ctl["stress_pre"], 3),
                        "canon": round(ctl["canon"], 3)},
            "ablated": {"battery": round(abl["battery"], 3),
                        "stress_pre": round(abl["stress_pre"], 3),
                        "canon": round(abl["canon"], 3)},
            "delta_battery": round(ctl["battery"] - abl["battery"], 3),
            "delta_stress_pre": round(ctl["stress_pre"] - abl["stress_pre"], 3),
            "delta_canon": round(ctl["canon"] - abl["canon"], 3),
            "curves_equal": curve_equal(ctl["curve"], abl["curve"]),
            "mask_calls": abl["mask_forward_calls"],
        })
    db = [p["delta_battery"] for p in per]
    ds = [p["delta_stress_pre"] for p in per]
    def signs(xs):
        return [1 if x > 1e-6 else (-1 if x < -1e-6 else 0) for x in xs]
    return {
        "mode": mode, "family": fam_name, "cols": [int(c) for c in cols],
        "budget": ABL, "offsets": offs, "per_offset": per,
        "deltas": {"battery": [round(x, 3) for x in db],
                   "stress_pre": [round(x, 3) for x in ds]},
        "signs": {"battery": signs(db), "stress_pre": signs(ds)},
        "unlock_evidence": {
            "battery": (all(s == signs(db)[0] for s in signs(db)) and signs(db)[0] != 0),
            "stress": (all(s == signs(ds)[0] for s in signs(ds)) and signs(ds)[0] != 0),
            "any": (any(s != 0 for s in signs(db)) or any(s != 0 for s in signs(ds))),
        },
    }


def load_deep_summary_ref():
    p = os.path.join(WEIGHTS, "deep_summary.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    return {"battery": float(d["deep_battery"]),
            "stress_pre": float(d["unseen_before_adapt"]["reward"]),
            "canon": float(d["deep_canon"]),
            "n_params": int(d["n_params_deep"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", action="store_true")
    a = ap.parse_args()
    t_all = time.time()
    # ---- baseline EDF (h100, same eval semantics) ----
    base = eval_metrics(None, MAIN["horizon"], deep=True)
    # ---- stage 1: three modes, quick budget ----
    if a.serial:
        modes_res = [run_mode(m) for m in MODES]
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(3, len(MODES))) as pool:
            modes_res = pool.map(run_mode, MODES)
    sel = pick_winner(modes_res)
    # ---- stage 2: ablation on winner + flat negative control ----
    tasks = []
    for mode in (sel["winner"], "flat"):
        for off in (0, 1, 2):
            tasks.append((mode, FAMILY[1], off, True))
            tasks.append((mode, FAMILY[1], off, False))
    if a.serial:
        rows = [run_abl_variant(t) for t in tasks]
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(4, len(tasks))) as pool:
            rows = pool.map(run_abl_variant, tasks)
    abl = {
        "winner": abl_summary([r for r in rows if r["mode"] == sel["winner"]], sel["winner"]),
        "flat_negative_control": abl_summary([r for r in rows if r["mode"] == "flat"], "flat"),
    }
    report = {
        "task": "T2 decorrelation readout variants + F12 primitives ablation retest",
        "config": {"main": MAIN, "abl": ABL, "train_pairs": len(TRAIN_PAIRS),
                   "train_prof_seed": 123, "eval_seeds": list(EVAL_SEEDS),
                   "battery": "make_battery(77,8) name-grouped (deep_summary semantics)"},
        "baseline_edf_h100": {k: v for k, v in base.items()
                              if k not in ("battery_detail", "canon_detail")},
        "deep_summary_flat_reference": load_deep_summary_ref(),
        "modes": {m["mode"]: {k: v for k, v in m.items()} for m in modes_res},
        "mode_table": [{"mode": m["mode"], "battery": round(m["battery"], 3),
                        "stress_pre": round(m["stress_pre"], 3),
                        "canon": round(m["canon"], 3),
                        "n_params": m["n_params"], "train17_sum": round(m["train17_sum"], 3),
                        "seconds": m["seconds"]} for m in modes_res],
        "selection": sel,
        "ablation": abl,
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    os.makedirs(WEIGHTS, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    print("== baseline EDF h100: battery %.2f  stress %.2f  canon %.2f ==" %
          (base["battery"], base["stress_pre"], base["canon"]))
    ref = load_deep_summary_ref() or {}
    print("== mode table (quick CEM, 17 pairs, h100) ==")
    print("  %-9s %9s %9s %9s %6s %10s %6s" %
          ("mode", "battery", "stress_pre", "canon", "npar", "train17", "sec"))
    for m in modes_res:
        print("  %-9s %+9.2f %+9.2f %+9.2f %6d %10.1f %6.1f" %
              (m["mode"], m["battery"], m["stress_pre"], m["canon"],
               m["n_params"], m["train17_sum"], m["seconds"]))
    if ref:
        print("  deep_summary flat reference: battery %+.2f stress_pre %+.2f canon %+.2f (npar %d)" %
              (ref["battery"], ref["stress_pre"], ref["canon"], ref["n_params"]))
    print("== selection: %s (beats_flat=%s) ==" % (sel["winner"], sel["beats_flat"]))
    for k, ab in abl.items():
        print("  ablation [%s] mode=%s:" % (k, ab["mode"]))
        for p in ab["per_offset"]:
            print("    off %d  ctl(bat %.2f pre %.2f can %.2f) abl(bat %.2f pre %.2f can %.2f)"
                  "  d(%.2f, %.2f, %.2f)  curves_equal=%s" % (
                  p["offset"], p["control"]["battery"], p["control"]["stress_pre"],
                  p["control"]["canon"], p["ablated"]["battery"], p["ablated"]["stress_pre"],
                  p["ablated"]["canon"], p["delta_battery"], p["delta_stress_pre"],
                  p["delta_canon"], p["curves_equal"]))
        print("    deltas battery=%s stress=%s  signs battery=%s stress=%s  unlock=%s" %
              (ab["deltas"]["battery"], ab["deltas"]["stress_pre"],
               ab["signs"]["battery"], ab["signs"]["stress_pre"], ab["unlock_evidence"]))
    print("report -> " + REPORT)
    print("OK_T2_EXP")


if __name__ == "__main__":
    main()
