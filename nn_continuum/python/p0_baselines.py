# -*- coding: utf-8 -*-
"""
nn_continuum.python.p0_baselines - standard scheduler baselines on a bigger battery.

Grid:
  battery: make_battery(77, 24) - 24 unseen profiles x seeds (0,1,2), horizon 100
  canon  : 5 canonical train profiles x seeds 0..4, horizon 100
  difficulty tiers: the 24 battery specs are bucketed by the EDF baseline miss_ratio
  (terciles -> easy/mid/hard), then mean reward per policy per tier is reported.

Policies (all reduce to a mult(D,) per tick; EDF = env.run(None)):
  edf          : baseline urgency 1 -> pure earliest-deadline with affinity
  value_edf    : mult = 1 + 0.5*(4*head_value_feat + 1); head_value_feat =
                 state_field.real[d,4] (feature col 4 = head_job.value/4, 0 if empty)
                 => higher-value head jobs get larger mult -> dispatched earlier,
                 approximating score = deadline/value.
  lpt_proxy    : longest-queue proxy for LPT: mult = 1 + 0.3*(6*state_field.real[d,0])
                 (feature col 0 = qlen/6). HONEST CAVEAT: the head job's remaining work
                 is NOT observable in the state field; the queue length is used as a
                 proxy for queue pressure / implied work.
  random_urgen : mult ~ U[0.6, 2.6] per domain per tick, fixed rng seed.
  uniform2     : mult = 2.0 everywhere (constant multiplicative urgency).
  deep_ref     : zero-shot trained deep F12 policy loaded from
                 weights/wave_policy_deep_quick.npz (reference ceiling; it was trained
                 with the original bigger quick budget pop14/epochs6/horizon100).

Run: python p0_baselines.py [--serial]
Output: weights/p0_report_quick.json (baselines section merged)
Self-check: exit 0, prints OK_P0_BASELINES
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
CANON = ve.TRAIN_PROFILES
RANDOM_SEED = 20240713


class ValueEDF:
    name = "value_edf"

    def forward(self, x):
        x = np.asarray(x, dtype=complex)
        hv = x.real[:, 4]                      # head_value feature (value/4), 0 if empty
        return 1.0 + 0.5 * (4.0 * hv + 1.0)


class LPTProxy:
    """LPT-ish via queue-length proxy (head work unobservable from state)."""
    name = "lpt_proxy"

    def forward(self, x):
        x = np.asarray(x, dtype=complex)
        qlen = 6.0 * x.real[:, 0]              # feature 0 = qlen/6
        return 1.0 + 0.3 * qlen


class RandomUrgency:
    name = "random_urgen"

    def __init__(self, seed=RANDOM_SEED):
        self.rng = np.random.default_rng(seed)

    def forward(self, x):
        n = np.asarray(x).shape[0]
        return self.rng.uniform(0.6, 2.6, n)


class Uniform2:
    name = "uniform2"

    def forward(self, x):
        n = np.asarray(x).shape[0]
        return np.full(n, 2.0)


def _load_report():
    if os.path.exists(REPORT):
        with open(REPORT, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _save_report(report):
    os.makedirs(WEIGHTS, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)


def _agg(stats):
    return {k: round(float(np.mean([s[k] for s in stats])), 3)
            for k in ["reward", "missed", "miss_ratio", "completed", "util", "throttled"]}


def _load_deep_ref():
    prog = pc._load_prog()
    dp, _ = wn.build_from_program(prog, n_features=ve.PCUVirtualEnv.F_DEEP, seed=2)
    npz = np.load(os.path.join(WEIGHTS, "wave_policy_deep_quick.npz"))
    dp.set_params(npz["theta"])
    return dp


def _eval_baseline(task):
    """task = (name, policy|None|deep_flag) -> row with battery agg + per-spec means."""
    name, policy, deep = task
    battery = ve.make_battery(77, 24)
    b_stats = pc.eval_flat(policy, battery, seeds=(0, 1, 2), horizon=100, deep=deep)
    c_stats = pc.eval_flat(policy, CANON, seeds=(0, 1, 2, 3, 4), horizon=100, deep=deep)
    b_agg = _agg(b_stats)
    c_agg = _agg(c_stats)
    per = {}
    for s in b_stats:
        per.setdefault(s["spec_idx"], []).append(s)
    spec_rows = [{"spec_idx": k, "reward": round(float(np.mean([q["reward"] for q in v])), 3),
                  "miss_ratio": round(float(np.mean([q["miss_ratio"] for q in v])), 4),
                  "name": v[0]["spec_name"]} for k, v in per.items()]
    return {"name": name, "deep": bool(deep),
            "battery": b_agg,
            "battery_miss_ratio": round(float(np.mean([s["miss_ratio"] for s in b_stats])), 4),
            "canon": c_agg, "battery_specs": spec_rows}


def _tier_buckets(edf_row):
    misses = np.array([s["miss_ratio"] for s in edf_row["battery_specs"]])
    if len(np.unique(misses)) > 1:
        lo, hi = np.quantile(misses, [1.0 / 3.0, 2.0 / 3.0])
    else:
        lo = hi = float(misses[0]) + 1e-9
    labels = []
    for m in misses:
        if m <= lo:
            labels.append("easy")
        elif m <= hi:
            labels.append("mid")
        else:
            labels.append("hard")
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", action="store_true")
    a = ap.parse_args()
    t_all = time.time()

    tasks = [
        ("edf", None, False),
        ("value_edf", ValueEDF(), False),
        ("lpt_proxy", LPTProxy(), False),
        ("random_urgen", RandomUrgency(), False),
        ("uniform2", Uniform2(), False),
        ("deep_ref", _load_deep_ref(), True),
    ]

    if a.serial:
        rows = [_eval_baseline(t) for t in tasks]
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(len(tasks)) as pool:
            rows = pool.map(_eval_baseline, tasks)

    edf_row = next(r for r in rows if r["name"] == "edf")
    tier_of = _tier_buckets(edf_row)
    tier_names = ["easy", "mid", "hard"]
    for r in rows:
        d = {tn: [] for tn in tier_names}
        for spec, tn in zip(r["battery_specs"], tier_of):
            d[tn].append(spec["reward"])
        r["battery_tiers"] = {tn: (round(float(np.mean(v)), 3) if v else None)
                              for tn, v in d.items()}

    report_rows = []
    for r in rows:
        report_rows.append({k: r[k] for k in ["name", "deep", "battery", "canon",
                                              "battery_tiers", "battery_miss_ratio"]})

    report = _load_report()
    report["baselines"] = {
        "cfg": {"battery": "make_battery(77,24) x seeds(0,1,2) horizon100 (72 runs)",
                "canon": "5 train profiles x seeds(0..4) horizon100 (25 runs)",
                "tiers": "24 battery specs bucketed by EDF miss_ratio terciles -> easy/mid/hard",
                "deep_ref_note": "weights/wave_policy_deep_quick.npz theta (original "
                                 "quick budget pop14/epochs6/h100; zero-shot, pre-adapt)"},
        "rows": report_rows,
        "elapsed_seconds": round(time.time() - t_all, 1),
    }
    misses = np.array([s["miss_ratio"] for s in edf_row["battery_specs"]])
    if len(np.unique(misses)) > 1:
        lo, hi = np.quantile(misses, [1.0 / 3.0, 2.0 / 3.0])
    else:
        lo = hi = float(misses[0]) + 1e-9
    report["baselines"]["tier_boundaries"] = {
        "easy_leq": float(lo), "mid_leq": float(hi),
        "min": float(misses.min()), "max": float(misses.max())}
    _save_report(report)

    print("== P0 baselines: %.1f s ==" % (time.time() - t_all))
    print("  %-13s | %-9s | %-9s | %-9s || %-9s | %-9s | %-9s" % (
        "policy", "batt.R", "batt.miss", "batt.util", "canon.R", "canon.miss", "canon.util"))
    for r in rows:
        print("  %-13s | %+9.2f | %-9s | %-9s || %+9.2f | %-9s | %-9s" % (
            r["name"], r["battery"]["reward"], r["battery_miss_ratio"],
            r["battery"]["util"], r["canon"]["reward"], r["canon"]["miss_ratio"],
            r["canon"]["util"]))
    print("  tier means (battery reward):")
    print("  %-13s | %8s | %8s | %8s" % ("policy", "easy", "mid", "hard"))
    for r in rows:
        t = r["battery_tiers"]
        print("  %-13s | %8s | %8s | %8s" % (r["name"],
              "%.2f" % t["easy"] if t["easy"] is not None else "-",
              "%.2f" % t["mid"] if t["mid"] is not None else "-",
              "%.2f" % t["hard"] if t["hard"] is not None else "-"))
    print("OK_P0_BASELINES")


if __name__ == "__main__":
    main()
