# -*- coding: utf-8 -*-
"""
nn_continuum.python.p0_stats - P0: multi-seed reruns of deep-pipeline-level training.

Existing run_deep_pipeline has no seed arg and caches in _CACHE2, so we use
p0_common.param_deep_pipeline (a copy of its body) parameterized on CEM rng seeds
(shallow base 31 / deep base 41 / adapt base 99 each + offset), fixed train-profile
randomization seed 123, battery seed 77, fixed eval/guard seeds, and a reduced quick
budget horizon=80, pop=10, epochs=5, adapt_epochs=3, n_jit=3, n_rand=4.

8 seed offsets -> baseline/shallow/deep battery + stress pre/post, report mean+/-std;
deep-vs-shallow battery paired tests (scipy wilcoxon + ttest_rel) at two granularities:
(a) per-run battery mean reward (n=8); (b) per-spec 3-seed mean (n=8x8=64).
Compare with the original single quick numbers (weights/deep_summary.json).

Run: python p0_stats.py [--offsets 0,1,2,...] [--serial]
Output: weights/p0_report_quick.json (multi_seed section; merged with other P0 scripts)
Self-check: exit code 0 and prints OK_P0_STATS
"""
from __future__ import annotations
import os, json, time, argparse
import numpy as np
from scipy import stats

import p0_common as pc

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights")
REPORT = os.path.join(WEIGHTS, "p0_report_quick.json")

KEYS = ["baseline_battery", "shallow_battery", "deep_battery", "shallow_canon",
        "deep_canon", "baseline_test", "shallow_stress",
        "unseen_before_adapt", "unseen_after_adapt"]


def _run_offset(offset):
    t0 = time.time()
    s = pc.param_deep_pipeline(offset=int(offset))
    s["_seconds"] = time.time() - t0
    return s


def _load_report():
    if os.path.exists(REPORT):
        with open(REPORT, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _save_report(report):
    os.makedirs(WEIGHTS, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)


def _fmt_ms(xs, nd=2):
    a = np.asarray(xs, float)
    return {"mean": round(float(a.mean()), nd), "std": round(float(a.std(ddof=1)), nd),
            "min": round(float(a.min()), nd), "max": round(float(a.max()), nd),
            "n": int(len(a))}


def _paired(xs, ys, label):
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    d = xs - ys
    try:
        w = stats.wilcoxon(xs, ys)
        wp = float(w.pvalue)
        wstat = float(w.statistic)
    except Exception as exc:  # zero differences -> degenerate
        wp, wstat = float("nan"), float("nan")
        print("wilcoxon warn", label, exc)
    tt = stats.ttest_rel(xs, ys)
    cohend = float(d.mean() / (d.std(ddof=1) + 1e-12))
    return {"label": label, "n": int(len(xs)),
            "wilcoxon_stat": wstat, "wilcoxon_p": wp,
            "ttest_stat": float(tt.statistic), "ttest_p": float(tt.pvalue),
            "cohens_d": round(cohend, 4),
            "mean_x": float(xs.mean()), "mean_y": float(ys.mean()),
            "mean_diff": float(d.mean()), "std_diff": float(d.std(ddof=1))}


def _spec_means(run, which):
    rows = {}
    for it in run["battery_detail"][which]:
        rows.setdefault(it["spec_idx"], []).append(it["reward"])
    return {k: float(np.mean(v)) for k, v in rows.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offsets", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--serial", action="store_true")
    a = ap.parse_args()
    offsets = [int(x) for x in a.offsets.split(",") if x.strip() != ""]
    t_all = time.time()

    runs = []
    if a.serial or len(offsets) == 1:
        for off in offsets:
            runs.append(_run_offset(off))
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        nw = min(len(offsets), 8)
        with ctx.Pool(nw) as pool:
            runs = pool.map(_run_offset, offsets)

    runs.sort(key=lambda s: s["offset"])

    multi = {}
    for k in KEYS:
        vals = [r[k] for r in runs]
        multi[k] = _fmt_ms(vals)
    multi["adapt_guard_used"] = [bool(r["adapt_guard_used"]) for r in runs]

    deep_mean = [r["deep_battery"] for r in runs]
    sh_mean = [r["shallow_battery"] for r in runs]
    pv_run = _paired(deep_mean, sh_mean, "deep_vs_shallow_battery_mean_per_run")
    deep_sp = np.array([v for r in runs for v in _spec_means(r, "deep").values()])
    sh_sp = np.array([v for r in runs for v in _spec_means(r, "shallow").values()])
    pv_spec = _paired(deep_sp, sh_sp, "deep_vs_shallow_battery_per_spec_3seed_mean")

    run_table = []
    for r in runs:
        row = {"offset": r["offset"], "seconds": round(r["_seconds"], 1)}
        for k in KEYS:
            row[k] = round(r[k], 3)
        row["adapt_guard_used"] = bool(r["adapt_guard_used"])
        row["deltas"] = r["deltas"]
        run_table.append(row)

    orig = None
    op = os.path.join(WEIGHTS, "deep_summary.json")
    if os.path.exists(op):
        with open(op, "r", encoding="utf-8") as fh:
            orig = json.load(fh)
    compare = None
    if orig is not None:
        o0 = run_table[0]
        compare = {
            "note": "original quick used pop14/epochs6/horizon100/adapt4 and evaluate() "
                    "which folds same-named battery specs (spec_name dict key); this P0 run "
                    "uses pop10/epochs5/horizon80/adapt3 and evaluates all 8 specs x 3 seeds.",
            "orig_cfg": orig.get("cfg"),
            "orig_quick": {k: orig.get(k) for k in
                           ["baseline_battery", "shallow_battery", "deep_battery",
                            "deep_canon", "shallow_canon"]} | {
                "stress_pre": orig["unseen_before_adapt"]["reward"],
                "stress_post": orig["unseen_after_adapt"]["reward"]},
            "this_offset0": {k: o0[k] for k in
                             ["baseline_battery", "shallow_battery", "deep_battery",
                              "deep_canon", "shallow_canon"]} | {
                "stress_pre": o0["unseen_before_adapt"], "stress_post": o0["unseen_after_adapt"]},
            "multi_seed_mean": {k: multi[k]["mean"] for k in
                                ["baseline_battery", "shallow_battery", "deep_battery",
                                 "shallow_canon", "deep_canon",
                                 "unseen_before_adapt", "unseen_after_adapt"]},
            "multi_seed_std": {k: multi[k]["std"] for k in
                               ["baseline_battery", "shallow_battery", "deep_battery",
                                "shallow_canon", "deep_canon",
                                "unseen_before_adapt", "unseen_after_adapt"]},
        }

    report = _load_report()
    report["multi_seed"] = {
        "offsets": offsets,
        "cfg": runs[0]["cfg"],
        "elapsed_seconds": round(time.time() - t_all, 1),
        "metrics_mean_std": multi,
        "per_run": run_table,
        "deep_vs_shallow": {"per_run_mean": pv_run, "per_spec_3seed_mean": pv_spec},
        "comparison_with_original_quick": compare,
    }
    _save_report(report)

    print("== P0 stats: %d offsets, %.1f s ==" % (len(runs), time.time() - t_all))
    for k in ["baseline_battery", "shallow_battery", "deep_battery",
              "deep_canon", "unseen_before_adapt", "unseen_after_adapt"]:
        m = multi[k]
        print("  %-20s mean=%+8.2f  std=%.2f  [min %+.2f, max %+.2f]" %
              (k, m["mean"], m["std"], m["min"], m["max"]))
    dv = np.array([r["deltas"]["deep_vs_shallow_battery"] for r in runs])
    print("  deltas mean: deep_vs_baseline %+.2f | deep_vs_shallow %+.2f (std %.2f) | adapt_gain %+.2f" % (
        np.mean([r["deltas"]["deep_vs_baseline_battery"] for r in runs]),
        np.mean(dv), np.std(dv, ddof=1),
        np.mean([r["deltas"]["adapt_gain"] for r in runs])))
    print("  deep-vs-shallow battery per-run mean (n=%d): wilcoxon p=%.4g ttest p=%.4g cohen d=%+.3f" % (
        pv_run["n"], pv_run["wilcoxon_p"], pv_run["ttest_p"], pv_run["cohens_d"]))
    print("  deep-vs-shallow battery per-spec 3-seed mean (n=%d): wilcoxon p=%.4g ttest p=%.4g" % (
        pv_spec["n"], pv_spec["wilcoxon_p"], pv_spec["ttest_p"]))
    if compare is not None:
        print("  orig quick: base=%+.2f sh=%+.2f dp=%+.2f | pre=%+.2f post=%+.2f" % (
            orig["baseline_battery"], orig["shallow_battery"], orig["deep_battery"],
            orig["unseen_before_adapt"]["reward"], orig["unseen_after_adapt"]["reward"]))
        print("  our offset0: base=%+.2f sh=%+.2f dp=%+.2f | pre=%+.2f post=%+.2f" % (
            o0["baseline_battery"], o0["shallow_battery"], o0["deep_battery"],
            o0["unseen_before_adapt"], o0["unseen_after_adapt"]))
    print("OK_P0_STATS")


if __name__ == "__main__":
    main()
