# -*- coding: utf-8 -*-
"""
nn_continuum.python.p0_primitives_seeds - primitives 族 (cols [0,1,2,3]) 多种子确认 (T1)。

在 p0_ablation v2 协议上把 primitives 的 control/ablated 对照扩到 8 个种子偏移:
  seed_bias = 12345 + k*1000, k = 0..7  (k=0 即 v2 原 primitives seed_bias 12345, 用于一致性校验)
  每 (seed, variant): p0_common.param_deep_pipeline(offset=0, seed_bias=bias,
      deep_cols=None (control) 或 [0,1,2,3] (ablated), with_adapt=False,
      pop=8 epochs_sh=epochs_dp=4 horizon=80 n_jit=3 n_rand=4)   -- 与 v2 同预算

记录每种子 ctl/abl 的 battery/stress_pre/canon + deep CEM 曲线末值;
输出逐种子 Δbattery/Δstress_pre/Δcanon 表 + mean±std + 配对检验 (wilcoxon/ttest_rel, p0_stats 风格)。

定级: |Δ| 符号一致 且 p<0.05 -> 稳健; 符号不一致 或 p>=0.1 -> 效应不可靠(据以改写文档标注); 其余 = borderline。

Run: python p0_primitives_seeds.py [--serial]
Output: weights/p0_report_quick.json (新增 primitives_multiseed 段, 其余段不动)
Self-check: exit 0, prints OK_P0_PRIMITIVE_SEEDS
"""
from __future__ import annotations
import os, json, time, argparse
import numpy as np
from scipy import stats

import p0_common as pc

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights")
REPORT = os.path.join(WEIGHTS, "p0_report_quick.json")

COLS = [0, 1, 2, 3]
BASE_BIAS = 12345
KS = list(range(8))
BUDGET = dict(pop=8, epochs=4, horizon=80, adapt_epochs=2, n_jit=3, n_rand=4)


def _load_report():
    if os.path.exists(REPORT):
        with open(REPORT, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _save_report(report):
    os.makedirs(WEIGHTS, exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)


def _run(task):
    k, variant = task
    bias = BASE_BIAS + k * 1000
    cols = None if variant == "ctl" else COLS
    t0 = time.time()
    s = pc.param_deep_pipeline(
        offset=0, seed_bias=bias, deep_cols=cols, with_adapt=False,
        pop=BUDGET["pop"], epochs_sh=BUDGET["epochs"], epochs_dp=BUDGET["epochs"],
        adapt_epochs=BUDGET["adapt_epochs"], n_jit=BUDGET["n_jit"], n_rand=BUDGET["n_rand"],
        horizon=BUDGET["horizon"])
    curve_last = s["deep_curve"][-1]["best"] if s["deep_curve"] else None
    return {
        "k": int(k), "variant": variant, "bias": int(bias),
        "battery": s["deep_battery"], "stress_pre": s["unseen_before_adapt"],
        "canon": s["deep_canon"],
        "shallow_battery": s["shallow_battery"],
        "deep_curve_last_best": (None if curve_last is None else float(curve_last)),
        "seconds": round(time.time() - t0, 1),
    }


def _paired(xs, ys, label):
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    d = xs - ys
    try:
        w = stats.wilcoxon(xs, ys)
        wp, wstat = float(w.pvalue), float(w.statistic)
    except Exception as exc:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", action="store_true")
    a = ap.parse_args()
    t_all = time.time()

    tasks = [(k, v) for k in KS for v in ("ctl", "abl")]
    if a.serial:
        out = [_run(t) for t in tasks]
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ctx.Pool(len(tasks)) as pool:
            out = pool.map(_run, tasks)

    by = {(r["k"], r["variant"]): r for r in out}
    rows = []
    for k in KS:
        c = by[(k, "ctl")]
        x = by[(k, "abl")]
        rows.append({
            "k": k, "bias": c["bias"],
            "ctl": {m: round(c[m], 3) for m in ["battery", "stress_pre", "canon"]},
            "abl": {m: round(x[m], 3) for m in ["battery", "stress_pre", "canon"]},
            "delta_battery": round(c["battery"] - x["battery"], 3),
            "delta_stress_pre": round(c["stress_pre"] - x["stress_pre"], 3),
            "delta_canon": round(c["canon"] - x["canon"], 3),
            "ctl_deep_curve_last": c["deep_curve_last_best"],
            "abl_deep_curve_last": x["deep_curve_last_best"],
            "seconds_ctl": c["seconds"], "seconds_abl": x["seconds"],
        })

    ctl_bat = np.array([r["ctl"]["battery"] for r in rows])
    abl_bat = np.array([r["abl"]["battery"] for r in rows])
    ctl_pre = np.array([r["ctl"]["stress_pre"] for r in rows])
    abl_pre = np.array([r["abl"]["stress_pre"] for r in rows])
    ctl_can = np.array([r["ctl"]["canon"] for r in rows])
    abl_can = np.array([r["abl"]["canon"] for r in rows])
    dv = ctl_bat - abl_bat
    dp_ = ctl_pre - abl_pre
    dc = ctl_can - abl_can

    pv_bat = _paired(ctl_bat, abl_bat, "primitives_ctl_vs_abl_battery")
    pv_pre = _paired(ctl_pre, abl_pre, "primitives_ctl_vs_abl_stress_pre")
    pv_can = _paired(ctl_can, abl_can, "primitives_ctl_vs_abl_canon")

    def _ms(x):
        return {"mean": round(float(x.mean()), 3), "std": round(float(x.std(ddof=1)), 3),
                "min": round(float(x.min()), 3), "max": round(float(x.max()), 3),
                "sign_consistent": bool(np.all(x > 0)) or bool(np.all(x < 0))}

    # 定级 (以 Δbattery 为主指标; Δstress_pre 参照): 符号一致 + p<0.05 -> robust
    sign_consistent = _ms(dv)["sign_consistent"]
    if sign_consistent and pv_bat["ttest_p"] < 0.05 and pv_bat["wilcoxon_p"] < 0.05:
        grade = "robust"
    elif (not sign_consistent) or pv_bat["ttest_p"] >= 0.1 or pv_bat["wilcoxon_p"] >= 0.1:
        grade = "unreliable"
    else:
        grade = "borderline"
    grade = grade + " (sign_consistent=%s, ttest_p=%.3f, wilcoxon_p=%.3f)" % (
        sign_consistent, pv_bat["ttest_p"], pv_bat["wilcoxon_p"])

    section = {
        "budget": BUDGET, "cols": COLS, "seed_biases": [BASE_BIAS + k * 1000 for k in KS],
        "metric_direction_note": "delta = control - ablated; delta>0 means removing primitives hurts (abl worse)",
        "per_seed": rows,
        "summary": {
            "delta_battery": _ms(dv), "delta_stress_pre": _ms(dp_), "delta_canon": _ms(dc),
            "ctl_battery": _ms(ctl_bat), "abl_battery": _ms(abl_bat),
            "ctl_stress_pre": _ms(ctl_pre), "abl_stress_pre": _ms(abl_pre),
        },
        "paired_tests": {"battery": pv_bat, "stress_pre": pv_pre, "canon": pv_can},
        "grade": grade,
        "elapsed_seconds": round(time.time() - t_all, 1),
    }

    report = _load_report()
    report["primitives_multiseed"] = section
    _save_report(report)

    print("== P0 primitives multiseed: %.1f s ==" % (time.time() - t_all))
    print("  %2s %8s | %9s %9s %6s | %9s %9s %6s | %8s %8s %7s" % (
        "k", "bias", "ctl.bat", "ctl.pre", "ctl.can", "abl.bat", "abl.pre", "abl.can",
        "d.bat", "d.pre", "d.can"))
    for r in rows:
        print("  %2d %8d | %+9.2f %+9.2f %6.1f | %+9.2f %+9.2f %6.1f | %+8.3f %+8.3f %7.3f" % (
            r["k"], r["bias"], r["ctl"]["battery"], r["ctl"]["stress_pre"], r["ctl"]["canon"],
            r["abl"]["battery"], r["abl"]["stress_pre"], r["abl"]["canon"],
            r["delta_battery"], r["delta_stress_pre"], r["delta_canon"]))
    print("  delta battery: mean %+.3f std %.3f [%+.2f, %+.2f]  sign_consistent=%s" % (
        dv.mean(), dv.std(ddof=1), dv.min(), dv.max(), _ms(dv)["sign_consistent"]))
    print("  delta stress_pre: mean %+.3f std %.3f | delta canon: mean %+.3f std %.3f" % (
        dp_.mean(), dp_.std(ddof=1), dc.mean(), dc.std(ddof=1)))
    print("  paired tests (battery) wilcoxon p=%.4g ttest p=%.4g cohen d=%+.3f | (stress_pre) wilcoxon p=%.4g ttest p=%.4g" % (
        pv_bat["wilcoxon_p"], pv_bat["ttest_p"], pv_bat["cohens_d"],
        pv_pre["wilcoxon_p"], pv_pre["ttest_p"]))
    print("  grade:", grade)
    print("OK_P0_PRIMITIVE_SEEDS")


if __name__ == "__main__":
    main()