# -*- coding: utf-8 -*-
"""
nn_continuum.python.p1_compare — P1 轨汇总表 → weights/p1_report_quick.json
读取 weights/p1_rl_raw.json + weights/p1_temporal_raw.json, 归并为
{method: {battery_reward, battery_missed, stress_reward, stress_missed,
          final_train_reward, episodes, canon_mean, runs}} 并打印表格。
运行: python p1_compare.py      (exit 0)
"""
from __future__ import annotations
import os, sys, json

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "weights")

METHOD_LABEL = {
    "baseline_edf": "EDF-baseline",
    "cem_mlp_f7": "CEM-MLP-F7",
    "cem_mlp_f12": "CEM-MLP-F12",
    "reinforce_f7": "REINFORCE-F7",
    "reinforce_f12": "REINFORCE-F12",
    "ppo_f12": "PPO-lite-F12",
    "temporal_f12": "REINFORCE-temporal16-F12",
    "temporal_ppo_f12": "PPO-temporal16-F12",
}


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def row(label, d, episodes):
    return {
        "method": label,
        "episodes": episodes,
        "runs": int(d.get("total_runs", episodes)),
        "battery_reward": float(d.get("battery_reward", float("nan"))),
        "battery_missed": float(d.get("battery_missed", float("nan"))),
        "stress_reward": float(d.get("stress_reward", float("nan"))),
        "stress_missed": float(d.get("stress_missed", float("nan"))),
        "final_train_reward": float(d.get("train17_sum", float("nan"))),
        "canon_mean": float(d.get("canon_mean", float("nan"))),
        "wall_s": float(d.get("wall_s", float("nan"))),
    }


def main():
    rl = load(os.path.join(WEIGHTS, "p1_rl_raw.json"))
    tp = load(os.path.join(WEIGHTS, "p1_temporal_raw.json"))
    rows = []
    for key, d in rl.items():
        if key in ("meta",):
            continue
        label = METHOD_LABEL.get(key, key)
        if key == "baseline_edf":
            rows.append({"method": label, "episodes": 0, "runs": 0,
                         "battery_reward": d["battery_reward"], "battery_missed": float("nan"),
                         "stress_reward": d["stress_reward"], "stress_missed": d["stress_missed"],
                         "final_train_reward": float("nan"), "canon_mean": float("nan"),
                         "wall_s": float("nan")})
        else:
            rows.append(row(label, d, d.get("episodes", 0)))
    for key, d in tp.items():
        if not isinstance(d, dict):
            continue
        rows.append(row(METHOD_LABEL.get(key, key), d, d.get("episodes", 0)))
    # 排序: EDF → CEM → RL
    order = {"EDF-baseline": 0, "CEM-MLP-F7": 1, "CEM-MLP-F12": 2,
             "REINFORCE-F7": 3, "REINFORCE-F12": 4, "REINFORCE-temporal16-F12": 5,
             "PPO-temporal16-F12": 6, "PPO-lite-F12": 7}
    rows.sort(key=lambda r: order.get(r["method"], 9))
    header = "%-28s %8s %8s | %10s %8s | %10s %8s | %10s %8s" % (
        "method", "episodes", "runs", "batt_R", "batt_miss", "stress_R", "s_miss",
        "train17", "canon")
    print(header)
    print("-" * len(header))
    for r in rows:
        print("%-28s %8d %8d | %10.2f %8.1f | %10.2f %8.1f | %10.2f %8.2f" % (
            r["method"], r["episodes"], r["runs"],
            r["battery_reward"], r["battery_missed"],
            r["stress_reward"], r["stress_missed"],
            r["final_train_reward"], r["canon_mean"]))
    summary = {"methods": rows, "meta": rl.get("meta", {})}
    out = os.path.join(WEIGHTS, "p1_report_quick.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print("\n-> %s" % out)


if __name__ == "__main__":
    main()
    sys.exit(0)
