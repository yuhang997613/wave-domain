# -*- coding: utf-8 -*-
"""
nn_continuum — 全套验证 V1..V10
运行: python verify.py   (在 python/ 目录内; V10 需要 ../rust/rust_out.json, 由 run_verify.ps1 先生成)
"""
from __future__ import annotations
import os, sys, json, traceback
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bloch_string as bs
import phenomenology as ph
import wavefield as wf
import complex_act as ca
import kernel_os as ko
import qtm_dual as qd
import toolchain as tc
import selfref as sref
import weave_check as wv

RESULTS = []

def check(name: str, ok: bool, detail: str = "", metric=None):
    RESULTS.append({"v": name, "ok": bool(ok), "detail": detail, "metric": metric})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

def main():
    # ---------- V1 弦/布洛赫球连续化: 门→弦→采样门 往返不动点 ----------
    try:
        r = bs.roundtrip_fidelity(bs.demo_gates(), n_seg=32)
        check("V1 弦连续化往返", r["ok"] and r["fidelity"] > 0.9999,
              f"fidelity={r['fidelity']:.8f} arc={r['arc_len']:.3f} tokens={r['n_tokens']}", r)
    except Exception as e:
        check("V1 弦连续化往返", False, traceback.format_exc(limit=2).splitlines()[-1])

    # ---------- V2 象驱动: Rabi π 脉冲 + 各域驱动统计唯 ----------
    try:
        rabi = ph.drive_stats(ph.DriveSpec.rabi(np.pi))
        flux = ph.drive_stats(ph.DriveSpec.flux_sweep())
        pho = ph.drive_stats(ph.DriveSpec.photonic(850.0))
        tun = ph.drive_stats(ph.DriveSpec.tunnel())
        ok = abs(rabi["p1"] - 1.0) < 1e-4 and abs(flux["p1"]) < 1e-4 and abs(tun["p1"]) < 1e-4
        check("V2 唯象驱动", ok,
              f"rabi_p1={rabi['p1']:.6f} flux_p1={flux['p1']:.6f} pho_p1={pho['p1']:.6f} tun_p1={tun['p1']:.6f}",
              {"rabi": rabi, "flux": flux, "photonic": pho, "tunnel": tun})
    except Exception as e:
        check("V2 唯象驱动", False, traceback.format_exc(limit=2).splitlines()[-1])

    # ---------- V3 多维多像泛域波场 ----------
    try:
        d = wf.wave_pipeline_demo()
        ok = abs(d["energy1"] - 1.0) < 1e-9 and d["q_amp_peak"] > 0.05
        check("V3 泛域波场", ok,
              f"E0={d['energy0']:.4f} E1={d['energy1']:.6f} coh={d['coherence']:.4f} shape={d['shape']}", d)
    except Exception as e:
        check("V3 泛域波场", False, traceback.format_exc(limit=2).splitlines()[-1])

    # ---------- V4 c----------
    try:
        suite = ca.activation_suite_demo()
        px = ca.pixel_demo(k=12)
        ok = (px["gain_vs_uniform"] > 2.0 and px["gain_vs_initial"] > 2.5
              and suite["modrelu"]["norm_ratio"] > 0.5)
        check("V4 复域激活/不定像元", ok,
              f"capture: drift={px['capture_drifted']:.3f} uniform={px['capture_uniform']:.3f} "
              f"gain_vs_uniform={px['gain_vs_uniform']:.2f}x", {"act": suite, "pixels": px})
    except Exception as e:
        check("V4 复域激活/不定像元", False, traceback.format_exc(limit=2).splitlines()[-1])

    # ---------- V5 连续动态 AI kernel-OS: 流式调度 + PI 调控 ----------
    try:
        d = ko.demo_run()
        ok = (d["missed"] == 0 and d["served"] >= 30 and d["err_final"] <= 0.03
              and 0.05 < d["gain_final"] < 4.0)
        check("V5 连续 kernel-OS", ok,
              f"served={d['served']} missed={d['missed']} err_final={d['err_final']} "
              f"gain {d['gain_trace'][0]}→{d['gain_final']} mean={d['stream_q_mean']}", d)
    except Exception as e:
        check("V5 连续 kernel-OS", False, traceback.format_exc(limit=2).splitlines()[-1])

    # ---------- V6 QTM 双解释: 离散/连续解耦 + 互通一致性 ----------
    try:
        h = qd.experiment_h()
        xp = qd.experiment_x_pi()
        ok = h["ok"] and xp["ok"] and abs(h["p1_discrete"] - 0.5) < 0.03
        check("V6 QTM 双解释互通", ok,
              f"H: p1_d={h['p1_discrete']:.4f} p1_c={h['p1_continuous']:.4f} fid={h['state_fidelity']:.4f} | "
              f"Xπ: p1_d={xp['p1_discrete_replay']:.4f} p1_c={xp['p1_continuous']:.4f}", {"H": h, "Xpi": xp})
    except Exception as e:
        check("V6 QTM 双解释互通", False, traceback.format_exc(limit=2).splitlines()[-1])

    # ---------- V7 专属加速工具链: nnqs → QSL / QIS 双目标 + 编码 ----------
    try:
        t = tc.Toolchain()
        for src_name, src in [("rabi", tc.RABI_PROG), ("wave", tc.WAVE_PROG)]:
            p = tc.Parser(tc.lex(src)).parse()
            errs = tc.cross_check(p)
            assert not errs, errs
        p = tc.Parser(tc.lex(tc.RABI_PROG)).parse()
        ins = t.lower(p, "qis")
        qsl = t.lower(p, "qsl")
        codes = [x["code"] for x in ins]
        ok = (codes[-1] == 0xFF and 0x50 in codes and 0x38 in codes
              and "fn main" in qsl and len(ins) >= 3)
        check("V7 nnqs→QSL/QIS 工具链", ok,
              f"ins={len(ins)} codes={[hex(c) for c in codes]} qsl_ok={len(qsl)}", {"qis": ins, "qsl": qsl})
    except Exception as e:
        check("V7 nnqs→QSL/QIS 工具链", False, traceback.format_exc(limit=2).splitlines()[-1])

    # ---------- V8 自我指涉内部解耦 ----------
    try:
        r1 = sref.self_parse_roundtrip()
        g = sref.module_dep_graph()
        m = sref.meta_program_run()
        ok = r1["fixed_point"] and not r1["errs"] and g["acyclic"] and m["spec_subset_of_builtin"]
        check("V8 自我指涉解耦", ok,
              f"meta={r1['n_meta']} fixed_point={r1['fixed_point']} acyclic={g['acyclic']} "
              f"spec_qis={m['qis_entries_in_spec']}/{m['qis_entries_in_builtin']}", {"rt": r1, "graph": g, "meta": m})
    except Exception as e:
        check("V8 自我指涉解耦", False, traceback.format_exc(limit=2).splitlines()[-1])

    # ---------- V9 既有资产耦合核对 (只读) ----------
    try:
        w = wv.check_all()
        check("V9 既有资产耦合核对", w["ok"], f"{w['passed']}/{w['total']} 项存在且含关键符号")
    except Exception as e:
        check("V9 既有资产耦合核对", False, traceback.format_exc(limit=2).splitlines()[-1])

    # ---------- V10 跨语言一致性 (Rust↔Python 同一 Rabi π 实验) ----------
    rust_json = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "rust", "rust_out.json"))
    if os.path.exists(rust_json):
        try:
            rj = json.load(open(rust_json, encoding="utf-8"))
            p_py = rabi_p1_python()
            diff = abs(p_py - rj["rabi_pi_pop"])
            ok = diff < 1e-3 and rj.get("self_parse_ok") and rj.get("qtm_dual_ok")
            check("V10 Rust↔Python 跨语言一致性", ok,
                  f"py_p1={p_py:.6f} rs_p1={rj['rabi_pi_pop']:.6f} diff={diff:.2e} "
                  f"rs_selfparse={rj.get('self_parse_ok')} rs_qtm={rj.get('qtm_dual_ok')}", rj)
        except Exception as e:
            check("V10 Rust↔Python 跨语言一致性", False, traceback.format_exc(limit=2).splitlines()[-1])
    else:
        check("V10 Rust↔Python 跨语言一致性", False,
              "rust_out.json 不存在 — 请先 cargo run (run_verify.ps1 会自动完成)")

    # ---------- V11 虚拟多域 PCU 环境健全性 (压力剖面可区分) ----------
    try:
        import pcu_virtual_env as pve
        rows = {}
        for p in pve.PROFILES:
            rows[p] = pve.make_env(p, horizon=60, seed=0).run(None)
        ratios = [rows[p]["miss_ratio"] for p in pve.PROFILES]
        ok = (max(ratios) - min(ratios)) > 0.05 and all(r["completed"] > 5 for r in rows.values())
        detail = " | ".join(p + ": miss=" + format(rows[p]["miss_ratio"], ".2f") for p in pve.PROFILES)
        check("V11 虚拟PCU环境/压力剖面", ok, detail, rows)
    except Exception as e:
        check("V11 虚拟PCU环境/压力剖面", False, traceback.format_exc(limit=2).splitlines()[-1])

    # ---------- V12 波网络训练收益: 争用剖面 vs 基线 ----------
    try:
        import train_wave_scheduler as tws
        s = tws.run_pipeline(quick=True)
        g = s["deltas"]
        ok = (g["contention_reward_gain"] >= 3.0 and g["contention_miss_delta"] >= -0.5
              and s["train_curve"][-1]["best"] >= s["train_curve"][0]["best"] - 20)
        check("V12 波网络训练收益", ok,
              "争用剖面 gain=%+.2f miss_delta=%+.2f epoch %.0f->%.0f" % (
                  g["contention_reward_gain"], g["contention_miss_delta"],
                  s["train_curve"][0]["best"], s["train_curve"][-1]["best"]), s)
    except Exception as e:
        check("V12 波网络训练收益", False, traceback.format_exc(limit=2).splitlines()[-1])

    # ---------- V13 未见压力剖面: 泛化 + 在线自适应微调 ----------
    try:
        s2 = tws.run_pipeline(quick=True)
        b = s2["baseline_test"]["reward"]
        pre = s2["unseen_before_adapt"]["reward"]
        post = s2["unseen_after_adapt"]["reward"]
        g2 = s2["deltas"]
        ok = (g2["adapt_gain"] >= 5.0
              and s2["unseen_after_adapt"]["missed"] <= s2["unseen_before_adapt"]["missed"] + 0.5)
        check("V13 未见剖面自适应", ok,
              "基线=%+.1f 泛化=%+.1f -> 自适应=%+.1f (adapt_gain=%+.2f)" % (b, pre, post, g2["adapt_gain"]), s2)
    except Exception as e:
        check("V13 未见剖面自适应", False, traceback.format_exc(limit=2).splitlines()[-1])
    # ---------- V14 全栈深度特征健全性 ----------
    try:
        import pcu_virtual_env as pve
        import wave_net as wn
        e = pve.make_env("quantum_io", horizon=30, seed=2, deep=True)
        e.run(None)
        f = e._features()
        ring = np.array(e._feat_ring)
        p14 = wn.WaveNetPolicy(n_features=pve.PCUVirtualEnv.F_DEEP, seed=1)
        u = p14.forward(e.state_field(0))
        e2 = pve.make_env("mixed", horizon=10, seed=2, deep=False)
        f2 = e2._features()
        ok = (f.shape == (6, 12) and f2.shape == (6, 7) and ring.std() > 1e-9
              and u.shape == (6,) and np.all(u > 1.0))
        check("V14 全栈深度特征", ok,
              "deep F=12 shape=%s shallow F=7 shape=%s ring_var=%.4f" % (f.shape, f2.shape, ring.std()),
              {"deep_shape": f.shape, "shallow_shape": f2.shape})
    except Exception as e:
        check("V14 全栈深度特征", False, traceback.format_exc(limit=2).splitlines()[-1])

    # ---------- V15 泛化强化: 全栈深度接入 + 剖面随机化 (零样本电池 + stress 自适应) ----------
    try:
        import train_wave_scheduler as tws3
        s3 = tws3.run_deep_pipeline(quick=True)
        d3 = s3["deltas"]
        b15 = s3["baseline_test"]["reward"]
        post15 = s3["unseen_after_adapt"]["reward"]
        pre15 = s3["unseen_before_adapt"]["reward"]
        ok = (d3["deep_vs_baseline_battery"] >= 3.0 and d3["deep_vs_shallow_battery"] >= 0.5
              and (post15 - b15) >= 30.0 and post15 >= pre15 - 2.0)
        check("V15 泛化强化(深度接入+随机化)", ok,
              "零样本电池: 基线=%+.1f 浅=%+.1f 深度=%+.1f (deep-vs-base %+.1f deep-vs-shallow %+.1f) | "
              "stress: 基线=%+.1f 深度泛化=%+.1f 自适应=%+.1f" % (
                  s3["baseline_battery"], s3["shallow_battery"], s3["deep_battery"],
                  d3["deep_vs_baseline_battery"], d3["deep_vs_shallow_battery"],
                  b15, pre15, post15), s3)
    except Exception as e:
        check("V15 泛化强化(深度接入+随机化)", False, traceback.format_exc(limit=2).splitlines()[-1])
    n_ok = sum(1 for r in RESULTS if r["ok"])
    print(f"\n===== nn_continuum verify: {n_ok}/{len(RESULTS)} PASS =====")
    with open(os.path.join(os.path.dirname(__file__), "..", "verify_results.json"), "w", encoding="utf-8") as fh:
        json.dump(RESULTS, fh, ensure_ascii=False, indent=1)
    sys.exit(0 if n_ok == len(RESULTS) else 1)

def rabi_p1_python() -> float:
    spec = ph.DriveSpec.rabi(np.pi)
    psi, _ = ph.evolve(spec, n=512)
    return ph.population_p1(psi)

if __name__ == "__main__":
    main()
