# -*- coding: utf-8 -*-
"""p3m_chord_check — P3-A 交叉检验: 弦(线性)代弧插值 → 逐段旋转的保真度损失与 N 关系。
测地采样理想算术误差≈0 (见 docs/P3_SAMPLING_BOUND_DERIVATION.md §2a); 此处验证体制2:
弦代弧 ⇒ 每段 O(l^3) ⇒ 累积 1-fid ≤ C·L^3/N^2 幂律。"""
import os, json
import numpy as np
import bloch_string as bs

def chord_approx_tokens(pts):
    """每段锚点 (va,vb) 用弦中点 vc=(va+vb)/|..| 二分: 先转 va->vc 再 vc->vb。
    两段乘积与直接 va->vb 最短旋转之差 = 弦代弧误差 (O(段弧长^3))。"""
    toks = []
    for i in range(len(pts) - 1):
        va = np.asarray(pts[i], float)
        vb = np.asarray(pts[i + 1], float)
        vc = va + vb
        n = np.linalg.norm(vc)
        if n < 1e-9:
            vc = np.array([1.0, 0.0, 0.0])
        else:
            vc = vc / n
        _, _, u1 = bs.unitary_between(va, vc)
        _, _, u2 = bs.unitary_between(vc, vb)
        toks.append(u2 @ u1)
    return toks

def run_check(n_seq: int = 40, n_seg_list=(8, 16, 32, 64, 128), seed: int = 5):
    rng = np.random.default_rng(seed)
    max_loss = {int(n): 0.0 for n in n_seg_list}
    c_vals = []
    l_list = []
    for _ in range(n_seq):
        gates = []
        for _g in range(int(rng.integers(2, 6))):
            axis = rng.normal(size=3)
            axis = axis / (np.linalg.norm(axis) + 1e-300)
            ang = float(rng.uniform(0.3, 2.2))
            gates.append(bs.axis_angle_to_unitary(axis, ang))
        s = bs.BlochString.from_gates(gates)
        L = s.length()
        l_list.append(L)
        psi_ref = np.array([1.0 + 0j, 0.0j])
        for u in gates:
            psi_ref = bs.normalize(u @ psi_ref)
        for n in n_seg_list:
            pts = s.uniform_samples(int(n))
            toks = chord_approx_tokens(pts)
            psi = np.array([1.0 + 0j, 0.0j])
            for t in toks:
                psi = bs.normalize(t @ psi)
            loss = 1.0 - float(np.abs(np.vdot(psi_ref, psi)) ** 2)
            if loss > max_loss[int(n)]:
                max_loss[int(n)] = loss
            if loss > 1e-12:
                c_vals.append(loss * (int(n) ** 2) / (L ** 3 + 1e-12))
    c_star = float(np.quantile(c_vals, 0.95)) if c_vals else 0.0
    # log-log 斜率 (N 翻倍损失应 ~ ÷4)
    ks = sorted(max_loss.keys())
    slope = None
    if len(ks) >= 2 and max_loss[ks[0]] > 0 and max_loss[ks[-1]] > 0:
        slope = float(np.log(max_loss[ks[0]] / max_loss[ks[-1]]) / np.log(ks[-1] / ks[0]))
    return {"max_loss": {k: float(v) for k, v in max_loss.items()},
            "c_star_p95": c_star, "n_c": len(c_vals),
            "l_range": [float(min(l_list)), float(max(l_list))], "loglog_slope": slope}

if __name__ == "__main__":
    res = run_check()
    print("max_loss(1-fid) per N:", {k: ("%.2e" % v) for k, v in res["max_loss"].items()})
    print("C* p95: %.3f  L range: %.2f..%.2f  loglog slope: %s" % (
          res["c_star_p95"], res["l_range"][0], res["l_range"][1],
          ("%.2f" % res["loglog_slope"]) if res["loglog_slope"] else None))
    w = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "p3m_chord.json")
    os.makedirs(os.path.dirname(w), exist_ok=True)
    json.dump(res, open(w, "w", encoding="utf-8"), indent=1)
    print("saved", w)