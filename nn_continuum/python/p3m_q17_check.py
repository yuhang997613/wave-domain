# -*- coding: utf-8 -*-
"""p3m_q17_check — P3-A 体制1 数值验证 (修正版): 区分两种器件误差。
器件A 纯量化: 每段精确旋转矩阵 → Q1.7 逐元素量化 (qtm_dual.to_q17)。
器件B 主轴QQ: 旋转被约束为绕坐标轴 (当前 qtm_dual.QQ 语义)。
测量 1-fid vs N (弦→N 段测地 token)。"""
import os, json
import numpy as np
import bloch_string as bs
import qtm_dual as qd

def apply_quantized(d, toks):
    for t in toks:
        u = t["U"]
        mq = [[(qd.to_q17(u[i, j].real), qd.to_q17(u[i, j].imag)) for j in range(2)] for i in range(2)]
        d._apply_matrix(mq)

def run_check(n_seq: int = 30, n_list=(8, 16, 32, 64, 128), seed: int = 11):
    rng = np.random.default_rng(seed)
    dev_a = {int(n): [] for n in n_list}
    dev_b = {int(n): [] for n in n_list}
    for _ in range(n_seq):
        gates = []
        for _g in range(int(rng.integers(2, 6))):
            axis = rng.normal(size=3)
            axis = axis / (np.linalg.norm(axis) + 1e-300)
            ang = float(rng.uniform(0.3, 2.2))
            gates.append(bs.axis_angle_to_unitary(axis, ang))
        psi_ref = np.array([1.0 + 0j, 0.0j])
        for u in gates:
            psi_ref = bs.normalize(u @ psi_ref)
        s = bs.BlochString.from_gates(gates)
        for n in n_list:
            toks = s.to_gate_tokens(int(n))
            # 器件A: 纯 Q1.7 量化 (精确轴角 → 定点矩阵)
            d = qd.DiscreteInterp()
            apply_quantized(d, toks)
            pa = bs.normalize(d.state_f())
            loss_a = 1.0 - float(np.abs(np.vdot(psi_ref, pa)) ** 2)
            dev_a[int(n)].append(loss_a)
            # 器件B: 主轴 QQ (轴约束)
            d2 = qd.DiscreteInterp()
            for t in toks:
                dom = int(np.argmax(np.abs(t["axis"])))
                d2.apply({"op": "qq", "axis": dom, "angle": float(t["angle"])})
            pb = bs.normalize(d2.state_f())
            loss_b = 1.0 - float(np.abs(np.vdot(psi_ref, pb)) ** 2)
            dev_b[int(n)].append(loss_b)
    def agg(dic):
        return {int(k): float(np.mean(v)) for k, v in dic.items()}
    ma, mb = agg(dev_a), agg(dev_b)
    ks = sorted(ma.keys())
    slope_a = float(np.log(ma[ks[-1]] / max(ma[ks[0]], 1e-15)) / np.log(ks[-1] / ks[0])) if ma[ks[0]] > 1e-15 else None
    return {"deviceA_quantize_mean_loss": ma, "deviceB_axisQQ_mean_loss": mb,
            "slope_A_loglog": slope_a}

if __name__ == "__main__":
    res = run_check()
    print("A 纯量化 mean loss:", {k: "%.2e" % v for k, v in res["deviceA_quantize_mean_loss"].items()}, "slope:", res["slope_A_loglog"])
    print("B 主轴QQ mean loss:", {k: "%.2e" % v for k, v in res["deviceB_axisQQ_mean_loss"].items()})
    w = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights", "p3m_q17.json")
    json.dump(res, open(w, "w", encoding="utf-8"), indent=1)
    print("saved", w)