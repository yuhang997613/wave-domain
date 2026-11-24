# -*- coding: utf-8 -*-
"""
nn_continuum.python.qtm_dual — QTM 独立 qubit 调度: 离散/连续双解释解耦与互通
(QTM: Quantum Token Machine — 对齐既有 qtm_core.v / qtm_gates.v / qis_pcu_v3.v)

原则: 同一逻辑 qubit 由 QTM 独立持有"两个解耦的解释器状态":
  离散解释 (discrete):  QIS 语义 —— token 流 {gate_sel 或 QQ 旋转}, Q1.7 定点复算术
                       (镜像 qtm_gates.v 2×2 复门 ROM 与 dewdrop 量化 CU)
  连续解释 (continuous): 弦/驱动语义 —— 布洛赫弦 + 唯象驱动 ODE (phenomenology.py)

解耦 (decoupling): 两个解释器各有独立语义表与状态, 互不依赖:
   · 离散语义不需要任何 ODE/弦概念;
   · 连续语义不需要任何指令码/定点概念。
互通 (interop): 仅经 QTM 的两座显式桥:
   · continuize: 离散态 → 弦 (门序列变成布洛赫弦)
   · discretize: 弦/连续驱动 → 离散 token (测地分段 → QQ/EMQ 旋转 token)
桥存在 ⟺ 保真度契约: 两解释器对同一实验的测量统计 |Δp1| ≤ tol
(Q1.7 定点化是离散侧唯一误差源, 连续侧为 RK4 误差, 均 ≤ 1e-2 级)

调度: QTM 把 qubit 槽位 (slot) 分配到域通道 (lane), 双流各自独立推进,
     测量/桥接点由 QTM 仲裁 —— 与 rtl/cn_qtm_sched.v 同构。
"""
from __future__ import annotations
import numpy as np
from bloch_string import (BlochString, bloch_to_state, state_to_bloch,
                          axis_angle_to_unitary, apply_tokens, normalize)
import phenomenology as ph

# ---------- Q1.7 定点 (镜像 qtm_gates.v: 0x7F≈+1.0, 0x80≈-1.0, 8-bit) ----------

def to_q17(x: float) -> int:
    """float → Q1.7 定点 8-bit 有符号 (补码), 饱和"""
    v = int(round(x * 128.0))
    return max(-128, min(127, v))

def from_q17(q: int) -> float:
    return q / 128.0

def q17_mul(a: int, b: int) -> int:
    """Q1.7 × Q1.7 → Q1.7 (镜像 16-bit 中间量取高 8 位舍入)"""
    return to_q17((a * b) / 128.0)

def q17_matvec(M, ar: int, ai: int, br: int, bi: int):
    """2×2 定点复矩阵 × 定点复向量 (flat 4-tuple 状态; 和先累加后单次舍入 —
    镜像 dewdrop 乘累加语义, 避免逐乘双舍入误差累积)"""
    (m00r, m00i), (m01r, m01i) = M[0]
    (m10r, m10i), (m11r, m11i) = M[1]
    a0 = m00r * ar - m00i * ai + m01r * br - m01i * bi
    a1 = m00r * ai + m00i * ar + m01r * bi + m01i * br
    b0 = m10r * ar - m10i * ai + m11r * br - m11i * bi
    b1 = m10r * ai + m10i * ar + m11r * bi + m11i * br
    # a0..b1 为 Q2.14 定点整数 (×1/16384); to_q17 期望实数 → ÷16384
    return (to_q17(a0 / 16384.0), to_q17(a1 / 16384.0),
            to_q17(b0 / 16384.0), to_q17(b1 / 16384.0))

# ---------- 门 ROM (镜像 qtm_gates.v gate_sel 语义; 仅用其前几个) ----------
GATE_ROM = {
    "I": np.array([[1, 0], [0, 1]], dtype=complex),
    "H": np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
GATE_SEL = {"I": 0, "H": 1, "X": 2, "Y": 3, "Z": 4}   # 与 qtm_gates.v case 对齐

def gate_q17(name: str):
    """门 → Q1.7 定点矩阵 (8-bit), 验证离散解释误差源"""
    U = GATE_ROM[name]
    return [[(to_q17(U[i, j].real), to_q17(U[i, j].imag)) for j in range(2)] for i in range(2)]

# ---------- 两个解耦的解释器 ----------

class DiscreteInterp:
    """离散解释器: QIS 语义, Q1.7 定点。
    state = (ar, ai, br, bi) 平坦四元组; token: dict(op='gate',name=...) | dict(op='qq',axis,angle)"""

    def __init__(self):
        self.psi = (to_q17(1.0), 0, 0, 0)   # |0⟩ 定点
        self.ops = 0

    def reset(self):
        self.psi = (to_q17(1.0), 0, 0, 0)

    def _apply_matrix(self, M):
        self.psi = q17_matvec(M, *self.psi)

    def apply(self, tok: dict):
        if tok["op"] == "gate":
            self._apply_matrix(gate_q17(tok["name"]))
        elif tok["op"] == "qq":
            axis = tok["axis"]
            a = float(tok["angle"])          # 弧度: 绕 axis 的旋转角 (QQ 语义)
            if axis == 2:
                R = np.array([[np.exp(-1j * a / 2), 0], [0, np.exp(1j * a / 2)]])
            elif axis == 0:
                c, s = np.cos(a / 2), np.sin(a / 2)
                R = np.array([[c, -1j * s], [-1j * s, c]])
            else:
                c, s = np.cos(a / 2), np.sin(a / 2)
                R = np.array([[c, -s], [s, c]])
            Mq = [[(to_q17(R[i, j].real), to_q17(R[i, j].imag)) for j in range(2)] for i in range(2)]
            self._apply_matrix(Mq)
        else:
            raise ValueError(tok)
        self.ops += 1

    def p1(self) -> float:
        # 归一化读出概率: 硬件读出路经幅度重归一 (dewdrop 输出归一语义),
        # Q1.7 逐段幅度衰减 (cos 量化 0.9999→0.9922) 不影响测量概率比值
        ar, ai, br, bi = self.psi
        n2 = ar * ar + ai * ai + br * br + bi * bi
        if n2 == 0:
            return 0.0
        return (br * br + bi * bi) / n2

    def state_f(self) -> np.ndarray:
        ar, ai, br, bi = self.psi
        return np.array([ar + 1j * ai, br + 1j * bi], dtype=complex) / 128.0

# ---------- 连续解释器 ----------

class ContInterp:
    """连续解释器: 布洛赫弦 + 唯象驱动 (与离散解释器完全独立)"""

    def __init__(self):
        self.psi = np.array([1.0 + 0j, 0.0j])
        self.string = None

    def reset(self):
        self.psi = np.array([1.0 + 0j, 0.0j])
        self.string = None

    def apply_gates_continuous(self, gates):
        """把离散门流"连续化"为弦并沿弦演化 (弦解释)"""
        self.psi = normalize(np.array([1.0 + 0j, 0.0j]))
        for U in gates:
            self.psi = normalize(U @ self.psi)
        self.string = BlochString.from_gates(gates)

    def drive(self, spec: ph.DriveSpec, n: int = 512):
        self.psi, _ = ph.evolve(spec, self.psi, n=n)

    def p1(self) -> float:
        return ph.population_p1(self.psi)

# ---------- QTM: 调度 + 桥 ----------

class QTM:
    """独立 qubit 调度器: slot ↔ domain lane; 双解释器各自推进, 桥接点仲裁。"""

    def __init__(self, n_slots: int = 4):
        self.slots = {i: {"discrete": DiscreteInterp(), "continuous": ContInterp(),
                          "lane": None, "mode": "dual"} for i in range(n_slots)}
        self.lanes = list(ph.DOMAINS)      # 域通道: E,T,M,P,Th,Q
        self.bridges = 0
        self.log = []

    def bind(self, slot: int, lane: str):
        assert lane in self.lanes
        self.slots[slot]["lane"] = lane
        return self

    # -- 解耦推进 --
    def discrete_run(self, slot: int, tokens):
        d = self.slots[slot]["discrete"]
        d.reset()
        for t in tokens:
            d.apply(t)
        self.log.append(("discrete", slot, d.p1()))

    def continuous_run(self, slot: int, drive: ph.DriveSpec):
        c = self.slots[slot]["continuous"]
        c.reset()
        c.drive(drive)
        self.log.append(("continuous", slot, c.p1()))

    # -- 互通桥 --
    def continuize(self, slot: int) -> BlochString:
        """离散侧末态 → 弦 (单点弦 = 从 |0⟩ 到末态的测地)"""
        d = self.slots[slot]["discrete"]
        psi = d.state_f()
        s = BlochString.from_states([np.array([1.0, 0.0]), psi])
        self.bridges += 1
        return s

    def discretize_string(self, s: BlochString, n_seg: int = 16):
        """弦 → QQ 旋转 token 流 (可下发离散解释器/后端)"""
        toks = s.to_gate_tokens(n_seg)
        out = []
        for t in toks:
            n = t["axis"]; a = t["angle"]
            # 选主轴近似 + 剩余用 QQ 全角: 简化——直接发绕该轴的 QQ token
            dom = int(np.argmax(np.abs(n)))
            out.append({"op": "qq", "axis": dom, "angle": float(a)})
        self.bridges += 1
        return out

    # -- 一致性仲裁 (测量统计互通) --
    def verify_dual_consistency(self, slot: int, tol: float = 0.03) -> dict:
        d = self.slots[slot]["discrete"]
        c = self.slots[slot]["continuous"]
        p1d, p1c = d.p1(), c.p1()
        # 连续侧用末态弦之测地 → 离散 QQ 流 → 定点重放 → 再比较 (双桥往返)
        s = BlochString.from_states([np.array([1.0, 0.0]), c.psi])
        qq = self.discretize_string(s, n_seg=64)
        d2 = DiscreteInterp()
        for t in qq:
            d2.apply(t)
        p1d2 = d2.p1()
        fid = float(np.abs(np.vdot(normalize(d.state_f()), normalize(c.psi))) ** 2)
        return {"p1_discrete": round(p1d, 4), "p1_continuous": round(p1c, 4),
                "p1_replayed_from_string": round(p1d2, 4),
                "state_fidelity": round(fid, 4),
                "ok": abs(p1d - p1c) <= tol and fid >= 1.0 - tol}

# ---------- 标准实验 ----------

def experiment_h(seed: int = 0) -> dict:
    """实验 1: H 门 — 离散 (定点) vs 连续 (弦), 期望 p1 ≈ 0.5"""
    q = QTM(2)
    q.bind(0, "Q")
    q.discrete_run(0, [{"op": "gate", "name": "H"}])
    c = q.slots[0]["continuous"]
    c.reset()
    s = BlochString.from_gates([GATE_ROM["H"]])
    c.psi = normalize(bloch_to_state(*s.waypoints()[-1]))
    c.string = s
    return q.verify_dual_consistency(0)

def experiment_x_pi() -> dict:
    """实验 2: 唯象 Rabi π 脉冲 — 连续 ODE 的真轨迹弦 → 离散 QQ 重放 vs 连续末态"""
    q = QTM(2)
    q.bind(0, "Q")
    spec = ph.DriveSpec.rabi(np.pi)
    # 连续解释: 真 ODE (记录整条状态轨迹 — 弦的原料)
    sts = ph.evolve_states(spec, n=512)
    c = q.slots[0]["continuous"]
    c.reset()
    c.psi = sts[-1]
    c.string = BlochString.from_states(sts)
    # 离散解释: 弦 → 分段测地旋转 → QQ token 重放 (互通桥)
    qq = q.discretize_string(c.string, n_seg=128)
    d = q.slots[0]["discrete"]
    d.reset()
    for t in qq:
        d.apply(t)
    p1d, p1c = d.p1(), c.p1()
    return {"p1_discrete_replay": round(p1d, 4), "p1_continuous": round(p1c, 4),
            "n_tokens": len(qq), "arc": round(c.string.length(), 4),
            "ok": abs(p1d - p1c) <= 0.03 and abs(p1c - 1.0) < 0.01}

if __name__ == "__main__":
    print("exp H:", experiment_h())
    print("exp Xπ:", experiment_x_pi())
