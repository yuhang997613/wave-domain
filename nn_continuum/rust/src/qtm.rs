//! QTM 双解释 (Rust 镜像): 离散 Q1.7 定点解释器 × 连续弦/驱动解释器, 解耦 + 互通桥
//! 与 python/qtm_dual.py 语义一致 (离散侧逐元素舍入语义与 python 相同:
//! 2×2 乘累加先累加后单次舍入)。

use crate::bloch;
use crate::phenom::{self, Drive};
use crate::{C, State, Unitary, normalize, state0, matvec};

// ---------- Q1.7 定点 (8-bit, 0x7F≈1.0) ----------
pub fn to_q17(x: f64) -> i8 {
    let v = (x * 128.0).round();
    v.clamp(-128.0, 127.0) as i8
}
pub fn from_q17(q: i8) -> f64 {
    q as f64 / 128.0
}

pub type QMat = [[(i8, i8); 2]; 2];

/// Q1.7 2×2 复矩阵 × 定点态 (ar,ai,br,bi) → 单次舍入乘累加
pub fn q17_matvec(m: &QMat, s: (i8, i8, i8, i8)) -> (i8, i8, i8, i8) {
    let (ar, ai, br, bi) = s;
    let a0 = m[0][0].0 as i32 * ar as i32 - m[0][0].1 as i32 * ai as i32
        + m[0][1].0 as i32 * br as i32 - m[0][1].1 as i32 * bi as i32;
    let a1 = m[0][0].0 as i32 * ai as i32 + m[0][0].1 as i32 * ar as i32
        + m[0][1].0 as i32 * bi as i32 + m[0][1].1 as i32 * br as i32;
    let b0 = m[1][0].0 as i32 * ar as i32 - m[1][0].1 as i32 * ai as i32
        + m[1][1].0 as i32 * br as i32 - m[1][1].1 as i32 * bi as i32;
    let b1 = m[1][0].0 as i32 * ai as i32 + m[1][0].1 as i32 * ar as i32
        + m[1][1].0 as i32 * bi as i32 + m[1][1].1 as i32 * br as i32;
    // a0..b1 为 Q2.14 定点 (×1/16384), to_q17 期望实数
    (
        to_q17(a0 as f64 / 16384.0),
        to_q17(a1 as f64 / 16384.0),
        to_q17(b0 as f64 / 16384.0),
        to_q17(b1 as f64 / 16384.0),
    )
}

/// 门 ROM 与 python 端一致: H = (X+Z)/√2 等
pub fn gate_matrix(name: &str) -> [[(i8, i8); 2]; 2] {
    let (h0, h1): (State, State) = match name {
        "I" => ([C::new(1.0, 0.0), C::new(0.0, 0.0)], [C::new(0.0, 0.0), C::new(1.0, 0.0)]),
        "H" => {
            let c = 1.0 / 2f64.sqrt();
            ([C::new(c, 0.0), C::new(c, 0.0)], [C::new(c, 0.0), C::new(-c, 0.0)])
        }
        "X" => ([C::new(0.0, 0.0), C::new(1.0, 0.0)], [C::new(1.0, 0.0), C::new(0.0, 0.0)]),
        "Y" => ([C::new(0.0, 0.0), C::new(0.0, -1.0)], [C::new(0.0, 1.0), C::new(0.0, 0.0)]),
        "Z" => ([C::new(1.0, 0.0), C::new(0.0, 0.0)], [C::new(0.0, 0.0), C::new(-1.0, 0.0)]),
        _ => panic!("unknown gate {name}"),
    };
    let q = |c: C| (to_q17(c.re), to_q17(c.im));
    [[q(h0[0]), q(h0[1])], [q(h1[0]), q(h1[1])]]
}

/// QQ 旋转矩阵 (绕轴 axis: 0=X,1=Y,2=Z, 角 a 弧度)
fn qq_matrix(axis: u8, a: f64) -> QMat {
    let (c, s) = ((a / 2.0).cos(), (a / 2.0).sin());
    let m: Unitary = match axis {
        2 => [[C::new(c, -s), C::new(0.0, 0.0)], [C::new(0.0, 0.0), C::new(c, s)]],
        0 => [[C::new(c, 0.0), C::new(0.0, -s)], [C::new(0.0, -s), C::new(c, 0.0)]],
        _ => [[C::new(c, 0.0), C::new(-s, 0.0)], [C::new(s, 0.0), C::new(c, 0.0)]],
    };
    let q = |c: C| (to_q17(c.re), to_q17(c.im));
    [[q(m[0][0]), q(m[0][1])], [q(m[1][0]), q(m[1][1])]]
}

pub enum Token {
    Gate(&'static str),
    Qq { axis: u8, angle: f64 },
}

/// 离散解释器 (QIS 语义, Q1.7)
#[derive(Clone)]
pub struct DiscreteInterp {
    pub psi: (i8, i8, i8, i8),
    pub ops: u64,
}

impl DiscreteInterp {
    pub fn new() -> Self {
        DiscreteInterp { psi: (to_q17(1.0), 0, 0, 0), ops: 0 }
    }
    pub fn apply(&mut self, t: &Token) {
        let m = match t {
            Token::Gate(g) => gate_matrix(g),
            Token::Qq { axis, angle } => qq_matrix(*axis, *angle),
        };
        self.psi = q17_matvec(&m, self.psi);
        self.ops += 1;
    }
    /// 归一化读出概率 (镜像 dewdrop 输出归一): Q1.7 逐段幅度衰减不影响概率比值
    pub fn p1(&self) -> f64 {
        let (a0, a1, b0, b1) = self.psi;
        let n2 = (a0 as f64) * (a0 as f64) + (a1 as f64) * (a1 as f64)
            + (b0 as f64) * (b0 as f64) + (b1 as f64) * (b1 as f64);
        if n2 == 0.0 {
            0.0
        } else {
            ((b0 as f64) * (b0 as f64) + (b1 as f64) * (b1 as f64)) / n2
        }
    }
    pub fn state_f(&self) -> State {
        let (a0, a1, b0, b1) = self.psi;
        [
            C::new(a0 as f64 / 128.0, a1 as f64 / 128.0),
            C::new(b0 as f64 / 128.0, b1 as f64 / 128.0),
        ]
    }
}

/// 连续解释器 (弦/驱动语义, f64)
pub struct ContInterp {
    pub psi: State,
}

impl ContInterp {
    pub fn new() -> Self {
        ContInterp { psi: state0() }
    }
    pub fn drive(&mut self, d: &Drive, n: usize) {
        self.psi = phenom::evolve(d, Some(self.psi), n);
    }
    pub fn p1(&self) -> f64 {
        crate::population_p1(self.psi)
    }
}

/// QTM 调度器 (独立 qubit 调度; 双解释 + 桥)
pub struct QTM {
    pub d: DiscreteInterp,
    pub c: ContInterp,
    pub bridges: u32,
}

impl QTM {
    pub fn new() -> Self {
        QTM { d: DiscreteInterp::new(), c: ContInterp::new(), bridges: 0 }
    }
    /// continuize: 离散末态 → 弦 (|0⟩→末态测地)
    pub fn continuize(&mut self) -> f64 {
        let s = self.d.state_f();
        let st = bloch::BlochString::from_states(&[state0(), s]);
        self.bridges += 1;
        st.length()
    }
    /// 一致性仲裁: 离散 p1 vs 连续 p1, 状态保真度
    pub fn verify_dual(&self, tol: f64) -> (f64, f64, f64, bool) {
        let p1d = self.d.p1();
        let p1c = self.c.p1();
        let fid = crate::fidelity(self.d.state_f(), self.c.psi);
        (p1d, p1c, fid, (p1d - p1c).abs() <= tol && fid >= 1.0 - tol)
    }
}

pub fn experiment_h() -> (f64, f64, f64, bool) {
    let mut q = QTM::new();
    q.d.apply(&Token::Gate("H"));
    q.c.psi = normalize(matvec(&bloch::gate_h(), state0()));
    q.verify_dual(0.03)
}

pub fn experiment_rabi_pi() -> (f64, f64, bool) {
    let d = Drive::rabi(std::f64::consts::PI);
    let mut q = QTM::new();
    q.c.drive(&d, 512);
    let p1c = q.c.p1();
    // 弦离散化重放 (离散解释): |0⟩→末态 的测地 → 64 段 QQ 旋转
    let s = bloch::BlochString::from_states(&[state0(), q.c.psi]);
    let toks = s.to_tokens(64);
    for t in &toks {
        let n = t.0;
        let dom = if n.0.abs() >= n.1.abs() && n.0.abs() >= n.2.abs() { 0 }
                  else if n.1.abs() >= n.2.abs() { 1 } else { 2 };
        q.d.apply(&Token::Qq { axis: dom, angle: t.1 });
    }
    let p1d = q.d.p1();
    (p1d, p1c, (p1d - p1c).abs() <= 0.03 && (p1c - 1.0).abs() < 0.01)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn h_dual() {
        let (p1d, p1c, fid, ok) = experiment_h();
        assert!(ok, "p1d={p1d} p1c={p1c} fid={fid}");
    }
    #[test]
    fn rabi_pi_dual() {
        let (p1d, p1c, ok) = experiment_rabi_pi();
        assert!(ok, "p1d={p1d} p1c={p1c}");
    }
}
