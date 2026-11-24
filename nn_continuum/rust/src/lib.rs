//! nn_continuum — Rust 完整实现 (零外部依赖)
//!
//! 与 python/ 模块一一对应, 供跨语言一致性验证 (V10) 与独立运行:
//!   bloch   — 弦/布洛赫球连续化 (geodesic string ⇄ unitary tokens)
//!   phenom  — 唯象驱动 (RK4 连续演化)
//!   qtm     — QTM 独立 qubit 调度: 离散(Q1.7 定点) / 连续(弦) 双解释解耦与互通
//!   dsl     — nnqs 迷你工具链 (连续化词法 → QIS-1 子集发射, 自我指涉不动点)
//!   field   — 多维多像泛域波场 (复张量 + 域耦合链)
//!   kernel  — 连续动态 kernel-OS (流式调度 + 调控)  [轻量镜像]

pub mod bloch;
pub mod dsl;
pub mod field;
pub mod kernel;
pub mod phenom;
pub mod qtm;

/// 复标量
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C {
    pub re: f64,
    pub im: f64,
}

impl C {
    pub fn new(re: f64, im: f64) -> Self {
        C { re, im }
    }
    pub fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }
    pub fn sub(self, o: C) -> C {
        C::new(self.re - o.re, self.im - o.im)
    }
    pub fn scale(self, s: f64) -> C {
        C::new(self.re * s, self.im * s)
    }
    pub fn mul(self, o: C) -> C {
        C::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    pub fn conj(self) -> C {
        C::new(self.re, -self.im)
    }
    pub fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

pub type State = [C; 2];
pub type Unitary = [[C; 2]; 2];

pub const ZERO: State = [C { re: 0.0, im: 0.0 }, C { re: 0.0, im: 0.0 }];
pub fn state0() -> State {
    [C::new(1.0, 0.0), C::new(0.0, 0.0)]
}

pub fn normalize(s: State) -> State {
    let n = (s[0].norm2() + s[1].norm2()).sqrt();
    if n <= 0.0 {
        return state0();
    }
    [s[0].scale(1.0 / n), s[1].scale(1.0 / n)]
}

pub fn matvec(u: &Unitary, v: State) -> State {
    let mut o: State = ZERO;
    for i in 0..2 {
        for k in 0..2 {
            o[i] = o[i].add(u[i][k].mul(v[k]));
        }
    }
    o
}

pub fn matmul(a: &Unitary, b: &Unitary) -> Unitary {
    let mut o: Unitary = [[C::new(0.0, 0.0); 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                o[i][j] = o[i][j].add(a[i][k].mul(b[k][j]));
            }
        }
    }
    o
}

pub fn fidelity(a: State, b: State) -> f64 {
    let na = normalize(a);
    let nb = normalize(b);
    let dot = na[0].mul(nb[0].conj()).add(na[1].mul(nb[1].conj()));
    dot.norm2()
}

pub fn population_p1(s: State) -> f64 {
    let n = normalize(s);
    n[1].norm2()
}
