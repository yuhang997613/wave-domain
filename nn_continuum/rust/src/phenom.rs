//! 唯象驱动 (Phenomenological Driving) — 与 python/phenomenology.py 一致
//! d|ψ⟩/dλ = −i H(λ)|ψ⟩,  H(λ) = Σ_k (c0_k + c1_k·λ)·σ_k   (RK4 固定步)

use crate::{C, State, Unitary, ZERO, normalize, state0};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Gen {
    X,
    Y,
    Z,
}

#[derive(Clone, Copy)]
pub struct Term {
    pub g: Gen,
    pub c0: f64, // 常数耦合
    pub c1: f64, // 线性包络系数 (×λ)
}

#[derive(Clone)]
pub struct Drive {
    pub name: &'static str,
    pub domain: u8, // 0..5 = E T M P Th Q
    pub terms: Vec<Term>,
}

impl Drive {
    /// H = (Ω/2)·X (U=exp(−i∫H)=绕 X 转 Ω): Ω=π → π 脉冲
    pub fn rabi(omega: f64) -> Drive {
        Drive { name: "rabi", domain: 5, terms: vec![Term { g: Gen::X, c0: 0.5 * omega, c1: 0.0 }] }
    }
    pub fn flux_sweep(amp: f64) -> Drive {
        Drive { name: "flux_sweep", domain: 5, terms: vec![Term { g: Gen::Z, c0: amp, c1: -2.0 * amp }] }
    }
    pub fn tunnel(delta: f64) -> Drive {
        Drive { name: "tunnel", domain: 1, terms: vec![Term { g: Gen::Z, c0: delta * 0.5, c1: 0.0 }] }
    }

    pub fn h(&self, lam: f64) -> Unitary {
        let mut m: Unitary = [[C::new(0.0, 0.0); 2]; 2];
        for t in &self.terms {
            let c = t.c0 + t.c1 * lam;
            match t.g {
                Gen::X => {
                    m[0][1] = m[0][1].add(C::new(c, 0.0));
                    m[1][0] = m[1][0].add(C::new(c, 0.0));
                }
                Gen::Y => {
                    m[0][1] = m[0][1].add(C::new(0.0, -c));
                    m[1][0] = m[1][0].add(C::new(0.0, c));
                }
                Gen::Z => {
                    m[0][0] = m[0][0].add(C::new(c, 0.0));
                    m[1][1] = m[1][1].add(C::new(-c, 0.0));
                }
            }
        }
        m
    }
}

fn rk4_step(psi: State, d: &Drive, lam: f64, h: f64) -> State {
    let k1 = minus_i_h(d.h(lam), psi);
    let k2 = minus_i_h(d.h(lam + 0.5 * h), add(psi, scale(k1, 0.5 * h)));
    let k3 = minus_i_h(d.h(lam + 0.5 * h), add(psi, scale(k2, 0.5 * h)));
    let k4 = minus_i_h(d.h(lam + h), add(psi, scale(k3, h)));
    add(add(add(psi, scale(k1, h / 6.0)), scale(k2, h / 3.0)), add(scale(k3, h / 3.0), scale(k4, h / 6.0)))
}

fn minus_i_h(h: Unitary, v: State) -> State {
    let mut o: State = ZERO;
    for i in 0..2 {
        for k in 0..2 {
            // (−i H) v
            let hv = h[i][k].mul(v[k]);
            o[i] = o[i].add(C::new(hv.im, -hv.re)); // -i * hv
        }
    }
    o
}

fn add(a: State, b: State) -> State {
    [a[0].add(b[0]), a[1].add(b[1])]
}
fn scale(a: State, s: f64) -> State {
    [a[0].scale(s), a[1].scale(s)]
}

/// 沿 λ∈[0,1] 固定步 RK4; 返回末态
pub fn evolve(d: &Drive, psi0: Option<State>, n: usize) -> State {
    let mut psi = normalize(psi0.unwrap_or_else(state0));
    let h = 1.0 / n as f64;
    let mut lam = 0.0;
    for _ in 0..n {
        psi = normalize(rk4_step(psi, d, lam, h));
        lam += h;
    }
    psi
}

pub fn rabi_pi_population() -> f64 {
    let d = Drive::rabi(std::f64::consts::PI);
    crate::population_p1(evolve(&d, None, 512))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rabi_pi() {
        let p = rabi_pi_population();
        assert!((p - 1.0).abs() < 1e-6, "p={p}");
    }
    #[test]
    fn flux_returns() {
        let d = Drive::flux_sweep(1.0);
        let p = crate::population_p1(evolve(&d, None, 512));
        assert!(p < 1e-6);
    }
}
