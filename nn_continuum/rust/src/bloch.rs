//! 弦/布洛赫球连续化 — 与 python/bloch_string.py 一一对应 (跨语言一致性 V10)

use crate::{C, State, Unitary, ZERO, matvec, normalize, state0};

pub type V3 = (f64, f64, f64);

fn vnorm(v: V3) -> V3 {
    let n = (v.0 * v.0 + v.1 * v.1 + v.2 * v.2).sqrt();
    if n <= 0.0 { (0.0, 0.0, 1.0) } else { (v.0 / n, v.1 / n, v.2 / n) }
}

pub fn state_to_bloch(s: State) -> (f64, f64) {
    let s = normalize(s);
    let th = 2.0 * (s[1].norm2().sqrt()).atan2(s[0].norm2().sqrt() + 1e-300);
    let mut ph = 0.0f64;
    if s[1].norm2() > 1e-12 {
        ph = (s[1].im.atan2(s[1].re) - s[0].im.atan2(s[0].re)).rem_euclid(2.0 * std::f64::consts::PI);
    }
    (th % std::f64::consts::PI, ph)
}

pub fn bloch_to_state(th: f64, ph: f64) -> State {
    let th = th % std::f64::consts::PI;
    let ph = ph % (2.0 * std::f64::consts::PI);
    let c = (th / 2.0).cos();
    let s = (th / 2.0).sin();
    [C::new(c, 0.0), C::new(s * ph.cos(), s * ph.sin())]
}

pub fn bloch_to_vec(th: f64, ph: f64) -> V3 {
    (th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos())
}

pub fn vec_to_bloch(v: V3) -> (f64, f64) {
    let v = vnorm(v);
    let th = v.2.clamp(-1.0, 1.0).acos();
    let ph = v.1.atan2(v.0).rem_euclid(2.0 * std::f64::consts::PI);
    (th, ph)
}

pub fn geodesic(v0: V3, v1: V3, t: f64) -> V3 {
    let a = vnorm(v0);
    let b = vnorm(v1);
    let c = (a.0 * b.0 + a.1 * b.1 + a.2 * b.2).clamp(-1.0, 1.0);
    let w = c.acos();
    if w < 1e-12 { return a; }
    let s = w.sin();
    (
        ((1.0 - t) * w).sin() * a.0 / s + (t * w).sin() * b.0 / s,
        ((1.0 - t) * w).sin() * a.1 / s + (t * w).sin() * b.1 / s,
        ((1.0 - t) * w).sin() * a.2 / s + (t * w).sin() * b.2 / s,
    )
}

/// R = cos(α/2)·I − i·sin(α/2)·(n̂·σ)
pub fn axis_angle_unitary(n: V3, ang: f64) -> Unitary {
    let n = vnorm(n);
    let c = (ang / 2.0).cos();
    let s = (ang / 2.0).sin();
    let (nx, ny, nz) = n;
    [
        [C::new(c, -s * nz), C::new(-s * ny, -s * nx)],
        [C::new(s * ny, -s * nx), C::new(c, s * nz)],
    ]
}

pub fn unitary_between(v0: V3, v1: V3) -> (V3, f64, Unitary) {
    let a = vnorm(v0);
    let b = vnorm(v1);
    let mut ax = (
        a.1 * b.2 - a.2 * b.1,
        a.2 * b.0 - a.0 * b.2,
        a.0 * b.1 - a.1 * b.0,
    );
    let an = (ax.0 * ax.0 + ax.1 * ax.1 + ax.2 * ax.2).sqrt();
    let c = (a.0 * b.0 + a.1 * b.1 + a.2 * b.2).clamp(-1.0, 1.0);
    let w = c.acos();
    let (ax, w) = if an < 1e-9 { ((0.0, 0.0, 1.0), 0.0) } else { (vnorm(ax), w) };
    let u = axis_angle_unitary(ax, w);
    (ax, w, u)
}

// ---------- 弦 ----------
pub struct BlochString {
    pub vecs: Vec<V3>,
}

impl BlochString {
    pub fn from_states(states: &[State]) -> Self {
        let vecs = states.iter().map(|s| { let (t, p) = state_to_bloch(*s); bloch_to_vec(t, p) }).collect();
        BlochString { vecs }
    }
    pub fn from_gates(gates: &[Unitary]) -> Self {
        let mut psi = state0();
        let mut vecs = vec![bloch_to_vec(0.0, 0.0)];
        for u in gates {
            psi = normalize(matvec(u, psi));
            let (t, p) = state_to_bloch(psi);
            vecs.push(bloch_to_vec(t, p));
        }
        BlochString { vecs }
    }
    pub fn eval_vec(&self, lam: f64) -> V3 {
        let n = self.vecs.len();
        if n == 1 { return self.vecs[0]; }
        let x = lam.clamp(0.0, 1.0) * (n as f64 - 1.0);
        let i = (x.floor() as usize).min(n - 2);
        let t = x - i as f64;
        geodesic(self.vecs[i], self.vecs[i + 1], t)
    }
    pub fn length(&self) -> f64 {
        let mut tot = 0.0;
        for i in 0..self.vecs.len() - 1 {
            let (a, b) = (self.vecs[i], self.vecs[i + 1]);
            let c = (a.0 * b.0 + a.1 * b.1 + a.2 * b.2).clamp(-1.0, 1.0);
            tot += c.acos();
        }
        tot
    }
    pub fn uniform_samples(&self, n_seg: usize) -> Vec<V3> {
        (0..=n_seg).map(|i| self.eval_vec(i as f64 / n_seg as f64)).collect()
    }
    pub fn to_tokens(&self, n_seg: usize) -> Vec<(V3, f64, Unitary)> {
        let pts = self.uniform_samples(n_seg);
        let mut out = Vec::with_capacity(pts.len() - 1);
        for i in 0..pts.len() - 1 {
            let (ax, ang, u) = unitary_between(pts[i], pts[i + 1]);
            out.push((ax, ang, u));
        }
        out
    }
}

pub fn apply_tokens(tokens: &[Unitary], psi0: Option<State>) -> State {
    let mut psi = psi0.unwrap_or_else(state0);
    for u in tokens {
        psi = normalize(matvec(u, psi));
    }
    psi
}

/// gates → 弦 → tokens → 末态保真度 (不动点契约)
pub fn roundtrip_fidelity(gates: &[Unitary], n_seg: usize) -> (f64, f64, usize) {
    let mut ref_ = state0();
    for u in gates {
        ref_ = normalize(matvec(u, ref_));
    }
    let s = BlochString::from_gates(gates);
    let toks = s.to_tokens(n_seg);
    let us: Vec<Unitary> = toks.iter().map(|t| t.2).collect();
    let got = apply_tokens(&us, None);
    (crate::fidelity(ref_, got), s.length(), toks.len())
}

pub fn gate_h() -> Unitary {
    let c = 1.0 / 2f64.sqrt();
    [[C::new(c, 0.0), C::new(c, 0.0)], [C::new(c, 0.0), C::new(-c, 0.0)]]
}
pub fn gate_x() -> Unitary {
    [[C::new(0.0, 0.0), C::new(1.0, 0.0)], [C::new(1.0, 0.0), C::new(0.0, 0.0)]]
}
pub fn rz(a: f64) -> Unitary {
    [[C::new((a / 2.0).cos(), -(a / 2.0).sin()), C::new(0.0, 0.0)],
     [C::new(0.0, 0.0), C::new((a / 2.0).cos(), (a / 2.0).sin())]]
}
pub fn ry(a: f64) -> Unitary {
    let c = (a / 2.0).cos();
    let s = (a / 2.0).sin();
    [[C::new(c, 0.0), C::new(-s, 0.0)], [C::new(s, 0.0), C::new(c, 0.0)]]
}

pub fn demo_gates() -> Vec<Unitary> {
    vec![gate_h(), rz(1.1), gate_x(), ry(0.6), rz(0.9), gate_h()]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let (fid, _arc, nt) = roundtrip_fidelity(&demo_gates(), 32);
        assert!(fid > 1.0 - 1e-9, "fid={fid} tokens={nt}");
    }
    #[test]
    fn bloch_round() {
        let (t, p) = state_to_bloch(bloch_to_state(1.1, 2.2));
        assert!((t - 1.1).abs() < 1e-12 && (p - 2.2).abs() < 1e-12);
    }
}
