# -*- coding: utf-8 -*-
"""
nn_continuum.python.t2_wavenet_v2 - decorrelation readout variants of the wave net (T2, NEW FILE).

Background (docs/RESEARCH_P0.md §2.3): wave_net.WaveNetPolicy readout chain
  watt (per-domain broadcast beta*h onto all F columns) -> wpool (|.| mean -> (D,1))
  -> wnorm (divide by own magnitude -> z = +-1)
collapses readout u = Re(r*z[:,0]) + b to a PER-DOMAIN CONSTANT on all but measure-zero
frames, so input feature columns are nearly unobservable and the F12 deep-feature margin
cannot be learned at the CEM level.

WaveNetPolicyV2 keeps the fixed front-end wconv (3 taps, same as wave_net._wconv)
-> act (modReLU, learnable b) and then branches on readout_mode:
  - "flat":     replicate the wave_net collapse path (watt broadcast -> wpool |mean|
                -> wnorm -> readout) as an in-architecture reference (same param layout and
                same formulas -> forward numbers agree with wave_net.WaveNetPolicy);
  - "percol":   drop watt/wpool/wnorm; keep the (D,F) complex field; per-column inner product
                readout  u_d = Re( sum_f conj(w_df) z_df ) + b_d   (w complex (D,F), b real (D));
  - "attn_pool": column attention pooling: alpha_df = softmax_f( Re(conj(a_f) z_df) ),
                u_d = Re( sum_f alpha_df conj(v_f) z_df ) + b_d   (a/v complex (F,), b real (D)).
Output mult = 1 + softplus(u) (existing env policy contract: urgency multiplier per domain).

Interface compatible with wave_net style: param_vector() / set_params(theta) /
forward(x:(D,F) complex) -> mult(D,) / n_params; complex params are tiled real-then-imag
per parameter exactly like wave_net.param_vector.
"""
from __future__ import annotations
import numpy as np

# read-only reuse of wave_net pure functions (no existing file touched)
from wave_net import softplus, modrelu_field

READOUT_MODES = ("flat", "percol", "attn_pool")


class WaveNetPolicyV2:
    """Wave net with decorrelated readouts (T2).

    mode "flat" uses exactly the wave_net.WaveNetPolicy parameter layout (kc, b1, u, v, r, b)
    and the same formulas, so a same-seed flat instance reproduces WaveNetPolicy
    parametrisation and forward values (architecture-internal reference / warm-start interop).
    """

    def __init__(self, n_domains: int = 6, n_features: int = 7,
                 readout_mode: str = "flat", seed: int = 0):
        assert readout_mode in READOUT_MODES, readout_mode
        self.D = int(n_domains)
        self.F = int(n_features)
        self.readout_mode = readout_mode
        rng = np.random.default_rng(seed)
        self._params = {}
        # shared front-end: wconv 3-tap complex kernel + modReLU bias (init like wave_net)
        self._params["kc"] = (rng.normal(0, 0.2, 3) + 1j * rng.normal(0, 0.2, 3)).astype(complex)
        self._params["b1"] = np.array(0.05)
        if readout_mode == "flat":
            self._params["u"] = (rng.normal(0, 0.2, self.F)
                                 + 1j * rng.normal(0, 0.2, self.F)).astype(complex)
            self._params["v"] = (rng.normal(0, 0.2, self.F)
                                 + 1j * rng.normal(0, 0.2, self.F)).astype(complex)
            self._params["r"] = (rng.normal(0, 0.2, self.D)
                                 + 1j * rng.normal(0, 0.2, self.D)).astype(complex)
            self._params["b"] = np.zeros(self.D)
        elif readout_mode == "percol":
            self._params["w"] = (rng.normal(0, 0.05, (self.D, self.F))
                                 + 1j * rng.normal(0, 0.05, (self.D, self.F))).astype(complex)
            self._params["b"] = np.zeros(self.D)
        else:  # attn_pool
            self._params["a"] = (rng.normal(0, 0.2, self.F)
                                 + 1j * rng.normal(0, 0.2, self.F)).astype(complex)
            self._params["v"] = (rng.normal(0, 0.2, self.F)
                                 + 1j * rng.normal(0, 0.2, self.F)).astype(complex)
            self._params["b"] = np.zeros(self.D)

    # ---------------- param vector (CEM space; real/imag tiling, wave_net style) -------------
    def _parts(self):
        p = self._params
        if self.readout_mode == "flat":
            return [p["kc"].real, p["kc"].imag, np.array([p["b1"]]),
                    p["u"].real, p["u"].imag, p["v"].real, p["v"].imag,
                    p["r"].real, p["r"].imag, p["b"]]
        if self.readout_mode == "percol":
            return [p["kc"].real, p["kc"].imag, np.array([p["b1"]]),
                    p["w"].real, p["w"].imag, p["b"]]
        return [p["kc"].real, p["kc"].imag, np.array([p["b1"]]),
                p["a"].real, p["a"].imag, p["v"].real, p["v"].imag, p["b"]]

    def param_vector(self) -> np.ndarray:
        return np.concatenate([q.ravel().astype(float) for q in self._parts()])

    def set_params(self, theta: np.ndarray):
        i = 0

        def take(n):
            nonlocal i
            v = theta[i:i + n]
            i += n
            return v

        p = self._params
        p["kc"] = (take(3) + 1j * take(3)).astype(complex)
        p["b1"] = np.array(take(1)[0])
        if self.readout_mode == "flat":
            p["u"] = (take(self.F) + 1j * take(self.F)).astype(complex)
            p["v"] = (take(self.F) + 1j * take(self.F)).astype(complex)
            p["r"] = (take(self.D) + 1j * take(self.D)).astype(complex)
            p["b"] = take(self.D)
        elif self.readout_mode == "percol":
            p["w"] = (take(self.D * self.F).reshape(self.D, self.F)
                      + 1j * take(self.D * self.F).reshape(self.D, self.F)).astype(complex)
            p["b"] = take(self.D)
        else:
            p["a"] = (take(self.F) + 1j * take(self.F)).astype(complex)
            p["v"] = (take(self.F) + 1j * take(self.F)).astype(complex)
            p["b"] = take(self.D)

    @property
    def n_params(self) -> int:
        return len(self.param_vector())

    # ---------------- complex forward ----------------
    def _wconv(self, x):
        """3-tap complex convolution along the feature axis (identical to wave_net._wconv)."""
        k = self._params["kc"]
        out = k[1] * x
        out[:, 1:] += k[0] * x[:, :-1]
        out[:, :-1] += k[2] * x[:, 1:]
        return out

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (D,F) complex state field -> mult: (D,) = 1 + softplus(u)."""
        z = np.asarray(x, dtype=complex)
        if z.ndim == 3:
            return np.stack([self.forward(zz) for zz in z])
        # fixed front-end
        z = self._wconv(z)
        z = modrelu_field(z, float(self._params["b1"]))
        p = self._params
        m = self.readout_mode
        if m == "flat":
            # replicate wave_net collapsed readout chain (watt -> wpool -> wnorm -> readout)
            e = np.real(np.conj(p["u"]) @ z.T)
            e = e - e.max()
            beta = np.exp(e) / (np.sum(np.exp(e)) + 1e-12)
            h = np.conj(p["v"]) @ z.T
            gated = beta * h                          # complex per-domain scalar (D,)
            amp = np.abs(gated)                    # wpool |mean| over broadcast rows -> real
            zf = amp / (amp + 1e-12)               # wnorm: divide by own magnitude -> ~1 (0 at degeneracy)
            u = np.real(p["r"] * zf) + p["b"]
        elif m == "percol":
            u = np.real(np.sum(np.conj(p["w"]) * z, axis=1)) + p["b"]
        else:  # attn_pool: column attention pooling
            e = np.real(np.conj(p["a"])[None, :] * z)
            e = e - e.max(axis=1, keepdims=True)
            ex = np.exp(e)
            alpha = ex / (ex.sum(axis=1, keepdims=True) + 1e-12)
            u = np.real(np.sum(alpha * np.conj(p["v"])[None, :] * z, axis=1)) + p["b"]
        return 1.0 + softplus(u)

    @classmethod
    def make(cls, readout_mode: str, n_domains: int = 6, n_features: int = 12, seed: int = 0):
        return cls(n_domains=n_domains, n_features=n_features,
                   readout_mode=readout_mode, seed=seed)


def make_v2(mode: str, n_domains: int = 6, n_features: int = 12, seed: int = 0):
    return WaveNetPolicyV2(n_domains=n_domains, n_features=n_features,
                           readout_mode=mode, seed=seed)


if __name__ == "__main__":
    # self-check 1: construct / tile / restore consistency for all modes
    for mode in READOUT_MODES:
        p = WaveNetPolicyV2(n_domains=6, n_features=12, readout_mode=mode, seed=3)
        th = p.param_vector()
        q = WaveNetPolicyV2(n_domains=6, n_features=12, readout_mode=mode, seed=9)
        q.set_params(th)
        assert np.allclose(q.param_vector(), th), mode
        assert q.n_params == p.n_params == len(th)
        rng = np.random.default_rng(1)
        x = rng.normal(0, 1, (6, 12)) + 1j * rng.normal(0, 1, (6, 12))
        mult = q.forward(x)
        assert mult.shape == (6,) and np.all(mult > 1.0)
        print("  %-9s n_params=%4d mult [%.3f, %.3f]" % (mode, q.n_params, mult.min(), mult.max()))
    # self-check 2: flat == wave_net (same seed/layout/formulas -> bitwise agree)
    import wave_net as wn
    a = wn.WaveNetPolicy(n_domains=6, n_features=12, seed=5)
    b = WaveNetPolicyV2(n_domains=6, n_features=12, readout_mode="flat", seed=5)
    assert np.allclose(a.param_vector(), b.param_vector())
    rng = np.random.default_rng(11)
    x = rng.normal(0, 1, (6, 12)) + 1j * rng.normal(0, 1, (6, 12))
    ma, mb = a.forward(x), b.forward(x)
    assert np.allclose(ma, mb), (ma, mb)
    print("  flat == wave_net.WaveNetPolicy: EXACT (params & forward)")
    print("OK_T2_WAVENET_V2")
