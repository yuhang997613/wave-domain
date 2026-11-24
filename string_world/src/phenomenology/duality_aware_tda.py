"""Duality-aware TDA preprocessing for the string landscape.

P0-14 §10.4 future work: Quotient the landscape sample by the duality group
before computing persistent homology, ensuring that dual vacua are not
double-counted.

Implements:
  - S-duality: τ → -1/τ  (electric-magnetic duality)
  - T-duality: R → α'/R  (radius inversion)
  - Mirror symmetry: h^{1,1} ↔ h^{2,1}  (complex/Kähler structure exchange)
  - General symplectic action on flux vector N⃗ = (H_3, F_3)
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict


# ────────────────────────────────────────────────────────────
# Flux vector representation
# ────────────────────────────────────────────────────────────

@dataclass
class FluxVector:
    """A flux vector N⃗ = (H_3, F_3) on a Calabi-Yau threefold.
    
    H_3 and F_3 are each 3-forms with b_3 = 2(h^{2,1}+1) integral components.
    For the quintic (h^{2,1} = 101), b_3 = 204, so the full flux vector has 408 components.
    For simplicity we model a reduced flux vector with b_3 components per form.
    """
    h3: np.ndarray   # shape (b3_half,)  — RR 3-form flux
    f3: np.ndarray   # shape (b3_half,)  — NSNS 3-form flux
    h21: int = 101   # h^{2,1} of the CY (default: quintic)
    h11: int = 1     # h^{1,1} of the CY (default: quintic)
    
    def __post_init__(self):
        self.h3 = np.asarray(self.h3, dtype=np.int64)
        self.f3 = np.asarray(self.f3, dtype=np.int64)
        assert self.h3.shape == self.f3.shape
    
    def stacked(self) -> np.ndarray:
        """Return stacked (H_3, F_3) as a 1D array."""
        return np.concatenate([self.h3, self.f3])
    
    @classmethod
    def from_stacked(cls, vec: np.ndarray, h21: int = 101, h11: int = 1) -> "FluxVector":
        n = len(vec) // 2
        return cls(vec[:n], vec[n:], h21=h21, h11=h11)
    
    def norm(self) -> float:
        """||N⃗|| = sqrt(|H_3|² + |F_3|²) — flux norm."""
        return float(np.sqrt(np.sum(self.h3**2) + np.sum(self.f3**2)))
    
    def key(self) -> Tuple:
        """Hashable key for deduplication."""
        return (tuple(self.h3.tolist()), tuple(self.f3.tolist()))


# ────────────────────────────────────────────────────────────
# Duality transformations
# ────────────────────────────────────────────────────────────

class DualityGroup:
    """Group of duality transformations acting on the flux lattice.
    
    P0-14 §10.4: S-duality, T-duality, and mirror symmetry.
    
    The duality group acts on the flux vector N⃗ = (H_3, F_3) as an
    integral symplectic transformation:
      N⃗' = M · N⃗,  where M ∈ Sp(2b_3, Z)
    
    For practical implementation, we use:
      - S-duality: (H, F) → (F, -H)  [exchange NSNS and RR]
      - T-duality: H → H, F → -F       [sign flip on RR]
      - Mirror symmetry: h^{1,1} ↔ h^{2,1}  (does not change fluxes,
        but changes the geometry interpretation)
    """
    
    @staticmethod
    def s_duality(fv: FluxVector) -> FluxVector:
        """S-duality: (H_3, F_3) → (F_3, -H_3).
        
        This exchanges electric and magnetic fluxes. Equivalent to
        τ → -1/τ on the axio-dilaton.
        """
        return FluxVector(fv.f3.copy(), -fv.h3.copy(), h21=fv.h21, h11=fv.h11)
    
    @staticmethod
    def t_duality(fv: FluxVector) -> FluxVector:
        """T-duality: H_3 → H_3, F_3 → -F_3.
        
        Radius inversion R → α'/R. The NSNS flux is invariant;
        the RR flux flips sign.
        """
        return FluxVector(fv.h3.copy(), -fv.f3.copy(), h21=fv.h21, h11=fv.h11)
    
    @staticmethod
    def mirror_symmetry(fv: FluxVector) -> FluxVector:
        """Mirror symmetry: exchange h^{1,1} ↔ h^{2,1}.
        
        Does not change the flux vector itself, but swaps the interpretation
        of complex-structure and Kähler moduli.
        """
        return FluxVector(fv.h3.copy(), fv.f3.copy(), h21=fv.h11, h11=fv.h21)
    
    @staticmethod
    def all_orbit(fv: FluxVector, max_order: int = 8) -> Set[Tuple]:
        """Generate the full duality orbit of a flux vector.
        
        Args:
            fv: input flux vector
            max_order: maximum group element order to consider
        
        Returns:
            Set of flux vector keys (tuples) in the orbit
        """
        orbit = {fv.key()}
        queue = [fv]
        while queue:
            current = queue.pop()
            transforms = [
                DualityGroup.s_duality(current),
                DualityGroup.t_duality(current),
                DualityGroup.mirror_symmetry(current),
            ]
            for t in transforms:
                k = t.key()
                if k not in orbit:
                    orbit.add(k)
                    queue.append(t)
            if len(orbit) > max_order:
                break
        return orbit
    
    @staticmethod
    def canonical_representative(fv: FluxVector) -> FluxVector:
        """Return the canonical representative of the duality orbit.
        
        The canonical rep is the lexicographically smallest flux vector
        in the orbit (after stacking).
        """
        orbit = DualityGroup.all_orbit(fv)
        # Convert keys back to FluxVectors and find lexicographically smallest
        candidates = []
        for k in orbit:
            h3, f3 = k
            candidates.append(FluxVector(np.array(h3), np.array(f3),
                                           h21=fv.h21, h11=fv.h11))
        # Lexicographic order on stacked vector
        candidates.sort(key=lambda v: tuple(v.stacked().tolist()))
        return candidates[0]


# ────────────────────────────────────────────────────────────
# Duality-aware TDA
# ────────────────────────────────────────────────────────────

class DualityAwareTDA:
    """Duality-aware TDA preprocessing for the string landscape.
    
    P0-14 §10.4 future work: Quotient the landscape sample by the duality
    group before computing persistent homology.
    
    Pipeline:
      1. Sample flux vectors from the landscape
      2. Compute the duality orbit of each sample
      3. Pick a canonical representative for each orbit
      4. Deduplicate (collapse each orbit to a single sample)
      5. Run TDA on the quotient space
    """
    
    def __init__(self, h21: int = 101, h11: int = 1,
                 flux_bound: int = 16,
                 random_seed: int = 42):
        """
        Args:
            h21: h^{2,1} of the CY (default quintic: 101)
            h11: h^{1,1} of the CY (default quintic: 1)
            flux_bound: max absolute value of any flux component
            random_seed: RNG seed
        """
        self.h21 = h21
        self.h11 = h11
        # b_3 = 2(h^{2,1}+1), but we use a reduced form with b_3/2 components per form
        self.b3_half = min(h21 + 1, 8)  # use 8 components per form for tractability
        self.flux_bound = flux_bound
        self.rng = np.random.default_rng(random_seed)
        # Statistics
        self._raw_samples: List[FluxVector] = []
        self._quotient_samples: List[FluxVector] = []
        self._orbit_sizes: List[int] = []
    
    def sample_flux_vector(self) -> FluxVector:
        """Sample a random flux vector."""
        h3 = self.rng.integers(-self.flux_bound, self.flux_bound + 1,
                                size=self.b3_half)
        f3 = self.rng.integers(-self.flux_bound, self.flux_bound + 1,
                                size=self.b3_half)
        return FluxVector(h3, f3, h21=self.h21, h11=self.h11)
    
    def sample_landscape(self, n_samples: int = 1000) -> List[FluxVector]:
        """Sample n flux vectors from the landscape."""
        self._raw_samples = [self.sample_flux_vector() for _ in range(n_samples)]
        return self._raw_samples
    
    def quotient_by_duality(self, samples: Optional[List[FluxVector]] = None) -> List[FluxVector]:
        """Quotient the sample by the duality group.
        
        For each sample, compute its duality orbit and pick the canonical
        representative. Deduplicate representatives.
        """
        if samples is None:
            samples = self._raw_samples
        seen_keys: Set[Tuple] = set()
        quotient: List[FluxVector] = []
        orbit_sizes: List[int] = []
        for fv in samples:
            orbit = DualityGroup.all_orbit(fv)
            canonical = DualityGroup.canonical_representative(fv)
            k = canonical.key()
            if k not in seen_keys:
                seen_keys.add(k)
                quotient.append(canonical)
                orbit_sizes.append(len(orbit))
        self._quotient_samples = quotient
        self._orbit_sizes = orbit_sizes
        return quotient
    
    def stats(self) -> Dict[str, object]:
        return {
            "raw_sample_count": len(self._raw_samples),
            "quotient_sample_count": len(self._quotient_samples),
            "deduplication_ratio": (len(self._raw_samples) - len(self._quotient_samples))
                                   / max(len(self._raw_samples), 1),
            "avg_orbit_size": float(np.mean(self._orbit_sizes)) if self._orbit_sizes else 0.0,
            "max_orbit_size": max(self._orbit_sizes) if self._orbit_sizes else 0,
            "min_orbit_size": min(self._orbit_sizes) if self._orbit_sizes else 0,
            "h21": self.h21,
            "h11": self.h11,
            "b3_half": self.b3_half,
            "flux_bound": self.flux_bound,
        }
    
    def self_test(self) -> bool:
        """Run self-tests."""
        # Test 1: S-duality has order 4 on the flux doublet
        # (S: (H,F)->(F,-H) is the SL(2,Z) S-generator; S^2 = -I is charge
        # conjugation; S^4 = I. Note τ -> -1/τ is order 2 as a Möbius
        # transformation but the matrix action on (H,F) has order 4.)
        fv = FluxVector(np.array([1, 2, 3]), np.array([4, 5, 6]))
        fv_s = DualityGroup.s_duality(fv)
        fv_s2 = DualityGroup.s_duality(fv_s)
        fv_s3 = DualityGroup.s_duality(fv_s2)
        fv_s4 = DualityGroup.s_duality(fv_s3)
        # S^2 acts as -I: (H, F) -> (-H, -F)
        assert np.array_equal(fv_s2.h3, -fv.h3)
        assert np.array_equal(fv_s2.f3, -fv.f3)
        # S^4 = identity
        assert np.array_equal(fv.h3, fv_s4.h3)
        assert np.array_equal(fv.f3, fv_s4.f3)
        # Test 2: T-duality is also involutive
        fv_t = DualityGroup.t_duality(fv)
        fv_t2 = DualityGroup.t_duality(fv_t)
        assert np.array_equal(fv.h3, fv_t2.h3)
        assert np.array_equal(fv.f3, fv_t2.f3)
        # Test 3: Mirror symmetry swaps h11 and h21
        fv_m = DualityGroup.mirror_symmetry(fv)
        assert fv_m.h11 == fv.h21
        assert fv_m.h21 == fv.h11
        # Test 4: Orbit contains the original
        orbit = DualityGroup.all_orbit(fv)
        assert fv.key() in orbit
        # Test 5: Canonical representative is in the orbit
        canonical = DualityGroup.canonical_representative(fv)
        assert canonical.key() in orbit
        # Test 6: Quotient reduces sample size
        tda = DualityAwareTDA(h21=3, h11=2, flux_bound=4, random_seed=42)
        samples = tda.sample_landscape(n_samples=500)
        quotient = tda.quotient_by_duality()
        assert len(quotient) <= len(samples)
        assert len(quotient) > 0
        s = tda.stats()
        assert s["raw_sample_count"] == 500
        assert s["quotient_sample_count"] <= 500
        assert s["avg_orbit_size"] >= 1.0
        # Test 7: Same orbit → same canonical representative
        fv1 = FluxVector(np.array([1, 2]), np.array([3, 4]))
        fv2 = DualityGroup.s_duality(fv1)  # in the same orbit
        c1 = DualityGroup.canonical_representative(fv1)
        c2 = DualityGroup.canonical_representative(fv2)
        assert c1.key() == c2.key(), "Same orbit should have same canonical rep"
        return True


if __name__ == "__main__":
    print("=== DualityAwareTDA self_test ===")
    tda = DualityAwareTDA(h21=3, h11=2, flux_bound=4)
    if tda.self_test():
        print("PASS")
        s = tda.stats()
        print(f"  raw={s['raw_sample_count']}, quotient={s['quotient_sample_count']}")
    else:
        print("FAIL")
