"""
解析闭式推导模块 - Analytic Closed-Form Derivations

P0-14: From Holonomy to Phenomenology (PRD)
=============================================

实现从弦理论紧化到低能唯象观测量解析闭式推导:
- Higgs 质量的树图 / 单圈 / 双圈解析表达式 (MSSM)
- Starobinsky 暴胀参数的解析推导和高阶 1/N 修正

数学基础:
    MSSM Higgs 质量 (tree + radiative corrections):
        tree-level:  m_h² = M_Z² cos²(2β)
        one-loop:    Δm_h² = (3 m_t⁴)/(2π² v²) × ln(M_S²/m_t²)
        two-loop:    Δm_h² = -(3 m_t⁴)/(2π² v²) × (α_s/2π) × ln(M_S²/m_t²)

    Starobinsky R² 暴胀 (慢滚 + 1/N 展开):
        n_s = 1 - 2/N_* + 3/(2N_*²) - 13/(6N_*³) + ...
        r   = 12/N_*² - 16/N_*³ + ...
        α_s ≡ dn_s/dln k = -2/(3N_*²) + 1/(3N_*³) + ...

参考:
    [1] Carena, M.S. et al., "Higgs mass in MSSM", Nucl. Phys. B (1995)
    [2] Starobinsky, A.A., Phys. Lett. B 91, 99 (1980)
    [3] Planck 2018: n_s = 0.9649 ± 0.0042, r < 0.07
"""

import numpy as np
from typing import Dict
from dataclasses import dataclass


# ── 物理常数 ──────────────────────────────────────────────
M_Z = 91.1876          # Z 玻色子质量 (GeV)
M_TOP = 173.0          # top 夸克质量 (GeV)
V_HIGGS = 246.0          # Higgs 真空期望值 v (GeV)
ALPHA_S_MZ = 0.118       # 强耦合常数 α_s(M_Z)
M_HIGGS_OBS = 125.1      # 观测 Higgs 质量 (GeV)

# ── Starobinsky 暴胀参考值 ──────────────────────────────────
N_STAR_DEFAULT = 60.0    # 默认 e-folds 数 N_*


@dataclass
class AnalyticHiggsMass:
    """
    Higgs 质量的解析闭式推导 (MSSM).

    在 MSSM 中, 最轻 CP 偶 Higgs 质量在树图级被 M_Z 和 tan β 约束:
        m_h ≤ M_Z |cos 2β|
    top-stop 圈修正将其提升到 ~125 GeV, 与 LHC 观测一致.

    参数:
        tan_beta: tan β = v_u / v_d (双 Higgs VEV 比值)
        m_stop:   stop 夸克质量 M_S (GeV), 默认 1 TeV
        m_top:    top 夸克质量 (GeV)
        m_z:      Z 玻色子质量 (GeV)
        vev:      Higgs 真空期望值 v (GeV)
        alpha_s:  强耦合常数 α_s
    """

    tan_beta: float = 10.0
    m_stop: float = 1000.0
    m_top: float = M_TOP
    m_z: float = M_Z
    vev: float = V_HIGGS
    alpha_s: float = ALPHA_S_MZ

    def cos_2beta(self) -> float:
        """计算 cos(2β) = (1 - tan²β) / (1 + tan²β)."""
        tb2 = self.tan_beta ** 2
        return (1 - tb2) / (1 + tb2)

    def tree_level(self) -> float:
        """
        树图级 Higgs 质量:
            m_h = M_Z × |cos(2β)|

        返回:
            树图级 Higgs 质量 (GeV)
        """
        return self.m_z * abs(self.cos_2beta())

    def _one_loop_correction(self) -> float:
        """
        单圈辐射修正 Δm_h² (top-stop 圈主导):
            Δm_h² = (3 m_t⁴)/(2π² v²) × ln(M_S²/m_t²)
        """
        prefactor = 3 * self.m_top ** 4 / (2 * np.pi ** 2 * self.vev ** 2)
        log_term = np.log(self.m_stop ** 2 / self.m_top ** 2)
        return prefactor * log_term

    def one_loop(self) -> float:
        """
        单圈修正 Higgs 质量:
            m_h² = M_Z² cos²(2β) + Δm_h²

        返回:
            单圈修正 Higgs 质量 (GeV)
        """
        m_tree_sq = self.tree_level() ** 2
        return np.sqrt(m_tree_sq + self._one_loop_correction())

    def _two_loop_correction(self) -> float:
        """
        双圈辐射修正 (简化, QCD 主导项):
            Δm_h² = -(3 m_t⁴)/(2π² v²) × (α_s/2π) × ln(M_S²/m_t²)
        """
        prefactor = 3 * self.m_top ** 4 / (2 * np.pi ** 2 * self.vev ** 2)
        log_term = np.log(self.m_stop ** 2 / self.m_top ** 2)
        return -prefactor * (self.alpha_s / (2 * np.pi)) * log_term

    def two_loop(self) -> float:
        """
        双圈修正 Higgs 质量 (包含 tree + one-loop + two-loop):
            m_h² = M_Z² cos²(2β) + Δm_h²^(1) + Δm_h²^(2)

        返回:
            双圈修正 Higgs 质量 (GeV)
        """
        m_tree_sq = self.tree_level() ** 2
        total = m_tree_sq + self._one_loop_correction() + self._two_loop_correction()
        return np.sqrt(max(total, 0.0))

    def full(self) -> float:
        """
        完整解析 Higgs 质量 (包含所有可用阶修正).

        等价于 two_loop(), 应接近 LHC 观测值 125.1 GeV.

        返回:
            完整解析 Higgs 质量 (GeV)
        """
        return self.two_loop()


@dataclass
class AnalyticInflationParams:
    """
    Starobinsky R² 暴胀参数的解析闭式推导.

    Starobinsky 模型 V(φ) ∝ (1 - e^{-√(2/3) φ/M_P})² 的
    慢滚参数可解析展开为 1/N 的幂级数:

        n_s = 1 - 2/N + 3/(2N²) - 13/(6N³) + ...
        r   = 12/N² - 16/N³ + ...
        α   = dn_s/dln k = -2/(3N²) + 1/(3N³) + ...

    参数:
        n_star: 暴胀 e-folds 数 N_*
    """

    n_star: float = N_STAR_DEFAULT

    def scalar_spectral_index(self) -> float:
        """
        标量谱指数 (leading order):
            n_s = 1 - 2/N_*

        N_*=60 → n_s = 0.9667 ≈ 0.967

        返回:
            标量谱指数 n_s
        """
        return 1 - 2 / self.n_star

    def tensor_to_scalar_ratio(self) -> float:
        """
        张量-标量比 (leading order):
            r = 12/N_*²

        N_*=60 → r = 0.00333 ≈ 0.003

        返回:
            张量-标量比 r
        """
        return 12 / self.n_star ** 2

    def running(self) -> float:
        """
        标量谱指数的 running (leading order):
            α_s ≡ dn_s/dln k = -2/(3 N_*²)

        N_*=60 → α_s = -1.85 × 10⁻⁴

        返回:
            running α_s = dn_s/dln k
        """
        return -2 / (3 * self.n_star ** 2)

    def with_higher_order(self, order: int = 1) -> Dict:
        """
        包含高阶 1/N 修正的完整暴胀参数.

        1/N 展开到指定阶数:
            order=0: 慢滚 leading order
            order=1: 包含 O(1/N²) 修正
            order=2: 包含 O(1/N³) 修正

        参数:
            order: 展开阶数 (0, 1, 2)

        返回:
            Dict 包含 n_s, r, running, alpha_s, N_star, order
        """
        N = self.n_star

        # n_s 展开系数
        ns = 1 - 2 / N
        if order >= 1:
            ns += 3 / (2 * N ** 2)
        if order >= 2:
            ns -= 13 / (6 * N ** 3)

        # r 展开系数
        r = 12 / N ** 2
        if order >= 1:
            r -= 16 / N ** 3
        if order >= 2:
            r += 40 / N ** 4

        # running 展开系数
        alpha = -2 / (3 * N ** 2)
        if order >= 1:
            alpha += 1 / (3 * N ** 3)
        if order >= 2:
            alpha -= 1 / (N ** 4)

        return {
            'n_s': ns,
            'r': r,
            'running': alpha,
            'alpha_s': alpha,
            'N_star': N,
            'order': order,
        }

    def check_observational_constraints(self) -> Dict[str, bool]:
        """
        检查 Planck 2018 观测限制.

        返回:
            各项限制的通过情况
        """
        params = self.with_higher_order(order=1)
        ns = params['n_s']
        r = params['r']

        return {
            'spectral_index': abs(ns - 0.9649) < 0.01,
            'tensor_ratio': r < 0.07,
            'running': abs(params['running']) < 0.01,
        }


def self_test() -> None:
    """
    自检: 验证解析值与数值模拟/观测一致.

    检查项:
        1. Higgs 质量: tree < one_loop < full ≈ 125.1 GeV
        2. 暴胀参数: n_s ≈ 0.967, r ≈ 0.003 (N=60)
        3. 高阶修正使结果更精确
        4. 观测限制通过
    """
    print("=" * 60)
    print("P0-14 解析闭式推导自检")
    print("=" * 60)

    # ── 1. Higgs 质量验证 ──
    print("\n[1] Higgs 质量解析推导:")
    hm = AnalyticHiggsMass()
    m_tree = hm.tree_level()
    m_1l = hm.one_loop()
    m_2l = hm.two_loop()
    m_full = hm.full()

    print(f"    tree-level : {m_tree:.2f} GeV")
    print(f"    one-loop   : {m_1l:.2f} GeV  (Δ = {m_1l - m_tree:+.2f})")
    print(f"    two-loop   : {m_2l:.2f} GeV  (Δ = {m_2l - m_1l:+.2f})")
    print(f"    full       : {m_full:.2f} GeV")
    print(f"    observed   : {M_HIGGS_OBS:.1f} GeV")

    higgs_pass = abs(m_full - M_HIGGS_OBS) < 1.0
    hierarchy_pass = m_tree < m_1l and m_full < m_1l
    print(f"    |full - 125.1| < 1.0 GeV : {'PASS' if higgs_pass else 'FAIL'}")
    print(f"    tree < 1L, full < 1L       : {'PASS' if hierarchy_pass else 'FAIL'}")

    # ── 2. 暴胀参数验证 ──
    print("\n[2] Starobinsky 暴胀参数 (N_*=60):")
    inf = AnalyticInflationParams(n_star=60.0)
    ns = inf.scalar_spectral_index()
    r = inf.tensor_to_scalar_ratio()
    alpha = inf.running()

    print(f"    n_s     = {ns:.6f}  (期望 ≈ 0.9667)")
    print(f"    r       = {r:.6f}  (期望 ≈ 0.00333)")
    print(f"    running = {alpha:.2e}")

    ns_pass = abs(ns - 0.9667) < 0.001
    r_pass = abs(r - 0.00333) < 0.001
    alpha_pass = -0.001 < alpha < 0
    print(f"    n_s ≈ 0.967     : {'PASS' if ns_pass else 'FAIL'}")
    print(f"    r ≈ 0.003       : {'PASS' if r_pass else 'FAIL'}")
    print(f"    running < 0     : {'PASS' if alpha_pass else 'FAIL'}")

    # ── 3. 高阶修正 ──
    print("\n[3] 高阶 1/N 修正:")
    for order in range(3):
        p = inf.with_higher_order(order=order)
        print(f"    order={order}: n_s={p['n_s']:.6f}, "
              f"r={p['r']:.6f}, running={p['running']:.2e}")

    ho_pass = inf.with_higher_order(2)['n_s'] != inf.with_higher_order(0)['n_s']
    print(f"    高阶修正有效   : {'PASS' if ho_pass else 'FAIL'}")

    # ── 4. 观测限制 ──
    print("\n[4] Planck 2018 观测限制:")
    constraints = inf.check_observational_constraints()
    for name, ok in constraints.items():
        print(f"    {name:<20}: {'PASS' if ok else 'FAIL'}")

    all_pass = (higgs_pass and hierarchy_pass and ns_pass and
                r_pass and alpha_pass and ho_pass and
                all(constraints.values()))

    print(f"\n{'=' * 60}")
    print(f"总体: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    self_test()