"""
紧致化模块测试

测试紧致化框架的各个组件:
1. Ricci 平坦流形 (CY, G2, Spin7)
2. 模空间 (Kähler, 复结构)
3. 稳定性分析 (K 稳定性，斜率稳定性，Tian 稳定性)
4. 通量紧致化
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
from pathlib import Path
import numpy as np

# 添加路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.compactification import (
    CalabiYauManifold,
    G2Manifold,
    Spin7Manifold,
    KahlerModuli,
    ComplexStructureModuli,
    ModuliStabilization,
    KSlopeStability,
    SlopeStability,
    TianStability,
    FluxCompactification,
    GFlux,
    Superpotential,
)


def test_ricci_flat_manifolds():
    """测试 Ricci 平坦流形"""
    print("=" * 70)
    print("测试 Ricci 平坦流形")
    print("=" * 70)
    
    # 1. Calabi-Yau 流形
    print("\n1. Calabi-Yau 流形:")
    cy = CalabiYauManifold(dimension=6, hodge_numbers=(1, 101))
    cy.display_properties()
    
    # 验证 Ricci 平坦
    is_ricci_flat = cy.verify_ricci_flat()
    print(f"Ricci 平坦验证：{'✓ 通过' if is_ricci_flat else '✗ 失败'}")
    
    # 2. G2 流形
    print("\n2. G2 流形:")
    g2 = G2Manifold(dimension=7, hodge_numbers=(1, 101))
    g2.display_properties()
    
    is_ricci_flat_g2 = g2.verify_ricci_flat()
    print(f"Ricci 平坦验证：{'✓ 通过' if is_ricci_flat_g2 else '✗ 失败'}")
    
    # 3. Spin(7) 流形
    print("\n3. Spin(7) 流形:")
    spin7 = Spin7Manifold(dimension=8)
    spin7.display_properties()
    
    is_ricci_flat_spin7 = spin7.verify_ricci_flat()
    print(f"Ricci 平坦验证：{'✓ 通过' if is_ricci_flat_spin7 else '✗ 失败'}")
    
    print("\n✓ Ricci 平坦流形测试完成\n")
    return True


def test_moduli_space():
    """测试模空间"""
    print("=" * 70)
    print("测试模空间")
    print("=" * 70)
    
    # 1. Kähler 模空间
    print("\n1. Kähler 模空间:")
    kahler_moduli = KahlerModuli(hodge_number=1)
    
    print(f"   模空间维度：{kahler_moduli.dimension}")
    print(f"   模场：{kahler_moduli.moduli_fields}")
    
    # Kähler 势
    K = kahler_moduli.compute_kahler_potential()
    print(f"   Kähler 势：K = {K:.4f}")
    
    # 体积
    V = kahler_moduli.compute_total_volume()
    print(f"   总体积：V = {V:.4f}")
    
    # 度量
    G = kahler_moduli.compute_kahler_metric()
    print(f"   度量：G = {G}")
    
    # 2. 复结构模空间
    print("\n2. 复结构模空间:")
    cs_moduli = ComplexStructureModuli(hodge_number=1)
    
    print(f"   模空间维度：{cs_moduli.dimension}")
    print(f"   模场：{cs_moduli.moduli_fields[:3]}...")  # 只显示前 3 个
    
    # Kähler 势
    K_cs = cs_moduli.compute_kahler_potential()
    print(f"   Kähler 势：K = {K_cs:.4f}")
    
    # Picard-Fuchs 方程
    print(f"   {cs_moduli.get_picard_fuchs_equation()}")
    
    # 3. 模稳定
    print("\n3. 模稳定机制:")
    stabilization = ModuliStabilization()
    stabilization.display_stabilization_info()
    
    print("\n✓ 模空间测试完成\n")
    return True


def test_stability_analysis():
    """测试稳定性分析"""
    print("=" * 70)
    print("测试稳定性分析")
    print("=" * 70)
    
    # 1. K 稳定性
    print("\n1. K 稳定性:")
    k_stability = KSlopeStability(dimension=3)
    k_stability.display_analysis()
    
    # 2. 斜率稳定性
    print("\n2. 斜率稳定性 (μ-稳定性):")
    slope_stability = SlopeStability(dimension=2)
    slope_stability.display_analysis()
    
    # 3. Tian 稳定性
    print("\n3. Tian 稳定性 (Kähler-Ricci 流):")
    tian_stability = TianStability(compactification_type='calabi_yau')
    tian_stability.display_analysis()
    
    print("\n✓ 稳定性分析测试完成\n")
    return True


def test_flux_compactification():
    """测试通量紧致化"""
    print("=" * 70)
    print("测试通量紧致化")
    print("=" * 70)
    
    # 1. G 通量
    print("\n1. G 通量:")
    g_flux = GFlux(flux_type='G4')
    flux_number = g_flux.compute_flux_number()
    print(f"   通量类型：{g_flux.flux_type}")
    print(f"   通量数：N_flux = {flux_number:.2f}")
    
    # 2. 超势
    print("\n2. 超势:")
    superpot = Superpotential(flux=g_flux)
    W = superpot.compute_m_theory_superpotential()
    print(f"   M 理论超势：W = {W:.4f}")
    
    # 3. 通量紧致化
    print("\n3. 通量紧致化:")
    flux_comp = FluxCompactification(compactification_type='M_theory_CY4')
    flux_comp.display_properties()
    
    # 真空
    vacuum = flux_comp.find_vacuum()
    print(f"真空类型：{vacuum['type']}")
    print(f"宇宙学常数：Λ = {vacuum['cosmological_constant']:.4f}")
    
    print("\n✓ 通量紧致化测试完成\n")
    return True


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("紧致化模块测试")
    print("=" * 70 + "\n")
    
    try:
        # 测试 1: Ricci 平坦流形
        test_ricci_flat_manifolds()
        
        # 测试 2: 模空间
        test_moduli_space()
        
        # 测试 3: 稳定性分析
        test_stability_analysis()
        
        # 测试 4: 通量紧致化
        test_flux_compactification()
        
        print("=" * 70)
        print("所有紧致化测试完成！✓")
        print("=" * 70 + "\n")
        
        return True
        
    except Exception as e:
        print(f"\n✗ 测试失败：{e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
