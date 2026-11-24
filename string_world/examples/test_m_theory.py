"""
M 理论模块测试

测试 M 理论框架的各个组件:
1. 超对称代数
2. 11 维超引力
3. M2/M5 膜
4. 对偶性网络
5. M 理论核心类
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
from pathlib import Path
import numpy as np

# 添加路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.m_theory import (
    SuperAlgebra,
    SuperCharge,
    SUSYAlgebra,
    Supergravity11D,
    M2Brane,
    M5Brane,
    DualityNetwork,
    S_Duality,
    T_Duality,
    U_Duality,
    MTheory,
    MTheoryVacuum,
    Compactification,
)


def test_superalgebra():
    """测试超对称代数"""
    print("=" * 70)
    print("测试超对称代数")
    print("=" * 70)
    
    # 创建 11 维超对称代数
    susy_alg = SUSYAlgebra(dimension=11, n_susy=1)
    
    print(f"\n代数结构:")
    structure = susy_alg.get_algebra_structure()
    for key, value in structure.items():
        print(f"   {key}: {value}")
    
    # 验证代数关系
    print(f"\n验证代数关系:")
    is_valid = susy_alg.verify_algebra_relations()
    print(f"   代数关系：{'✓ 满足' if is_valid else '✗ 不满足'}")
    
    # BPS 边界
    print(f"\nBPS 边界计算:")
    bps_result = susy_alg.compute_bps_bound(
        mass=1.0,
        charges={'electric': 0.5, 'magnetic': 0.5}
    )
    print(f"   BPS 边界：{bps_result['bps_bound']:.4f}")
    print(f"   质量：{bps_result['mass']}")
    print(f"   是否 BPS 态：{'✓ 是' if bps_result['is_bps_state'] else '✗ 否'}")
    print(f"   保持超对称：{bps_result['preserved_susy']}/32")
    
    print("\n✓ 超对称代数测试完成\n")
    return True


def test_supergravity_11d():
    """测试 11 维超引力"""
    print("=" * 70)
    print("测试 11 维超引力")
    print("=" * 70)
    
    # 创建超引力对象
    sugra = Supergravity11D()
    
    print(f"\n场内容:")
    print(f"   度规：g_μν (44 个自由度)")
    print(f"   引力微子：ψ_μ (128 个自由度)")
    print(f"   3-形式：A_μνρ (84 个自由度)")
    
    # 计算作用量
    print(f"\n计算作用量:")
    action = sugra.compute_action(spacetime_volume=1.0)
    print(f"   Einstein-Hilbert 项：{action['einstein_hilbert']:.4f}")
    print(f"   3-形式动能项：{action['three_form_kinetic']:.4f}")
    print(f"   引力微子动能项：{action['gravitino_kinetic']:.4f}")
    print(f"   Chern-Simons 项：{action['chern_simons']:.4f}")
    print(f"   总作用量：{action['total']:.4f}")
    
    # 运动方程
    print(f"\n运动方程:")
    eom = sugra.get_equations_of_motion()
    for field, equation in eom.items():
        print(f"   {field}: {equation}")
    
    # 超对称变换
    print(f"\n超对称变换:")
    susy_transforms = sugra.get_supersymmetry_transformations()
    for field, transform in susy_transforms.items():
        print(f"   {field}: {transform}")
    
    # 验证超对称不变性
    print(f"\n超对称不变性:")
    is_invariant = sugra.verify_susy_invariance()
    print(f"   不变性：{'✓ 满足' if is_invariant else '✗ 不满足'}")
    
    print("\n✓ 11 维超引力测试完成\n")
    return True


def test_m2_brane():
    """测试 M2 膜"""
    print("=" * 70)
    print("测试 M2 膜")
    print("=" * 70)
    
    # 创建 M2 膜
    m2 = M2Brane.create_bps_solution()
    
    print(f"\nM2 膜性质:")
    print(f"   世界体维度：3 (2+1)")
    print(f"   张力：T_M2 = {m2.tension:.4f}")
    print(f"   保持超对称：{m2.get_preserved_susy()}/32")
    
    # 引力背景解
    print(f"\n引力背景解 (r=1.0):")
    metric = m2.get_metric_solution(radial_distance=1.0)
    print(f"   调和函数：H(r) = {metric['harmonic_function']:.4f}")
    print(f"   世界体度规：{metric['worldvolume_metric']:.4f}")
    print(f"   横向度规：{metric['transverse_metric']:.4f}")
    print(f"   视界半径：{metric['horizon_radius']:.4f}")
    
    # 膜荷
    print(f"\n膜荷:")
    charge = m2.compute_charge()
    print(f"   Q_M2 = {charge:.4f}")
    
    # 有效作用量
    print(f"\n有效作用量:")
    print(f"   {m2.get_effective_action()}")
    
    print("\n✓ M2 膜测试完成\n")
    return True


def test_m5_brane():
    """测试 M5 膜"""
    print("=" * 70)
    print("测试 M5 膜")
    print("=" * 70)
    
    # 创建 M5 膜
    m5 = M5Brane.create_bps_solution()
    
    print(f"\nM5 膜性质:")
    print(f"   世界体维度：6 (5+1)")
    print(f"   张力：T_M5 = {m5.tension:.6f}")
    print(f"   保持超对称：{m5.get_preserved_susy()}/32")
    
    # 引力背景解
    print(f"\n引力背景解 (r=1.0):")
    metric = m5.get_metric_solution(radial_distance=1.0)
    print(f"   调和函数：H(r) = {metric['harmonic_function']:.4f}")
    print(f"   世界体度规：{metric['worldvolume_metric']:.4f}")
    print(f"   横向度规：{metric['transverse_metric']:.4f}")
    print(f"   视界半径：{metric['horizon_radius']:.4f}")
    
    # 自对偶场
    print(f"\n自对偶场方程:")
    print(f"   {m5.get_self_dual_field_equation()}")
    
    # 膜荷
    print(f"\n膜荷:")
    charge = m5.compute_charge()
    print(f"   Q_M5 = {charge:.4f}")
    
    print("\n✓ M5 膜测试完成\n")
    return True


def test_duality_network():
    """测试对偶性网络"""
    print("=" * 70)
    print("测试对偶性网络")
    print("=" * 70)
    
    # 创建对偶性网络
    network = DualityNetwork()
    
    print("\n弦理论 web:")
    print(network.visualize_web())
    
    # S 对偶
    print("\nS 对偶测试:")
    s_dual = S_Duality(g_s=0.1, theory_type='IIB')
    print(f"   原始耦合：g_s = {s_dual.g_s}")
    print(f"   对偶耦合：g_s' = {s_dual.g_s_dual}")
    print(f"   {s_dual.map_strings_to_d1()}")
    
    # T 对偶
    print("\nT 对偶测试:")
    t_dual = T_Duality(radius=1.0, n_compact=1)
    print(f"   原始半径：R = {t_dual.radius}")
    print(f"   对偶半径：R' = {t_dual.radius_dual}")
    
    # 质量谱不变性
    mass_result = t_dual.transform_mass_spectrum(n=1, w=1)
    print(f"   原始质量²：{mass_result['M2_original']:.4f}")
    print(f"   对偶质量²：{mass_result['M2_dual']:.4f}")
    print(f"   不变性：{'✓ 满足' if mass_result['invariant'] else '✗ 不满足'}")
    
    # U 对偶
    print("\nU 对偶测试:")
    u_dual = U_Duality(n_compact=7)
    print(f"   紧致化维度：{u_dual.n_compact}")
    print(f"   对偶群：{u_dual.get_u_duality_group()}")
    print(f"   荷多重态:")
    for mult in u_dual.get_charge_multiplet():
        print(f"      - {mult}")
    
    # 对偶链
    print("\n对偶链:")
    chain = network.get_duality_chain('M 理论', 'IIB 弦')
    print(f"   M 理论 → IIB 弦：{' → '.join(chain)}")
    
    print("\n✓ 对偶性网络测试完成\n")
    return True


def test_m_theory_core():
    """测试 M 理论核心类"""
    print("=" * 70)
    print("测试 M 理论核心类")
    print("=" * 70)
    
    # 创建 M 理论对象 (平直真空)
    print("\n1. 平直时空 M 理论:")
    mtheory_flat = MTheory.create_flat_vacuum()
    print(f"   维度：{mtheory_flat.dimension}")
    print(f"   超对称：{mtheory_flat.supersymmetry}")
    print(f"   低能极限：{mtheory_flat.get_low_energy_limit()}")
    
    # 创建圆周紧致化
    print("\n2. 圆周紧致化 (联系 IIA):")
    mtheory_circle = MTheory.create_compactified_on_circle(radius=1.0)
    print(f"   紧致化流形：{mtheory_circle.compactification.manifold}")
    print(f"   紧致维度：{mtheory_circle.compactification.compact_dim}")
    print(f"   非紧致维度：{mtheory_circle.compactification.noncompact_dim}")
    print(f"   低能极限：{mtheory_circle.get_low_energy_limit()}")
    
    # 创建 Calabi-Yau 紧致化
    print("\n3. Calabi-Yau 紧致化:")
    mtheory_cy = MTheory.create_calabi_yau_compactification(h11=1.0, h21=101.0)
    print(f"   紧致化流形：{mtheory_cy.compactification.manifold}")
    print(f"   Hodge 数：h¹¹={mtheory_cy.compactification.moduli['h11']}, "
          f"h²¹={mtheory_cy.compactification.moduli['h21']}")
    print(f"   有效理论：4D N=1 超引力")
    
    # BPS 态计数
    print("\n4. BPS 态计数:")
    bps = mtheory_flat.count_bps_states()
    print(f"   M2 膜：{bps['1/2 BPS (M2)']}个")
    print(f"   M5 膜：{bps['1/2 BPS (M5)']}个")
    print(f"   总 BPS 态：{bps['total_bps']}")
    
    # 弦理论极限
    print("\n5. 弦理论极限:")
    limits = mtheory_flat.get_string_theory_limit()
    for theory, relation in limits.items():
        print(f"   {theory}:")
        for key, value in relation.items():
            print(f"      {key}: {value}")
    
    # 显示完整性质
    print("\n6. 完整性质:")
    mtheory_flat.display_properties()
    
    print("\n✓ M 理论核心测试完成\n")
    return True


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("M 理论模块测试")
    print("=" * 70 + "\n")
    
    try:
        # 测试 1: 超对称代数
        test_superalgebra()
        
        # 测试 2: 11 维超引力
        test_supergravity_11d()
        
        # 测试 3: M2 膜
        test_m2_brane()
        
        # 测试 4: M5 膜
        test_m5_brane()
        
        # 测试 5: 对偶性网络
        test_duality_network()
        
        # 测试 6: M 理论核心
        test_m_theory_core()
        
        print("=" * 70)
        print("所有 M 理论测试完成！✓")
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
