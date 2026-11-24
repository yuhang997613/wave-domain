"""
维度约化模块测试

测试维度约化框架的各个组件:
1. KK 理论 (圆周紧致化)
2. 有效作用量
3. 粒子谱和质量矩阵
4. 耦合常数
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
from pathlib import Path
import numpy as np

# 添加路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.dimensional_reduction import (
    KKTheory,
    KKMode,
    KKTower,
    EffectiveAction,
    DimensionalReduction,
    CompactificationVolume,
    ParticleSpectrum,
    MassMatrix,
    CouplingConstants,
)


def test_kk_theory():
    """测试 KK 理论"""
    print("=" * 70)
    print("测试 Kaluza-Klein 理论")
    print("=" * 70)
    
    # 1. 单个 KK 模式
    print("\n1. 单个 KK 模式:")
    mode = KKMode.from_compactification_radius(n=1, radius=1.0)
    print(f"   n={mode.mode_number}, m={mode.mass:.4f}")
    print(f"   是否零模：{'是' if mode.is_zero_mode() else '否'}")
    
    # 2. KK 塔
    print("\n2. KK 塔:")
    tower = KKTower(compactification_radius=1.0, max_mode=5)
    tower.display_spectrum()
    
    # 3. 5D→4D KK 理论
    print("\n3. 5D→4D KK 理论:")
    kk_5d = KKTheory.from_5d_to_4d(radius=1.0)
    kk_5d.display_properties()
    
    # 计算 KK 质量
    tower_5d = kk_5d.compute_kk_masses(field_type='scalar')
    print(f"   KK 质量谱：{tower_5d.get_mass_spectrum()[:5]}")
    
    # 4. 11D→4D KK 理论 (M 理论)
    print("\n4. 11D→4D KK 理论 (M 理论紧致化):")
    kk_11d = KKTheory.from_11d_to_4d(compactification_scheme='calabi_yau')
    kk_11d.display_properties()
    
    # 规范对称性
    gauge = kk_11d.analyze_gauge_symmetry()
    print(f"   规范群：{gauge['gauge_group']}")
    
    print("\n✓ KK 理论测试完成\n")
    return True


def test_effective_action():
    """测试有效作用量"""
    print("=" * 70)
    print("测试有效作用量")
    print("=" * 70)
    
    # 1. 紧致化体积
    print("\n1. 紧致化体积:")
    volume = CompactificationVolume.from_radii(
        radii=np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        geometry_type='torus'
    )
    volume.display_properties()
    
    # 2. 维度约化
    print("\n2. 10D→4D 维度约化:")
    dr = DimensionalReduction(higher_dimension=10, lower_dimension=4)
    dr.compact_volume = volume
    dr.display_reduction_result()
    
    # Planck 质量
    M_4 = dr.compute_effective_planck_mass()
    print(f"   4D Planck 质量：M_4 = {M_4:.4f}")
    
    # 3. 有效作用量
    print("\n3. 4D 有效作用量:")
    action = EffectiveAction(dimension=4, planck_mass=M_4)
    action.display_action()
    
    print("\n✓ 有效作用量测试完成\n")
    return True


def test_particle_spectrum():
    """测试粒子谱"""
    print("=" * 70)
    print("测试粒子谱")
    print("=" * 70)
    
    # 1. 标准模型粒子谱
    print("\n1. 标准模型粒子谱:")
    spectrum = ParticleSpectrum(gauge_group='Standard Model')
    spectrum.display_spectrum()
    
    # 2. 添加 KK 激发态
    print("\n2. 添加 KK 激发态:")
    spectrum.add_kk_excitations(kk_scale=1000.0, n_levels=2)
    print(f"   总粒子数：{len(spectrum.particles)}")
    print(f"   KK 激发态数：{len(spectrum.particles) - 17}")
    
    # 显示几个 KK 激发态
    kk_particles = [p for p in spectrum.particles if p.get('kk_level', 0) > 0]
    if kk_particles:
        print(f"\n   前 5 个 KK 激发态:")
        for p in kk_particles[:5]:
            print(f"      {p['name']}: m = {p['mass']:.2f}")
    
    # 3. 质量矩阵
    print("\n3. 质量矩阵:")
    mass_mat = MassMatrix(n_fermions=15)
    mass_mat.display_mass_matrix()
    
    # 质量等级
    hierarchy = mass_mat.get_mass_hierarchy()
    print(f"   质量比率：{hierarchy['ratio']:.2e}")
    
    # 4. 添加 KK 贡献
    print("\n4. KK 贡献到质量矩阵:")
    mass_mat.add_kk_contributions(kk_scale=100.0)
    mass_mat.display_mass_matrix()
    
    print("\n✓ 粒子谱测试完成\n")
    return True


def test_coupling_constants():
    """测试耦合常数"""
    print("=" * 70)
    print("测试耦合常数")
    print("=" * 70)
    
    # 1. 标准模型耦合
    print("\n1. 标准模型耦合常数:")
    couplings = CouplingConstants()
    couplings.display_couplings()
    
    # 2. 精细结构常数
    print("\n2. 精细结构常数:")
    alpha = couplings.get_fine_structure_constants()
    print(f"   α_em = {alpha['alpha_em']:.6f} (1/α ≈ {1/alpha['alpha_em']:.1f})")
    print(f"   α_weak = {alpha['alpha_weak']:.6f}")
    print(f"   α_strong = {alpha['alpha_strong']:.6f}")
    
    # 3. 规范统一
    print("\n3. 规范统一检查:")
    unified = couplings.check_gauge_unification(energy_scale=1e16)
    print(f"   在 GUT 标度 (10¹⁶ GeV): {'✓ 统一' if unified else '✗ 不统一'}")
    
    # 4. 紧致化效应
    print("\n4. 紧致化对耦合的影响:")
    couplings.compactification_volume = 10.0
    couplings._compute_effective_couplings()
    print(f"   紧致化体积：V = {couplings.compactification_volume}")
    print(f"   有效耦合:")
    print(f"      g1_eff = {couplings.g1_eff:.3f}")
    print(f"      g2_eff = {couplings.g2_eff:.3f}")
    print(f"      g3_eff = {couplings.g3_eff:.3f}")
    
    print("\n✓ 耦合常数测试完成\n")
    return True


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("维度约化模块测试")
    print("=" * 70 + "\n")
    
    try:
        # 测试 1: KK 理论
        test_kk_theory()
        
        # 测试 2: 有效作用量
        test_effective_action()
        
        # 测试 3: 粒子谱
        test_particle_spectrum()
        
        # 测试 4: 耦合常数
        test_coupling_constants()
        
        print("=" * 70)
        print("所有维度约化测试完成！✓")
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
