"""
Calabi-Yau 流形模块测试
验证拓扑不变量、Hodge 数、镜像对称等

测试用例：
1. Hodge 钻石结构
2. 五次三维流形
3. 欧拉示性数计算
4. Chern 类计算
5. 镜像对称验证
"""

import numpy as np
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.calabi_yau import (
    compute_hodge_numbers,
    compute_euler_characteristic,
    compute_chern_classes,
    HodgeDiamond,
    CalabiYauManifold,
    CalabiYauThreefold,
    CalabiYauFourfold,
    QuinticThreefold,
    FermatQuintic,
    MirrorSymmetry
)


def test_hodge_diamond():
    """测试 1: Hodge 钻石结构"""
    print("\n" + "="*70)
    print("测试 1: Hodge 钻石结构")
    print("="*70)
    
    # 创建五次三维流形的 Hodge 钻石
    hodge_data = {
        (0, 0): 1,
        (1, 1): 1,
        (2, 1): 101,
        (1, 2): 101,
        (2, 2): 1,
        (3, 3): 1,
    }
    
    hodge_diamond = HodgeDiamond(dimension=3, hodge_numbers=hodge_data)
    
    print(f"\nHodge 钻石:")
    hodge_diamond.display()
    
    # 验证 Hodge 数
    h11 = hodge_diamond.get(1, 1)
    h21 = hodge_diamond.get(2, 1)
    
    print(f"\n关键 Hodge 数:")
    print(f"  h^{{1,1}} = {h11}")
    print(f"  h^{{2,1}} = {h21}")
    
    # 验证
    assert h11 == 1, "五次流形的 h^{1,1} 应为 1"
    assert h21 == 101, "五次流形的 h^{2,1} 应为 101"
    
    print("\n[OK] Hodge 钻石测试通过")
    return True


def test_quintic_threefold():
    """测试 2: 五次三维流形"""
    print("\n" + "="*70)
    print("测试 2: 五次三维流形 (Quintic Threefold)")
    print("="*70)
    
    # 创建五次三维流形
    quintic = QuinticThreefold()
    
    print(f"\n五次三维流形的基本性质:")
    quintic.display_properties()
    
    # 验证拓扑不变量
    h11 = quintic.get_hodge_number(1, 1)
    h21 = quintic.get_hodge_number(2, 1)
    euler = quintic.euler_characteristic
    
    print(f"\n验证拓扑不变量:")
    print(f"  h^{{1,1}} = {h11} (应为 1)")
    print(f"  h^{{2,1}} = {h21} (应为 101)")
    print(f"  欧拉示性数 χ = {euler} (应为 -200)")
    
    # 验证
    assert h11 == 1, "h^{1,1} 应为 1"
    assert h21 == 101, "h^{2,1} 应为 101"
    assert euler == -200, "欧拉示性数应为 -200"
    
    # 验证 Calabi-Yau 条件
    cy_check = quintic.is_calabi_yau()
    print(f"\nCalabi-Yau 条件验证：{'通过' if cy_check else '失败'}")
    assert cy_check, "应满足 Calabi-Yau 条件"
    
    # Fermat 五次
    print(f"\nFermat 五次流形:")
    fermat = FermatQuintic()
    fermat.display_detailed_properties()
    
    print("\n[OK] 五次三维流形测试通过")
    return True


def test_euler_characteristic():
    """测试 3: 欧拉示性数计算"""
    print("\n" + "="*70)
    print("测试 3: 欧拉示性数计算")
    print("="*70)
    
    # 测试不同流形的欧拉示性数
    
    # 1. 五次三维流形
    hodge_quintic = {
        (0, 0): 1, (1, 1): 1, (2, 1): 101, (1, 2): 101,
        (2, 2): 1, (3, 3): 1
    }
    euler_quintic = compute_euler_characteristic(hodge_quintic, dimension=3)
    print(f"\n五次三维流形：χ = {euler_quintic} (应为 -200)")
    assert euler_quintic == -200, "五次流形欧拉数应为 -200"
    
    # 2. K3 曲面
    hodge_k3 = {
        (0, 0): 1, (0, 1): 0, (1, 0): 0, (0, 2): 0, (2, 0): 0,
        (1, 1): 20, (1, 2): 0, (2, 1): 0, (2, 2): 1
    }
    euler_k3 = compute_euler_characteristic(hodge_k3, dimension=2)
    print(f"K3 曲面：χ = {euler_k3} (应为 24)")
    assert euler_k3 == 24, "K3 曲面欧拉数应为 24"
    
    # 3. 一般 CY 3-fold
    hodge_general = {
        (0, 0): 1, (1, 1): 2, (2, 1): 50, (1, 2): 50,
        (2, 2): 2, (3, 3): 1
    }
    euler_general = compute_euler_characteristic(hodge_general, dimension=3)
    print(f"一般 CY 3-fold: χ = {euler_general} (应为 2(2-50)=-96)")
    assert euler_general == -96, "计算错误"
    
    print("\n[OK] 欧拉示性数测试通过")
    return True


def test_chern_classes():
    """测试 4: Chern 类计算"""
    print("\n" + "="*70)
    print("测试 4: Chern 类计算")
    print("="*70)
    
    # 五次三维流形
    manifold_data = {
        'dimension': 3,
        'type': 'quintic'
    }
    
    chern = compute_chern_classes(manifold_data)
    
    print(f"\n五次三维流形的 Chern 类:")
    print(f"  c_0 = {chern[0]} (应为 1)")
    print(f"  c_1 = {chern[1]} (应为 0, CY 条件)")
    print(f"  c_2 = {chern[2]} (应为 10)")
    print(f"  c_3 = {chern[3]} (应为 -200)")
    
    # 验证
    assert chern[0] == 1, "c_0 应为 1"
    assert chern[1] == 0, "c_1 应为 0 (CY 条件)"
    assert chern[2] == 10, "c_2 应为 10"
    assert chern[3] == -200, "c_3 应为 -200"
    
    # 验证 c_1 = 0 是 CY 条件
    print(f"\nCalabi-Yau 条件 c_1 = 0: {'满足' if chern[1] == 0 else '不满足'}")
    
    print("\n[OK] Chern 类测试通过")
    return True


def test_mirror_symmetry():
    """测试 5: 镜像对称"""
    print("\n" + "="*70)
    print("测试 5: 镜像对称")
    print("="*70)
    
    # 创建 Fermat 五次流形
    fermat = FermatQuintic()
    
    print(f"\n原流形 (Fermat 五次):")
    fermat.display_properties()
    
    # 构造镜像
    mirror_sym = MirrorSymmetry(original_manifold=fermat)
    
    if mirror_sym.mirror_manifold:
        print(f"\n镜像流形:")
        mirror_sym.mirror_manifold.display_properties()
        
        # 验证镜像对称关系
        verification = mirror_sym.verify_mirror_symmetry()
        
        print(f"\n镜像对称验证:")
        print(f"  h^{{1,1}}(M) = h^{{2,1}}(W): {verification.get('h11_check', False)}")
        print(f"  h^{{2,1}}(M) = h^{{1,1}}(W): {verification.get('h21_check', False)}")
        print(f"  χ(M) = -χ(W): {verification.get('euler_check', False)}")
        print(f"  验证通过：{'✓' if verification.get('verified', False) else '✗'}")
        
        # 验证
        assert verification.get('h11_check', False), "h^{1,1}(M) 应等于 h^{2,1}(W)"
        assert verification.get('h21_check', False), "h^{2,1}(M) 应等于 h^{1,1}(W)"
        assert verification.get('euler_check', False), "χ(M) 应等于 -χ(W)"
        assert verification.get('verified', False), "镜像对称应验证通过"
    else:
        print("\n[WARN] 镜像流形构造失败")
        return False
    
    # 镜像映射
    mirror_map = mirror_sym.get_mirror_map()
    print(f"\n镜像映射:")
    for key, value in mirror_map.items():
        print(f"\n{key}:")
        for subkey, subvalue in value.items():
            print(f"  {subkey}: {subvalue}")
    
    print("\n[OK] 镜像对称测试通过")
    return True


def test_betti_numbers():
    """测试 6: Betti 数计算"""
    print("\n" + "="*70)
    print("测试 6: Betti 数计算")
    print("="*70)
    
    # 五次三维流形
    quintic = QuinticThreefold()
    
    betti_numbers = quintic.get_all_betti_numbers()
    
    print(f"\n五次三维流形的 Betti 数:")
    for k, b_k in enumerate(betti_numbers):
        print(f"  b_{k} = {b_k}")
    
    # 验证关键 Betti 数
    # b_0 = 1, b_1 = 0, b_2 = h^{1,1} = 1, b_3 = 2 + 2h^{2,1} = 204, ...
    assert betti_numbers[0] == 1, "b_0 应为 1"
    assert betti_numbers[1] == 0, "b_1 应为 0"
    assert betti_numbers[2] == 1, "b_2 应为 1"
    assert betti_numbers[3] == 204, "b_3 应为 204 (2 + 2*101)"
    
    print(f"\nBetti 数验证通过")
    
    print("\n[OK] Betti 数测试通过")
    return True


def main():
    """运行所有测试"""
    print("\n" + "="*70)
    print("Calabi-Yau 流形模块测试套件")
    print("="*70)
    
    tests = [
        ("Hodge 钻石", test_hodge_diamond),
        ("五次三维流形", test_quintic_threefold),
        ("欧拉示性数", test_euler_characteristic),
        ("Chern 类", test_chern_classes),
        ("镜像对称", test_mirror_symmetry),
        ("Betti 数", test_betti_numbers)
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result, None))
        except Exception as e:
            results.append((name, False, str(e)))
            print(f"\n[FAIL] {name} 测试失败：{e}")
            import traceback
            traceback.print_exc()
    
    # 总结
    print("\n" + "="*70)
    print("测试总结")
    print("="*70)
    
    passed = sum(1 for _, result, _ in results if result)
    total = len(results)
    
    for name, result, error in results:
        status = "[OK] 通过" if result else f"[FAIL] 失败 ({error})"
        print(f"{name}: {status}")
    
    print(f"\n总计：{passed}/{total} 测试通过")
    print("="*70)
    
    return passed == total


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
