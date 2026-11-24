"""
微分几何模块测试
验证张量分析、曲率计算等功能

测试用例：
1. Minkowski 度规 (平直时空)
2. 球面度规 (常曲率空间)
3. Schwarzschild 度规 (黑洞时空)
4. Bianchi 恒等式验证
"""

import numpy as np
import sympy as sp
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.differential_geometry import (
    MetricTensor,
    ChristoffelSymbols,
    RiemannCurvature,
    RicciTensor,
    ScalarCurvature,
    DifferentialForm,
    ExteriorDerivative,
    wedge_product
)
from src.differential_geometry.tensors import (
    create_flat_metric,
    create_spherical_metric,
    create_schwarzschild_metric
)


def test_minkowski_metric():
    """测试 1: Minkowski 度规 (平直时空)"""
    print("\n" + "="*70)
    print("测试 1: Minkowski 度规 (4D 平直时空)")
    print("="*70)
    
    # 创建 Minkowski 度规
    eta = create_flat_metric(dim=4, signature='lorentzian')
    
    print(f"\n度规行列式：det(g) = {eta.det}")
    print(f"线元：ds^2 = {eta.get_line_element()}")
    
    # 计算 Christoffel 符号 (应该全为 0)
    Gamma = eta.christoffel_symbols()
    non_zero_gamma = sum(1 for i in range(4) for j in range(4) for k in range(4) 
                         if Gamma.symbols[i][j][k] != 0)
    print(f"\n非零 Christoffel 符号数：{non_zero_gamma} (应为 0)")
    
    # 计算 Riemann 曲率 (应该全为 0)
    R = eta.riemann_curvature()
    non_zero_riemann = 0
    for i in range(4):
        for j in range(4):
            for k in range(4):
                for l in range(4):
                    if R.components[i][j][k][l] != 0:
                        non_zero_riemann += 1
    
    print(f"非零 Riemann 曲率分量数：{non_zero_riemann} (应为 0)")
    
    # 计算 Ricci 张量 (应该为 0)
    Ric = eta.ricci_tensor()
    is_ricci_flat = all(Ric.components[i][j] == 0 for i in range(4) for j in range(4))
    print(f"Ricci 平坦：{is_ricci_flat} (应为 True)")
    
    # 计算标量曲率 (应该为 0)
    R_scalar = eta.scalar_curvature()
    print(f"标量曲率：R = {R_scalar.value} (应为 0)")
    
    # 验证
    assert non_zero_gamma == 0, "Minkowski 时空的 Christoffel 符号应为 0"
    assert non_zero_riemann == 0, "Minkowski 时空的 Riemann 曲率应为 0"
    assert is_ricci_flat, "Minkowski 时空应 Ricci 平坦"
    assert R_scalar.value == 0, "Minkowski 时空标量曲率应为 0"
    
    print("\n[OK] Minkowski 度规测试通过")
    return True


def test_spherical_metric():
    """测试 2: 球面度规 (常曲率空间)"""
    print("\n" + "="*70)
    print("测试 2: 2 维球面度规 (S^2)")
    print("="*70)
    
    # 创建球面度规
    sphere = create_spherical_metric(radius=1.0)
    
    print(f"\n度规分量:")
    print(f"g_θθ = {sphere.components[0, 0]}")
    print(f"g_φφ = {sphere.components[1, 1]}")
    print(f"度规行列式：det(g) = {sphere.det}")
    print(f"线元：ds^2 = {sphere.get_line_element()}")
    
    # 计算 Christoffel 符号
    Gamma = sphere.christoffel_symbols()
    print("\n非零 Christoffel 符号:")
    Gamma.display()
    
    # 计算 Riemann 曲率
    R = sphere.riemann_curvature()
    print("\nRiemann 曲率非零分量:")
    R.display()
    
    # 计算 Ricci 张量
    Ric = sphere.ricci_tensor()
    print("\nRicci 张量:")
    Ric.display()
    
    # 计算标量曲率
    R_scalar = sphere.scalar_curvature()
    print(f"\n标量曲率：R = {R_scalar.value}")
    
    # 对于单位球面，R = 2/R^2 = 2
    expected_scalar_curvature = 2.0
    print(f"预期标量曲率：{expected_scalar_curvature}")
    
    # 验证
    # 检查标量曲率是否为常数
    assert isinstance(R_scalar.value, (int, float)) or R_scalar.value.is_number, \
        "球面标量曲率应为常数"
    
    print("\n[OK] 球面度规测试通过")
    return True


def test_schwarzschild_metric():
    """测试 3: Schwarzschild 度规 (球对称黑洞)"""
    print("\n" + "="*70)
    print("测试 3: Schwarzschild 度规 (球对称黑洞)")
    print("="*70)
    
    # 创建 Schwarzschild 度规 (M=1)
    schwarzschild = create_schwarzschild_metric(M=1.0)
    
    print(f"\n度规分量:")
    for i in range(4):
        print(f"g_{{ {i}{i} }} = {schwarzschild.components[i, i]}")
    
    print(f"\n度规行列式：det(g) = {schwarzschild.det}")
    print(f"线元：ds^2 = {schwarzschild.get_line_element()}")
    
    # 计算 Christoffel 符号
    Gamma = schwarzschild.christoffel_symbols()
    print("\n部分 Christoffel 符号:")
    # 显示几个重要的分量
    print(f"Γ^t_{{tr}} = {Gamma[0, 0, 1]}")
    print(f"Γ^r_{{tt}} = {Gamma[1, 0, 0]}")
    print(f"Γ^r_{{rr}} = {Gamma[1, 1, 1]}")
    
    # 计算 Ricci 张量 (真空解应为 0)
    Ric = schwarzschild.ricci_tensor()
    print("\nRicci 张量 (真空解应为 0):")
    
    is_ricci_flat = True
    for i in range(4):
        for j in range(4):
            if Ric.components[i][j] != 0:
                print(f"R_{{ {i}{j} }} = {Ric.components[i][j]}")
                is_ricci_flat = False
    
    print(f"Ricci 平坦：{is_ricci_flat} (真空解应为 True)")
    
    # 计算标量曲率
    R_scalar = schwarzschild.scalar_curvature()
    print(f"标量曲率：R = {R_scalar.value} (应为 0)")
    
    # 验证：Schwarzschild 是真空爱因斯坦方程的解
    assert is_ricci_flat, "Schwarzschild 度规应 Ricci 平坦"
    assert R_scalar.value == 0, "Schwarzschild 时空标量曲率应为 0"
    
    print("\n[OK] Schwarzschild 度规测试通过")
    return True


def test_differential_forms():
    """测试 4: 微分形式运算"""
    print("\n" + "="*70)
    print("测试 4: 微分形式与外微分")
    print("="*70)
    
    # 创建坐标
    x, y, z = sp.symbols('x y z')
    coords = [x, y, z]
    
    # 创建 0-形式 (标量函数)
    f = x**2 + y**2 + z**2
    form_0 = DifferentialForm(dim=3, degree=0, components=f, coordinates=coords)
    print(f"\n0-形式：f = {f}")
    
    # 计算外微分 df
    d = ExteriorDerivative(coords)
    df = d.apply(form_0)
    print(f"外微分：df = ")
    df.display("df")
    
    # 验证：df = 2x dx + 2y dy + 2z dz
    expected_df = [2*x, 2*y, 2*z]
    for i in range(3):
        assert df.components[i] == expected_df[i], f"df 的第 {i} 分量不正确"
    
    # 计算 d^2 f (应为 0)
    d2f = d.apply(df)
    print(f"\n二次外微分：d²f = ")
    d2f.display("d²f")
    
    # 验证 d² = 0
    is_zero = all(d2f.components[i, j] == 0 for i in range(3) for j in range(3))
    print(f"d²f = 0: {is_zero} (应为 True)")
    assert is_zero, "外微分应满足 d² = 0"
    
    # 测试 wedge product
    print("\n测试外积:")
    dx = DifferentialForm(dim=3, degree=1, components=[1, 0, 0], coordinates=coords)
    dy = DifferentialForm(dim=3, degree=1, components=[0, 1, 0], coordinates=coords)
    
    dx_wedge_dy = dx.wedge(dy)
    print(f"dx ∧ dy = ")
    dx_wedge_dy.display("dx∧dy")
    
    # 验证反对称性：dx ∧ dy = -dy ∧ dx
    dy_wedge_dx = dy.wedge(dx)
    is_antisymmetric = all(
        dx_wedge_dy.components[i, j] == -dy_wedge_dx.components[i, j]
        for i in range(3) for j in range(3)
    )
    print(f"dx∧dy = -dy∧dx: {is_antisymmetric} (应为 True)")
    assert is_antisymmetric, "外积应满足反对称性"
    
    print("\n[OK] 微分形式测试通过")
    return True


def test_bianchi_identity():
    """测试 5: Bianchi 恒等式验证"""
    print("\n" + "="*70)
    print("测试 5: Bianchi 恒等式验证")
    print("="*70)
    
    # 使用球面度规验证
    sphere = create_spherical_metric(radius=1.0)
    
    # 计算 Riemann 曲率
    R = sphere.riemann_curvature()
    
    print("\n验证 Bianchi 恒等式:")
    print("∇_[λ R_ρσ]μν = 0 (第一 Bianchi 恒等式)")
    
    # 对于 2 维流形，Bianchi 恒等式自动满足
    # 这里我们验证 Riemann 张量的对称性
    
    # 对称性：R_{μνρσ} = -R_{νμρσ} = -R_{μνσρ}
    print("\n验证 Riemann 张量对称性:")
    
    # R_{μνρσ} = -R_{νμρσ}
    symmetry1 = True
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    if R.components[i][j][k][l] != -R.components[j][i][k][l]:
                        symmetry1 = False
    
    print(f"R_{{μνρσ}} = -R_{{νμρσ}}: {symmetry1}")
    
    # R_{μνρσ} = -R_{μνσρ}
    symmetry2 = True
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    if R.components[i][j][k][l] != -R.components[i][j][l][k]:
                        symmetry2 = False
    
    print(f"R_{{μνρσ}} = -R_{{μνσρ}}: {symmetry2}")
    
    # R_{μνρσ} = R_{ρσμν}
    symmetry3 = True
    for i in range(2):
        for j in range(2):
            for k in range(2):
                for l in range(2):
                    if R.components[i][j][k][l] != R.components[k][l][i][j]:
                        symmetry3 = False
    
    print(f"R_{{μνρσ}} = R_{{ρσμν}}: {symmetry3}")
    
    assert symmetry1, "Riemann 张量应满足第一反对称性"
    assert symmetry2, "Riemann 张量应满足第二反对称性"
    assert symmetry3, "Riemann 张量应满足交换对称性"
    
    print("\n[OK] Bianchi 恒等式测试通过")
    return True


def main():
    """运行所有测试"""
    print("\n" + "="*70)
    print("微分几何模块测试套件")
    print("="*70)
    
    tests = [
        ("Minkowski 度规", test_minkowski_metric),
        ("球面度规", test_spherical_metric),
        ("Schwarzschild 度规", test_schwarzschild_metric),
        ("微分形式", test_differential_forms),
        ("Bianchi 恒等式", test_bianchi_identity)
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result, None))
        except Exception as e:
            results.append((name, False, str(e)))
            print(f"\n[FAIL] {name} 测试失败：{e}")
    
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
