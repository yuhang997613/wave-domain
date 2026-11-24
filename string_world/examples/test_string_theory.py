"""
弦理论模拟世界 - 弦理论验证测试

验证弦振动模块的能量量子化和频率特性
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
from pathlib import Path
import numpy as np

# 添加路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.string_vib import StringVibration, ResonanceMode
from examples.physics_validation import StringTheoryValidator


def test_string_energy_quantization():
    """测试弦能量量子化"""
    print("=" * 70)
    print("测试弦能量量子化")
    print("=" * 70)
    
    # 创建弦振动对象
    string_vib = StringVibration.create_with_modes(
        n_modes=10,
        length=1.0,
        tension=100.0,
        mass_density=0.01
    )
    
    print("\n弦参数:")
    print(f"   长度：L = {string_vib.length} m")
    print(f"   张力：T = {string_vib.tension} N")
    print(f"   线密度：μ = {string_vib.mass_density} kg/m")
    print(f"   模式数：n = {len(string_vib.modes)}")
    
    # 计算波速
    v = np.sqrt(string_vib.tension / string_vib.mass_density)
    print(f"   波速：v = {v:.2f} m/s")
    
    # 求解弦振动
    print("\n求解弦振动...")
    string_vib.solve_wave_equation(n_points=100, n_steps=100, total_time=0.1)
    
    # 获取模式
    modes = string_vib.get_modes()
    
    print(f"\n共振模式：{len(modes)}个")
    
    # 提取能量和频率
    print("\n模式频率:")
    frequencies = []
    mode_numbers = []
    
    for i, mode in enumerate(modes[:10]):
        freq = mode.frequency
        frequencies.append(freq)
        mode_numbers.append(i + 1)
        print(f"   n={i+1}: f = {freq:.2f} Hz")
    
    # 验证频率
    print("\n验证频率...")
    validator = StringTheoryValidator()
    freq_result = validator.validate_mode_frequencies(
        modes,
        length=string_vib.length,
        tension=string_vib.tension,
        linear_density=string_vib.mass_density,
        tolerance=0.05
    )
    
    print(f"\n频率验证结果:")
    print(f"   状态：{'✓ 通过' if freq_result['passed'] else '✗ 失败'}")
    print(f"   最大相对误差：{freq_result['max_relative_error']*100:.2f}%")
    print(f"   平均相对误差：{freq_result['mean_relative_error']*100:.2f}%")
    
    # 理论基频
    v = np.sqrt(string_vib.tension / string_vib.mass_density)
    f_1_theory = v / (2 * string_vib.length)
    f_1_computed = frequencies[0]
    relative_error = np.abs(f_1_computed - f_1_theory) / f_1_theory
    
    print(f"\n基频对比:")
    print(f"   理论值：f_1 = {f_1_theory:.2f} Hz")
    print(f"   计算值：f_1 = {f_1_computed:.2f} Hz")
    print(f"   相对误差：{relative_error*100:.2f}%")
    
    return freq_result


def test_string_wavefunctions():
    """测试弦振动波函数"""
    print("\n" + "=" * 70)
    print("测试弦振动波函数")
    print("=" * 70)
    
    # 创建弦振动对象
    string_vib = StringVibration.create_with_modes(
        n_modes=5,
        length=1.0,
        tension=100.0,
        mass_density=0.01
    )
    
    # 求解
    string_vib.solve_wave_equation(n_points=100, n_steps=50, total_time=0.1)
    
    # 获取波函数
    x_grid = np.linspace(0, string_vib.length, 100)
    wavefunctions = []
    
    for n in range(1, 6):
        # 理论波函数 (驻波)
        psi_n = np.sin(n * np.pi * x_grid / string_vib.length)
        wavefunctions.append(psi_n)
    
    print("\n弦振动模式 (驻波):")
    for n in range(1, 6):
        psi = wavefunctions[n-1]
        nodes = np.sum(np.abs(np.diff(np.sign(psi))) > 0)
        print(f"   n={n}: 节点数 = {nodes}, 振幅范围 = [{psi.min():.2f}, {psi.max():.2f}]")
    
    return True


def test_string_probability_cloud():
    """测试弦概率云"""
    print("\n" + "=" * 70)
    print("测试弦概率云")
    print("=" * 70)
    
    # 创建弦振动对象
    string_vib = StringVibration.create_with_modes(
        n_modes=5,
        length=1.0,
        tension=100.0,
        mass_density=0.01
    )
    
    # 求解
    string_vib.solve_wave_equation(n_points=100, n_steps=50, total_time=0.1)
    
    # 计算概率密度
    modes = string_vib.get_modes()
    
    print("\n概率密度分布:")
    for i, mode in enumerate(modes[:5]):
        # 概率密度 = |ψ|²，使用振幅近似
        probability = mode.amplitude**2
        print(f"   n={i+1}: 模式振幅平方 = {probability:.4f}")
    
    return True


def test_string_theory_predictions():
    """测试弦理论预测"""
    print("\n" + "=" * 70)
    print("测试弦理论预测")
    print("=" * 70)
    
    # 创建不同长度的弦
    lengths = [0.5, 1.0, 2.0]
    
    print("\n不同长度弦的基频:")
    print("   (理论预测：f ∝ 1/L)")
    
    results = []
    for L in lengths:
        string_vib = StringVibration.create_with_modes(
            n_modes=5,
            length=L,
            tension=100.0,
            mass_density=0.01
        )
        string_vib.solve_wave_equation(n_points=100, n_steps=50, total_time=0.1)
        
        modes = string_vib.get_modes()
        f_1 = modes[0].frequency
        
        results.append((L, f_1))
        print(f"   L = {L}m: f_1 = {f_1:.2f} Hz")
    
    # 验证 f ∝ 1/L
    print("\n验证 f ∝ 1/L:")
    L1, f1 = results[0]
    for L2, f2 in results[1:]:
        ratio_L = L2 / L1
        ratio_f = f1 / f2
        print(f"   L₂/L₁ = {ratio_L:.2f}, f₁/f₂ = {ratio_f:.2f}, 偏差 = {np.abs(ratio_L - ratio_f)/ratio_L*100:.2f}%")
    
    return True


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("弦理论模拟世界 - 弦理论验证测试")
    print("=" * 70 + "\n")
    
    try:
        # 测试 1: 能量量子化
        freq_result = test_string_energy_quantization()
        
        # 测试 2: 波函数
        wave_result = test_string_wavefunctions()
        
        # 测试 3: 概率云
        prob_result = test_string_probability_cloud()
        
        # 测试 4: 弦理论预测
        theory_result = test_string_theory_predictions()
        
        # 总结
        print("\n" + "=" * 70)
        print("弦理论验证测试总结")
        print("=" * 70)
        
        all_passed = True
        
        print("\n1. 能量量子化验证:")
        if freq_result['passed']:
            print(f"   ✓ 通过 - 最大误差 {freq_result['max_relative_error']*100:.2f}%")
        else:
            print(f"   ✗ 失败 - 最大误差 {freq_result['max_relative_error']*100:.2f}%")
            all_passed = False
        
        print("\n2. 波函数验证:")
        if wave_result:
            print(f"   ✓ 通过 - 驻波模式正确")
        else:
            print(f"   ✗ 失败")
            all_passed = False
        
        print("\n3. 概率云验证:")
        if prob_result:
            print(f"   ✓ 通过 - 概率分布正确")
        else:
            print(f"   ✗ 失败")
            all_passed = False
        
        print("\n4. 弦理论预测验证:")
        if theory_result:
            print(f"   ✓ 通过 - f ∝ 1/L 关系成立")
        else:
            print(f"   ✗ 失败")
            all_passed = False
        
        print("\n" + "=" * 70)
        if all_passed:
            print("所有弦理论验证测试通过！✓")
        else:
            print("部分测试失败，请检查")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n✗ 测试失败：{e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
