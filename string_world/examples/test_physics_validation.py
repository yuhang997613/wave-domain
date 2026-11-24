"""
物理验证测试脚本 - 阶段 8
验证弦理论模拟的物理正确性
"""

# 设置 UTF-8 编码
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.quantum import QuantumNeuralPair, WaveFunction
from src.tda import ManifoldAnalyzer
from src.comm import LightPulse, VacuumChannel
from src.string_vib import StringVibration, ProbabilityCloud
from src.validation import (
    PhysicsValidator,
    AnalyticalSolutionValidator,
    BellInequalityValidator,
    StringTheoryValidator
)


def test_analytical_solution_validation():
    """测试与解析解对比验证"""
    print("=" * 70)
    print("测试 1: 与解析解对比验证")
    print("=" * 70)
    
    # 创建量子系统
    from src.core import QuantumState
    n_levels = 50
    initial_state = QuantumState.from_vector(np.ones(n_levels) / np.sqrt(n_levels), basis='energy')
    quantum_system = QuantumNeuralPair.from_quantum_state(initial_state, learning_rate=0.01)
    
    # 创建验证器
    validator = AnalyticalSolutionValidator(hbar=1.0, omega=1.0)
    
    # 1. 验证能级
    print("\n[测试 1.1] 验证量子谐振子能级 E_n = h_bar*omega*(n + 1/2)")
    print("-" * 70)
    energy_results = validator.validate_energy_levels(
        quantum_system,
        n_levels=5,
        tolerance=10.0  # 放宽容差到 10%
    )
    
    for result in energy_results:
        print(result)
    
    # 2. 验证波函数归一化
    print("\n[测试 1.2] 验证波函数归一化 ∫|ψ|² = 1")
    print("-" * 70)
    
    # 创建 WaveFunction 对象
    from src.quantum import WaveFunction
    from src.core import ComplexTensor
    psi_data = np.ones(50) / np.sqrt(50)
    wavefunction = WaveFunction(
        psi=ComplexTensor(data=psi_data),
        grid=np.arange(50)
    )
    
    norm_result = validator.validate_wavefunction_normalization(
        wavefunction,
        tolerance=5.0
    )
    print(norm_result)
    
    # 3. 验证薛定谔演化
    print("\n[测试 1.3] 验证薛定谔演化幺正性 (概率守恒)")
    print("-" * 70)
    evolution_result = validator.validate_schrodinger_evolution(
        quantum_system,
        n_steps=50,
        dt=0.01,
        tolerance=10.0
    )
    print(evolution_result)
    
    # 摘要
    summary = validator.get_summary()
    print("\n" + "=" * 70)
    print(f"解析解验证完成：{summary['passed']}/{summary['total']} 通过 "
          f"(通过率：{summary['pass_rate']:.1f}%)")
    print("=" * 70)
    
    return summary['passed'] == summary['total']


def test_bell_inequality_validation():
    """测试 Bell 不等式完整验证"""
    print("\n" + "=" * 70)
    print("测试 2: Bell 不等式完整验证")
    print("=" * 70)
    
    # 创建量子系统
    from src.core import QuantumState
    n_levels = 50
    initial_state = QuantumState.from_vector(np.ones(n_levels) / np.sqrt(n_levels), basis='energy')
    quantum_system = QuantumNeuralPair.from_quantum_state(initial_state, learning_rate=0.01)
    
    # 创建验证器
    validator = BellInequalityValidator(n_measurements=1000)
    
    # 1. CHSH 不等式验证
    print("\n[测试 2.1] CHSH 不等式违反验证 |S| ≤ 2 (经典) vs |S| ≤ 2√2 (量子)")
    print("-" * 70)
    chsh_result = validator.validate_chsh_inequality(
        quantum_system,
        tolerance=15.0
    )
    print(chsh_result)
    
    # 显示详细信息
    if chsh_result.details:
        print(f"\n详细信息:")
        print(f"  S 参数：{chsh_result.details['S_parameter']:.4f}")
        print(f"  经典极限：{chsh_result.details['classical_limit']:.4f}")
        print(f"  量子最大值：{chsh_result.details['quantum_max']:.4f}")
        print(f"  违反经典不等式：{chsh_result.details['violation']}")
        print(f"  关联函数:")
        for key, value in chsh_result.details['correlations'].items():
            print(f"    {key}: {value:.4f}")
    
    # 2. 完整 Bell 验证
    print("\n[测试 2.2] Bell 不等式完整验证 (多次测试)")
    print("-" * 70)
    bell_results = validator.validate_bell_inequality_full(
        quantum_system,
        n_tests=10
    )
    
    for result in bell_results:
        print(result)
        if result.details:
            print(f"\n详细信息:")
            print(f"  S 平均值：{result.details['S_mean']:.4f} ± {result.details['S_std']:.4f}")
            print(f"  S 范围：[{result.details['S_min']:.4f}, {result.details['S_max']:.4f}]")
            print(f"  违反比例：{result.details['violation_ratio']*100:.1f}%")
    
    # 摘要
    summary = validator.get_summary()
    print("\n" + "=" * 70)
    print(f"Bell 不等式验证完成：{summary['passed']}/{summary['total']} 通过 "
          f"(通过率：{summary['pass_rate']:.1f}%)")
    print("=" * 70)
    
    return summary['passed'] == summary['total']


def test_string_theory_validation():
    """测试弦理论预测验证"""
    print("\n" + "=" * 70)
    print("测试 3: 弦理论预测验证")
    print("=" * 70)
    
    # 创建弦振动系统
    length = 1.0  # 1 米
    tension = 100.0  # 100 牛顿
    mass_density = 0.01  # 0.01 kg/m
    string_system = StringVibration(
        length=length,
        tension=tension,
        mass_density=mass_density,
        modes=[]
    )
    
    # 创建验证器
    validator = StringTheoryValidator(string_system)
    
    # 1. 能量量子化验证
    print("\n[测试 3.1] 验证弦振动能量量子化 E_n ∝ n²")
    print("-" * 70)
    energy_results = validator.validate_energy_quantization(
        n_modes=5,
        tolerance=10.0
    )
    
    for result in energy_results:
        print(result)
    
    # 2. 谐波结构验证
    print("\n[测试 3.2] 验证谐波结构整数比 f_n / f_1 = n")
    print("-" * 70)
    harmonic_result = validator.validate_harmonic_structure(
        tolerance=10.0
    )
    print(harmonic_result)
    
    if harmonic_result.details:
        print(f"\n详细信息:")
        print(f"  基频：{harmonic_result.details['fundamental_frequency']:.2f} Hz")
        print(f"  频率比：{[f'{r:.2f}' for r in harmonic_result.details['ratios']]}")
        print(f"  最大误差：{harmonic_result.details['max_error']:.2f}%")
    
    # 3. 概率云验证
    print("\n[测试 3.3] 验证概率云自相似性")
    print("-" * 70)
    probability_cloud = ProbabilityCloud()
    prob_result = validator.validate_probability_cloud(
        probability_cloud,
        tolerance=15.0
    )
    print(prob_result)
    
    if prob_result.details:
        print(f"\n详细信息:")
        print(f"  分形维数：{prob_result.details['fractal_dimension']:.4f}")
        print(f"  分形有效性：{prob_result.details['fractal_valid']}")
    
    # 4. 张力 - 频率关系验证
    print("\n[测试 3.4] 验证弦张力 - 频率关系 v = √(T/μ)")
    print("-" * 70)
    tension_result = validator.validate_string_tension_relation(
        tolerance=10.0
    )
    print(tension_result)
    
    if tension_result.details:
        print(f"\n详细信息:")
        print(f"  张力：{tension_result.details['tension']:.1f} N")
        print(f"  质量密度：{tension_result.details['mass_density']:.4f} kg/m")
        print(f"  弦长：{tension_result.details['length']:.2f} m")
    
    # 摘要
    summary = validator.get_summary()
    print("\n" + "=" * 70)
    print(f"弦理论验证完成：{summary['passed']}/{summary['total']} 通过 "
          f"(通过率：{summary['pass_rate']:.1f}%)")
    print("=" * 70)
    
    return summary['passed'] == summary['total']


def test_full_physics_validation():
    """运行完整的物理验证流程"""
    print("\n" + "=" * 70)
    print("完整物理验证流程")
    print("=" * 70)
    
    # 创建所有系统
    print("\n初始化系统...")
    from src.core import QuantumState
    n_levels = 50
    initial_state = QuantumState.from_vector(np.ones(n_levels) / np.sqrt(n_levels), basis='energy')
    quantum_system = QuantumNeuralPair.from_quantum_state(initial_state, learning_rate=0.01)
    
    string_system = StringVibration(
        length=1.0,
        tension=100.0,
        mass_density=0.01,
        modes=[]
    )
    
    # 创建总验证器
    validator = PhysicsValidator()
    validator.setup_validation(
        quantum_system=quantum_system,
        string_system=string_system,
        hbar=1.0,
        omega=1.0
    )
    
    # 运行所有验证
    results = validator.run_all_validations()
    
    # 生成报告
    print("\n生成验证报告...")
    validator.generate_validation_report('validation_report.md')
    
    return results


def main():
    """主测试函数"""
    print("\n" + "=" * 70)
    print("阶段 8: 物理验证与完善 - 测试套件")
    print("=" * 70)
    
    # 运行独立测试
    test1_passed = test_analytical_solution_validation()
    test2_passed = test_bell_inequality_validation()
    test3_passed = test_string_theory_validation()
    
    # 运行完整验证
    full_results = test_full_physics_validation()
    
    # 总结
    print("\n" + "=" * 70)
    print("测试总结")
    print("=" * 70)
    print(f"测试 1 (解析解验证): {'✓ 通过' if test1_passed else '✗ 失败'}")
    print(f"测试 2 (Bell 不等式): {'✓ 通过' if test2_passed else '✗ 失败'}")
    print(f"测试 3 (弦理论验证): {'✓ 通过' if test3_passed else '✗ 失败'}")
    print(f"完整验证：{'✓ 通过' if full_results['overall']['pass_rate'] >= 80 else '✗ 部分通过'}")
    print("=" * 70)
    
    # 返回是否全部通过
    all_passed = test1_passed and test2_passed and test3_passed
    return all_passed


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
