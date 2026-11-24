"""
可视化示例脚本
演示所有可视化功能
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.visualization import (
    VisualizationConfig,
    WaveFunctionVisualizer,
    StringVibrationVisualizer,
    QuantumStateVisualizer,
    BellTestVisualizer
)
from src.string_vib import StringVibration
from src.quantum import QuantumNeuralPair
from src.core import QuantumState
from src.validation import BellTestExperiment


def test_wavefunction_visualization():
    """测试波函数可视化"""
    print("\n" + "=" * 70)
    print("测试 1: 波函数可视化")
    print("=" * 70)
    
    # 创建高斯波包
    x = np.linspace(-5, 5, 200)
    sigma = 1.0
    k0 = 2.0
    psi = (1/(np.sqrt(sigma) * np.pi**0.25) * 
           np.exp(-0.5 * (x/sigma)**2) * 
           np.exp(1j * k0 * x))
    
    # 创建可视化器
    viz = WaveFunctionVisualizer(
        VisualizationConfig(figsize=(12, 8), output_dir='visualization_output')
    )
    
    # 绘制波函数
    fig, axes = viz.plot_wavefunction(psi, x, title="高斯波包")
    viz.save_figure(fig, 'wavefunction_gaussian_packet')
    
    # 创建时间演化
    print("\n创建时间演化...")
    psi_history = []
    for t in np.linspace(0, 10, 50):
        psi_t = psi * np.exp(-1j * t * 0.5)  # 简化演化
        psi_history.append(psi_t)
    
    # 绘制时间演化
    viz.plot_time_evolution(psi_history, x, 
                           title="波函数时间演化")
    
    print("[OK] 波函数可视化完成")


def test_string_vibration_visualization():
    """测试弦振动可视化"""
    print("\n" + "=" * 70)
    print("测试 2: 弦振动可视化")
    print("=" * 70)
    
    # 创建弦振动系统
    string_sys = StringVibration(
        length=1.0,
        tension=100.0,
        mass_density=0.01,
        modes=[]
    )
    
    # 创建可视化器
    viz = StringVibrationVisualizer(
        VisualizationConfig(figsize=(10, 8), output_dir='visualization_output')
    )
    
    # 绘制振动模式
    fig, axes = viz.plot_string_modes(string_sys, n_modes=5,
                                     title="弦振动模式")
    viz.save_figure(fig, 'string_vibration_modes')
    
    print("[OK] 弦振动可视化完成")


def test_quantum_state_visualization():
    """测试量子态可视化"""
    print("\n" + "=" * 70)
    print("测试 3: 量子态可视化")
    print("=" * 70)
    
    # 创建量子态
    # 叠加态 |ψ⟩ = (|0⟩ + |1⟩) / √2
    state_vector = np.array([1/np.sqrt(2), 1/np.sqrt(2)], dtype=np.complex128)
    state = QuantumState.from_vector(state_vector, basis='computational')
    
    # 创建可视化器
    viz = QuantumStateVisualizer(
        VisualizationConfig(figsize=(10, 5), output_dir='visualization_output')
    )
    
    # 绘制概率分布
    fig, ax = viz.plot_probability_distribution(
        state.state_vector.data,
        basis_labels=['|0⟩', '|1⟩'],
        title="量子比特叠加态概率分布"
    )
    viz.save_figure(fig, 'quantum_state_probability')
    
    # 绘制 Bloch 球
    fig, ax = viz.plot_bloch_sphere(
        state.state_vector.data,
        title="Bloch 球表示"
    )
    viz.save_figure(fig, 'bloch_sphere')
    
    print("[OK] 量子态可视化完成")


def test_bell_test_visualization():
    """测试 Bell 测试可视化"""
    print("\n" + "=" * 70)
    print("测试 4: Bell 测试可视化")
    print("=" * 70)
    
    # 运行 Bell 测试
    experiment = BellTestExperiment(n_measurements=10000)
    result = experiment.run_chsh_test(state_type='bell_phi_plus')
    
    # 创建可视化器
    viz = BellTestVisualizer(
        VisualizationConfig(figsize=(14, 6), output_dir='visualization_output')
    )
    
    # 绘制 CHSH 结果
    fig, axes = viz.plot_chsh_results(result,
                                     title="CHSH Bell 不等式测试")
    viz.save_figure(fig, 'bell_test_chsh_results')
    
    # 绘制统计
    stats = experiment.run_multiple_tests(n_tests=20, state_type='bell_phi_plus')
    fig, axes = viz.plot_violation_statistics(
        stats,
        title="Bell 不等式违反统计 (20 次测试)"
    )
    viz.save_figure(fig, 'bell_test_statistics')
    
    print("[OK] Bell 测试可视化完成")


def test_all_visualizations():
    """运行所有可视化测试"""
    print("\n" + "=" * 70)
    print("基础可视化功能演示")
    print("=" * 70)
    
    test_wavefunction_visualization()
    test_string_vibration_visualization()
    test_quantum_state_visualization()
    test_bell_test_visualization()
    
    print("\n" + "=" * 70)
    print("所有可视化完成！")
    print("图形已保存至：visualization_output/")
    print("=" * 70)


def main():
    """主函数"""
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端
    
    test_all_visualizations()
    
    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
