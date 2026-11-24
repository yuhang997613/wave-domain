"""
弦理论模拟世界 - 新模块测试

测试新实现的模块:
1. 弦振动模块 (string)
2. 混沌控制模块 (chaos)
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
from pathlib import Path
import numpy as np

# 添加路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))


def test_string_module():
    """测试弦振动模块"""
    print("=" * 70)
    print("测试弦振动模块")
    print("=" * 70)
    
    from string_vib import StringVibration, ResonanceMode, ProbabilityCloud
    
    # 1. 测试 ResonanceMode
    print("\n1. 测试 ResonanceMode")
    
    # 创建基频模式
    fundamental = ResonanceMode.fundamental_mode(
        string_length=1.0,
        tension=100.0,
        mass_density=0.01
    )
    print(f"   ✓ 创建基频模式：{fundamental}")
    
    # 创建谐波
    harmonic = ResonanceMode.harmonic_mode(2, fundamental)
    print(f"   ✓ 创建谐波模式：{harmonic}")
    
    # 获取波函数
    x = np.linspace(0, 1.0, 100)
    wave_func = fundamental.get_wave_function(x, t=0.0)
    print(f"   ✓ 波函数计算：max={np.max(wave_func):.6f}")
    
    # 计算能量
    energy = fundamental.get_energy(0.01)
    print(f"   ✓ 经典能量：E={energy:.6e} J")
    
    # 量子化能量
    quantum_energy = fundamental.get_quantum_energy()
    print(f"   ✓ 量子化能量：E={quantum_energy:.6e} J")
    
    # 2. 测试 StringVibration
    print("\n2. 测试 StringVibration")
    
    string = StringVibration.create_with_modes(
        n_modes=10,
        length=1.0,
        tension=100.0,
        mass_density=0.01
    )
    print(f"   ✓ 创建弦振动：{string}")
    
    # 获取模式
    modes = string.get_modes()
    print(f"   ✓ 振动模式数：{len(modes)}")
    
    # 求解波动方程
    x_grid, t_grid, psi = string.solve_wave_equation(
        n_points=50,
        n_steps=100,
        total_time=0.1
    )
    print(f"   ✓ 波动方程求解：shape={psi.shape}")
    
    # 总能量
    total_energy = string.get_total_energy()
    print(f"   ✓ 总能量：E={total_energy:.6e} J")
    
    # 色散关系
    k, omega = string.get_dispersion_relation()
    print(f"   ✓ 色散关系：ω(k)={np.max(omega):.2f} rad/s")
    
    # 3. 测试 ProbabilityCloud
    print("\n3. 测试 ProbabilityCloud")
    
    # 从弦模式创建概率云
    cloud = ProbabilityCloud.from_string_modes(string, n_points=100, time=0.0)
    print(f"   ✓ 创建概率云：{cloud}")
    
    # 计算概率密度
    density = cloud.compute_density()
    print(f"   ✓ 概率密度：max={np.max(density):.6f}")
    
    # 生成采样
    samples = cloud.generate_cloud(n_samples=1000)
    print(f"   ✓ 生成采样：{len(samples)}个点")
    
    # 分析分形
    fractal_info = cloud.analyze_fractal(method='box_counting')
    print(f"   ✓ 分形维数：D={fractal_info['dimension']:.4f}")
    print(f"   ✓ 自相似性：S={cloud.self_similarity:.4f}")
    
    print("\n✓ 弦振动模块测试完成\n")


def test_chaos_module():
    """测试混沌控制模块"""
    print("=" * 70)
    print("测试混沌控制模块")
    print("=" * 70)
    
    from chaos import DynamicEquilibrium, StateMonitor, AdaptiveController, ChaosManager
    
    # 1. 测试 DynamicEquilibrium
    print("\n1. 测试 DynamicEquilibrium")
    
    # 定义简单系统
    def simple_system(x):
        return -x  # 平衡点在 0
    
    equilibrium = DynamicEquilibrium.find_equilibrium(
        simple_system,
        initial_guess=np.array([1.0])
    )
    print(f"   ✓ 找到平衡点：{equilibrium.equilibrium_point}")
    print(f"   ✓ 稳定裕度：{equilibrium.stability_margin:.4f}")
    
    # PID 控制
    current = np.array([0.5])
    target = np.array([0.0])
    control = equilibrium.pid_control(current, target, dt=0.001)
    print(f"   ✓ PID 控制：u={control[0]:.6f}")
    
    # 维护平衡
    control_input, margin = equilibrium.maintain_equilibrium(current)
    print(f"   ✓ 维护平衡：control={control_input[0]:.6f}, margin={margin:.4f}")
    
    # 2. 测试 StateMonitor
    print("\n2. 测试 StateMonitor")
    
    monitor = StateMonitor.create_monitor(sampling_rate=1000.0)
    print(f"   ✓ 创建监控器：{monitor}")
    
    # 采样
    for i in range(100):
        state = np.array([np.sin(i * 0.01), np.cos(i * 0.01)])
        monitor.sample(state)
    
    print(f"   ✓ 采样完成：{len(monitor.state_buffer)}个样本")
    
    # 获取统计
    stats = monitor.get_statistics()
    print(f"   ✓ 统计信息：mean={stats['mean']}")
    
    # 实际采样率
    actual_rate = monitor.get_sampling_rate()
    print(f"   ✓ 实际采样率：{actual_rate:.1f}Hz")
    
    # 3. 测试 AdaptiveController
    print("\n3. 测试 AdaptiveController")
    
    controller = AdaptiveController(policy='adaptive', adaptation_rate=0.1)
    print(f"   ✓ 创建控制器：{controller}")
    
    # 响应扰动
    perturbation = np.array([0.1, -0.05])
    current_state = np.array([1.0, 0.5])

    response = controller.respond(perturbation, current_state)
    print(f"   ✓ 扰动响应：{response}")

    # 学习
    training_data = [
        (np.array([0.1]), np.array([-0.01]))
        for _ in range(100)
    ]
    loss = controller.learn(training_data, epochs=10)
    print(f"   ✓ 学习完成：loss={loss:.6f}")
    
    # 4. 测试 ChaosManager
    print("\n4. 测试 ChaosManager")
    
    # 创建 Lorenz 系统
    chaos_mgr = ChaosManager.create_lorenz_system(
        sigma=10.0,
        rho=28.0,
        beta=8/3
    )
    print(f"   ✓ 创建 Lorenz 系统：{chaos_mgr}")
    
    # 生成轨迹
    initial_state = np.array([1.0, 1.0, 1.0])
    trajectory = chaos_mgr.predict(
        initial_state,
        time_span=(0, 10),
        n_steps=1000
    )
    print(f"   ✓ 预测轨迹：shape={trajectory.shape}")
    
    # 分析混沌
    dt = 0.01
    chaos_info = chaos_mgr.analyze_chaos(trajectory, dt)
    print(f"   ✓ 混沌分析完成")
    print(f"   ✓ Lyapunov 指数：{chaos_info['lyapunov_exponents']}")
    print(f"   ✓ 是否混沌：{chaos_info['is_chaotic']}")
    print(f"   ✓ 最大 Lyapunov 指数：{chaos_info['max_lyapunov']:.6f}")
    
    # 控制
    target = np.array([0.0, 0.0, 0.0])
    control = chaos_mgr.control(trajectory[-1], target, dt)
    print(f"   ✓ 混沌控制：control={control}")
    
    # 监控状态
    chaos_mgr.monitor_state(trajectory[-1])
    print(f"   ✓ 状态监控完成")
    
    # 统计信息
    stats = chaos_mgr.get_statistics()
    print(f"   ✓ 系统统计：{len(stats)}项")
    
    print("\n✓ 混沌控制模块测试完成\n")


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("弦理论模拟世界 - 新模块测试")
    print("=" * 70 + "\n")
    
    try:
        # 测试弦振动模块
        test_string_module()
        
        # 测试混沌控制模块
        test_chaos_module()
        
        print("=" * 70)
        print("所有新模块测试完成！✓")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n✗ 测试失败：{e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
