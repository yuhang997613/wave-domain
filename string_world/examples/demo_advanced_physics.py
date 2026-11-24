"""
先进计算物理平台 - 综合演示

展示平台的所有核心功能
"""

import numpy as np
import matplotlib.pyplot as plt
from advanced_physics_platform import PlatformConfig, AdvancedPhysicsPlatform


def plot_correlator_scaling(platform):
    """绘制关联子标度律"""
    print("\n[演示 1] AdS/CFT 关联子标度律")
    print("-" * 60)
    
    distances = np.linspace(0.1, 2.0, 20)
    correlators = []
    
    for d in distances:
        operators = ['scalar', 'scalar']
        positions = [np.array([0, 0, 0, 0]), np.array([d, 0, 0, 0])]
        correlator = platform.holographic.compute_gkpW_correlator(operators, positions)
        correlators.append(correlator)
        print(f"  距离 r={d:.2f}: 关联子 = {correlator:.6f}")
    
    # 理论曲线 (Δ=4)
    theory = 1 / distances**8
    
    plt.figure(figsize=(10, 6))
    plt.loglog(distances, correlators, 'o-', label='数值计算', linewidth=2, markersize=6)
    plt.loglog(distances, theory, '--', label='理论曲线 1/r⁸ (Δ=4)', linewidth=2)
    plt.xlabel('距离 r', fontsize=12)
    plt.ylabel('关联子', fontsize=12)
    plt.title('AdS/CFT 两点关联子标度律', fontsize=14)
    plt.grid(True, which='both', alpha=0.3)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig('correlator_scaling.png', dpi=150)
    print("  ✓ 图表已保存：correlator_scaling.png")


def plot_entanglement_comparison(platform):
    """比较不同量子态的纠缠熵"""
    print("\n[演示 2] 量子态纠缠熵比较")
    print("-" * 60)
    
    states_config = {
        'Bell': ('bell', [0]),
        'GHZ': ('ghz', [0]),
        'W': ('w', [0])
    }
    
    entropies = {}
    
    for name, (state_type, subsystem) in states_config.items():
        state = platform.quantum_info.create_quantum_state(state_type)
        entropy = platform.quantum_info.compute_entanglement_entropy(state, subsystem)
        entropies[name] = entropy
        print(f"  {name}态纠缠熵：{entropy:.6f}")
    
    # 理论值
    bell_theory = np.log(2)
    print(f"\n  Bell 态理论值：ln(2) = {bell_theory:.6f}")
    print(f"  相对误差：{abs(entropies['Bell'] - bell_theory) / bell_theory * 100:.4f}%")
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(entropies.keys(), entropies.values(), color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    plt.axhline(y=bell_theory, color='red', linestyle='--', label='ln(2) (Bell 态理论值)', linewidth=2)
    plt.ylabel('纠缠熵', fontsize=12)
    plt.title('不同量子态的纠缠熵比较', fontsize=14)
    plt.grid(axis='y', alpha=0.3)
    plt.legend(fontsize=10)
    
    # 添加数值标签
    for bar, entropy in zip(bars, entropies.values()):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{entropy:.3f}', ha='center', va='bottom', fontsize=11)
    
    plt.tight_layout()
    plt.savefig('entanglement_comparison.png', dpi=150)
    print("  ✓ 图表已保存：entanglement_comparison.png")


def plot_ml_training(platform):
    """展示 ML 训练过程"""
    print("\n[演示 3] 机器学习函数逼近")
    print("-" * 60)
    
    # 生成数据
    n_points = 100
    x_train = np.random.rand(n_points, 1).astype(np.float64)
    y_train = np.sin(2 * np.pi * x_train).astype(np.float64)
    
    # 创建模型
    import torch
    import torch.nn as nn
    
    device = torch.device('cuda' if platform.config.use_gpu and torch.cuda.is_available() else 'cpu')
    model = nn.Sequential(
        nn.Linear(1, 30),
        nn.Tanh(),
        nn.Linear(30, 30),
        nn.Tanh(),
        nn.Linear(30, 1)
    ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()
    
    # 训练
    history = {'loss': []}
    x_tensor = torch.tensor(x_train, dtype=torch.float64).to(device)
    y_tensor = torch.tensor(y_train, dtype=torch.float64).to(device)
    
    epochs = 500
    print(f"  开始训练 (500 epochs)...")
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        output = model(x_tensor)
        loss = criterion(output, y_tensor)
        loss.backward()
        optimizer.step()
        
        if epoch % 50 == 0:
            history['loss'].append(loss.item())
            print(f"    Epoch {epoch:3d}: Loss = {loss.item():.6e}")
    
    final_loss = loss.item()
    print(f"  最终损失：{final_loss:.6e}")
    
    # 预测
    x_test = np.linspace(0, 1, 200).reshape(-1, 1).astype(np.float64)
    with torch.no_grad():
        x_test_tensor = torch.tensor(x_test, dtype=torch.float64).to(device)
        prediction = model(x_test_tensor).cpu().numpy()
    
    # 绘图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 子图 1: 函数逼近
    ax1.scatter(x_train, y_train, c='red', alpha=0.5, label='训练数据', s=30, zorder=5)
    ax1.plot(x_test, prediction, 'b-', linewidth=2, label='神经网络预测')
    ax1.plot(x_test, np.sin(2 * np.pi * x_test), 'g--', linewidth=2, label='真实函数 sin(2πx)')
    ax1.set_xlabel('x', fontsize=12)
    ax1.set_ylabel('y', fontsize=12)
    ax1.set_title('函数逼近：sin(2πx)', fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # 子图 2: 训练历史
    ax2.semilogy(history['loss'], 'o-', linewidth=2, markersize=6, color='#FF6B6B')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('损失 (对数坐标)', fontsize=12)
    ax2.set_title('训练损失收敛曲线', fontsize=14)
    ax2.grid(True, which='both', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ml_function_approximation.png', dpi=150)
    print("  ✓ 图表已保存：ml_function_approximation.png")


def plot_rt_entropy_visualization(platform):
    """可视化 RT 熵计算"""
    print("\n[演示 4] Ryu-Takayanagi 熵可视化")
    print("-" * 60)
    
    # 创建不同大小的边界区域
    sizes = np.linspace(0.1, 2.0, 20)
    entropies = []
    
    for size in sizes:
        boundary_region = np.array([[0, 0, 0], [size, 0, 0]])
        
        def bulk_metric(z, x):
            return 1.0
        
        entropy = platform.holographic.compute_ryu_takayanagi_entropy(
            boundary_region, bulk_metric
        )
        entropies.append(entropy)
        print(f"  区域大小 L={size:.2f}: 熵 S = {entropy:.6f}")
    
    plt.figure(figsize=(10, 6))
    plt.plot(sizes, entropies, 'o-', linewidth=2, markersize=6, color='#4ECDC4')
    plt.xlabel('边界区域大小 L', fontsize=12)
    plt.ylabel('Ryu-Takayanagi 熵', fontsize=12)
    plt.title('纠缠熵与边界区域大小的关系', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # 添加趋势线
    z = np.polyfit(sizes, entropies, 2)
    p = np.poly1d(z)
    plt.plot(sizes, p(sizes), 'r--', linewidth=2, alpha=0.5, label='二次拟合')
    plt.legend(fontsize=11)
    
    plt.tight_layout()
    plt.savefig('rt_entropy_visualization.png', dpi=150)
    print("  ✓ 图表已保存：rt_entropy_visualization.png")


def main():
    """主演示函数"""
    print("="*70)
    print("先进计算物理平台 - 综合演示")
    print("="*70)
    
    # 创建平台
    config = PlatformConfig(
        use_gpu=True,
        cloud_provider='local',
        n_workers=4,
        precision='float64'
    )
    
    platform = AdvancedPhysicsPlatform(config)
    
    # 运行所有演示
    try:
        plot_correlator_scaling(platform)
        plot_entanglement_comparison(platform)
        plot_ml_training(platform)
        plot_rt_entropy_visualization(platform)
        
        print("\n" + "="*70)
        print("✓ 所有演示完成！")
        print("="*70)
        print("\n生成的图表:")
        print("  1. correlator_scaling.png - 关联子标度律")
        print("  2. entanglement_comparison.png - 纠缠熵比较")
        print("  3. ml_function_approximation.png - ML 函数逼近")
        print("  4. rt_entropy_visualization.png - RT 熵可视化")
        print("\n查看图表文件以获取详细结果。")
        
    except Exception as e:
        print(f"\n演示过程中出现错误：{e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
