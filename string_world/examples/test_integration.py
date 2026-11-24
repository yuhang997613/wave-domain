"""
弦理论模拟世界 - 系统集成测试

测试系统集成模块:
1. SystemIntegrator - 系统集成器
2. UnifiedInterface - 统一接口
3. PerformanceOptimizer - 性能优化器
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
from pathlib import Path
import numpy as np

# 添加路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.integration import SystemIntegrator, UnifiedInterface, PerformanceOptimizer


def test_system_integrator():
    """测试系统集成器"""
    print("=" * 70)
    print("测试系统集成器")
    print("=" * 70)
    
    # 创建集成器
    integrator = SystemIntegrator()
    print(f"   ✓ 创建系统集成器：{integrator}")
    
    # 初始化各模块
    print("\n   初始化模块:")
    
    # 量子模块
    integrator.initialize_quantum_module(n_levels=2)
    print(f"   ✓ 量子模块初始化")
    
    # TDA 模块
    integrator.initialize_tda_module(max_dimension=2)
    print(f"   ✓ TDA 模块初始化")
    
    # 通信模块
    integrator.initialize_comm_module(wavelength=1550e-9)
    print(f"   ✓ 通信模块初始化")
    
    # 弦振动模块
    integrator.initialize_string_module(n_modes=10)
    print(f"   ✓ 弦振动模块初始化")
    
    # 混沌控制模块
    integrator.initialize_chaos_module(sampling_rate=1000.0)
    print(f"   ✓ 混沌控制模块初始化")
    
    # 检查初始化状态
    status = integrator.modules_initialized
    initialized = sum(status.values())
    total = len(status)
    print(f"\n   模块初始化：{initialized}/{total}")
    
    # 运行集成模拟
    print("\n   运行集成模拟:")
    results = integrator.run_integrated_simulation(n_steps=50, dt=0.001)
    
    print(f"   ✓ 量子态：{len(results['quantum_states'])}个")
    print(f"   ✓ 拓扑特征：{len(results['topological_features'])}个")
    print(f"   ✓ 通信包：{len(results['comm_packets'])}个")
    print(f"   ✓ 弦模式：{len(results['string_modes'])}个")
    print(f"   ✓ 混沌态：{len(results['chaos_states'])}个")
    
    # 性能统计
    perf_stats = integrator.performance_stats
    print(f"\n   性能统计:")
    print(f"   ✓ 总时间：{perf_stats['total_time']*1000:.2f}ms")
    print(f"   ✓ 量子时间：{perf_stats['quantum_time']*1000:.2f}ms")
    print(f"   ✓ TDA 时间：{perf_stats['tda_time']*1000:.2f}ms")
    print(f"   ✓ 通信时间：{perf_stats['comm_time']*1000:.2f}ms")
    print(f"   ✓ 弦时间：{perf_stats['string_time']*1000:.2f}ms")
    print(f"   ✓ 混沌时间：{perf_stats['chaos_time']*1000:.2f}ms")
    
    # 系统状态
    system_status = integrator.get_system_status()
    print(f"\n   系统状态:")
    print(f"   ✓ 时间戳：{system_status['timestamp']:.4f}")
    print(f"   ✓ 迭代次数：{system_status['iteration']}")
    print(f"   ✓ 性能指标：{len(system_status['performance'])}项")
    
    print("\n✓ 系统集成器测试完成\n")
    
    return integrator


def test_unified_interface():
    """测试统一接口"""
    print("=" * 70)
    print("测试统一接口")
    print("=" * 70)
    
    # 创建统一接口
    interface = UnifiedInterface()
    print(f"   ✓ 创建统一接口：{interface}")
    
    # 初始化系统
    config = {
        'quantum': {'n_levels': 2},
        'tda': {'max_dimension': 2},
        'comm': {'wavelength': 1550e-9},
        'string': {'n_modes': 10},
        'chaos': {'sampling_rate': 1000.0}
    }
    
    print("\n   初始化系统:")
    interface.initialize(config)
    print(f"   ✓ 系统初始化完成")
    
    # 运行模拟
    print("\n   运行模拟:")
    results = interface.simulate(n_steps=30, dt=0.001)
    print(f"   ✓ 模拟完成：{len(results)}个结果")
    
    # 获取状态
    status = interface.get_status()
    print(f"\n   系统状态:")
    print(f"   ✓ 模块：{sum(status['modules_initialized'].values())}/{len(status['modules_initialized'])}")
    print(f"   ✓ 时间：{status['performance'].get('total_time', 0)*1000:.2f}ms")
    
    print("\n✓ 统一接口测试完成\n")
    
    return interface


def test_performance_optimizer():
    """测试性能优化器"""
    print("=" * 70)
    print("测试性能优化器")
    print("=" * 70)
    
    # 创建优化器
    optimizer = PerformanceOptimizer()
    print(f"   ✓ 创建性能优化器：{optimizer}")
    
    # 性能数据
    perf_stats = {
        'total_time': 1.5,
        'quantum_time': 0.6,
        'tda_time': 0.3,
        'comm_time': 0.2,
        'string_time': 0.3,
        'chaos_time': 0.1
    }
    
    # 分析性能
    print("\n   性能分析:")
    analysis = optimizer.analyze_performance(perf_stats)
    print(f"   ✓ 瓶颈模块：{analysis['bottleneck']}")
    print(f"   ✓ 瓶颈占比：{analysis['bottleneck_percentage']:.1f}%")
    print(f"   ✓ 总时间：{analysis['total_time']}s")
    print(f"   ✓ 优化建议：{len(analysis['suggestions'])}条")
    
    # 内存优化
    print("\n   内存优化:")
    context = SystemIntegrator().context
    memory_stats = optimizer.optimize_memory(context)
    print(f"   ✓ 量子对象：{memory_stats['quantum_objects']}")
    print(f"   ✓ TDA 对象：{memory_stats['tda_objects']}")
    print(f"   ✓ 通信对象：{memory_stats['comm_objects']}")
    print(f"   ✓ 弦对象：{memory_stats['string_objects']}")
    print(f"   ✓ 混沌对象：{memory_stats['chaos_objects']}")
    
    # 记录优化
    print("\n   优化记录:")
    before = {'total_time': 2.0, 'quantum_time': 0.8}
    after = {'total_time': 1.5, 'quantum_time': 0.5}
    optimizer.record_optimization(before, after)
    
    history = optimizer.get_optimization_history()
    print(f"   ✓ 优化历史：{len(history)}条")
    
    if history:
        improvement = history[0]['improvement']
        print(f"   ✓ 性能提升：{improvement}")
    
    print("\n✓ 性能优化器测试完成\n")
    
    return optimizer


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("弦理论模拟世界 - 系统集成测试")
    print("=" * 70 + "\n")
    
    try:
        # 测试系统集成器
        integrator = test_system_integrator()
        
        # 测试统一接口
        interface = test_unified_interface()
        
        # 测试性能优化器
        optimizer = test_performance_optimizer()
        
        print("=" * 70)
        print("所有系统集成测试完成！✓")
        print("=" * 70 + "\n")
        
        # 打印最终状态
        print("最终系统状态:")
        status = interface.get_status()
        print(f"  - 初始化模块：{sum(status['modules_initialized'].values())}/{len(status['modules_initialized'])}")
        print(f"  - 总时间：{status['performance'].get('total_time', 0)*1000:.2f}ms")
        print(f"  - 迭代次数：{status['iteration']}")
        
    except Exception as e:
        print(f"\n✗ 测试失败：{e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
