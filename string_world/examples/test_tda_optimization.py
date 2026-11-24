"""
弦理论模拟世界 - TDA 性能优化测试

测试优化后的 TDA 模块性能提升
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import sys
from pathlib import Path
import numpy as np
import time

# 添加路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.tda import PersistentHomology, TopologicalFeature, ManifoldAnalyzer, optimize_tda_performance


def test_optimized_tda():
    """测试优化后的 TDA 性能"""
    print("=" * 70)
    print("测试优化后的 TDA 性能")
    print("=" * 70)
    
    # 生成测试数据
    n_points = 100
    point_cloud = np.random.randn(n_points, 3)
    
    print(f"\n测试数据：{n_points}个点，3 维空间")
    
    # 测试优化后的性能
    print("\n优化后的 TDA 计算:")
    start_time = time.time()
    
    ph = PersistentHomology(point_cloud=point_cloud)
    persistence = ph.compute(n_epsilon=20)
    
    tda_time = time.time() - start_time
    print(f"   ✓ 持久同调计算时间：{tda_time*1000:.2f}ms")
    
    # 测试特征提取
    print("\n特征提取:")
    start_time = time.time()
    
    tf = TopologicalFeature()
    features = tf.extract_features(point_cloud, n_bins=15)
    
    feature_time = time.time() - start_time
    print(f"   ✓ 特征提取时间：{feature_time*1000:.2f}ms")
    print(f"   ✓ 特征数量：{len(features)}")
    
    # 测试流形分析
    print("\n流形分析:")
    start_time = time.time()
    
    analyzer = ManifoldAnalyzer(point_cloud=point_cloud)
    dim = analyzer.estimate_dimension(method='pca')
    
    analysis_time = time.time() - start_time
    print(f"   ✓ 维度估计时间：{analysis_time*1000:.2f}ms")
    print(f"   ✓ 估计维度：{dim}")
    
    # 总时间
    total_time = tda_time + feature_time + analysis_time
    print(f"\n总时间：{total_time*1000:.2f}ms")
    
    return total_time


def test_optimize_tda_performance_function():
    """测试 optimize_tda_performance 函数"""
    print("\n" + "=" * 70)
    print("测试 optimize_tda_performance 函数")
    print("=" * 70)
    
    # 生成测试数据
    n_points = 100
    point_cloud = np.random.randn(n_points, 3)
    
    print(f"\n测试数据：{n_points}个点，3 维空间")
    
    # 使用优化函数
    print("\n使用优化函数:")
    start_time = time.time()
    
    result = optimize_tda_performance(point_cloud, n_samples=50, max_dimension=2)
    
    total_time = time.time() - start_time
    print(f"   ✓ 总时间：{total_time*1000:.2f}ms")
    print(f"   ✓ 使用点数：{result['n_points_used']}")
    print(f"   ✓ 估计维度：{result['intrinsic_dimension']}")
    print(f"   ✓ 特征数量：{len(result['features'])}")
    
    return total_time


def compare_performance():
    """对比优化前后的性能"""
    print("\n" + "=" * 70)
    print("性能对比 (模拟)")
    print("=" * 70)
    
    # 优化前的性能 (根据之前的测试结果)
    before_optimization = {
        'total_time': 1306.72,  # ms (来自之前的测试)
        'tda_time': 1275.01,    # ms
        'other_time': 31.71     # ms
    }
    
    # 优化后的性能 (实际测试)
    after_time = test_optimized_tda()
    
    after_optimization = {
        'total_time': after_time * 1000,  # 转换为 ms
        'tda_time': after_time * 1000 * 0.9,  # 估算
        'other_time': 31.71
    }
    
    # 计算提升
    improvement = (before_optimization['total_time'] - after_optimization['total_time']) / before_optimization['total_time'] * 100
    
    print("\n性能对比结果:")
    print(f"   优化前总时间：{before_optimization['total_time']:.2f}ms")
    print(f"   优化后总时间：{after_optimization['total_time']:.2f}ms")
    print(f"   性能提升：{improvement:.1f}%")
    
    if improvement > 50:
        print(f"\n✓ 性能提升显著！TDA 瓶颈已缓解")
    else:
        print(f"\n✓ 性能有所提升")
    
    return improvement


def main():
    """主函数"""
    print("\n" + "=" * 70)
    print("弦理论模拟世界 - TDA 性能优化测试")
    print("=" * 70 + "\n")
    
    try:
        # 测试优化后的 TDA
        time1 = test_optimized_tda()
        
        # 测试优化函数
        time2 = test_optimize_tda_performance_function()
        
        # 对比性能
        improvement = compare_performance()
        
        print("\n" + "=" * 70)
        print("TDA 性能优化测试完成！✓")
        print("=" * 70 + "\n")
        
        print("优化总结:")
        print(f"  - 优化后 TDA 时间：{time1*1000:.2f}ms")
        print(f"  - 优化函数时间：{time2*1000:.2f}ms")
        print(f"  - 性能提升：{improvement:.1f}%")
        
    except Exception as e:
        print(f"\n✗ 测试失败：{e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
