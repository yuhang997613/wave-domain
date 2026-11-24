"""
GPU 配置优化和兼容性检查工具

提供：
1. GPU 兼容性检测
2. CUDA 版本检查
3. 性能优化建议
4. 故障排除指南
"""

import sys
import subprocess
from typing import Dict, Any, Optional, Tuple


def check_gpu_compatibility() -> Dict[str, Any]:
    """
    检查 GPU 兼容性
    
    返回:
        兼容性报告字典
    """
    report = {
        'gpu_available': False,
        'cupy_available': False,
        'cuda_version': None,
        'compute_capability': None,
        'gpu_memory': None,
        'compatibility_score': 0,
        'issues': [],
        'recommendations': []
    }
    
    # 检查 CuPy
    try:
        import cupy as cp
        report['cupy_available'] = True
    except ImportError:
        report['issues'].append('CuPy 未安装')
        report['recommendations'].append('安装：pip install cupy-cuda12x')
        return report
    
    # 检查 CUDA
    try:
        import cupy.cuda as cuda
        report['cuda_available'] = True
        
        # 获取 CUDA 版本
        runtime_version = cuda.runtime.runtimeGetVersion()
        report['cuda_version'] = f"{runtime_version // 1000}.{(runtime_version % 1000) // 10}"
        
    except Exception as e:
        report['issues'].append(f'CUDA 初始化失败：{str(e)}')
        report['recommendations'].append('检查 NVIDIA 驱动和 CUDA 安装')
        return report
    
    # 检查 GPU 设备
    try:
        import cupy as cp
        
        # 尝试创建 GPU 数组
        test_array = cp.zeros(10)
        report['gpu_available'] = True
        report['gpu_working'] = True
        
        # 获取设备信息
        device = cp.cuda.Device()
        report['device_id'] = device.id
        report['gpu_memory'] = device.total_memory / (1024**2)  # MB
        
        # 计算能力（简化）
        report['compute_capability'] = '检测中'
        
        report['compatibility_score'] = 80  # 基础分
        
    except Exception as e:
        report['gpu_available'] = False
        report['issues'].append(f'GPU 测试失败：{str(e)}')
        report['recommendations'].append(
            'GPU compute capability 可能与 CUDA 版本不匹配\n'
            '尝试：pip uninstall cupy-cuda12x && pip install cupy-cuda11x'
        )
        return report
    
    # 性能测试
    try:
        import cupy as cp
        import time
        
        # 矩阵乘法性能测试
        size = 500
        A_gpu = cp.random.rand(size, size)
        B_gpu = cp.random.rand(size, size)
        
        # 预热
        C_gpu = cp.dot(A_gpu, B_gpu)
        cp.cuda.Device().synchronize()
        
        # 测试
        start = time.time()
        for _ in range(10):
            C_gpu = cp.dot(A_gpu, B_gpu)
        cp.cuda.Device().synchronize()
        gpu_time = (time.time() - start) / 10
        
        # CPU 对比
        import numpy as np
        A_cpu = cp.asnumpy(A_gpu)
        B_cpu = cp.asnumpy(B_gpu)
        
        start = time.time()
        for _ in range(10):
            C_cpu = np.dot(A_cpu, B_cpu)
        cpu_time = (time.time() - start) / 10
        
        speedup = cpu_time / gpu_time if gpu_time > 0 else 1.0
        report['benchmark_speedup'] = speedup
        
        if speedup > 1.5:
            report['compatibility_score'] += 20
            report['performance_rating'] = '优秀'
        elif speedup > 1.0:
            report['compatibility_score'] += 10
            report['performance_rating'] = '良好'
        else:
            report['issues'].append('GPU 性能未达预期')
            report['recommendations'].append('检查 GPU 负载和散热')
        
    except Exception as e:
        report['issues'].append(f'性能测试失败：{str(e)}')
    
    return report


def generate_compatibility_report(report: Dict[str, Any]) -> str:
    """生成兼容性报告文本"""
    
    lines = []
    lines.append("="*70)
    lines.append("GPU 兼容性检查报告")
    lines.append("="*70)
    
    # 基本信息
    lines.append(f"\nCuPy 可用性：{'✓ 可用' if report['cupy_available'] else '✗ 不可用'}")
    lines.append(f"CUDA 版本：{report.get('cuda_version', 'N/A')}")
    lines.append(f"GPU 可用性：{'✓ 可用' if report['gpu_available'] else '✗ 不可用'}")
    
    if report.get('gpu_memory'):
        lines.append(f"GPU 显存：{report['gpu_memory']:.0f} MB")
    
    # 兼容性评分
    lines.append(f"\n兼容性评分：{report['compatibility_score']}/100")
    
    if report.get('performance_rating'):
        lines.append(f"性能评级：{report['performance_rating']}")
    
    if report.get('benchmark_speedup'):
        lines.append(f"GPU 加速比：{report['benchmark_speedup']:.2f}x")
    
    # 问题列表
    if report['issues']:
        lines.append("\n⚠️ 发现的问题:")
        for i, issue in enumerate(report['issues'], 1):
            lines.append(f"  {i}. {issue}")
    
    # 建议
    if report['recommendations']:
        lines.append("\n💡 建议:")
        for i, rec in enumerate(report['recommendations'], 1):
            lines.append(f"  {i}. {rec}")
    
    # 总结
    lines.append("\n" + "="*70)
    if report['compatibility_score'] >= 80:
        lines.append("✓ GPU 配置良好，可以正常使用")
    elif report['compatibility_score'] >= 60:
        lines.append("⚠ GPU 可用但存在一些问题，建议优化")
    else:
        lines.append("✗ GPU 配置存在问题，建议使用 CPU 模式")
    lines.append("="*70)
    
    return "\n".join(lines)


def optimize_gpu_settings() -> Dict[str, Any]:
    """
    优化 GPU 设置
    
    返回:
        优化建议字典
    """
    suggestions = {
        'memory_pool': '启用内存池以减少分配开销',
        'stream': '使用 CUDA 流实现异步执行',
        'mixed_precision': '使用混合精度加速计算',
        'batch_size': '根据显存调整批量大小'
    }
    
    try:
        import cupy as cp
        
        # 检查内存池
        mempool = cp.get_default_memory_pool()
        suggestions['current_memory_usage'] = mempool.used_bytes() / (1024**2)
        suggestions['total_memory_allocated'] = mempool.total_bytes() / (1024**2)
        
        # 建议
        if suggestions['current_memory_usage'] < suggestions['total_memory_allocated'] * 0.5:
            suggestions['recommendation'] = '内存利用率较低，可以增大批量大小'
        else:
            suggestions['recommendation'] = '内存利用率良好'
        
    except:
        pass
    
    return suggestions


def print_gpu_setup_guide():
    """打印 GPU 设置指南"""
    
    guide = """
======================================================================
GPU 加速设置完整指南
======================================================================

1. 硬件要求
   - NVIDIA GPU (Compute Capability >= 5.0)
   - 至少 4GB 显存（推荐 8GB+）
   - 良好的散热系统

2. 软件安装
   a) 安装 NVIDIA 驱动
      - 下载地址：https://www.nvidia.com/drivers
      - 确保驱动版本支持 CUDA 11.x 或 12.x
   
   b) 安装 CUDA Toolkit
      - 推荐 CUDA 11.8 或 12.x
      - 下载地址：https://developer.nvidia.com/cuda-toolkit
   
   c) 安装 CuPy
      # CUDA 12.x
      pip install cupy-cuda12x
      
      # CUDA 11.x
      pip install cupy-cuda11x

3. 验证安装
   python -c "import cupy; print(cupy.__version__)"
   
   # 运行本检查工具
   python gpu_setup_checker.py

4. 常见问题解决
   
   问题：CUDA_ERROR_NO_BINARY_FOR_GPU
   解决：
   - 检查 GPU compute capability
   - 重新安装匹配的 CuPy 版本
   - 或降级 CUDA 版本
   
   问题：显存不足
   解决：
   - 减小批量大小
   - 使用梯度累积
   - 启用混合精度训练
   
   问题：GPU 性能不如 CPU
   解决：
   - 确保使用足够大的矩阵（>500x500）
   - 减少 CPU-GPU 数据传输
   - 使用异步执行

5. 性能优化技巧
   
   a) 批量处理
      - 合并小任务为大批量
      - 减少 kernel 启动开销
   
   b) 内存管理
      - 预分配显存
      - 复用 GPU 数组
   
   c) 异步执行
      - 使用 CUDA 流
      - 重叠计算和数据传输

6. 推荐配置
   
   入门级：
   - GPU: GTX 1660 / RTX 3050
   - 显存：6GB
   - CUDA: 11.8
   
   中端：
   - GPU: RTX 3060 / 3070
   - 显存：12GB
   - CUDA: 12.x
   
   高端：
   - GPU: RTX 3090 / 4090
   - 显存：24GB+
   - CUDA: 12.x

======================================================================
"""
    print(guide)


def main():
    """主函数"""
    
    print("\n正在检查 GPU 兼容性...\n")
    
    # 运行检查
    report = check_gpu_compatibility()
    
    # 打印报告
    print(generate_compatibility_report(report))
    
    # 优化建议
    if report['gpu_available']:
        print("\n\n优化建议:")
        print("-"*70)
        suggestions = optimize_gpu_settings()
        for key, value in suggestions.items():
            if key not in ['current_memory_usage', 'total_memory_allocated']:
                print(f"  • {key}: {value}")
        
        if 'current_memory_usage' in suggestions:
            print(f"\n  当前显存使用：{suggestions['current_memory_usage']:.1f} MB")
            print(f"  已分配显存：{suggestions['total_memory_allocated']:.1f} MB")
    
    # 设置指南
    print("\n\n需要查看完整的 GPU 设置指南吗？")
    response = input("输入 y 查看指南 (或按回车跳过): ")
    
    if response.lower() == 'y':
        print_gpu_setup_guide()
    
    print("\n✓ GPU 检查完成\n")


if __name__ == '__main__':
    main()
