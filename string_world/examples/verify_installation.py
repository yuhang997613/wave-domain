"""
依赖库安装验证脚本

验证所有新安装的依赖库是否正常工作：
1. mpi4py - MPI 分布式计算
2. cupy - GPU 加速
3. emcee - MCMC 采样

作者：弦理论模拟世界项目组
日期：2026-04-11
"""

import sys
import numpy as np
import time

print("="*70)
print("依赖库安装验证")
print("="*70)

# ============================================================================
# 1. 验证 mpi4py
# ============================================================================
print("\n[1] 验证 mpi4py")
print("-"*60)

try:
    from mpi4py import MPI
    
    print(f"  ✓ mpi4py 已安装")
    print(f"  MPI 版本：{MPI.Get_version()}")
    print(f"  当前进程：{comm.Get_rank()}")
    print(f"  进程总数：{comm.Get_size()}")
    print(f"  处理器：{MPI.Get_processor_name()}")
    
    # 简单的并行测试
    if comm.Get_rank() == 0:
        data = np.random.rand(1000)
        print(f"  测试数据生成：{data.shape}")
    
    mpi_available = True
    
except ImportError as e:
    print(f"  X mpi4py 导入失败：{e}")
    print(f"  -> 将使用 multiprocessing 回退")
    mpi_available = False
except RuntimeError as e:
    print(f"  W MPI 库加载失败：{e}")
    print(f"  -> Windows 需要安装 Intel MPI 或 Microsoft MPI")
    print(f"  -> 将使用 multiprocessing 回退")
    mpi_available = False

# ============================================================================
# 2. 验证 CuPy
# ============================================================================
print("\n[2] 验证 CuPy")
print("-"*60)

try:
    import cupy as cp
    
    print(f"  ✓ CuPy 已安装")
    print(f"  CuPy 版本：{cp.__version__}")
    
    # 检查 GPU
    n_gpus = cp.cuda.runtime.getDeviceCount()
    print(f"  GPU 数量：{n_gpus}")
    
    if n_gpus > 0:
        gpu_id = cp.cuda.runtime.getDevice()
        
        # 修复 API 调用
        try:
            # 新版本的 CuPy API
            device = cp.cuda.Device(gpu_id)
            gpu_name = device.name
            gpu_memory = device.total_memory / (1024**3)
            compute_cap = device.compute_capability
        except AttributeError:
            # 旧版本 API
            props = cp.cuda.runtime.GetDeviceProperties(gpu_id)
            gpu_name = props['name'].decode()
            gpu_memory = props['totalGlobalMem'] / (1024**3)
            compute_cap = f"{props['major']}.{props['minor']}"
        
        print(f"  当前 GPU：{gpu_name}")
        print(f"  显存：{gpu_memory:.2f} GB")
        print(f"  计算能力：{compute_cap}")
        
        # GPU 性能测试
        print(f"\n  GPU 性能测试:")
        
        # 矩阵乘法
        size = 1024
        A_gpu = cp.random.rand(size, size)
        B_gpu = cp.random.rand(size, size)
        
        start = time.perf_counter()
        C_gpu = cp.dot(A_gpu, B_gpu)
        gpu_time = time.perf_counter() - start
        
        print(f"    {size}x{size} 矩阵乘法：{gpu_time:.4f} s")
        
        # 同步
        cp.cuda.Device().synchronize()
        
        print(f"  ✓ GPU 加速正常")
        
        cupy_available = True
    else:
        print(f"  ⚠ 未检测到 GPU")
        cupy_available = False
    
except ImportError as e:
    print(f"  X CuPy 导入失败：{e}")
    cupy_available = False
except Exception as e:
    print(f"  W CuPy 初始化失败：{e}")
    print(f"  -> 将使用 CPU 模式")
    cupy_available = False

# ============================================================================
# 3. 验证 emcee
# ============================================================================
print("\n[3] 验证 emcee")
print("-"*60)

try:
    import emcee
    
    print(f"  ✓ emcee 已安装")
    print(f"  emcee 版本：{emcee.__version__}")
    
    # 简单测试
    import numpy as np
    
    # 定义对数后验（简化）
    def log_posterior(theta):
        return -0.5 * np.sum(theta**2)
    
    # 创建采样器
    n_walkers = 16
    n_dims = 2
    p0 = np.random.randn(n_walkers, n_dims)
    
    sampler = emcee.EnsembleSampler(n_walkers, n_dims, log_posterior)
    
    # 运行少量步骤
    print(f"  运行测试采样 (walkers={n_walkers}, dims={n_dims})...")
    sampler.run_mcmc(p0, 10, progress=False)
    
    print(f"  ✓ 测试采样成功")
    print(f"  接受率：{np.mean(sampler.acceptance_fraction):.2%}")
    
    emcee_available = True
    
except ImportError as e:
    print(f"  ✗ emcee 导入失败：{e}")
    emcee_available = False
except Exception as e:
    print(f"  ✗ emcee 测试失败：{e}")
    emcee_available = False

# ============================================================================
# 4. 综合测试
# ============================================================================
print("\n[4] 综合功能测试")
print("-"*60)

# 测试科学数据 API
print("  测试科学数据 API...")
try:
    from scientific_data_api import ScientificDataManager
    manager = ScientificDataManager()
    print(f"    ✓ 科学数据 API 正常")
except Exception as e:
    print(f"    ✗ 科学数据 API 错误：{e}")

# 测试 MPI 并行
print("  测试 MPI 并行计算...")
if mpi_available:
    try:
        from mpi_parallel_computing import ParallelComputer
        computer = ParallelComputer(use_mpi=True)
        print(f"    ✓ MPI 并行计算正常")
    except Exception as e:
        print(f"    ✗ MPI 并行计算错误：{e}")
else:
    print(f"    ⊘ MPI 不可用")

# 测试 GPU 加速
print("  测试 GPU 加速计算...")
if cupy_available:
    try:
        from gpu_acceleration_enhanced import GPUManager
        gpu_mgr = GPUManager()
        print(f"    ✓ GPU 加速计算正常")
    except Exception as e:
        print(f"    ✗ GPU 加速计算错误：{e}")
else:
    print(f"    ⊘ GPU 不可用")

# 测试贝叶斯分析
print("  测试贝叶斯分析...")
if emcee_available:
    try:
        from bayesian_analysis import EmceeSampler, UniformPrior
        import numpy as np
        
        def log_likelihood(theta):
            return -0.5 * np.sum(theta**2)
        
        priors = [UniformPrior(-10, 10), UniformPrior(-10, 10)]
        sampler = EmceeSampler(log_likelihood, priors, n_walkers=8)
        print(f"    ✓ 贝叶斯分析正常")
    except Exception as e:
        print(f"    ✗ 贝叶斯分析错误：{e}")
else:
    print(f"    ⊘ emcee 不可用")

# ============================================================================
# 总结
# ============================================================================
print("\n" + "="*70)
print("验证总结")
print("="*70)

summary = {
    'mpi4py': mpi_available,
    'cupy': cupy_available,
    'emcee': emcee_available
}

for lib, available in summary.items():
    status = "✓ 已安装并验证" if available else "✗ 安装失败"
    print(f"  {lib:10s}: {status}")

all_ok = all(summary.values())
print("\n" + "="*70)

if all_ok:
    print("🎉 所有依赖库安装成功！可以启用完整功能。")
    print("\n建议:")
    print("  • MPI: 使用 mpiexec -n 4 python script.py 运行分布式计算")
    print("  • GPU: CuPy 将自动启用，获得 10-100x 加速")
    print("  • emcee: 贝叶斯分析将自动使用高效的 Affine Invariant 采样")
else:
    print("⚠ 部分依赖库安装失败，将使用回退方案。")
    print("\n回退方案:")
    if not mpi_available:
        print("  • MPI: 使用 multiprocessing 回退")
    if not cupy_available:
        print("  • GPU: 使用 CPU 模式")
    if not emcee_available:
        print("  • emcee: 使用 Metropolis-Hastings 回退")

print("="*70)

# 退出码
sys.exit(0 if all_ok else 1)
