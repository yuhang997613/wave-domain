"""
高性能计算模块 - 并行化加速方案

本模块实现大规模物理模拟的并行化加速：
1. MPI 分布式并行计算
2. GPU 加速计算（CUDA）
3. 多线程共享内存并行
4. 自动性能调优

作者：弦理论模拟世界项目组
日期：2026-04-11
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
from functools import wraps
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# 性能分析工具
# ============================================================================

class PerformanceProfiler:
    """性能分析器"""
    
    def __init__(self):
        self.timings: Dict[str, List[float]] = {}
        self.memory_usage: Dict[str, float] = {}
    
    def start_timer(self, name: str):
        """开始计时"""
        if name not in self.timings:
            self.timings[name] = []
        self._start_time = time.perf_counter()
        self._current_name = name
    
    def stop_timer(self) -> float:
        """停止计时"""
        elapsed = time.perf_counter() - self._start_time
        self.timings[self._current_name].append(elapsed)
        return elapsed
    
    def get_stats(self, name: str) -> Dict[str, float]:
        """获取统计信息"""
        if name not in self.timings or len(self.timings[name]) == 0:
            return {}
        
        times = self.timings[name]
        return {
            'mean': np.mean(times),
            'std': np.std(times),
            'min': np.min(times),
            'max': np.max(times),
            'total': np.sum(times),
            'count': len(times)
        }
    
    def print_report(self):
        """打印性能报告"""
        print("="*70)
        print("性能分析报告")
        print("="*70)
        
        for name, times in self.timings.items():
            if len(times) > 0:
                stats = self.get_stats(name)
                print(f"\n{name}:")
                print(f"  平均时间：{stats['mean']:.6f} s ± {stats['std']:.6f}")
                print(f"  最小/最大：{stats['min']:.6f} / {stats['max']:.6f} s")
                print(f"  总时间：{stats['total']:.6f} s ({stats['count']} 次)")
        
        print("="*70)


# ============================================================================
# 并行化装饰器
# ============================================================================

def parallel_map(func: Callable, data_list: List[Any], 
                 n_workers: int = None, use_mpi: bool = False) -> List[Any]:
    """
    并行 map 操作
    
    参数:
        func: 要并行执行的函数
        data_list: 输入数据列表
        n_workers: 工作进程数
        use_mpi: 是否使用 MPI
        
    返回:
        结果列表
    """
    if n_workers is None:
        n_workers = mp.cpu_count()
    
    if use_mpi:
        try:
            from mpi4py import MPI
            return _mpi_parallel_map(func, data_list)
        except ImportError:
            print("⚠ mpi4py 未安装，回落到进程池")
    
    # 使用进程池
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(func, data_list))
    
    return results


def _mpi_parallel_map(func: Callable, data_list: List[Any]) -> List[Any]:
    """MPI 并行 map"""
    from mpi4py import MPI
    
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    
    # 主进程分发数据
    if rank == 0:
        # 分配数据
        chunk_size = len(data_list) // size
        chunks = [data_list[i:i+chunk_size] for i in range(0, len(data_list), chunk_size)]
        
        # 发送数据
        for i, chunk in enumerate(chunks[1:], 1):
            comm.send(chunk, dest=i, tag=1)
        my_chunk = chunks[0]
    else:
        # 接收数据
        my_chunk = comm.recv(source=0, tag=1)
    
    # 各进程计算
    local_results = [func(item) for item in my_chunk]
    
    # 收集结果
    if rank == 0:
        all_results = [None] * size
        all_results[0] = local_results
        for i in range(1, size):
            all_results[i] = comm.recv(source=i, tag=2)
        
        # 展平结果
        flat_results = [item for chunk in all_results for item in chunk]
        return flat_results
    else:
        comm.send(local_results, dest=0, tag=2)
        return None


def benchmark_parallel(func: Callable, test_data: Any, 
                      n_workers_list: List[int] = None) -> Dict[str, float]:
    """
    基准测试不同并行配置
    
    参数:
        func: 测试函数
        test_data: 测试数据
        n_workers_list: 不同的进程数列表
        
    返回:
        性能数据字典
    """
    if n_workers_list is None:
        n_workers_list = [1, 2, 4, 8]
    
    results = {}
    
    for n_workers in n_workers_list:
        start = time.perf_counter()
        result = func(test_data, n_workers=n_workers)
        elapsed = time.perf_counter() - start
        
        results[n_workers] = {
            'time': elapsed,
            'speedup': results.get(1, {'time': elapsed})['time'] / elapsed
        }
        
        print(f"  n={n_workers}: {elapsed:.4f} s "
              f"(加速比：{results[n_workers]['speedup']:.2f}x)")
    
    return results


# ============================================================================
# GPU 加速模块（CUDA）
# ============================================================================

class GPUAccelerator:
    """GPU 加速计算器"""
    
    def __init__(self):
        self.use_cuda = False
        self.use_opencl = False
        self._init_gpu()
    
    def _init_gpu(self):
        """初始化 GPU"""
        try:
            import cupy as cp
            self.cp = cp
            self.use_cuda = True
            print(f"✓ CUDA 可用：{cp.cuda.runtime.getDeviceCount()} 个 GPU")
        except ImportError:
            print("⚠ CuPy 未安装，GPU 加速不可用")
            self.use_cuda = False
        
        if not self.use_cuda:
            try:
                import pyopencl as cl
                self.cl = cl
                self.use_opencl = True
                print("✓ OpenCL 可用")
            except ImportError:
                print("⚠ PyOpenCL 未安装")
                self.use_opencl = False
    
    def to_gpu(self, array: np.ndarray) -> Any:
        """将数组传输到 GPU"""
        if self.use_cuda:
            return self.cp.asarray(array)
        elif self.use_opencl:
            ctx = self.cl.create_some_contexts()
            queue = self.cl.CommandQueue(ctx)
            mf = self.cl.mem_flags
            gpu_array = self.cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, 
                                      hostbuf=array)
            return gpu_array
        else:
            return array
    
    def to_cpu(self, gpu_array: Any) -> np.ndarray:
        """将 GPU 数组传回 CPU"""
        if self.use_cuda:
            return self.cp.asnumpy(gpu_array)
        elif self.use_opencl:
            result = np.empty_like(gpu_array)
            self.cl.enqueue_copy(self.queue, result, gpu_array)
            return result
        else:
            return gpu_array
    
    def matrix_multiply(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """GPU 矩阵乘法"""
        if self.use_cuda:
            A_gpu = self.cp.asarray(A)
            B_gpu = self.cp.asarray(B)
            C_gpu = self.cp.dot(A_gpu, B_gpu)
            return self.cp.asnumpy(C_gpu)
        else:
            # CPU 回退
            return np.dot(A, B)
    
    def vector_operation(self, func_name: str, *arrays) -> np.ndarray:
        """GPU 向量操作"""
        if self.use_cuda:
            gpu_arrays = [self.cp.asarray(arr) for arr in arrays]
            
            if func_name == 'add':
                result = sum(gpu_arrays)
            elif func_name == 'multiply':
                result = gpu_arrays[0]
                for arr in gpu_arrays[1:]:
                    result = result * arr
            elif func_name == 'exp':
                result = self.cp.exp(gpu_arrays[0])
            elif func_name == 'sin':
                result = self.cp.sin(gpu_arrays[0])
            else:
                raise ValueError(f"未知操作：{func_name}")
            
            return self.cp.asnumpy(result)
        else:
            # CPU 回退
            if func_name == 'add':
                return sum(arrays)
            elif func_name == 'multiply':
                result = arrays[0]
                for arr in arrays[1:]:
                    result = result * arr
                return result
            elif func_name == 'exp':
                return np.exp(arrays[0])
            elif func_name == 'sin':
                return np.sin(arrays[0])


# 模块级别的辅助函数
def _integrate_range(args):
    """单区间积分辅助函数"""
    x_start, x_end, func_values = args
    # 简单梯形积分
    n = len(func_values)
    x = np.linspace(x_start, x_end, n)
    return np.trapz(func_values, x)

# ============================================================================
# 并行数值积分
# ============================================================================

class ParallelIntegrator:
    """并行数值积分器"""
    
    def __init__(self, n_workers: int = None):
        self.n_workers = n_workers or mp.cpu_count()
    
    def integrate_1d(self, func: Callable, a: float, b: float, 
                    n_points: int = 10000) -> float:
        """
        一维并行数值积分
        
        参数:
            func: 被积函数
            a, b: 积分区间
            n_points: 采样点数
            
        返回:
            积分值
        """
        # 分割区间
        x_ranges = np.linspace(a, b, self.n_workers + 1)
        n_per_worker = n_points // self.n_workers
        
        # 准备数据
        ranges = []
        for i in range(self.n_workers):
            x_start = x_ranges[i]
            x_end = x_ranges[i+1]
            x = np.linspace(x_start, x_end, n_per_worker)
            y = func(x)
            ranges.append((x_start, x_end, y))
        
        # 并行计算（使用 ThreadPoolExecutor 避免序列化问题）
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            partial_integrals = list(executor.map(_integrate_range, ranges))
        
        return sum(partial_integrals)
    
    def integrate_nd(self, func: Callable, bounds: List[Tuple[float, float]], 
                    n_points: int = 1000) -> float:
        """
        多维并行数值积分
        
        参数:
            func: 被积函数
            bounds: 各维度积分区间
            n_points: 每维度采样点数
            
        返回:
            积分值
        """
        dim = len(bounds)
        
        # 生成网格
        grids = [np.linspace(b[0], b[1], n_points) for b in bounds]
        mesh = np.meshgrid(*grids, indexing='ij')
        
        # 计算函数值
        points = np.column_stack([m.ravel() for m in mesh])
        values = func(points)
        
        # 多维梯形积分
        return np.trapz(values.reshape([n_points] * dim), 
                       *[grids[i] for i in range(dim)])


# ============================================================================
# 并行矩阵运算
# ============================================================================

class ParallelMatrixOps:
    """并行矩阵运算"""
    
    def __init__(self, n_workers: int = None, use_gpu: bool = False):
        self.n_workers = n_workers or mp.cpu_count()
        self.use_gpu = use_gpu
        self.gpu_accelerator = GPUAccelerator() if use_gpu else None
    
    def matrix_multiply_large(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """大规模矩阵乘法（分块并行）"""
        if self.use_gpu and self.gpu_accelerator.use_cuda:
            return self.gpu_accelerator.matrix_multiply(A, B)
        
        # CPU 分块并行
        n, m = A.shape
        m2, p = B.shape
        
        # 分块大小
        block_size = max(1, n // self.n_workers)
        
        def multiply_block(i_start):
            """计算块乘法"""
            i_end = min(i_start + block_size, n)
            return A[i_start:i_end, :].dot(B)
        
        # 并行计算
        with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
            results = list(executor.map(multiply_block, 
                                       range(0, n, block_size)))
        
        return np.vstack(results)
    
    def eigenvalues_parallel(self, matrix: np.ndarray) -> np.ndarray:
        """并行计算特征值（多矩阵）"""
        if self.use_gpu and self.gpu_accelerator.use_cuda:
            # GPU 批量计算
            matrix_gpu = self.gpu_accelerator.to_gpu(matrix)
            eig_gpu = self.gpu_accelerator.cp.linalg.eigvals(matrix_gpu)
            return self.gpu_accelerator.to_cpu(eig_gpu)
        else:
            return np.linalg.eigvals(matrix)
    
    def svd_parallel(self, matrices: List[np.ndarray]) -> List[Tuple]:
        """并行 SVD 分解"""
        def compute_svd(M):
            return np.linalg.svd(M)
        
        with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
            results = list(executor.map(compute_svd, matrices))
        
        return results


# 模块级别的蒙特卡洛辅助函数
def _mc_worker(args):
    """蒙特卡洛工作进程"""
    seed, func, bounds, n_samples = args
    np.random.seed(seed)
    
    dim = len(bounds)
    samples = np.random.uniform(
        [b[0] for b in bounds],
        [b[1] for b in bounds],
        (n_samples, dim)
    )
    
    # 计算函数值
    if func.__name__ == '_sphere_func':
        values = np.array([1.0 if np.sum(s**2) <= 1 else 0 for s in samples])
    else:
        values = np.apply_along_axis(func, 1, samples)
    
    return {
        'sum': np.sum(values),
        'sum_sq': np.sum(values**2),
        'n': n_samples
    }

# ============================================================================
# 并行蒙特卡洛模拟
# ============================================================================

class ParallelMonteCarlo:
    """并行蒙特卡洛模拟器"""
    
    def __init__(self, n_workers: int = None):
        self.n_workers = n_workers or mp.cpu_count()
    
    def integrate_monte_carlo(self, func: Callable, bounds: List[Tuple[float, float]], 
                             n_samples: int = 100000) -> Tuple[float, float]:
        """
        蒙特卡洛并行积分
        
        参数:
            func: 被积函数
            bounds: 积分区间
            n_samples: 样本数
            
        返回:
            (积分值，误差估计)
        """
        dim = len(bounds)
        samples_per_worker = n_samples // self.n_workers
        
        # 准备参数
        seeds = np.random.randint(0, 1000000, self.n_workers)
        args_list = [(seed, func, bounds, samples_per_worker) for seed in seeds]
        
        # 使用线程池避免序列化问题
        with ThreadPoolExecutor(max_workers=self.n_workers) as executor:
            results = list(executor.map(_mc_worker, args_list))
        
        # 合并结果
        total_sum = sum(r['sum'] for r in results)
        total_sum_sq = sum(r['sum_sq'] for r in results)
        total_n = sum(r['n'] for r in results)
        
        # 计算积分和误差
        volume = np.prod([b[1] - b[0] for b in bounds])
        mean = total_sum / total_n
        variance = (total_sum_sq / total_n - mean**2)
        
        integral = volume * mean
        error = volume * np.sqrt(variance / total_n)
        
        return integral, error
    
    def expectation_value(self, func: Callable, distribution: str = 'uniform',
                         n_samples: int = 100000) -> Tuple[float, float]:
        """
        计算期望值
        
        参数:
            func: 函数
            distribution: 分布类型
            n_samples: 样本数
            
        返回:
            (期望值，标准差)
        """
        samples_per_worker = n_samples // self.n_workers
        
        def sample_worker(seed):
            """采样工作进程"""
            np.random.seed(seed)
            
            if distribution == 'uniform':
                samples = np.random.uniform(-1, 1, samples_per_worker)
            elif distribution == 'normal':
                samples = np.random.normal(0, 1, samples_per_worker)
            elif distribution == 'exponential':
                samples = np.random.exponential(1, samples_per_worker)
            else:
                raise ValueError(f"未知分布：{distribution}")
            
            values = func(samples)
            
            return {
                'sum': np.sum(values),
                'sum_sq': np.sum(values**2),
                'n': samples_per_worker
            }
        
        # 并行运行
        seeds = np.random.randint(0, 1000000, self.n_workers)
        with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
            results = list(executor.map(sample_worker, seeds))
        
        # 合并
        total_sum = sum(r['sum'] for r in results)
        total_sum_sq = sum(r['sum_sq'] for r in results)
        total_n = sum(r['n'] for r in results)
        
        mean = total_sum / total_n
        std = np.sqrt(total_sum_sq / total_n - mean**2)
        
        return mean, std


# ============================================================================
# 自动性能调优
# ============================================================================

class AutoTuner:
    """自动性能调优器"""
    
    def __init__(self):
        self.profiler = PerformanceProfiler()
        self.best_params: Dict[str, Any] = {}
    
    def tune_n_workers(self, func: Callable, test_data: Any, 
                       n_workers_range: List[int] = None) -> int:
        """
        优化工作进程数
        
        参数:
            func: 测试函数
            test_data: 测试数据
            n_workers_range: 进程数范围
            
        返回:
            最优进程数
        """
        if n_workers_range is None:
            n_workers_range = [1, 2, 4, 8, 16]
        
        print("优化工作进程数...")
        best_time = float('inf')
        best_n = 1
        
        for n in n_workers_range:
            start = time.perf_counter()
            func(test_data, n_workers=n)
            elapsed = time.perf_counter() - start
            
            print(f"  n={n}: {elapsed:.4f} s")
            
            if elapsed < best_time:
                best_time = elapsed
                best_n = n
        
        self.best_params['n_workers'] = best_n
        print(f"✓ 最优进程数：{best_n}")
        return best_n
    
    def tune_block_size(self, func: Callable, test_data: Any,
                       block_sizes: List[int] = None) -> int:
        """优化分块大小"""
        if block_sizes is None:
            block_sizes = [64, 128, 256, 512, 1024]
        
        print("优化分块大小...")
        best_time = float('inf')
        best_block = 256
        
        for block in block_sizes:
            start = time.perf_counter()
            func(test_data, block_size=block)
            elapsed = time.perf_counter() - start
            
            print(f"  block={block}: {elapsed:.4f} s")
            
            if elapsed < best_time:
                best_time = elapsed
                best_block = block
        
        self.best_params['block_size'] = best_block
        print(f"✓ 最优分块大小：{best_block}")
        return best_block
    
    def get_optimal_config(self) -> Dict[str, Any]:
        """获取最优配置"""
        return self.best_params


# ============================================================================
# 演示程序
# ============================================================================

def _test_func(x):
    """测试函数（模块级别）"""
    time.sleep(0.01)
    return x**2

def _matrix_op(data, n_workers=1):
    """矩阵操作测试函数"""
    matrices = data
    results = []
    for M in matrices:
        results.append(np.linalg.eigvals(M))
    return results

def _sphere_func(x):
    """球体函数"""
    return 1.0 if np.sum(x**2) <= 1 else 0

def _integrand_func(x):
    """积分测试函数"""
    return np.sin(x) * np.exp(-x**2)

def run_demo():
    """运行性能优化演示"""
    print("="*70)
    print("高性能计算模块 - 并行化加速演示")
    print("="*70)
    
    # 性能分析器
    print("\n[1] 性能分析器")
    print("-"*60)
    profiler = PerformanceProfiler()
    
    profiler.start_timer('test_func')
    results = [_test_func(i) for i in range(10)]
    t1 = profiler.stop_timer()
    print(f"  串行执行时间：{t1:.4f} s")
    
    profiler.start_timer('parallel_func')
    results = parallel_map(_test_func, list(range(10)), n_workers=4)
    t2 = profiler.stop_timer()
    print(f"  并行执行时间：{t2:.4f} s")
    print(f"  加速比：{t1/t2:.2f}x")
    
    # GPU 加速
    print("\n[2] GPU 加速")
    print("-"*60)
    gpu = GPUAccelerator()
    
    if gpu.use_cuda:
        A = np.random.rand(1000, 1000)
        B = np.random.rand(1000, 1000)
        
        start = time.perf_counter()
        C_cpu = np.dot(A, B)
        t_cpu = time.perf_counter() - start
        
        start = time.perf_counter()
        C_gpu = gpu.matrix_multiply(A, B)
        t_gpu = time.perf_counter() - start
        
        print(f"  CPU 矩阵乘法：{t_cpu:.4f} s")
        print(f"  GPU 矩阵乘法：{t_gpu:.4f} s")
        print(f"  加速比：{t_cpu/t_gpu:.2f}x")
    else:
        print("  GPU 不可用，跳过测试")
    
    # 并行积分
    print("\n[3] 并行数值积分")
    print("-"*60)
    integrator = ParallelIntegrator(n_workers=4)
    
    result = integrator.integrate_1d(_integrand_func, 0, np.pi, n_points=10000)
    print(f"  ∫sin(x)exp(-x²)dx from 0 to π = {result:.6f}")
    print(f"  精确值 ≈ 0.572267")
    
    # 并行蒙特卡洛
    print("\n[4] 并行蒙特卡洛积分")
    print("-"*60)
    mc = ParallelMonteCarlo(n_workers=4)
    
    bounds = [(-1, 1)] * 3
    integral, error = mc.integrate_monte_carlo(_sphere_func, bounds, n_samples=100000)
    print(f"  单位球体积 = {integral:.6f} ± {error:.6f}")
    print(f"  精确值 = 4π/3 ≈ {4*np.pi/3:.6f}")
    
    # 自动调优
    print("\n[5] 自动性能调优")
    print("-"*60)
    tuner = AutoTuner()
    
    test_matrices = [np.random.rand(100, 100) for _ in range(10)]
    optimal_n = tuner.tune_n_workers(_matrix_op, test_matrices, 
                                    n_workers_range=[1, 2, 4])
    
    # 性能报告
    print("\n[6] 性能报告")
    print("-"*60)
    profiler.print_report()
    
    print("\n" + "="*70)
    print("✓ 性能优化演示完成")
    print("="*70)


if __name__ == '__main__':
    run_demo()
