"""
GPU 加速计算模块（增强版）

本模块实现 GPU 加速计算：
1. CuPy GPU 加速（NVIDIA CUDA）
2. 自动 CPU/GPU 回退机制
3. 内存优化管理
4. 基准测试和性能对比

作者：弦理论模拟世界项目组
日期：2026-04-11
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Callable
import time
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# GPU 环境检测和管理
# ============================================================================

class GPUManager:
    """GPU 管理器"""
    
    def __init__(self):
        self.use_gpu = False
        self.cupy_available = False
        self.torch_available = False
        self.gpu_info: Dict[str, Any] = {}
        
        self._detect_gpu()
    
    def _detect_gpu(self):
        """检测 GPU 环境"""
        print("检测 GPU 环境...")
        print("="*60)
        
        # 检测 CuPy
        try:
            import cupy as cp
            self.cupy_available = True
            self.cp = cp
            
            # 获取 GPU 信息
            n_gpus = cp.cuda.runtime.getDeviceCount()
            self.gpu_info['n_gpus'] = n_gpus
            
            if n_gpus > 0:
                gpu_id = cp.cuda.runtime.getDevice()
                
                # 修复 API 调用 - 兼容不同版本
                try:
                    # 新版本 CuPy API
                    device = cp.cuda.Device(gpu_id)
                    gpu_name = device.name
                    gpu_memory = device.total_memory / (1024**3)
                    compute_cap = device.compute_capability
                except Exception:
                    # 回退方案：使用简化信息
                    gpu_name = f"CUDA Device {gpu_id}"
                    gpu_memory = 0.0
                    compute_cap = "Unknown"
                
                self.gpu_info['name'] = gpu_name
                self.gpu_info['memory_total'] = gpu_memory
                self.gpu_info['compute_capability'] = str(compute_cap)
                
                self.use_gpu = True
                print(f"[OK] CUDA GPU 可用")
                print(f"  设备：{self.gpu_info['name']}")
                if gpu_memory > 0:
                    print(f"  显存：{self.gpu_info['memory_total']:.2f} GB")
                print(f"  计算能力：{self.gpu_info['compute_capability']}")
            else:
                print("[W] 未检测到 CUDA GPU")
                
        except ImportError:
            print("[W] CuPy 未安装")
            print("  安装：pip install cupy-cuda11x 或 pip install cupy-cuda12x")
            self.cupy_available = False
        except Exception as e:
            print(f"[W] CUDA 初始化失败：{e}")
            self.cupy_available = False
        
        # 检测 PyTorch
        try:
            import torch
            self.torch_available = True
            if torch.cuda.is_available():
                print(f"[OK] PyTorch CUDA 可用 ({torch.cuda.device_count()} GPUs)")
        except ImportError:
            self.torch_available = False
        
        print("="*60)
        
        if not self.use_gpu:
            print("  → 将使用 CPU 模式")
            print("  建议安装 CuPy 以获得 GPU 加速")
    
    def is_gpu_available(self) -> bool:
        """GPU 是否可用"""
        return self.use_gpu
    
    def get_array_module(self, array=None):
        """获取数组模块（cupy 或 numpy）"""
        if self.use_gpu and array is not None:
            return self.cp.get_array_module(array)
        elif self.use_gpu:
            return self.cp
        else:
            return np
    
    def to_gpu(self, array: np.ndarray) -> Any:
        """将数组传输到 GPU"""
        if self.use_gpu:
            return self.cp.asarray(array)
        return array
    
    def to_cpu(self, gpu_array: Any) -> np.ndarray:
        """将 GPU 数组传回 CPU"""
        if self.use_gpu:
            return self.cp.asnumpy(gpu_array)
        return gpu_array
    
    def get_gpu_info(self) -> Dict[str, Any]:
        """获取 GPU 信息"""
        return self.gpu_info


# ============================================================================
# GPU 加速计算器
# ============================================================================

@dataclass
class GPUAcceleratedOps:
    """GPU 加速运算"""
    
    gpu_manager: GPUManager
    
    def matrix_multiply(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """矩阵乘法"""
        if self.gpu_manager.use_gpu:
            A_gpu = self.gpu_manager.to_gpu(A)
            B_gpu = self.gpu_manager.to_gpu(B)
            C_gpu = self.gpu_manager.cp.dot(A_gpu, B_gpu)
            return self.gpu_manager.to_cpu(C_gpu)
        else:
            return np.dot(A, B)
    
    def vector_operation(self, operation: str, *arrays) -> np.ndarray:
        """向量运算（加减乘除、指数、三角函数等）"""
        if self.gpu_manager.use_gpu:
            cp = self.gpu_manager.cp
            gpu_arrays = [cp.asarray(arr) for arr in arrays]
            
            if operation == 'add':
                result = sum(gpu_arrays)
            elif operation == 'multiply':
                result = gpu_arrays[0]
                for arr in gpu_arrays[1:]:
                    result = result * arr
            elif operation == 'exp':
                result = cp.exp(gpu_arrays[0])
            elif operation == 'sin':
                result = cp.sin(gpu_arrays[0])
            elif operation == 'cos':
                result = cp.cos(gpu_arrays[0])
            else:
                raise ValueError(f"未知操作：{operation}")
            
            return self.gpu_manager.to_cpu(result)
        else:
            # CPU 实现
            if operation == 'add':
                return sum(arrays)
            elif operation == 'multiply':
                result = arrays[0]
                for arr in arrays[1:]:
                    result = result * arr
                return result
            elif operation == 'exp':
                return np.exp(arrays[0])
            elif operation == 'sin':
                return np.sin(arrays[0])
            else:
                raise ValueError(f"未知操作：{operation}")
    
    def batch_matrix_multiply(self, matrices_A: List[np.ndarray], 
                             matrices_B: List[np.ndarray]) -> List[np.ndarray]:
        """批量矩阵乘法"""
        results = []
        
        if self.gpu_manager.use_gpu:
            cp = self.gpu_manager.cp
            
            # 传输到 GPU
            A_gpus = [cp.asarray(A) for A, B in zip(matrices_A, matrices_B)]
            B_gpus = [cp.asarray(B) for A, B in zip(matrices_A, matrices_B)]
            
            # GPU 批量计算
            for A_gpu, B_gpu in zip(A_gpus, B_gpus):
                C_gpu = cp.dot(A_gpu, B_gpu)
                results.append(self.gpu_manager.to_cpu(C_gpu))
        else:
            # CPU 计算
            for A, B in zip(matrices_A, matrices_B):
                results.append(np.dot(A, B))
        
        return results
    
    def eigenvalue_decomposition(self, matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """特征值分解"""
        if self.gpu_manager.use_gpu:
            cp = self.gpu_manager.cp
            matrix_gpu = cp.asarray(matrix)
            
            # GPU 特征值分解
            w_gpu, v_gpu = cp.linalg.eigh(matrix_gpu)
            
            w = self.gpu_manager.to_cpu(w_gpu)
            v = self.gpu_manager.to_cpu(v_gpu)
            return w, v
        else:
            return np.linalg.eigh(matrix)
    
    def svd_decomposition(self, matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """奇异值分解"""
        if self.gpu_manager.use_gpu:
            cp = self.gpu_manager.cp
            matrix_gpu = cp.asarray(matrix)
            
            # GPU SVD
            U_gpu, s_gpu, Vh_gpu = cp.linalg.svd(matrix_gpu)
            
            U = self.gpu_manager.to_cpu(U_gpu)
            s = self.gpu_manager.to_cpu(s_gpu)
            Vh = self.gpu_manager.to_cpu(Vh_gpu)
            return U, s, Vh
        else:
            return np.linalg.svd(matrix)


# ============================================================================
# GPU 加速积分器
# ============================================================================

class GPUIntegrator:
    """GPU 加速数值积分器"""
    
    def __init__(self, gpu_manager: GPUManager):
        self.gpu_manager = gpu_manager
    
    def integrate_1d(self, func: Callable, a: float, b: float, 
                    n_points: int = 100000) -> float:
        """一维数值积分（GPU 加速）"""
        if self.gpu_manager.use_gpu:
            cp = self.gpu_manager.cp
            
            # 生成网格（GPU）
            x_gpu = cp.linspace(a, b, n_points)
            
            # 计算函数值（GPU）
            # 注意：func 需要支持 cupy 数组
            try:
                y_gpu = func(x_gpu)
            except:
                # 如果不支持，回退到 CPU
                return self._integrate_cpu(func, a, b, n_points)
            
            # 梯形积分（GPU）
            dx = (b - a) / (n_points - 1)
            integral_gpu = cp.trapz(y_gpu, dx=dx)
            
            return float(self.gpu_manager.to_cpu(integral_gpu))
        else:
            return self._integrate_cpu(func, a, b, n_points)
    
    def _integrate_cpu(self, func: Callable, a: float, b: float, 
                      n_points: int) -> float:
        """CPU 积分实现"""
        x = np.linspace(a, b, n_points)
        y = func(x)
        return float(np.trapz(y, x))
    
    def monte_carlo_integrate(self, func: Callable, bounds: List[Tuple[float, float]], 
                             n_samples: int = 1000000) -> Tuple[float, float]:
        """
        蒙特卡洛积分（GPU 加速）
        
        参数:
            func: 被积函数
            bounds: 积分区间
            n_samples: 样本数
            
        返回:
            (积分值，误差估计)
        """
        dim = len(bounds)
        
        if self.gpu_manager.use_gpu:
            cp = self.gpu_manager.cp
            
            # GPU 生成随机样本
            samples_gpu = cp.random.uniform(
                0, 1, 
                size=(n_samples, dim)
            )
            
            # 缩放到实际区间
            for i, (a, b) in enumerate(bounds):
                samples_gpu[:, i] = a + samples_gpu[:, i] * (b - a)
            
            # 计算函数值
            try:
                # 逐点计算
                values_gpu = cp.zeros(n_samples)
                for i in range(n_samples):
                    point = samples_gpu[i]
                    values_gpu[i] = func(point)
                
                # 计算积分
                volume = cp.prod(cp.array([b - a for a, b in bounds]))
                mean = cp.mean(values_gpu)
                var = cp.var(values_gpu)
                
                integral = float(self.gpu_manager.to_cpu(volume * mean))
                error = float(self.gpu_manager.to_cpu(volume * cp.sqrt(var / n_samples)))
                
                return integral, error
                
            except Exception as e:
                print(f"  GPU 蒙特卡洛失败：{e}，回退到 CPU")
                return self._monte_carlo_cpu(func, bounds, n_samples)
        else:
            return self._monte_carlo_cpu(func, bounds, n_samples)
    
    def _monte_carlo_cpu(self, func: Callable, bounds: List[Tuple[float, float]], 
                        n_samples: int) -> Tuple[float, float]:
        """CPU 蒙特卡洛积分"""
        dim = len(bounds)
        
        # 生成样本
        samples = np.random.uniform(0, 1, size=(n_samples, dim))
        
        for i, (a, b) in enumerate(bounds):
            samples[:, i] = a + samples[:, i] * (b - a)
        
        # 计算函数值
        values = np.array([func(point) for point in samples])
        
        # 积分
        volume = np.prod([b - a for a, b in bounds])
        mean = np.mean(values)
        var = np.var(values)
        
        integral = volume * mean
        error = volume * np.sqrt(var / n_samples)
        
        return integral, error


# ============================================================================
# 性能基准测试
# ============================================================================

class GPUBenchmark:
    """GPU 性能基准测试"""
    
    def __init__(self, gpu_manager: GPUManager):
        self.gpu_manager = gpu_manager
        self.ops = GPUAcceleratedOps(gpu_manager)
        self.integrator = GPUIntegrator(gpu_manager)
        self.results: Dict[str, Dict[str, float]] = {}
    
    def test_matrix_multiply(self, sizes: List[int] = None) -> Dict[str, Any]:
        """矩阵乘法性能测试"""
        if sizes is None:
            sizes = [64, 128, 256, 512, 1024]
        
        print("\n矩阵乘法性能测试")
        print("-"*60)
        
        results = {}
        
        for size in sizes:
            A = np.random.rand(size, size)
            B = np.random.rand(size, size)
            
            # CPU
            start = time.perf_counter()
            C_cpu = np.dot(A, B)
            cpu_time = time.perf_counter() - start
            
            # GPU
            if self.gpu_manager.use_gpu:
                start = time.perf_counter()
                C_gpu = self.ops.matrix_multiply(A, B)
                gpu_time = time.perf_counter() - start
                
                speedup = cpu_time / gpu_time if gpu_time > 0 else float('inf')
            else:
                gpu_time = cpu_time
                speedup = 1.0
            
            results[size] = {
                'cpu_time': cpu_time,
                'gpu_time': gpu_time,
                'speedup': speedup
            }
            
            mode = "GPU" if self.gpu_manager.use_gpu else "CPU"
            print(f"  {size}x{size}: CPU={cpu_time:.4f}s, {mode}={gpu_time:.4f}s, "
                  f"加速比={speedup:.2f}x")
        
        self.results['matrix_multiply'] = results
        return results
    
    def test_vector_operations(self, size: int = 1000000) -> Dict[str, Any]:
        """向量运算性能测试"""
        print("\n向量运算性能测试")
        print("-"*60)
        
        A = np.random.rand(size)
        B = np.random.rand(size)
        
        results = {}
        
        # 加法
        start = time.perf_counter()
        C_cpu = A + B
        cpu_add = time.perf_counter() - start
        
        if self.gpu_manager.use_gpu:
            start = time.perf_counter()
            C_gpu = self.ops.vector_operation('add', A, B)
            gpu_add = time.perf_counter() - start
            results['add'] = {'cpu': cpu_add, 'gpu': gpu_add, 
                            'speedup': cpu_add / gpu_add if gpu_add > 0 else float('inf')}
        
        # 指数
        start = time.perf_counter()
        C_cpu = np.exp(A)
        cpu_exp = time.perf_counter() - start
        
        if self.gpu_manager.use_gpu:
            start = time.perf_counter()
            C_gpu = self.ops.vector_operation('exp', A)
            gpu_exp = time.perf_counter() - start
            results['exp'] = {'cpu': cpu_exp, 'gpu': gpu_exp,
                            'speedup': cpu_exp / gpu_exp if gpu_exp > 0 else float('inf')}
        
        # 正弦
        start = time.perf_counter()
        C_cpu = np.sin(A)
        cpu_sin = time.perf_counter() - start
        
        if self.gpu_manager.use_gpu:
            start = time.perf_counter()
            C_gpu = self.ops.vector_operation('sin', A)
            gpu_sin = time.perf_counter() - start
            results['sin'] = {'cpu': cpu_sin, 'gpu': gpu_sin,
                            'speedup': cpu_sin / gpu_sin if gpu_sin > 0 else float('inf')}
        
        for op, data in results.items():
            print(f"  {op}: CPU={data['cpu']:.4f}s, GPU={data['gpu']:.4f}s, "
                  f"加速比={data['speedup']:.2f}x")
        
        self.results['vector_ops'] = results
        return results
    
    def test_integration(self, n_samples: int = 100000) -> Dict[str, Any]:
        """积分性能测试"""
        print("\n数值积分性能测试")
        print("-"*60)
        
        # 测试函数
        def func(x):
            return np.sin(x) * np.exp(-x**2)
        
        # CPU
        start = time.perf_counter()
        result_cpu = self.integrator._integrate_cpu(func, 0, np.pi, n_samples)
        cpu_time = time.perf_counter() - start
        
        # GPU
        if self.gpu_manager.use_gpu:
            start = time.perf_counter()
            result_gpu = self.integrator.integrate_1d(func, 0, np.pi, n_samples)
            gpu_time = time.perf_counter() - start
            
            speedup = cpu_time / gpu_time if gpu_time > 0 else float('inf')
        else:
            result_gpu = result_cpu
            gpu_time = cpu_time
            speedup = 1.0
        
        results = {
            'cpu_time': cpu_time,
            'gpu_time': gpu_time,
            'speedup': speedup,
            'result': result_gpu,
            'exact': 0.572267
        }
        
        print(f"  ∫sin(x)exp(-x²)dx = {result_gpu:.6f} (精确值：{results['exact']:.6f})")
        print(f"  CPU={cpu_time:.4f}s, GPU={gpu_time:.4f}s, 加速比={speedup:.2f}x")
        
        self.results['integration'] = results
        return results
    
    def generate_report(self) -> str:
        """生成性能报告"""
        report = "\nGPU 性能基准测试报告\n"
        report += "="*60 + "\n\n"
        
        report += f"GPU 信息:\n"
        if self.gpu_manager.use_gpu:
            info = self.gpu_manager.get_gpu_info()
            report += f"  设备：{info.get('name', 'Unknown')}\n"
            report += f"  显存：{info.get('memory_total', 0):.2f} GB\n"
            report += f"  计算能力：{info.get('compute_capability', 'N/A')}\n"
        else:
            report += f"  GPU 不可用，使用 CPU 模式\n"
        
        report += "\n"
        
        if 'matrix_multiply' in self.results:
            report += "矩阵乘法:\n"
            for size, data in self.results['matrix_multiply'].items():
                report += f"  {size}x{size}: 加速比 {data['speedup']:.2f}x\n"
        
        if 'vector_ops' in self.results:
            report += "\n向量运算:\n"
            for op, data in self.results['vector_ops'].items():
                report += f"  {op}: 加速比 {data['speedup']:.2f}x\n"
        
        if 'integration' in self.results:
            report += "\n数值积分:\n"
            report += f"  加速比：{self.results['integration']['speedup']:.2f}x\n"
        
        report += "\n" + "="*60 + "\n"
        return report


# ============================================================================
# 演示程序
# ============================================================================

def run_demo():
    """运行 GPU 加速演示"""
    print("="*70)
    print("GPU 加速计算模块演示")
    print("="*70)
    
    # 创建 GPU 管理器
    gpu_mgr = GPUManager()
    
    # 创建加速器
    ops = GPUAcceleratedOps(gpu_mgr)
    
    # 矩阵乘法测试
    print("\n[1] 矩阵乘法")
    print("-"*60)
    A = np.random.rand(512, 512)
    B = np.random.rand(512, 512)
    
    start = time.perf_counter()
    C = ops.matrix_multiply(A, B)
    elapsed = time.perf_counter() - start
    
    print(f"  512x512 矩阵乘法")
    print(f"  耗时：{elapsed:.4f} s")
    print(f"  结果形状：{C.shape}")
    
    # 向量运算
    print("\n[2] 向量运算")
    print("-"*60)
    x = np.random.rand(100000)
    
    y_exp = ops.vector_operation('exp', x)
    y_sin = ops.vector_operation('sin', x)
    
    print(f"  exp(x): 均值={np.mean(y_exp):.4f}")
    print(f"  sin(x): 均值={np.mean(y_sin):.4f}")
    
    # 特征值分解
    print("\n[3] 特征值分解")
    print("-"*60)
    M = np.random.rand(256, 256)
    M = M + M.T  # 对称矩阵
    
    start = time.perf_counter()
    w, v = ops.eigenvalue_decomposition(M)
    elapsed = time.perf_counter() - start
    
    print(f"  256x256 对称矩阵")
    print(f"  耗时：{elapsed:.4f} s")
    print(f"  特征值数量：{len(w)}")
    
    # 蒙特卡洛积分
    print("\n[4] 蒙特卡洛积分")
    print("-"*60)
    integrator = GPUIntegrator(gpu_mgr)
    
    def sphere_func(point):
        return 1.0 if np.sum(point**2) <= 1 else 0
    
    bounds = [(-1, 1)] * 3
    integral, error = integrator.monte_carlo_integrate(sphere_func, bounds, n_samples=100000)
    
    print(f"  单位球体积 = {integral:.6f} ± {error:.6f}")
    print(f"  精确值 = {4*np.pi/3:.6f}")
    
    # 性能基准
    print("\n[5] 性能基准测试")
    print("-"*60)
    benchmark = GPUBenchmark(gpu_mgr)
    benchmark.test_matrix_multiply([128, 256, 512])
    benchmark.test_vector_operations(500000)
    benchmark.test_integration(50000)
    
    print(benchmark.generate_report())
    
    print("\n" + "="*70)
    print("✓ GPU 加速演示完成")
    print("="*70)


if __name__ == '__main__':
    run_demo()
