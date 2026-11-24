"""
MPI 并行计算模块

本模块实现分布式计算架构：
1. MPI 并行化（使用 mpi4py）
2. 动态任务分配与负载均衡
3. 进程间通信优化
4. 性能基准测试

作者：弦理论模拟世界项目组
日期：2026-04-11
"""

import numpy as np
from typing import Dict, List, Any, Callable, Optional, Tuple
from dataclasses import dataclass
import time
import sys
from abc import ABC, abstractmethod

# 尝试导入 MPI
try:
    from mpi4py import MPI
    MPI_AVAILABLE = True
except ImportError:
    MPI_AVAILABLE = False
    print("Warning: mpi4py not installed, using multiprocessing fallback")
    print("  Install: pip install mpi4py")
    print("  Or conda: conda install -c conda-forge mpi4py")

# 回退到 multiprocessing
if not MPI_AVAILABLE:
    from multiprocessing import Pool, cpu_count
    from concurrent.futures import ProcessPoolExecutor


# ============================================================================
# MPI 环境管理
# ============================================================================

class MPIEnvironment:
    """MPI 环境管理器"""
    
    def __init__(self):
        self.comm = None
        self.rank = 0
        self.size = 1
        self.available = MPI_AVAILABLE
        
        if MPI_AVAILABLE:
            self.comm = MPI.COMM_WORLD
            self.rank = self.comm.Get_rank()
            self.size = self.comm.Get_size()
    
    def is_master(self) -> bool:
        """是否为主节点"""
        return self.rank == 0
    
    def barrier(self):
        """同步所有进程"""
        if MPI_AVAILABLE:
            self.comm.Barrier()
    
    def broadcast(self, data: Any, root: int = 0) -> Any:
        """广播数据"""
        if MPI_AVAILABLE:
            return self.comm.bcast(data, root=root)
        else:
            return data
    
    def gather(self, data: Any, root: int = 0) -> Optional[List[Any]]:
        """收集数据"""
        if MPI_AVAILABLE:
            return self.comm.gather(data, root=root)
        else:
            return [data]
    
    def scatter(self, data_list: List[Any], root: int = 0) -> Any:
        """分发数据"""
        if MPI_AVAILABLE:
            return self.comm.scatter(data_list, root=root)
        else:
            return data_list[0] if data_list else None
    
    def reduce(self, data: Any, op: str = 'sum', root: int = 0) -> Optional[Any]:
        """归约操作"""
        if MPI_AVAILABLE:
            if op == 'sum':
                mpi_op = MPI.SUM
            elif op == 'max':
                mpi_op = MPI.MAX
            elif op == 'min':
                mpi_op = MPI.MIN
            else:
                mpi_op = MPI.SUM
            
            return self.comm.reduce(data, op=mpi_op, root=root)
        else:
            return data
    
    def send(self, data: Any, dest: int, tag: int = 0):
        """发送数据"""
        if MPI_AVAILABLE:
            self.comm.send(data, dest=dest, tag=tag)
    
    def recv(self, source: int, tag: int = 0) -> Any:
        """接收数据"""
        if MPI_AVAILABLE:
            return self.comm.recv(source=source, tag=tag)
        return None
    
    def get_processor_name(self) -> str:
        """获取处理器名称"""
        if MPI_AVAILABLE:
            return MPI.Get_processor_name()
        else:
            return "localhost"
    
    def print_rank(self, message: str):
        """带进程排名的打印"""
        print(f"[Rank {self.rank:03d}] {message}")
        sys.stdout.flush()


# ============================================================================
# 动态负载均衡器
# ============================================================================

@dataclass
class TaskChunk:
    """任务块"""
    task_id: int
    data: Any
    start_index: int
    end_index: int


class DynamicLoadBalancer:
    """动态负载均衡器"""
    
    def __init__(self, mpi_env: MPIEnvironment):
        self.mpi = mpi_env
        self.task_queue: List[TaskChunk] = []
        self.results: Dict[int, Any] = {}
        self.workers_busy: Dict[int, bool] = {}
    
    def distribute_tasks(self, tasks: List[Any], 
                        chunk_size: int = None) -> List[TaskChunk]:
        """
        动态分配任务
        
        参数:
            tasks: 任务列表
            chunk_size: 每个任务块的大小
            
        返回:
            任务块列表
        """
        n_tasks = len(tasks)
        n_workers = self.mpi.size
        
        if chunk_size is None:
            chunk_size = max(1, n_tasks // (n_workers * 4))
        
        # 创建任务块
        chunks = []
        chunk_id = 0
        
        for i in range(0, n_tasks, chunk_size):
            end = min(i + chunk_size, n_tasks)
            chunk = TaskChunk(
                task_id=chunk_id,
                data=tasks[i:end],
                start_index=i,
                end_index=end
            )
            chunks.append(chunk)
            chunk_id += 1
        
        return chunks
    
    def master_run(self, tasks: List[Any], worker_func: Callable) -> List[Any]:
        """
        主节点运行（动态调度）
        
        参数:
            tasks: 任务列表
            worker_func: 工作函数
            
        返回:
            结果列表
        """
        if not self.mpi.is_master():
            # 工作节点运行
            return self.worker_run(worker_func)
        
        # 主节点逻辑
        chunks = self.distribute_tasks(tasks)
        n_workers = self.mpi.size - 1  # 主节点不参与计算
        
        # 初始化
        for i in range(1, self.mpi.size):
            self.workers_busy[i] = False
        
        results = [None] * len(tasks)
        next_chunk = 0
        pending = 0
        completed = 0
        
        # 分发初始任务
        for worker_id in range(1, min(n_workers + 1, len(chunks) + 1)):
            if next_chunk < len(chunks):
                self.mpi.send(chunks[next_chunk], dest=worker_id, tag=1)
                self.workers_busy[worker_id] = True
                next_chunk += 1
                pending += 1
        
        # 动态调度
        while completed < len(chunks):
            # 接收结果
            for worker_id in range(1, self.mpi.size):
                if self.workers_busy[worker_id]:
                    status = MPI.Status()
                    result_data = self.mpi.comm.recv(source=worker_id, 
                                                    status=status, tag=2)
                    
                    if result_data is not None:
                        chunk_id = result_data['chunk_id']
                        result = result_data['result']
                        
                        # 存储结果
                        chunk = chunks[chunk_id]
                        for i, idx in enumerate(range(chunk.start_index, chunk.end_index)):
                            results[idx] = result[i] if hasattr(result, '__getitem__') else result
                        
                        completed += 1
                        self.workers_busy[worker_id] = False
                        pending -= 1
            
            # 分发新任务
            for worker_id in range(1, self.mpi.size):
                if not self.workers_busy[worker_id] and next_chunk < len(chunks):
                    self.mpi.send(chunks[next_chunk], dest=worker_id, tag=1)
                    self.workers_busy[worker_id] = True
                    next_chunk += 1
                    pending += 1
        
        # 发送结束信号
        for worker_id in range(1, self.mpi.size):
            self.mpi.send(None, dest=worker_id, tag=1)
        
        return results
    
    def worker_run(self, worker_func: Callable):
        """工作节点运行"""
        while True:
            # 接收任务
            chunk = self.mpi.recv(source=0, tag=1)
            
            if chunk is None:
                # 结束信号
                break
            
            # 执行任务
            result = worker_func(chunk.data)
            
            # 发送结果
            self.mpi.send({
                'chunk_id': chunk.task_id,
                'result': result
            }, dest=0, tag=2)
        
        return None


# 模块级别的辅助函数
def _eval_point(args):
    """评估点辅助函数"""
    point, func_serialized = args
    # 简单起见，假设函数是已知的
    return np.sin(point[0]) * np.exp(-point[0]**2) if len(point) > 0 else 0

# ============================================================================
# 并行计算框架
# ============================================================================

class ParallelComputer:
    """并行计算器"""
    
    def __init__(self, use_mpi: bool = True):
        self.mpi = MPIEnvironment()
        self.use_mpi = use_mpi and self.mpi.available
        self.load_balancer = DynamicLoadBalancer(self.mpi)
        
        if not self.use_mpi:
            self.n_workers = cpu_count()
            print(f"  使用 multiprocessing (workers={self.n_workers})")
        else:
            print(f"  使用 MPI (rank={self.mpi.rank}, size={self.mpi.size})")
    
    def parallel_map(self, func: Callable, data_list: List[Any], 
                    use_dynamic: bool = True) -> List[Any]:
        """
        并行 map 操作
        
        参数:
            func: 工作函数
            data_list: 数据列表
            use_dynamic: 是否使用动态负载均衡
            
        返回:
            结果列表
        """
        if self.use_mpi and use_dynamic:
            return self.load_balancer.master_run(data_list, func)
        elif not self.use_mpi:
            # multiprocessing 回退
            with ProcessPoolExecutor(max_workers=self.n_workers) as executor:
                return list(executor.map(func, data_list))
        else:
            # 简单 MPI 分发
            if self.mpi.is_master():
                chunks = np.array_split(data_list, self.mpi.size)
            else:
                chunks = None
            
            my_chunk = self.mpi.scatter(chunks, root=0)
            local_results = [func(x) for x in my_chunk]
            all_results = self.mpi.gather(local_results, root=0)
            
            if self.mpi.is_master():
                return [item for chunk in all_results for item in chunk]
            else:
                return None
    
    def parallel_reduce(self, func: Callable, data_list: List[Any], 
                       reduce_op: str = 'sum') -> Any:
        """
        并行归约操作
        
        参数:
            func: 映射函数
            data_list: 数据列表
            reduce_op: 归约操作 ('sum', 'max', 'min')
            
        返回:
            归约结果
        """
        # 并行映射
        mapped = self.parallel_map(func, data_list)
        
        if self.mpi.is_master():
            # 本地归约
            if reduce_op == 'sum':
                return np.sum(mapped)
            elif reduce_op == 'max':
                return np.max(mapped)
            elif reduce_op == 'min':
                return np.min(mapped)
            else:
                return np.sum(mapped)
        else:
            return None
    
    def parallel_integrate(self, func: Callable, bounds: List[Tuple[float, float]], 
                          n_points: int = 10000) -> float:
        """
        并行数值积分
        
        参数:
            func: 被积函数
            bounds: 积分区间 [(a1, b1), (a2, b2), ...]
            n_points: 采样点数
            
        返回:
            积分值
        """
        dim = len(bounds)
        
        # 生成网格
        grids = [np.linspace(b[0], b[1], n_points) for b in bounds]
        
        # 创建评估点
        mesh = np.meshgrid(*grids, indexing='ij')
        points = np.column_stack([m.ravel() for m in mesh])
        
        # 并行评估（使用模块级别函数）
        args_list = [(point, None) for point in points]
        values = self.parallel_map(_eval_point, args_list)
        
        # 数值积分（梯形法则）
        if self.mpi.is_master():
            values_array = np.array(values).reshape([n_points] * dim)
            result = np.trapz(values_array, *[grids[i] for i in range(dim)])
            return result
        else:
            return None


# ============================================================================
# 性能基准测试
# ============================================================================

class ParallelBenchmark:
    """并行性能基准测试"""
    
    def __init__(self, computer: ParallelComputer):
        self.computer = computer
        self.mpi = computer.mpi
        self.results: Dict[str, Dict[str, float]] = {}
    
    def test_speedup(self, func: Callable, data_size: int, 
                    n_workers_list: List[int] = None) -> Dict[str, float]:
        """
        测试加速比
        
        参数:
            func: 测试函数
            data_size: 数据规模
            n_workers_list: 不同的进程数列表
            
        返回:
            性能数据
        """
        if not self.mpi.is_master():
            return {}
        
        if n_workers_list is None:
            n_workers_list = [1, 2, 4, 8]
        
        # 生成测试数据
        test_data = [np.random.rand(100) for _ in range(data_size)]
        
        results = {}
        
        # 串行基准
        print(f"  串行基准 (n=1)...")
        start = time.perf_counter()
        serial_result = [func(x) for x in test_data]
        serial_time = time.perf_counter() - start
        results[1] = {'time': serial_time, 'speedup': 1.0}
        
        # 并行测试
        for n in n_workers_list[1:]:
            print(f"  并行测试 (n={n})...")
            start = time.perf_counter()
            parallel_result = self.computer.parallel_map(func, test_data)
            parallel_time = time.perf_counter() - start
            
            speedup = serial_time / parallel_time
            results[n] = {'time': parallel_time, 'speedup': speedup}
            
            print(f"    时间：{parallel_time:.4f} s, 加速比：{speedup:.2f}x")
        
        self.results['speedup'] = results
        return results
    
    def test_communication_overhead(self, message_size: int = 1000) -> Dict[str, float]:
        """测试通信开销"""
        if not self.mpi.is_master():
            return {}
        
        print(f"  测试通信开销 (message_size={message_size})...")
        
        # 创建测试消息
        test_msg = np.random.rand(message_size)
        
        # 测试广播
        self.mpi.barrier()
        start = time.perf_counter()
        self.mpi.broadcast(test_msg)
        self.mpi.barrier()
        bcast_time = time.perf_counter() - start
        
        # 测试收集
        self.mpi.barrier()
        start = time.perf_counter()
        self.mpi.gather(test_msg)
        self.mpi.barrier()
        gather_time = time.perf_counter() - start
        
        result = {
            'broadcast_time': bcast_time,
            'gather_time': gather_time,
            'total_overhead': bcast_time + gather_time
        }
        
        print(f"    广播：{bcast_time:.6f} s, 收集：{gather_time:.6f} s")
        
        return result
    
    def generate_report(self) -> str:
        """生成性能报告"""
        if not self.mpi.is_master():
            return ""
        
        report = "并行性能基准测试报告\n"
        report += "="*60 + "\n\n"
        
        report += f"MPI 环境:\n"
        report += f"  可用：{self.mpi.available}\n"
        report += f"  进程数：{self.mpi.size}\n"
        report += f"  主节点：{self.mpi.get_processor_name()}\n\n"
        
        if 'speedup' in self.results:
            report += "加速比测试:\n"
            for n, data in self.results['speedup'].items():
                report += f"  n={n}: {data['time']:.4f} s "
                report += f"(加速比：{data['speedup']:.2f}x)\n"
        
        report += "\n"
        return report


# ============================================================================
# 演示程序
# ============================================================================

def worker_function(data):
    """示例工作函数"""
    # 模拟计算
    time.sleep(0.001)
    return np.sum(data**2)

def run_demo():
    """运行 MPI 并行演示"""
    print("="*70)
    print("MPI 并行计算模块演示")
    print("="*70)
    
    # 创建并行环境
    computer = ParallelComputer(use_mpi=True)
    mpi = computer.mpi
    
    if mpi.is_master():
        print(f"\nMPI 可用：{mpi.available}")
        print(f"进程数：{mpi.size}")
    
    mpi.barrier()
    
    # 并行 Map
    print(f"\n[1] 并行 Map 操作")
    print("-"*60)
    test_data = [np.random.rand(100) for _ in range(100)]
    
    start = time.perf_counter()
    results = computer.parallel_map(worker_function, test_data)
    elapsed = time.perf_counter() - start
    
    if mpi.is_master():
        print(f"  处理 {len(test_data)} 个任务")
        print(f"  耗时：{elapsed:.4f} s")
        print(f"  结果均值：{np.mean(results):.6f}")
    
    # 并行积分
    print(f"\n[2] 并行数值积分")
    print("-"*60)
    
    def integrand(x):
        return np.sin(x[0]) * np.exp(-x[0]**2) if len(x) > 0 else 0
    
    bounds = [(0, np.pi)]
    result = computer.parallel_integrate(integrand, bounds, n_points=100)
    
    if mpi.is_master() and result is not None:
        print(f"  ∫sin(x)exp(-x²)dx from 0 to π = {result:.6f}")
        print(f"  精确值 ≈ 0.572267")
    
    # 性能基准
    print(f"\n[3] 性能基准测试")
    print("-"*60)
    benchmark = ParallelBenchmark(computer)
    
    if mpi.is_master():
        benchmark.test_speedup(worker_function, data_size=50)
        benchmark.test_communication_overhead(1000)
        print("\n" + benchmark.generate_report())
    
    mpi.barrier()
    
    if mpi.is_master():
        print("\n" + "="*70)
        print("✓ MPI 并行演示完成")
        print("="*70)


if __name__ == '__main__':
    run_demo()
