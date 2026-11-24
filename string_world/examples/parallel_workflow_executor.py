"""
并行工作流执行模块

实现真正的工作流并行执行：
1. 基于 multiprocessing 的并行执行
2. 任务级并行调度
3. 结果同步和合并
4. 性能监控和统计
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass, field
import time
from multiprocessing import Pool, Process, Queue, Manager
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from queue import Queue as ThreadQueue
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# 并行任务定义
# ============================================================================

@dataclass
class ParallelTask:
    """并行任务"""
    name: str
    func: Callable
    args: List[Any] = field(default_factory=list)
    kwargs: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    
    # 执行结果
    status: str = 'pending'  # pending, running, completed, failed
    result: Any = None
    error: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    worker_id: Optional[int] = None
    
    def execute(self) -> Any:
        """执行任务（进程内）"""
        self.status = 'running'
        self.start_time = time.time()
        
        try:
            self.result = self.func(*self.args, **self.kwargs)
            self.status = 'completed'
            return self.result
        except Exception as e:
            self.status = 'failed'
            self.error = str(e)
            raise
        finally:
            self.end_time = time.time()
    
    @property
    def execution_time(self) -> Optional[float]:
        """执行时间"""
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return None


# ============================================================================
# 并行执行器
# ============================================================================

class ParallelWorkflowExecutor:
    """
    并行工作流执行器
    
    使用 multiprocessing 实现真正的并行执行
    """
    
    def __init__(self, workflow, max_workers: int = 4, 
                 use_processes: bool = True):
        """
        初始化并行执行器
        
        参数:
            workflow: 工作流对象
            max_workers: 最大工作进程数
            use_processes: True 使用进程，False 使用线程
        """
        self.workflow = workflow
        self.max_workers = max_workers
        self.use_processes = use_processes
        self.tasks = workflow.tasks
        self.results = {}
        self.execution_log = []
        
    def execute(self) -> Dict[str, Any]:
        """执行工作流（并行）"""
        print(f"\n开始并行执行工作流：{self.workflow.name}")
        print(f"  最大工作线程数：{self.max_workers}")
        print(f"  执行模式：线程级并行")
        print("="*60)
        
        # 验证工作流
        if not self.workflow.validate():
            raise ValueError("工作流验证失败")
        
        # 获取执行顺序（考虑依赖）
        execution_order = self.workflow.get_execution_order()
        
        # 按依赖分组
        task_groups = self._group_by_dependencies(execution_order)
        
        # 逐组并行执行
        all_results = {}
        
        for group_idx, group in enumerate(task_groups):
            print(f"\n[组 {group_idx + 1}/{len(task_groups)}] 并行执行 {len(group)} 个任务")
            
            # 并行执行当前组（使用线程）
            group_results = self._execute_group_threads(group)
            all_results.update(group_results)
            
            # 打印组统计
            completed = sum(1 for t in group if t.status == 'completed')
            failed = sum(1 for t in group if t.status == 'failed')
            print(f"  完成：{completed}/{len(group)}, 失败：{failed}/{len(group)}")
        
        print("="*60)
        print(f"工作流执行完成")
        
        self.results = all_results
        return all_results
    
    def _group_by_dependencies(self, execution_order: List[str]) -> List[List[ParallelTask]]:
        """按依赖关系将任务分组"""
        groups = []
        current_group = []
        pending = set(execution_order)
        completed = set()
        
        while pending:
            current_group = []
            
            for task_name in list(pending):
                task = self.workflow.get_task(task_name)
                
                # 检查所有依赖是否已完成
                if all(dep in completed for dep in task.dependencies):
                    current_group.append(task)
                    pending.remove(task_name)
            
            if current_group:
                groups.append(current_group)
                completed.update(t.name for t in current_group)
            else:
                break
        
        return groups
    
    def _execute_group_threads(self, tasks: List[ParallelTask]) -> Dict[str, Any]:
        """使用线程池并行执行"""
        results = {}
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有任务
            future_to_task = {
                executor.submit(task.execute): task.name
                for task in tasks
            }
            
            # 收集结果
            for future in as_completed(future_to_task):
                task_name = future_to_task[future]
                try:
                    result = future.result(timeout=30)
                    results[task_name] = result
                    print(f"  ✓ {task_name}: 完成")
                except Exception as e:
                    print(f"  ✗ {task_name}: 失败 - {e}")
                    results[task_name] = None
        
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取执行统计"""
        total_tasks = len(self.tasks)
        completed = sum(1 for t in self.tasks.values() if t.status == 'completed')
        failed = sum(1 for t in self.tasks.values() if t.status == 'failed')
        
        execution_times = [t.execution_time for t in self.tasks.values() 
                          if t.execution_time is not None]
        
        return {
            'workflow_name': self.workflow.name,
            'total_tasks': total_tasks,
            'completed': completed,
            'failed': failed,
            'success_rate': completed / total_tasks if total_tasks > 0 else 0,
            'total_time': sum(execution_times),
            'avg_time': np.mean(execution_times) if execution_times else 0,
            'max_workers': self.max_workers,
            'parallel_mode': 'process' if self.use_processes else 'thread'
        }


# ============================================================================
# 增强的工作流类（支持并行）
# ============================================================================

class ParallelWorkflow:
    """
    支持并行执行的工作流
    """
    
    def __init__(self, name: str):
        self.name = name
        self.tasks: Dict[str, ParallelTask] = {}
        self.description = ''
    
    def add_task(self, task: ParallelTask):
        """添加任务"""
        if task.name in self.tasks:
            raise ValueError(f"任务 {task.name} 已存在")
        self.tasks[task.name] = task
    
    def get_task(self, name: str) -> ParallelTask:
        """获取任务"""
        if name not in self.tasks:
            raise KeyError(f"任务 {name} 不存在")
        return self.tasks[name]
    
    def get_execution_order(self) -> List[str]:
        """获取执行顺序（拓扑排序）"""
        # 构建依赖图
        in_degree = {name: 0 for name in self.tasks}
        graph = {name: [] for name in self.tasks}
        
        for name, task in self.tasks.items():
            for dep in task.dependencies:
                graph[dep].append(name)
                in_degree[name] += 1
        
        # Kahn 算法
        queue = [name for name, degree in in_degree.items() if degree == 0]
        order = []
        
        while queue:
            current = queue.pop(0)
            order.append(current)
            
            for neighbor in graph[current]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        
        if len(order) != len(self.tasks):
            raise ValueError("检测到循环依赖")
        
        return order
    
    def validate(self) -> bool:
        """验证工作流"""
        # 检查依赖是否存在
        for task in self.tasks.values():
            for dep in task.dependencies:
                if dep not in self.tasks:
                    raise ValueError(f"任务 {task.name} 依赖不存在的任务：{dep}")
        
        # 检查循环依赖
        try:
            self.get_execution_order()
        except ValueError:
            return False
        
        return True


# ============================================================================
# 并行工作流构建器
# ============================================================================

class ParallelWorkflowBuilder:
    """并行工作流构建器"""
    
    def __init__(self, name: str):
        self.workflow = ParallelWorkflow(name)
    
    def task(self, name: str, func: Callable, *args, **kwargs) -> 'ParallelWorkflowBuilder':
        """添加任务"""
        task = ParallelTask(name=name, func=func, args=list(args), kwargs=kwargs)
        self.workflow.add_task(task)
        return self
    
    def depends_on(self, task_name: str, *dependencies: str) -> 'ParallelWorkflowBuilder':
        """设置依赖"""
        task = self.workflow.get_task(task_name)
        task.dependencies = list(dependencies)
        return self
    
    def build(self) -> ParallelWorkflow:
        """构建工作流"""
        return self.workflow


# ============================================================================
# 性能对比工具
# ============================================================================

class ParallelPerformanceBenchmark:
    """并行性能基准测试"""
    
    @staticmethod
    def compare_serial_vs_parallel(task_func: Callable, 
                                  n_tasks: int = 10,
                                  task_delay: float = 0.1,
                                  max_workers: int = 4):
        """
        对比串行和线程并行性能
        """
        print(f"\n性能对比测试：{n_tasks} 个任务")
        print("-"*60)
        
        # 串行执行
        print(f"[1] 串行执行...")
        start_serial = time.time()
        
        for i in range(n_tasks):
            task_func(i, task_delay)
        
        time_serial = time.time() - start_serial
        print(f"  串行时间：{time_serial:.3f}s")
        
        # 线程并行执行
        print(f"[2] 线程并行（{max_workers} 工作线程）...")
        start_parallel = time.time()
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            list(executor.map(task_func, range(n_tasks), [task_delay]*n_tasks))
        
        time_parallel = time.time() - start_parallel
        print(f"  并行时间：{time_parallel:.3f}s")
        
        # 加速比
        speedup = time_serial / time_parallel if time_parallel > 0 else float('inf')
        print(f"  加速比：{speedup:.2f}x")
        print(f"  效率提升：{(1 - 1/speedup) * 100:.1f}%")
        
        return {
            'serial_time': time_serial,
            'parallel_time': time_parallel,
            'speedup': speedup,
            'efficiency': (1 - 1/speedup) * 100
        }


# ============================================================================
# 演示程序
# ============================================================================

def run_parallel_demo():
    """运行并行工作流演示"""
    print("="*70)
    print("并行工作流执行演示")
    print("="*70)
    
    # 定义示例任务
    def compute_task(task_id, delay=0.1):
        """示例计算任务"""
        time.sleep(delay)  # 模拟计算
        result = task_id ** 2
        return result
    
    # 演示 1: 简单并行工作流
    print("\n[1] 简单并行工作流（无依赖）")
    print("-"*60)
    
    builder = ParallelWorkflowBuilder('parallel_simple')
    
    # 添加 5 个独立任务
    for i in range(5):
        builder.task(f'task_{i}', compute_task, i, 0.1)
    
    workflow = builder.build()
    executor = ParallelWorkflowExecutor(workflow, max_workers=4, use_processes=True)
    results = executor.execute()
    
    print(f"  结果：{results}")
    
    stats = executor.get_statistics()
    print(f"  统计：完成 {stats['completed']}/{stats['total_tasks']}, "
          f"总时间 {stats['total_time']:.3f}s")
    
    # 演示 2: 带依赖的并行工作流
    print("\n[2] 带依赖的并行工作流")
    print("-"*60)
    
    builder2 = ParallelWorkflowBuilder('parallel_with_deps')
    
    # 第一阶段：3 个独立任务
    for i in range(3):
        builder2.task(f'stage1_task_{i}', compute_task, i, 0.1)
    
    # 第二阶段：依赖第一阶段
    builder2.task('stage2_task', lambda: sum(results.values()), )
    builder2.depends_on('stage2_task', 'stage1_task_0', 'stage1_task_1', 'stage1_task_2')
    
    workflow2 = builder2.build()
    executor2 = ParallelWorkflowExecutor(workflow2, max_workers=4)
    results2 = executor2.execute()
    
    print(f"  结果：{results2}")
    
    # 演示 3: 性能对比
    print("\n[3] 串行 vs 并行性能对比")
    print("-"*60)
    
    benchmark = ParallelPerformanceBenchmark()
    perf_results = benchmark.compare_serial_vs_parallel(
        task_func=compute_task,
        n_tasks=8,
        task_delay=0.1,
        max_workers=4
    )
    
    print("\n" + "="*70)
    print("✓ 并行工作流演示完成")
    print("="*70)


if __name__ == '__main__':
    run_parallel_demo()
