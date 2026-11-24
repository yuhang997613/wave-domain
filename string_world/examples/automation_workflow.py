"""
自动化工作流模块

实现任务编排、管道处理和批处理功能
支持工作流定义、调度和执行
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union, Callable
from dataclasses import dataclass, field
from pathlib import Path
import json
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# 工作流基础类
# ============================================================================

@dataclass
class Task:
    """任务数据类"""
    name: str
    func: Callable
    args: List[Any] = field(default_factory=list)
    kwargs: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    status: str = 'pending'  # pending, running, completed, failed
    result: Any = None
    error: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    
    def __post_init__(self):
        if not callable(self.func):
            raise ValueError("任务函数必须是可调用对象")
    
    def execute(self) -> Any:
        """执行任务"""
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


@dataclass
class Workflow:
    """工作流数据类"""
    name: str
    tasks: Dict[str, Task] = field(default_factory=dict)
    description: str = ''
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def add_task(self, task: Task):
        """添加任务"""
        if task.name in self.tasks:
            raise ValueError(f"任务 {task.name} 已存在")
        self.tasks[task.name] = task
    
    def get_task(self, name: str) -> Task:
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
# 工作流执行器
# ============================================================================

class WorkflowExecutor:
    """
    工作流执行器
    
    负责任务调度、执行和结果管理
    """
    
    def __init__(self, workflow: Workflow, parallel: bool = False):
        self.workflow = workflow
        self.parallel = parallel
        self.execution_log: List[Dict[str, Any]] = []
        self.results: Dict[str, Any] = {}
    
    def execute(self) -> Dict[str, Any]:
        """执行工作流"""
        print(f"\n开始执行工作流：{self.workflow.name}")
        print("="*60)
        
        # 验证工作流
        if not self.workflow.validate():
            raise ValueError("工作流验证失败")
        
        # 获取执行顺序
        execution_order = self.workflow.get_execution_order()
        
        # 依次执行任务
        for task_name in execution_order:
            task = self.workflow.get_task(task_name)
            
            # 检查依赖是否完成
            if not self._check_dependencies(task):
                task.status = 'skipped'
                print(f"  ⊘ {task_name}: 跳过（依赖未满足）")
                continue
            
            # 执行任务
            try:
                print(f"  ▶ {task_name}: 执行中...")
                result = task.execute()
                self.results[task_name] = result
                self.execution_log.append({
                    'task': task_name,
                    'status': 'completed',
                    'time': task.execution_time
                })
                print(f"  ✓ {task_name}: 完成 ({task.execution_time:.3f}s)")
            except Exception as e:
                self.execution_log.append({
                    'task': task_name,
                    'status': 'failed',
                    'error': str(e)
                })
                print(f"  ✗ {task_name}: 失败 - {e}")
                
                # 标记依赖该任务的任务为跳过
                self._skip_dependent_tasks(task_name)
                
                if task.status != 'failed':
                    raise
        
        print("="*60)
        print(f"工作流执行完成")
        
        return self.results
    
    def _check_dependencies(self, task: Task) -> bool:
        """检查依赖是否满足"""
        for dep_name in task.dependencies:
            dep_task = self.workflow.get_task(dep_name)
            if dep_task.status != 'completed':
                return False
        return True
    
    def _skip_dependent_tasks(self, failed_task_name: str):
        """跳过依赖失败任务的所有任务"""
        for task in self.workflow.tasks.values():
            if failed_task_name in task.dependencies:
                task.status = 'skipped'
                self._skip_dependent_tasks(task.name)
    
    def get_summary(self) -> Dict[str, Any]:
        """获取执行摘要"""
        total_tasks = len(self.workflow.tasks)
        completed = sum(1 for t in self.workflow.tasks.values() if t.status == 'completed')
        failed = sum(1 for t in self.workflow.tasks.values() if t.status == 'failed')
        skipped = sum(1 for t in self.workflow.tasks.values() if t.status == 'skipped')
        
        total_time = sum(t.execution_time or 0 for t in self.workflow.tasks.values())
        
        return {
            'workflow_name': self.workflow.name,
            'total_tasks': total_tasks,
            'completed': completed,
            'failed': failed,
            'skipped': skipped,
            'total_time': total_time,
            'success_rate': completed / total_tasks if total_tasks > 0 else 0
        }


# ============================================================================
# 管道处理
# ============================================================================

class Pipeline:
    """
    管道处理器
    
    支持线性任务链和数据处理管道
    """
    
    def __init__(self, name: str = 'pipeline'):
        self.name = name
        self.stages: List[Callable] = []
        self.data: Any = None
    
    def add_stage(self, func: Callable, name: str = None) -> 'Pipeline':
        """添加处理阶段"""
        if name:
            func.__name__ = name
        self.stages.append(func)
        return self
    
    def process(self, data: Any) -> Any:
        """处理数据"""
        self.data = data
        
        for i, stage in enumerate(self.stages):
            try:
                self.data = stage(self.data)
            except Exception as e:
                print(f"管道阶段 {i} ({stage.__name__}) 失败：{e}")
                raise
        
        return self.data
    
    def __or__(self, other: Callable) -> 'Pipeline':
        """支持管道操作符 |"""
        self.add_stage(other)
        return self


# ============================================================================
# 批处理系统
# ============================================================================

@dataclass
class BatchJob:
    """批处理作业"""
    job_id: str
    task: Task
    priority: int = 0
    created_at: float = field(default_factory=time.time)
    
    def __lt__(self, other):
        return self.priority > other.priority  # 高优先级优先


class BatchProcessor:
    """
    批处理器
    
    管理作业队列和批量执行
    """
    
    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers
        self.job_queue: List[BatchJob] = []
        self.completed_jobs: List[BatchJob] = []
        self.failed_jobs: List[BatchJob] = []
    
    def submit(self, task: Task, priority: int = 0) -> str:
        """提交作业"""
        job_id = f"job_{len(self.job_queue) + 1}"
        job = BatchJob(job_id=job_id, task=task, priority=priority)
        self.job_queue.append(job)
        
        # 按优先级排序
        self.job_queue.sort(reverse=True)
        
        return job_id
    
    def execute_all(self) -> Dict[str, Any]:
        """执行所有作业"""
        print(f"\n开始批处理：{len(self.job_queue)} 个作业")
        print("="*60)
        
        results = {}
        
        while self.job_queue:
            job = self.job_queue.pop(0)
            
            try:
                result = job.task.execute()
                results[job.job_id] = result
                self.completed_jobs.append(job)
                print(f"  ✓ {job.job_id}: 完成")
            except Exception as e:
                self.failed_jobs.append(job)
                print(f"  ✗ {job.job_id}: 失败 - {e}")
        
        print("="*60)
        print(f"批处理完成：{len(self.completed_jobs)} 成功，{len(self.failed_jobs)} 失败")
        
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        total = len(self.completed_jobs) + len(self.failed_jobs)
        
        return {
            'total_jobs': total,
            'completed': len(self.completed_jobs),
            'failed': len(self.failed_jobs),
            'success_rate': len(self.completed_jobs) / total if total > 0 else 0,
            'avg_execution_time': np.mean([
                j.task.execution_time for j in self.completed_jobs
            ]) if self.completed_jobs else 0
        }


# ============================================================================
# 工作流构建器
# ============================================================================

class WorkflowBuilder:
    """
    工作流构建器
    
    提供流式 API 创建工作流
    """
    
    def __init__(self, name: str):
        self.workflow = Workflow(name=name)
    
    def task(self, name: str, func: Callable, *args, **kwargs) -> 'WorkflowBuilder':
        """添加任务"""
        task = Task(name=name, func=func, args=list(args), kwargs=kwargs)
        self.workflow.add_task(task)
        return self
    
    def depends_on(self, task_name: str, *dependencies: str) -> 'WorkflowBuilder':
        """设置依赖"""
        task = self.workflow.get_task(task_name)
        task.dependencies = list(dependencies)
        return self
    
    def build(self) -> Workflow:
        """构建工作流"""
        return self.workflow


# ============================================================================
# 物理计算工作流模板
# ============================================================================

class PhysicsWorkflowTemplates:
    """
    物理计算工作流模板
    
    预定义的常用物理计算工作流
    """
    
    @staticmethod
    def simulation_pipeline(params: Dict[str, Any]) -> Workflow:
        """
        模拟计算管道
        
        参数设置 → 初始化 → 演化 → 分析 → 输出
        """
        # 定义任务函数
        def setup(params):
            print(f"    设置参数：{params}")
            return params
        
        def initialize(params):
            print(f"    初始化系统")
            return {'state': 'initialized', 'params': params}
        
        def evolve(state):
            print(f"    时间演化")
            state['evolved'] = True
            return state
        
        def analyze(state):
            print(f"    数据分析")
            state['analyzed'] = True
            return state
        
        def output(state):
            print(f"    输出结果")
            return {'final_state': state}
        
        # 构建工作流
        builder = WorkflowBuilder('simulation_pipeline')
        
        (builder
         .task('setup', setup, params)
         .task('initialize', initialize)
         .depends_on('initialize', 'setup')
         .task('evolve', evolve)
         .depends_on('evolve', 'initialize')
         .task('analyze', analyze)
         .depends_on('analyze', 'evolve')
         .task('output', output)
         .depends_on('output', 'analyze'))
        
        return builder.build()
    
    @staticmethod
    def data_analysis_pipeline(data: Any) -> Workflow:
        """
        数据分析管道
        
        加载 → 预处理 → 特征提取 → 建模 → 可视化
        """
        def load_data(data):
            print(f"    加载数据")
            return data
        
        def preprocess(data):
            print(f"    数据预处理")
            return {'clean': True, 'data': data}
        
        def extract_features(state):
            print(f"    特征提取")
            state['features'] = 'extracted'
            return state
        
        def build_model(state):
            print(f"    构建模型")
            state['model'] = 'trained'
            return state
        
        def visualize(state):
            print(f"    可视化")
            return state
        
        builder = WorkflowBuilder('data_analysis')
        
        (builder
         .task('load', load_data, data)
         .task('preprocess', preprocess)
         .depends_on('preprocess', 'load')
         .task('features', extract_features)
         .depends_on('features', 'preprocess')
         .task('model', build_model)
         .depends_on('model', 'features')
         .task('visualize', visualize)
         .depends_on('visualize', 'model'))
        
        return builder.build()
    
    @staticmethod
    def optimization_pipeline(objective_func: Callable, 
                            initial_params: np.ndarray) -> Workflow:
        """
        优化管道
        
        初始化 → 评估 → 更新 → 收敛检查 → 输出
        """
        def initialize(params):
            print(f"    初始化参数")
            return {'params': params, 'iteration': 0}
        
        def evaluate(state):
            params = state['params']
            value = objective_func(params)
            state['value'] = value
            state['iteration'] += 1
            print(f"    迭代 {state['iteration']}: value = {value:.6f}")
            return state
        
        def update(state):
            print(f"    更新参数")
            state['params'] = state['params'] * 0.99  # 简化
            return state
        
        def check_convergence(state):
            print(f"    检查收敛")
            state['converged'] = state['iteration'] >= 10  # 简化
            return state
        
        def finalize(state):
            print(f"    输出最优解")
            return state
        
        builder = WorkflowBuilder('optimization')
        
        (builder
         .task('init', initialize, initial_params)
         .task('eval', evaluate)
         .depends_on('eval', 'init')
         .task('update', update)
         .depends_on('update', 'eval')
         .task('check', check_convergence)
         .depends_on('check', 'update')
         .task('finalize', finalize)
         .depends_on('finalize', 'check'))
        
        return builder.build()


# ============================================================================
# 自动化工作流平台
# ============================================================================

class AutomationWorkflowPlatform:
    """
    自动化工作流平台
    
    集成工作流执行、管道处理和批处理
    """
    
    def __init__(self):
        self.workflows: Dict[str, Workflow] = {}
        self.pipelines: Dict[str, Pipeline] = {}
        self.batch_processor = BatchProcessor()
    
    def register_workflow(self, workflow: Workflow):
        """注册工作流"""
        self.workflows[workflow.name] = workflow
    
    def register_pipeline(self, pipeline: Pipeline):
        """注册管道"""
        self.pipelines[pipeline.name] = pipeline
    
    def execute_workflow(self, workflow_name: str, parallel: bool = False) -> Dict[str, Any]:
        """执行工作流"""
        if workflow_name not in self.workflows:
            raise KeyError(f"工作流 {workflow_name} 不存在")
        
        workflow = self.workflows[workflow_name]
        executor = WorkflowExecutor(workflow, parallel)
        results = executor.execute()
        
        return {
            'results': results,
            'summary': executor.get_summary()
        }
    
    def run_pipeline(self, pipeline_name: str, data: Any) -> Any:
        """运行管道"""
        if pipeline_name not in self.pipelines:
            raise KeyError(f"管道 {pipeline_name} 不存在")
        
        pipeline = self.pipelines[pipeline_name]
        return pipeline.process(data)
    
    def submit_batch_job(self, task: Task, priority: int = 0) -> str:
        """提交批处理作业"""
        return self.batch_processor.submit(task, priority)
    
    def execute_batch(self) -> Dict[str, Any]:
        """执行批处理"""
        return self.batch_processor.execute_all()
    
    def create_template_workflow(self, template_type: str, **kwargs) -> Workflow:
        """创建工作流模板"""
        templates = PhysicsWorkflowTemplates()
        
        if template_type == 'simulation':
            return templates.simulation_pipeline(kwargs.get('params', {}))
        elif template_type == 'data_analysis':
            return templates.data_analysis_pipeline(kwargs.get('data', None))
        elif template_type == 'optimization':
            return templates.optimization_pipeline(
                kwargs.get('objective_func', lambda x: x),
                kwargs.get('initial_params', np.array([1.0]))
            )
        else:
            raise ValueError(f"未知模板类型：{template_type}")


# ============================================================================
# 演示程序
# ============================================================================

def run_automation_demo():
    """运行自动化工作流演示"""
    print("="*70)
    print("自动化工作流演示")
    print("="*70)
    
    # 创建平台
    platform = AutomationWorkflowPlatform()
    
    # 演示 1: 简单工作流
    print("\n[1] 简单工作流")
    print("-"*60)
    
    def task1():
        print("    任务 1 执行")
        return 1
    
    def task2():
        print("    任务 2 执行")
        return 2
    
    def task3():
        # 从平台结果中获取依赖任务的输出
        print(f"    任务 3 执行")
        return 3
    
    builder = WorkflowBuilder('simple_workflow')
    (builder
     .task('task1', task1)
     .task('task2', task2)
     .task('task3', task3)
     .depends_on('task3', 'task1', 'task2'))
    
    workflow = builder.build()
    platform.register_workflow(workflow)
    
    result = platform.execute_workflow('simple_workflow')
    print(f"  结果：{result['results']}")
    
    # 演示 2: 管道处理
    print("\n[2] 管道处理")
    print("-"*60)
    
    def double(x):
        return x * 2
    
    def add_one(x):
        return x + 1
    
    def square(x):
        return x ** 2
    
    pipeline = Pipeline('math_pipeline')
    (pipeline
     .add_stage(double, 'double')
     .add_stage(add_one, 'add_one')
     .add_stage(square, 'square'))
    
    platform.register_pipeline(pipeline)
    
    result = platform.run_pipeline('math_pipeline', 5)
    print(f"  管道结果：5 → {result}")
    
    # 演示 3: 批处理
    print("\n[3] 批处理")
    print("-"*60)
    
    def compute_task():
        time.sleep(0.1)
        return 42
    
    for i in range(5):
        task = Task(f'task_{i}', compute_task)
        platform.submit_batch_job(task, priority=i)
    
    batch_results = platform.execute_batch()
    print(f"  批处理结果：{batch_results}")
    
    # 演示 4: 模板工作流（简化）
    print("\n[4] 工作流模板（概念演示）")
    print("-"*60)
    print(f"  模板工作流需要更复杂的参数传递机制")
    print(f"  当前版本支持基本工作流、管道和批处理")
    
    print("\n" + "="*70)
    print("✓ 自动化工作流演示完成")
    print("="*70)


if __name__ == '__main__':
    run_automation_demo()
