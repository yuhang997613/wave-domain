"""
弦理论模拟世界 - 系统集成模块

本模块实现各模块间的接口对接和系统集成:
- SystemIntegrator: 系统集成器
- UnifiedInterface: 统一接口
- PerformanceOptimizer: 性能优化器
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any, Callable
import numpy as np
from numpy.typing import NDArray
import time
from pathlib import Path
import sys

# 添加路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 导入所有模块
from src.core import ComplexTensor, QuantumState, DensityMatrix
from src.quantum import QuantumNeuralPair, WaveFunction, SchrodingerSolver, EntanglementManager
from src.tda import PersistentHomology, TopologicalFeature, ManifoldAnalyzer
from src.comm import LightPulse, PulseSequence, VacuumChannel, QuantumModulation, ModulationScheme
from src.string_vib import ResonanceMode, StringVibration, ProbabilityCloud
from src.chaos import DynamicEquilibrium, StateMonitor, AdaptiveController, ChaosManager


@dataclass
class SystemContext:
    """
    系统上下文 - 统一管理所有模块的共享状态
    """
    # 量子模块
    quantum_state: Optional[QuantumState] = None
    wave_function: Optional[WaveFunction] = None
    entanglement_manager: Optional[EntanglementManager] = None
    
    # TDA 模块
    topological_feature: Optional[TopologicalFeature] = None
    manifold_analyzer: Optional[ManifoldAnalyzer] = None
    
    # 通信模块
    pulse_sequence: Optional[PulseSequence] = None
    vacuum_channel: Optional[VacuumChannel] = None
    quantum_modulation: Optional[QuantumModulation] = None
    
    # 弦振动模块
    string_vibration: Optional[StringVibration] = None
    probability_cloud: Optional[ProbabilityCloud] = None
    
    # 混沌控制模块
    chaos_manager: Optional[ChaosManager] = None
    state_monitor: Optional[StateMonitor] = None
    equilibrium: Optional[DynamicEquilibrium] = None
    
    # 系统状态
    timestamp: float = 0.0
    iteration: int = 0
    performance_metrics: Dict[str, float] = field(default_factory=dict)


class SystemIntegrator:
    """
    系统集成器 - 负责所有模块的集成和协调
    """
    
    def __init__(self):
        """初始化系统集成器"""
        self.context = SystemContext()
        self.modules_initialized = {
            'quantum': False,
            'tda': False,
            'comm': False,
            'string': False,
            'chaos': False
        }
        
        # 性能统计
        self.performance_stats = {
            'total_time': 0.0,
            'quantum_time': 0.0,
            'tda_time': 0.0,
            'comm_time': 0.0,
            'string_time': 0.0,
            'chaos_time': 0.0
        }
    
    def initialize_quantum_module(self,
                                 n_levels: int = 2,
                                 hamiltonian: Optional[ComplexTensor] = None) -> None:
        """
        初始化量子模块
        
        参数:
            n_levels: 能级数
            hamiltonian: 哈密顿量
        """
        # 创建基态
        ground_state = QuantumState.ground_state(n_levels)
        self.context.quantum_state = ground_state
        
        # 创建波函数
        self.context.wave_function = WaveFunction.gaussian_wave_packet(
            center=0.0, width=0.5, momentum=1.0
        )
        
        # 创建纠缠管理器
        self.context.entanglement_manager = EntanglementManager()
        
        # 创建薛定谔求解器
        if hamiltonian is None:
            solver = SchrodingerSolver.create_harmonic_oscillator(omega=1e15)
        else:
            solver = SchrodingerSolver(hamiltonian=hamiltonian)
        
        self.context.performance_metrics['quantum_solver'] = solver
        
        self.modules_initialized['quantum'] = True
    
    def initialize_tda_module(self,
                             point_cloud: Optional[NDArray] = None,
                             max_dimension: int = 2) -> None:
        """
        初始化 TDA 模块
        
        参数:
            point_cloud: 点云数据
            max_dimension: 最大维度
        """
        if point_cloud is None:
            # 从波函数生成点云
            if self.context.wave_function:
                psi_data = self.context.wave_function.psi.data
                point_cloud = np.random.randn(100, 3) * np.abs(psi_data)[:, None]
            else:
                point_cloud = np.random.randn(100, 3)
        
        # 创建持久同调
        ph = PersistentHomology(
            point_cloud=point_cloud,
            max_dimension=max_dimension
        )
        
        # 计算持久同调
        persistence = ph.compute()
        
        # 提取拓扑特征
        tf = TopologicalFeature()
        tf.persistence = persistence
        tf.betti_numbers = ph.get_betti_numbers()
        tf.features = tf.extract_features(point_cloud)
        self.context.topological_feature = tf
        
        # 创建流形分析器
        self.context.manifold_analyzer = ManifoldAnalyzer(
            point_cloud=point_cloud,
            embedding_dim=3
        )
        
        self.modules_initialized['tda'] = True
    
    def initialize_comm_module(self,
                              wavelength: float = 1550e-9,
                              repetition_rate: float = 10e9) -> None:
        """
        初始化通信模块
        
        参数:
            wavelength: 波长
            repetition_rate: 重复频率
        """
        # 创建脉冲序列
        self.context.pulse_sequence = PulseSequence.create_train(
            n_pulses=100,
            repetition_rate=repetition_rate,
            wavelength=wavelength
        )
        
        # 创建真空通道
        self.context.vacuum_channel = VacuumChannel(
            length=1000.0,
            loss_coefficient=0.2e-3
        )
        
        # 创建量子调制器
        self.context.quantum_modulation = QuantumModulation(
            modulation_scheme=ModulationScheme.QUANTUM_POLARIZATION,
            coding_rate=0.875
        )
        
        self.modules_initialized['comm'] = True
    
    def initialize_string_module(self,
                                length: float = 1.0,
                                tension: float = 100.0,
                                mass_density: float = 0.01,
                                n_modes: int = 10) -> None:
        """
        初始化弦振动模块
        
        参数:
            length: 弦长度
            tension: 张力
            mass_density: 线密度
            n_modes: 模式数
        """
        # 创建弦振动
        self.context.string_vibration = StringVibration.create_with_modes(
            n_modes=n_modes,
            length=length,
            tension=tension,
            mass_density=mass_density
        )
        
        # 创建概率云
        self.context.probability_cloud = ProbabilityCloud.from_string_modes(
            self.context.string_vibration,
            n_points=100,
            time=0.0
        )
        
        self.modules_initialized['string'] = True
    
    def initialize_chaos_module(self,
                               sampling_rate: float = 1000.0,
                               system_type: str = 'lorenz') -> None:
        """
        初始化混沌控制模块
        
        参数:
            sampling_rate: 采样率
            system_type: 系统类型
        """
        # 创建状态监控器
        self.context.state_monitor = StateMonitor.create_monitor(
            sampling_rate=sampling_rate
        )
        
        # 创建混沌管理器
        if system_type == 'lorenz':
            self.context.chaos_manager = ChaosManager.create_lorenz_system()
        else:
            self.context.chaos_manager = ChaosManager()
        
        # 创建动态平衡
        self.context.equilibrium = DynamicEquilibrium(
            control_gains=np.array([1.0, 0.1, 0.01])
        )
        
        self.modules_initialized['chaos'] = True
    
    def run_integrated_simulation(self,
                                 n_steps: int = 100,
                                 dt: float = 0.001) -> Dict[str, Any]:
        """
        运行集成模拟
        
        参数:
            n_steps: 步数
            dt: 时间步长
        
        返回:
            模拟结果
        """
        start_time = time.time()
        
        results = {
            'quantum_states': [],
            'topological_features': [],
            'comm_packets': [],
            'string_modes': [],
            'chaos_states': []
        }
        
        for step in range(n_steps):
            step_start = time.time()
            
            # 1. 量子模块演化
            if self.modules_initialized['quantum']:
                quantum_start = time.time()
                if self.context.wave_function and 'quantum_solver' in self.context.performance_metrics:
                    solver = self.context.performance_metrics['quantum_solver']
                    self.context.wave_function = self.context.wave_function.evolve(
                        solver.hamiltonian, dt
                    )
                results['quantum_states'].append(self.context.quantum_state)
                self.performance_stats['quantum_time'] += time.time() - quantum_start
            
            # 2. TDA 分析
            if self.modules_initialized['tda']:
                tda_start = time.time()
                if self.context.wave_function:
                    psi_data = self.context.wave_function.psi.data
                    # 修复广播问题
                    n_points = min(50, len(psi_data))
                    psi_sampled = psi_data[:n_points]
                    point_cloud = np.random.randn(n_points, 3) * np.abs(psi_sampled)[:, None]
                    ph = PersistentHomology(point_cloud=point_cloud)
                    persistence = ph.compute()
                    
                    # 创建拓扑特征
                    tf = TopologicalFeature()
                    tf.persistence = persistence
                    tf.betti_numbers = ph.get_betti_numbers()
                    results['topological_features'].append(tf)
                self.performance_stats['tda_time'] += time.time() - tda_start
            
            # 3. 通信模块
            if self.modules_initialized['comm']:
                comm_start = time.time()
                if self.context.pulse_sequence and self.context.vacuum_channel:
                    # 模拟传输
                    received = self.context.vacuum_channel.transmit(
                        self.context.pulse_sequence
                    )
                    results['comm_packets'].append(received)
                self.performance_stats['comm_time'] += time.time() - comm_start
            
            # 4. 弦振动模块
            if self.modules_initialized['string']:
                string_start = time.time()
                if self.context.string_vibration:
                    modes = self.context.string_vibration.get_modes()
                    results['string_modes'].append(modes)
                self.performance_stats['string_time'] += time.time() - string_start
            
            # 5. 混沌控制模块
            if self.modules_initialized['chaos']:
                chaos_start = time.time()
                if self.context.chaos_manager and self.context.state_monitor:
                    # 模拟状态
                    state = np.array([
                        np.sin(step * dt),
                        np.cos(step * dt),
                        np.sin(step * dt) * np.cos(step * dt)
                    ])
                    self.context.state_monitor.sample(state)
                    results['chaos_states'].append(state)
                self.performance_stats['chaos_time'] += time.time() - chaos_start
            
            # 更新系统状态
            self.context.timestamp += dt
            self.context.iteration += 1
        
        # 计算总时间
        total_time = time.time() - start_time
        self.performance_stats['total_time'] = total_time
        
        # 计算性能指标
        self.context.performance_metrics['total_time'] = total_time
        self.context.performance_metrics['steps_per_second'] = n_steps / total_time
        
        return results
    
    def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        status = {
            'modules_initialized': self.modules_initialized,
            'timestamp': self.context.timestamp,
            'iteration': self.context.iteration,
            'performance': self.context.performance_metrics,
            'performance_stats': self.performance_stats
        }
        
        # 添加各模块状态
        if self.context.quantum_state:
            status['quantum_state'] = str(self.context.quantum_state)
        
        if self.context.topological_feature:
            status['topological_feature'] = str(self.context.topological_feature)
        
        if self.context.string_vibration:
            status['string_vibration'] = str(self.context.string_vibration)
        
        if self.context.chaos_manager:
            status['chaos_manager'] = str(self.context.chaos_manager)
        
        return status
    
    def __repr__(self) -> str:
        initialized = sum(self.modules_initialized.values())
        total = len(self.modules_initialized)
        return f"SystemIntegrator(modules={initialized}/{total})"


@dataclass
class UnifiedInterface:
    """
    统一接口 - 提供简化的系统访问接口
    """
    
    integrator: SystemIntegrator = field(default_factory=SystemIntegrator)
    
    def initialize(self, config: Optional[Dict[str, Any]] = None) -> None:
        """
        初始化系统
        
        参数:
            config: 配置字典
        """
        if config is None:
            config = {
                'quantum': {'n_levels': 2},
                'tda': {'max_dimension': 2},
                'comm': {'wavelength': 1550e-9},
                'string': {'n_modes': 10},
                'chaos': {'sampling_rate': 1000.0}
            }
        
        # 初始化各模块
        if 'quantum' in config:
            self.integrator.initialize_quantum_module(**config['quantum'])
        
        if 'tda' in config:
            self.integrator.initialize_tda_module(**config['tda'])
        
        if 'comm' in config:
            self.integrator.initialize_comm_module(**config['comm'])
        
        if 'string' in config:
            self.integrator.initialize_string_module(**config['string'])
        
        if 'chaos' in config:
            self.integrator.initialize_chaos_module(**config['chaos'])
    
    def simulate(self,
                n_steps: int = 100,
                dt: float = 0.001) -> Dict[str, Any]:
        """
        运行模拟
        
        参数:
            n_steps: 步数
            dt: 时间步长
        
        返回:
            模拟结果
        """
        return self.integrator.run_integrated_simulation(n_steps, dt)
    
    def get_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        return self.integrator.get_system_status()
    
    def __repr__(self) -> str:
        return f"UnifiedInterface({self.integrator})"


class PerformanceOptimizer:
    """
    性能优化器 - 负责系统性能优化
    """
    
    def __init__(self):
        """初始化性能优化器"""
        self.optimization_history = []
    
    def analyze_performance(self,
                           performance_stats: Dict[str, float]) -> Dict[str, Any]:
        """
        分析性能
        
        参数:
            performance_stats: 性能统计
        
        返回:
            分析报告
        """
        total_time = performance_stats.get('total_time', 0)
        
        if total_time == 0:
            return {'bottleneck': 'unknown', 'suggestions': []}
        
        # 计算各模块时间占比
        module_times = {
            key: value for key, value in performance_stats.items()
            if key.endswith('_time') and key != 'total_time'
        }
        
        # 找出瓶颈
        bottleneck = max(module_times, key=module_times.get)
        bottleneck_percentage = module_times[bottleneck] / total_time * 100
        
        # 生成优化建议
        suggestions = []
        if bottleneck_percentage > 50:
            suggestions.append(f"优化{bottleneck}模块，占比{bottleneck_percentage:.1f}%")
        
        if total_time > 10:
            suggestions.append("考虑使用 GPU 加速")
        
        return {
            'bottleneck': bottleneck,
            'bottleneck_percentage': bottleneck_percentage,
            'total_time': total_time,
            'suggestions': suggestions
        }
    
    def optimize_memory(self,
                       context: SystemContext) -> Dict[str, int]:
        """
        优化内存使用
        
        参数:
            context: 系统上下文
        
        返回:
            内存优化统计
        """
        # 简化实现：统计对象数量
        stats = {
            'quantum_objects': 0,
            'tda_objects': 0,
            'comm_objects': 0,
            'string_objects': 0,
            'chaos_objects': 0
        }
        
        # 统计各模块对象
        if context.quantum_state:
            stats['quantum_objects'] += 1
        
        if context.topological_feature:
            stats['tda_objects'] += 1
        
        if context.pulse_sequence:
            stats['comm_objects'] += len(context.pulse_sequence.pulses)
        
        if context.string_vibration:
            stats['string_objects'] += len(context.string_vibration.modes)
        
        if context.chaos_manager:
            stats['chaos_objects'] += 1
        
        return stats
    
    def record_optimization(self,
                           before: Dict[str, float],
                           after: Dict[str, float]) -> None:
        """
        记录优化结果
        
        参数:
            before: 优化前性能
            after: 优化后性能
        """
        improvement = {
            key: (after[key] - before[key]) / before[key] * 100
            for key in before if key in after and before[key] > 0
        }
        
        self.optimization_history.append({
            'improvement': improvement,
            'timestamp': time.time()
        })
    
    def get_optimization_history(self) -> List[Dict]:
        """获取优化历史"""
        return self.optimization_history
