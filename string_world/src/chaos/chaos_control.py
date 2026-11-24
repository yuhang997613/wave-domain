"""
弦理论模拟世界 - 混沌控制模块

本模块实现混沌系统动态平衡管理:
- DynamicEquilibrium: 动态平衡维护器
- StateMonitor: 实时状态监控器
- AdaptiveController: 自适应调节器
- ChaosManager: 混沌系统总管理器
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any, Callable
import numpy as np
from numpy.typing import NDArray
from collections import deque
import asyncio
import time
from scipy import signal
from scipy.optimize import minimize


@dataclass
class DynamicEquilibrium:
    """
    动态平衡维护器
    
    属性:
        equilibrium_point: 平衡点
        stability_margin: 稳定裕度
        control_gains: 控制增益
    
    方法:
        maintain_equilibrium(): 维护平衡
        adjust_parameters(): 调整参数
        stabilize(): 稳定化
    """
    
    equilibrium_point: Optional[NDArray] = None
    stability_margin: float = 0.0
    control_gains: NDArray = field(default_factory=lambda: np.array([1.0, 0.1, 0.01]))
    integral: NDArray = field(default_factory=lambda: np.array([0.0]))
    prev_error: NDArray = field(default_factory=lambda: np.array([0.0]))
    
    @classmethod
    def find_equilibrium(cls,
                        system_func: Callable,
                        initial_guess: NDArray,
                        bounds: Optional[List[Tuple[float, float]]] = None) -> 'DynamicEquilibrium':
        """
        寻找系统平衡点
        
        参数:
            system_func: 系统函数
            initial_guess: 初始猜测
            bounds: 参数边界
        
        返回:
            DynamicEquilibrium 对象
        """
        # 最小化系统函数的梯度
        def objective(x):
            result = system_func(x)
            return np.sum(result**2)
        
        if bounds:
            result = minimize(objective, initial_guess, 
                            method='L-BFGS-B', bounds=bounds)
        else:
            result = minimize(objective, initial_guess, method='BFGS')
        
        equilibrium = result.x
        stability = 1.0 / (1.0 + result.fun)
        
        return cls(
            equilibrium_point=equilibrium,
            stability_margin=stability
        )
    
    def pid_control(self,
                   current_state: NDArray,
                   target_state: NDArray,
                   dt: float) -> NDArray:
        """
        PID 控制
        
        参数:
            current_state: 当前状态
            target_state: 目标状态
            dt: 时间步长
        
        返回:
            控制输入
        """
        error = target_state - current_state
        
        # 确保数组维度一致
        if self.integral.shape != error.shape:
            self.integral = np.zeros_like(error)
            self.prev_error = np.zeros_like(error)
        
        # 比例项
        P = self.control_gains[0] * error
        
        # 积分项
        self.integral += error * dt
        I = self.control_gains[1] * self.integral
        
        # 微分项
        derivative = (error - self.prev_error) / dt
        D = self.control_gains[2] * derivative
        
        self.prev_error = error.copy()
        
        return P + I + D
    
    def maintain_equilibrium(self,
                            current_state: NDArray,
                            dt: float = 0.001) -> Tuple[NDArray, float]:
        """
        维护动态平衡
        
        参数:
            current_state: 当前状态
            dt: 时间步长
        
        返回:
            (控制输入，稳定裕度)
        """
        if self.equilibrium_point is None:
            raise ValueError("平衡点未设置")
        
        # PID 控制
        control = self.pid_control(current_state, self.equilibrium_point, dt)
        
        # 计算当前稳定裕度
        distance = np.linalg.norm(current_state - self.equilibrium_point)
        current_margin = self.stability_margin * np.exp(-distance)
        
        return control, current_margin
    
    def adjust_parameters(self,
                         performance_metric: float,
                         adaptation_rate: float = 0.1) -> None:
        """
        自适应调整控制参数
        
        参数:
            performance_metric: 性能指标
            adaptation_rate: 自适应速率
        """
        # 根据性能调整增益
        if performance_metric > 0.9:
            # 性能好，微调
            self.control_gains *= (1 + 0.01 * adaptation_rate)
        else:
            # 性能差，大幅调整
            self.control_gains *= (1 + 0.1 * adaptation_rate)
        
        # 限制增益范围
        self.control_gains = np.clip(self.control_gains, 0.01, 10.0)
    
    def stabilize(self,
                 state_trajectory: NDArray,
                 threshold: float = 1e-6) -> bool:
        """
        判断系统是否稳定
        
        参数:
            state_trajectory: 状态轨迹
            threshold: 收敛阈值
        
        返回:
            是否稳定
        """
        if len(state_trajectory) < 10:
            return False
        
        # 计算最后 10 步的变化率
        recent_states = state_trajectory[-10:]
        state_diff = np.diff(recent_states, axis=0)
        
        # 判断是否收敛
        max_diff = np.max(np.abs(state_diff))
        
        return max_diff < threshold
    
    def __repr__(self) -> str:
        return (f"DynamicEquilibrium(stability={self.stability_margin:.4f}, "
                f"gains={self.control_gains})")


@dataclass
class StateMonitor:
    """
    实时状态监控器
    
    属性:
        sampling_rate: 采样率 (Hz)
        state_vector: 状态向量
        alarm_thresholds: 告警阈值
    
    方法:
        sample(): 采样
        detect_anomaly(): 异常检测
        trigger_alarm(): 触发告警
    """
    
    sampling_rate: float = 1000.0  # 1 kHz
    state_vector: Optional[NDArray] = None
    alarm_thresholds: Dict[str, float] = field(default_factory=dict)
    state_buffer: deque = field(default_factory=lambda: deque(maxlen=10000))
    callbacks: List[Callable] = field(default_factory=list)
    
    def __post_init__(self):
        """初始化后处理"""
        self.sampling_interval = 1.0 / self.sampling_rate
        self.last_sample_time = 0.0
    
    @classmethod
    def create_monitor(cls,
                      sampling_rate: float = 1000.0,
                      buffer_size: int = 10000) -> 'StateMonitor':
        """
        创建监控器
        
        参数:
            sampling_rate: 采样率
            buffer_size: 缓冲区大小
        
        返回:
            StateMonitor 对象
        """
        return cls(
            sampling_rate=sampling_rate,
            alarm_thresholds={
                'lyapunov': 0.1,  # Lyapunov 指数阈值
                'energy': 1.0,    # 能量阈值
                'entropy': 0.5    # 熵阈值
            }
        )
    
    def sample(self,
              state: NDArray,
              timestamp: Optional[float] = None) -> None:
        """
        采样状态
        
        参数:
            state: 状态向量
            timestamp: 时间戳 (可选)
        """
        if timestamp is None:
            timestamp = time.time_ns()
        
        # 存储状态
        self.state_buffer.append((timestamp, state.copy()))
        self.state_vector = state.copy()
        self.last_sample_time = timestamp
        
        # 异常检测
        if self._detect_anomaly(state):
            self._trigger_alarm(state, timestamp)
        
        # 执行回调
        for callback in self.callbacks:
            callback(state, timestamp)
    
    def _detect_anomaly(self,
                       state: NDArray,
                       method: str = 'statistical') -> bool:
        """
        异常检测
        
        参数:
            state: 状态向量
            method: 检测方法
        
        返回:
            是否异常
        """
        if len(self.state_buffer) < 100:
            return False
        
        # 转换为数组
        states = np.array([s for _, s in self.state_buffer])
        
        if method == 'statistical':
            # 统计异常检测 (3σ原则)
            mean = np.mean(states, axis=0)
            std = np.std(states, axis=0)
            
            # 避免除零
            std[std < 1e-10] = 1e-10
            
            z_score = np.abs((state - mean) / std)
            
            return np.any(z_score > 3)
        
        elif method == 'threshold':
            # 阈值检测
            for key, threshold in self.alarm_thresholds.items():
                idx = list(self.alarm_thresholds.keys()).index(key)
                if idx < len(state) and abs(state[idx]) > threshold:
                    return True
            return False
        
        else:
            raise ValueError(f"未知检测方法：{method}")
    
    def _trigger_alarm(self,
                      state: NDArray,
                      timestamp: float) -> None:
        """
        触发告警
        
        参数:
            state: 状态向量
            timestamp: 时间戳
        """
        print(f"[ALARM] {timestamp}: 检测到异常状态")
        # 实际应用中可以发送通知、记录日志等
    
    def get_statistics(self) -> Dict[str, float]:
        """
        获取统计信息
        
        返回:
            统计信息字典
        """
        if len(self.state_buffer) < 2:
            return {}
        
        states = np.array([s for _, s in self.state_buffer])
        
        return {
            'mean': np.mean(states, axis=0),
            'std': np.std(states, axis=0),
            'min': np.min(states, axis=0),
            'max': np.max(states, axis=0),
            'samples': len(states)
        }
    
    def get_sampling_rate(self) -> float:
        """获取实际采样率"""
        if len(self.state_buffer) < 2:
            return 0.0
        
        timestamps = np.array([t for t, _ in self.state_buffer])
        time_span = (timestamps[-1] - timestamps[0]) / 1e9  # 转换为秒
        
        if time_span > 0:
            return len(timestamps) / time_span
        return 0.0
    
    def add_callback(self, callback: Callable) -> None:
        """添加回调函数"""
        self.callbacks.append(callback)
    
    def __repr__(self) -> str:
        actual_rate = self.get_sampling_rate()
        return f"StateMonitor(rate={actual_rate:.1f}Hz, samples={len(self.state_buffer)})"


@dataclass
class AdaptiveController:
    """
    自适应调节器
    
    属性:
        adaptation_rate: 自适应速率
        perturbation_model: 扰动模型
        policy: 控制策略
    
    方法:
        respond_to_perturbation(): 响应扰动
        learn(): 学习
        optimize(): 优化
    """
    
    adaptation_rate: float = 0.1
    perturbation_model: Optional[Callable] = None
    policy: str = 'adaptive'  # adaptive, robust, optimal
    perturbation_history: List[Dict] = field(default_factory=list)
    
    def respond(self,
               perturbation: NDArray,
               current_state: NDArray,
               system_model: Optional[Callable] = None) -> NDArray:
        """
        响应扰动
        
        参数:
            perturbation: 扰动向量
            current_state: 当前状态
            system_model: 系统模型
        
        返回:
            补偿控制量
        """
        # 记录扰动
        self.perturbation_history.append({
            'perturbation': perturbation.copy(),
            'state': current_state.copy(),
            'timestamp': time.time()
        })
        
        # 保持历史记录长度
        if len(self.perturbation_history) > 1000:
            self.perturbation_history = self.perturbation_history[-1000:]
        
        if self.policy == 'adaptive':
            return self._adaptive_response(perturbation, system_model)
        elif self.policy == 'robust':
            return self._robust_response(perturbation)
        else:
            return self._optimal_response(perturbation, current_state)
    
    def _adaptive_response(self,
                          perturbation: NDArray,
                          model: Optional[Callable]) -> NDArray:
        """自适应响应"""
        if len(self.perturbation_history) < 100:
            # 默认响应
            return -0.1 * perturbation
        
        # 基于历史数据学习
        X = np.array([p['perturbation'] for p in self.perturbation_history[-100:]])
        y = np.array([p['state'] for p in self.perturbation_history[-100:]])
        
        # 简单线性回归
        try:
            weights = np.linalg.pinv(X) @ y
            response = -weights @ perturbation
        except:
            response = -0.1 * perturbation
        
        return response
    
    def _robust_response(self,
                        perturbation: NDArray) -> NDArray:
        """鲁棒响应"""
        # 使用高增益抑制扰动
        gain = 1.0 + self.adaptation_rate * len(self.perturbation_history) / 100
        return -gain * perturbation
    
    def _optimal_response(self,
                         perturbation: NDArray,
                         state: NDArray) -> NDArray:
        """最优响应"""
        # 最小化代价函数
        def cost(response):
            new_state = state + perturbation + response
            return np.sum(new_state**2) + 0.1 * np.sum(response**2)
        
        # 优化求解
        result = minimize(cost, np.zeros_like(perturbation), method='BFGS')
        return result.x
    
    def learn(self,
             training_data: List[Tuple[NDArray, NDArray]],
             epochs: int = 100) -> float:
        """
        学习最优响应策略
        
        参数:
            training_data: 训练数据 [(perturbation, optimal_response), ...]
            epochs: 训练轮数
        
        返回:
            最终损失
        """
        # 简化实现：使用最小二乘法
        if len(training_data) < 10:
            return 0.0
        
        X = np.array([x for x, _ in training_data])
        y = np.array([y for _, y in training_data])
        
        # 线性回归
        try:
            weights = np.linalg.pinv(X) @ y
            
            # 计算损失
            predictions = X @ weights
            loss = np.mean((predictions - y)**2)
            
            return loss
        except:
            return float('inf')
    
    def optimize(self,
                performance_history: List[float]) -> None:
        """
        优化自适应速率
        
        参数:
            performance_history: 性能历史
        """
        if len(performance_history) < 10:
            return
        
        # 分析性能趋势
        recent_perf = np.mean(performance_history[-10:])
        old_perf = np.mean(performance_history[:-10])
        
        if recent_perf > old_perf:
            # 性能提升，保持当前速率
            pass
        else:
            # 性能下降，调整速率
            self.adaptation_rate *= 1.1
        
        # 限制速率范围
        self.adaptation_rate = np.clip(self.adaptation_rate, 0.01, 1.0)
    
    def __repr__(self) -> str:
        return f"AdaptiveController(policy={self.policy}, rate={self.adaptation_rate:.3f})"


@dataclass
class ChaosManager:
    """
    混沌系统总管理器
    
    属性:
        lyapunov_exponents: Lyapunov 指数
        attractor: 吸引子
        bifurcation_params: 分岔参数
    
    方法:
        analyze_chaos(): 分析混沌
        predict(): 预测
        control(): 控制
    """
    
    lyapunov_exponents: Optional[NDArray] = None
    attractor: Optional[str] = None
    bifurcation_params: Dict[str, float] = field(default_factory=dict)
    equilibrium: Optional[DynamicEquilibrium] = None
    monitor: Optional[StateMonitor] = None
    controller: Optional[AdaptiveController] = None
    
    def __post_init__(self):
        """初始化后处理"""
        if self.equilibrium is None:
            self.equilibrium = DynamicEquilibrium()
        if self.monitor is None:
            self.monitor = StateMonitor.create_monitor()
        if self.controller is None:
            self.controller = AdaptiveController()
    
    @classmethod
    def create_lorenz_system(cls,
                            sigma: float = 10.0,
                            rho: float = 28.0,
                            beta: float = 8/3) -> 'ChaosManager':
        """
        创建 Lorenz 系统管理器
        
        参数:
            sigma: Prandtl 数
            rho: Rayleigh 数
            beta: 几何参数
        
        返回:
            ChaosManager 对象
        """
        manager = cls()
        manager.bifurcation_params = {
            'sigma': sigma,
            'rho': rho,
            'beta': beta
        }
        manager.attractor = 'lorenz'
        
        return manager
    
    def lorenz_equations(self,
                        state: NDArray,
                        t: float = 0.0) -> NDArray:
        """
        Lorenz 方程
        
        参数:
            state: 状态向量 [x, y, z]
            t: 时间
        
        返回:
            状态导数
        """
        sigma = self.bifurcation_params.get('sigma', 10.0)
        rho = self.bifurcation_params.get('rho', 28.0)
        beta = self.bifurcation_params.get('beta', 8/3)
        
        x, y, z = state
        
        dx = sigma * (y - x)
        dy = x * (rho - z) - y
        dz = x * y - beta * z
        
        return np.array([dx, dy, dz])
    
    def compute_lyapunov_exponents(self,
                                  trajectory: NDArray,
                                  dt: float) -> NDArray:
        """
        计算 Lyapunov 指数
        
        参数:
            trajectory: 系统轨迹
            dt: 时间步长
        
        返回:
            Lyapunov 指数数组
        """
        n_steps, n_dims = trajectory.shape
        
        # 简化实现：使用 Wolf 算法
        exponents = np.zeros(n_dims)
        
        for i in range(n_dims):
            delta_0 = 1e-8
            delta_t_list = []
            
            for t in range(0, n_steps - 100, 100):
                # 初始扰动
                perturbed = trajectory[t].copy()
                perturbed[i] += delta_0
                
                # 演化 (简化：假设线性演化)
                evolved_0 = trajectory[min(t + 100, n_steps - 1)]
                
                # 计算增长率
                delta = np.linalg.norm(evolved_0 - perturbed)
                if delta > delta_0:
                    delta_t_list.append(np.log(delta / delta_0))
            
            if delta_t_list:
                exponents[i] = np.mean(delta_t_list) / (100 * dt)
        
        self.lyapunov_exponents = exponents
        
        return exponents
    
    def is_chaotic(self) -> bool:
        """判断系统是否混沌"""
        if self.lyapunov_exponents is None:
            return False
        
        # 存在正 Lyapunov 指数
        return np.any(self.lyapunov_exponents > 0)
    
    def analyze_chaos(self,
                     trajectory: NDArray,
                     dt: float) -> Dict[str, Any]:
        """
        分析混沌特性
        
        参数:
            trajectory: 轨迹
            dt: 时间步长
        
        返回:
            分析结果
        """
        # 计算 Lyapunov 指数
        lyap = self.compute_lyapunov_exponents(trajectory, dt)
        
        # Kaplan-Yorke 维数
        if self.is_chaotic():
            sorted_lyap = np.sort(lyap)[::-1]
            cumsum = np.cumsum(sorted_lyap)
            
            j = np.searchsorted(cumsum > 0, True)
            if j < len(sorted_lyap) - 1:
                ky_dimension = j + cumsum[j] / abs(sorted_lyap[j+1])
            else:
                ky_dimension = len(sorted_lyap)
        else:
            ky_dimension = 0.0
        
        return {
            'lyapunov_exponents': lyap,
            'is_chaotic': self.is_chaotic(),
            'max_lyapunov': np.max(lyap),
            'kaplan_yorke_dimension': ky_dimension
        }
    
    def predict(self,
               initial_state: NDArray,
               time_span: Tuple[float, float],
               n_steps: int = 1000) -> NDArray:
        """
        预测系统演化
        
        参数:
            initial_state: 初始状态
            time_span: 时间范围
            n_steps: 步数
        
        返回:
            预测轨迹
        """
        t0, tf = time_span
        dt = (tf - t0) / n_steps
        
        trajectory = np.zeros((n_steps, len(initial_state)))
        trajectory[0] = initial_state
        
        for i in range(1, n_steps):
            # 使用 RK4 方法
            k1 = self.lorenz_equations(trajectory[i-1])
            k2 = self.lorenz_equations(trajectory[i-1] + 0.5*dt*k1)
            k3 = self.lorenz_equations(trajectory[i-1] + 0.5*dt*k2)
            k4 = self.lorenz_equations(trajectory[i-1] + dt*k3)
            
            trajectory[i] = trajectory[i-1] + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
        
        return trajectory
    
    def control(self,
               current_state: NDArray,
               target_state: NDArray,
               dt: float) -> NDArray:
        """
        控制混沌系统
        
        参数:
            current_state: 当前状态
            target_state: 目标状态
            dt: 时间步长
        
        返回:
            控制输入
        """
        # 使用 OGY 方法 (简化)
        if self.equilibrium and self.equilibrium.equilibrium_point is not None:
            control = self.equilibrium.maintain_equilibrium(current_state, dt)[0]
        else:
            # 反馈控制
            error = target_state - current_state
            control = -self.controller.adaptation_rate * error
        
        return control
    
    def monitor_state(self,
                     state: NDArray,
                     timestamp: Optional[float] = None) -> None:
        """
        监控状态
        
        参数:
            state: 状态向量
            timestamp: 时间戳
        """
        if self.monitor:
            self.monitor.sample(state, timestamp)
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        stats = {}
        
        if self.lyapunov_exponents is not None:
            stats['lyapunov'] = self.lyapunov_exponents
            stats['is_chaotic'] = self.is_chaotic()
        
        if self.monitor:
            stats['monitor'] = self.monitor.get_statistics()
        
        if self.controller:
            stats['controller'] = {
                'policy': self.controller.policy,
                'adaptation_rate': self.controller.adaptation_rate
            }
        
        return stats
    
    def __repr__(self) -> str:
        chaos_status = "chaotic" if self.is_chaotic() else "regular"
        return f"ChaosManager(attractor={self.attractor}, status={chaos_status})"
