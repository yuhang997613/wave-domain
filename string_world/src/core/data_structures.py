"""
弦理论模拟世界 - 核心数据结构模块

本模块包含系统使用的核心数据结构:
- ComplexTensor: 复数张量
- QuantumState: 量子态
- TopologyGraph: 拓扑图
- PulseSequence: 脉冲序列
- StringState: 弦状态
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Union, Any
import numpy as np
from numpy.typing import NDArray, ArrayLike


@dataclass
class ComplexTensor:
    """
    复数张量类，用于表示量子态和波函数
    
    属性:
        data: 复数数组
        shape: 张量形状
        dtype: 数据类型 (默认为 complex128)
    
    方法:
        norm(): 计算张量的范数
        normalize(): 归一化张量
        tensor_product(other): 计算张量积
        partial_trace(axes): 计算偏迹
        evolve(hamiltonian, dt): 时间演化
    """
    
    data: NDArray[np.complex128]
    shape: Tuple[int, ...] = field(init=False)
    dtype: np.dtype = field(default=np.complex128, init=False)
    
    def __post_init__(self):
        """初始化后处理"""
        self.data = np.array(self.data, dtype=self.dtype)
        self.shape = self.data.shape
        
        # 验证数据类型
        if not np.iscomplexobj(self.data):
            # 如果是实数数组，转换为复数
            self.data = self.data.astype(self.dtype)
    
    @classmethod
    def from_array(cls, data: ArrayLike) -> 'ComplexTensor':
        """从数组创建复数张量"""
        data = np.array(data, dtype=np.complex128)
        return cls(data=data)
    
    @classmethod
    def zeros(cls, shape: Tuple[int, ...]) -> 'ComplexTensor':
        """创建零张量"""
        return cls(data=np.zeros(shape, dtype=np.complex128))
    
    @classmethod
    def ones(cls, shape: Tuple[int, ...]) -> 'ComplexTensor':
        """创建一张量"""
        return cls(data=np.ones(shape, dtype=np.complex128))
    
    @classmethod
    def random(cls, shape: Tuple[int, ...], seed: Optional[int] = None) -> 'ComplexTensor':
        """创建随机复数张量"""
        if seed is not None:
            np.random.seed(seed)
        real = np.random.randn(*shape)
        imag = np.random.randn(*shape)
        data = real + 1j * imag
        return cls(data=data)
    
    @classmethod
    def identity(cls, size: int) -> 'ComplexTensor':
        """创建单位张量"""
        return cls(data=np.eye(size, dtype=np.complex128))
    
    def norm(self) -> float:
        """计算张量的 L2 范数"""
        return float(np.linalg.norm(self.data))
    
    def normalize(self) -> 'ComplexTensor':
        """返回归一化的张量"""
        n = self.norm()
        if n > 0:
            return ComplexTensor(data=self.data / n)
        return self.copy()
    
    def copy(self) -> 'ComplexTensor':
        """深拷贝"""
        return ComplexTensor(data=self.data.copy())
    
    def tensor_product(self, other: 'ComplexTensor') -> 'ComplexTensor':
        """
        计算张量积 (Kronecker 积)
        
        参数:
            other: 另一个张量
        
        返回:
            张量积结果
        """
        result = np.kron(self.data, other.data)
        return ComplexTensor(data=result)
    
    def partial_trace(self, axes: Tuple[int, ...]) -> 'ComplexTensor':
        """
        计算偏迹 (部分迹)
        
        参数:
            axes: 要追踪的轴
        
        返回:
            偏迹结果
        """
        # 简化实现，完整实现需要更复杂的张量网络操作
        result = np.trace(self.data, axis1=axes[0], axis2=axes[1]) if len(axes) >= 2 else self.data
        return ComplexTensor(data=result)
    
    def evolve(self, hamiltonian: 'ComplexTensor', dt: float) -> 'ComplexTensor':
        """
        在哈密顿量作用下进行时间演化
        
        使用 Cayley 格式保证幺正性:
        ψ(t+dt) = (1 - iHdt/2)^{-1} (1 + iHdt/2) ψ(t)
        
        参数:
            hamiltonian: 哈密顿量算符
            dt: 时间步长
        
        返回:
            演化后的张量
        """
        I = np.eye(self.data.shape[0], dtype=np.complex128)
        H = hamiltonian.data
        h_dt = H * dt / 2
        
        # Cayley 格式
        lhs = I - 1j * h_dt
        rhs = (I + 1j * h_dt) @ self.data
        
        # 求解线性方程组
        try:
            evolved = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            # 如果奇异，使用矩阵指数
            from scipy.linalg import expm
            U = expm(-1j * H * dt)
            evolved = U @ self.data
        
        return ComplexTensor(data=evolved)
    
    def conjugate(self) -> 'ComplexTensor':
        """复共轭"""
        return ComplexTensor(data=np.conjugate(self.data))
    
    def transpose(self) -> 'ComplexTensor':
        """转置"""
        return ComplexTensor(data=self.data.T)
    
    def dagger(self) -> 'ComplexTensor':
        """厄米共轭 (转置 + 复共轭)"""
        return ComplexTensor(data=self.data.conj().T)
    
    def inner_product(self, other: 'ComplexTensor') -> complex:
        """计算内积"""
        return np.vdot(self.data.flatten(), other.data.flatten())
    
    def outer_product(self, other: 'ComplexTensor') -> 'ComplexTensor':
        """计算外积"""
        result = np.outer(self.data.flatten(), other.data.flatten().conj())
        result = result.reshape(self.shape + other.shape)
        return ComplexTensor(data=result)
    
    def __add__(self, other: 'ComplexTensor') -> 'ComplexTensor':
        """加法"""
        return ComplexTensor(data=self.data + other.data)
    
    def __sub__(self, other: 'ComplexTensor') -> 'ComplexTensor':
        """减法"""
        return ComplexTensor(data=self.data - other.data)
    
    def __mul__(self, scalar: Union[float, complex]) -> 'ComplexTensor':
        """数乘"""
        return ComplexTensor(data=self.data * scalar)
    
    def __rmul__(self, scalar: Union[float, complex]) -> 'ComplexTensor':
        """右数乘"""
        return self.__mul__(scalar)
    
    def __matmul__(self, other: 'ComplexTensor') -> 'ComplexTensor':
        """矩阵乘法"""
        result = self.data @ other.data
        return ComplexTensor(data=result)
    
    def __neg__(self) -> 'ComplexTensor':
        """负号"""
        return ComplexTensor(data=-self.data)
    
    def __getitem__(self, key: Any) -> 'ComplexTensor':
        """索引"""
        return ComplexTensor(data=self.data[key])
    
    def __setitem__(self, key: Any, value: 'ComplexTensor'):
        """设置索引"""
        self.data[key] = value.data
    
    def to_numpy(self) -> NDArray[np.complex128]:
        """转换为 numpy 数组"""
        return self.data.copy()
    
    def __repr__(self) -> str:
        return f"ComplexTensor(shape={self.shape}, norm={self.norm():.6f})"


@dataclass
class QuantumState:
    """
    量子态类，表示量子系统的状态
    
    属性:
        state_vector: 态向量 (复数张量)
        basis: 基矢类型 ('position', 'momentum', 'energy')
        timestamp: 时间戳
    
    方法:
        measure(observable): 测量
        entangle_with(other): 与另一个态纠缠
        fidelity(other): 计算保真度
        to_density_matrix(): 转换为密度矩阵
    """
    
    state_vector: ComplexTensor
    basis: str = 'position'
    timestamp: float = field(default_factory=lambda: 0.0)
    
    def __post_init__(self):
        """初始化后处理"""
        # 归一化态矢量
        self.state_vector = self.state_vector.normalize()
    
    @classmethod
    def from_vector(cls, 
                   vector: ArrayLike, 
                   basis: str = 'position') -> 'QuantumState':
        """从向量创建量子态"""
        state_vec = ComplexTensor.from_array(vector)
        return cls(state_vector=state_vec, basis=basis)
    
    @classmethod
    def ground_state(cls, n_levels: int = 2) -> 'QuantumState':
        """创建基态"""
        vector = np.zeros(n_levels, dtype=np.complex128)
        vector[0] = 1.0
        return cls.from_vector(vector, basis='energy')
    
    @classmethod
    def excited_state(cls, n: int, n_levels: int = 2) -> 'QuantumState':
        """创建激发态"""
        vector = np.zeros(n_levels, dtype=np.complex128)
        if n < n_levels:
            vector[n] = 1.0
        return cls.from_vector(vector, basis='energy')
    
    @classmethod
    def superposition(cls, 
                     states: List['QuantumState'], 
                     coefficients: Optional[List[complex]] = None) -> 'QuantumState':
        """
        创建叠加态
        
        参数:
            states: 量子态列表
            coefficients: 叠加系数 (默认为等权重)
        """
        if coefficients is None:
            coefficients = [1.0 / np.sqrt(len(states))] * len(states)
        
        # 验证系数归一化
        norm_sq = sum(abs(c)**2 for c in coefficients)
        coefficients = [c / np.sqrt(norm_sq) for c in coefficients]
        
        # 叠加
        result_state = states[0].state_vector * coefficients[0]
        for state, coef in zip(states[1:], coefficients[1:]):
            result_state = result_state + state.state_vector * coef
        
        return cls(state_vector=result_state, basis=states[0].basis)
    
    def measure(self, observable: 'Observable') -> 'MeasurementResult':
        """
        对可观测量进行测量
        
        参数:
            observable: 可观测量算符
        
        返回:
            测量结果
        """
        # 获取本征值和本征态
        eigenvalues, eigenstates = observable.diagonalize()
        
        # 计算投影概率
        probabilities = []
        for eigenstate in eigenstates:
            amp = eigenstate.inner_product(self.state_vector)
            prob = abs(amp)**2
            probabilities.append(prob)
        
        # 归一化概率
        probabilities = np.array(probabilities)
        probabilities /= probabilities.sum()
        
        # 随机选择测量结果
        outcome_idx = np.random.choice(len(eigenvalues), p=probabilities)
        outcome = eigenvalues[outcome_idx]
        
        # 坍缩后的状态
        collapsed_state = eigenstates[outcome_idx].copy()
        
        return MeasurementResult(
            observable=observable,
            outcome=outcome,
            probability=probabilities[outcome_idx],
            collapsed_state=self.__class__(
                state_vector=collapsed_state,
                basis=self.basis
            )
        )
    
    def entangle_with(self, other: 'QuantumState') -> 'QuantumState':
        """
        与另一个量子态纠缠 (创建直积态)
        
        参数:
            other: 另一个量子态
        
        返回:
            纠缠态
        """
        entangled_vector = self.state_vector.tensor_product(other.state_vector)
        return QuantumState(
            state_vector=entangled_vector,
            basis=f"{self.basis}_tensor_{other.basis}"
        )
    
    def fidelity(self, other: 'QuantumState') -> float:
        """
        计算与另一个量子态的保真度
        
        F = |⟨ψ|φ⟩|²
        
        参数:
            other: 另一个量子态
        
        返回:
            保真度 (0 到 1 之间)
        """
        inner = self.state_vector.inner_product(other.state_vector)
        return abs(inner)**2
    
    def to_density_matrix(self) -> 'DensityMatrix':
        """转换为密度矩阵"""
        # ρ = |ψ⟩⟨ψ|
        outer = self.state_vector.outer_product(self.state_vector)
        return DensityMatrix(matrix=outer)
    
    def reduce(self, subsystem_dims: Tuple[int, ...]) -> 'QuantumState':
        """
        对复合系统进行部分求迹，得到约化密度矩阵对应的态
        
        参数:
            subsystem_dims: 子系统的维度
        
        返回:
            约化后的量子态
        """
        # 简化实现
        reduced_vector = self.state_vector.partial_trace((0, 1))
        return QuantumState(
            state_vector=reduced_vector,
            basis=f"reduced_{self.basis}"
        )
    
    def evolve(self, hamiltonian: ComplexTensor, dt: float) -> 'QuantumState':
        """
        时间演化
        
        参数:
            hamiltonian: 哈密顿量
            dt: 时间步长
        
        返回:
            演化后的量子态
        """
        evolved_vector = self.state_vector.evolve(hamiltonian, dt)
        return QuantumState(
            state_vector=evolved_vector,
            basis=self.basis,
            timestamp=self.timestamp + dt
        )
    
    def __repr__(self) -> str:
        return f"QuantumState(basis={self.basis}, norm={self.state_vector.norm():.6f})"


@dataclass
class MeasurementResult:
    """测量结果"""
    
    observable: Any  # 可观测量
    outcome: Any  # 测量结果值
    probability: float  # 得到该结果的概率
    collapsed_state: QuantumState  # 坍缩后的状态
    timestamp: float = field(default_factory=lambda: 0.0)
    
    def __repr__(self) -> str:
        return f"MeasurementResult(outcome={self.outcome}, probability={self.probability:.6f})"


@dataclass
class DensityMatrix:
    """密度矩阵类"""
    
    matrix: ComplexTensor
    
    def __post_init__(self):
        """验证密度矩阵性质"""
        # 验证厄米性
        assert np.allclose(self.matrix.data, self.matrix.data.conj().T), \
            "密度矩阵必须是厄米的"
        
        # 验证迹为 1
        trace = np.trace(self.matrix.data)
        assert np.isclose(trace, 1.0), f"密度矩阵的迹必须为 1, 当前为 {trace}"
    
    def purity(self) -> float:
        """计算纯度 Tr(ρ²)"""
        rho_sq = self.matrix @ self.matrix
        return float(np.real(np.trace(rho_sq.data)))
    
    def von_neumann_entropy(self) -> float:
        """计算冯·诺依曼熵"""
        from scipy.linalg import eigvalsh
        eigenvalues = eigvalsh(self.matrix.data)
        # 过滤掉接近 0 的本征值
        eigenvalues = eigenvalues[eigenvalues > 1e-10]
        return float(-np.sum(eigenvalues * np.log(eigenvalues)))
    
    def __repr__(self) -> str:
        purity = self.purity()
        return f"DensityMatrix(purity={purity:.6f})"


# 延迟导入以避免循环依赖
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .operators import Observable
