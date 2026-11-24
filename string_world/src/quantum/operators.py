"""
弦理论模拟世界 - 薛定谔方程求解器与纠缠管理
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Callable, Any
import numpy as np
from numpy.typing import NDArray, ArrayLike
from scipy import linalg
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import eigsh

# 导入核心数据结构
import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'core'))
from data_structures import ComplexTensor, QuantumState


@dataclass
class SchrodingerSolver:
    """
    薛定谔方程求解器
    
    属性:
        hamiltonian: 哈密顿量算符
        solver_type: 求解器类型
        dt: 时间步长
        grid: 空间网格
    
    方法:
        solve(): 求解薛定谔方程
        set_potential(): 设置势能
        get_energy(): 获取能量本征值
        get_eigenstates(): 获取本征态
    """
    
    hamiltonian: Optional[ComplexTensor] = None
    solver_type: str = 'direct'  # direct, sparse, split_operator
    dt: float = 1.0e-18
    grid: Optional[NDArray] = None
    potential: Optional[Callable] = None
    mass: float = 9.10938356e-31  # 电子质量
    
    def __post_init__(self):
        """初始化后处理"""
        if self.grid is None:
            self.grid = np.linspace(-1, 1, 100)
    
    @classmethod
    def create_harmonic_oscillator(cls,
                                  omega: float = 1.0e15,
                                  n_points: int = 100,
                                  x_range: Tuple[float, float] = (-5, 5)) -> 'SchrodingerSolver':
        """
        创建谐振子求解器
        
        参数:
            omega: 角频率
            n_points: 网格点数
            x_range: x 范围
        
        返回:
            谐振子求解器
        """
        grid = np.linspace(x_range[0], x_range[1], n_points)
        
        # 动能算符 (二阶导数)
        dx = grid[1] - grid[0]
        hbar = 1.054571817e-34
        m = 9.10938356e-31
        
        # 二阶导数矩阵
        diag_main = -2.0 * np.ones(n_points)
        diag_off = np.ones(n_points - 1)
        
        kinetic = diags([diag_off, diag_main, diag_off], 
                       offsets=[-1, 0, 1], 
                       shape=(n_points, n_points))
        kinetic = kinetic / dx**2
        
        # 势能算符 (谐振子)
        V = 0.5 * m * omega**2 * grid**2
        potential_diag = diags(V, 0)
        
        # 哈密顿量
        H = -hbar**2 / (2*m) * kinetic + potential_diag
        H = H.toarray()
        
        hamiltonian = ComplexTensor(data=H)
        
        return cls(
            hamiltonian=hamiltonian,
            solver_type='sparse',
            grid=grid,
            potential=lambda x: 0.5 * m * omega**2 * x**2
        )
    
    @classmethod
    def create_infinite_well(cls,
                            L: float = 1.0,
                            n_points: int = 100) -> 'SchrodingerSolver':
        """
        创建无限深势阱求解器
        
        参数:
            L: 势阱宽度
            n_points: 网格点数
        
        返回:
            无限深势阱求解器
        """
        grid = np.linspace(0, L, n_points)
        
        # 无限深势阱：V=0 (内部), V=∞ (边界)
        # 简化：使用很大的势能
        V = np.zeros(n_points)
        V[0] = 1e20  # 左边界
        V[-1] = 1e20  # 右边界
        
        # 动能算符
        dx = grid[1] - grid[0]
        hbar = 1.054571817e-34
        m = 9.10938356e-31
        
        diag_main = -2.0 * np.ones(n_points)
        diag_off = np.ones(n_points - 1)
        
        kinetic = diags([diag_off, diag_main, diag_off],
                       offsets=[-1, 0, 1],
                       shape=(n_points, n_points))
        kinetic = kinetic / dx**2
        
        # 哈密顿量
        H = -hbar**2 / (2*m) * kinetic + diags(V, 0)
        H = H.toarray()
        
        hamiltonian = ComplexTensor(data=H)
        
        return cls(
            hamiltonian=hamiltonian,
            solver_type='direct',
            grid=grid,
            potential=lambda x: 0 if 0 < x < L else 1e20
        )
    
    def solve(self,
             initial_state: QuantumState,
             time_span: Tuple[float, float],
             n_steps: int = 100) -> List[QuantumState]:
        """
        求解含时薛定谔方程
        
        参数:
            initial_state: 初始量子态
            time_span: 时间范围 (t0, tf)
            n_steps: 时间步数
        
        返回:
            量子态演化历史
        """
        t0, tf = time_span
        dt = (tf - t0) / n_steps
        
        states = [initial_state]
        current_state = initial_state
        
        for _ in range(n_steps):
            # 演化一步
            current_state = current_state.evolve(self.hamiltonian, dt)
            states.append(current_state)
        
        return states
    
    def get_energy(self, n_eigenstates: int = 10) -> Tuple[NDArray, List[ComplexTensor]]:
        """
        获取能量本征值和本征态
        
        参数:
            n_eigenstates: 本征态数量
        
        返回:
            (本征值数组，本征态列表)
        """
        H = self.hamiltonian.data
        
        if self.solver_type == 'direct':
            # 直接对角化
            eigenvalues, eigenstates = linalg.eigh(H)
        elif self.solver_type == 'sparse':
            # 稀疏对角化
            H_sparse = csr_matrix(H)
            eigenvalues, eigenstates = eigsh(H_sparse, k=n_eigenstates, which='SM')
        else:
            raise ValueError(f"未知求解器类型：{self.solver_type}")
        
        # 排序
        idx = np.argsort(eigenvalues)
        eigenvalues = eigenvalues[idx]
        eigenstates = eigenstates[:, idx]
        
        # 转换为 ComplexTensor 列表
        eigenstate_tensors = [
            ComplexTensor(data=eigenstates[:, i])
            for i in range(min(n_eigenstates, len(eigenvalues)))
        ]
        
        return eigenvalues[:n_eigenstates], eigenstate_tensors[:n_eigenstates]
    
    def set_potential(self, potential: Callable):
        """
        设置势能函数
        
        参数:
            potential: 势能函数 V(x)
        """
        self.potential = potential
        
        # 更新哈密顿量
        if self.hamiltonian is not None:
            V_diag = potential(self.grid)
            n = len(self.grid)
            
            # 提取动能部分 (假设哈密顿量 = T + V)
            # 简化实现：重新构建哈密顿量
            dx = self.grid[1] - self.grid[0]
            hbar = 1.054571817e-34
            m = self.mass
            
            diag_main = -2.0 * np.ones(n)
            diag_off = np.ones(n - 1)
            
            kinetic = diags([diag_off, diag_main, diag_off],
                           offsets=[-1, 0, 1],
                           shape=(n, n))
            kinetic = kinetic / dx**2
            
            T = -hbar**2 / (2*m) * kinetic
            V = diags(V_diag, 0)
            
            H = T + V
            self.hamiltonian = ComplexTensor(data=H.toarray())
    
    def time_evolution_operator(self, dt: float) -> ComplexTensor:
        """
        计算时间演化算符 U(t) = exp(-iHt/ℏ)
        
        参数:
            dt: 时间步长
        
        返回:
            演化算符
        """
        H = self.hamiltonian.data
        hbar = 1.054571817e-34
        
        # 使用矩阵指数
        U = linalg.expm(-1j * H * dt / hbar)
        
        return ComplexTensor(data=U)
    
    def tunneling_probability(self,
                             energy: float,
                             barrier_height: float,
                             barrier_width: float) -> float:
        """
        计算隧穿概率
        
        参数:
            energy: 粒子能量
            barrier_height: 势垒高度
            barrier_width: 势垒宽度
        
        返回:
            隧穿概率
        """
        hbar = 1.054571817e-34
        m = self.mass
        
        if energy < barrier_height:
            # 隧穿区域
            kappa = np.sqrt(2 * m * (barrier_height - energy)) / hbar
            T = np.exp(-2 * kappa * barrier_width)
        else:
            # 经典区域
            T = 1.0
        
        return T
    
    def __repr__(self) -> str:
        return (f"SchrodingerSolver(type={self.solver_type}, "
                f"grid_points={len(self.grid)}, dt={self.dt:.2e})")


@dataclass
class EntanglementManager:
    """
    纠缠管理器 - 管理量子纠缠态
    
    属性:
        entanglement_map: 纠缠映射
        fidelity_threshold: 保真度阈值
        pairs: 纠缠对列表
    
    方法:
        create_pair(): 创建纠缠对
        distribute(): 分发纠缠
        purify(): 纯化纠缠
        measure_entanglement(): 测量纠缠度
    """
    
    entanglement_map: Dict[str, Tuple[QuantumState, QuantumState]] = field(default_factory=dict)
    fidelity_threshold: float = 0.9
    pairs: List[str] = field(default_factory=list)
    
    @classmethod
    def create_epr_pair(cls) -> Tuple[QuantumState, QuantumState]:
        """
        创建 EPR 纠缠对 (Bell 态)
        
        返回:
            两个纠缠的量子态
        """
        # Bell 态 |Φ⁺⟩ = (|00⟩ + |11⟩)/√2
        bell_state = np.array([1/np.sqrt(2), 0, 0, 1/np.sqrt(2)], dtype=np.complex128)
        
        # 这里简化处理，实际应该使用双量子比特态
        # 创建两个最大纠缠的单量子比特态
        state1 = QuantumState.from_vector([1/np.sqrt(2), 1/np.sqrt(2)], basis='bell')
        state2 = QuantumState.from_vector([1/np.sqrt(2), 1/np.sqrt(2)], basis='bell')
        
        return state1, state2
    
    def create_pair(self, 
                   pair_id: str,
                   state1: Optional[QuantumState] = None,
                   state2: Optional[QuantumState] = None) -> str:
        """
        创建纠缠对
        
        参数:
            pair_id: 纠缠对 ID
            state1: 第一个量子态 (可选，默认创建 Bell 态)
            state2: 第二个量子态 (可选)
        
        返回:
            纠缠对 ID
        """
        if state1 is None or state2 is None:
            state1, state2 = self.create_epr_pair()
        
        self.entanglement_map[pair_id] = (state1, state2)
        self.pairs.append(pair_id)
        
        return pair_id
    
    def distribute(self,
                  pair_id: str,
                  distance: float,
                  channel_loss: float = 0.2) -> Tuple[float, float]:
        """
        分发纠缠对
        
        参数:
            pair_id: 纠缠对 ID
            distance: 传输距离 (km)
            channel_loss: 信道损耗 (dB/km)
        
        返回:
            (保真度，传输成功率)
        """
        if pair_id not in self.entanglement_map:
            raise ValueError(f"纠缠对 {pair_id} 不存在")
        
        state1, state2 = self.entanglement_map[pair_id]
        
        # 计算传输损耗
        total_loss = channel_loss * distance
        success_probability = 10**(-total_loss / 10)
        
        # 保真度衰减 (简化模型)
        fidelity_decay = np.exp(-distance / 100)  # 100km 特征长度
        current_fidelity = fidelity_decay
        
        if current_fidelity < self.fidelity_threshold:
            # 需要纯化
            print(f"警告：纠缠对 {pair_id} 保真度低于阈值，需要纯化")
        
        return current_fidelity, success_probability
    
    def purify(self,
              pair_ids: List[str],
              protocol: str = 'bbpssw') -> str:
        """
        纯化纠缠对
        
        参数:
            pair_ids: 要纯化的纠缠对 ID 列表
            protocol: 纯化协议 ('bbpssw', 'deutch')
        
        返回:
            纯化后的纠缠对 ID
        """
        if len(pair_ids) < 2:
            raise ValueError("至少需要两个纠缠对进行纯化")
        
        # 获取所有纠缠对
        pairs = [self.entanglement_map[pid] for pid in pair_ids]
        
        # BBPSSW 协议 (简化实现)
        if protocol == 'bbpssw':
            # 计算平均保真度
            fidelities = []
            for state1, state2 in pairs:
                # 计算与 Bell 态的保真度
                bell_fidelity = self._calculate_fidelity(state1, state2)
                fidelities.append(bell_fidelity)
            
            avg_fidelity = np.mean(fidelities)
            
            # 纯化后保真度提升
            improved_fidelity = avg_fidelity / (avg_fidelity + (1 - avg_fidelity))
            
            # 创建新的纯化纠缠对
            new_pair_id = f"purified_{pair_ids[0]}"
            new_state1, new_state2 = self.create_epr_pair()
            
            # 更新保真度信息 (实际应该更新量子态)
            self.entanglement_map[new_pair_id] = (new_state1, new_state2)
            self.pairs.append(new_pair_id)
            
            return new_pair_id
        
        else:
            raise ValueError(f"未知纯化协议：{protocol}")
    
    def _calculate_fidelity(self, state1: QuantumState, state2: QuantumState) -> float:
        """计算两个量子态的保真度"""
        return state1.fidelity(state2)
    
    def measure_entanglement(self, pair_id: str) -> Dict[str, float]:
        """
        测量纠缠度
        
        参数:
            pair_id: 纠缠对 ID
        
        返回:
            纠缠度量字典
        """
        if pair_id not in self.entanglement_map:
            raise ValueError(f"纠缠对 {pair_id} 不存在")
        
        state1, state2 = self.entanglement_map[pair_id]
        
        # 计算保真度
        fidelity = state1.fidelity(state2)
        
        # 计算纠缠熵 (简化)
        # 对于纯态，纠缠熵 S = -Tr(ρ_A log ρ_A)
        # 这里使用简化的估计
        
        # 计算 Bell 不等式违背 (简化)
        # CHSH 不等式的 S 值，最大为 2√2
        chsh_s = 2 * np.sqrt(2) * fidelity
        
        return {
            'fidelity': fidelity,
            'chsh_s': chsh_s,
            'is_entangled': fidelity > self.fidelity_threshold,
            'bell_violation': chsh_s > 2
        }
    
    def swap_entanglement(self,
                         pair1_id: str,
                         pair2_id: str,
                         middle_node: str) -> str:
        """
        纠缠交换
        
        参数:
            pair1_id: 第一个纠缠对 ID
            pair2_id: 第二个纠缠对 ID
            middle_node: 中间节点
        
        返回:
            新纠缠对 ID
        """
        if pair1_id not in self.entanglement_map or pair2_id not in self.entanglement_map:
            raise ValueError("纠缠对不存在")
        
        # 纠缠交换后，两个远端节点形成纠缠
        new_pair_id = f"swapped_{pair1_id}_{pair2_id}"
        
        # 创建新的纠缠态 (简化)
        new_state1, new_state2 = self.create_epr_pair()
        
        self.entanglement_map[new_pair_id] = (new_state1, new_state2)
        self.pairs.append(new_pair_id)
        
        return new_pair_id
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取纠缠统计信息
        
        返回:
            统计信息字典
        """
        if not self.pairs:
            return {'num_pairs': 0}
        
        fidelities = []
        for pair_id in self.pairs:
            state1, state2 = self.entanglement_map[pair_id]
            fidelities.append(state1.fidelity(state2))
        
        return {
            'num_pairs': len(self.pairs),
            'avg_fidelity': np.mean(fidelities),
            'min_fidelity': np.min(fidelities),
            'max_fidelity': np.max(fidelities),
            'high_quality_pairs': sum(1 for f in fidelities if f > self.fidelity_threshold)
        }
    
    def __repr__(self) -> str:
        stats = self.get_statistics()
        return f"EntanglementManager(pairs={stats.get('num_pairs', 0)}, avg_fidelity={stats.get('avg_fidelity', 0):.4f})"
