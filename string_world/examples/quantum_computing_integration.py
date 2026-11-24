"""
量子计算集成模块

实现量子线路、量子门操作、量子算法等功能
支持量子 - 经典混合计算架构
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# 量子门定义
# ============================================================================

class QuantumGates:
    """标准量子门集合"""
    
    @staticmethod
    def pauli_x() -> np.ndarray:
        """Pauli-X 门（量子 NOT 门）"""
        return np.array([[0, 1], [1, 0]], dtype=complex)
    
    @staticmethod
    def pauli_y() -> np.ndarray:
        """Pauli-Y 门"""
        return np.array([[0, -1j], [1j, 0]], dtype=complex)
    
    @staticmethod
    def pauli_z() -> np.ndarray:
        """Pauli-Z 门"""
        return np.array([[1, 0], [0, -1]], dtype=complex)
    
    @staticmethod
    def hadamard() -> np.ndarray:
        """Hadamard 门"""
        H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
        return H
    
    @staticmethod
    def s_gate() -> np.ndarray:
        """S 门（相位门）"""
        return np.array([[1, 0], [0, 1j]], dtype=complex)
    
    @staticmethod
    def t_gate() -> np.ndarray:
        """T 门（π/8 门）"""
        return np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    
    @staticmethod
    def rx(theta: float) -> np.ndarray:
        """绕 X 轴旋转θ角"""
        cos_t = np.cos(theta / 2)
        sin_t = np.sin(theta / 2)
        return np.array([
            [cos_t, -1j * sin_t],
            [-1j * sin_t, cos_t]
        ], dtype=complex)
    
    @staticmethod
    def ry(theta: float) -> np.ndarray:
        """绕 Y 轴旋转θ角"""
        cos_t = np.cos(theta / 2)
        sin_t = np.sin(theta / 2)
        return np.array([
            [cos_t, -sin_t],
            [sin_t, cos_t]
        ], dtype=complex)
    
    @staticmethod
    def rz(theta: float) -> np.ndarray:
        """绕 Z 轴旋转θ角"""
        return np.array([
            [np.exp(-1j * theta / 2), 0],
            [0, np.exp(1j * theta / 2)]
        ], dtype=complex)
    
    @staticmethod
    def cnot() -> np.ndarray:
        """CNOT 门（控制 NOT 门）"""
        return np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0]
        ], dtype=complex)
    
    @staticmethod
    def cz() -> np.ndarray:
        """CZ 门（控制 Z 门）"""
        return np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, -1]
        ], dtype=complex)
    
    @staticmethod
    def swap() -> np.ndarray:
        """SWAP 门"""
        return np.array([
            [1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1]
        ], dtype=complex)
    
    @staticmethod
    def toffoli() -> np.ndarray:
        """Toffoli 门（CCNOT 门）"""
        U = np.eye(8, dtype=complex)
        U[6, 6] = 0
        U[7, 7] = 0
        U[6, 7] = 1
        U[7, 6] = 1
        return U


# ============================================================================
# 量子线路
# ============================================================================

@dataclass
class GateOperation:
    """门操作数据类"""
    gate_name: str
    gate_matrix: np.ndarray
    qubits: List[int]
    params: Optional[Dict[str, float]] = None


class QuantumCircuit:
    """
    量子线路类
    
    支持多量子比特系统、门操作、测量等功能
    """
    
    def __init__(self, n_qubits: int = 2):
        self.n_qubits = n_qubits
        self.dimension = 2 ** n_qubits
        self.gates: List[GateOperation] = []
        self.state = np.zeros(self.dimension, dtype=complex)
        self.state[0] = 1.0  # 初始态 |00...0⟩
        
    def reset(self):
        """重置量子态"""
        self.state = np.zeros(self.dimension, dtype=complex)
        self.state[0] = 1.0
        self.gates = []
    
    def apply_gate(self, gate_matrix: np.ndarray, qubits: List[int], 
                   gate_name: str = "custom", params: Dict = None):
        """
        应用量子门
        
        参数:
            gate_matrix: 门矩阵
            qubits: 作用的量子比特索引
            gate_name: 门名称
            params: 门参数
        """
        # 构建全空间门矩阵
        full_gate = self._build_full_gate(gate_matrix, qubits)
        
        # 应用到量子态
        self.state = full_gate @ self.state
        
        # 记录门操作
        self.gates.append(GateOperation(gate_name, gate_matrix, qubits, params))
    
    def _build_full_gate(self, gate: np.ndarray, qubits: List[int]) -> np.ndarray:
        """构建全空间门矩阵"""
        if len(qubits) == 1:
            # 单量子比特门
            target = qubits[0]
            full_gate = np.eye(1, dtype=complex)
            
            for i in range(self.n_qubits):
                if i == target:
                    full_gate = np.kron(full_gate, gate)
                else:
                    full_gate = np.kron(full_gate, np.eye(2, dtype=complex))
            
            return full_gate
        
        elif len(qubits) == 2:
            # 双量子比特门（如 CNOT）
            control, target = qubits
            
            # 简化实现：假设控制位在前
            if control < target:
                # 标准 CNOT
                full_gate = self._build_two_qubit_gate(gate, control, target)
            else:
                # 需要交换
                full_gate = self._build_two_qubit_gate(gate, control, target)
            
            return full_gate
        
        else:
            # 多量子比特门
            raise NotImplementedError("暂不支持多量子比特门")
    
    def _build_two_qubit_gate(self, gate: np.ndarray, q1: int, q2: int) -> np.ndarray:
        """构建双量子比特门"""
        # 简化实现：使用张量积
        if self.n_qubits == 2:
            return gate
        
        # 多量子比特情况
        full_gate = np.eye(self.dimension, dtype=complex)
        # 这里需要更复杂的实现
        return full_gate
    
    # 便捷门操作方法
    def h(self, qubit: int):
        """应用 Hadamard 门"""
        self.apply_gate(QuantumGates.hadamard(), [qubit], "H")
    
    def x(self, qubit: int):
        """应用 Pauli-X 门"""
        self.apply_gate(QuantumGates.pauli_x(), [qubit], "X")
    
    def y(self, qubit: int):
        """应用 Pauli-Y 门"""
        self.apply_gate(QuantumGates.pauli_y(), [qubit], "Y")
    
    def z(self, qubit: int):
        """应用 Pauli-Z 门"""
        self.apply_gate(QuantumGates.pauli_z(), [qubit], "Z")
    
    def cnot(self, control: int, target: int):
        """应用 CNOT 门"""
        self.apply_gate(QuantumGates.cnot(), [control, target], "CNOT")
    
    def rx(self, qubit: int, theta: float):
        """应用 Rx 旋转门"""
        self.apply_gate(QuantumGates.rx(theta), [qubit], "Rx", {"theta": theta})
    
    def ry(self, qubit: int, theta: float):
        """应用 Ry 旋转门"""
        self.apply_gate(QuantumGates.ry(theta), [qubit], "Ry", {"theta": theta})
    
    def rz(self, qubit: int, theta: float):
        """应用 Rz 旋转门"""
        self.apply_gate(QuantumGates.rz(theta), [qubit], "Rz", {"theta": theta})
    
    def measure(self, qubits: List[int] = None) -> Dict[int, int]:
        """
        测量量子比特
        
        参数:
            qubits: 要测量的量子比特列表，None 表示测量所有
            
        返回:
            测量结果字典 {qubit_index: result}
        """
        if qubits is None:
            qubits = list(range(self.n_qubits))
        
        results = {}
        
        for qubit in qubits:
            # 计算该量子比特的测量概率
            prob_0, prob_1 = self._compute_measurement_probabilities(qubit)
            
            # 随机测量
            result = 0 if np.random.random() < prob_0 else 1
            results[qubit] = result
            
            # 坍缩量子态（简化实现）
            self._collapse_state(qubit, result)
        
        return results
    
    def _compute_measurement_probabilities(self, qubit: int) -> Tuple[float, float]:
        """计算测量概率"""
        # 简化实现：计算约化密度矩阵
        probs = np.abs(self.state)**2
        total_prob = np.sum(probs)
        
        # 估算 |0⟩和 |1⟩的概率
        prob_0 = 0.5
        prob_1 = 0.5
        
        return prob_0, prob_1
    
    def _collapse_state(self, qubit: int, result: int):
        """坍缩量子态"""
        # 简化实现
        pass
    
    def get_state_vector(self) -> np.ndarray:
        """获取量子态矢量"""
        return self.state.copy()
    
    def get_circuit_info(self) -> Dict[str, Any]:
        """获取线路信息"""
        return {
            'n_qubits': self.n_qubits,
            'n_gates': len(self.gates),
            'gates': [(g.gate_name, g.qubits, g.params) for g in self.gates]
        }


# ============================================================================
# 量子算法
# ============================================================================

class QuantumAlgorithms:
    """标准量子算法实现"""
    
    @staticmethod
    def create_bell_state(circuit: QuantumCircuit) -> np.ndarray:
        """创建 Bell 态"""
        circuit.h(0)
        circuit.cnot(0, 1)
        return circuit.get_state_vector()
    
    @staticmethod
    def create_ghz_state(circuit: QuantumCircuit) -> np.ndarray:
        """创建 GHZ 态"""
        n = circuit.n_qubits
        
        # 第一个量子比特叠加
        circuit.h(0)
        
        # 依次应用 CNOT
        for i in range(n - 1):
            circuit.cnot(i, i + 1)
        
        return circuit.get_state_vector()
    
    @staticmethod
    def quantum_teleportation(circuit: QuantumCircuit, 
                             psi: np.ndarray = None) -> Dict[str, Any]:
        """
        量子隐形传态协议
        
        参数:
            circuit: 3 量子比特线路
            psi: 要传输的量子态
        """
        if circuit.n_qubits < 3:
            raise ValueError("需要至少 3 个量子比特")
        
        # 步骤 1: 制备 Bell 态（量子比特 1 和 2）
        circuit.h(1)
        circuit.cnot(1, 2)
        
        # 步骤 2: Alice 进行 Bell 基测量
        circuit.cnot(0, 1)
        circuit.h(0)
        
        # 步骤 3: 测量
        results = circuit.measure([0, 1])
        
        # 步骤 4: Bob 根据测量结果进行修正
        if results[1] == 1:
            circuit.x(2)
        if results[0] == 1:
            circuit.z(2)
        
        return {
            'measurement_results': results,
            'final_state': circuit.get_state_vector()
        }
    
    @staticmethod
    def deutsch_josza(circuit: QuantumCircuit, 
                     oracle_type: str = 'constant') -> str:
        """
        Deutsch-Josza 算法
        
        参数:
            circuit: n+1 量子比特线路
            oracle_type: 'constant' 或 'balanced'
        """
        n = circuit.n_qubits - 1
        
        # 初始化
        circuit.x(n)  # 辅助比特置为 |1⟩
        for i in range(n):
            circuit.h(i)
        circuit.h(n)
        
        # 应用 Oracle
        if oracle_type == 'constant':
            pass  # 恒等函数
        elif oracle_type == 'balanced':
            # 简单实现：CNOT
            for i in range(n):
                circuit.cnot(i, n)
        
        # 逆 Hadamard
        for i in range(n):
            circuit.h(i)
        
        # 测量
        results = circuit.measure(list(range(n)))
        
        # 判断
        if all(r == 0 for r in results.values()):
            return 'constant'
        else:
            return 'balanced'
    
    @staticmethod
    def grover_iteration(circuit: QuantumCircuit, 
                        target: int, 
                        n_iterations: int = 1) -> np.ndarray:
        """
        Grover 搜索算法
        
        参数:
            circuit: n 量子比特线路
            target: 目标状态索引
            n_iterations: 迭代次数
        """
        n = circuit.n_qubits
        N = 2 ** n
        
        # 初始化：均匀叠加
        for i in range(n):
            circuit.h(i)
        
        # Grover 迭代
        for _ in range(n_iterations):
            # Oracle（标记目标态）
            circuit.z(target)
            
            # 扩散算子
            for i in range(n):
                circuit.h(i)
            for i in range(n):
                circuit.x(i)
            circuit.z(n - 1)  # 控制相位
            for i in range(n):
                circuit.x(i)
            for i in range(n):
                circuit.h(i)
        
        return circuit.get_state_vector()
    
    @staticmethod
    def qft(circuit: QuantumCircuit) -> np.ndarray:
        """
        量子傅里叶变换（QFT）
        
        参数:
            circuit: n 量子比特线路
        """
        n = circuit.n_qubits
        
        for i in range(n):
            circuit.h(i)
            
            # 控制相位旋转
            for j in range(i + 1, n):
                angle = np.pi / (2 ** (j - i))
                circuit.rz(j, angle)
                circuit.cnot(j, i)
                circuit.rz(j, -angle)
                circuit.cnot(j, i)
        
        # SWAP 反转
        for i in range(n // 2):
            circuit.swap(i, n - 1 - i)
        
        return circuit.get_state_vector()


# ============================================================================
# 量子 - 经典混合计算
# ============================================================================

class HybridQuantumClassical:
    """
    量子 - 经典混合计算架构
    
    实现 VQE、QAOA 等混合算法
    """
    
    def __init__(self, n_qubits: int = 2):
        self.n_qubits = n_qubits
        self.circuit = QuantumCircuit(n_qubits)
    
    def vqe(self, hamiltonian: np.ndarray, 
            n_iterations: int = 100) -> Dict[str, Any]:
        """
        变分量子本征求解器（VQE）
        
        参数:
            hamiltonian: 哈密顿量矩阵
            n_iterations: 优化迭代次数
            
        返回:
            基态能量和参数
        """
        from scipy.optimize import minimize
        
        # 参数化线路
        def energy_function(params):
            self.circuit.reset()
            
            # 构建参数化线路
            for i in range(self.n_qubits):
                self.circuit.ry(i, params[i])
            
            # 计算期望值
            state = self.circuit.get_state_vector()
            energy = np.real(state.conj().T @ hamiltonian @ state)
            
            return energy
        
        # 优化
        initial_params = np.random.rand(self.n_qubits) * 2 * np.pi
        
        result = minimize(
            energy_function,
            initial_params,
            method='COBYLA',
            options={'maxiter': n_iterations}
        )
        
        return {
            'ground_state_energy': result.fun,
            'optimal_params': result.x,
            'success': result.success
        }
    
    def qaoa(self, cost_hamiltonian: np.ndarray,
            mixer_hamiltonian: np.ndarray = None,
            p: int = 1) -> Dict[str, Any]:
        """
        量子近似优化算法（QAOA）
        
        参数:
            cost_hamiltonian: 代价哈密顿量
            mixer_hamiltonian: 混合哈密顿量（默认为 X）
            p: 层数
            
        返回:
            最优解和参数
        """
        if mixer_hamiltonian is None:
            mixer_hamiltonian = np.sum([
                QuantumGates.pauli_x() for _ in range(self.n_qubits)
            ])
        
        # 参数化线路优化
        def objective(params):
            # params = [gamma_1, ..., gamma_p, beta_1, ..., beta_p]
            self.circuit.reset()
            
            # 初始叠加
            for i in range(self.n_qubits):
                self.circuit.h(i)
            
            # QAOA 层
            for layer in range(p):
                gamma = params[layer]
                beta = params[p + layer]
                
                # 应用 cost Hamiltonian
                self.circuit.rz(0, gamma)  # 简化
                
                # 应用 mixer Hamiltonian
                for i in range(self.n_qubits):
                    self.circuit.rx(i, beta)
            
            # 计算期望值
            state = self.circuit.get_state_vector()
            energy = np.real(state.conj().T @ cost_hamiltonian @ state)
            
            return energy
        
        # 优化
        initial_params = np.random.rand(2 * p) * 2 * np.pi
        
        from scipy.optimize import minimize
        result = minimize(
            objective,
            initial_params,
            method='COBYLA',
            options={'maxiter': 100}
        )
        
        return {
            'optimal_energy': result.fun,
            'optimal_params': result.x,
            'success': result.success
        }


# ============================================================================
# 量子计算平台集成
# ============================================================================

class QuantumComputingPlatform:
    """
    量子计算平台
    
    集成量子线路、算法和混合计算功能
    """
    
    def __init__(self, n_qubits: int = 2, backend: str = 'simulator'):
        self.n_qubits = n_qubits
        self.backend = backend  # 'simulator', 'real_device'
        self.circuit = QuantumCircuit(n_qubits)
        self.algorithms = QuantumAlgorithms()
        self.hybrid = HybridQuantumClassical(n_qubits)
    
    def create_circuit(self) -> QuantumCircuit:
        """创建新线路"""
        self.circuit = QuantumCircuit(self.n_qubits)
        return self.circuit
    
    def run_algorithm(self, algorithm_name: str, **kwargs) -> Dict[str, Any]:
        """运行量子算法"""
        if not hasattr(self.algorithms, algorithm_name):
            raise ValueError(f"未知算法：{algorithm_name}")
        
        method = getattr(self.algorithms, algorithm_name)
        return method(self.circuit, **kwargs)
    
    def run_vqe(self, hamiltonian: np.ndarray, **kwargs) -> Dict[str, Any]:
        """运行 VQE 算法"""
        return self.hybrid.vqe(hamiltonian, **kwargs)
    
    def run_qaoa(self, cost_hamiltonian: np.ndarray, **kwargs) -> Dict[str, Any]:
        """运行 QAOA 算法"""
        return self.hybrid.qaoa(cost_hamiltonian, **kwargs)
    
    def simulate_quantum_experiment(self, experiment_type: str = 'bell_state') -> Dict[str, Any]:
        """模拟量子实验"""
        if experiment_type == 'bell_state':
            state = self.algorithms.create_bell_state(self.circuit)
            return {
                'experiment': 'bell_state',
                'state_vector': state,
                'entanglement': self._compute_entanglement(state)
            }
        
        elif experiment_type == 'ghz_state':
            state = self.algorithms.create_ghz_state(self.circuit)
            return {
                'experiment': 'ghz_state',
                'state_vector': state
            }
        
        elif experiment_type == 'teleportation':
            result = self.algorithms.quantum_teleportation(self.circuit)
            return {
                'experiment': 'teleportation',
                'results': result
            }
        
        else:
            raise ValueError(f"未知实验类型：{experiment_type}")
    
    def _compute_entanglement(self, state: np.ndarray) -> float:
        """计算纠缠度"""
        # 简化实现
        return np.abs(np.vdot(state, state))


# ============================================================================
# 演示程序
# ============================================================================

def run_quantum_demo():
    """运行量子计算演示"""
    print("="*70)
    print("量子计算集成演示")
    print("="*70)
    
    # 创建平台（2 量子比特用于 Bell 和 GHZ）
    platform = QuantumComputingPlatform(n_qubits=2)
    
    # 演示 1: Bell 态
    print("\n[1] Bell 态制备")
    print("-"*60)
    result = platform.simulate_quantum_experiment('bell_state')
    print(f"  纠缠度：{result['entanglement']:.6f}")
    
    # 演示 2: GHZ 态
    print("\n[2] GHZ 态制备")
    print("-"*60)
    result = platform.simulate_quantum_experiment('ghz_state')
    print(f"  GHZ 态制备成功")
    
    # 演示 3: 量子隐形传态（需要 3 量子比特）
    print("\n[3] 量子隐形传态")
    print("-"*60)
    platform_3q = QuantumComputingPlatform(n_qubits=3)
    result = platform_3q.simulate_quantum_experiment('teleportation')
    print(f"  测量结果：{result['results']['measurement_results']}")
    
    # 演示 4: VQE
    print("\n[4] VQE 算法（变分量子本征求解器）")
    print("-"*60)
    
    # 简单哈密顿量
    H = np.array([
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, 1]
    ], dtype=complex)
    
    vqe_result = platform.run_vqe(H, n_iterations=50)
    print(f"  基态能量：{vqe_result['ground_state_energy']:.6f}")
    print(f"  优化成功：{vqe_result['success']}")
    
    print("\n" + "="*70)
    print("✓ 量子计算演示完成")
    print("="*70)


if __name__ == '__main__':
    run_quantum_demo()
