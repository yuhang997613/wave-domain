"""
量子噪声模型模块

实现真实的量子噪声效应：
1. 退相干（T1 弛豫、T2 退相位）
2. 门误差（旋转角度误差）
3. 比特翻转误差
4. 测量误差
5. 振幅阻尼信道
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# 噪声模型配置
# ============================================================================

@dataclass
class NoiseConfig:
    """噪声配置参数"""
    
    # T1 弛豫时间（秒）- 能量耗散
    t1: float = 100e-6  # 典型超导量子比特 T1 ~ 100 微秒
    
    # T2 退相位时间（秒）- 相位退相干
    t2: float = 50e-6  # 典型超导量子比特 T2 ~ 50 微秒
    
    # 门误差率（每个门的操作误差）
    gate_error: float = 0.001  # 0.1% 门误差（典型值）
    
    # 测量误差率
    measurement_error: float = 0.01  # 1% 测量误差
    
    # 比特翻转概率
    bit_flip_prob: float = 0.001  # 0.1% 比特翻转
    
    # 相位翻转概率
    phase_flip_prob: float = 0.001  # 0.1% 相位翻转
    
    # 门时间（秒）- 不同门操作的时间
    gate_time_1q: float = 20e-9  # 单量子比特门 ~20 纳秒
    gate_time_2q: float = 100e-9  # 双量子比特门 ~100 纳秒
    
    def __post_init__(self):
        """验证参数合理性"""
        if self.t2 > self.t1:
            warnings.warn(f"T2 ({self.t2}) 不应大于 T1 ({self.t1})，自动调整")
            self.t2 = self.t1 * 0.5
        
        if not (0 <= self.gate_error <= 1):
            raise ValueError("门误差率必须在 0-1 之间")
        
        if not (0 <= self.measurement_error <= 1):
            raise ValueError("测量误差率必须在 0-1 之间")


# ============================================================================
# 量子信道（噪声模型）
# ============================================================================

class QuantumChannels:
    """
    量子噪声信道实现
    
    使用 Kraus 算符表示各种噪声过程
    """
    
    @staticmethod
    def amplitude_damping_channel(gamma: float) -> List[np.ndarray]:
        """
        振幅阻尼信道（模拟 T1 弛豫）
        
        参数:
            gamma: 阻尼概率 (gamma = 1 - exp(-t/T1))
            
        返回:
            Kraus 算符列表
        """
        K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
        K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
        
        return [K0, K1]
    
    @staticmethod
    def phase_damping_channel(gamma: float) -> List[np.ndarray]:
        """
        相位阻尼信道（模拟 T2 退相位）
        
        参数:
            gamma: 退相位概率
            
        返回:
            Kraus 算符列表
        """
        K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
        K1 = np.array([[0, 0], [0, np.sqrt(gamma)]], dtype=complex)
        
        return [K0, K1]
    
    @staticmethod
    def depolarizing_channel(p: float) -> List[np.ndarray]:
        """
        去极化信道（模拟随机误差）
        
        参数:
            p: 去极化概率
            
        返回:
            Kraus 算符列表
        """
        sqrt_p = np.sqrt(p / 3)
        
        K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
        K1 = sqrt_p * np.array([[0, 1], [1, 0]], dtype=complex)  # X
        K2 = sqrt_p * np.array([[0, -1j], [1j, 0]], dtype=complex)  # Y
        K3 = sqrt_p * np.array([[1, 0], [0, -1]], dtype=complex)  # Z
        
        return [K0, K1, K2, K3]
    
    @staticmethod
    def bit_flip_channel(p: float) -> List[np.ndarray]:
        """
        比特翻转信道
        
        参数:
            p: 翻转概率
            
        返回:
            Kraus 算符列表
        """
        K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
        K1 = np.sqrt(p) * np.array([[0, 1], [1, 0]], dtype=complex)
        
        return [K0, K1]
    
    @staticmethod
    def phase_flip_channel(p: float) -> List[np.ndarray]:
        """
        相位翻转信道
        
        参数:
            p: 翻转概率
            
        返回:
            Kraus 算符列表
        """
        K0 = np.sqrt(1 - p) * np.eye(2, dtype=complex)
        K1 = np.sqrt(p) * np.array([[1, 0], [0, -1]], dtype=complex)
        
        return [K0, K1]
    
    @staticmethod
    def apply_channel(rho: np.ndarray, kraus_ops: List[np.ndarray]) -> np.ndarray:
        """
        应用量子信道到密度矩阵
        
        参数:
            rho: 输入密度矩阵
            kraus_ops: Kraus 算符列表
            
        返回:
            输出密度矩阵
        """
        result = np.zeros_like(rho)
        
        for K in kraus_ops:
            result += K @ rho @ K.conj().T
        
        return result


# ============================================================================
# 噪声量子门
# ============================================================================

class NoisyQuantumGates:
    """
    带噪声的量子门实现
    """
    
    def __init__(self, noise_config: NoiseConfig):
        self.config = noise_config
    
    def _add_gate_error(self, ideal_gate: np.ndarray, 
                       gate_time: float, is_2q: bool = False) -> Tuple[np.ndarray, float, float]:
        """
        添加门误差
        
        方法：随机幺正扰动
        """
        # 计算退相干参数
        gamma_1 = 1 - np.exp(-gate_time / self.config.t1)  # T1 弛豫
        gamma_2 = 1 - np.exp(-gate_time / self.config.t2)  # T2 退相位
        
        if is_2q:
            # 双量子比特门误差（简化：恒等扰动）
            error_matrix = np.eye(4, dtype=complex) * (1 - self.config.gate_error)
            noisy_gate = error_matrix @ ideal_gate
        else:
            # 单量子比特门误差（随机旋转）
            error_angle = self.config.gate_error * np.random.randn()
            error_axis = np.random.randn(3)
            error_axis /= np.linalg.norm(error_axis)
            
            # 构建误差幺正算符
            sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
            sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
            sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
            
            error_operator = (error_axis[0] * sigma_x + 
                             error_axis[1] * sigma_y + 
                             error_axis[2] * sigma_z)
            
            U_error = np.cos(error_angle) * np.eye(2) - 1j * np.sin(error_angle) * error_operator
            
            # 理想门 + 误差
            noisy_gate = U_error @ ideal_gate
        
        return noisy_gate, gamma_1, gamma_2
    
    def noisy_hadamard(self) -> Tuple[np.ndarray, float, float]:
        """带噪声的 Hadamard 门"""
        from quantum_computing_integration import QuantumGates
        ideal_H = QuantumGates.hadamard()
        return self._add_gate_error(ideal_H, self.config.gate_time_1q)
    
    def noisy_pauli_x(self) -> Tuple[np.ndarray, float, float]:
        """带噪声的 Pauli-X 门"""
        from quantum_computing_integration import QuantumGates
        ideal_X = QuantumGates.pauli_x()
        return self._add_gate_error(ideal_X, self.config.gate_time_1q)
    
    def noisy_pauli_y(self) -> Tuple[np.ndarray, float, float]:
        """带噪声的 Pauli-Y 门"""
        from quantum_computing_integration import QuantumGates
        ideal_Y = QuantumGates.pauli_y()
        return self._add_gate_error(ideal_Y, self.config.gate_time_1q)
    
    def noisy_pauli_z(self) -> Tuple[np.ndarray, float, float]:
        """带噪声的 Pauli-Z 门"""
        from quantum_computing_integration import QuantumGates
        ideal_Z = QuantumGates.pauli_z()
        return self._add_gate_error(ideal_Z, self.config.gate_time_1q)
    
    def noisy_rx(self, theta: float) -> Tuple[np.ndarray, float, float]:
        """带噪声的 Rx 旋转门"""
        from quantum_computing_integration import QuantumGates
        ideal = QuantumGates.rx(theta)
        return self._add_gate_error(ideal, self.config.gate_time_1q)
    
    def noisy_ry(self, theta: float) -> Tuple[np.ndarray, float, float]:
        """带噪声的 Ry 旋转门"""
        from quantum_computing_integration import QuantumGates
        ideal = QuantumGates.ry(theta)
        return self._add_gate_error(ideal, self.config.gate_time_1q)
    
    def noisy_rz(self, theta: float) -> Tuple[np.ndarray, float, float]:
        """带噪声的 Rz 旋转门"""
        from quantum_computing_integration import QuantumGates
        ideal = QuantumGates.rz(theta)
        return self._add_gate_error(ideal, self.config.gate_time_1q)
    
    def noisy_cnot(self) -> Tuple[np.ndarray, float, float]:
        """带噪声的 CNOT 门"""
        from quantum_computing_integration import QuantumGates
        ideal = QuantumGates.cnot()
        return self._add_gate_error(ideal, self.config.gate_time_2q, is_2q=True)


# ============================================================================
# 噪声量子线路
# ============================================================================

class NoisyQuantumCircuit:
    """
    带噪声的量子线路模拟器
    
    使用密度矩阵形式模拟噪声效应
    """
    
    def __init__(self, n_qubits: int = 2, 
                 noise_config: NoiseConfig = None):
        self.n_qubits = n_qubits
        self.dimension = 2 ** n_qubits
        self.config = noise_config or NoiseConfig()
        
        # 密度矩阵（纯态 |00...0⟩⟨00...0|）
        self.rho = np.zeros((self.dimension, self.dimension), dtype=complex)
        self.rho[0, 0] = 1.0
        
        # 门历史记录
        self.gate_history: List[Dict[str, Any]] = []
        
        # 噪声门生成器
        self.noisy_gates = NoisyQuantumGates(self.config)
    
    def reset(self):
        """重置量子线路"""
        self.rho = np.zeros((self.dimension, self.dimension), dtype=complex)
        self.rho[0, 0] = 1.0
        self.gate_history = []
    
    def apply_noisy_gate(self, gate_matrix: np.ndarray, 
                        qubits: List[int],
                        gate_name: str = "custom",
                        gamma_1: float = 0,
                        gamma_2: float = 0):
        """
        应用带噪声的量子门
        
        参数:
            gate_matrix: 门矩阵（可能已包含误差）
            qubits: 作用的量子比特
            gate_name: 门名称
            gamma_1: T1 弛豫参数
            gamma_2: T2 退相位参数
        """
        # 构建全空间门矩阵
        full_gate = self._build_full_gate(gate_matrix, qubits)
        
        # 应用门操作：ρ → UρU†
        self.rho = full_gate @ self.rho @ full_gate.conj().T
        
        # 应用退相干噪声
        if gamma_1 > 0 or gamma_2 > 0:
            self._apply_decoherence(qubits, gamma_1, gamma_2)
        
        # 记录历史
        self.gate_history.append({
            'gate': gate_name,
            'qubits': qubits,
            'gamma_1': gamma_1,
            'gamma_2': gamma_2
        })
    
    def _build_full_gate(self, gate: np.ndarray, qubits: List[int]) -> np.ndarray:
        """构建全空间门矩阵"""
        if len(qubits) == 1:
            target = qubits[0]
            full_gate = np.eye(1, dtype=complex)
            
            for i in range(self.n_qubits):
                if i == target:
                    full_gate = np.kron(full_gate, gate)
                else:
                    full_gate = np.kron(full_gate, np.eye(2, dtype=complex))
            
            return full_gate
        
        elif len(qubits) == 2:
            if self.n_qubits == 2:
                return gate
            else:
                # 多量子比特情况（简化）
                return gate
        
        else:
            raise NotImplementedError("暂不支持多量子比特门")
    
    def _apply_decoherence(self, qubits: List[int], 
                          gamma_1: float, gamma_2: float):
        """
        应用退相干噪声
        
        对指定量子比特应用振幅阻尼和相位阻尼
        """
        for qubit in qubits:
            # 振幅阻尼（T1）
            if gamma_1 > 0:
                kraus_ops = QuantumChannels.amplitude_damping_channel(gamma_1)
                self.rho = self._apply_single_qubit_channel(qubit, kraus_ops)
            
            # 相位阻尼（T2）
            if gamma_2 > 0:
                kraus_ops = QuantumChannels.phase_damping_channel(gamma_2)
                self.rho = self._apply_single_qubit_channel(qubit, kraus_ops)
    
    def _apply_single_qubit_channel(self, qubit: int, 
                                   kraus_ops: List[np.ndarray]) -> np.ndarray:
        """对单量子比特应用量子信道"""
        result = np.zeros_like(self.rho)
        
        for K in kraus_ops:
            # 构建全空间 Kraus 算符
            full_K = np.eye(1, dtype=complex)
            for i in range(self.n_qubits):
                if i == qubit:
                    full_K = np.kron(full_K, K)
                else:
                    full_K = np.kron(full_K, np.eye(2, dtype=complex))
            
            result += full_K @ self.rho @ full_K.conj().T
        
        return result
    
    # 便捷门操作方法（带噪声）
    def h(self, qubit: int):
        """应用带噪声的 Hadamard 门"""
        gate, g1, g2 = self.noisy_gates.noisy_hadamard()
        self.apply_noisy_gate(gate, [qubit], "H", g1, g2)
    
    def x(self, qubit: int):
        """应用带噪声的 Pauli-X 门"""
        gate, g1, g2 = self.noisy_gates.noisy_pauli_x()
        self.apply_noisy_gate(gate, [qubit], "X", g1, g2)
    
    def y(self, qubit: int):
        """应用带噪声的 Pauli-Y 门"""
        gate, g1, g2 = self.noisy_gates.noisy_pauli_y()
        self.apply_noisy_gate(gate, [qubit], "Y", g1, g2)
    
    def z(self, qubit: int):
        """应用带噪声的 Pauli-Z 门"""
        gate, g1, g2 = self.noisy_gates.noisy_pauli_z()
        self.apply_noisy_gate(gate, [qubit], "Z", g1, g2)
    
    def cnot(self, control: int, target: int):
        """应用带噪声的 CNOT 门"""
        gate, g1, g2 = self.noisy_gates.noisy_cnot()
        self.apply_noisy_gate(gate, [control, target], "CNOT", g1, g2)
    
    def rx(self, qubit: int, theta: float):
        """应用带噪声的 Rx 门"""
        gate, g1, g2 = self.noisy_gates.noisy_rx(theta)
        self.apply_noisy_gate(gate, [qubit], "Rx", g1, g2)
    
    def ry(self, qubit: int, theta: float):
        """应用带噪声的 Ry 门"""
        gate, g1, g2 = self.noisy_gates.noisy_ry(theta)
        self.apply_noisy_gate(gate, [qubit], "Ry", g1, g2)
    
    def rz(self, qubit: int, theta: float):
        """应用带噪声的 Rz 门"""
        gate, g1, g2 = self.noisy_gates.noisy_rz(theta)
        self.apply_noisy_gate(gate, [qubit], "Rz", g1, g2)
    
    def apply_bit_flip(self, qubit: int, p: float):
        """应用比特翻转噪声"""
        kraus_ops = QuantumChannels.bit_flip_channel(p)
        self._apply_single_qubit_channel(qubit, kraus_ops)
    
    def apply_phase_flip(self, qubit: int, p: float):
        """应用相位翻转噪声"""
        kraus_ops = QuantumChannels.phase_flip_channel(p)
        self._apply_single_qubit_channel(qubit, kraus_ops)
    
    def apply_depolarizing(self, qubit: int, p: float):
        """应用去极化噪声"""
        kraus_ops = QuantumChannels.depolarizing_channel(p)
        self._apply_single_qubit_channel(qubit, kraus_ops)
    
    def measure(self, qubits: List[int] = None) -> Dict[int, int]:
        """
        测量量子比特（带测量误差）
        
        返回:
            测量结果字典
        """
        if qubits is None:
            qubits = list(range(self.n_qubits))
        
        results = {}
        
        for qubit in qubits:
            # 计算测量概率（从密度矩阵）
            prob_0 = self._compute_probability(qubit, 0)
            prob_1 = 1 - prob_0
            
            # 真实结果
            true_result = 0 if np.random.random() < prob_0 else 1
            
            # 添加测量误差
            if np.random.random() < self.config.measurement_error:
                measured_result = 1 - true_result  # 翻转结果
            else:
                measured_result = true_result
            
            results[qubit] = measured_result
        
        return results
    
    def _compute_probability(self, qubit: int, state: int) -> float:
        """计算量子比特处于 |0⟩或 |1⟩的概率"""
        # 计算约化密度矩阵
        proj_0 = np.zeros((2, 2), dtype=complex)
        proj_0[0, 0] = 1
        
        proj_1 = np.zeros((2, 2), dtype=complex)
        proj_1[1, 1] = 1
        
        # 构建投影算符
        full_proj = np.eye(1, dtype=complex)
        for i in range(self.n_qubits):
            if i == qubit:
                full_proj = np.kron(full_proj, proj_0 if state == 0 else proj_1)
            else:
                full_proj = np.kron(full_proj, np.eye(2, dtype=complex))
        
        # 概率 = Tr(Pρ)
        prob = np.real(np.trace(full_proj @ self.rho))
        
        return prob
    
    def get_density_matrix(self) -> np.ndarray:
        """获取密度矩阵"""
        return self.rho.copy()
    
    def get_fidelity(self, target_state: np.ndarray) -> float:
        """
        计算与目标态的保真度
        
        F(ρ, σ) = (Tr√(√ρ σ √ρ))²
        """
        # 简化计算：假设目标态是纯态 |ψ⟩
        # F = ⟨ψ|ρ|ψ⟩
        fidelity = np.real(target_state.conj().T @ self.rho @ target_state)
        return fidelity
    
    def get_purity(self) -> float:
        """计算纯度 Tr(ρ²)"""
        return np.real(np.trace(self.rho @ self.rho))
    
    def get_circuit_info(self) -> Dict[str, Any]:
        """获取线路信息"""
        return {
            'n_qubits': self.n_qubits,
            'n_gates': len(self.gate_history),
            'gates': self.gate_history,
            'noise_config': {
                't1': self.config.t1,
                't2': self.config.t2,
                'gate_error': self.config.gate_error,
                'measurement_error': self.config.measurement_error
            }
        }


# ============================================================================
# 噪声效应分析工具
# ============================================================================

class NoiseAnalyzer:
    """
    噪声效应分析工具
    """
    
    @staticmethod
    def calculate_t1_decay(t: float, t1: float) -> float:
        """计算 T1 弛豫衰减"""
        return np.exp(-t / t1)
    
    @staticmethod
    def calculate_t2_decay(t: float, t2: float) -> float:
        """计算 T2 退相位衰减"""
        return np.exp(-t / t2)
    
    @staticmethod
    def estimate_fidelity_loss(n_gates: int, gate_error: float) -> float:
        """估算保真度损失"""
        # 简化模型：每个门引入 gate_error 的损失
        return 1 - (1 - gate_error) ** n_gates
    
    @staticmethod
    def analyze_circuit_noise(circuit: NoisyQuantumCircuit) -> Dict[str, float]:
        """
        分析线路的噪声效应
        
        返回:
            噪声分析报告
        """
        info = circuit.get_circuit_info()
        
        # 计算总门时间
        total_time = 0
        for gate in info['gates']:
            if gate['gate'] in ['H', 'X', 'Y', 'Z', 'Rx', 'Ry', 'Rz']:
                total_time += circuit.config.gate_time_1q
            elif gate['gate'] == 'CNOT':
                total_time += circuit.config.gate_time_2q
        
        # 计算退相干效应
        t1_decay = NoiseAnalyzer.calculate_t1_decay(total_time, circuit.config.t1)
        t2_decay = NoiseAnalyzer.calculate_t2_decay(total_time, circuit.config.t2)
        
        # 计算保真度损失
        fidelity_loss = NoiseAnalyzer.estimate_fidelity_loss(
            info['n_gates'], circuit.config.gate_error
        )
        
        return {
            'total_time': total_time,
            't1_decay': t1_decay,
            't2_decay': t2_decay,
            'fidelity_loss': fidelity_loss,
            'estimated_fidelity': 1 - fidelity_loss
        }


# ============================================================================
# 演示程序
# ============================================================================

def run_noise_demo():
    """运行量子噪声模型演示"""
    print("="*70)
    print("量子噪声模型演示")
    print("="*70)
    
    # 创建带噪声的量子线路
    print("\n[1] 无噪声 vs 有噪声 Bell 态制备")
    print("-"*60)
    
    # 无噪声情况
    from quantum_computing_integration import QuantumCircuit
    circuit_ideal = QuantumCircuit(2)
    circuit_ideal.h(0)
    circuit_ideal.cnot(0, 1)
    state_ideal = circuit_ideal.get_state_vector()
    print(f"  理想 Bell 态保真度：1.0000")
    
    # 有噪声情况
    noise_config = NoiseConfig(
        t1=100e-6,
        t2=50e-6,
        gate_error=0.01
    )
    
    circuit_noisy = NoisyQuantumCircuit(2, noise_config)
    circuit_noisy.h(0)
    circuit_noisy.cnot(0, 1)
    
    fidelity = circuit_noisy.get_fidelity(state_ideal)
    purity = circuit_noisy.get_purity()
    
    print(f"  有噪声 Bell 态保真度：{fidelity:.4f}")
    print(f"  纯度：{purity:.4f}")
    
    # 分析噪声效应
    print("\n[2] 噪声效应分析")
    print("-"*60)
    analysis = NoiseAnalyzer.analyze_circuit_noise(circuit_noisy)
    print(f"  总门时间：{analysis['total_time']*1e9:.2f} ns")
    print(f"  T1 衰减：{analysis['t1_decay']:.4f}")
    print(f"  T2 衰减：{analysis['t2_decay']:.4f}")
    print(f"  估算保真度：{analysis['estimated_fidelity']:.4f}")
    
    # 不同噪声强度对比
    print("\n[3] 噪声强度扫描")
    print("-"*60)
    
    gate_errors = [0.001, 0.01, 0.05, 0.1]
    for error in gate_errors:
        config = NoiseConfig(gate_error=error)
        circuit = NoisyQuantumCircuit(2, config)
        circuit.h(0)
        circuit.cnot(0, 1)
        fid = circuit.get_fidelity(state_ideal)
        print(f"  门误差 {error*100:.1f}% → 保真度 {fid:.4f}")
    
    # 测量误差演示
    print("\n[4] 测量误差演示")
    print("-"*60)
    
    config = NoiseConfig(measurement_error=0.05)
    circuit = NoisyQuantumCircuit(2, config)
    circuit.h(0)
    circuit.cnot(0, 1)
    
    # 多次测量统计
    n_shots = 100
    results = {0: 0, 1: 0}
    for _ in range(n_shots):
        circuit_reset = NoisyQuantumCircuit(2, config)
        circuit_reset.h(0)
        circuit_reset.cnot(0, 1)
        meas = circuit_reset.measure([0])
        results[meas[0]] += 1
    
    print(f"  测量 {n_shots} 次：|0⟩: {results[0]} 次，|1⟩: {results[1]} 次")
    print(f"  理想应为：|0⟩: ~50 次，|1⟩: ~50 次")
    
    print("\n" + "="*70)
    print("✓ 量子噪声模型演示完成")
    print("="*70)


if __name__ == '__main__':
    run_noise_demo()
