"""
量子电路模拟 — 纯 NumPy 实现

Qubit: |psi> = alpha|0> + beta|1>
QuantumGate: 矩阵表示 + 作用于量子比特
QuantumCircuit: 门序列 + 测量 + 模拟
StateVector: 2^n 维完整状态向量
Measurement: 以 |alpha|^2 概率坍缩到 |0> 或 |1>
Entanglement: Bell态, GHZ态
"""

import numpy as np
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass, field


# ───────── QuantumGate ─────────

@dataclass
class QuantumGate:
    """量子门: 名称 + 矩阵表示"""
    name: str
    matrix: np.ndarray

    def __post_init__(self):
        self.matrix = np.asarray(self.matrix, dtype=complex)

    @property
    def num_qubits(self) -> int:
        """门作用的量子比特数"""
        n = self.matrix.shape[0]
        return int(np.log2(n))

    def apply(self, state: np.ndarray) -> np.ndarray:
        """将门作用于状态向量"""
        result = self.matrix @ state
        return result

    def __repr__(self) -> str:
        return f"QuantumGate({self.name}, {self.matrix.shape[0]}x{self.matrix.shape[1]})"


# ───────── 标准量子门 ─────────

def _make_gate(name: str, matrix: np.ndarray) -> QuantumGate:
    """快捷构造量子门"""
    return QuantumGate(name=name, matrix=matrix)


# Pauli 门
X = _make_gate("X", np.array([[0, 1], [1, 0]], dtype=complex))
Y = _make_gate("Y", np.array([[0, -1j], [1j, 0]], dtype=complex))
Z = _make_gate("Z", np.array([[1, 0], [0, -1]], dtype=complex))

# Hadamard
H = _make_gate("H", np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2))

# CNOT (2-qubit)
CNOT = _make_gate("CNOT", np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0],
], dtype=complex))

# Toffoli (3-qubit, CCX)
_Toffoli_matrix = np.eye(8, dtype=complex)
_Toffoli_matrix[6, 6] = 0
_Toffoli_matrix[7, 7] = 0
_Toffoli_matrix[6, 7] = 1
_Toffoli_matrix[7, 6] = 1
Toffoli = _make_gate("Toffoli", _Toffoli_matrix)

# SWAP (2-qubit)
SWAP = _make_gate("SWAP", np.array([
    [1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
], dtype=complex))


def RX(theta: float) -> QuantumGate:
    """绕X轴旋转门"""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return _make_gate(f"RX({theta:.4f})", np.array([
        [c, -1j * s],
        [-1j * s, c],
    ], dtype=complex))


def RY(theta: float) -> QuantumGate:
    """绕Y轴旋转门"""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return _make_gate(f"RY({theta:.4f})", np.array([
        [c, -s],
        [s, c],
    ], dtype=complex))


def RZ(theta: float) -> QuantumGate:
    """绕Z轴旋转门"""
    return _make_gate(f"RZ({theta:.4f})", np.array([
        [np.exp(-1j * theta / 2), 0],
        [0, np.exp(1j * theta / 2)],
    ], dtype=complex))


# ───────── Qubit ─────────

class Qubit:
    """
    单量子比特 |psi> = alpha|0> + beta|1>

    状态向量 [alpha, beta]，满足 |alpha|^2 + |beta|^2 = 1
    """

    def __init__(self, alpha: complex = 1.0 + 0j, beta: complex = 0.0 + 0j):
        state = np.array([alpha, beta], dtype=complex)
        norm = np.linalg.norm(state)
        if norm < 1e-12:
            raise ValueError("Qubit state cannot be zero vector")
        self._state = state / norm

    @property
    def alpha(self) -> complex:
        return self._state[0]

    @property
    def beta(self) -> complex:
        return self._state[1]

    @property
    def state(self) -> np.ndarray:
        return self._state.copy()

    @property
    def prob_zero(self) -> float:
        return float(np.abs(self._state[0]) ** 2)

    @property
    def prob_one(self) -> float:
        return float(np.abs(self._state[1]) ** 2)

    @classmethod
    def zero(cls) -> 'Qubit':
        return cls(alpha=1.0, beta=0.0)

    @classmethod
    def one(cls) -> 'Qubit':
        return cls(alpha=0.0, beta=1.0)

    @classmethod
    def plus(cls) -> 'Qubit':
        return cls(alpha=1.0 / np.sqrt(2), beta=1.0 / np.sqrt(2))

    @classmethod
    def minus(cls) -> 'Qubit':
        return cls(alpha=1.0 / np.sqrt(2), beta=-1.0 / np.sqrt(2))

    def apply_gate(self, gate: QuantumGate) -> 'Qubit':
        new_state = gate.matrix @ self._state
        return Qubit(alpha=new_state[0], beta=new_state[1])

    def measure(self, rng: Optional[np.random.Generator] = None) -> int:
        """测量: 以 |alpha|^2 概率坍缩到 |0> 或 |1>"""
        if rng is None:
            rng = np.random.default_rng()
        if rng.random() < self.prob_zero:
            self._state = np.array([1.0 + 0j, 0.0 + 0j], dtype=complex)
            return 0
        else:
            self._state = np.array([0.0 + 0j, 1.0 + 0j], dtype=complex)
            return 1

    def __repr__(self) -> str:
        return (f"Qubit(alpha={self.alpha:.4f}, beta={self.beta:.4f}, "
                f"P(0)={self.prob_zero:.4f})")


# ───────── StateVector ─────────

class StateVector:
    """
    n-qubit 完整状态向量 (2^n 维)

    |psi> = sum_i c_i |i>, i = 0..2^n-1
    """

    def __init__(self, num_qubits: int, data: Optional[np.ndarray] = None):
        self.num_qubits = num_qubits
        dim = 2 ** num_qubits
        if data is not None:
            if len(data) != dim:
                raise ValueError(f"Expected {dim} elements, got {len(data)}")
            self._data = np.asarray(data, dtype=complex).copy()
            norm = np.linalg.norm(self._data)
            if norm > 1e-12:
                self._data /= norm
        else:
            self._data = np.zeros(dim, dtype=complex)
            self._data[0] = 1.0  # |00...0>

    @property
    def data(self) -> np.ndarray:
        return self._data.copy()

    @property
    def dim(self) -> int:
        return len(self._data)

    @property
    def probabilities(self) -> np.ndarray:
        return np.abs(self._data) ** 2

    def apply_gate(self, gate: QuantumGate, qubit_indices: Optional[List[int]] = None) -> 'StateVector':
        """
        将门作用于指定量子比特

        Args:
            gate: 量子门
            qubit_indices: 门作用的量子比特索引列表 (0 = 最高位)
                           如果为 None，则作用于最低 num_qubits 个比特
        """
        if qubit_indices is None:
            qubit_indices = list(range(gate.num_qubits))

        if len(qubit_indices) != gate.num_qubits:
            raise ValueError(
                f"Gate acts on {gate.num_qubits} qubits, "
                f"but {len(qubit_indices)} indices given"
            )

        full_matrix = self._embed_gate(gate, qubit_indices)
        new_data = full_matrix @ self._data
        return StateVector(self.num_qubits, new_data)

    def _embed_gate(self, gate: QuantumGate, qubit_indices: List[int]) -> np.ndarray:
        """
        将门矩阵嵌入到完整 Hilbert 空间

        对每个 (i, j) 基态对:
        - 非目标比特必须相同 (i_bit == j_bit)，否则矩阵元为 0
        - 目标比特从 gate 矩阵取对应元素
        """
        n = self.num_qubits
        gate_n = gate.num_qubits
        dim = 2 ** n
        result = np.zeros((dim, dim), dtype=complex)

        # 预计算 qubit_indices 的映射: qubit position -> position in gate
        qubit_set = set(qubit_indices)

        for i in range(dim):
            for j in range(dim):
                # 检查非目标比特是否一致
                valid = True
                for q in range(n):
                    if q not in qubit_set:
                        i_bit = (i >> (n - 1 - q)) & 1
                        j_bit = (j >> (n - 1 - q)) & 1
                        if i_bit != j_bit:
                            valid = False
                            break

                if not valid:
                    result[i, j] = 0.0
                    continue

                # 计算 gate 矩阵的行列索引
                gate_row = 0
                gate_col = 0
                for k_idx in range(gate_n):
                    target_q = qubit_indices[k_idx]
                    row_bit = (i >> (n - 1 - target_q)) & 1
                    col_bit = (j >> (n - 1 - target_q)) & 1
                    gate_row = (gate_row << 1) | row_bit
                    gate_col = (gate_col << 1) | col_bit

                result[i, j] = gate.matrix[gate_row, gate_col]

        return result

    def measure_qubit(self, qubit_index: int,
                      rng: Optional[np.random.Generator] = None) -> int:
        """
        测量指定量子比特，坍缩状态向量

        Args:
            qubit_index: 要测量的比特索引 (0 = 最高位)

        Returns:
            测量结果 0 或 1
        """
        if rng is None:
            rng = np.random.default_rng()

        probs = self.probabilities
        n = self.num_qubits

        # 计算 qubit_index 为 0 的概率
        prob_zero = 0.0
        for i in range(self.dim):
            bit = (i >> (n - 1 - qubit_index)) & 1
            if bit == 0:
                prob_zero += probs[i]

        # 随机测量
        if rng.random() < prob_zero:
            result = 0
        else:
            result = 1

        # 坍缩状态向量
        new_data = np.zeros_like(self._data)
        for i in range(self.dim):
            bit = (i >> (n - 1 - qubit_index)) & 1
            if bit == result:
                new_data[i] = self._data[i]

        # 归一化
        norm = np.linalg.norm(new_data)
        if norm > 1e-12:
            new_data /= norm
        self._data = new_data

        return result

    def measure_all(self, rng: Optional[np.random.Generator] = None) -> List[int]:
        """测量所有量子比特"""
        if rng is None:
            rng = np.random.default_rng()

        probs = self.probabilities
        outcome = rng.choice(self.dim, p=probs)

        # 转换为比特列表
        bits = []
        for q in range(self.num_qubits):
            bits.append((outcome >> (self.num_qubits - 1 - q)) & 1)

        # 坍缩
        self._data = np.zeros_like(self._data)
        self._data[outcome] = 1.0

        return bits

    def expectation(self, observable: np.ndarray) -> complex:
        """计算可观测量的期望值 <psi|O|psi>"""
        return self._data.conj() @ observable @ self._data

    def fidelity(self, other: 'StateVector') -> float:
        """计算与另一个状态的保真度 |<psi|phi>|^2"""
        overlap = np.abs(self._data.conj() @ other._data) ** 2
        return float(overlap)

    def __repr__(self) -> str:
        return f"StateVector(num_qubits={self.num_qubits}, dim={self.dim})"


# ───────── Measurement ─────────

@dataclass
class Measurement:
    """测量结果"""
    qubit_index: int
    result: int  # 0 或 1
    probability: float


# ───────── QuantumCircuit ─────────

class QuantumCircuit:
    """
    量子电路: 门序列 + 测量 + 模拟

    用法:
        qc = QuantumCircuit(2)
        qc.add_gate(H, [0])
        qc.add_gate(CNOT, [0, 1])
        result = qc.simulate()
    """

    def __init__(self, num_qubits: int):
        self.num_qubits = num_qubits
        self._gates: List[Tuple[QuantumGate, List[int]]] = []
        self._measurements: List[Measurement] = []

    def add_gate(self, gate: QuantumGate, qubit_indices: List[int]) -> 'QuantumCircuit':
        """
        添加量子门

        Args:
            gate: 量子门
            qubit_indices: 门作用的量子比特索引列表

        Returns:
            self (支持链式调用)
        """
        if len(qubit_indices) != gate.num_qubits:
            raise ValueError(
                f"Gate '{gate.name}' acts on {gate.num_qubits} qubits, "
                f"but {len(qubit_indices)} indices given"
            )
        for idx in qubit_indices:
            if idx < 0 or idx >= self.num_qubits:
                raise ValueError(
                    f"Qubit index {idx} out of range [0, {self.num_qubits})"
                )
        self._gates.append((gate, list(qubit_indices)))
        return self

    def measure(self, qubit_index: int) -> 'QuantumCircuit':
        """标记测量某个量子比特"""
        self._measurements.append(
            Measurement(qubit_index=qubit_index, result=-1, probability=0.0)
        )
        return self

    def simulate(self, shots: int = 1,
                 rng: Optional[np.random.Generator] = None) -> Dict:
        """
        模拟电路执行

        Args:
            shots: 重复执行次数
            rng: 随机数生成器

        Returns:
            {
                'state_vector': StateVector (最后一次 shot 后的状态),
                'counts': {bitstring: count},
                'measurements': List[Measurement],
            }
        """
        if rng is None:
            rng = np.random.default_rng()

        counts: Dict[str, int] = {}

        for _ in range(shots):
            sv = StateVector(self.num_qubits)

            # 应用所有门
            for gate, qubit_indices in self._gates:
                sv = sv.apply_gate(gate, qubit_indices)

            # 测量
            if self._measurements:
                results = {}
                for m in self._measurements:
                    result = sv.measure_qubit(m.qubit_index, rng=rng)
                    results[m.qubit_index] = result
                bitstring = "".join(
                    str(results.get(q, 0)) for q in range(self.num_qubits)
                )
            else:
                # 无测量标记 → 测量所有比特
                bits = sv.measure_all(rng=rng)
                bitstring = "".join(str(b) for b in bits)

            counts[bitstring] = counts.get(bitstring, 0) + 1

        # 最终状态向量 (不坍缩)
        final_sv = StateVector(self.num_qubits)
        for gate, qubit_indices in self._gates:
            final_sv = final_sv.apply_gate(gate, qubit_indices)

        return {
            'state_vector': final_sv,
            'counts': counts,
            'measurements': list(self._measurements),
        }

    def get_state_vector(self) -> StateVector:
        """获取当前电路的最终状态向量 (不测量)"""
        sv = StateVector(self.num_qubits)
        for gate, qubit_indices in self._gates:
            sv = sv.apply_gate(gate, qubit_indices)
        return sv

    @property
    def gates(self) -> List[Tuple[QuantumGate, List[int]]]:
        return list(self._gates)

    @property
    def depth(self) -> int:
        return len(self._gates)

    def __repr__(self) -> str:
        return (f"QuantumCircuit(num_qubits={self.num_qubits}, "
                f"depth={self.depth})")


# ───────── 纠缠态构造 ─────────

def create_bell_state(bell_type: int = 0) -> QuantumCircuit:
    """
    创建 Bell 态电路

    |Phi+> = (|00> + |11>) / sqrt(2)  (type=0)
    |Phi-> = (|00> - |11>) / sqrt(2)  (type=1)
    |Psi+> = (|01> + |10>) / sqrt(2)  (type=2)
    |Psi-> = (|01> - |10>) / sqrt(2)  (type=3)
    """
    qc = QuantumCircuit(2)
    qc.add_gate(H, [0])
    qc.add_gate(CNOT, [0, 1])

    if bell_type == 1:
        qc.add_gate(Z, [0])
    elif bell_type == 2:
        qc.add_gate(X, [1])
    elif bell_type == 3:
        qc.add_gate(X, [1])
        qc.add_gate(Z, [0])

    return qc


def create_ghz_state(num_qubits: int) -> QuantumCircuit:
    """
    创建 GHZ 态电路

    |GHZ> = (|0...0> + |1...1>) / sqrt(2)
    """
    if num_qubits < 2:
        raise ValueError("GHZ state requires at least 2 qubits")

    qc = QuantumCircuit(num_qubits)
    qc.add_gate(H, [0])
    for i in range(1, num_qubits):
        qc.add_gate(CNOT, [0, i])

    return qc
