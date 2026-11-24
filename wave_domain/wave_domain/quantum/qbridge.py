"""
量子-波域桥接 — 连接 ComplexWaveTensor 与量子态

WaveToQuantum: ComplexWaveTensor → 量子态
QuantumToWave: 测量结果 → ComplexWaveTensor
QuantumEntanglementLink: 量子纠缠链路连接两个 Agent
QuantumTeleportation: 量子隐形传态传递 Agent 状态
QuantumErrorCorrection: 3-qubit 翻转码纠错
GroverSearch: O(sqrt(N)) 搜索 Agent 状态
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.quantum.qcircuit import (
    QuantumCircuit,
    QuantumGate,
    StateVector,
    Qubit,
    H, X, Z, CNOT,
    create_bell_state,
)


class WaveToQuantum:
    """
    ComplexWaveTensor → 量子态转换器

    将波函数的振幅/相位映射到量子态向量
    """

    @staticmethod
    def convert(wave: ComplexWaveTensor, num_qubits: Optional[int] = None) -> StateVector:
        """
        将 ComplexWaveTensor 转换为量子态

        步骤:
        1. 提取复数数据 A·exp(iφ)
        2. 展平为一维向量
        3. 截断/填充到 2^n 长度
        4. 归一化为量子态

        Args:
            wave: 输入波函数
            num_qubits: 目标量子比特数 (自动计算如果为 None)

        Returns:
            StateVector
        """
        complex_data = wave.complex_data.detach().cpu()
        flat = complex_data.flatten()

        # 转为 numpy
        flat_np = flat.numpy()

        # 确定量子比特数
        if num_qubits is None:
            dim = len(flat_np)
            num_qubits = int(np.ceil(np.log2(max(dim, 2))))

        target_dim = 2 ** num_qubits

        # 截断或填充
        if len(flat_np) >= target_dim:
            state_data = flat_np[:target_dim]
        else:
            state_data = np.zeros(target_dim, dtype=complex)
            state_data[:len(flat_np)] = flat_np

        # 归一化
        norm = np.linalg.norm(state_data)
        if norm > 1e-12:
            state_data = state_data / norm

        return StateVector(num_qubits, state_data)

    @staticmethod
    def convert_amplitude_phase(amplitude: np.ndarray, phase: np.ndarray,
                                 num_qubits: Optional[int] = None) -> StateVector:
        """
        从振幅和相位直接构造量子态

        Args:
            amplitude: 振幅数组
            phase: 相位数组 (弧度)
            num_qubits: 目标量子比特数

        Returns:
            StateVector
        """
        complex_data = amplitude * np.exp(1j * phase)
        flat = complex_data.flatten()

        if num_qubits is None:
            dim = len(flat)
            num_qubits = int(np.ceil(np.log2(max(dim, 2))))

        target_dim = 2 ** num_qubits

        if len(flat) >= target_dim:
            state_data = flat[:target_dim]
        else:
            state_data = np.zeros(target_dim, dtype=complex)
            state_data[:len(flat)] = flat

        norm = np.linalg.norm(state_data)
        if norm > 1e-12:
            state_data = state_data / norm

        return StateVector(num_qubits, state_data)


class QuantumToWave:
    """
    量子态 → ComplexWaveTensor 转换器
    """

    @staticmethod
    def convert(state_vector: StateVector, target_shape: Optional[Tuple[int, ...]] = None) -> ComplexWaveTensor:
        """
        将量子态向量转换为 ComplexWaveTensor

        Args:
            state_vector: 量子态向量
            target_shape: 目标形状 (默认为一维)

        Returns:
            ComplexWaveTensor
        """
        data = state_vector.data
        dim = len(data)

        if target_shape is not None:
            total = 1
            for s in target_shape:
                total *= s
            if total <= dim:
                data = data[:total]
            else:
                padded = np.zeros(total, dtype=complex)
                padded[:dim] = data
                data = padded
            data = data.reshape(target_shape)

        # 转为 torch 复数张量
        torch_data = torch.from_numpy(data)

        # 使用 ComplexWaveTensor.from_complex
        return ComplexWaveTensor.from_complex(torch_data)

    @staticmethod
    def convert_measurement_counts(counts: Dict[str, int],
                                    num_qubits: int) -> ComplexWaveTensor:
        """
        将测量计数转换为概率分布的 ComplexWaveTensor

        Args:
            counts: {bitstring: count}
            num_qubits: 量子比特数

        Returns:
            ComplexWaveTensor (振幅=概率, 相位=0)
        """
        dim = 2 ** num_qubits
        total_shots = sum(counts.values())
        if total_shots == 0:
            total_shots = 1

        amplitude = np.zeros(dim, dtype=np.float32)
        for bitstring, count in counts.items():
            idx = int(bitstring, 2)
            amplitude[idx] = np.sqrt(count / total_shots)

        phase = np.zeros(dim, dtype=np.float32)

        amp_tensor = torch.from_numpy(amplitude)
        phase_tensor = torch.from_numpy(phase)

        return ComplexWaveTensor(amplitude=amp_tensor, phase=phase_tensor)


class QuantumEntanglementLink:
    """
    量子纠缠链路 — 通过量子纠缠连接两个 Agent

    两个 Agent 共享 Bell 对，实现瞬时关联
    """

    def __init__(self, agent_a_id: int, agent_b_id: int):
        self.agent_a_id = agent_a_id
        self.agent_b_id = agent_b_id
        self._bell_circuit = create_bell_state(0)
        self._entangled = False
        self._shared_state: Optional[StateVector] = None

    def establish(self) -> StateVector:
        """
        建立纠缠链路: 创建 Bell 态

        Returns:
            共享的 Bell 态
        """
        self._shared_state = self._bell_circuit.get_state_vector()
        self._entangled = True
        return self._shared_state

    def measure_a(self, rng: Optional[np.random.Generator] = None) -> int:
        """测量 Agent A 的量子比特"""
        if not self._entangled or self._shared_state is None:
            raise RuntimeError("Entanglement link not established")
        return self._shared_state.measure_qubit(0, rng=rng)

    def measure_b(self, rng: Optional[np.random.Generator] = None) -> int:
        """测量 Agent B 的量子比特"""
        if not self._entangled or self._shared_state is None:
            raise RuntimeError("Entanglement link not established")
        return self._shared_state.measure_qubit(1, rng=rng)

    @property
    def is_entangled(self) -> bool:
        return self._entangled

    def correlate(self, wave_a: ComplexWaveTensor,
                  wave_b: ComplexWaveTensor) -> ComplexWaveTensor:
        """
        通过纠缠链路关联两个 Agent 的波函数

        将两个 Agent 的波函数通过量子纠缠进行干涉
        """
        if not self._entangled:
            self.establish()

        # 使用纠缠态的相位信息调制干涉
        if self._shared_state is not None:
            sv_data = self._shared_state.data
            # 取纠缠态的平均相位作为干涉调制
            entangle_phase = np.angle(sv_data).mean()
            wave_b_modulated = wave_b.apply_phase_shift(entangle_phase)
        else:
            wave_b_modulated = wave_b

        return wave_a.interference_with(wave_b_modulated, alpha=0.5)


class QuantumTeleportation:
    """
    量子隐形传态 — 在节点间传递 Agent 状态

    协议:
    1. Alice 和 Bob 共享 Bell 对
    2. Alice 对自己的量子比特和待传态做 CNOT + H
    3. Alice 测量两个比特，将经典结果发给 Bob
    4. Bob 根据经典结果应用修正门
    """

    @staticmethod
    def teleport(qubit_state: np.ndarray,
                 rng: Optional[np.random.Generator] = None) -> np.ndarray:
        """
        执行量子隐形传态

        Args:
            qubit_state: 待传态 [alpha, beta]
            rng: 随机数生成器

        Returns:
            传态后的量子比特状态 [alpha', beta']
        """
        if rng is None:
            rng = np.random.default_rng()

        alpha, beta = qubit_state[0], qubit_state[1]
        norm = np.sqrt(np.abs(alpha) ** 2 + np.abs(beta) ** 2)
        if norm > 1e-12:
            alpha /= norm
            beta /= norm

        # 3-qubit 系统: |psi>_0 ⊗ |00>
        # qubit 0: 待传态
        # qubit 1: Alice 的 Bell 半对
        # qubit 2: Bob 的 Bell 半对
        sv = StateVector(3)

        # 初始化 qubit 0 为待传态
        init_state = np.zeros(8, dtype=complex)
        init_state[0] = alpha  # |000>
        init_state[4] = beta   # |100>
        sv = StateVector(3, init_state)

        # Step 1: 创建 Bell 对 (qubit 1, 2)
        sv = sv.apply_gate(H, [1])
        sv = sv.apply_gate(CNOT, [1, 2])

        # Step 2: Alice 的 CNOT (qubit 0 → qubit 1)
        sv = sv.apply_gate(CNOT, [0, 1])

        # Step 3: Alice 的 H on qubit 0
        sv = sv.apply_gate(H, [0])

        # Step 4: Alice 测量 qubit 0 和 1
        m0 = sv.measure_qubit(0, rng=rng)
        m1 = sv.measure_qubit(1, rng=rng)

        # Step 5: Bob 根据测量结果修正
        if m1 == 1:
            sv = sv.apply_gate(X, [2])
        if m0 == 1:
            sv = sv.apply_gate(Z, [2])

        # 提取 Bob 的量子比特状态 (qubit 2)
        data = sv.data
        # qubit 2 是最低位，提取 |0xx> 和 |1xx> 不对
        # 在 3-qubit 系统中，qubit 2 是最低位
        # |q0 q1 q2>，q2 = bit 0
        alpha_out = 0.0 + 0j
        beta_out = 0.0 + 0j
        for i in range(8):
            q2_bit = i & 1
            if q2_bit == 0:
                alpha_out += data[i]
            else:
                beta_out += data[i]

        result = np.array([alpha_out, beta_out], dtype=complex)
        norm = np.linalg.norm(result)
        if norm > 1e-12:
            result /= norm

        return result

    @staticmethod
    def teleport_agent_state(agent_wave: ComplexWaveTensor,
                              rng: Optional[np.random.Generator] = None) -> ComplexWaveTensor:
        """
        隐形传态 Agent 的波函数状态

        将波函数分块为单量子比特，逐个传态
        """
        complex_data = agent_wave.complex_data.detach().cpu().numpy()
        flat = complex_data.flatten()

        # 将展平数据配对为单量子比特
        n = len(flat)
        if n % 2 != 0:
            flat = np.append(flat, 0.0 + 0j)

        teleported = np.zeros_like(flat)
        for i in range(0, len(flat), 2):
            qubit_state = np.array([flat[i], flat[i + 1]], dtype=complex)
            norm = np.linalg.norm(qubit_state)
            if norm > 1e-12:
                result = QuantumTeleportation.teleport(qubit_state, rng=rng)
                teleported[i] = result[0]
                teleported[i + 1] = result[1]

        # 恢复原始形状
        teleported = teleported[:n].reshape(complex_data.shape)

        # 转回 ComplexWaveTensor
        torch_data = torch.from_numpy(teleported)
        return ComplexWaveTensor.from_complex(torch_data)


class QuantumErrorCorrection:
    """
    3-qubit 翻转码纠错

    编码: |0> → |000>, |1> → |111>
    纠错: 多数表决纠正单比特翻转
    """

    @staticmethod
    def encode(qubit_state: np.ndarray) -> StateVector:
        """
        3-qubit 编码

        |psi> = alpha|0> + beta|1>
        → alpha|000> + beta|111>
        """
        alpha, beta = qubit_state[0], qubit_state[1]

        encoded = np.zeros(8, dtype=complex)
        encoded[0] = alpha  # |000>
        encoded[7] = beta   # |111>

        return StateVector(3, encoded)

    @staticmethod
    def inject_error(state_vector: StateVector, qubit_index: int) -> StateVector:
        """在指定量子比特注入翻转错误"""
        return state_vector.apply_gate(X, [qubit_index])

    @staticmethod
    def correct(state_vector: StateVector) -> StateVector:
        """
        纠错: 使用两个辅助比特检测并纠正翻转

        Syndrome 测量:
        - s0 = q0 XOR q1
        - s1 = q1 XOR q2

        纠错表:
        s0=0, s1=0 → 无错误
        s0=1, s1=0 → q0 翻转
        s0=1, s1=1 → q1 翻转
        s0=0, s1=1 → q2 翻转
        """
        data = state_vector.data
        n = state_vector.num_qubits

        # 计算每个基态的 syndrome
        corrected = np.zeros_like(data)
        for i in range(len(data)):
            if np.abs(data[i]) < 1e-12:
                continue

            # 提取三个比特
            q0 = (i >> (n - 1)) & 1
            q1 = (i >> (n - 2)) & 1
            q2 = (i >> (n - 3)) & 1

            # Syndrome
            s0 = q0 ^ q1
            s1 = q1 ^ q2

            # 纠错
            if s0 == 1 and s1 == 0:
                q0 ^= 1
            elif s0 == 1 and s1 == 1:
                q1 ^= 1
            elif s0 == 0 and s1 == 1:
                q2 ^= 1

            # 重建基态索引
            new_i = (q0 << (n - 1)) | (q1 << (n - 2)) | (q2 << (n - 3))
            corrected[new_i] += data[i]

        # 归一化
        norm = np.linalg.norm(corrected)
        if norm > 1e-12:
            corrected /= norm

        return StateVector(n, corrected)

    @staticmethod
    def decode(state_vector: StateVector) -> np.ndarray:
        """
        解码: 3-qubit → 单量子比特

        |000> → |0>, |111> → |1>
        """
        data = state_vector.data
        n = state_vector.num_qubits

        alpha = 0.0 + 0j
        beta = 0.0 + 0j

        for i in range(len(data)):
            q0 = (i >> (n - 1)) & 1
            q1 = (i >> (n - 2)) & 1
            q2 = (i >> (n - 3)) & 1

            if q0 == 0 and q1 == 0 and q2 == 0:
                alpha += data[i]
            elif q0 == 1 and q1 == 1 and q2 == 1:
                beta += data[i]

        result = np.array([alpha, beta], dtype=complex)
        norm = np.linalg.norm(result)
        if norm > 1e-12:
            result /= norm

        return result


class GroverSearch:
    """
    Grover 搜索算法 — O(sqrt(N)) 搜索 Agent 状态

    步骤:
    1. 初始化均匀叠加态
    2. Oracle: 标记目标态
    3. Diffusion: 放大目标态概率幅
    4. 重复 O(sqrt(N)) 次
    5. 测量
    """

    def __init__(self, num_qubits: int):
        self.num_qubits = num_qubits
        self.dim = 2 ** num_qubits

    def _oracle(self, target: int) -> QuantumGate:
        """
        构造 Oracle: 翻转目标态的相位

        O|x> = (-1)^f(x)|x>, f(target) = 1, 其余为 0
        """
        matrix = np.eye(self.dim, dtype=complex)
        matrix[target, target] = -1.0
        return QuantumGate(name=f"Oracle({target})", matrix=matrix)

    def _diffusion(self) -> QuantumGate:
        """
        构造扩散算子 (Grover 扩散)

        D = 2|s><s| - I, |s> = 均匀叠加态
        """
        s = np.ones(self.dim, dtype=complex) / np.sqrt(self.dim)
        matrix = 2 * np.outer(s, s) - np.eye(self.dim, dtype=complex)
        return QuantumGate(name="Diffusion", matrix=matrix)

    def search(self, target: int,
               rng: Optional[np.random.Generator] = None) -> Dict:
        """
        执行 Grover 搜索

        Args:
            target: 目标态索引 (0 到 2^n - 1)
            rng: 随机数生成器

        Returns:
            {
                'found': int,  # 找到的状态索引
                'iterations': int,  # 迭代次数
                'target_probability': float,  # 目标态概率
            }
        """
        if target < 0 or target >= self.dim:
            raise ValueError(f"Target {target} out of range [0, {self.dim})")

        if rng is None:
            rng = np.random.default_rng()

        # 最优迭代次数 ≈ π/(4·arcsin(1/√N))
        optimal_iters = int(np.pi / (4 * np.arcsin(1.0 / np.sqrt(self.dim))))
        optimal_iters = max(optimal_iters, 1)

        oracle = self._oracle(target)
        diffusion = self._diffusion()

        # 初始化均匀叠加态
        sv = StateVector(self.num_qubits)
        for q in range(self.num_qubits):
            sv = sv.apply_gate(H, [q])

        # Grover 迭代
        for _ in range(optimal_iters):
            sv = sv.apply_gate(oracle)
            sv = sv.apply_gate(diffusion)

        # 测量
        probs = sv.probabilities
        found = int(np.argmax(probs))
        target_prob = float(probs[target])

        return {
            'found': found,
            'iterations': optimal_iters,
            'target_probability': target_prob,
        }

    def search_agent_states(self, agent_states: List[ComplexWaveTensor],
                             target_idx: int,
                             rng: Optional[np.random.Generator] = None) -> Dict:
        """
        在 Agent 状态集合中搜索目标 Agent

        Args:
            agent_states: Agent 状态列表
            target_idx: 目标 Agent 索引
            rng: 随机数生成器

        Returns:
            搜索结果
        """
        n = len(agent_states)
        num_qubits = int(np.ceil(np.log2(max(n, 2))))

        # 构造搜索空间
        searcher = GroverSearch(num_qubits)
        return searcher.search(target_idx, rng=rng)
