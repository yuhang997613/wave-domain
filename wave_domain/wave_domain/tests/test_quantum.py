"""
量子计算集成模块测试

test_qubit_state: 量子比特初始化和归一化
test_quantum_gates: H, X, CNOT 门正确性
test_bell_state: 创建和测量 Bell 态
test_circuit_simulation: 多量子比特电路模拟
test_wave_to_quantum: 波张量转量子态
test_quantum_entanglement_link: 纠缠链路连接两个 Agent
test_quantum_teleportation: 隐形传态传递 Agent 状态
test_error_correction: 3-qubit 翻转码纠错
test_grover_search: Grover 搜索 O(sqrt(N))
test_qasm_export: 导出 OpenQASM 2.0
"""

import sys
import os
import numpy as np
import torch
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_domain.quantum.qcircuit import (
    Qubit, QuantumGate, QuantumCircuit, StateVector,
    H, X, Y, Z, CNOT, Toffoli, RX, RY, RZ, SWAP,
    create_bell_state, create_ghz_state,
)
from wave_domain.quantum.qbridge import (
    WaveToQuantum, QuantumToWave,
    QuantumEntanglementLink, QuantumTeleportation,
    QuantumErrorCorrection, GroverSearch,
)
from wave_domain.quantum.qiskit_compat import QiskitAdapter, CirqAdapter, to_qasm
from wave_domain.core.wave_tensor import ComplexWaveTensor


# ───────── test_qubit_state ─────────

def test_qubit_state():
    """量子比特初始化和归一化"""
    # |0> 态
    q0 = Qubit.zero()
    assert abs(q0.alpha - 1.0) < 1e-10
    assert abs(q0.beta) < 1e-10
    assert abs(q0.prob_zero - 1.0) < 1e-10
    assert abs(q0.prob_one) < 1e-10

    # |1> 态
    q1 = Qubit.one()
    assert abs(q1.alpha) < 1e-10
    assert abs(q1.beta - 1.0) < 1e-10
    assert abs(q1.prob_zero) < 1e-10
    assert abs(q1.prob_one - 1.0) < 1e-10

    # |+> 态
    qp = Qubit.plus()
    assert abs(qp.prob_zero - 0.5) < 1e-10
    assert abs(qp.prob_one - 0.5) < 1e-10

    # 自定义态 + 归一化
    q = Qubit(alpha=3.0, beta=4.0)
    assert abs(q.prob_zero - 0.36) < 1e-10  # 9/25
    assert abs(q.prob_one - 0.64) < 1e-10   # 16/25
    assert abs(q.prob_zero + q.prob_one - 1.0) < 1e-10

    # 零向量应抛异常
    with pytest.raises(ValueError):
        Qubit(alpha=0.0, beta=0.0)

    print("  [PASS] test_qubit_state")


# ───────── test_quantum_gates ─────────

def test_quantum_gates():
    """H, X, CNOT 门正确性"""
    # X 门: |0> → |1>
    q0 = Qubit.zero()
    q1 = q0.apply_gate(X)
    assert abs(q1.beta - 1.0) < 1e-10

    # H 门: |0> → |+>
    q0 = Qubit.zero()
    qp = q0.apply_gate(H)
    assert abs(qp.prob_zero - 0.5) < 1e-10
    assert abs(qp.prob_one - 0.5) < 1e-10

    # H|1> = |->
    q1 = Qubit.one()
    qm = q1.apply_gate(H)
    assert abs(qm.prob_zero - 0.5) < 1e-10
    assert abs(qm.prob_one - 0.5) < 1e-10

    # CNOT: |00> → |00>
    sv = StateVector(2)
    sv = sv.apply_gate(CNOT, [0, 1])
    probs = sv.probabilities
    assert abs(probs[0] - 1.0) < 1e-10  # |00>

    # CNOT: |10> → |11>
    sv2 = StateVector(2, np.array([0, 0, 1, 0], dtype=complex))
    sv2 = sv2.apply_gate(CNOT, [0, 1])
    probs2 = sv2.probabilities
    assert abs(probs2[3] - 1.0) < 1e-10  # |11>

    # Y 门
    q0 = Qubit.zero()
    qy = q0.apply_gate(Y)
    assert abs(qy.prob_one - 1.0) < 1e-10

    # Z 门: |1> → -|1>
    q1 = Qubit.one()
    qz = q1.apply_gate(Z)
    assert abs(qz.beta + 1.0) < 1e-10  # -1

    print("  [PASS] test_quantum_gates")


# ───────── test_bell_state ─────────

def test_bell_state():
    """创建和测量 Bell 态"""
    # |Phi+> = (|00> + |11>) / sqrt(2)
    qc = create_bell_state(0)
    sv = qc.get_state_vector()
    probs = sv.probabilities

    # 应该只有 |00> 和 |11> 有概率
    assert abs(probs[0] - 0.5) < 1e-10  # |00>
    assert abs(probs[1]) < 1e-10         # |01>
    assert abs(probs[2]) < 1e-10         # |10>
    assert abs(probs[3] - 0.5) < 1e-10  # |11>

    # 多次测量验证关联性
    rng = np.random.default_rng(42)
    results = qc.simulate(shots=1000, rng=rng)
    counts = results['counts']

    # 应该只有 "00" 和 "11"
    for bitstring in counts:
        assert bitstring in ("00", "11"), f"Unexpected state: {bitstring}"

    # 两者比例应接近 1:1
    c00 = counts.get("00", 0)
    c11 = counts.get("11", 0)
    total = c00 + c11
    assert total == 1000
    # 允许统计波动
    assert 0.35 < c00 / total < 0.65

    print("  [PASS] test_bell_state")


# ───────── test_circuit_simulation ─────────

def test_circuit_simulation():
    """多量子比特电路模拟"""
    # 3-qubit GHZ 态
    qc = create_ghz_state(3)
    sv = qc.get_state_vector()
    probs = sv.probabilities

    # |GHZ> = (|000> + |111>) / sqrt(2)
    assert abs(probs[0] - 0.5) < 1e-10   # |000>
    assert abs(probs[7] - 0.5) < 1e-10   # |111>
    for i in range(1, 7):
        assert abs(probs[i]) < 1e-10

    # 带旋转门的电路
    qc2 = QuantumCircuit(2)
    qc2.add_gate(RY(np.pi / 4), [0])
    qc2.add_gate(CNOT, [0, 1])
    sv2 = qc2.get_state_vector()
    probs2 = sv2.probabilities

    # 验证概率归一
    assert abs(sum(probs2) - 1.0) < 1e-10

    # SWAP 门
    qc3 = QuantumCircuit(2)
    qc3.add_gate(X, [0])  # |10> (index 2)
    qc3.add_gate(SWAP, [0, 1])  # → |01> (index 1)
    sv3 = qc3.get_state_vector()
    probs3 = sv3.probabilities
    assert abs(probs3[1] - 1.0) < 1e-10  # |01> = index 1

    print("  [PASS] test_circuit_simulation")


# ───────── test_wave_to_quantum ─────────

def test_wave_to_quantum():
    """波张量转量子态"""
    # 创建简单的 ComplexWaveTensor
    amplitude = torch.tensor([1.0, 0.0, 0.0, 0.0])
    phase = torch.tensor([0.0, 0.0, 0.0, 0.0])
    wave = ComplexWaveTensor(amplitude=amplitude, phase=phase)

    # 转换为量子态
    sv = WaveToQuantum.convert(wave)
    probs = sv.probabilities

    # 应该是 |00> 态
    assert abs(probs[0] - 1.0) < 1e-10
    assert sv.num_qubits == 2

    # 反向转换
    wave_back = QuantumToWave.convert(sv)
    assert isinstance(wave_back, ComplexWaveTensor)
    assert abs(wave_back.norm - 1.0) < 1e-6

    # 从振幅和相位构造
    amp = np.array([1.0, 1.0], dtype=np.float64)
    ph = np.array([0.0, np.pi / 2], dtype=np.float64)
    sv2 = WaveToQuantum.convert_amplitude_phase(amp, ph)
    assert sv2.num_qubits == 1
    probs2 = sv2.probabilities
    assert abs(sum(probs2) - 1.0) < 1e-10

    print("  [PASS] test_wave_to_quantum")


# ───────── test_quantum_entanglement_link ─────────

def test_quantum_entanglement_link():
    """纠缠链路连接两个 Agent"""
    link = QuantumEntanglementLink(agent_a_id=0, agent_b_id=1)

    # 建立纠缠
    sv = link.establish()
    assert link.is_entangled

    # 验证 Bell 态
    probs = sv.probabilities
    assert abs(probs[0] - 0.5) < 1e-10  # |00>
    assert abs(probs[3] - 0.5) < 1e-10  # |11>

    # 关联两个 Agent 的波函数
    wave_a = ComplexWaveTensor.random((4,))
    wave_b = ComplexWaveTensor.random((4,))
    result = link.correlate(wave_a, wave_b)
    assert isinstance(result, ComplexWaveTensor)
    assert result.shape == wave_a.shape

    print("  [PASS] test_quantum_entanglement_link")


# ───────── test_quantum_teleportation ─────────

def test_quantum_teleportation():
    """隐形传态传递 Agent 状态"""
    rng = np.random.default_rng(42)

    # 传态 |0>
    state0 = np.array([1.0 + 0j, 0.0 + 0j])
    result0 = QuantumTeleportation.teleport(state0, rng=rng)
    assert abs(np.abs(result0[0]) ** 2 - 1.0) < 0.1  # 允许统计误差

    # 传态 |1>
    state1 = np.array([0.0 + 0j, 1.0 + 0j])
    result1 = QuantumTeleportation.teleport(state1, rng=rng)
    assert abs(np.abs(result1[1]) ** 2 - 1.0) < 0.1

    # 传态 |+>
    state_plus = np.array([1.0 / np.sqrt(2), 1.0 / np.sqrt(2)])
    result_plus = QuantumTeleportation.teleport(state_plus, rng=rng)
    # 保真度应该很高
    fidelity = abs(np.dot(state_plus.conj(), result_plus)) ** 2
    assert fidelity > 0.8

    # 传态 Agent 波函数
    wave = ComplexWaveTensor.random((4,))
    teleported = QuantumTeleportation.teleport_agent_state(wave, rng=rng)
    assert isinstance(teleported, ComplexWaveTensor)
    assert teleported.shape == wave.shape

    print("  [PASS] test_quantum_teleportation")


# ───────── test_error_correction ─────────

def test_error_correction():
    """3-qubit 翻转码纠错"""
    qec = QuantumErrorCorrection

    # 编码 |0>
    state0 = np.array([1.0 + 0j, 0.0 + 0j])
    encoded0 = qec.encode(state0)
    probs0 = encoded0.probabilities
    assert abs(probs0[0] - 1.0) < 1e-10  # |000>
    assert abs(probs0[7]) < 1e-10         # |111>

    # 编码 |1>
    state1 = np.array([0.0 + 0j, 1.0 + 0j])
    encoded1 = qec.encode(state1)
    probs1 = encoded1.probabilities
    assert abs(probs1[7] - 1.0) < 1e-10  # |111>

    # 注入错误到 qubit 0 并纠错
    encoded_err = qec.inject_error(encoded0, 0)
    corrected = qec.correct(encoded_err)
    decoded = qec.decode(corrected)
    # 应恢复为 |0>
    assert abs(np.abs(decoded[0]) ** 2 - 1.0) < 1e-10

    # 注入错误到 qubit 1 并纠错
    encoded_err1 = qec.inject_error(encoded1, 1)
    corrected1 = qec.correct(encoded_err1)
    decoded1 = qec.decode(corrected1)
    # 应恢复为 |1>
    assert abs(np.abs(decoded1[1]) ** 2 - 1.0) < 1e-10

    # 注入错误到 qubit 2 并纠错
    encoded_err2 = qec.inject_error(encoded0, 2)
    corrected2 = qec.correct(encoded_err2)
    decoded2 = qec.decode(corrected2)
    assert abs(np.abs(decoded2[0]) ** 2 - 1.0) < 1e-10

    print("  [PASS] test_error_correction")


# ───────── test_grover_search ─────────

def test_grover_search():
    """Grover 搜索 O(sqrt(N))"""
    rng = np.random.default_rng(42)

    # 3-qubit 搜索空间 (N=8)
    grover = GroverSearch(num_qubits=3)
    target = 5

    result = grover.search(target, rng=rng)

    # 应找到目标
    assert result['found'] == target
    # 目标概率应显著高于均匀分布 (1/8 = 0.125)
    assert result['target_probability'] > 0.5
    # 迭代次数应为 O(sqrt(N)) ≈ 2
    assert result['iterations'] <= 3

    # 4-qubit 搜索空间 (N=16)
    grover4 = GroverSearch(num_qubits=4)
    target4 = 10
    result4 = grover4.search(target4, rng=rng)
    assert result4['target_probability'] > 0.3
    assert result4['iterations'] <= 4  # O(sqrt(16)) = 4

    # Agent 状态搜索
    agent_states = [ComplexWaveTensor.random((4,)) for _ in range(4)]
    search_result = grover.search_agent_states(agent_states, target_idx=2, rng=rng)
    assert search_result['found'] == 2

    print("  [PASS] test_grover_search")


# ───────── test_qasm_export ─────────

def test_qasm_export():
    """导出 OpenQASM 2.0"""
    # 创建 Bell 态电路
    qc = create_bell_state(0)
    qasm_str = to_qasm(qc)

    # 验证 QASM 格式
    assert "OPENQASM 2.0;" in qasm_str
    assert 'include "qelib1.inc";' in qasm_str
    assert "qreg q[2];" in qasm_str
    assert "creg c[2];" in qasm_str
    assert "h q[0];" in qasm_str
    assert "cx q[0], q[1];" in qasm_str
    assert "measure q[0] -> c[0];" in qasm_str
    assert "measure q[1] -> c[1];" in qasm_str

    # 带旋转门的电路
    qc2 = QuantumCircuit(2)
    qc2.add_gate(RY(np.pi / 2), [0])
    qc2.add_gate(CNOT, [0, 1])
    qasm2 = to_qasm(qc2)
    assert "ry(" in qasm2
    assert "cx q[0], q[1];" in qasm2

    # Qiskit 适配器 (优雅降级)
    adapter = QiskitAdapter(qc)
    qiskit_circuit = adapter.to_qiskit()
    # 不论 qiskit 是否安装，都不应抛异常
    if adapter.is_available:
        assert qiskit_circuit is not None
    else:
        assert qiskit_circuit is None

    # Cirq 适配器 (优雅降级)
    cirq_adapter = CirqAdapter(qc)
    cirq_circuit = cirq_adapter.to_cirq()
    if cirq_adapter.is_available:
        assert cirq_circuit is not None
    else:
        assert cirq_circuit is None

    print("  [PASS] test_qasm_export")


if __name__ == "__main__":
    test_qubit_state()
    test_quantum_gates()
    test_bell_state()
    test_circuit_simulation()
    test_wave_to_quantum()
    test_quantum_entanglement_link()
    test_quantum_teleportation()
    test_error_correction()
    test_grover_search()
    test_qasm_export()
    print("\n=== All quantum tests passed! ===")
