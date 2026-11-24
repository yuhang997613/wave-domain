"""
Qiskit / Cirq 兼容层 — 优雅降级

QiskitAdapter: 内部电路 → Qiskit 格式 (如已安装)
CirqAdapter: 内部电路 → Cirq 格式 (如已安装)
两者在库未安装时优雅降级
导出电路描述为 OpenQASM 2.0 字符串
"""

from typing import Optional, List, Dict, TYPE_CHECKING

from wave_domain.quantum.qcircuit import QuantumCircuit, QuantumGate, H, X, Y, Z, CNOT, SWAP


class QiskitAdapter:
    """
    内部 QuantumCircuit → Qiskit QuantumCircuit 转换器

    如果 qiskit 未安装，to_qiskit() 返回 None
    """

    def __init__(self, circuit: QuantumCircuit):
        self._circuit = circuit

    def to_qiskit(self):
        """
        转换为 Qiskit QuantumCircuit

        Returns:
            qiskit.QuantumCircuit 或 None (qiskit 未安装时)
        """
        try:
            from qiskit import QuantumCircuit as QiskitCircuit
        except ImportError:
            return None

        qc = QiskitCircuit(self._circuit.num_qubits)

        for gate, qubit_indices in self._circuit.gates:
            self._apply_gate_to_qiskit(qc, gate, qubit_indices)

        return qc

    def _apply_gate_to_qiskit(self, qc, gate: QuantumGate, indices: List[int]):
        """将单个门应用到 Qiskit 电路"""
        name = gate.name

        if name == "H":
            qc.h(indices[0])
        elif name == "X":
            qc.x(indices[0])
        elif name == "Y":
            qc.y(indices[0])
        elif name == "Z":
            qc.z(indices[0])
        elif name == "CNOT":
            qc.cx(indices[0], indices[1])
        elif name == "SWAP":
            qc.swap(indices[0], indices[1])
        elif name.startswith("RX"):
            theta = self._parse_rotation_angle(name)
            qc.rx(theta, indices[0])
        elif name.startswith("RY"):
            theta = self._parse_rotation_angle(name)
            qc.ry(theta, indices[0])
        elif name.startswith("RZ"):
            theta = self._parse_rotation_angle(name)
            qc.rz(theta, indices[0])
        else:
            # 通用门: 使用单位矩阵
            try:
                from qiskit.circuit.library import UnitaryGate
                qc.append(UnitaryGate(gate.matrix), indices)
            except (ImportError, Exception):
                pass

    @staticmethod
    def _parse_rotation_angle(name: str) -> float:
        """从门名解析旋转角度, e.g. 'RX(1.5708)' → 1.5708"""
        try:
            start = name.index('(') + 1
            end = name.index(')')
            return float(name[start:end])
        except (ValueError, IndexError):
            return 0.0

    @property
    def is_available(self) -> bool:
        """Qiskit 是否可用"""
        try:
            import qiskit
            return True
        except ImportError:
            return False


class CirqAdapter:
    """
    内部 QuantumCircuit → Cirq Circuit 转换器

    如果 cirq 未安装，to_cirq() 返回 None
    """

    def __init__(self, circuit: QuantumCircuit):
        self._circuit = circuit

    def to_cirq(self):
        """
        转换为 Cirq Circuit

        Returns:
            cirq.Circuit 或 None (cirq 未安装时)
        """
        try:
            import cirq
        except ImportError:
            return None

        qubits = cirq.LineQubit.range(self._circuit.num_qubits)
        circuit = cirq.Circuit()

        for gate, qubit_indices in self._circuit.gates:
            op = self._to_cirq_op(cirq, gate, qubits, qubit_indices)
            if op is not None:
                circuit.append(op)

        return circuit

    def _to_cirq_op(self, cirq, gate: QuantumGate, qubits, indices: List[int]):
        """将门转换为 Cirq 操作"""
        name = gate.name
        target_qubits = [qubits[i] for i in indices]

        if name == "H":
            return cirq.H(target_qubits[0])
        elif name == "X":
            return cirq.X(target_qubits[0])
        elif name == "Y":
            return cirq.Y(target_qubits[0])
        elif name == "Z":
            return cirq.Z(target_qubits[0])
        elif name == "CNOT":
            return cirq.CNOT(target_qubits[0], target_qubits[1])
        elif name == "SWAP":
            return cirq.SWAP(target_qubits[0], target_qubits[1])
        elif name.startswith("RX"):
            theta = QiskitAdapter._parse_rotation_angle(name)
            return cirq.rx(theta).on(target_qubits[0])
        elif name.startswith("RY"):
            theta = QiskitAdapter._parse_rotation_angle(name)
            return cirq.ry(theta).on(target_qubits[0])
        elif name.startswith("RZ"):
            theta = QiskitAdapter._parse_rotation_angle(name)
            return cirq.rz(theta).on(target_qubits[0])
        else:
            # 通用门: 使用 MatrixGate
            try:
                return cirq.MatrixGate(gate.matrix).on(*target_qubits)
            except Exception:
                return None

    @property
    def is_available(self) -> bool:
        """Cirq 是否可用"""
        try:
            import cirq
            return True
        except ImportError:
            return False


def to_qasm(circuit: QuantumCircuit) -> str:
    """
    将内部 QuantumCircuit 导出为 OpenQASM 2.0 字符串

    支持的门: h, x, y, z, cx, ccx, swap, rx, ry, rz

    Args:
        circuit: 内部量子电路

    Returns:
        OpenQASM 2.0 字符串
    """
    n = circuit.num_qubits

    lines = [
        "OPENQASM 2.0;",
        'include "qelib1.inc";',
        f"qreg q[{n}];",
        f"creg c[{n}];",
    ]

    for gate, qubit_indices in circuit.gates:
        name = gate.name
        q_args = ", ".join(f"q[{i}]" for i in qubit_indices)

        if name == "H":
            lines.append(f"h {q_args};")
        elif name == "X":
            lines.append(f"x {q_args};")
        elif name == "Y":
            lines.append(f"y {q_args};")
        elif name == "Z":
            lines.append(f"z {q_args};")
        elif name == "CNOT":
            lines.append(f"cx {q_args};")
        elif name == "Toffoli":
            lines.append(f"ccx {q_args};")
        elif name == "SWAP":
            lines.append(f"swap {q_args};")
        elif name.startswith("RX"):
            theta = QiskitAdapter._parse_rotation_angle(name)
            lines.append(f"rx({theta}) {q_args};")
        elif name.startswith("RY"):
            theta = QiskitAdapter._parse_rotation_angle(name)
            lines.append(f"ry({theta}) {q_args};")
        elif name.startswith("RZ"):
            theta = QiskitAdapter._parse_rotation_angle(name)
            lines.append(f"rz({theta}) {q_args};")
        else:
            # 不支持的门，注释标注
            lines.append(f"// unsupported gate: {name} on {q_args}")

    # 测量
    for i in range(n):
        lines.append(f"measure q[{i}] -> c[{i}];")

    return "\n".join(lines)
