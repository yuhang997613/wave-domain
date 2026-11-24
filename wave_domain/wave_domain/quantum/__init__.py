"""
wave_domain.quantum — 量子计算集成模块

量子电路模拟 + 波域桥接 + Qiskit/Cirq兼容

波为基，量子为弦，纠缠为桥。
"""

from wave_domain.quantum.qcircuit import (
    Qubit,
    QuantumGate,
    QuantumCircuit,
    StateVector,
    Measurement,
    H, X, Y, Z, CNOT, Toffoli, RX, RY, RZ, SWAP,
)
from wave_domain.quantum.qbridge import (
    WaveToQuantum,
    QuantumToWave,
    QuantumEntanglementLink,
    QuantumTeleportation,
    QuantumErrorCorrection,
    GroverSearch,
)
from wave_domain.quantum.qiskit_compat import QiskitAdapter, CirqAdapter

__all__ = [
    "Qubit",
    "QuantumGate",
    "QuantumCircuit",
    "StateVector",
    "Measurement",
    "H", "X", "Y", "Z", "CNOT", "Toffoli", "RX", "RY", "RZ", "SWAP",
    "WaveToQuantum",
    "QuantumToWave",
    "QuantumEntanglementLink",
    "QuantumTeleportation",
    "QuantumErrorCorrection",
    "GroverSearch",
    "QiskitAdapter",
    "CirqAdapter",
]
