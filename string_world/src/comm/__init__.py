"""
弦理论模拟世界 - 通信模块

本模块提供光脉冲通信协议:
- LightPulse: 光脉冲
- PulseSequence: 脉冲序列
- VacuumChannel: 真空通道
- QuantumModulation: 量子调制
"""

from .optical_comm import (
    LightPulse,
    PulseSequence,
    VacuumChannel,
    QuantumModulation,
    ModulationScheme,
)

__all__ = [
    'LightPulse',
    'PulseSequence',
    'VacuumChannel',
    'QuantumModulation',
    'ModulationScheme',
]

__version__ = '0.1.0'
