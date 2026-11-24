"""
wave_domain.core — 核心模块

- wave_tensor: 统一复波张量 ComplexWaveTensor
- config: 全域配置系统 WaveDomainConfig
"""

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.core.config import (
    WaveDomainConfig, AgentConfig, WorldConfig, CommConfig,
    SyncConfig, EmergenceConfig, SchedulerConfig,
    ELNNConfig, CognitionConfig, MetaCognitionConfig
)

__all__ = [
    "ComplexWaveTensor",
    "WaveDomainConfig",
    "AgentConfig",
    "WorldConfig",
    "CommConfig",
    "SyncConfig",
    "EmergenceConfig",
    "SchedulerConfig",
    "ELNNConfig",
    "CognitionConfig",
    "MetaCognitionConfig",
]
