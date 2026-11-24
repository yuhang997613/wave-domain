"""
全域波域Agent系统配置

统一管理系统所有参数: 物理世界、Agent、通信、同步、涌现、调度
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List


@dataclass
class ELNNConfig:
    """ELNN 情感液态网络配置"""
    input_dim: int = 129
    emotion_dim: int = 8
    memory_dim: int = 64
    hidden_dim: int = 256
    num_neurons: int = 32
    tension_sensitivity: float = 0.5
    band_activation: bool = True


@dataclass
class CognitionConfig:
    """认知层配置"""
    input_dim: int = 256
    hidden_dim: int = 512
    output_dim: int = 256
    attention_heads: int = 4
    working_memory_slots: int = 256
    predictive_coding: bool = True


@dataclass
class MetaCognitionConfig:
    """元认知层配置"""
    input_dim: int = 512  # cognition + emotion
    hidden_dim: int = 256
    output_dim: int = 128  # decision
    reflection_enabled: bool = True
    learning_rate: float = 0.01


@dataclass
class AgentConfig:
    """单个Agent配置"""
    agent_id: int = 0
    world_dim: int = 3
    
    # 三层认知
    elnn_config: ELNNConfig = field(default_factory=ELNNConfig)
    cognition_config: CognitionConfig = field(default_factory=CognitionConfig)
    meta_config: MetaCognitionConfig = field(default_factory=MetaCognitionConfig)
    
    # Kuramoto同步
    mean_freq: float = 1.0
    freq_std: float = 0.1
    
    # 探索
    enable_exploration: bool = True
    exploration_rate: float = 0.01
    
    # 通信
    max_message_targets: int = 10


@dataclass
class WorldConfig:
    """物理世界配置"""
    # 弦振动
    string_length: float = 1.0
    string_tension: float = 1.0
    n_modes: int = 64
    
    # TDA
    enable_tda: bool = True
    tda_update_interval: int = 10
    
    # 量子
    quantum_evolve: bool = True
    n_levels: int = 129
    
    # 紧致化
    cy_manifold: str = "quintic_threefold"
    flux_config: Dict[str, Any] = field(default_factory=dict)
    
    # 混沌
    chaos_control: bool = True
    
    # 时间步长
    dt: float = 0.01
    world_dim: int = 3


@dataclass
class CommConfig:
    """通信系统配置"""
    n_comm_channels: int = 100
    fdm_base_freq: float = 1e9  # 1 GHz
    fdm_spacing: float = 100e6  # 100 MHz
    modulation_scheme: str = "QPSK"  # QPSK, QAM, 偏振
    entanglement_strength: float = 0.9
    channel_length: float = 1.0
    loss_coefficient: float = 0.01
    max_entangled_pairs: int = 10000


@dataclass
class SyncConfig:
    """同步系统配置"""
    n_agents: int = 1000
    coupling_strength: float = 1.0
    adaptive_coupling: bool = True
    hierarchical_sync: bool = True
    cluster_size: int = 100  # 每簇Agent数
    sync_threshold: float = 0.7
    update_interval: int = 1


@dataclass
class EmergenceConfig:
    """情感涌现配置"""
    n_agents: int = 1000
    emotion_dim: int = 8
    propagation_steps: int = 3
    propagation_coupling: float = 0.1
    resonance_steps: int = 3
    
    # 涌现模块
    collective_memory: bool = True
    creative_emergence: bool = True
    social_structure: bool = True
    cultural_transmission: bool = True
    
    # 极化检测
    polarization_threshold: float = 0.5
    
    # 反馈
    feedback_strength: float = 0.3


@dataclass
class SchedulerConfig:
    """调度器配置"""
    max_pcu_per_task: int = 4
    min_pcu_per_task: int = 1
    priority_boost_factor: float = 1.5
    load_balancing: bool = True
    target_utilization: float = 0.8


@dataclass
class WaveDomainConfig:
    """
    全域波域Agent系统总配置
    
    整合所有子系统配置，统一管理
    """
    # 系统规模
    n_agents: int = 1000
    n_pcu: int = 10000
    
    # 子系统配置
    agent: AgentConfig = field(default_factory=AgentConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    comm: CommConfig = field(default_factory=CommConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    emergence: EmergenceConfig = field(default_factory=EmergenceConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    
    # 全局参数
    device: str = "cpu"  # "cpu" / "cuda"
    dtype: str = "float32"  # "float16" / "float32" / "float64"
    
    # 模拟参数
    world_dt: float = 0.01
    n_steps: int = 1000
    save_interval: int = 100
    
    # 开关
    enable_communication: bool = True
    enable_synchronization: bool = True
    enable_emergence: bool = True
    enable_physics: bool = True
    enable_tda: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典 (用于序列化)"""
        return {
            "n_agents": self.n_agents,
            "n_pcu": self.n_pcu,
            "device": self.device,
            "dtype": self.dtype,
            "world_dt": self.world_dt,
            "n_steps": self.n_steps,
            "save_interval": self.save_interval,
            "enable_communication": self.enable_communication,
            "enable_synchronization": self.enable_synchronization,
            "enable_emergence": self.enable_emergence,
            "enable_physics": self.enable_physics,
            "enable_tda": self.enable_tda,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'WaveDomainConfig':
        """从字典创建"""
        cfg = cls()
        for key, value in data.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
        return cfg
    
    @classmethod
    def micro(cls) -> 'WaveDomainConfig':
        """微型配置: 10-100 Agent"""
        cfg = cls()
        cfg.n_agents = 50
        cfg.n_pcu = 100
        cfg.sync.cluster_size = 50
        cfg.emergence.collective_memory = False
        cfg.emergence.creative_emergence = False
        cfg.enable_tda = False
        return cfg
    
    @classmethod
    def small(cls) -> 'WaveDomainConfig':
        """小型配置: 100-1000 Agent"""
        cfg = cls()
        cfg.n_agents = 500
        cfg.n_pcu = 5000
        cfg.sync.cluster_size = 100
        return cfg
    
    @classmethod
    def medium(cls) -> 'WaveDomainConfig':
        """中型配置: 1K-10K Agent"""
        cfg = cls()
        cfg.n_agents = 5000
        cfg.n_pcu = 50000
        cfg.sync.cluster_size = 100
        cfg.sync.hierarchical_sync = True
        return cfg
    
    @classmethod
    def large(cls) -> 'WaveDomainConfig':
        """大型配置: 10K-100K Agent"""
        cfg = cls()
        cfg.n_agents = 50000
        cfg.n_pcu = 500000
        cfg.sync.cluster_size = 500
        cfg.sync.hierarchical_sync = True
        cfg.sync.adaptive_coupling = True
        cfg.device = "cuda"
        cfg.dtype = "float16"
        return cfg
