"""WeaveBridge — Wave-domain cross-subsystem unification

把 WeaveSummer 8 个独立子系统 (string_world / agent_sync / neurocognitive /
hierarchical_brain / wave_domain / papercrane / weave_summer_os / qslc+weave_proto)
通过统一的 WavePacket 桥接为可推理的计算母体。

哲学: "一切计算都是波的传播" — 让数据在子系统之间以"波"的形式流动。

作者: Trae IDE + 用户协作
版本: v1.0.0 (P5 + P6 + P7 完成 — 8/8 WP)
日期: 2026-06-18
"""

__version__ = "1.0.0"
__codename__ = "Full-Bridge-8-Subsystems"

# 核心: WavePacket + 算子 + 注册表
from .core.wave_packet import WavePacket
from .core.operators import (
    encode, decode, propagate, synchronize, fuse, entropy,
    uncompute, embed, WaveOperatorError
)
from .core.registry import SubsystemRegistry, registry, register_subsystem

# 8 个连接点 (P5: WP-1, WP-2, WP-3, WP-8 + P6: WP-4, WP-5, WP-6 + P7: WP-7)
from .sync.kuramoto_shared import SharedKuramotoEngine
from .quantum.prob_native_bridge import QuantumStateAsDistribution
from .calabi.cy_wave_embedding import CalabiYauWaveEmbedding
from .integrations.papercrane_native import PapercraneBackedIntegrations

# P5 增强: WaveKPI + 真实集成
from .benchmark.wave_kpi import WaveKPI
from .integrations.papercrane_real import (
    encode_papercrane, decode_to_papercrane, is_papercrane_available
)
from .integrations.wos_real import (
    encode_distribution, decode_to_distribution, is_wos_available
)

# P6 增强: WP-4 情感注入
from .affect import (
    EmotionSource, EmotionInjectedSync, is_emotion_source_available,
)

# P6 增强: WP-5 节律调度
from .rhythm import (
    RhythmState, RhythmSource, RhythmTask, RhythmDrivenScheduler,
    is_chrono_available, is_brain_rhythm_available,
)

# P6 增强: WP-6 跨子系统基准
from .benchmark.cross_paradigm_compare import (
    CrossSubsystemBenchmark,
    CrossParadigmResult,
    SubsystemResult,
    standard_workload,
    NumPyAdapter, StringWorldAdapter, PapercraneAdapter,
    WeaveSummerOSAdapter, AgentSyncAdapter,
)

# P7 增强: WP-7 编译器 + 协议桥接
from .compiler import (
    QSLCProtoBridge, CompileArtifact,
    qis_ops_to_wavepacket, qis_program_to_wavepacket, protocol_to_wavepacket,
    is_qslc_available, is_weave_proto_available,
)

__all__ = [
    # Core
    "WavePacket",
    "encode", "decode", "propagate", "synchronize", "fuse", "entropy",
    "uncompute", "embed", "WaveOperatorError",
    "SubsystemRegistry", "registry", "register_subsystem",
    # WP-1
    "CalabiYauWaveEmbedding",
    # WP-2
    "QuantumStateAsDistribution",
    # WP-3
    "SharedKuramotoEngine",
    # WP-8
    "PapercraneBackedIntegrations",
    # P5 增强
    "WaveKPI",
    "encode_papercrane", "decode_to_papercrane", "is_papercrane_available",
    "encode_distribution", "decode_to_distribution", "is_wos_available",
    # P6 WP-4: 情感注入
    "EmotionSource", "EmotionInjectedSync", "is_emotion_source_available",
    # P6 WP-5: 节律调度
    "RhythmState", "RhythmSource", "RhythmTask", "RhythmDrivenScheduler",
    "is_chrono_available", "is_brain_rhythm_available",
    # P6 WP-6: 跨子系统基准
    "CrossSubsystemBenchmark", "CrossParadigmResult", "SubsystemResult",
    "standard_workload", "NumPyAdapter", "StringWorldAdapter",
    "PapercraneAdapter", "WeaveSummerOSAdapter", "AgentSyncAdapter",
    # P7 WP-7: 编译器 + 协议
    "QSLCProtoBridge", "CompileArtifact",
    "qis_ops_to_wavepacket", "qis_program_to_wavepacket", "protocol_to_wavepacket",
    "is_qslc_available", "is_weave_proto_available",
]
