"""wave_domain.integration — 主框架集成层

将 wave_domain 桥接到 WeaveSummer 主框架
(weave_summer_os.string_world / agent_sync / neurocognitive / hierarchical_brain_phase3)。

关键能力:
  - GlobalConfig  : 统一配置中心 (dot-path, YAML/JSON, 环境变量, 模式校验, 单例)
  - GlobalState   : 跨模块状态同步 (pub-sub, 版本号, 差分, 锁, 同步屏障)
  - Bridges       : 主框架各子系统的桥接器 (data translator + event router + circuit breaker)
  - E2EPipeline   : 端到端数据管线 (sensors -> wave_domain -> bridges -> main framework)
"""

from .global_config import GlobalConfig, ConfigSchema, ConfigValidationError
from .global_state import (
    GlobalState,
    StateVersion,
    StateSubscriber,
    StateDelta,
    LockManager,
    SyncBarrier,
)
from .bridges import (
    StringWorldBridge,
    AgentSyncBridge,
    NeurocognitiveBridge,
    HierarchicalBrainBridge,
    BridgeBase,
    BridgeStatus,
)
from .e2e_pipeline import (
    E2EPipeline,
    PipelineStage,
    Backpressure,
    BackpressureMode,
    CircuitBreaker,
    MetricsCollector,
    HealthCheck,
    StageMetrics,
)

__all__ = [
    "GlobalConfig", "ConfigSchema", "ConfigValidationError",
    "GlobalState", "StateVersion", "StateSubscriber", "StateDelta",
    "LockManager", "SyncBarrier",
    "StringWorldBridge", "AgentSyncBridge", "NeurocognitiveBridge",
    "HierarchicalBrainBridge", "BridgeBase", "BridgeStatus",
    "E2EPipeline", "PipelineStage", "Backpressure", "BackpressureMode",
    "CircuitBreaker", "MetricsCollector", "HealthCheck", "StageMetrics",
]
