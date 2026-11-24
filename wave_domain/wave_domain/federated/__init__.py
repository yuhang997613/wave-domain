"""
federated — 联邦学习与分布式训练模块

波域联邦学习架构:
- FederatedClient: 本地客户端，私有数据训练
- FederatedServer: 联邦服务器，协调训练轮次
- SecureAggregator: 安全聚合，保护梯度隐私
- CommunicationChannel: 通信协议，模拟网络条件
"""

from wave_domain.federated.client import (
    FederatedClient,
    LocalTrainer,
    GradientComputer,
    PrivacyEngine,
    LocalDataset,
    ClientState,
)
from wave_domain.federated.server import (
    FederatedServer,
    AggregationStrategy,
    ClientSelector,
    RoundManager,
    GlobalModel,
    ConvergenceDetector,
)
from wave_domain.federated.secure_agg import (
    SecureAggregator,
    SecretSharing,
    MaskingProtocol,
    DifferentialPrivacy,
    PrivacyAccountant,
    VerifyAggregation,
)
from wave_domain.federated.communication import (
    Message,
    CommunicationChannel,
    Compression,
    AsyncProtocol,
    BandwidthMonitor,
    CommunicationCost,
)

__all__ = [
    # Client
    "FederatedClient",
    "LocalTrainer",
    "GradientComputer",
    "PrivacyEngine",
    "LocalDataset",
    "ClientState",
    # Server
    "FederatedServer",
    "AggregationStrategy",
    "ClientSelector",
    "RoundManager",
    "GlobalModel",
    "ConvergenceDetector",
    # Secure Aggregation
    "SecureAggregator",
    "SecretSharing",
    "MaskingProtocol",
    "DifferentialPrivacy",
    "PrivacyAccountant",
    "VerifyAggregation",
    # Communication
    "Message",
    "CommunicationChannel",
    "Compression",
    "AsyncProtocol",
    "BandwidthMonitor",
    "CommunicationCost",
]
