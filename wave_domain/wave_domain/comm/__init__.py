"""wave_domain.comm — 通信模块"""
from wave_domain.comm.fdm_router import FDMRouter, Channel
from wave_domain.comm.wave_comm import (
    QuantumModulator, VacuumChannel, EntanglementManager,
    CommQualityMonitor, WaveCommManager, CommResult
)
from wave_domain.comm.rtl_bridge import RTLPortSimulator, RTLBusBridge, Signal, Register, Wire
from wave_domain.comm.qtx_simulator import (
    QTXControllerSimulator, QTXChannelSimulator, TXRequest, TXResult,
    ConfigMode, ProtocolType, ChannelState, PipelineStage, ECCType
)
from wave_domain.comm.qproto_simulator import (
    QuantumProtocolStack, AppMessage, QuantumPacket, StackStatus,
    L67Encoder, L5SessionManager, L4Transport, L3Network, L12Handler,
    SessionState, L4TransportState
)
from wave_domain.comm.rtl_wave_comm import WaveDomainRTLComm, RTLCommResult
from wave_domain.comm.papercrane_bridge import PapercraneWaveBridge, PapercraneWaveState
from wave_domain.comm.neurocognitive_bridge import NeurocognitiveWaveBridge, NeurocognitiveConfig
from wave_domain.comm.thousand_crane_bridge import ThousandCraneWaveDomainBridge, GlobalSystemState
from wave_domain.comm.wave_tensor_bridge import (
    StringWorldBridge, NeurocognitiveBridge, AgentSyncBridge,
    HierarchicalBrainBridge, WaveTensorBridgeHub,
)

__all__ = [
    'FDMRouter', 'Channel',
    'QuantumModulator', 'VacuumChannel', 'EntanglementManager',
    'CommQualityMonitor', 'WaveCommManager', 'CommResult',
    'RTLPortSimulator', 'RTLBusBridge', 'Signal', 'Register', 'Wire',
    'QTXControllerSimulator', 'QTXChannelSimulator', 'TXRequest', 'TXResult',
    'ConfigMode', 'ProtocolType', 'ChannelState', 'PipelineStage', 'ECCType',
    'QuantumProtocolStack', 'AppMessage', 'QuantumPacket', 'StackStatus',
    'L67Encoder', 'L5SessionManager', 'L4Transport', 'L3Network', 'L12Handler',
    'SessionState', 'L4TransportState',
    'WaveDomainRTLComm', 'RTLCommResult',
    'PapercraneWaveBridge', 'PapercraneWaveState',
    'NeurocognitiveWaveBridge', 'NeurocognitiveConfig',
    'ThousandCraneWaveDomainBridge', 'GlobalSystemState',
    'StringWorldBridge', 'NeurocognitiveBridge', 'AgentSyncBridge',
    'HierarchicalBrainBridge', 'WaveTensorBridgeHub',
]
