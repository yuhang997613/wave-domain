"""WP-7: 编译器 + 协议桥接 — QSLCProtoBridge"""
from .bridge import (
    QSLCProtoBridge,
    CompileArtifact,
    qis_ops_to_wavepacket,
    qis_program_to_wavepacket,
    protocol_to_wavepacket,
    is_qslc_available,
    is_weave_proto_available,
)


__all__ = [
    "QSLCProtoBridge",
    "CompileArtifact",
    "qis_ops_to_wavepacket",
    "qis_program_to_wavepacket",
    "protocol_to_wavepacket",
    "is_qslc_available",
    "is_weave_proto_available",
]
