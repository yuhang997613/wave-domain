"""WP-7: 编译器 + 协议桥接 — QSLCProtoBridge

把 QSL 编译器 (weave_summer_os.qsl.compiler.QSLCompiler) 和
weave_proto 协议翻译器 (x86 / DXBC / IP / TCP / UDP) 编织为统一桥接,
让所有编译产物和协议解析结果以 WavePacket 形式跨子系统流动。

工作流:
    1) 编译: qs 源文件 → qslc.exe → .qis2 字节码 → QISProgram → WavePacket
    2) 协议: 二进制数据 → weave_proto → QIS 操作列表 → WavePacket
    3) 跨翻译: 同一 QSL 在不同协议下等价 (验证)

优雅降级:
    - qslc.exe / QSLCompiler 不可用 → 纯 Python mock
    - weave_proto 不可用 → 内置 mock 实现
    - 任一不可用都返回标记过的 WavePacket
"""
from __future__ import annotations

import struct
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field

from ..core.wave_packet import WavePacket
from ..core.registry import register_subsystem


# ============================================================
# 可用性探测
# ============================================================
def is_qslc_available() -> bool:
    """检查真实 QSL 编译器 (qslc.exe) 是否可用"""
    try:
        from weave_summer_os.qsl.compiler import QSLCompiler
        c = QSLCompiler()
        return c.is_available()
    except Exception:
        return False


def is_weave_proto_available() -> bool:
    """检查 weave_proto 协议翻译器是否可用"""
    try:
        from weave_proto import Weave_proto  # noqa
        return True
    except Exception:
        return False


# ============================================================
# 内置 weave_proto 兼容实现 (优雅降级)
# ============================================================
class _BuiltinProtoTranslator:
    """内置协议翻译器 (不依赖 weave_proto.py 文件)

    解析: x86 字节码, DXBC shader, IP/TCP/UDP 包
    输出: QIS 操作列表
    """

    def __init__(self):
        self.qis_ops: List[Tuple[str, str]] = []

    def _add(self, op: str, args: str = ""):
        self.qis_ops.append((op, args))

    def parse_x86(self, data: bytes) -> List[Tuple[str, str]]:
        self.qis_ops = []
        if len(data) < 2:
            self._add("SYS.NOP")
            return self.qis_ops
        if data[:2] == b"MZ":
            self._add("// PE executable detected")
            pe_off = struct.unpack_from('<I', data, 0x3C)[0] if len(data) > 0x3C else 0
            if pe_off > 0 and len(data) > pe_off + 4 and data[pe_off:pe_off + 4] == b'PE\x00\x00':
                self._add("// PE32/PE32+ format")
                machine = struct.unpack_from('<H', data, pe_off + 4)[0]
                self._add(f"// Machine: 0x{machine:04x}")
        i = 0
        while i < min(len(data), 256):
            byte = data[i]
            if byte == 0x90:
                self._add("QOP.QRN", "b=4")
            elif byte == 0xEB:
                if i + 1 < len(data):
                    offset = data[i + 1]
                    self._add("MOP.MRT", f"dest={i + 2 + offset}")
                    i += 1
            elif byte == 0xB8:
                if i + 4 < len(data):
                    val = struct.unpack_from('<I', data, i + 1)[0]
                    self._add("TMR", f"eax=0x{val:x}")
                    i += 4
            elif (byte & 0xF0) == 0x80:
                self._add("WCONV", "mode=add")
            else:
                self._add(f"// 0x{byte:02x} unknown")
            i += 1
        return self.qis_ops

    def parse_dxbc(self, data: bytes) -> List[Tuple[str, str]]:
        self.qis_ops = []
        if data[:4] != b'DXBC':
            self._add("SYS.NOP")
            return self.qis_ops
        self._add("// DXBC shader detected")
        self._add(f"// Checksum: {data[4:20].hex()}")
        if len(data) > 24:
            chunk_count = struct.unpack_from('<I', data, 24)[0]
            self._add(f"// Chunks: {chunk_count}")
            for ci in range(min(chunk_count, 8)):
                self._add("QOP.QWT", f"chunk={ci} mode=shader")
        return self.qis_ops

    def parse_ip(self, data: bytes) -> List[Tuple[str, str]]:
        self.qis_ops = []
        if len(data) < 20:
            self._add("SYS.NOP")
            return self.qis_ops
        version = data[0] >> 4
        ihl = data[0] & 0x0F
        total_len = struct.unpack_from('>H', data, 2)[0]
        protocol = data[9]
        src_ip = '.'.join(str(b) for b in data[12:16])
        dst_ip = '.'.join(str(b) for b in data[16:20])
        self._add(f"// IP v{version} len={total_len} proto={protocol} {src_ip}->{dst_ip}")
        if protocol == 6 and len(data) >= 40:  # TCP
            src_port = struct.unpack_from('>H', data, 20)[0]
            dst_port = struct.unpack_from('>H', data, 22)[0]
            flags = data[47]
            self._add("TCP", f"port {src_port}->{dst_port} flags=0x{flags:x}")
            self._add("WCONV", "mode=tcp_segment")
        elif protocol == 17 and len(data) >= 28:  # UDP
            src_port = struct.unpack_from('>H', data, 20)[0]
            dst_port = struct.unpack_from('>H', data, 22)[0]
            self._add("UDP", f"port {src_port}->{dst_port}")
            self._add("WMIX", "mode=udp_datagram")
        return self.qis_ops


# ============================================================
# QIS 操作编码 → 复数波
# ============================================================
# Opcode 枚举 (来自 QIS2 LIR)
OPCODE_TABLE = {
    0: "Qq", 1: "Qft", 2: "Qwt", 3: "Qent",
    4: "Wconv", 5: "Watt", 6: "Wpool", 7: "Wnorm",
    8: "Msp", 9: "Mrt", 10: "Mac", 11: "Mma",
    12: "Ttc", 13: "Qtm", 14: "Qtunn",
    15: "Barrier", 16: "Nop", 17: "Hlt",
}


def qis_ops_to_wavepacket(
    ops: List[Tuple[str, str]],
    origin: str = "qslc",
    domain: str = "compiled",
) -> WavePacket:
    """把 QIS 操作列表编码为 WavePacket

    编码方案:
    - psi 维度 = 操作数 (零填充到 2 的幂)
    - psi[i] = opcode hash (复数: hash_re + i·hash_im)
    - 振幅 = 操作密度
    - 相位 = 第一操作 hash 角度
    """
    n_ops = len(ops)
    if n_ops == 0:
        psi = np.zeros(1, dtype=np.complex128)
        return WavePacket(psi=psi, origin=origin, domain=domain, frequency=0.0, phase=0.0,
                          amplitude=0.0, entropy=0.0, timestamp=0.0,
                          metadata={"n_ops": 0, "ops": []})

    # 找 2 的幂大小
    dim = 1
    while dim < n_ops:
        dim *= 2
    psi = np.zeros(dim, dtype=np.complex128)

    for i, (op, args) in enumerate(ops):
        # 编码 opcode 为复数: hash 的实部 + 虚部
        h = hash(op) & 0xFFFF
        psi[i] = complex(float((h >> 8) & 0xFF) / 128.0 - 1.0,
                         float(h & 0xFF) / 128.0 - 1.0)

    # 归一化
    norm = np.linalg.norm(psi)
    if norm > 0:
        psi = psi / norm

    # 相位 = 第一个 op 的相位 (从字符串 hash 推)
    first_h = hash(ops[0][0]) & 0xFFFF
    phase = float(first_h) / 0xFFFF * 2 * np.pi

    # 振幅 = 操作密度 (log 缩放)
    amplitude = float(np.log2(max(n_ops, 2)))

    # 熵: 操作类型多样性
    unique_ops = len(set(op for op, _ in ops))
    p = np.array([unique_ops / max(n_ops, 1)])
    entropy = -float(p[0] * np.log(p[0] + 1e-12))

    return WavePacket(
        psi=psi,
        origin=origin,
        domain=domain,
        frequency=float(n_ops),
        phase=phase,
        amplitude=amplitude,
        entropy=entropy,
        timestamp=0.0,
        metadata={
            "n_ops": n_ops,
            "unique_ops": unique_ops,
            "ops": [f"{op} {args}".strip() for op, args in ops[:32]],  # 限制大小
        },
    )


def qis_program_to_wavepacket(prog: Any, origin: str = "qslc") -> WavePacket:
    """把 QISProgram 转 WavePacket

    Args:
        prog: QISProgram (qis_loader.QISProgram) — 有 .instructions 列表
    """
    if prog is None:
        return qis_ops_to_wavepacket([], origin=origin, domain="empty")
    # 提取 instruction stream
    if hasattr(prog, 'instructions') and prog.instructions:
        # QISInstruction 有 op / args / 等
        ops = []
        for inst in prog.instructions:
            op = OPCODE_TABLE[inst.op] if (hasattr(inst, 'op') and inst.op in OPCODE_TABLE) else f"op{getattr(inst, 'op', '?')}"
            args = f"d={getattr(inst, 'rd', 0)} a={getattr(inst, 'rs1', 0)} b={getattr(inst, 'rs2', 0)} imm={getattr(inst, 'imm', 0)}"
            ops.append((op, args))
        return qis_ops_to_wavepacket(ops, origin=origin, domain="qis2_program")

    return qis_ops_to_wavepacket([], origin=origin, domain="empty")


# ============================================================
# 协议 → WavePacket
# ============================================================
def protocol_to_wavepacket(
    data: bytes,
    protocol: str = "auto",
    translator: Optional[Any] = None,
) -> WavePacket:
    """把协议数据转 WavePacket

    Args:
        data: 原始协议字节
        protocol: "x86" / "dxbc" / "ip" / "auto" (自动检测)
        translator: 协议翻译器 (None 时用内置)
    """
    if translator is None:
        if is_weave_proto_available():
            try:
                from weave_proto import Weave_proto
                translator = Weave_proto()
            except Exception:
                translator = _BuiltinProtoTranslator()
        else:
            translator = _BuiltinProtoTranslator()

    # 自动检测
    if protocol == "auto":
        if data[:2] == b"MZ" or any(b in data[:32] for b in [0x90, 0xEB, 0xB8]):
            protocol = "x86"
        elif data[:4] == b"DXBC":
            protocol = "dxbc"
        elif len(data) >= 20 and (data[0] >> 4) in [4, 6]:
            protocol = "ip"
        else:
            protocol = "x86"  # 默认

    if protocol == "x86":
        ops = translator.parse_x86(data)
        origin = "weave_proto_x86"
    elif protocol == "dxbc":
        ops = translator.parse_dxbc(data)
        origin = "weave_proto_dxbc"
    elif protocol == "ip":
        ops = translator.parse_ip(data)
        origin = "weave_proto_ip"
    else:
        ops = [("SYS.NOP", "")]
        origin = "weave_proto_unknown"

    return qis_ops_to_wavepacket(ops, origin=origin, domain=protocol)


# ============================================================
# QSLCProtoBridge — 主入口
# ============================================================
@dataclass
class CompileArtifact:
    """编译产物 (WeaveBridge 视角)"""
    src: str
    qis2_path: Optional[str] = None
    n_instructions: int = 0
    bytecode_size: int = 0
    success: bool = False
    error: Optional[str] = None
    wave: Optional[WavePacket] = None
    is_real: bool = False  # 是否真实编译器产物

    def summary(self) -> str:
        s = f"  [artifact] {self.src}\n"
        s += f"    qis2: {self.qis2_path or '(none)'} ({self.bytecode_size}B, {self.n_instructions} insts)\n"
        s += f"    real: {self.is_real}  success: {self.success}\n"
        if self.error:
            s += f"    error: {self.error}\n"
        if self.wave:
            s += f"    wave: origin={self.wave.origin} n_ops={self.wave.metadata.get('n_ops', 0)}\n"
        return s


class QSLCProtoBridge:
    """QSL 编译器 + 协议翻译器桥接

    用法:
        bridge = QSLCProtoBridge()
        # 1) 编译
        art = bridge.compile(qs_source)
        print(art.summary())
        # 2) 协议
        wp = bridge.protocol_to_wave(b'\\x90\\xb8...', protocol="x86")
        # 3) 跨翻译: 同一 qs 在 3 协议下等价
        report = bridge.cross_translate(qs_source)
    """

    def __init__(self, use_real_compiler: bool = True):
        """
        Args:
            use_real_compiler: 尝试用真实 QSLCompiler
        """
        self.use_real_compiler = use_real_compiler
        self._compiler = None
        self._proto_translator = None
        self._avail_compiler = False
        self._avail_proto = is_weave_proto_available()

        if use_real_compiler:
            try:
                from weave_summer_os.qsl.compiler import QSLCompiler
                self._compiler = QSLCompiler()
                self._avail_compiler = self._compiler.is_available()
            except Exception:
                self._compiler = None
                self._avail_compiler = False

        if self._avail_proto:
            try:
                from weave_proto import Weave_proto
                self._proto_translator = Weave_proto()
            except Exception:
                self._proto_translator = _BuiltinProtoTranslator()
                self._avail_proto = False
        else:
            self._proto_translator = _BuiltinProtoTranslator()

    @property
    def is_compiler_available(self) -> bool:
        return self._avail_compiler

    @property
    def is_proto_available(self) -> bool:
        return self._avail_proto

    def compile(self, qs_source: str) -> CompileArtifact:
        """编译 QSL 源 → CompileArtifact

        Args:
            qs_source: QSL 源代码字符串 (或 .qs 路径)
        """
        if self._avail_compiler and self._compiler is not None:
            # 真实编译路径
            try:
                import tempfile
                import os
                with tempfile.NamedTemporaryFile(
                    mode='w', suffix='.qs', delete=False, encoding='utf-8'
                ) as f:
                    f.write(qs_source)
                    tmp_path = f.name
                try:
                    artifact = self._compiler.compile(tmp_path)
                    # 解析 QISProgram
                    n_inst = len(getattr(artifact.prog, 'instructions', []))
                    bytecode_size = os.path.getsize(artifact.qis2_path) if os.path.exists(artifact.qis2_path) else 0
                    wave = qis_program_to_wavepacket(artifact.prog, origin="qslc_real")
                    return CompileArtifact(
                        src=tmp_path,
                        qis2_path=artifact.qis2_path,
                        n_instructions=n_inst,
                        bytecode_size=bytecode_size,
                        success=True,
                        wave=wave,
                        is_real=True,
                    )
                finally:
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass
            except Exception as e:
                return CompileArtifact(
                    src="<inline>", success=False, error=str(e),
                    wave=qis_ops_to_wavepacket([], origin="qslc_error", domain="error"),
                )

        # Mock 编译: 直接解析 wconv/watt/wpool/mrt 字符串
        ops = self._mock_compile(qs_source)
        wave = qis_ops_to_wavepacket(ops, origin="qslc_mock", domain="mock_compile")
        return CompileArtifact(
            src="<inline>", success=True, n_instructions=len(ops),
            wave=wave, is_real=False,
        )

    def _mock_compile(self, qs_source: str) -> List[Tuple[str, str]]:
        """Mock 编译: 解析 .qs 字符串中的关键字"""
        ops: List[Tuple[str, str]] = []
        keyword_map = {
            "wconv": "Wconv", "watt": "Watt", "wpool": "Wpool",
            "wnorm": "Wnorm", "mrt": "Mrt", "msp": "Msp",
            "mac": "Mac", "mma": "Mma",
            "qft": "Qft", "qwt": "Qwt", "qent": "Qent",
            "barrier": "Barrier", "return": "Hlt",
        }
        for line in qs_source.split("\n"):
            line = line.strip()
            for kw, opname in keyword_map.items():
                if line.startswith(kw + "(") or line.startswith(kw + " ") or "=" in line and kw in line.split("=")[-1]:
                    # 提取参数
                    if "(" in line:
                        idx = line.index("(")
                        end = line.index(")", idx) if ")" in line[idx:] else len(line)
                        args = line[idx + 1:end]
                    else:
                        args = ""
                    ops.append((opname, f"arg={args}"))
                    break
        return ops

    def protocol_to_wave(self, data: bytes, protocol: str = "auto") -> WavePacket:
        """协议数据 → WavePacket

        Args:
            data: 字节
            protocol: "x86" / "dxbc" / "ip" / "auto"
        """
        return protocol_to_wavepacket(data, protocol=protocol, translator=self._proto_translator)

    def cross_translate(self, qs_source: str) -> Dict[str, Any]:
        """跨翻译验证: 同一 QSL 编译 → 协议编码 → 协议解码

        Returns:
            {
                "compile_wave": WavePacket,
                "x86_wave": WavePacket,
                "dxbc_wave": WavePacket,
                "ip_wave": WavePacket,
                "stats": {...}
            }
        """
        result: Dict[str, Any] = {}

        # 1) 编译
        art = self.compile(qs_source)
        result["compile_artifact"] = art
        result["compile_wave"] = art.wave

        # 2) 把 QIS ops 转 3 种协议字节
        ops = []
        if art.wave and art.wave.metadata.get("ops"):
            ops = [(op.split()[0] if op else "Nop", " ".join(op.split()[1:]) if op else "")
                   for op in art.wave.metadata["ops"]]
        # 构造协议字节
        x86_bytes = self._ops_to_x86_bytes(ops)
        dxbc_bytes = self._ops_to_dxbc_bytes(ops)
        ip_bytes = self._ops_to_ip_bytes(ops)

        # 3) 协议 → WavePacket
        result["x86_wave"] = self.protocol_to_wave(x86_bytes, protocol="x86")
        result["dxbc_wave"] = self.protocol_to_wave(dxbc_bytes, protocol="dxbc")
        result["ip_wave"] = self.protocol_to_wave(ip_bytes, protocol="ip")

        # 4) 统计
        result["stats"] = {
            "n_ops": len(ops),
            "x86_n_qis": result["x86_wave"].metadata.get("n_ops", 0),
            "dxbc_n_qis": result["dxbc_wave"].metadata.get("n_ops", 0),
            "ip_n_qis": result["ip_wave"].metadata.get("n_ops", 0),
        }
        return result

    def _ops_to_x86_bytes(self, ops: List[Tuple[str, str]]) -> bytes:
        """把 QIS ops 编码为简化 x86 字节序列"""
        b = bytearray()
        for op, args in ops:
            h = hash(op) & 0xFF
            if "Wconv" in op or "Watt" in op or "Wpool" in op:
                b.append(0xB8)  # MOV
                b.extend(struct.pack('<I', h))
            elif "Barrier" in op:
                b.append(0x90)  # NOP
            elif "Hlt" in op or "return" in op:
                b.append(0xEB)  # JMP
                b.append(0x00)
            else:
                b.append(0x80 | (h & 0x0F))  # ADD-like
        return bytes(b)

    def _ops_to_dxbc_bytes(self, ops: List[Tuple[str, str]]) -> bytes:
        """把 QIS ops 编码为 DXBC 风格字节"""
        b = bytearray(b"DXBC")
        b.extend(b"\x00" * 16)  # checksum 占位
        b.extend(struct.pack('<I', 0))  # offset
        b.extend(struct.pack('<I', max(len(ops), 1)))  # chunk count
        for op, _ in ops:
            h = hash(op) & 0xFF
            b.append(h)
        return bytes(b)

    def _ops_to_ip_bytes(self, ops: List[Tuple[str, str]]) -> bytes:
        """把 QIS ops 编码为完整 IP/TCP 包 (60 字节以满足 weave_proto 解析)"""
        b = bytearray()
        b.append(0x45)  # version 4, IHL 5
        b.append(0x00)  # DSCP
        b.extend(struct.pack('>H', 60 + len(ops)))  # total length
        b.extend(b"\x00\x00")  # identification
        b.extend(b"\x00\x00")  # flags + frag offset
        b.append(0x40)  # TTL
        b.append(0x06)  # protocol = TCP
        b.extend(b"\x00\x00")  # checksum
        b.extend(bytes([192, 168, 1, 1]))  # src
        b.extend(bytes([8, 8, 8, 8]))  # dst
        # TCP header (20 bytes)
        b.extend(struct.pack('>H', 1234))  # src port
        b.extend(struct.pack('>H', 80))    # dst port
        b.extend(b"\x00\x00\x00\x00")  # seq
        b.extend(b"\x00\x00\x00\x00")  # ack
        b.append(0x50)  # data offset
        b.append(0x02)  # flags = SYN
        b.extend(b"\x00\x00")  # window
        b.extend(b"\x00\x00")  # checksum
        b.extend(b"\x00\x00")  # urgent
        # 填充到 60 字节 (使 data[47] = TCP flags 可读)
        while len(b) < 60:
            b.append(0x00)
        # payload: ops hash
        for op, _ in ops:
            b.append(hash(op) & 0xFF)
        return bytes(b)

    def to_wave_packets(self, qs_source: str) -> List[WavePacket]:
        """把同一 QSL 源转 4 个 WavePacket: 编译/x86/dxbc/ip

        用途: 8 子系统全互联 demo
        """
        report = self.cross_translate(qs_source)
        return [
            report["compile_wave"],
            report["x86_wave"],
            report["dxbc_wave"],
            report["ip_wave"],
        ]

    def summary(self) -> str:
        s = "QSLCProtoBridge Summary:\n"
        s += f"  compiler: {'REAL' if self._avail_compiler else 'mock'}\n"
        s += f"  proto:    {'REAL' if self._avail_proto else 'builtin'}\n"
        return s


# ============================================================
# 子系统注册
# ============================================================
def _qslc_encode(obj: Any) -> WavePacket:
    """qslc 编译产物 → WavePacket"""
    if isinstance(obj, WavePacket):
        return obj
    if isinstance(obj, CompileArtifact):
        if obj.wave is not None:
            return obj.wave
    return qis_ops_to_wavepacket([], origin="qslc", domain="empty")


def _qslc_decode(wp: WavePacket) -> Any:
    """WavePacket → QIS ops 列表"""
    if wp.metadata.get("ops"):
        return [(op.split()[0], " ".join(op.split()[1:])) for op in wp.metadata["ops"]]
    return []


# 注册到 SubsystemRegistry
try:
    register_subsystem(
        name="qslc",
        encode_fn=_qslc_encode,
        decode_fn=_qslc_decode,
        native_type=None,
        version="1.0",
    )
except Exception:
    pass
