"""
Quantum Protocol Stack Python 行为级仿真

对应 RTL: qproto_stack.v 及其子模块 (L1-L7)

功能:
1. 7层 OSI 量子协议栈仿真
   - L7_APPLICATION: 消息类型识别、源/目标 Crane ID、载荷封装
   - L6_PRESENTATION: 经典数据→量子态编码、CRC32校验
   - L5_SESSION: 会话ID生成、会话状态管理 (active/closed/timeout)
   - L4_TRANSPORT: 可靠传输、重传(max_retries=3)、滑动窗口(size=4)
   - L3_NETWORK: 路由表查找、TTL递减、XY路由
   - L2_DATALINK: 纠错 (重复码+奇偶校验)、CRC检查
   - L1_PHYSICAL: 量子态寄存器读写、时序控制

2. 与 wave_comm 对接
   - 量子态寄存器 ↔ ComplexWaveTensor
   - NoC flit 接口 ↔ FDMRouter
   - 物理层 ↔ VacuumChannel

包格式 [127:0]:
   [127:64]  payload (64-bit)
   [63:32]   session_id (32-bit)
   [31:16]   flags (16-bit: ACK/SYN/FIN/RST + msg_type)
   [15:0]    crc (16-bit)
"""

import enum
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from wave_domain.comm.rtl_bridge import RTLBusBridge


# ═══════════════════════════════════════════════════════
# 协议常量 (与RTL一致)
# ═══════════════════════════════════════════════════════

class SessionState(enum.IntEnum):
    """L5 会话状态"""
    IDLE = 0
    ACTIVE = 1
    CLOSED = 2
    TIMEOUT = 3


class L4TransportState(enum.IntEnum):
    """L4 传输状态"""
    IDLE = 0
    SEND = 1
    WAIT_ACK = 2
    RETRY = 3
    RECEIVING = 4


# 标志位 (flags[15:0])
FLAG_SYN = 0x0001
FLAG_ACK = 0x0002
FLAG_FIN = 0x0004
FLAG_RST = 0x0008


# ═══════════════════════════════════════════════════════
# 数据包定义
# ═══════════════════════════════════════════════════════

@dataclass
class QuantumPacket:
    """128-bit 协议包"""
    payload: int = 0          # [127:64]  64-bit 应用数据
    session_id: int = 0       # [63:32]   32-bit 会话ID
    flags: int = 0            # [31:16]   16-bit 标志
    crc: int = 0              # [15:0]    16-bit CRC
    
    @classmethod
    def from_int(cls, value: int) -> 'QuantumPacket':
        return cls(
            payload=(value >> 64) & ((1 << 64) - 1),
            session_id=(value >> 32) & ((1 << 32) - 1),
            flags=(value >> 16) & ((1 << 16) - 1),
            crc=value & ((1 << 16) - 1),
        )
    
    def to_int(self) -> int:
        return RTLBusBridge.pack_packet(
            self.payload, self.session_id, self.flags, self.crc
        )
    
    def compute_crc(self) -> int:
        """计算CRC16 (对应RTL qproto_l67_encoder)"""
        data = (self.payload << 32) | (self.session_id << 16) | self.flags
        return RTLBusBridge.compute_crc16(data, 112)
    
    def verify_crc(self) -> bool:
        """验证CRC"""
        return self.crc == self.compute_crc()
    
    def set_crc(self):
        """设置CRC"""
        self.crc = self.compute_crc()


# ═══════════════════════════════════════════════════════
# L7_APPLICATION + L6_PRESENTATION
# ═══════════════════════════════════════════════════════

class L67Encoder:
    """
    L6/L7 编码/解码 (对应 qproto_l67_encoder.v)
    
    TX: Application → L6 encode → L5
    RX: L5 → L6 decode → Application
    """
    
    def __init__(self):
        self.msg_type_recognized = 0
        self.last_crc = 0
    
    def encode(self, payload: int, msg_type: int, 
               src_crane_id: int, dest_crane_id: int) -> Tuple[int, int, int]:
        """
        编码: 应用数据 → L5输入
        
        Returns: (payload, msg_type_with_flags, crc)
        """
        # 消息类型识别
        self.msg_type_recognized = msg_type & 0xFF
        
        # CRC计算
        crc = RTLBusBridge.compute_crc16(payload, 64)
        self.last_crc = crc
        
        # 合并 msg_type 到 flags
        flags = (msg_type & 0xFF) << 8
        
        return payload, flags, crc
    
    def decode(self, payload: int, flags: int, crc: int) -> Tuple[int, int, bool]:
        """
        解码: L5输出 → 应用数据
        
        Returns: (payload, msg_type, crc_valid)
        """
        msg_type = (flags >> 8) & 0xFF
        self.msg_type_recognized = msg_type
        
        # CRC验证
        expected_crc = RTLBusBridge.compute_crc16(payload, 64)
        crc_valid = (crc == expected_crc)
        self.last_crc = crc
        
        return payload, msg_type, crc_valid


# ═══════════════════════════════════════════════════════
# L5_SESSION
# ═══════════════════════════════════════════════════════

class L5SessionManager:
    """
    L5 会话管理 (对应 qproto_l5_session.v)
    
    功能:
    - 会话ID生成 (递增计数器 + src/dest编码)
    - 会话状态管理 (active/closed/timeout)
    - 心跳机制
    """
    
    def __init__(self, heartbeat_interval: int = 1000):
        self.session_counter = 0
        self.heartbeat_interval = heartbeat_interval
        self.heartbeat_timer = 0
        self.active_sessions: Dict[int, SessionState] = {}
    
    def create_session(self, src: int, dest: int) -> int:
        """创建新会话"""
        self.session_counter += 1
        session_id = (self.session_counter & 0xFFFF) | (src << 24) | (dest << 16)
        self.active_sessions[session_id] = SessionState.ACTIVE
        self.heartbeat_timer = 0
        return session_id
    
    def close_session(self, session_id: int):
        """关闭会话"""
        if session_id in self.active_sessions:
            self.active_sessions[session_id] = SessionState.CLOSED
    
    def check_timeout(self, session_id: int) -> bool:
        """检查会话是否超时"""
        state = self.active_sessions.get(session_id, SessionState.IDLE)
        return state == SessionState.TIMEOUT
    
    def tick(self) -> bool:
        """
        推进心跳
        Returns: True 如果需要发送心跳
        """
        self.heartbeat_timer += 1
        if self.heartbeat_timer >= self.heartbeat_interval:
            self.heartbeat_timer = 0
            return True
        return False
    
    def get_active_count(self) -> int:
        return sum(1 for s in self.active_sessions.values() 
                   if s == SessionState.ACTIVE)


# ═══════════════════════════════════════════════════════
# L4_TRANSPORT
# ═══════════════════════════════════════════════════════

class L4Transport:
    """
    L4 传输层 (对应 qproto_l4_transport.v)
    
    功能:
    - 滑动窗口 (size=4)
    - 重传 (max_retries=3)
    - 超时检测
    """
    
    WINDOW_SIZE = 4
    MAX_RETRIES = 3
    
    def __init__(self, timeout_cycles: int = 100):
        self.timeout_cycles = timeout_cycles
        self.state = L4TransportState.IDLE
        self.window_pos = 0
        self.retry_count = 0
        self.timeout_counter = 0
        self.ack_received = False
        self.error_detected = False
    
    def send(self, packet: QuantumPacket) -> bool:
        """发送数据包"""
        if self.state == L4TransportState.IDLE:
            self.state = L4TransportState.WAIT_ACK
            self.window_pos = 0
            self.retry_count = 0
            self.timeout_counter = 0
            self.ack_received = False
            self.error_detected = False
            return True
        return False
    
    def tick(self) -> bool:
        """
        推进传输层
        Returns: True 如果传输完成
        """
        if self.state == L4TransportState.WAIT_ACK:
            self.timeout_counter += 1
            
            if self.ack_received:
                self.state = L4TransportState.IDLE
                return True
            
            if self.timeout_counter >= self.timeout_cycles:
                if self.retry_count < self.MAX_RETRIES:
                    # 重传
                    self.retry_count += 1
                    self.timeout_counter = 0
                    self.state = L4TransportState.RETRY
                else:
                    self.error_detected = True
                    self.state = L4TransportState.IDLE
                    return True
        
        elif self.state == L4TransportState.RETRY:
            self.state = L4TransportState.WAIT_ACK
            self.timeout_counter = 0
        
        return False
    
    def receive_ack(self):
        """收到ACK"""
        self.ack_received = True
    
    def receive_packet(self) -> Optional[QuantumPacket]:
        """接收数据包 (进入RECEIVING状态)"""
        if self.state == L4TransportState.IDLE:
            self.state = L4TransportState.RECEIVING
            return True
        return False


# ═══════════════════════════════════════════════════════
# L3_NETWORK
# ═══════════════════════════════════════════════════════

class L3Network:
    """
    L3 网络层 (对应 qproto_stack.v 的 L3 路由逻辑)
    
    功能:
    - XY 路由 (与RTL cru_noc.v 模式一致)
    - TTL 递减
    - 端口决策 (Local/North/South/East/West)
    """
    
    PORT_LOCAL = 0
    PORT_NORTH = 1
    PORT_SOUTH = 2
    PORT_EAST = 3
    PORT_WEST = 4
    
    def __init__(self, default_ttl: int = 8):
        self.default_ttl = default_ttl
        self.current_ttl = default_ttl
        self.route_port = self.PORT_LOCAL
    
    def route(self, dest_crane_id: int, node_x: int, node_y: int) -> int:
        """
        XY路由决策
        
        Returns: 输出端口
        """
        dest_x = dest_crane_id & 0x3F  # [5:0]
        dest_y = (dest_crane_id >> 6) & 0x3F
        
        if dest_x > node_x:
            self.route_port = self.PORT_EAST
        elif dest_x < node_x:
            self.route_port = self.PORT_WEST
        elif dest_y > node_y:
            self.route_port = self.PORT_SOUTH
        elif dest_y < node_y:
            self.route_port = self.PORT_NORTH
        else:
            self.route_port = self.PORT_LOCAL
        
        # TTL递减
        self.current_ttl = max(0, self.current_ttl - 1)
        
        return self.route_port
    
    def reset(self):
        self.current_ttl = self.default_ttl
        self.route_port = self.PORT_LOCAL
    
    def is_local(self) -> bool:
        return self.route_port == self.PORT_LOCAL
    
    def is_expired(self) -> bool:
        return self.current_ttl == 0


# ═══════════════════════════════════════════════════════
# L1/L2_PHYSICAL + DATALINK
# ═══════════════════════════════════════════════════════

class L12Handler:
    """
    L1/L2 物理层+数据链路层 (对应 qproto_l12_handler.v)
    
    功能:
    - 量子态寄存器读写 (8维复数)
    - CRC检查
    - 纠错 (重复码)
    """
    
    def __init__(self, n_dims: int = 8):
        self.n_dims = n_dims
        # 量子态寄存器 (16-bit signed per dim)
        self.qstate_re = [0] * n_dims
        self.qstate_im = [0] * n_dims
        self.rx_qstate_re = [0] * n_dims
        self.rx_qstate_im = [0] * n_dims
        
        self.crc_status = 0  # 0=OK, 1=ERROR
        self.ecc_status = 0
    
    def tx_prepare(self, packet: QuantumPacket):
        """TX: 包数据 → 量子态寄存器"""
        # 将包数据编码到8维量子态
        data = packet.to_int()
        for i in range(self.n_dims):
            # 每维16-bit: 从包的连续16-bit切片
            shift = i * 16
            self.qstate_re[i] = (data >> shift) & 0xFFFF
            self.qstate_im[i] = 0  # 简化: 虚部为0
    
    def rx_capture(self) -> QuantumPacket:
        """RX: 量子态寄存器 → 包数据"""
        data = 0
        for i in range(self.n_dims):
            data |= (self.rx_qstate_re[i] & 0xFFFF) << (i * 16)
        
        packet = QuantumPacket.from_int(data)
        
        # CRC检查
        self.crc_status = 0 if packet.verify_crc() else 1
        
        return packet
    
    def ecc_encode(self, data_bits: List[int]) -> List[int]:
        """ECC编码 (重复码: 1→3)"""
        encoded = []
        for bit in data_bits:
            encoded.extend([bit, bit, bit])
        return encoded
    
    def ecc_decode(self, encoded_bits: List[int]) -> List[int]:
        """ECC解码 (多数投票)"""
        decoded = []
        for i in range(0, len(encoded_bits), 3):
            if i + 2 < len(encoded_bits):
                bits = encoded_bits[i:i+3]
                # 多数投票
                decoded.append(1 if sum(bits) >= 2 else 0)
        return decoded


# ═══════════════════════════════════════════════════════
# Quantum Protocol Stack (Top-level)
# ═══════════════════════════════════════════════════════

@dataclass
class AppMessage:
    """应用层消息"""
    payload: int = 0
    msg_type: int = 0
    src_crane_id: int = 0
    dest_crane_id: int = 0


@dataclass
class StackStatus:
    """协议栈状态"""
    ok: bool = True
    l12_crc_error: bool = False
    l4_timeout: bool = False
    l5_timeout: bool = False
    l3_ttl_expired: bool = False
    debug: int = 0


class QuantumProtocolStack:
    """
    7层量子协议栈 (对应 qproto_stack.v)
    
    TX 数据流:
    Application → L67 encode → L5 session → L4 transport → L3 network → L12 → Physical
    
    RX 数据流:
    Physical → L12 decode → L3 network → L4 transport → L5 session → L67 decode → Application
    
    与 wave_comm 对接:
    - 物理层量子态 ↔ ComplexWaveTensor (通过 L12Handler)
    - 网络层路由 ↔ FDMRouter 通道分配
    """
    
    def __init__(self, node_x: int = 0, node_y: int = 0,
                 timeout_cycles: int = 100, max_retries: int = 3,
                 heartbeat_interval: int = 1000, default_ttl: int = 8):
        self.node_x = node_x
        self.node_y = node_y
        
        # 各层
        self.l67 = L67Encoder()
        self.l5 = L5SessionManager(heartbeat_interval)
        self.l4 = L4Transport(timeout_cycles)
        self.l3 = L3Network(default_ttl)
        self.l12 = L12Handler()
        
        # 状态
        self.stack_status = StackStatus()
        self.current_session_id = 0
        
        # TX 缓冲区
        self._tx_packet: Optional[QuantumPacket] = None
        self._rx_packet: Optional[QuantumPacket] = None
        self._app_rx_buffer: List[AppMessage] = []
        
        # 统计
        self.tx_count = 0
        self.rx_count = 0
        self.error_count = 0
    
    def tx_request(self, msg: AppMessage) -> bool:
        """
        应用层发送请求
        
        流程:
        1. L67编码
        2. L5创建会话
        3. L4打包
        4. L3路由
        5. L12准备量子态
        """
        if self.l4.state != L4TransportState.IDLE:
            return False
        
        # 1. L67 编码
        payload, flags, crc = self.l67.encode(
            msg.payload, msg.msg_type, msg.src_crane_id, msg.dest_crane_id
        )
        
        # 2. L5 创建会话
        self.current_session_id = self.l5.create_session(
            msg.src_crane_id, msg.dest_crane_id
        )
        
        # 3. 打包
        packet = QuantumPacket(
            payload=payload,
            session_id=self.current_session_id,
            flags=flags,
            crc=crc,
        )
        
        # 4. L3 路由
        self.l3.reset()
        route_port = self.l3.route(msg.dest_crane_id, self.node_x, self.node_y)
        
        # 5. L4 发送
        if not self.l4.send(packet):
            return False
        
        # 6. L12 准备
        self.l12.tx_prepare(packet)
        self._tx_packet = packet
        self.tx_count += 1
        
        return True
    
    def tick(self) -> bool:
        """
        推进协议栈一个周期
        
        Returns: True 如果有数据到达应用层
        """
        # L5 心跳
        heartbeat = self.l5.tick()
        
        # L4 传输
        tx_complete = self.l4.tick()
        
        # 检查传输完成
        if tx_complete and self._tx_packet:
            if self.l4.error_detected:
                self.error_count += 1
                self.stack_status.l4_timeout = True
            else:
                self.stack_status.ok = True
        
        # 更新状态
        self._update_status()
        
        # 处理接收
        if self._rx_packet:
            self._process_rx()
        
        return len(self._app_rx_buffer) > 0
    
    def rx_physical(self, qstate_re: List[int], qstate_im: List[int]):
        """
        物理层接收量子态
        
        对应 phy_rx_done 触发
        """
        self.l12.rx_qstate_re = qstate_re[:self.l12.n_dims]
        self.l12.rx_qstate_im = qstate_im[:self.l12.n_dims]
        
        # L12 解码
        packet = self.l12.rx_capture()
        
        if self.l12.crc_status == 0:
            # CRC OK
            self._rx_packet = packet
            self.rx_count += 1
        else:
            self.error_count += 1
            self.stack_status.l12_crc_error = True
    
    def _process_rx(self):
        """处理接收到的包"""
        if not self._rx_packet:
            return
        
        packet = self._rx_packet
        
        # L3 检查
        if self.l3.is_expired():
            self.stack_status.l3_ttl_expired = True
            self._rx_packet = None
            return
        
        # L4 发送 ACK
        self.l4.receive_ack()
        
        # L67 解码
        payload, msg_type, crc_valid = self.l67.decode(
            packet.payload, packet.flags, packet.crc
        )
        
        if crc_valid:
            # 提取源/目标 (从session_id)
            src = (packet.session_id >> 24) & 0xFF
            dest = (packet.session_id >> 16) & 0xFF
            
            msg = AppMessage(
                payload=payload,
                msg_type=msg_type,
                src_crane_id=src,
                dest_crane_id=dest,
            )
            self._app_rx_buffer.append(msg)
        
        self._rx_packet = None
    
    def get_app_rx(self) -> List[AppMessage]:
        """获取应用层接收缓冲区"""
        msgs = self._app_rx_buffer.copy()
        self._app_rx_buffer.clear()
        return msgs
    
    def get_quantum_state_for_tx(self) -> Dict[str, List[int]]:
        """获取待发送的量子态 (供 VacuumChannel 使用)"""
        return {
            're': self.l12.qstate_re.copy(),
            'im': self.l12.qstate_im.copy(),
        }
    
    def _update_status(self):
        """更新协议栈整体状态"""
        self.stack_status.ok = (
            not self.stack_status.l12_crc_error and
            not self.stack_status.l4_timeout and
            not self.stack_status.l5_timeout and
            not self.stack_status.l3_ttl_expired
        )
    
    def get_statistics(self) -> Dict:
        return {
            'tx_count': self.tx_count,
            'rx_count': self.rx_count,
            'error_count': self.error_count,
            'active_sessions': self.l5.get_active_count(),
            'l4_state': self.l4.state.name,
            'l4_window_pos': self.l4.window_pos,
            'l4_retry_count': self.l4.retry_count,
            'l3_ttl': self.l3.current_ttl,
            'l3_route_port': self.l3.route_port,
            'l12_crc_status': self.l12.crc_status,
            'heartbeat_pending': self.l5.heartbeat_timer == 0,
        }
