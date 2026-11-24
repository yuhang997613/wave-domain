"""
Phase 7 Route 4: quantum_v2 eMRAM/NoC ↔ wave_domain 物理引擎桥接层

职责:
1. eMRAM v2 内存映射区域 ↔ 物理世界状态存储
2. NoC v2 路由器 ↔ 物理世界事件路由
3. QTX Controller ↔ 物理世界波函数传输
4. 弦振动模式 ↔ eMRAM量子区域持久化
5. TDA拓扑特征 ↔ NoC路由表更新

架构映射:
    RTL Hardware                          WaveDomain Physics
    ────────────                          ──────────────────
    eMRAM_v2 (14 regions)    ←→          PhysicalWorldEngine 状态存储
    NoC_v2 Router (5-port)   ←→          物理世界事件路由
    QTX Controller           ←→          波函数传输 (Ψ_env ↔ Ψ_agent)
    StringVibration          ←→          eMRAM REG_WAVE 区域
    TDA Features             ←→          eMRAM REG_QSQL_DATA 区域
"""

import time
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import IntEnum

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.physics.world_engine import PhysicalWorldEngine, StringVibrationSimulator, TopologicalAnalyzer
from wave_domain.core.config import WorldConfig


# ═══════════════════════════════════════════════════════
# eMRAM v2 内存映射区域定义 (对应 emram_v2_ctrl.v)
# ═══════════════════════════════════════════════════════

class EMRAMRegion(IntEnum):
    """eMRAM v2 区域编码 (4-bit)"""
    REG_QUANTUM = 0          # 0x000000 — 量子态基区
    REG_WAVE = 1             # 0x2AAAAB — 波函数存储
    REG_TENSOR = 2           # 0x555555 — 张量计算区
    REG_SCHED = 3            # 0x800000 — 调度器状态
    REG_SYS = 4              # 0xAAAAAB — 系统状态
    REG_IO = 5               # 0xD55555 — I/O缓冲区
    REG_QSQL_DATA = 6        # 0x1000000 — 量子SQL数据表 (4MB)
    REG_QSQL_CACHE = 7       # 0x1400000 — QSQL行缓存 (1MB)
    REG_QTX_BUFFER = 8       # 0x1800000 — 传输缓冲区 (2MB)
    REG_QTX_ECC = 9          # 0x1A00000 — 纠错编码缓冲区 (1MB)
    REG_QVC_BRANCH = 10      # 0x1C00000 — 分支状态存储 (2MB)
    REG_QVC_LOG = 11         # 0x1E00000 — 提交历史FIFO (1MB)
    REG_QPROTO_SESSION = 12  # 0x2000000 — 会话状态表 (1MB)
    REG_QPROTO_PACKET = 13   # 0x2100000 — 数据包缓冲区 (2MB)


# eMRAM v2 基地址 (24-bit, 对应 addr[23:0])
EMRAM_BASE_ADDRS = {
    EMRAMRegion.REG_QUANTUM: 0x000000,
    EMRAMRegion.REG_WAVE: 0x2AAAAB,
    EMRAMRegion.REG_TENSOR: 0x555555,
    EMRAMRegion.REG_SCHED: 0x800000,
    EMRAMRegion.REG_SYS: 0xAAAAAB,
    EMRAMRegion.REG_IO: 0xD55555,
    EMRAMRegion.REG_QSQL_DATA: 0x100000,
    EMRAMRegion.REG_QSQL_CACHE: 0x140000,
    EMRAMRegion.REG_QTX_BUFFER: 0x180000,
    EMRAMRegion.REG_QTX_ECC: 0x1A0000,
    EMRAMRegion.REG_QVC_BRANCH: 0x1C0000,
    EMRAMRegion.REG_QVC_LOG: 0x1E0000,
    EMRAMRegion.REG_QPROTO_SESSION: 0x200000,
    EMRAMRegion.REG_QPROTO_PACKET: 0x210000,
}

# 区域大小 (以24-bit地址空间为单位)
EMRAM_REGION_SIZES = {
    EMRAMRegion.REG_QUANTUM: 0x2AAAAA,
    EMRAMRegion.REG_WAVE: 0x2AAAAA,
    EMRAMRegion.REG_TENSOR: 0x2AAAAA,
    EMRAMRegion.REG_SCHED: 0x2AAAAA,
    EMRAMRegion.REG_SYS: 0x2AAAAA,
    EMRAMRegion.REG_IO: 0x2AAAAA,
    EMRAMRegion.REG_QSQL_DATA: 0x40000,
    EMRAMRegion.REG_QSQL_CACHE: 0x40000,
    EMRAMRegion.REG_QTX_BUFFER: 0x20000,
    EMRAMRegion.REG_QTX_ECC: 0x20000,
    EMRAMRegion.REG_QVC_BRANCH: 0x20000,
    EMRAMRegion.REG_QVC_LOG: 0x10000,
    EMRAMRegion.REG_QPROTO_SESSION: 0x10000,
    EMRAMRegion.REG_QPROTO_PACKET: 0x20000,
}


@dataclass
class EMRAMAccess:
    """eMRAM 访问记录"""
    address: int
    region: EMRAMRegion
    data: np.ndarray
    is_write: bool
    timestamp: float = field(default_factory=time.time)
    latency_cycles: int = 2  # 2-3 cycles default


# ═══════════════════════════════════════════════════════
# NoC v2 路由器仿真 (对应 noc_v2_router.v)
# ═══════════════════════════════════════════════════════

class FlitType(IntEnum):
    """Flit 类型 (2-bit)"""
    HEAD = 0      # 00: 头部flit (包含路由信息)
    BODY = 1      # 01: 数据flit
    TAIL = 2      # 10: 尾部flit
    HEADTAIL = 3  # 11: 单flit包


class QoSPriority(IntEnum):
    """QoS 优先级 (2-bit)"""
    REALTIME = 0  # 量子通信 (最高)
    HIGH = 1      # 高优先级
    NORMAL = 2    # 普通
    LOW = 3       # 低优先级


class NoCPort(IntEnum):
    """NoC 5端口"""
    NORTH = 0
    SOUTH = 1
    EAST = 2
    WEST = 3
    LOCAL = 4


@dataclass
class Flit:
    """
    24-bit Quantum Flit (对应 noc_v2_router.v 格式)
    
    [23:22] flit_type:    00=Head, 01=Body, 10=Tail, 11=HeadTail
    [21:20] qtx_channel:  信道ID (0-3)
    [19:18] qtx_protocol: 协议类型
    [17:14] qtx_priority: 优先级 (0-15)
    [13:8]  dest_x
    [7:2]   dest_y
    [1:0]   vc_id
    """
    flit_type: FlitType = FlitType.HEAD
    qtx_channel: int = 0
    qtx_protocol: int = 0
    qtx_priority: int = QoSPriority.NORMAL
    dest_x: int = 0
    dest_y: int = 0
    vc_id: int = 0
    payload: int = 0
    data: Optional[np.ndarray] = None  # 可选的载荷数据
    
    def to_uint24(self) -> int:
        """转换为24-bit整数"""
        value = 0
        value |= (self.flit_type.value & 0x3) << 22
        value |= (self.qtx_channel & 0x3) << 20
        value |= (self.qtx_protocol & 0x3) << 18
        value |= (self.qtx_priority & 0xF) << 14
        value |= (self.dest_x & 0x3F) << 8
        value |= (self.dest_y & 0x3F) << 2
        value |= (self.vc_id & 0x3)
        return value & 0xFFFFFF
    
    @classmethod
    def from_uint24(cls, value: int) -> 'Flit':
        """从24-bit整数解析"""
        return cls(
            flit_type=FlitType((value >> 22) & 0x3),
            qtx_channel=(value >> 20) & 0x3,
            qtx_protocol=(value >> 18) & 0x3,
            qtx_priority=(value >> 14) & 0xF,
            dest_x=(value >> 8) & 0x3F,
            dest_y=(value >> 2) & 0x3F,
            vc_id=value & 0x3,
        )


class NoCV2Router:
    """
    NoC v2 5端口 2D Mesh 路由器仿真
    
    路由算法: XY Routing (维序路由)
    仲裁: 优先级轮询 (Priority Round-Robin)
    """
    
    def __init__(self, node_x: int = 0, node_y: int = 0,
                 mesh_size_x: int = 32, mesh_size_y: int = 32):
        self.node_x = node_x
        self.node_y = node_y
        self.mesh_size_x = mesh_size_x
        self.mesh_size_y = mesh_size_y
        
        # 5端口 FIFO 缓冲区 (每端口 4 VC)
        self._input_buffers: Dict[NoCPort, List[Flit]] = {
            port: [] for port in NoCPort
        }
        self._output_buffers: Dict[NoCPort, List[Flit]] = {
            port: [] for port in NoCPort
        }
        
        # VC 状态
        self._vc_credits: Dict[NoCPort, List[int]] = {
            port: [32] * 4 for port in NoCPort  # 每VC初始32个credit
        }
        
        # 统计
        self._n_routed = 0
        self._n_conflicts = 0
        self._latency_history: List[int] = []
    
    def inject_flit(self, flit: Flit) -> bool:
        """从 LOCAL 端口注入 Flit"""
        if flit.dest_x < 0 or flit.dest_x >= self.mesh_size_x:
            return False
        if flit.dest_y < 0 or flit.dest_y >= self.mesh_size_y:
            return False
        
        vc = flit.vc_id
        if self._vc_credits[NoCPort.LOCAL][vc] > 0:
            self._input_buffers[NoCPort.LOCAL].append(flit)
            self._vc_credits[NoCPort.LOCAL][vc] -= 1
            return True
        return False
    
    def tick(self) -> Dict:
        """推进路由器一个周期"""
        routed = 0
        conflicts = 0
        
        for port in NoCPort:
            if not self._input_buffers[port]:
                continue
            
            # 按优先级排序 (REALTIME > HIGH > NORMAL > LOW)
            flits = sorted(
                self._input_buffers[port],
                key=lambda f: f.qtx_priority
            )
            
            for flit in flits:
                out_port = self._compute_output_port(flit)
                if out_port is None:
                    conflicts += 1
                    continue
                
                # 检查输出端口是否有空间
                if self._vc_credits[out_port][flit.vc_id] > 0:
                    self._output_buffers[out_port].append(flit)
                    self._vc_credits[out_port][flit.vc_id] -= 1
                    self._input_buffers[port].remove(flit)
                    routed += 1
                    self._n_routed += 1
        
        return {'routed': routed, 'conflicts': conflicts}
    
    def _compute_output_port(self, flit: Flit) -> Optional[NoCPort]:
        """
        XY 路由算法
        1. 先沿X方向
        2. 再沿Y方向
        """
        if flit.dest_x == self.node_x and flit.dest_y == self.node_y:
            return NoCPort.LOCAL  # 到达目的地
        
        # X 方向优先
        if flit.dest_x != self.node_x:
            if flit.dest_x > self.node_x:
                return NoCPort.EAST
            else:
                return NoCPort.WEST
        
        # Y 方向
        if flit.dest_y != self.node_y:
            if flit.dest_y > self.node_y:
                return NoCPort.SOUTH
            else:
                return NoCPort.NORTH
        
        return None
    
    def get_stats(self) -> Dict:
        return {
            'n_routed': self._n_routed,
            'n_conflicts': self._n_conflicts,
            'input_queue_sizes': {p.name: len(buf) for p, buf in self._input_buffers.items()},
            'vc_credits': {p.name: self._vc_credits[p] for p in NoCPort},
        }


# ═══════════════════════════════════════════════════════
# eMRAM v2 控制器仿真 (对应 emram_v2_ctrl.v)
# ═══════════════════════════════════════════════════════

class EMRAMV2Controller:
    """
    eMRAM v2 控制器仿真
    
    14区域内存映射:
    - 6原有区域 (QUANTUM, WAVE, TENSOR, SCHED, SYS, IO)
    - 8新增量子区域 (QSQL_DATA, QSQL_CACHE, QTX_BUFFER, ...)
    """
    
    def __init__(self, total_size_24bit: int = 0x1000000):
        # 内存空间 (使用稀疏字典避免大数组)
        self.memory: Dict[int, np.ndarray] = {}
        
        # 访问延迟表 (cycles)
        self._access_latency = {
            EMRAMRegion.REG_QUANTUM: 2,
            EMRAMRegion.REG_WAVE: 2,
            EMRAMRegion.REG_TENSOR: 3,
            EMRAMRegion.REG_SCHED: 2,
            EMRAMRegion.REG_SYS: 2,
            EMRAMRegion.REG_IO: 3,
            EMRAMRegion.REG_QSQL_DATA: 3,
            EMRAMRegion.REG_QSQL_CACHE: 2,
            EMRAMRegion.REG_QTX_BUFFER: 2,
            EMRAMRegion.REG_QTX_ECC: 3,
            EMRAMRegion.REG_QVC_BRANCH: 3,
            EMRAMRegion.REG_QVC_LOG: 2,
            EMRAMRegion.REG_QPROTO_SESSION: 2,
            EMRAMRegion.REG_QPROTO_PACKET: 2,
        }
        
        # 访问历史
        self._access_log: List[EMRAMAccess] = []
        self._n_reads = 0
        self._n_writes = 0
        self._stt_writes = 0  # STT写入计数
    
    def resolve_region(self, addr_24bit: int) -> EMRAMRegion:
        """根据24-bit地址解析区域 (对应 emram_v2_ctrl.v 级联逻辑)"""
        # RTL 级联解码 (严格按 verilog 顺序):
        # 注意: RTL使用级联比较，地址空间是连续的
        # REG_QUANTUM: 0x000000 ~ 0x2AAAAA
        # REG_WAVE:    0x2AAAAB ~ 0x555554
        # REG_TENSOR:  0x555555 ~ 0x7FFFFF
        # REG_SCHED:   0x800000 ~ 0xAAAAAA
        # REG_SYS:     0xAAAAAB ~ 0xD55554
        # REG_IO:      0xD55555 ~ 0xFFFFFF
        #
        # 量子区域 (0x100000 ~ 0x21FFFF) 覆盖在原有区域上:
        # 通过 region_sel 信号强制选择，或按地址范围解析
        
        # 量子区域优先 (地址 < 0x2AAAAB 的部分)
        if addr_24bit < 0x100000:
            return EMRAMRegion.REG_QUANTUM
        if addr_24bit < 0x140000:
            return EMRAMRegion.REG_QSQL_DATA
        if addr_24bit < 0x180000:
            return EMRAMRegion.REG_QSQL_CACHE
        if addr_24bit < 0x1A0000:
            return EMRAMRegion.REG_QTX_BUFFER
        if addr_24bit < 0x1C0000:
            return EMRAMRegion.REG_QTX_ECC
        if addr_24bit < 0x1E0000:
            return EMRAMRegion.REG_QVC_BRANCH
        if addr_24bit < 0x200000:
            return EMRAMRegion.REG_QVC_LOG
        if addr_24bit < 0x210000:
            return EMRAMRegion.REG_QPROTO_SESSION
        if addr_24bit < 0x2AAAAB:
            return EMRAMRegion.REG_QPROTO_PACKET
        
        # 原有区域 (地址 >= 0x2AAAAB)
        if addr_24bit < 0x555555:
            return EMRAMRegion.REG_WAVE
        if addr_24bit < 0x800000:
            return EMRAMRegion.REG_TENSOR
        if addr_24bit < 0xAAAAAB:
            return EMRAMRegion.REG_SCHED
        if addr_24bit < 0xD55555:
            return EMRAMRegion.REG_SYS
        return EMRAMRegion.REG_IO
    
    def read(self, addr_24bit: int, n_words: int = 1) -> np.ndarray:
        """读取eMRAM (稀疏字典)"""
        region = self.resolve_region(addr_24bit)
        data = np.array([self.memory.get(addr_24bit + i, 0) for i in range(n_words)])
        
        self._n_reads += 1
        self._access_log.append(EMRAMAccess(
            address=addr_24bit,
            region=region,
            data=data,
            is_write=False,
            latency_cycles=self._access_latency.get(region, 2),
        ))
        
        return data
    
    def write(self, addr_24bit: int, data: np.ndarray, 
              stt: bool = False) -> int:
        """写入eMRAM (稀疏字典)"""
        region = self.resolve_region(addr_24bit)
        
        if hasattr(data, '__len__'):
            for i, val in enumerate(data):
                self.memory[addr_24bit + i] = val
            n_words = len(data)
        else:
            self.memory[addr_24bit] = data
            n_words = 1
        
        self._n_writes += 1
        if stt:
            self._stt_writes += 1
        
        latency = self._access_latency.get(region, 2) + (1 if stt else 0)
        self._access_log.append(EMRAMAccess(
            address=addr_24bit,
            region=region,
            data=np.array([data] if not hasattr(data, '__len__') else data),
            is_write=True,
            latency_cycles=latency,
        ))
        
        return latency
    
    def store_wavefunction(self, wave: ComplexWaveTensor, 
                           offset: int = 0) -> int:
        """存储波函数到 REG_WAVE 区域"""
        addr = EMRAM_BASE_ADDRS[EMRAMRegion.REG_WAVE] + offset
        data = wave.to_complex().numpy()
        # 存储为实部和虚部交错
        interleaved = np.zeros(len(data) * 2, dtype=np.float64)
        interleaved[0::2] = data.real
        interleaved[1::2] = data.imag
        
        return self.write(addr, interleaved)
    
    def load_wavefunction(self, offset: int = 0, 
                          n_samples: int = 128) -> ComplexWaveTensor:
        """从 REG_WAVE 区域加载波函数"""
        addr = EMRAM_BASE_ADDRS[EMRAMRegion.REG_WAVE] + offset
        interleaved = self.read(addr, n_samples * 2)
        
        complex_data = interleaved[0::2] + 1j * interleaved[1::2]
        return ComplexWaveTensor.from_complex(
            torch.tensor(complex_data, dtype=torch.complex64)
        )
    
    def store_tda_features(self, features: Dict, offset: int = 0) -> int:
        """存储TDA拓扑特征到 REG_QSQL_DATA 区域"""
        addr = EMRAM_BASE_ADDRS[EMRAMRegion.REG_QSQL_DATA] + offset
        
        # 序列化特征
        data_parts = []
        if 'betti_numbers' in features:
            data_parts.append(features['betti_numbers'])
        if 'persistence_diagram' in features:
            data_parts.append(features['persistence_diagram'].flatten())
        
        if data_parts:
            combined = np.concatenate(data_parts)
            return self.write(addr, combined)
        return 0
    
    def load_tda_features(self, offset: int = 0, 
                          n_betti: int = 2, 
                          n_persistence: int = 40) -> Dict:
        """从 REG_QSQL_DATA 区域加载TDA特征"""
        addr = EMRAM_BASE_ADDRS[EMRAMRegion.REG_QSQL_DATA] + offset
        
        # 读取 betti numbers
        betti_data = self.read(addr, n_betti)
        
        # 读取 persistence diagram
        persistence_addr = addr + n_betti
        persistence_data = self.read(persistence_addr, n_persistence)
        
        return {
            'betti_numbers': betti_data,
            'persistence_diagram': persistence_data.reshape(-1, 2) if len(persistence_data) > 0 else np.zeros((20, 2)),
            'n_components': int(betti_data[0]) if len(betti_data) > 0 else 0,
            'n_cycles': int(betti_data[1]) if len(betti_data) > 1 else 0,
        }
    
    def get_stats(self) -> Dict:
        return {
            'n_reads': self._n_reads,
            'n_writes': self._n_writes,
            'n_stt_writes': self._stt_writes,
            'n_accesses': len(self._access_log),
            'avg_latency': (
                np.mean([a.latency_cycles for a in self._access_log])
                if self._access_log else 0.0
            ),
        }


# ═══════════════════════════════════════════════════════
# RTL ↔ PhysicalWorldEngine 桥接管理器
# ═══════════════════════════════════════════════════════

@dataclass
class PhysicsWorldRTLState:
    """物理世界RTL状态"""
    env_wave_stored: bool = False
    tda_features_stored: bool = False
    n_action_events: int = 0
    n_perception_events: int = 0
    string_modes_persisted: int = 0
    last_emram_write_addr: int = 0
    last_noc_routed_flits: int = 0


class RTLPhysicsBridge:
    """
    RTL 硬件 ↔ wave_domain 物理引擎桥接管理器
    
    功能:
    1. 环境波函数 Ψ_env ↔ eMRAM REG_WAVE 持久化
    2. TDA拓扑特征 ↔ eMRAM REG_QSQL_DATA 存储
    3. Agent行动事件 → NoC Flit 路由到物理引擎
    4. 弦振动模式 ↔ eMRAM REG_TENSOR 计算区
    5. 物理世界演化 → NoC 广播到所有Agent节点
    """
    
    def __init__(self, world_cfg: Optional[WorldConfig] = None,
                 mesh_size_x: int = 32, mesh_size_y: int = 32,
                 n_modes: int = 64, device: str = "cpu"):
        self.device = device
        
        # 物理世界引擎
        self.world_engine = PhysicalWorldEngine(world_cfg or WorldConfig())
        self.world_engine.string_vibration.n_modes = n_modes
        
        # RTL 硬件仿真
        self.emram_ctrl = EMRAMV2Controller()
        self.noc_router = NoCV2Router(
            node_x=0, node_y=0,
            mesh_size_x=mesh_size_x, mesh_size_y=mesh_size_y
        )
        
        # 桥接状态
        self.state = PhysicsWorldRTLState()
        
        # Agent位置 → NoC坐标映射
        self._agent_coords: Dict[int, Tuple[int, int]] = {}
        
        # 事件队列
        self._pending_flits: List[Flit] = []
        
        # 统计
        self._n_world_evolve_steps = 0
        self._n_persistence_cycles = 0
    
    def register_agent(self, agent_id: int, 
                       grid_x: int = 0, grid_y: int = 0):
        """注册Agent到物理世界网络"""
        self._agent_coords[agent_id] = (grid_x, grid_y)
    
    def persist_world_state(self) -> Dict:
        """
        持久化物理世界状态到 eMRAM
        
        存储内容:
        1. 环境波函数 Ψ_env → REG_WAVE
        2. TDA特征 → REG_QSQL_DATA
        3. 弦振动模式 → REG_TENSOR
        4. 世界时间 → REG_SYS
        """
        # 1. 存储环境波函数
        latency1 = self.emram_ctrl.store_wavefunction(
            self.world_engine.env_wavefunction
        )
        # 1. 存储环境波函数
        wave_addr = EMRAM_BASE_ADDRS[EMRAMRegion.REG_WAVE]
        latency1 = self.emram_ctrl.write(wave_addr, self.world_engine.env_wavefunction)
        self.state.env_wave_stored = True
        self.state.last_emram_write_addr = wave_addr
        
        # 2. 存储TDA特征
        latency2 = self.emram_ctrl.store_tda_features(
            self.world_engine.tda_features
        )
        self.state.tda_features_stored = True
        
        # 3. 存储弦振动模式
        modes = self.world_engine.string_vibration.compute_modes()
        mode_data = np.concatenate([
            modes['frequencies'],
            modes['amplitudes'],
            modes['phases'],
        ])
        addr = EMRAM_BASE_ADDRS[EMRAMRegion.REG_TENSOR]
        self.emram_ctrl.write(addr, mode_data)
        
        # 4. 存储世界时间
        time_addr = EMRAM_BASE_ADDRS[EMRAMRegion.REG_SYS]
        self.emram_ctrl.write(time_addr, np.array([self.world_engine.time]))
        
        self.state.string_modes_persisted = self.world_engine.string_vibration.n_modes
        self._n_persistence_cycles += 1
        
        return {
            'latencies': [latency1, latency2],
            'n_modes': self.state.string_modes_persisted,
            'world_time': self.world_engine.time,
        }
    
    def load_world_state(self) -> Dict:
        """从 eMRAM 加载物理世界状态"""
        # 加载环境波函数
        wave = self.emram_ctrl.load_wavefunction(n_samples=256)
        self.world_engine.env_wavefunction = wave
        
        # 加载TDA特征
        features = self.emram_ctrl.load_tda_features()
        self.world_engine.tda_features = features
        
        return {
            'wave_norm': wave.norm,
            'wave_entropy': wave.entropy(),
            'tda_features': features,
        }
    
    def agent_action_to_noc(self, agent_id: int, 
                            action: ComplexWaveTensor) -> bool:
        """
        Agent行动 → NoC Flit 路由到物理引擎
        
        流程:
        1. 将action编码为Flit payload
        2. 通过NoC路由到物理引擎节点 (0, 0)
        3. 物理引擎应用行动
        """
        if agent_id not in self._agent_coords:
            return False
        
        agent_x, agent_y = self._agent_coords[agent_id]
        
        # 创建Flit (HEAD类型)
        flit = Flit(
            flit_type=FlitType.HEAD,
            qtx_channel=0,
            qtx_protocol=0,
            qtx_priority=QoSPriority.HIGH,  # 物理世界事件高优先级
            dest_x=0,  # 物理引擎在 (0, 0)
            dest_y=0,
            vc_id=0,
        )
        
        # 注入NoC
        if self.noc_router.inject_flit(flit):
            self._pending_flits.append(flit)
            self.state.n_action_events += 1
            
            # 应用行动到物理世界
            self.world_engine.apply_action(agent_id, action)
            
            return True
        return False
    
    def perceive_world_via_noc(self, agent_id: int,
                                agent_wave: ComplexWaveTensor) -> Optional[ComplexWaveTensor]:
        """
        Agent通过NoC感知物理世界
        
        流程:
        1. NoC路由感知请求
        2. 物理引擎计算感知结果
        3. 通过NoC返回感知波函数
        """
        if agent_id not in self._agent_coords:
            return None
        
        agent_x, agent_y = self._agent_coords[agent_id]
        agent_pos = np.array([agent_x / 32.0, agent_y / 32.0]) * self.world_engine.cfg.string_length
        
        # 创建感知请求Flit
        request_flit = Flit(
            flit_type=FlitType.HEADTAIL,
            qtx_channel=0,
            qtx_protocol=1,
            qtx_priority=QoSPriority.HIGH,
            dest_x=0,
            dest_y=0,
            vc_id=1,
        )
        
        if self.noc_router.inject_flit(request_flit):
            # 计算感知结果
            perceived = self.world_engine.perceive(agent_pos, agent_wave)
            self.state.n_perception_events += 1
            
            # 尝试通过NoC发送响应 (不阻塞感知)
            response_flit = Flit(
                flit_type=FlitType.HEADTAIL,
                qtx_channel=0,
                qtx_protocol=1,
                qtx_priority=QoSPriority.HIGH,
                dest_x=agent_x,
                dest_y=agent_y,
                vc_id=1,
            )
            # NoC发送失败不影响感知结果返回
            self.noc_router.inject_flit(response_flit)
            
            return perceived
        return None
    
    def evolve_world(self, dt: float = 0.01) -> Dict:
        """
        物理世界时间演化
        
        1. 推进物理引擎
        2. 持久化到eMRAM
        3. NoC路由广播
        """
        # 物理世界演化
        physics_result = self.world_engine.evolve(dt)
        self._n_world_evolve_steps += 1
        
        # 推进NoC路由器
        noc_result = self.noc_router.tick()
        
        # 每10步持久化一次
        if self._n_world_evolve_steps % 10 == 0:
            persist_result = self.persist_world_state()
        else:
            persist_result = {}
        
        return {
            'physics': physics_result,
            'noc': noc_result,
            'persist': persist_result,
            'world_time': self.world_engine.time,
        }
    
    def broadcast_world_update(self) -> Dict:
        """
        广播物理世界更新到所有Agent
        
        通过NoC发送更新通知到所有注册的Agent节点
        """
        updates_sent = 0
        
        for agent_id, (gx, gy) in self._agent_coords.items():
            flit = Flit(
                flit_type=FlitType.HEADTAIL,
                qtx_channel=0,
                qtx_protocol=2,  # World update protocol
                qtx_priority=QoSPriority.NORMAL,
                dest_x=gx,
                dest_y=gy,
                vc_id=2,
            )
            
            if self.noc_router.inject_flit(flit):
                updates_sent += 1
        
        self.state.last_noc_routed_flits = updates_sent
        
        return {
            'n_updates_sent': updates_sent,
            'n_agents': len(self._agent_coords),
        }
    
    def get_world_state(self) -> Dict:
        """获取物理世界完整状态"""
        world_state = self.world_engine.get_world_state()
        emram_stats = self.emram_ctrl.get_stats()
        noc_stats = self.noc_router.get_stats()
        
        return {
            'world': world_state,
            'emram': emram_stats,
            'noc': noc_stats,
            'bridge_state': {
                'env_wave_stored': self.state.env_wave_stored,
                'tda_features_stored': self.state.tda_features_stored,
                'n_action_events': self.state.n_action_events,
                'n_perception_events': self.state.n_perception_events,
                'string_modes_persisted': self.state.string_modes_persisted,
                'n_world_evolve_steps': self._n_world_evolve_steps,
                'n_persistence_cycles': self._n_persistence_cycles,
            },
        }
