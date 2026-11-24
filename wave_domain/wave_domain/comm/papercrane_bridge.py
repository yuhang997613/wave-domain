"""
Papercrane ↔ WaveDomain 量子桥接层

职责:
1. CraneNode ↔ WaveAgent 双向映射
2. QuantumSQLBridge ↔ RTL QTX 通信对接
3. ThousandCrane 协同协议 ↔ WaveDomainRTLComm
4. 纸鹤纠缠网络 ↔ 波域纠缠管理器

架构映射:
    papercrane                          wave_domain
    ──────────                          ───────────
    CraneNode           ←→             WaveAgent
    QuantumSQLBridge    ←→             QTX Controller + ProtoStack
    TxBridge            ←→             WaveDomainRTLComm
    VCBridge            ←→             VacuumChannel
    ProtocolBridge      ←→             QuantumProtocolStack
    ThousandCrane       ←→             WaveDomainSystem
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

import sys
from pathlib import Path
_papercrane_dir = Path(__file__).parent.parent.parent / "papercrane"
if str(_papercrane_dir) not in sys.path:
    sys.path.insert(0, str(_papercrane_dir))

# wave_domain imports
from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.agent.wave_agent import WaveAgent, AgentWaveState
from wave_domain.agent.wave_state import AgentWaveState as WDAgentWaveState
from wave_domain.comm.rtl_wave_comm import WaveDomainRTLComm, RTLCommResult
from wave_domain.comm.qtx_simulator import ConfigMode, TXRequest, TXResult
from wave_domain.comm.qproto_simulator import AppMessage, QuantumPacket
from wave_domain.comm.rtl_bridge import RTLBusBridge
from wave_domain.core.config import WaveDomainConfig, CommConfig

# papercrane imports (try/except for graceful degradation)
try:
    from papercrane.thousand_crane import (
        ThousandCraneCoordinator, CraneNode, CoopOpcode
    )
    HAS_THOUSAND_CRANE = True
except ImportError:
    HAS_THOUSAND_CRANE = False
    CraneNode = None
    CoopOpcode = None

try:
    from papercrane.quantum_bridge.sql_bridge import QuantumSQLBridge
    HAS_SQL_BRIDGE = True
except ImportError:
    HAS_SQL_BRIDGE = False
    QuantumSQLBridge = None


@dataclass
class PapercraneWaveState:
    """
    Papercrane 波域状态 (双向映射中间态)
    
    桥接 CraneNode (papercrane) 和 WaveAgent (wave_domain)
    """
    crane_id: int = 0
    # Papercrane 属性
    x: int = 0
    y: int = 0
    load: float = 0.0
    status: str = "idle"
    capabilities: List[int] = field(default_factory=list)
    entangled_peers: List[int] = field(default_factory=list)
    
    # WaveDomain 属性
    wave_agent: Optional[WaveAgent] = None
    wave_state: Optional[WDAgentWaveState] = None
    
    # 通信
    last_comm_time: float = 0.0
    comm_quality: float = 1.0
    
    def to_crane_node(self) -> Dict:
        """转换为 CraneNode 兼容格式"""
        return {
            'crane_id': self.crane_id,
            'x': self.x,
            'y': self.y,
            'load': self.load,
            'status': self.status,
            'entangled_peers': self.entangled_peers.copy(),
        }
    
    def to_wave_message(self) -> ComplexWaveTensor:
        """生成波函数消息 (从纸鹤状态)"""
        if self.wave_state and self.wave_state.emotion:
            return self.wave_state.emotion
        
        # 从纸鹤属性合成波函数
        data = np.array([
            self.crane_id / 1024.0,
            self.load,
            1.0 if self.status == "idle" else 0.0,
        ], dtype=np.float32)
        wave = torch.zeros(128, dtype=torch.complex64)
        for i, v in enumerate(data):
            wave[i] = torch.complex(
                torch.tensor(v), torch.tensor(0.0)
            )
        return ComplexWaveTensor.from_complex(wave)


class PapercraneWaveBridge:
    """
    Papercrane ↔ WaveDomain 核心桥接管理器
    
    功能:
    1. 纸鹤注册/注销 → Agent创建/销毁
    2. 协同协议消息 → 波函数通信
    3. 纠缠网络 → 纠缠管理器
    4. 负载均衡 → 情感涌现/同步反馈
    5. 故障检测 → Agent状态监控
    """
    
    def __init__(self, n_crane: int = 100, n_channels: int = 8,
                 config_mode: ConfigMode = ConfigMode.ADAPTIVE,
                 device: str = "cpu"):
        self.n_crane = n_crane
        self.device = device
        
        # WaveDomain 通信层
        comm_cfg = CommConfig()
        comm_cfg.n_comm_channels = n_channels
        self.rtl_comm = WaveDomainRTLComm(
            comm_cfg, n_channels=n_channels,
            config_mode=config_mode
        )
        
        # 纸鹤-Agent 映射
        self.crane_agents: Dict[int, PapercraneWaveState] = {}
        
        # 协同协议映射
        self._opcode_handlers = {
            0: self._handle_sync,       # SYNC
            1: self._handle_share,      # SHARE
            2: self._handle_migrate,    # MIGRATE
            3: self._handle_heartbeat,  # HEARTBEAT
            4: self._handle_failover,   # FAILOVER
        }
        
        # SQL Bridge (如果可用)
        self.sql_bridge: Optional[QuantumSQLBridge] = None
        if HAS_SQL_BRIDGE:
            try:
                self.sql_bridge = QuantumSQLBridge(
                    db_name="papercrane_wave_db", n_qubits=8
                )
            except Exception:
                pass
        
        # 统计
        self.total_messages = 0
        self.total_failovers = 0
    
    def register_crane(self, crane_id: int, x: int = 0, y: int = 0,
                       capabilities: List[int] = None) -> PapercraneWaveState:
        """
        注册纸鹤到波域网络
        
        等价于 ThousandCraneCoordinator.register() + WaveAgent创建
        """
        state = PapercraneWaveState(
            crane_id=crane_id, x=x, y=y,
            capabilities=capabilities or [],
        )
        
        # 创建对应的 WaveAgent
        cfg = WaveDomainConfig()
        cfg.agent.elnn_config.input_dim = 128
        cfg.agent.elnn_config.emotion_dim = 8
        cfg.agent.cognition_config.hidden_dim = 32
        cfg.agent.cognition_config.output_dim = 16
        cfg.agent.meta_config.hidden_dim = 16
        cfg.agent.meta_config.output_dim = 8
        
        try:
            agent = WaveAgent(
                agent_id=crane_id,
                cfg=cfg.agent,
                device=self.device,
            )
            state.wave_agent = agent
            state.wave_state = agent.wave_state
        except Exception:
            # 如果WaveAgent创建失败，使用简单状态
            state.wave_state = WDAgentWaveState()
            state.wave_state.emotion = ComplexWaveTensor.random(
                (128,), device=self.device
            )
        
        # 注册到RTL通信网络
        self.rtl_comm.register_agent(crane_id, grid_x=x, grid_y=y)
        
        self.crane_agents[crane_id] = state
        return state
    
    def unregister_crane(self, crane_id: int) -> bool:
        """注销纸鹤 (故障切换)"""
        if crane_id in self.crane_agents:
            del self.crane_agents[crane_id]
            return True
        return False
    
    def create_entanglement(self, crane_a: int, crane_b: int) -> bool:
        """
        创建纸鹤间纠缠对
        
        映射: CraneNode.entangled_peers ↔ EntanglementManager
        """
        if crane_a not in self.crane_agents or crane_b not in self.crane_agents:
            return False
        
        self.rtl_comm.create_entanglement(crane_a, crane_b, dim=128)
        
        # 更新纸鹤纠缠网络
        if crane_b not in self.crane_agents[crane_a].entangled_peers:
            self.crane_agents[crane_a].entangled_peers.append(crane_b)
        if crane_a not in self.crane_agents[crane_b].entangled_peers:
            self.crane_agents[crane_b].entangled_peers.append(crane_a)
        
        return True
    
    def send_coop_message(self, sender_id: int, receiver_id: int,
                          opcode: int, payload: Dict = None) -> RTLCommResult:
        """
        发送纸鹤协同协议消息
        
        映射: ThousandCrane协同协议 → WaveDomainRTLComm → RTL QTX
        
        协议映射:
        - SYNC (0)      → 群体同步广播 (msg_type=0)
        - SHARE (1)     → 纠缠组状态共享 (msg_type=1)
        - MIGRATE (2)   → 任务迁移 (msg_type=2)
        - HEARTBEAT (3) → 心跳检测 (msg_type=3)
        - FAILOVER (4)  → 故障切换 (msg_type=4)
        """
        if sender_id not in self.crane_agents:
            raise ValueError(f"Sender crane {sender_id} not registered")
        
        sender = self.crane_agents[sender_id]
        message = sender.to_wave_message()
        
        # 通过RTL通信发送
        result = self.rtl_comm.send(
            sender_id, receiver_id, message,
            msg_type=opcode,
            priority=self._compute_priority(opcode),
            security=(opcode == CoopOpcode.SHARE if CoopOpcode else opcode == 1),
        )
        
        self.total_messages += 1
        import time
        sender.last_comm_time = time.time()
        sender.comm_quality = result.quality
        
        # 更新接收方状态
        if receiver_id in self.crane_agents:
            receiver = self.crane_agents[receiver_id]
            if receiver.wave_agent:
                receiver.wave_agent.receive_perception(result.received_wave)
        
        # 存储到SQL (如果可用)
        if self.sql_bridge:
            try:
                self.sql_bridge.store_training_log(
                    crane_id=f"{sender_id}",
                    step=self.total_messages,
                    loss=1.0 - result.quality,
                    metrics={'opcode': opcode, 'receiver': receiver_id},
                )
            except Exception:
                pass
        
        return result
    
    def _compute_priority(self, opcode: int) -> int:
        """根据协同协议计算优先级"""
        priorities = {
            0: 5,  # SYNC - 中等
            1: 8,  # SHARE - 高 (安全)
            2: 7,  # MIGRATE - 高
            3: 3,  # HEARTBEAT - 低
            4: 9,  # FAILOVER - 最高
        }
        return priorities.get(opcode, 5)
    
    # ═══════ 协同协议处理器 ═══════
    
    def _handle_sync(self, sender: int, receiver: int, payload: Dict) -> Dict:
        """SYNC: 群体同步广播 → 波函数同步"""
        # 同步发送方的相位到接收方
        sender_state = self.crane_agents.get(sender)
        receiver_state = self.crane_agents.get(receiver)
        if sender_state and receiver_state and sender_state.wave_state:
            receiver_state.comm_quality = sender_state.comm_quality
        return {'status': 'synced', 'sender': sender, 'receiver': receiver}
    
    def _handle_share(self, sender: int, receiver: int, payload: Dict) -> Dict:
        """SHARE: 纠缠组状态共享"""
        return {'status': 'shared', 'sender': sender, 'receiver': receiver}
    
    def _handle_migrate(self, sender: int, receiver: int, payload: Dict) -> Dict:
        """MIGRATE: 任务迁移"""
        return {'status': 'migrated', 'sender': sender, 'receiver': receiver}
    
    def _handle_heartbeat(self, sender: int, receiver: int, payload: Dict) -> Dict:
        """HEARTBEAT: 心跳检测"""
        if sender in self.crane_agents:
            self.crane_agents[sender].status = "idle"
        return {'status': 'alive', 'sender': sender}
    
    def _handle_failover(self, sender: int, receiver: int, payload: Dict) -> Dict:
        """FAILOVER: 故障切换"""
        self.total_failovers += 1
        if sender in self.crane_agents:
            self.crane_agents[sender].status = "failed"
        return {'status': 'failover', 'sender': sender, 'receiver': receiver}
    
    def process_coop_message(self, sender_id: int, receiver_id: int,
                              opcode: int, payload: Dict = None) -> Dict:
        """
        处理纸鹤协同协议消息 (通过RTL通信)
        
        流程:
        1. 发送协同消息 (通过RTL)
        2. 根据opcode执行对应处理
        """
        # 发送
        comm_result = self.send_coop_message(
            sender_id, receiver_id, opcode, payload
        )
        
        # 执行对应处理
        handler = self._opcode_handlers.get(opcode)
        if handler:
            handler_result = handler(
                sender_id, receiver_id, payload or {}
            )
        else:
            handler_result = {'status': 'unknown_opcode'}
        
        return {
            'comm': {
                'quality': comm_result.quality,
                'latency': comm_result.latency,
                'protocol': comm_result.protocol,
            },
            'handler': handler_result,
        }
    
    def broadcast_sync(self, sender_id: int,
                       payload: Dict = None) -> Dict[int, Dict]:
        """
        群体同步广播 (SYNC → 所有已注册纸鹤)
        """
        results = {}
        for crane_id in self.crane_agents:
            if crane_id != sender_id:
                results[crane_id] = self.process_coop_message(
                    sender_id, crane_id, 0, payload  # SYNC
                )
        return results
    
    def detect_failures(self, timeout: float = 30.0) -> List[int]:
        """
        故障检测 (基于心跳超时)
        
        返回: 故障纸鹤ID列表
        """
        import time
        failed = []
        current_time = time.time()
        for crane_id, state in self.crane_agents.items():
            if (current_time - state.last_comm_time > timeout
                    and state.status != "failed"):
                failed.append(crane_id)
        return failed
    
    def get_statistics(self) -> Dict:
        """获取桥接统计"""
        return {
            'n_registered': len(self.crane_agents),
            'n_active': sum(1 for s in self.crane_agents.values()
                           if s.status != "failed"),
            'n_failed': sum(1 for s in self.crane_agents.values()
                           if s.status == "failed"),
            'total_messages': self.total_messages,
            'total_failovers': self.total_failovers,
            'rtl_comm': self.rtl_comm.get_rtl_statistics(),
            'sql_bridge': self.sql_bridge.get_db_stats() if self.sql_bridge else None,
            'crane_states': {
                cid: {
                    'status': s.status,
                    'load': s.load,
                    'comm_quality': s.comm_quality,
                    'entangled_peers': s.entangled_peers,
                }
                for cid, s in self.crane_agents.items()
            },
        }
