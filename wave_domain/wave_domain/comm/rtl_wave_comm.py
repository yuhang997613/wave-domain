"""
RTL 增强的波域通信管理器

整合:
1. QTX Controller (RTL仿真) — 8路并行量子通道传输控制
2. Quantum Protocol Stack (RTL仿真) — 7层 OSI 量子协议栈
3. FDM Router — 频分复用路由
4. Quantum Modulator — 量子调制/解调
5. Vacuum Channel — 真空通道传输
6. Entanglement Manager — 量子纠缠管理

数据流 (TX):
    Agent WaveState 
        ↓ (ComplexWaveTensor)
    WaveCommManager.send()
        ↓
    [RTL层] QTX Controller → Protocol Stack (L7→L1)
        ↓
    [量子层] 量子调制 → FDM复用 → 真空通道
        ↓
    [RTL层] Protocol Stack (L1→L7) → 目标Agent

架构:
    ┌───────────────────────────────────────────────────┐
    │              WaveDomainRTLComm                     │
    │  ┌─────────┐  ┌─────────────┐  ┌───────────────┐  │
    │  │  QTX    │→ │Proto Stack  │→ │Quantum Mod.   │  │
    │  │Controller│ │ (L1-L7)     │  │(QPSK/QAM)     │  │
    │  └─────────┘  └─────────────┘  └───────────────┘  │
    │       ↓              ↓                   ↓         │
    │  ┌─────────┐  ┌─────────────┐  ┌───────────────┐  │
    │  │ Channel │← │ FDM Router  │← │Vacuum Channel │  │
    │  │ States  │  │ (频分分配)   │  │ (传输损耗)     │  │
    │  └─────────┘  └─────────────┘  └───────────────┘  │
    └───────────────────────────────────────────────────┘
"""

import torch
import numpy as np
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.core.config import CommConfig
from wave_domain.comm.fdm_router import FDMRouter, Channel
from wave_domain.comm.wave_comm import (
    QuantumModulator, VacuumChannel, 
    EntanglementManager, CommQualityMonitor, CommResult
)
from wave_domain.comm.qtx_simulator import (
    QTXControllerSimulator, TXRequest, TXResult,
    ConfigMode, ProtocolType, ChannelState
)
from wave_domain.comm.qproto_simulator import (
    QuantumProtocolStack, AppMessage, QuantumPacket
)
from wave_domain.comm.rtl_bridge import RTLBusBridge


@dataclass
class RTLCommResult:
    """RTL增强通信结果"""
    received_wave: ComplexWaveTensor
    channel_id: int = -1
    protocol: str = "QED"
    quality: float = 1.0
    latency: float = 0.0
    rtl_cycles: int = 0
    session_id: int = 0
    ecc_type: str = "3QUBIT"
    tx_status: str = "SUCCESS"


class WaveDomainRTLComm:
    """
    RTL 增强的波域通信管理器
    
    统一接口:
    - send(): 点对点通信 (通过RTL控制器 + 协议栈)
    - broadcast(): 广播通信 (通过GHZ纠缠)
    - compute_via_interference(): 波干涉计算
    - get_statistics(): 全系统统计
    
    RTL配置:
    - n_channels: 并行量子通道数 (默认8)
    - config_mode: 控制器配置模式 (自适应/低延迟/高吞吐/量子安全)
    - timeout_cycles: L4传输超时周期
    - heartbeat_interval: L5心跳间隔
    """
    
    def __init__(self, cfg: CommConfig, n_channels: int = 8,
                 config_mode: ConfigMode = ConfigMode.ADAPTIVE):
        # ── RTL 控制器 ──
        self.qtx_controller = QTXControllerSimulator(
            n_channels=n_channels
        )
        self.qtx_controller.config_mode = config_mode
        
        # ── 协议栈 (每对通信独立实例) ──
        self._proto_stacks: Dict[Tuple[int, int], QuantumProtocolStack] = {}
        self._node_positions: Dict[int, Tuple[int, int]] = {}
        
        # ── FDM 路由器 ──
        self.fdm_router = FDMRouter(
            n_channels=cfg.n_comm_channels,
            base_freq=cfg.fdm_base_freq,
            channel_spacing=cfg.fdm_spacing
        )
        
        # ── 量子调制器 ──
        self.quantum_modulator = QuantumModulator(
            scheme=cfg.modulation_scheme,
            entanglement_strength=cfg.entanglement_strength
        )
        
        # ── 真空通道 ──
        self.vacuum_channel = VacuumChannel(
            length=cfg.channel_length,
            loss_coefficient=cfg.loss_coefficient
        )
        
        # ── 纠缠管理器 ──
        self.entanglement_manager = EntanglementManager(
            max_entangled_pairs=cfg.max_entangled_pairs
        )
        
        # ── 质量监控 ──
        self.quality_monitor = CommQualityMonitor()
        
        # ── 订阅关系 ──
        self._subscribers: Dict[int, List[int]] = {}
        
        # ── Agent节点位置 (用于L3路由) ──
        self._node_positions: Dict[int, Tuple[int, int]] = {}
    
    def register_agent(self, agent_id: int, grid_x: int = 0, grid_y: int = 0):
        """
        注册Agent到通信网络
        
        Args:
            agent_id: Agent ID
            grid_x, grid_y: 网格坐标 (用于L3 XY路由)
        """
        self._node_positions[agent_id] = (grid_x, grid_y)
    
    def send(self, sender_id: int, receiver_id: int,
             message: ComplexWaveTensor,
             msg_type: int = 0, priority: int = 5,
             security: bool = False) -> RTLCommResult:
        """
        Agent间 RTL 增强波函数通信
        
        完整流程:
        1. QTX Controller: 仲裁 → 负载均衡 → 协议选择 → ECC → 分发
        2. Protocol Stack: L7 → L6 → L5 → L4 → L3 → L2 → L1
        3. Quantum Modulator: 量子调制 (QPSK/QAM/纠缠)
        4. FDM Router: 频分复用
        5. Vacuum Channel: 真空传输
        6. 接收端: 解调 → 解复用 → L1 → L2 → L3 → L4 → L5 → L6 → L7
        
        Args:
            sender_id: 发送者ID
            receiver_id: 接收者ID
            message: 波函数消息 (ComplexWaveTensor)
            msg_type: 消息类型
            priority: 优先级 (0-9)
            security: 是否需要量子安全
        """
        start_time = time.time()
        
        # ═══════ 步骤 1: QTX Controller 传输控制 ═══════
        # 将波函数转换为总线数据
        bus_data = RTLBusBridge.wave_to_bus_data(message)
        
        req = TXRequest(
            data=bus_data,
            size=message.shape[0] if hasattr(message, 'shape') else 128,
            priority=priority,
            security=security,
        )
        
        # 提交请求
        self.qtx_controller.request(req)
        
        # 推进控制器直到完成
        tx_result = None
        max_cycles = 500
        for _ in range(max_cycles):
            result = self.qtx_controller.tick()
            if result is not None:
                tx_result = result
                break
        
        if tx_result is None:
            tx_result = TXResult(success=False, status=0xFF)
        
        # ═══════ 步骤 2: Protocol Stack 封装 ═══════
        # 获取或创建协议栈实例
        stack_key = (sender_id, receiver_id)
        if stack_key not in self._proto_stacks:
            self._proto_stacks[stack_key] = QuantumProtocolStack(
                node_x=self._node_positions.get(sender_id, (0, 0))[0],
                node_y=self._node_positions.get(sender_id, (0, 0))[1],
            )
        
        stack = self._proto_stacks[stack_key]
        
        # 构建应用消息
        app_msg = AppMessage(
            payload=bus_data,
            msg_type=msg_type,
            src_crane_id=sender_id,
            dest_crane_id=receiver_id,
        )
        
        # TX 请求
        stack.tx_request(app_msg)
        
        # 推进协议栈
        for _ in range(20):
            stack.tick()
        
        session_id = stack.current_session_id
        
        # ═══════ 步骤 3: 量子调制 ═══════
        # 检查是否有纠缠对
        if self.entanglement_manager.has_entangled_pair(sender_id, receiver_id):
            entangled_state = self.entanglement_manager.get_pair(sender_id, receiver_id)
            modulated = self.quantum_modulator.modulate_entangled(message, entangled_state)
        else:
            modulated = self.quantum_modulator.modulate(message)
        
        # ═══════ 步骤 4: FDM 通道分配 ═══════
        channel = self.fdm_router.allocate(sender_id, receiver_id, 
                                           priority=priority / 10.0)
        
        # ═══════ 步骤 5: 真空传输 ═══════
        received = self.vacuum_channel.transmit(modulated)
        
        # ═══════ 步骤 6: 接收端处理 ═══════
        # 解调
        received_wave = self.quantum_modulator.demodulate(received)
        
        # FDM 解复用 (仅多信号复合时需要)
        if channel and self.fdm_router.n_channels > 1:
            try:
                demuxed = self.fdm_router.demultiplex(received_wave, channel)
                received_wave = demuxed
            except RuntimeError:
                # 单信号通信不需要FDM解复用
                pass
        
        # ═══════ 步骤 7: 接收端协议栈处理 ═══════
        rx_stack_key = (receiver_id, sender_id)
        if rx_stack_key not in self._proto_stacks:
            self._proto_stacks[rx_stack_key] = QuantumProtocolStack(
                node_x=self._node_positions.get(receiver_id, (0, 0))[0],
                node_y=self._node_positions.get(receiver_id, (0, 0))[1],
            )
        
        rx_stack = self._proto_stacks[rx_stack_key]
        
        # 物理层接收 (量子态 → 包)
        quantum_state = stack.get_quantum_state_for_tx()
        rx_stack.rx_physical(quantum_state['re'], quantum_state['im'])
        
        # 推进接收协议栈
        for _ in range(20):
            rx_stack.tick()
        
        # 获取应用层数据
        rx_msgs = rx_stack.get_app_rx()
        
        # ═══════ 步骤 8: 质量计算 ═══════
        quality = self._compute_quality(message, received_wave)
        
        # 更新通道质量反馈到 QTX Controller
        ch_id = tx_result.active_channels - 1 if tx_result.active_channels > 0 else 0
        self.qtx_controller.update_channel_metrics(
            ch_id,
            latency=max(1, int(start_time * 1e6)),  # 微秒级
            error_rate=max(0, int((1 - quality) * 255)),
            bandwidth=channel.bandwidth if channel else 50,
        )
        
        # 记录质量
        latency = time.time() - start_time
        self.quality_monitor.record(sender_id, receiver_id, quality)
        self.fdm_router.record_quality(sender_id, receiver_id, quality)
        
        # 协议字符串
        proto_map = {
            ProtocolType.QED_DIRECT: "QED_DIRECT",
            ProtocolType.QED: "QED",
            ProtocolType.QED_BATCH: "QED_BATCH",
            ProtocolType.QKD_BB84: "QKD_BB84",
        }
        proto_str = proto_map.get(self.qtx_controller.selected_proto, "QED")
        ecc_str = "3QUBIT"
        if tx_result.success:
            if self.qtx_controller.config_mode == ConfigMode.QUANTUM_SAFE:
                ecc_str = "SURFACE"
            elif self.qtx_controller.config_mode == ConfigMode.HIGH_THROUGHPUT:
                ecc_str = "SHOR"
        
        return RTLCommResult(
            received_wave=received_wave,
            channel_id=channel.frequency if channel else -1,
            protocol=proto_str,
            quality=quality,
            latency=latency,
            rtl_cycles=tx_result.latency_cycles,
            session_id=session_id,
            ecc_type=ecc_str,
            tx_status="SUCCESS" if tx_result.success else "ERROR",
        )
    
    def broadcast(self, sender_id: int, 
                  message: ComplexWaveTensor,
                  msg_type: int = 0) -> Dict[int, RTLCommResult]:
        """
        一对多广播 (通过GHZ纠缠态)
        """
        receivers = self._subscribers.get(sender_id, [])
        
        # 创建GHZ纠缠态
        if len(receivers) > 2:
            self.entanglement_manager.create_ghz_state(
                [sender_id] + receivers
            )
        
        results = {}
        for receiver_id in receivers:
            results[receiver_id] = self.send(
                sender_id, receiver_id, message, msg_type
            )
        
        return results
    
    def compute_via_interference(self, waves: List[ComplexWaveTensor]) -> ComplexWaveTensor:
        """
        通信-计算融合: 通过波函数干涉执行计算
        
        多个Agent的波函数在通道中自然干涉，
        干涉结果即为聚合计算
        """
        if not waves:
            return ComplexWaveTensor.zeros((128,))
        
        combined = waves[0]
        for wave in waves[1:]:
            combined = combined + wave
        
        return combined.normalize()
    
    def subscribe(self, sender_id: int, receiver_id: int):
        """订阅发送者的广播"""
        if sender_id not in self._subscribers:
            self._subscribers[sender_id] = []
        if receiver_id not in self._subscribers[sender_id]:
            self._subscribers[sender_id].append(receiver_id)
    
    def unsubscribe(self, sender_id: int, receiver_id: int):
        """取消订阅"""
        if sender_id in self._subscribers:
            if receiver_id in self._subscribers[sender_id]:
                self._subscribers[sender_id].remove(receiver_id)
    
    def create_entanglement(self, agent_a: int, agent_b: int, dim: int = 128):
        """创建纠缠对"""
        self.entanglement_manager.create_entangled_pair(agent_a, agent_b, dim)
    
    def _compute_quality(self, original: ComplexWaveTensor, 
                         received: ComplexWaveTensor) -> float:
        """计算通信质量 (相干性)"""
        try:
            coherence = original.coherence(received)
            return coherence.item()
        except:
            return 0.0
    
    def get_rtl_statistics(self) -> Dict:
        """获取RTL层统计"""
        return {
            'qtx_controller': self.qtx_controller.get_statistics(),
            'protocol_stacks': {
                str(k): v.get_statistics() 
                for k, v in self._proto_stacks.items()
            },
            'fdm': self.fdm_router.get_statistics(),
            'entanglement': self.entanglement_manager.get_statistics(),
            'global_quality': self.quality_monitor.get_global_quality(),
        }
    
    def get_channel_states(self) -> List[Dict]:
        """获取所有QTX通道状态"""
        return self.qtx_controller.get_channel_states()
