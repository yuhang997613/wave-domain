"""
QTX Controller Python 行为级仿真

对应 RTL: qtx_controller.v, qtx_channel.v, qtx_arbiter.v, qtx_loadbal.v, 
          qtx_protocol_selector.v, qtx_ecc_encoder.v

功能:
1. 8路并行量子通道的自适应传输控制
2. 优先级仲裁 → 负载均衡 → 协议选择 → ECC编码 → 分发
3. 与 FDMRouter 对接 (频分复用)
4. 与 VacuumChannel 对接 (通道质量反馈)

架构映射:
    WaveComm.send() ──→ QTXController.request() 
                           ↓
                    ┌─仲裁→负载均衡→协议选择→ECC→分发─┐
                    ↓                                 ↓
                QTXChannel × 8 ──→ FDM Channel ──→ VacuumChannel
"""

import enum
import time
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from wave_domain.comm.rtl_bridge import RTLPortSimulator, RTLBusBridge, Signal, Register
from wave_domain.core.wave_tensor import ComplexWaveTensor


# ═══════════════════════════════════════════════════════
# 状态枚举 (与RTL一致)
# ═══════════════════════════════════════════════════════

class PipelineStage(enum.IntEnum):
    """qtx_controller 流水线阶段"""
    IDLE = 0
    ARBITRATE = 1
    LOADBAL = 2
    PROTOCOL = 3
    ECC = 4
    DISPATCH = 5
    MONITOR = 6
    STATS = 7


class ChannelState(enum.IntEnum):
    """qtx_channel 状态"""
    IDLE = 0
    BUSY = 1
    ERROR = 2
    MAINT = 3


class ProtocolType(enum.IntEnum):
    """协议编码"""
    QED_DIRECT = 0   # 直接纠缠分发
    QED = 1          # 标准纠缠分发
    QED_BATCH = 2    # 批量分发
    QKD_BB84 = 3     # BB84量子密钥分发


class ECCType(enum.IntEnum):
    """ECC类型"""
    THREE_QUBIT = 0  # 3-qubit bit-flip (1→3)
    SHOR = 1         # Shor 9-qubit (1→9)
    SURFACE = 2      # Surface code (1→9)


# ═══════════════════════════════════════════════════════
# QTX Channel 仿真
# ═══════════════════════════════════════════════════════

@dataclass
class QTXChannelMetrics:
    """通道测量指标"""
    latency: int = 10          # 延迟 (cycles)
    error_rate: int = 5        # 误码率 Q8 (0-255)
    bandwidth: int = 50        # 带宽 (Mbps)
    tx_count: int = 0          # 传输计数
    err_count: int = 0         # 错误计数
    
    @property
    def score(self) -> int:
        """
        score = latency + 100*error_rate - 10*bandwidth
        与RTL qtx_channel.v 第74行一致
        """
        raw = self.latency + 100 * self.error_rate - 10 * self.bandwidth
        return max(0, raw)


class QTXChannelSimulator:
    """
    单量子通道仿真 (对应 qtx_channel.v)
    
    状态机:
    IDLE → (start) → BUSY → (done/error) → IDLE/ERROR
    ERROR → (maint_req) → MAINT → (maint_done) → IDLE
    """
    
    def __init__(self, ch_id: int):
        self.ch_id = ch_id
        self.state = ChannelState.IDLE
        self.metrics = QTXChannelMetrics()
        
        # TX 流水线寄存器
        self.tx_pipe_data = 0
        self.tx_pipe_valid = False
        self.tx_cycles = 0
        
        # 输出
        self.tx_done = False
        self.tx_data_out = 0
        self.tx_ready = True
        self.ch_available = True
        
        # 协议分配
        self.assigned_proto = ProtocolType.QED_DIRECT
    
    def start_tx(self, data: int, proto: ProtocolType = ProtocolType.QED_DIRECT):
        """开始传输 (对应 ch_start)"""
        if self.state == ChannelState.IDLE and self.tx_ready:
            self.state = ChannelState.BUSY
            self.tx_pipe_data = data
            self.tx_pipe_valid = True
            self.tx_ready = False
            self.ch_available = False
            self.tx_cycles = 0
            self.metrics.tx_count += 1
            self.assigned_proto = proto
    
    def complete_tx(self, error: bool = False):
        """完成传输 (对应 ch_done_ext / ch_error)"""
        if self.state == ChannelState.BUSY:
            if error:
                self.state = ChannelState.ERROR
                self.metrics.err_count += 1
                self.tx_pipe_valid = False
            else:
                self.tx_data_out = self.tx_pipe_data
                self.tx_done = True
                self.state = ChannelState.IDLE
                self.tx_pipe_valid = False
                self.tx_ready = True
                self.ch_available = True
    
    def tick(self):
        """推进一个时钟周期"""
        self.tx_done = False
        
        if self.state == ChannelState.BUSY:
            self.tx_cycles += 1
            
            # 仿真模式: 1周期后自动完成 (对应硬件中的快速完成)
            if self.tx_cycles >= 1:
                self.complete_tx()
                return
            
            # 超时保护 (250 cycles, 与RTL一致)
            if self.tx_cycles >= 250:
                self.state = ChannelState.ERROR
                self.metrics.err_count += 1
                self.tx_pipe_valid = False
        
        elif self.state == ChannelState.ERROR:
            # 自动恢复 (5 cycles)
            if self.tx_cycles < 5:
                self.tx_cycles += 1
            else:
                self.state = ChannelState.IDLE
                self.tx_cycles = 0
                self.tx_ready = True
                self.ch_available = True
    
    def update_metrics(self, latency: int = None, error_rate: int = None, 
                       bandwidth: int = None):
        """更新测量指标 (对应 meas_valid)"""
        if latency is not None:
            self.metrics.latency = latency
        if error_rate is not None:
            self.metrics.error_rate = error_rate
        if bandwidth is not None:
            self.metrics.bandwidth = bandwidth
    
    def request_maintenance(self):
        """请求维护 (对应 ch_maint_req)"""
        if self.state in (ChannelState.ERROR, ChannelState.IDLE):
            self.state = ChannelState.MAINT
            self.ch_available = False
            self.tx_ready = False
    
    def complete_maintenance(self):
        """完成维护 (对应 ch_maint_done)"""
        if self.state == ChannelState.MAINT:
            self.state = ChannelState.IDLE
            self.metrics.error_rate = 0
            self.metrics.err_count = 0
            self.ch_available = True
            self.tx_ready = True


# ═══════════════════════════════════════════════════════
# QTX Controller 仿真
# ═══════════════════════════════════════════════════════

class ConfigMode(enum.IntEnum):
    """配置模式"""
    ADAPTIVE = 0          # 自动优化
    LOW_LATENCY = 1       # 最小延迟
    HIGH_THROUGHPUT = 2   # 最大吞吐
    QUANTUM_SAFE = 3      # 最大安全


@dataclass
class TXRequest:
    """传输请求"""
    data: int = 0
    size: int = 0
    priority: int = 0       # 0-9
    security: bool = False


@dataclass
class TXResult:
    """传输结果"""
    success: bool = False
    data: int = 0
    status: int = 0
    latency_cycles: int = 0
    active_channels: int = 0
    avg_latency: int = 0
    avg_error_rate: int = 0


class QTXControllerSimulator:
    """
    QTX 控制器仿真 (对应 qtx_controller.v)
    
    流水线:
    IDLE → ARBITRATE → LOADBAL → PROTOCOL → ECC → DISPATCH → MONITOR → STATS → IDLE
    
    与外部对接:
    - FDMRouter: 通过 channel_mask 分配频分通道
    - VacuumChannel: 通过通道质量反馈更新 metrics
    """
    
    def __init__(self, n_channels: int = 8, clk_freq_hz: float = 1e9):
        self.n_channels = n_channels
        self.clk_freq = clk_freq_hz
        
        # 8个通道
        self.channels = [QTXChannelSimulator(i) for i in range(n_channels)]
        
        # 流水线状态
        self.pipeline_st = PipelineStage.IDLE
        
        # 统计
        self.stat_total_tx = 0
        self.stat_success_tx = 0
        self.stat_error_tx = 0
        self.stat_avg_latency = 0
        self.stat_avg_error_rate = 0
        self.stat_throughput = 0
        self.stat_active_ch = 0
        
        # 配置
        self.config_mode = ConfigMode.ADAPTIVE
        self.cfg_ecc_type = ECCType.THREE_QUBIT
        
        # 内部状态
        self.monitor_cycles = 0
        self.dispatched_mask = 0
        self.selected_proto = ProtocolType.QED_DIRECT
        self.selected_ecc = ECCType.THREE_QUBIT
        self.ecc_result_data = 0
        self.arb_grant_ch = 0
        
        # 请求队列
        self._pending_request: Optional[TXRequest] = None
        self._tx_start_cycle = 0
        
        # 仿真时钟
        self.cycle_count = 0
    
    def request(self, req: TXRequest) -> bool:
        """
        提交传输请求 (对应 tx_req_valid)
        
        Returns: True 如果请求被接受
        """
        if self.pipeline_st == PipelineStage.IDLE:
            self._pending_request = req
            return True
        return False
    
    def tick(self) -> Optional[TXResult]:
        """
        推进一个时钟周期
        
        Returns: TXResult 如果传输完成, 否则 None
        """
        self.cycle_count += 1
        result = None
        
        # 更新所有通道
        for ch in self.channels:
            ch.tick()
        
        # 流水线 FSM
        old_stage = self.pipeline_st
        self._step_pipeline()
        
        # 更新统计
        self._update_stats()
        
        # 如果完成传输，返回结果
        if old_stage == PipelineStage.STATS and self.pipeline_st == PipelineStage.IDLE:
            result = self._collect_result()
            self._pending_request = None
        
        return result
    
    def _step_pipeline(self):
        """推进流水线 (对应 qtx_controller.v 的 main pipeline FSM)"""
        if self.pipeline_st == PipelineStage.IDLE:
            if self._pending_request is not None:
                self.pipeline_st = PipelineStage.ARBITRATE
        
        elif self.pipeline_st == PipelineStage.ARBITRATE:
            # 仲裁: 选择可用通道中分数最高的
            best_ch = self._arbitrate()
            self.arb_grant_ch = best_ch
            self.pipeline_st = PipelineStage.LOADBAL
        
        elif self.pipeline_st == PipelineStage.LOADBAL:
            # 负载均衡: 选择 top-4 通道
            self.pipeline_st = PipelineStage.PROTOCOL
        
        elif self.pipeline_st == PipelineStage.PROTOCOL:
            # 协议选择
            req = self._pending_request
            avg_err = self._compute_avg_error()
            avg_lat = self._compute_avg_latency()
            self.selected_proto = self._select_protocol(
                req.size if req else 0, avg_err, avg_lat, req.security if req else False
            )
            self.pipeline_st = PipelineStage.ECC
        
        elif self.pipeline_st == PipelineStage.ECC:
            # ECC编码
            req = self._pending_request
            self.selected_ecc = self._select_ecc()
            self.ecc_result_data = self._ecc_encode(req.data if req else 0)
            self.pipeline_st = PipelineStage.DISPATCH
            self.stat_total_tx += 1
        
        elif self.pipeline_st == PipelineStage.DISPATCH:
            # 分发到通道
            mask = self._select_channel_mask()
            self.dispatched_mask = mask
            self.monitor_cycles = 0
            
            for i in range(self.n_channels):
                if mask & (1 << i):
                    self.channels[i].start_tx(self.ecc_result_data, self.selected_proto)
            
            self.pipeline_st = PipelineStage.MONITOR
        
        elif self.pipeline_st == PipelineStage.MONITOR:
            self.monitor_cycles += 1
            
            # 检查是否所有通道完成
            any_pending = False
            for i in range(self.n_channels):
                if self.dispatched_mask & (1 << i):
                    if not self.channels[i].tx_done and self.channels[i].state == ChannelState.BUSY:
                        any_pending = True
            
            # 完成条件
            if self.monitor_cycles >= 250 or not any_pending:
                self.pipeline_st = PipelineStage.STATS
                # 标记通道完成
                for i in range(self.n_channels):
                    if self.dispatched_mask & (1 << i):
                        if self.channels[i].state == ChannelState.BUSY:
                            self.channels[i].complete_tx()
        
        elif self.pipeline_st == PipelineStage.STATS:
            # 收集结果
            self.pipeline_st = PipelineStage.IDLE
    
    def _arbitrate(self) -> int:
        """仲裁: 选择分数最低的通道 (分数越低越好)"""
        best_ch = 0
        best_score = float('inf')
        for i, ch in enumerate(self.channels):
            if ch.ch_available and ch.metrics.score < best_score:
                best_score = ch.metrics.score
                best_ch = i
        return best_ch
    
    def _select_channel_mask(self) -> int:
        """选择通道掩码 (top-4)"""
        ranked = sorted(range(self.n_channels), 
                       key=lambda i: self.channels[i].metrics.score)
        mask = 0
        for i in ranked[:min(4, self.n_channels)]:
            mask |= (1 << i)
        return mask
    
    def _select_protocol(self, data_size: int, avg_err: int, 
                         avg_lat: int, security: bool) -> ProtocolType:
        """
        协议选择 (对应 qtx_protocol_selector.v)
        
        逻辑:
        - security=True → QKD_BB84
        - data_size大 → QED_BATCH
        - 低错误率 → QED_DIRECT
        """
        if security:
            return ProtocolType.QKD_BB84
        if data_size > 1024:
            return ProtocolType.QED_BATCH
        if avg_err < 10:
            return ProtocolType.QED_DIRECT
        return ProtocolType.QED
    
    def _select_ecc(self) -> ECCType:
        """选择ECC类型"""
        if self.config_mode == ConfigMode.QUANTUM_SAFE:
            return ECCType.SURFACE
        if self.config_mode == ConfigMode.HIGH_THROUGHPUT:
            return ECCType.SHOR
        if self.config_mode == ConfigMode.LOW_LATENCY:
            return ECCType.THREE_QUBIT
        return self.cfg_ecc_type
    
    def _ecc_encode(self, data: int) -> int:
        """ECC编码 (简化: 添加冗余位)"""
        # 简化: 复制数据作为冗余
        if self.selected_ecc == ECCType.THREE_QUBIT:
            return data | (data << 4) | (data << 8)
        elif self.selected_ecc == ECCType.SHOR:
            encoded = 0
            for i in range(9):
                encoded |= (data & 0xF) << (i * 4)
            return encoded & 0xFFFFFFFF
        else:  # SURFACE
            return data | (data << 4) | (data << 8) | (data << 12)
    
    def _compute_avg_error(self) -> int:
        """计算平均错误率"""
        if not self.channels:
            return 0
        return sum(ch.metrics.error_rate for ch in self.channels) // len(self.channels)
    
    def _compute_avg_latency(self) -> int:
        """计算平均延迟"""
        if not self.channels:
            return 0
        return sum(ch.metrics.latency for ch in self.channels) // len(self.channels)
    
    def _update_stats(self):
        """更新统计信息"""
        self.stat_active_ch = sum(1 for ch in self.channels 
                                  if ch.state == ChannelState.BUSY)
        if self.channels:
            self.stat_avg_latency = (
                sum(ch.metrics.latency for ch in self.channels) // len(self.channels)
            )
            self.stat_avg_error_rate = (
                sum(ch.metrics.error_rate for ch in self.channels) // len(self.channels)
            )
    
    def _collect_result(self) -> TXResult:
        """收集传输结果"""
        has_error = any(
            self.channels[i].metrics.err_count > 0
            for i in range(self.n_channels)
            if self.dispatched_mask & (1 << i)
        )
        
        if has_error:
            self.stat_error_tx += 1
        else:
            self.stat_success_tx += 1
        
        result = TXResult(
            success=not has_error,
            data=self.ecc_result_data,
            status=0xE0 if has_error else 0xF0,
            latency_cycles=self.cycle_count - self._tx_start_cycle,
            active_channels=self.stat_active_ch,
            avg_latency=self.stat_avg_latency,
            avg_error_rate=self.stat_avg_error_rate,
        )
        
        self.stat_throughput = self.stat_success_tx
        return result
    
    def update_channel_metrics(self, ch_id: int, **kwargs):
        """更新指定通道的测量指标"""
        if 0 <= ch_id < self.n_channels:
            self.channels[ch_id].update_metrics(**kwargs)
    
    def get_channel_states(self) -> List[Dict]:
        """获取所有通道状态"""
        return [
            {
                'id': ch.ch_id,
                'state': ch.state.name,
                'available': ch.ch_available,
                'score': ch.metrics.score,
                'latency': ch.metrics.latency,
                'error_rate': ch.metrics.error_rate,
                'bandwidth': ch.metrics.bandwidth,
                'tx_count': ch.metrics.tx_count,
                'err_count': ch.metrics.err_count,
            }
            for ch in self.channels
        ]
    
    def get_statistics(self) -> Dict:
        """获取控制器统计"""
        return {
            'total_tx': self.stat_total_tx,
            'success_tx': self.stat_success_tx,
            'error_tx': self.stat_error_tx,
            'active_channels': self.stat_active_ch,
            'avg_latency': self.stat_avg_latency,
            'avg_error_rate': self.stat_avg_error_rate,
            'throughput': self.stat_throughput,
            'channel_states': self.get_channel_states(),
        }
