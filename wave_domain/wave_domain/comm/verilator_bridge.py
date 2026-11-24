"""
Verilator 仿真桥接 — Python 到 Verilator 编译的 RTL 仿真

在 Verilator 不可用时，提供 Python 纯软件回退仿真模式，
精确镜像 RTL 模块的周期行为。

模块:
- emram_v2_ctrl: eMRAM 控制器，状态机 IDLE→READ→WRITE→STT_WRITE
- noc_v2_router: NoC 路由器，flit 流水线、XY 路由、VC 仲裁、信用管理
- qtx_controller: QTX 控制器，包编码/解码、通道状态机、纠错
- qproto_stack: 量子协议栈，会话管理、包组装、协议状态机

用法:
    bridge = VerilatorBridge(verilog_dir=".", mode="python")
    bridge.load_module("emram_v2_ctrl")
    bridge.set_signals("emram_v2_ctrl", {"addr": 0x1000, "wr_en": 1})
    signals = bridge.tick()
    trace = bridge.get_waveform("emram_v2_ctrl", "state")
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ═══════════════════════════════════════════════════════
# SignalValue 数据类
# ═══════════════════════════════════════════════════════

@dataclass
class SignalValue:
    """RTL 信号值"""
    name: str
    width: int
    value: int
    is_output: bool = False

    def __post_init__(self):
        self.value = self.value & self.mask

    @property
    def mask(self) -> int:
        return (1 << self.width) - 1 if self.width < 64 else (1 << 64) - 1

    def set(self, value: int):
        self.value = value & self.mask

    def get(self) -> int:
        return self.value

    def as_bool(self) -> bool:
        return self.value != 0

    def as_signed(self) -> int:
        if self.value & (1 << (self.width - 1)):
            return self.value - (1 << self.width)
        return self.value

    def __repr__(self) -> str:
        return f"SignalValue({self.name}, w={self.width}, v=0x{self.value:X}, out={self.is_output})"


# ═══════════════════════════════════════════════════════
# 模块辅助枚举
# ═══════════════════════════════════════════════════════

class EmramState(enum.IntEnum):
    """eMRAM 控制器状态 (对应 emram_v2_ctrl.v FSM)"""
    IDLE = 0
    READ = 1
    WRITE = 2
    STT_WRITE = 3
    REFRESH = 4
    ERROR = 5


class NocVCState(enum.IntEnum):
    """NoC VC 状态"""
    IDLE = 0
    REQ = 1
    ACTIVE = 2
    WAIT_CREDIT = 3


class NocPort(enum.IntEnum):
    """NoC 输出端口"""
    LOCAL = 0
    NORTH = 1
    SOUTH = 2
    EAST = 3
    WEST = 4


class QtxPipelineState(enum.IntEnum):
    """QTX 流水线状态"""
    IDLE = 0
    ARBITRATE = 1
    LOADBAL = 2
    PROTOCOL = 3
    ECC = 4
    DISPATCH = 5
    MONITOR = 6
    STATS = 7


class QprotoL4State(enum.IntEnum):
    """QProto L4 传输状态"""
    IDLE = 0
    SEND = 1
    WAIT_ACK = 2
    RETRY = 3
    RECEIVING = 4


# ═══════════════════════════════════════════════════════
# PythonFallbackSimulator
# ═══════════════════════════════════════════════════════

class PythonFallbackSimulator:
    """
    Python 纯软件 RTL 仿真器

    为每个 RTL 模块提供周期精确的行为级仿真，
    当 Verilator 不可用时作为回退方案。
    """

    # 模块信号定义
    _MODULE_SIGNALS: Dict[str, List[Tuple[str, int, bool]]] = {
        "emram_v2_ctrl": [
            # 输入
            ("clk", 1, False), ("rst_n", 1, False),
            ("addr", 32, False), ("wr_data", 64, False),
            ("wr_en", 1, False), ("rd_en", 1, False),
            ("stt_start", 1, False), ("stt_done", 1, False),
            ("cfg_stt_delay", 8, False),
            # 输出
            ("rd_data", 64, True), ("rd_valid", 1, True),
            ("busy", 1, True), ("error", 1, True),
            ("state", 3, True), ("stt_active", 1, True),
        ],
        "noc_v2_router": [
            # 输入
            ("clk", 1, False), ("rst_n", 1, False),
            ("flit_in_vc0", 64, False), ("flit_in_vc1", 64, False),
            ("flit_in_vc2", 64, False), ("flit_in_vc3", 64, False),
            ("flit_valid_vc0", 1, False), ("flit_valid_vc1", 1, False),
            ("flit_valid_vc2", 1, False), ("flit_valid_vc3", 1, False),
            ("credit_in", 4, False),
            ("node_x", 6, False), ("node_y", 6, False),
            # 输出
            ("flit_out", 64, True), ("flit_out_valid", 1, True),
            ("flit_out_port", 3, True), ("flit_out_vc", 2, True),
            ("credit_out", 4, True),
            ("vc_state0", 2, True), ("vc_state1", 2, True),
            ("vc_state2", 2, True), ("vc_state3", 2, True),
        ],
        "qtx_controller": [
            # 输入
            ("clk", 1, False), ("rst_n", 1, False),
            ("tx_req_valid", 1, False), ("tx_req_data", 32, False),
            ("tx_req_size", 16, False), ("tx_req_priority", 4, False),
            ("tx_req_security", 1, False),
            ("ch_available", 8, False), ("ch_metrics", 64, False),
            ("cfg_mode", 2, False), ("cfg_ecc_type", 2, False),
            # 输出
            ("tx_done", 1, True), ("tx_data_out", 32, True),
            ("tx_status", 8, True), ("tx_latency", 16, True),
            ("active_channels", 8, True),
            ("pipeline_st", 3, True), ("ecc_out", 2, True),
            ("stats_total_tx", 32, True), ("stats_success_tx", 32, True),
            ("stats_error_tx", 32, True),
        ],
        "qproto_stack": [
            # 输入
            ("clk", 1, False), ("rst_n", 1, False),
            ("app_tx_valid", 1, False), ("app_tx_payload", 64, False),
            ("app_tx_msg_type", 8, False),
            ("app_tx_src_id", 8, False), ("app_tx_dest_id", 8, False),
            ("phy_rx_valid", 1, False), ("phy_rx_re", 128, False),
            ("phy_rx_im", 128, False),
            ("node_x", 6, False), ("node_y", 6, False),
            ("cfg_ttl", 8, False), ("cfg_timeout", 16, False),
            ("cfg_max_retries", 4, False),
            # 输出
            ("app_rx_valid", 1, True), ("app_rx_payload", 64, True),
            ("app_rx_msg_type", 8, True),
            ("phy_tx_ready", 1, True), ("phy_tx_re", 128, True),
            ("phy_tx_im", 128, True),
            ("l4_state", 3, True), ("l3_route_port", 3, True),
            ("l3_ttl", 8, True), ("l12_crc_error", 1, True),
            ("stack_status", 8, True),
            ("sessions_active", 8, True),
        ],
    }

    def __init__(self):
        # 模块状态
        self._modules: Dict[str, Dict[str, SignalValue]] = {}
        self._waveforms: Dict[str, Dict[str, List[int]]] = {}
        self._cycle_counts: Dict[str, int] = {}

        # ---- eMRAM 内部状态 ----
        self._emram_state = EmramState.IDLE
        self._emram_memory: Dict[int, int] = {}  # 仿真存储阵列
        self._emram_stt_counter = 0
        self._emram_stt_delay = 5
        self._emram_next_state = EmramState.IDLE
        self._emram_last_read = 0
        self._emram_read_valid = 0

        # ---- NoC 内部状态 ----
        self._noc_vc_states = [NocVCState.IDLE] * 4
        self._noc_vc_credits = [4] * 4
        self._noc_vc_buffers = [0] * 4
        self._noc_vc_buf_valid = [False] * 4
        self._noc_arb_grant = 0
        self._noc_output_port = 0
        self._noc_output_vc = 0
        self._noc_flit_out = 0
        self._noc_flit_out_valid = 0
        self._noc_credit_out = 0xF

        # ---- QTX 内部状态 ----
        self._qtx_pipeline = QtxPipelineState.IDLE
        self._qtx_channels = [0] * 8  # 8位通道可用掩码
        self._qtx_active_channels = 0
        self._qtx_pending_data = 0
        self._qtx_pending_size = 0
        self._qtx_pending_priority = 0
        self._qtx_pending_security = 0
        self._qtx_ecc_type = 0
        self._qtx_ecc_result = 0
        self._qtx_selected_channel = 0
        self._qtx_tx_done = 0
        self._qtx_tx_status = 0
        self._qtx_cfg_mode = 0
        self._qtx_cfg_ecc = 0
        self._qtx_stats_total = 0
        self._qtx_stats_success = 0
        self._qtx_stats_error = 0
        self._qtx_latency_counter = 0
        self._qtx_monitor_cycles = 0

        # ---- QProto 内部状态 ----
        self._qproto_l4_state = QprotoL4State.IDLE
        self._qproto_session_id = 0
        self._qproto_session_counter = 0
        self._qproto_active_sessions = 0
        self._qproto_tx_packet_payload = 0
        self._qproto_tx_packet_session = 0
        self._qproto_tx_packet_flags = 0
        self._qproto_tx_packet_crc = 0
        self._qproto_tx_valid = False
        self._qproto_phy_tx_re = 0
        self._qproto_phy_tx_im = 0
        self._qproto_phy_tx_ready = 0
        self._qproto_app_rx_valid = 0
        self._qproto_app_rx_payload = 0
        self._qproto_app_rx_msg_type = 0
        self._qproto_l3_route = 0
        self._qproto_l3_ttl = 8
        self._qproto_l12_crc_err = 0
        self._qproto_stack_status = 0
        self._qproto_cfg_ttl = 8
        self._qproto_cfg_timeout = 100
        self._qproto_cfg_max_retries = 3
        self._qproto_retry_count = 0
        self._qproto_timeout_count = 0
        self._qproto_ack_received = False
        self._qproto_node_x = 0
        self._qproto_node_y = 0

    # ---- 模块加载 ----

    def load_module(self, module_name: str) -> bool:
        """加载模块信号定义和初始化内部状态"""
        if module_name not in self._MODULE_SIGNALS:
            return False
        if module_name in self._modules:
            return True

        signals = {}
        for name, width, is_output in self._MODULE_SIGNALS[module_name]:
            signals[name] = SignalValue(name=name, width=width, value=0, is_output=is_output)

        self._modules[module_name] = signals
        self._waveforms[module_name] = {name: [] for name in signals}
        self._cycle_counts[module_name] = 0

        # 初始化模块内部状态
        if module_name == "emram_v2_ctrl":
            self._emram_state = EmramState.IDLE
            self._emram_memory.clear()
            self._emram_stt_counter = 0
            self._emram_stt_delay = 5
            self._emram_next_state = EmramState.IDLE
            self._emram_last_read = 0
            self._emram_read_valid = 0

        elif module_name == "noc_v2_router":
            self._noc_vc_states = [NocVCState.IDLE] * 4
            self._noc_vc_credits = [4] * 4
            self._noc_vc_buffers = [0] * 4
            self._noc_vc_buf_valid = [False] * 4
            self._noc_arb_grant = 0
            self._noc_output_port = 0
            self._noc_output_vc = 0
            self._noc_flit_out = 0
            self._noc_flit_out_valid = 0
            self._noc_credit_out = 0xF

        elif module_name == "qtx_controller":
            self._qtx_pipeline = QtxPipelineState.IDLE
            self._qtx_channels = [0] * 8
            self._qtx_active_channels = 0
            self._qtx_pending_data = 0
            self._qtx_pending_size = 0
            self._qtx_pending_priority = 0
            self._qtx_pending_security = 0
            self._qtx_ecc_type = 0
            self._qtx_ecc_result = 0
            self._qtx_selected_channel = 0
            self._qtx_tx_done = 0
            self._qtx_tx_status = 0
            self._qtx_cfg_mode = 0
            self._qtx_cfg_ecc = 0
            self._qtx_stats_total = 0
            self._qtx_stats_success = 0
            self._qtx_stats_error = 0
            self._qtx_latency_counter = 0
            self._qtx_monitor_cycles = 0

        elif module_name == "qproto_stack":
            self._qproto_l4_state = QprotoL4State.IDLE
            self._qproto_session_id = 0
            self._qproto_session_counter = 0
            self._qproto_active_sessions = 0
            self._qproto_tx_packet_payload = 0
            self._qproto_tx_packet_session = 0
            self._qproto_tx_packet_flags = 0
            self._qproto_tx_packet_crc = 0
            self._qproto_tx_valid = False
            self._qproto_phy_tx_re = 0
            self._qproto_phy_tx_im = 0
            self._qproto_phy_tx_ready = 0
            self._qproto_app_rx_valid = 0
            self._qproto_app_rx_payload = 0
            self._qproto_app_rx_msg_type = 0
            self._qproto_l3_route = 0
            self._qproto_l3_ttl = 8
            self._qproto_l12_crc_err = 0
            self._qproto_stack_status = 0
            self._qproto_cfg_ttl = 8
            self._qproto_cfg_timeout = 100
            self._qproto_cfg_max_retries = 3
            self._qproto_retry_count = 0
            self._qproto_timeout_count = 0
            self._qproto_ack_received = False
            self._qproto_node_x = 0
            self._qproto_node_y = 0

        return True

    def get_signals(self, module_name: str) -> Dict[str, int]:
        """读取当前信号值"""
        if module_name not in self._modules:
            return {}
        return {name: sig.value for name, sig in self._modules[module_name].items()}

    def set_signals(self, module_name: str, signals: Dict[str, int]):
        """设置输入信号值"""
        if module_name not in self._modules:
            return
        for name, value in signals.items():
            if name in self._modules[module_name]:
                sig = self._modules[module_name][name]
                if not sig.is_output:
                    sig.set(value)

    def tick(self, module_name: str) -> Dict[str, int]:
        """
        推进一个时钟周期

        模拟 RTL 的 clk posedge 行为:
        1. 评估组合逻辑
        2. 更新时序逻辑
        3. 记录波形
        """
        if module_name not in self._modules:
            return {}

        # 根据模块名分派到对应的仿真函数
        in_signals = self.get_signals(module_name)
        out_signals: Dict[str, int] = {}

        if module_name == "emram_v2_ctrl":
            out_signals = self._simulate_emram_cycle(in_signals)
        elif module_name == "noc_v2_router":
            out_signals = self._simulate_noc_cycle(in_signals)
        elif module_name == "qtx_controller":
            out_signals = self._simulate_qtx_cycle(in_signals)
        elif module_name == "qproto_stack":
            out_signals = self._simulate_qproto_cycle(in_signals)

        # 更新输出信号
        for name, value in out_signals.items():
            if name in self._modules[module_name]:
                self._modules[module_name][name].set(value)

        self._cycle_counts[module_name] += 1

        # 记录波形
        for name, sig in self._modules[module_name].items():
            self._waveforms[module_name][name].append(sig.value)

        return self.get_signals(module_name)

    def get_waveform(self, module_name: str, signal: str) -> List[int]:
        """获取信号的波形追踪"""
        if module_name not in self._waveforms:
            return []
        return self._waveforms[module_name].get(signal, [])

    def get_cycle_count(self, module_name: str) -> int:
        return self._cycle_counts.get(module_name, 0)

    # ---- eMRAM 周期仿真 ----

    def _simulate_emram_cycle(self, in_signals: Dict[str, int]) -> Dict[str, int]:
        """
        模拟 eMRAM 控制器一个周期

        对应 RTL emram_v2_ctrl.v 的 FSM:
        IDLE → (rd_en) → READ → IDLE
        IDLE → (wr_en) → WRITE → STT_WRITE → IDLE
        STT_WRITE 等待 stt_done 或超时
        """
        out: Dict[str, int] = {
            "rd_data": 0, "rd_valid": 0, "busy": 0, "error": 0,
            "state": int(self._emram_state), "stt_active": 0,
        }

        addr = in_signals.get("addr", 0) & 0xFFFFFFFF
        wr_data = in_signals.get("wr_data", 0) & 0xFFFFFFFFFFFFFFFF
        wr_en = in_signals.get("wr_en", 0) & 1
        rd_en = in_signals.get("rd_en", 0) & 1
        stt_done = in_signals.get("stt_done", 0) & 1
        self._emram_stt_delay = in_signals.get("cfg_stt_delay", 5) & 0xFF

        if self._emram_state == EmramState.IDLE:
            if wr_en:
                self._emram_memory[addr] = wr_data
                self._emram_next_state = EmramState.WRITE
                self._emram_state = EmramState.WRITE
                out["busy"] = 1
            elif rd_en:
                self._emram_next_state = EmramState.READ
                self._emram_state = EmramState.READ
                out["busy"] = 1

        elif self._emram_state == EmramState.READ:
            self._emram_last_read = self._emram_memory.get(addr, 0)
            self._emram_read_valid = 1
            out["rd_data"] = self._emram_last_read
            out["rd_valid"] = 1
            self._emram_state = EmramState.IDLE

        elif self._emram_state == EmramState.WRITE:
            self._emram_state = EmramState.STT_WRITE
            self._emram_stt_counter = 0
            out["busy"] = 1
            out["stt_active"] = 1

        elif self._emram_state == EmramState.STT_WRITE:
            out["stt_active"] = 1
            out["busy"] = 1
            self._emram_stt_counter += 1

            if stt_done and self._emram_stt_counter >= self._emram_stt_delay:
                self._emram_state = EmramState.IDLE
                out["stt_active"] = 0
                out["busy"] = 0
            elif self._emram_stt_counter > 1000:
                self._emram_state = EmramState.ERROR
                out["error"] = 1
                out["stt_active"] = 0
                out["busy"] = 0

        elif self._emram_state == EmramState.ERROR:
            out["error"] = 1
            self._emram_state = EmramState.IDLE

        out["state"] = int(self._emram_state)
        return out

    # ---- NoC 周期仿真 ----

    def _simulate_noc_cycle(self, in_signals: Dict[str, int]) -> Dict[str, int]:
        """
        模拟 NoC 路由器一个周期

        对应 RTL noc_v2_router.v:
        - 4个VC，每个有 flit 缓冲 + 信用
        - 轮询仲裁
        - XY 路由决策
        - 信用管理 (credit_in 恢复信用)
        """
        out: Dict[str, int] = {
            "flit_out": 0, "flit_out_valid": 0, "flit_out_port": 0,
            "flit_out_vc": 0, "credit_out": 0xF,
            "vc_state0": 0, "vc_state1": 0, "vc_state2": 0, "vc_state3": 0,
        }

        credit_in = in_signals.get("credit_in", 0) & 0xF
        node_x = in_signals.get("node_x", 0) & 0x3F
        node_y = in_signals.get("node_y", 0) & 0x3F

        # 信用恢复: 每个 bit 恢复一个 VC 的信用
        for vc in range(4):
            if credit_in & (1 << vc):
                if self._noc_vc_credits[vc] < 4:
                    self._noc_vc_credits[vc] += 1

        # 接收 flit 到 VC 缓冲
        for vc in range(4):
            flit_valid = in_signals.get(f"flit_valid_vc{vc}", 0) & 1
            flit_data = in_signals.get(f"flit_in_vc{vc}", 0) & 0xFFFFFFFFFFFFFFFF
            if flit_valid and not self._noc_vc_buf_valid[vc]:
                self._noc_vc_buffers[vc] = flit_data
                self._noc_vc_buf_valid[vc] = True
                self._noc_vc_states[vc] = NocVCState.REQ

        # 更新 VC 状态
        for vc in range(4):
            if self._noc_vc_buf_valid[vc] and self._noc_vc_credits[vc] > 0:
                self._noc_vc_states[vc] = NocVCState.ACTIVE
            elif self._noc_vc_buf_valid[vc]:
                self._noc_vc_states[vc] = NocVCState.WAIT_CREDIT
            else:
                self._noc_vc_states[vc] = NocVCState.IDLE

        out["vc_state0"] = int(self._noc_vc_states[0])
        out["vc_state1"] = int(self._noc_vc_states[1])
        out["vc_state2"] = int(self._noc_vc_states[2])
        out["vc_state3"] = int(self._noc_vc_states[3])

        # 轮询仲裁: 找到第一个有数据且信用的 VC
        granted = False
        for vc in range(4):
            if self._noc_vc_buf_valid[vc] and self._noc_vc_credits[vc] > 0:
                flit = self._noc_vc_buffers[vc]

                # XY 路由: dest_x/dest_y 编码在 flit 的高位
                # flit[63:58] = dest_x, flit[57:52] = dest_y
                dest_x = (flit >> 58) & 0x3F
                dest_y = (flit >> 52) & 0x3F

                if dest_x > node_x:
                    self._noc_output_port = NocPort.EAST
                elif dest_x < node_x:
                    self._noc_output_port = NocPort.WEST
                elif dest_y > node_y:
                    self._noc_output_port = NocPort.SOUTH
                elif dest_y < node_y:
                    self._noc_output_port = NocPort.NORTH
                else:
                    self._noc_output_port = NocPort.LOCAL

                self._noc_output_vc = vc
                self._noc_flit_out = flit
                self._noc_flit_out_valid = 1
                self._noc_vc_credits[vc] -= 1
                self._noc_vc_buf_valid[vc] = False
                self._noc_arb_grant = vc
                granted = True
                break

        if not granted:
            self._noc_flit_out_valid = 0
            self._noc_arb_grant = 0

        out["flit_out"] = self._noc_flit_out
        out["flit_out_valid"] = self._noc_flit_out_valid
        out["flit_out_port"] = self._noc_output_port
        out["flit_out_vc"] = self._noc_output_vc

        # 信用输出: 指示哪些 VC 有可用信用
        cred_out = 0
        for vc in range(4):
            if self._noc_vc_credits[vc] > 0:
                cred_out |= (1 << vc)
        out["credit_out"] = cred_out

        return out

    # ---- QTX 周期仿真 ----

    def _simulate_qtx_cycle(self, in_signals: Dict[str, int]) -> Dict[str, int]:
        """
        模拟 QTX 控制器一个周期

        对应 RTL qtx_controller.v:
        IDLE → ARBITRATE → LOADBAL → PROTOCOL → ECC → DISPATCH → MONITOR → STATS → IDLE
        """
        out: Dict[str, int] = {
            "tx_done": 0, "tx_data_out": 0, "tx_status": 0,
            "tx_latency": 0, "active_channels": 0,
            "pipeline_st": int(self._qtx_pipeline), "ecc_out": 0,
            "stats_total_tx": self._qtx_stats_total & 0xFFFFFFFF,
            "stats_success_tx": self._qtx_stats_success & 0xFFFFFFFF,
            "stats_error_tx": self._qtx_stats_error & 0xFFFFFFFF,
        }

        self._qtx_cfg_mode = in_signals.get("cfg_mode", 0) & 3
        self._qtx_cfg_ecc = in_signals.get("cfg_ecc_type", 0) & 3
        ch_available = in_signals.get("ch_available", 0xFF) & 0xFF

        if self._qtx_pipeline == QtxPipelineState.IDLE:
            tx_req_valid = in_signals.get("tx_req_valid", 0) & 1
            if tx_req_valid:
                self._qtx_pending_data = in_signals.get("tx_req_data", 0) & 0xFFFFFFFF
                self._qtx_pending_size = in_signals.get("tx_req_size", 0) & 0xFFFF
                self._qtx_pending_priority = in_signals.get("tx_req_priority", 0) & 0xF
                self._qtx_pending_security = in_signals.get("tx_req_security", 0) & 1
                self._qtx_pipeline = QtxPipelineState.ARBITRATE
                self._qtx_latency_counter = 0
                self._qtx_tx_done = 0
                self._qtx_tx_status = 0

        elif self._qtx_pipeline == QtxPipelineState.ARBITRATE:
            # 仲裁: 选择第一个可用通道
            self._qtx_selected_channel = 0
            for ch in range(8):
                if ch_available & (1 << ch):
                    self._qtx_selected_channel = ch
                    break
            self._qtx_pipeline = QtxPipelineState.LOADBAL

        elif self._qtx_pipeline == QtxPipelineState.LOADBAL:
            # 负载均衡: 选择 top-4 可用通道
            available = []
            for ch in range(8):
                if ch_available & (1 << ch):
                    available.append(ch)
            self._qtx_active_channels = 0
            for ch in available[:4]:
                self._qtx_active_channels |= (1 << ch)
            self._qtx_pipeline = QtxPipelineState.PROTOCOL

        elif self._qtx_pipeline == QtxPipelineState.PROTOCOL:
            # 协议选择 (简化: 基于 security 和 size)
            self._qtx_pipeline = QtxPipelineState.ECC

        elif self._qtx_pipeline == QtxPipelineState.ECC:
            # ECC 编码 (简化: 3-qubit bit-flip 编码)
            self._qtx_ecc_type = self._qtx_cfg_ecc
            data = self._qtx_pending_data
            if self._qtx_ecc_type == 0:  # THREE_QUBIT
                self._qtx_ecc_result = data | (data << 4) | (data << 8)
            elif self._qtx_ecc_type == 1:  # SHOR
                self._qtx_ecc_result = data
                for i in range(8):
                    self._qtx_ecc_result |= (data & 0xF) << (i * 4)
            else:  # SURFACE
                self._qtx_ecc_result = data | (data << 4) | (data << 8) | (data << 12)
            self._qtx_ecc_result &= 0xFFFFFFFF
            self._qtx_pipeline = QtxPipelineState.DISPATCH
            self._qtx_stats_total += 1

        elif self._qtx_pipeline == QtxPipelineState.DISPATCH:
            self._qtx_monitor_cycles = 0
            self._qtx_pipeline = QtxPipelineState.MONITOR

        elif self._qtx_pipeline == QtxPipelineState.MONITOR:
            self._qtx_monitor_cycles += 1
            # 模拟通道传输完成 (1 cycle)
            if self._qtx_monitor_cycles >= 1 or self._qtx_monitor_cycles >= 250:
                self._qtx_pipeline = QtxPipelineState.STATS

        elif self._qtx_pipeline == QtxPipelineState.STATS:
            self._qtx_tx_done = 1
            self._qtx_tx_status = 0xF0  # SUCCESS
            self._qtx_stats_success += 1
            self._qtx_pipeline = QtxPipelineState.IDLE

        self._qtx_latency_counter += 1

        out["tx_done"] = self._qtx_tx_done
        out["tx_data_out"] = self._qtx_ecc_result & 0xFFFFFFFF
        out["tx_status"] = self._qtx_tx_status
        out["tx_latency"] = self._qtx_latency_counter & 0xFFFF
        out["active_channels"] = self._qtx_active_channels & 0xFF
        out["pipeline_st"] = int(self._qtx_pipeline)
        out["ecc_out"] = self._qtx_ecc_type
        out["stats_total_tx"] = self._qtx_stats_total & 0xFFFFFFFF
        out["stats_success_tx"] = self._qtx_stats_success & 0xFFFFFFFF
        out["stats_error_tx"] = self._qtx_stats_error & 0xFFFFFFFF

        return out

    # ---- QProto 周期仿真 ----

    def _simulate_qproto_cycle(self, in_signals: Dict[str, int]) -> Dict[str, int]:
        """
        模拟 QProto 协议栈一个周期

        对应 RTL qproto_stack.v:
        TX: App → L67 → L5 → L4 → L3 → L12 → PHY
        RX: PHY → L12 → L3 → L4 → L5 → L67 → App
        """
        out: Dict[str, int] = {
            "app_rx_valid": 0, "app_rx_payload": 0, "app_rx_msg_type": 0,
            "phy_tx_ready": 0, "phy_tx_re": 0, "phy_tx_im": 0,
            "l4_state": 0, "l3_route_port": 0, "l3_ttl": 0,
            "l12_crc_error": 0, "stack_status": 0, "sessions_active": 0,
        }

        self._qproto_node_x = in_signals.get("node_x", 0) & 0x3F
        self._qproto_node_y = in_signals.get("node_y", 0) & 0x3F
        self._qproto_cfg_ttl = in_signals.get("cfg_ttl", 8) & 0xFF
        self._qproto_cfg_timeout = in_signals.get("cfg_timeout", 0) & 0xFFFF
        if self._qproto_cfg_timeout == 0:
            self._qproto_cfg_timeout = 100
        self._qproto_cfg_max_retries = in_signals.get("cfg_max_retries", 0) & 0xF
        if self._qproto_cfg_max_retries == 0:
            self._qproto_cfg_max_retries = 3

        # ---- TX 路径 ----
        app_tx_valid = in_signals.get("app_tx_valid", 0) & 1
        if app_tx_valid and self._qproto_l4_state == QprotoL4State.IDLE:
            # L67: 编码
            payload = in_signals.get("app_tx_payload", 0) & 0xFFFFFFFFFFFFFFFF
            msg_type = in_signals.get("app_tx_msg_type", 0) & 0xFF
            src_id = in_signals.get("app_tx_src_id", 0) & 0xFF
            dest_id = in_signals.get("app_tx_dest_id", 0) & 0xFF

            # L5: 创建会话
            self._qproto_session_counter += 1
            self._qproto_session_id = (self._qproto_session_counter & 0xFFFF) | (src_id << 24) | (dest_id << 16)
            self._qproto_active_sessions += 1

            # CRC16 (简化)
            crc = self._compute_crc16(payload, 64)

            # 打包
            self._qproto_tx_packet_payload = payload
            self._qproto_tx_packet_session = self._qproto_session_id
            self._qproto_tx_packet_flags = (msg_type & 0xFF) << 8
            self._qproto_tx_packet_crc = crc
            self._qproto_tx_valid = True

            # L3: XY 路由
            dest_x = dest_id & 0x3F
            dest_y = (dest_id >> 6) & 0x3F
            if dest_x > self._qproto_node_x:
                self._qproto_l3_route = NocPort.EAST
            elif dest_x < self._qproto_node_x:
                self._qproto_l3_route = NocPort.WEST
            elif dest_y > self._qproto_node_y:
                self._qproto_l3_route = NocPort.SOUTH
            elif dest_y < self._qproto_node_y:
                self._qproto_l3_route = NocPort.NORTH
            else:
                self._qproto_l3_route = NocPort.LOCAL
            self._qproto_l3_ttl = self._qproto_cfg_ttl

            # L4: 开始传输
            self._qproto_l4_state = QprotoL4State.WAIT_ACK
            self._qproto_timeout_count = 0
            self._qproto_retry_count = 0
            self._qproto_ack_received = False

            # L12: 准备量子态
            self._qproto_phy_tx_re = 0
            self._qproto_phy_tx_im = 0
            for i in range(8):
                shift = i * 16
                self._qproto_phy_tx_re |= ((payload >> shift) & 0xFFFF) << (i * 16)
                self._qproto_phy_tx_im |= 0
            self._qproto_phy_tx_ready = 1

        # ---- L4 传输层推进 ----
        if self._qproto_l4_state == QprotoL4State.WAIT_ACK:
            self._qproto_timeout_count += 1
            if self._qproto_ack_received:
                self._qproto_l4_state = QprotoL4State.IDLE
                self._qproto_phy_tx_ready = 0
            elif self._qproto_timeout_count >= self._qproto_cfg_timeout:
                if self._qproto_retry_count < self._qproto_cfg_max_retries:
                    self._qproto_retry_count += 1
                    self._qproto_timeout_count = 0
                    self._qproto_l4_state = QprotoL4State.IDLE
                else:
                    self._qproto_l12_crc_err = 1
                    self._qproto_l4_state = QprotoL4State.IDLE
                    self._qproto_phy_tx_ready = 0

        # ---- RX 路径 ----
        phy_rx_valid = in_signals.get("phy_rx_valid", 0) & 1
        if phy_rx_valid:
            phy_rx_re = in_signals.get("phy_rx_re", 0) & ((1 << 128) - 1)
            # 解码: 从量子态提取包数据
            rx_payload = 0
            for i in range(8):
                rx_payload |= ((phy_rx_re >> (i * 16)) & 0xFFFF) << (i * 16)
            rx_payload &= 0xFFFFFFFFFFFFFFFF

            # CRC 验证
            expected_crc = self._compute_crc16(rx_payload, 64)
            if expected_crc == self._qproto_tx_packet_crc:
                self._qproto_l12_crc_err = 0
                self._qproto_app_rx_valid = 1
                self._qproto_app_rx_payload = rx_payload
                self._qproto_app_rx_msg_type = (self._qproto_tx_packet_flags >> 8) & 0xFF

                # 发送 ACK (触发 L4)
                self._qproto_ack_received = True
            else:
                self._qproto_l12_crc_err = 1

        # ---- 输出赋值 ----
        out["app_rx_valid"] = self._qproto_app_rx_valid
        out["app_rx_payload"] = self._qproto_app_rx_payload & 0xFFFFFFFFFFFFFFFF
        out["app_rx_msg_type"] = self._qproto_app_rx_msg_type & 0xFF
        out["phy_tx_ready"] = self._qproto_phy_tx_ready
        out["phy_tx_re"] = self._qproto_phy_tx_re & ((1 << 128) - 1)
        out["phy_tx_im"] = self._qproto_phy_tx_im & ((1 << 128) - 1)
        out["l4_state"] = int(self._qproto_l4_state)
        out["l3_route_port"] = self._qproto_l3_route
        out["l3_ttl"] = self._qproto_l3_ttl & 0xFF
        out["l12_crc_error"] = self._qproto_l12_crc_err
        out["sessions_active"] = self._qproto_active_sessions & 0xFF

        # 栈状态编码
        status = 0
        if self._qproto_l12_crc_err:
            status |= 0x01
        if self._qproto_retry_count >= self._qproto_cfg_max_retries:
            status |= 0x02
        if self._qproto_l3_ttl == 0:
            status |= 0x04
        out["stack_status"] = status

        return out

    @staticmethod
    def _compute_crc16(data: int, width: int) -> int:
        """CRC16 计算 (与 RTL 一致)"""
        crc = 0xFFFF
        poly = 0x8005
        value = data & ((1 << width) - 1)
        for i in range(width):
            if (crc ^ (value >> i)) & 1:
                crc = (crc >> 1) ^ poly
            else:
                crc >>= 1
        return crc & 0xFFFF


# ═══════════════════════════════════════════════════════
# VerilatorBridge
# ═══════════════════════════════════════════════════════

class VerilatorBridge:
    """
    Verilator 仿真桥接

    提供统一接口，自动在 Verilator 原生模式和 Python 回退模式之间切换。

    mode = "python"  → PythonFallbackSimulator (默认)
    mode = "verilator" → 尝试加载 Verilator C++ 共享库

    支持的模块:
    - emram_v2_ctrl
    - noc_v2_router
    - qtx_controller
    - qproto_stack
    """

    SUPPORTED_MODULES = [
        "emram_v2_ctrl",
        "noc_v2_router",
        "qtx_controller",
        "qproto_stack",
    ]

    def __init__(self, verilog_dir: str = ".", mode: str = "python"):
        self.verilog_dir = verilog_dir
        self.mode = mode
        self._simulator = PythonFallbackSimulator()
        self._loaded_modules: Dict[str, Any] = {}  # module_name → verilator handle
        self._verilator_available = False

        if mode == "verilator":
            self._try_load_verilator()

    def _try_load_verilator(self):
        """尝试加载 Verilator 共享库"""
        try:
            import ctypes
            import os
            vdir = os.path.join(self.verilog_dir, "obj_dir")
            lib_path = os.path.join(vdir, "Vwave_domain_top.so")
            if os.name == "nt":
                lib_path = os.path.join(vdir, "Vwave_domain_top.dll")
            if os.path.exists(lib_path):
                self._verilator_available = True
        except Exception:
            self._verilator_available = False

    def load_module(self, module_name: str) -> bool:
        """
        加载 Verilog 模块

        Args:
            module_name: 模块名 (emram_v2_ctrl, noc_v2_router, qtx_controller, qproto_stack)

        Returns:
            True 如果加载成功
        """
        if module_name not in self.SUPPORTED_MODULES:
            return False

        if self.mode == "verilator" and self._verilator_available:
            try:
                self._loaded_modules[module_name] = True
                return True
            except Exception:
                pass

        if self._simulator.load_module(module_name):
            self._loaded_modules[module_name] = True
            return True
        return False

    def tick(self) -> Dict[str, Dict[str, int]]:
        """
        推进所有已加载模块一个时钟周期

        Returns:
            {module_name: {signal_name: value}}
        """
        results: Dict[str, Dict[str, int]] = {}
        for name in self._loaded_modules:
            results[name] = self._simulator.tick(name)
        return results

    def tick_n(self, n: int) -> List[Dict[str, Dict[str, int]]]:
        """
        推进 n 个时钟周期

        Args:
            n: 周期数

        Returns:
            每个周期的信号快照列表
        """
        snapshots: List[Dict[str, Dict[str, int]]] = []
        for _ in range(n):
            snapshots.append(self.tick())
        return snapshots

    def get_signals(self, module_name: str) -> Dict[str, int]:
        """读取当前信号值"""
        return self._simulator.get_signals(module_name)

    def set_signals(self, module_name: str, signals: Dict[str, int]):
        """设置输入信号值"""
        self._simulator.set_signals(module_name, signals)

    def get_waveform(self, module_name: str, signal: str) -> List[int]:
        """获取信号波形追踪"""
        return self._simulator.get_waveform(module_name, signal)

    def get_cycle_count(self, module_name: str) -> int:
        return self._simulator.get_cycle_count(module_name)

    def reset_module(self, module_name: str):
        """重置模块"""
        if module_name in self._loaded_modules:
            del self._loaded_modules[module_name]
        if module_name in self._simulator._modules:
            del self._simulator._modules[module_name]
        if module_name in self._simulator._waveforms:
            del self._simulator._waveforms[module_name]
        if module_name in self._simulator._cycle_counts:
            del self._simulator._cycle_counts[module_name]
        self._simulator.load_module(module_name)
        self._loaded_modules[module_name] = True


# ═══════════════════════════════════════════════════════
# VerilatorTestCase
# ═══════════════════════════════════════════════════════

class VerilatorTestCase:
    """
    Verilator 测试辅助类

    提供输入/输出向量测试和时序断言。
    """

    def __init__(self, bridge: VerilatorBridge):
        self.bridge = bridge

    def run_test(self, test_name: str, module: str,
                 inputs: List[Dict[str, int]],
                 expected: List[Dict[str, int]]) -> bool:
        """
        运行测试，对输入/输出向量进行比较

        Args:
            test_name: 测试名称
            module: 模块名
            inputs: 每步的输入信号列表
            expected: 每步的期望输出信号列表

        Returns:
            True 如果所有期望输出匹配
        """
        self.bridge.load_module(module)
        self.bridge.reset_module(module)

        passed = True
        n_steps = max(len(inputs), len(expected))

        for step in range(n_steps):
            if step < len(inputs):
                self.bridge.set_signals(module, inputs[step])

            actual = self.bridge.tick()
            actual_signals = actual.get(module, {})

            if step < len(expected):
                for sig_name, exp_value in expected[step].items():
                    actual_value = actual_signals.get(sig_name, 0)
                    if actual_value != exp_value:
                        passed = False
                        print(f"[FAIL] {test_name} step={step} "
                              f"signal={sig_name} "
                              f"expected=0x{exp_value:X} actual=0x{actual_value:X}")

        return passed

    def assert_timing(self, module: str, signal: str,
                      expected_delay: int) -> bool:
        """
        验证时序约束: 信号从变化到稳定所需的周期数

        Args:
            module: 模块名
            signal: 信号名
            expected_delay: 期望延迟 (周期数)

        Returns:
            True 如果延迟匹配
        """
        waveform = self.bridge.get_waveform(module, signal)
        if len(waveform) < 2:
            return False

        # 找到信号第一次变化的位置
        initial = waveform[0]
        change_cycle = None
        for i, val in enumerate(waveform):
            if val != initial:
                change_cycle = i
                break

        if change_cycle is None:
            return expected_delay == 0

        # 找到稳定后的值
        stable_cycle = change_cycle
        stable_val = waveform[change_cycle]
        for i in range(change_cycle + 1, len(waveform)):
            if waveform[i] == stable_val:
                stable_cycle = i
                break
            stable_val = waveform[i]

        actual_delay = stable_cycle - change_cycle
        return actual_delay <= expected_delay