"""
RTL 硬件周期精确仿真桥接层

职责:
1. RTLPortSimulator - 端口时序模拟器，模拟时钟周期精确的硬件行为
2. RTLBusBridge - RTL总线与Python数据结构的桥接
3. 提供与Verilog RTL模块完全一致的接口和行为

架构:
    Python WaveComm ──→ RTLBusBridge ──→ RTLPortSimulator
                           ↓                      ↓
                    Python数据结构          周期精确状态机
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
import enum


class ClockPhase(enum.Enum):
    """时钟相位"""
    RISING = "rising"    # 上升沿
    FALLING = "falling"  # 下降沿


@dataclass
class Signal:
    """RTL信号定义"""
    name: str
    width: int                    # 位宽
    direction: str = "input"      # input/output/inout
    value: int = 0               # 当前值
    is_signed: bool = False
    
    @property
    def max_value(self) -> int:
        return (1 << self.width) - 1
    
    def set(self, value: int):
        if self.is_signed and value < 0:
            self.value = value & ((1 << self.width) - 1)
        else:
            self.value = value & self.max_value
    
    def get(self) -> int:
        if self.is_signed and self.value & (1 << (self.width - 1)):
            return self.value - (1 << self.width)
        return self.value


@dataclass
class Register:
    """RTL寄存器 (时序逻辑)"""
    name: str
    width: int
    reset_value: int = 0
    value: int = 0
    next_value: int = 0
    is_signed: bool = False
    
    def set_next(self, value: int):
        if self.is_signed and value < 0:
            self.next_value = value & ((1 << self.width) - 1)
        else:
            self.next_value = value & ((1 << self.width) - 1)
    
    def commit(self):
        """在时钟上升沿提交"""
        self.value = self.next_value
    
    def get(self) -> int:
        if self.is_signed and self.value & (1 << (self.width - 1)):
            return self.value - (1 << self.width)
        return self.value


@dataclass
class Wire:
    """RTL连线 (组合逻辑)"""
    name: str
    width: int
    value: int = 0
    is_signed: bool = False
    drivers: List[Callable[[], int]] = field(default_factory=list)
    
    def update(self):
        """更新连线值 (组合逻辑评估)"""
        for driver in self.drivers:
            self.value = driver() & ((1 << self.width) - 1)
    
    def get(self) -> int:
        if self.is_signed and self.value & (1 << (self.width - 1)):
            return self.value - (1 << self.width)
        return self.value


class RTLPortSimulator:
    """
    RTL端口时序模拟器
    
    模拟时钟周期精确的硬件行为:
    - 组合逻辑: 输入变化 → 立即计算输出
    - 时序逻辑: 时钟上升沿 → 寄存器更新
    
    使用方法:
    1. 定义端口 (input/output signals)
    2. 定义寄存器 (registers)
    3. 定义组合逻辑 (combinational logic)
    4. 定义时序逻辑 (sequential logic)
    5. 调用 tick() 推进时钟
    """
    
    def __init__(self, name: str, clk_freq_hz: float = 1e9):
        self.name = name
        self.clk_freq = clk_freq_hz
        self.clk_period = 1.0 / clk_freq_hz
        self.clk = False                # 当前时钟值
        self.cycle_count = 0            # 时钟周期计数
        self.sim_time = 0.0             # 仿真时间
        
        self.signals: Dict[str, Signal] = {}
        self.registers: Dict[str, Register] = {}
        self.wires: Dict[str, Wire] = {}
        
        self._combinational_logic: List[Callable] = []
        self._sequential_logic: List[Callable] = []
        
        self._reset_asserted = False
    
    def add_input(self, name: str, width: int, is_signed: bool = False) -> Signal:
        """添加输入端口"""
        sig = Signal(name=name, width=width, direction="input", is_signed=is_signed)
        self.signals[name] = sig
        return sig
    
    def add_output(self, name: str, width: int, is_signed: bool = False) -> Signal:
        """添加输出端口"""
        sig = Signal(name=name, width=width, direction="output", is_signed=is_signed)
        self.signals[name] = sig
        return sig
    
    def add_reg(self, name: str, width: int, reset_value: int = 0, is_signed: bool = False) -> Register:
        """添加寄存器"""
        reg = Register(name=name, width=width, reset_value=reset_value, is_signed=is_signed)
        reg.value = reset_value
        reg.next_value = reset_value
        self.registers[name] = reg
        return reg
    
    def add_wire(self, name: str, width: int, is_signed: bool = False) -> Wire:
        """添加连线"""
        wire = Wire(name=name, width=width, is_signed=is_signed)
        self.wires[name] = wire
        return wire
    
    def add_combinational(self, logic: Callable):
        """添加组合逻辑"""
        self._combinational_logic.append(logic)
    
    def add_sequential(self, logic: Callable):
        """添加时序逻辑 (时钟上升沿触发)"""
        self._sequential_logic.append(logic)
    
    def set_input(self, name: str, value: int):
        """设置输入端口值"""
        if name in self.signals:
            self.signals[name].set(value)
    
    def get_output(self, name: str) -> int:
        """获取输出端口值"""
        if name in self.signals:
            return self.signals[name].get()
        return 0
    
    def get_reg(self, name: str) -> int:
        """获取寄存器值"""
        if name in self.registers:
            return self.registers[name].get()
        return 0
    
    def tick(self):
        """
        推进一个时钟周期
        
        顺序:
        1. 时钟上升沿
        2. 评估组合逻辑
        3. 更新时序逻辑 (寄存器)
        4. 时钟下降沿
        """
        # 上升沿
        self.clk = True
        
        # 评估组合逻辑
        for logic in self._combinational_logic:
            logic()
        
        # 更新时序逻辑 (寄存器提交)
        for logic in self._sequential_logic:
            logic()
        for reg in self.registers.values():
            reg.commit()
        
        self.cycle_count += 1
        self.sim_time += self.clk_period
        
        # 下降沿
        self.clk = False
    
    def reset(self):
        """复位所有寄存器"""
        self._reset_asserted = True
        for reg in self.registers.values():
            reg.value = reg.reset_value
            reg.next_value = reg.reset_value
        self.cycle_count = 0
        self.sim_time = 0.0
        self.clk = False
        self._reset_asserted = False


class RTLBusBridge:
    """
    RTL总线与Python数据结构的桥接
    
    功能:
    1. Python dict/list ↔ RTL 总线信号
    2. 大端/小端字节序转换
    3. 打包/解包多字段数据
    
    总线格式参考:
    - qproto_stack: 128-bit packet [payload(64) | session_id(32) | flags(16) | crc(16)]
    - qtx_controller: 32-bit data + 16-bit size + 4-bit priority
    """
    
    @staticmethod
    def pack_packet(payload: int = 0, session_id: int = 0, 
                    flags: int = 0, crc: int = 0) -> int:
        """
        打包128-bit协议包
        
        [127:64]  payload (64-bit)
        [63:32]   session_id (32-bit)
        [31:16]   flags (16-bit)
        [15:0]    crc (16-bit)
        """
        packet = 0
        packet |= (payload & ((1 << 64) - 1)) << 64
        packet |= (session_id & ((1 << 32) - 1)) << 32
        packet |= (flags & ((1 << 16) - 1)) << 16
        packet |= (crc & ((1 << 16) - 1))
        return packet
    
    @staticmethod
    def unpack_packet(packet: int) -> Dict[str, int]:
        """解包128-bit协议包"""
        return {
            'payload': (packet >> 64) & ((1 << 64) - 1),
            'session_id': (packet >> 32) & ((1 << 32) - 1),
            'flags': (packet >> 16) & ((1 << 16) - 1),
            'crc': packet & ((1 << 16) - 1),
        }
    
    @staticmethod
    def pack_tx_request(data: int = 0, size: int = 0, 
                        priority: int = 0, security: bool = False) -> Dict[str, int]:
        """
        打包TX请求
        
        tx_req_data: 32-bit
        tx_req_size: 16-bit
        tx_req_priority: 4-bit
        tx_req_security: 1-bit
        """
        return {
            'data': data & ((1 << 32) - 1),
            'size': size & ((1 << 16) - 1),
            'priority': priority & 0xF,
            'security': 1 if security else 0,
        }
    
    @staticmethod
    def pack_quantum_state(re_parts: List[int], im_parts: List[int]) -> Dict[str, List[int]]:
        """
        打包量子态 (8维复数)
        
        每维: 16-bit signed
        """
        assert len(re_parts) == 8 and len(im_parts) == 8
        return {
            're': [v & 0xFFFF for v in re_parts],
            'im': [v & 0xFFFF for v in im_parts],
        }
    
    @staticmethod
    def compute_crc16(data: int, width: int = 64) -> int:
        """CRC16计算 (简化版)"""
        crc = 0xFFFF
        poly = 0x8005
        value = data & ((1 << width) - 1)
        for i in range(width):
            if (crc ^ (value >> i)) & 1:
                crc = (crc >> 1) ^ poly
            else:
                crc >>= 1
        return crc & 0xFFFF
    
    @staticmethod
    def wave_to_bus_data(wave_data) -> int:
        """将ComplexWaveTensor转换为总线数据 (取前32-bit)"""
        import torch
        if hasattr(wave_data, 'to_complex'):
            complex_data = wave_data.to_complex()
        elif isinstance(complex_data, torch.Tensor):
            complex_data = wave_data
        
        # 取实部的振幅和作为32-bit数据
        real_part = complex_data.real
        if real_part.numel() > 0:
            # 量化到32-bit
            amp_sum = real_part.abs().sum().item()
            return int(amp_sum * 1e6) & 0xFFFFFFFF
        return 0
