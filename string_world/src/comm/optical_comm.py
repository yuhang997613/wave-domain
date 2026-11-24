"""
弦理论模拟世界 - 通信模块

本模块实现光脉冲通信协议:
- LightPulse: 光脉冲生成与调制
- VacuumChannel: 真空通信通道
- QuantumModulation: 量子调制解调
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any, Union
import numpy as np
from numpy.typing import NDArray
import asyncio
from enum import Enum


class ModulationScheme(Enum):
    """调制方案"""
    OOK = 'on_off_keying'
    BPSK = 'binary_phase_shift_keying'
    QPSK = 'quadrature_phase_shift_keying'
    QAM = 'quadrature_amplitude_modulation'
    QUANTUM_POLARIZATION = 'quantum_polarization'
    QUANTUM_PHASE = 'quantum_phase'


@dataclass
class LightPulse:
    """
    光脉冲类 - 表示单个光脉冲
    
    属性:
        wavelength: 波长 (m)
        duration: 脉冲持续时间 (s)
        amplitude: 振幅
        phase: 相位
        polarization: 偏振态
    
    方法:
        generate(): 生成脉冲波形
        modulate(): 调制
        detect(): 检测
    """
    
    wavelength: float = 1550e-9  # 1550 nm
    duration: float = 1e-15  # 1 fs
    amplitude: float = 1.0
    phase: float = 0.0
    polarization: str = 'linear'  # linear, circular
    timestamp: float = field(default_factory=lambda: 0.0)
    
    def __post_init__(self):
        """初始化后处理"""
        self.frequency = 3e8 / self.wavelength  # c/λ
        self.angular_frequency = 2 * np.pi * self.frequency
    
    @classmethod
    def gaussian_pulse(cls,
                      center_time: float = 0.0,
                      fwhm: float = 1e-15,
                      **kwargs) -> 'LightPulse':
        """
        创建高斯脉冲
        
        参数:
            center_time: 脉冲中心时间
            fwhm: 半高全宽
            **kwargs: 其他参数
        
        返回:
            LightPulse 对象
        """
        pulse = cls(**kwargs)
        pulse._gaussian_params = {
            'center_time': center_time,
            'fwhm': fwhm
        }
        return pulse
    
    @classmethod
    def sech_pulse(cls,
                  center_time: float = 0.0,
                  fwhm: float = 1e-15,
                  **kwargs) -> 'LightPulse':
        """
        创建双曲正割脉冲
        
        参数:
            center_time: 脉冲中心时间
            fwhm: 半高全宽
            **kwargs: 其他参数
        
        返回:
            LightPulse 对象
        """
        pulse = cls(**kwargs)
        pulse._sech_params = {
            'center_time': center_time,
            'fwhm': fwhm
        }
        return pulse
    
    def generate(self,
                time_array: Optional[NDArray] = None,
                n_points: int = 1000) -> Tuple[NDArray, NDArray]:
        """
        生成脉冲波形
        
        参数:
            time_array: 时间数组 (可选)
            n_points: 点数
        
        返回:
            (time_array, electric_field)
        """
        if time_array is None:
            # 自动创建时间数组
            time_span = 5 * self.duration
            time_array = np.linspace(-time_span/2, time_span/2, n_points)
        
        # 根据脉冲类型生成波形
        if hasattr(self, '_gaussian_params'):
            params = self._gaussian_params
            center = params['center_time']
            fwhm = params['fwhm']
            sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
            
            # 高斯包络
            envelope = np.exp(-(time_array - center)**2 / (2 * sigma**2))
        
        elif hasattr(self, '_sech_params'):
            params = self._sech_params
            center = params['center_time']
            fwhm = params['fwhm']
            tau = fwhm / 1.76
            
            # 双曲正割包络
            envelope = 1 / np.cosh((time_array - center) / tau)
        
        else:
            # 默认矩形脉冲
            envelope = np.ones_like(time_array)
            envelope[np.abs(time_array) > self.duration/2] = 0
        
        # 载波
        carrier = np.exp(1j * (self.angular_frequency * time_array + self.phase))
        
        # 电场
        electric_field = self.amplitude * envelope * carrier
        
        return time_array, electric_field
    
    def modulate(self,
                data: Union[int, float, complex],
                scheme: ModulationScheme) -> 'LightPulse':
        """
        调制脉冲
        
        参数:
            data: 数据
            scheme: 调制方案
        
        返回:
            调制后的脉冲
        """
        if scheme == ModulationScheme.OOK:
            # 开关键控
            self.amplitude = data if data == 1 else 0
        
        elif scheme == ModulationScheme.BPSK:
            # 二进制相移键控
            self.phase = 0 if data == 0 else np.pi
        
        elif scheme == ModulationScheme.QPSK:
            # 四相相移键控
            phase_map = {0: 0, 1: np.pi/2, 2: np.pi, 3: 3*np.pi/2}
            self.phase = phase_map.get(data, 0)
        
        elif scheme == ModulationScheme.QUANTUM_POLARIZATION:
            # 量子偏振编码
            # |H⟩ = 0, |V⟩ = 1, |+⟩ = 2, |-⟩ = 3
            polarization_map = {
                0: 'horizontal',
                1: 'vertical',
                2: 'diagonal_plus',
                3: 'diagonal_minus'
            }
            self.polarization = polarization_map.get(data, 'linear')
        
        return self
    
    def detect(self,
              time_array: NDArray,
              electric_field: NDArray,
              detection_type: str = 'intensity') -> Union[float, complex]:
        """
        检测脉冲
        
        参数:
            time_array: 时间数组
            electric_field: 电场
            detection_type: 检测类型 ('intensity', 'phase', 'polarization')
        
        返回:
            检测结果
        """
        if detection_type == 'intensity':
            # 强度检测
            intensity = np.trapz(np.abs(electric_field)**2, time_array)
            return intensity
        
        elif detection_type == 'phase':
            # 相位检测 (简化)
            # 使用参考光混频
            reference = np.exp(-1j * self.angular_frequency * time_array)
            mixed = electric_field * reference
            phase = np.angle(np.trapz(mixed, time_array))
            return phase
        
        elif detection_type == 'polarization':
            # 偏振检测 (简化)
            return self.polarization
        
        else:
            raise ValueError(f"未知检测类型：{detection_type}")
    
    def add_noise(self,
                 snr_db: float = 20.0,
                 noise_type: str = 'gaussian') -> 'LightPulse':
        """
        添加噪声
        
        参数:
            snr_db: 信噪比 (dB)
            noise_type: 噪声类型
        
        返回:
            含噪声的脉冲
        """
        time_array, electric_field = self.generate()
        
        # 计算信号功率
        signal_power = np.mean(np.abs(electric_field)**2)
        
        # 计算噪声功率
        snr_linear = 10**(snr_db / 10)
        noise_power = signal_power / snr_linear
        
        # 生成噪声
        if noise_type == 'gaussian':
            noise_real = np.random.normal(0, np.sqrt(noise_power/2), len(time_array))
            noise_imag = np.random.normal(0, np.sqrt(noise_power/2), len(time_array))
            noise = noise_real + 1j * noise_imag
        else:
            raise ValueError(f"未知噪声类型：{noise_type}")
        
        # 添加噪声
        noisy_field = electric_field + noise
        
        # 更新脉冲
        self._noisy_field = noisy_field
        self._time_array = time_array
        
        return self
    
    def get_photon_number(self, energy: Optional[float] = None) -> float:
        """
        计算光子数
        
        参数:
            energy: 脉冲能量 (可选)
        
        返回:
            光子数
        """
        if energy is None:
            # 从电场计算能量
            if hasattr(self, '_noisy_field'):
                electric_field = self._noisy_field
                time_array = self._time_array
            else:
                time_array, electric_field = self.generate()
            
            # 能量正比于 |E|²的积分
            energy = np.trapz(np.abs(electric_field)**2, time_array)
        
        # 单个光子能量 E = ℏω
        hbar = 1.054571817e-34
        photon_energy = hbar * self.angular_frequency
        
        n_photons = energy / photon_energy
        
        return n_photons
    
    def __repr__(self) -> str:
        return (f"LightPulse(λ={self.wavelength*1e9:.1f}nm, "
                f"τ={self.duration*1e15:.2f}fs, φ={self.phase:.2f})")


@dataclass
class PulseSequence:
    """
    脉冲序列类 - 表示一串脉冲
    
    属性:
        pulses: 脉冲列表
        timing: 时间序列
        carrier_freq: 载波频率
    
    方法:
        modulate(): 调制
        demodulate(): 解调
        add_noise(): 添加噪声
    """
    
    pulses: List[LightPulse] = field(default_factory=list)
    timing: Optional[NDArray] = None
    carrier_freq: Optional[float] = None
    
    def __post_init__(self):
        """初始化后处理"""
        if self.pulses and self.carrier_freq is None:
            self.carrier_freq = self.pulses[0].frequency if self.pulses else None
    
    @classmethod
    def create_train(cls,
                    n_pulses: int,
                    repetition_rate: float = 10e9,
                    **pulse_kwargs) -> 'PulseSequence':
        """
        创建脉冲序列
        
        参数:
            n_pulses: 脉冲数
            repetition_rate: 重复频率
            pulse_kwargs: 脉冲参数
        
        返回:
            PulseSequence 对象
        """
        pulses = []
        timing = []
        
        period = 1 / repetition_rate
        
        for i in range(n_pulses):
            pulse = LightPulse(**pulse_kwargs)
            pulses.append(pulse)
            timing.append(i * period)
        
        return cls(
            pulses=pulses,
            timing=np.array(timing),
            carrier_freq=pulses[0].frequency if pulses else None
        )
    
    def modulate(self,
                data: Union[bytes, List[int]],
                scheme: ModulationScheme) -> 'PulseSequence':
        """
        调制脉冲序列
        
        参数:
            data: 数据
            scheme: 调制方案
        
        返回:
            调制后的脉冲序列
        """
        if isinstance(data, bytes):
            # 转换为比特流
            bits = []
            for byte in data:
                for i in range(8):
                    bits.append((byte >> i) & 1)
            data = bits
        
        # 调制每个脉冲
        for i, (pulse, datum) in enumerate(zip(self.pulses, data)):
            if scheme in [ModulationScheme.QPSK, ModulationScheme.QAM]:
                # 多比特调制
                bits_per_symbol = 2 if scheme == ModulationScheme.QPSK else 4
                symbol = sum(datum[i*bits_per_symbol:(i+1)*bits_per_symbol])
                pulse.modulate(symbol, scheme)
            else:
                pulse.modulate(datum, scheme)
        
        return self
    
    def generate_waveform(self,
                         sampling_rate: float = 1e15,
                         duration: Optional[float] = None) -> Tuple[NDArray, NDArray]:
        """
        生成完整波形
        
        参数:
            sampling_rate: 采样率
            duration: 总时长
        
        返回:
            (time_array, waveform)
        """
        if duration is None:
            if self.timing is not None and len(self.timing) > 0:
                duration = self.timing[-1] + 10 * self.pulses[0].duration
            else:
                duration = len(self.pulses) * 1e-12
        
        time_array = np.arange(0, duration, 1/sampling_rate)
        waveform = np.zeros(len(time_array), dtype=complex)
        
        # 叠加所有脉冲
        for i, pulse in enumerate(self.pulses):
            if self.timing is not None and i < len(self.timing):
                t_offset = self.timing[i]
            else:
                t_offset = i * 1e-12
            
            # 生成单个脉冲
            _, pulse_field = pulse.generate()
            
            # 这里简化处理，实际应该进行时间对齐
            # 由于脉冲很短，近似为δ函数
            if i < len(time_array):
                waveform[i] += pulse.amplitude * np.exp(1j * pulse.phase)
        
        return time_array, waveform
    
    def __repr__(self) -> str:
        return f"PulseSequence(n={len(self.pulses)}, f={self.carrier_freq/1e9:.1f}GHz)"


@dataclass
class VacuumChannel:
    """
    真空通信通道
    
    属性:
        length: 通道长度 (m)
        loss_coefficient: 损耗系数 (dB/m)
        noise_level: 噪声水平
    
    方法:
        transmit(): 传输
        receive(): 接收
        estimate_channel(): 估计通道特性
    """
    
    length: float = 1.0
    loss_coefficient: float = 0.2e-3  # dB/m (真空极低损耗)
    noise_level: float = -100  # dBm
    
    def transmit(self,
                pulse_sequence: PulseSequence,
                input_power: Optional[float] = None) -> PulseSequence:
        """
        传输脉冲序列
        
        参数:
            pulse_sequence: 输入脉冲序列
            input_power: 输入功率 (dBm)
        
        返回:
            输出脉冲序列
        """
        # 计算损耗
        total_loss = self.loss_coefficient * self.length
        
        # 衰减脉冲振幅
        attenuation = 10**(-total_loss / 20)  # 转换为线性
        
        for pulse in pulse_sequence.pulses:
            pulse.amplitude *= attenuation
        
        # 添加传输延迟
        delay = self.length / 3e8  # 光速
        
        if pulse_sequence.timing is not None:
            pulse_sequence.timing += delay
        
        return pulse_sequence
    
    def receive(self,
               pulse_sequence: PulseSequence,
               detection_efficiency: float = 0.9) -> PulseSequence:
        """
        接收脉冲序列
        
        参数:
            pulse_sequence: 输入脉冲序列
            detection_efficiency: 探测效率
        
        返回:
            探测到的脉冲序列
        """
        # 探测效率导致的损耗
        for pulse in pulse_sequence.pulses:
            pulse.amplitude *= np.sqrt(detection_efficiency)
        
        # 添加探测器噪声
        for pulse in pulse_sequence.pulses:
            pulse.add_noise(snr_db=30)
        
        return pulse_sequence
    
    def estimate_channel(self,
                        test_pulses: PulseSequence) -> Dict[str, float]:
        """
        估计通道特性
        
        参数:
            test_pulses: 测试脉冲
        
        返回:
            通道特性字典
        """
        # 传输测试脉冲
        received = self.transmit(test_pulses)
        received = self.receive(received)
        
        # 比较输入输出
        input_amplitudes = [p.amplitude for p in test_pulses.pulses]
        output_amplitudes = [p.amplitude for p in received.pulses]
        
        # 计算损耗
        if input_amplitudes and output_amplitudes:
            avg_input = np.mean(input_amplitudes)
            avg_output = np.mean(output_amplitudes)
            measured_loss = -20 * np.log10(avg_output / avg_input) if avg_input > 0 else 0
        else:
            measured_loss = 0
        
        return {
            'length': self.length,
            'loss_coefficient': self.loss_coefficient,
            'total_loss': measured_loss,
            'delay': self.length / 3e8,
            'noise_level': self.noise_level
        }
    
    def get_capacity(self,
                    bandwidth: float,
                    snr_db: float) -> float:
        """
        计算信道容量 (Shannon 公式)
        
        参数:
            bandwidth: 带宽 (Hz)
            snr_db: 信噪比 (dB)
        
        返回:
            信道容量 (bps)
        """
        snr_linear = 10**(snr_db / 10)
        capacity = bandwidth * np.log2(1 + snr_linear)
        return capacity
    
    def __repr__(self) -> str:
        return f"VacuumChannel(L={self.length:.1f}m, loss={self.loss_coefficient*1e3:.2f}dB/km)"


@dataclass
class QuantumModulation:
    """
    量子调制解调器
    
    属性:
        modulation_scheme: 调制方案
        coding_rate: 编码率
    
    方法:
        encode(): 编码
        decode(): 解码
        error_correct(): 纠错
    """
    
    modulation_scheme: ModulationScheme = ModulationScheme.QUANTUM_POLARIZATION
    coding_rate: float = 0.875
    
    def encode(self,
              data: bytes,
              use_ecc: bool = True) -> PulseSequence:
        """
        编码数据
        
        参数:
            data: 原始数据
            use_ecc: 是否使用纠错码
        
        返回:
            调制后的脉冲序列
        """
        # 转换为比特
        bits = []
        for byte in data:
            for i in range(8):
                bits.append((byte >> i) & 1)
        
        # 添加纠错码 (简化：重复码)
        if use_ecc:
            encoded_bits = []
            for bit in bits:
                # 3 比特重复码
                encoded_bits.extend([bit, bit, bit])
        else:
            encoded_bits = bits
        
        # 创建脉冲序列
        n_pulses = len(encoded_bits)
        pulse_seq = PulseSequence.create_train(
            n_pulses=n_pulses,
            repetition_rate=10e9,
            wavelength=1550e-9
        )
        
        # 调制
        if self.modulation_scheme == ModulationScheme.QUANTUM_POLARIZATION:
            # 量子偏振编码
            for pulse, bit in zip(pulse_seq.pulses, encoded_bits):
                # |H⟩ 或 |V⟩
                pulse.polarization = 'horizontal' if bit == 0 else 'vertical'
        else:
            # 经典调制
            pulse_seq.modulate(encoded_bits, self.modulation_scheme)
        
        return pulse_seq
    
    def decode(self,
              pulse_sequence: PulseSequence,
              use_ecc: bool = True) -> bytes:
        """
        解码数据
        
        参数:
            pulse_sequence: 脉冲序列
            use_ecc: 是否使用纠错
        
        返回:
            解码后的数据
        """
        # 检测每个脉冲
        detected_bits = []
        
        for pulse in pulse_sequence.pulses:
            if self.modulation_scheme == ModulationScheme.QUANTUM_POLARIZATION:
                # 偏振检测
                bit = 0 if pulse.polarization == 'horizontal' else 1
            else:
                # 其他调制方式
                if pulse.amplitude > 0.5:
                    bit = 1
                else:
                    bit = 0
            
            detected_bits.append(bit)
        
        # 纠错解码 (多数表决)
        if use_ecc:
            corrected_bits = []
            for i in range(0, len(detected_bits), 3):
                if i + 2 < len(detected_bits):
                    # 3 比特多数表决
                    triplet = detected_bits[i:i+3]
                    corrected_bits.append(1 if sum(triplet) >= 2 else 0)
            detected_bits = corrected_bits
        
        # 转换为字节
        n_bytes = len(detected_bits) // 8
        data = bytes()
        
        for i in range(n_bytes):
            byte = 0
            for j in range(8):
                if i * 8 + j < len(detected_bits):
                    byte |= detected_bits[i * 8 + j] << j
            data += bytes([byte])
        
        return data
    
    def error_correct(self,
                     received_bits: List[int],
                     code_type: str = 'repetition') -> List[int]:
        """
        纠错
        
        参数:
            received_bits: 接收到的比特
            code_type: 纠错码类型
        
        返回:
            纠正后的比特
        """
        if code_type == 'repetition':
            # 重复码纠错
            corrected = []
            for i in range(0, len(received_bits), 3):
                if i + 2 < len(received_bits):
                    triplet = received_bits[i:i+3]
                    corrected.append(1 if sum(triplet) >= 2 else 0)
            return corrected
        
        elif code_type == 'hamming':
            # Hamming 码纠错 (简化)
            # 实际应实现完整的 Hamming 解码
            return received_bits
        
        else:
            raise ValueError(f"未知纠错码类型：{code_type}")
    
    def calculate_ber(self,
                     transmitted: List[int],
                     received: List[int]) -> float:
        """
        计算误码率
        
        参数:
            transmitted: 发送的比特
            received: 接收的比特
        
        返回:
            误码率
        """
        if len(transmitted) != len(received):
            raise ValueError("比特长度不匹配")
        
        errors = sum(t != r for t, r in zip(transmitted, received))
        ber = errors / len(transmitted)
        
        return ber
    
    def __repr__(self) -> str:
        return f"QuantumModulation(scheme={self.modulation_scheme.value}, rate={self.coding_rate})"
