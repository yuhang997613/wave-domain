"""
全域张量统一桥接 — WeaveSummer 所有数据源的 ComplexWaveTensor 转换

数据源映射:
  - string_world: ComplexTensor → ComplexWaveTensor
  - neurocognitive: torch.Tensor → ComplexWaveTensor
  - papercrane: numpy embedding → ComplexWaveTensor
  - watt_llm: Q8复数数组 → ComplexWaveTensor
  - quantum_rtl: 16-bit量子态 ↔ ComplexWaveTensor
"""
import numpy as np
import torch
import math
from typing import Dict, Tuple, Optional, Union
from wave_domain.core.wave_tensor import ComplexWaveTensor


class TensorBridge:
    """全域张量统一桥接"""
    
    @staticmethod
    def from_papercrane_embedding(matrix: np.ndarray) -> ComplexWaveTensor:
        """Papercrane 嵌入矩阵 → ComplexWaveTensor"""
        torch_data = torch.from_numpy(matrix)
        if np.iscomplexobj(matrix):
            return ComplexWaveTensor.from_complex(torch_data)
        else:
            amp = torch.abs(torch_data)
            phase = torch.zeros_like(torch_data)
            phase[torch_data < 0] = math.pi
            return ComplexWaveTensor(amplitude=amp, phase=phase)
    
    @staticmethod
    def from_watt_block(attn_re: list, attn_im: list) -> ComplexWaveTensor:
        """WATT 波场张量 → ComplexWaveTensor"""
        re = torch.tensor(attn_re, dtype=torch.float32)
        im = torch.tensor(attn_im, dtype=torch.float32)
        amp = torch.sqrt(re**2 + im**2)
        phase = torch.atan2(im, re)
        return ComplexWaveTensor(amplitude=amp, phase=phase)
    
    @staticmethod
    def from_quantum_rtl(amp_q15: torch.Tensor, 
                          phase_q15: torch.Tensor) -> ComplexWaveTensor:
        """RTL量子态 (16-bit Q15定点) → ComplexWaveTensor"""
        amp = amp_q15.float() / 32767.0
        phase = phase_q15.float() / 32767.0 * math.pi
        return ComplexWaveTensor(amplitude=amp.clamp(min=0), phase=phase)
    
    @staticmethod
    def to_quantum_rtl(cwt: ComplexWaveTensor) -> Dict[str, torch.Tensor]:
        """ComplexWaveTensor → RTL量子态 (16-bit Q15定点)"""
        amp_q15 = (cwt.amplitude * 32767).clamp(0, 32767).to(torch.int16)
        phase_q15 = (cwt.phase / math.pi * 32767).clamp(-32768, 32767).to(torch.int16)
        return {'amplitude_q15': amp_q15, 'phase_q15': phase_q15}
    
    @staticmethod
    def from_numpy(data: np.ndarray) -> ComplexWaveTensor:
        """从numpy数组创建 ComplexWaveTensor"""
        torch_data = torch.from_numpy(data)
        if np.iscomplexobj(data):
            return ComplexWaveTensor.from_complex(torch_data)
        else:
            amp = torch.abs(torch_data)
            phase = torch.zeros_like(torch_data)
            phase[torch_data < 0] = math.pi
            return ComplexWaveTensor(amplitude=amp, phase=phase)
    
    @staticmethod
    def interpolate(cwt_a: ComplexWaveTensor, 
                     cwt_b: ComplexWaveTensor,
                     alpha: float = 0.5) -> ComplexWaveTensor:
        """复波张量插值: Ψ = (1-α)Ψ_a + αΨ_b"""
        a_complex = cwt_a.complex_data
        b_complex = cwt_b.complex_data
        interpolated = (1 - alpha) * a_complex + alpha * b_complex
        return ComplexWaveTensor.from_complex(interpolated)
    
    @staticmethod
    def entangle(cwt_a: ComplexWaveTensor,
                  cwt_b: ComplexWaveTensor) -> ComplexWaveTensor:
        """量子纠缠: Ψ_entangled = (Ψ_a ⊗ Ψ_b) / √2"""
        a_complex = cwt_a.complex_data
        b_complex = cwt_b.complex_data
        # Flatten and tensor product
        a_flat = a_complex.flatten()
        b_flat = b_complex.flatten()
        # Simplified: element-wise average (for same shape)
        if a_flat.shape == b_flat.shape:
            entangled = (a_flat + b_flat) / math.sqrt(2)
        else:
            # Pad shorter one
            max_len = max(len(a_flat), len(b_flat))
            a_padded = torch.nn.functional.pad(a_flat, (0, max_len - len(a_flat)))
            b_padded = torch.nn.functional.pad(b_flat, (0, max_len - len(b_flat)))
            entangled = (a_padded + b_padded) / math.sqrt(2)
        return ComplexWaveTensor.from_complex(entangled)
    
    @staticmethod
    def measure(cwt: ComplexWaveTensor, n_samples: int = 1) -> torch.Tensor:
        """测量: 根据概率幅采样"""
        probs = cwt.intensity.flatten()
        probs = probs / (probs.sum() + 1e-10)
        indices = torch.multinomial(probs, n_samples, replacement=True)
        return indices
