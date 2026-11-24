"""
全域复波张量 — WeaveSummer 统一数据格式

Ψ = A · exp(i·φ) = A·cos(φ) + i·A·sin(φ)

所有项目间数据交换的标准格式:
- string_world: ComplexTensor → ComplexWaveTensor
- neurocognitive: torch.Tensor → ComplexWaveTensor
- agent_sync: 波函数协议 → ComplexWaveTensor
- hierarchical_brain: PyTorch张量 → ComplexWaveTensor
"""

import numpy as np
import torch
from typing import List, Tuple, Optional, Union
from dataclasses import dataclass


@dataclass
class ComplexWaveTensor:
    """
    复波张量 — Ψ = A·exp(iφ)
    
    属性:
        amplitude: 振幅 A (非负实数张量)
        phase: 相位 φ (弧度张量)
        
    物理意义:
        - amplitude: 波的强度/概率幅
        - phase: 波的相位信息，用于干涉和同步
    """
    amplitude: torch.Tensor   # A >= 0, shape: [*dims]
    phase: torch.Tensor       # φ ∈ ℝ, shape: [*dims]
    
    def __post_init__(self):
        """验证数据合法性"""
        if self.amplitude.shape != self.phase.shape:
            raise ValueError(f"amplitude shape {self.amplitude.shape} != phase shape {self.phase.shape}")
        if torch.any(self.amplitude < 0):
            raise ValueError("amplitude must be non-negative")
        # 确保在同一设备上
        if self.amplitude.device != self.phase.device:
            self.phase = self.phase.to(self.amplitude.device)
    
    @property
    def shape(self) -> torch.Size:
        """张量形状"""
        return self.amplitude.shape
    
    @property
    def device(self) -> torch.device:
        """设备"""
        return self.amplitude.device
    
    @property
    def dtype(self) -> torch.dtype:
        """数据类型"""
        return self.amplitude.dtype
    
    @property
    def complex_data(self) -> torch.Tensor:
        """转换为复数表示: A·cos(φ) + i·A·sin(φ)"""
        return torch.complex(
            self.amplitude * torch.cos(self.phase),
            self.amplitude * torch.sin(self.phase)
        )
    
    @property
    def intensity(self) -> torch.Tensor:
        """波强度 = |Ψ|² = A²"""
        return self.amplitude ** 2
    
    @property
    def norm(self) -> float:
        """L2范数 = sqrt(∫|Ψ|²)"""
        return torch.sqrt(torch.sum(self.intensity)).item()
    
    # ───────── 类方法: 从不同格式创建 ─────────
    
    @classmethod
    def from_complex(cls, data: torch.Tensor) -> 'ComplexWaveTensor':
        """
        从复数张量创建
        
        兼容: string_world ComplexTensor, numpy复数数组
        """
        if not data.is_complex():
            raise ValueError("Input must be complex tensor")
        amplitude = torch.abs(data)
        phase = torch.angle(data)
        return cls(amplitude=amplitude, phase=phase)
    
    @classmethod
    def from_numpy(cls, data: np.ndarray) -> 'ComplexWaveTensor':
        """从numpy数组创建 (支持实数和复数)"""
        torch_data = torch.from_numpy(data)
        if np.iscomplexobj(data):
            return cls.from_complex(torch_data)
        else:
            # 实数 → 振幅=|data|, 相位=0或π
            amplitude = torch.abs(torch_data)
            phase = torch.where(torch_data >= 0, 
                               torch.zeros_like(torch_data), 
                               torch.full_like(torch_data, np.pi))
            return cls(amplitude=amplitude, phase=phase)
    
    @classmethod
    def from_torch(cls, tensor: torch.Tensor) -> 'ComplexWaveTensor':
        """从PyTorch张量创建 (兼容 neurocognitive/hierarchical_brain)"""
        if tensor.is_complex():
            return cls.from_complex(tensor)
        else:
            # 实数张量 → 振幅=|tensor|, 相位=0
            amplitude = torch.abs(tensor)
            phase = torch.zeros_like(tensor)
            return cls(amplitude=amplitude, phase=phase)
    
    @classmethod
    def random(cls, shape: Tuple[int, ...], 
               device: str = "cpu", dtype: torch.dtype = torch.float32,
               amplitude_dist: str = "uniform",
               phase_dist: str = "uniform") -> 'ComplexWaveTensor':
        """
        创建随机复波张量
        
        Args:
            shape: 张量形状
            device: 设备 ("cpu" / "cuda")
            dtype: 数据类型
            amplitude_dist: 振幅分布 ("uniform" / "normal" / "rayleigh")
            phase_dist: 相位分布 ("uniform" / "normal")
        """
        if amplitude_dist == "uniform":
            amplitude = torch.rand(shape, device=device, dtype=dtype)
        elif amplitude_dist == "normal":
            amplitude = torch.randn(shape, device=device, dtype=dtype).abs()
        elif amplitude_dist == "rayleigh":
            # Rayleigh分布: sqrt(X²+Y²), X,Y~N(0,1)
            x = torch.randn(shape, device=device, dtype=dtype)
            y = torch.randn(shape, device=device, dtype=dtype)
            amplitude = torch.sqrt(x**2 + y**2)
        else:
            raise ValueError(f"Unknown amplitude_dist: {amplitude_dist}")
        
        if phase_dist == "uniform":
            phase = torch.rand(shape, device=device, dtype=dtype) * 2 * np.pi
        elif phase_dist == "normal":
            phase = torch.randn(shape, device=device, dtype=dtype) * np.pi
        else:
            raise ValueError(f"Unknown phase_dist: {phase_dist}")
        
        return cls(amplitude=amplitude, phase=phase)
    
    @classmethod
    def zeros(cls, shape: Tuple[int, ...], device: str = "cpu", 
              dtype: torch.dtype = torch.float32) -> 'ComplexWaveTensor':
        """创建零波函数"""
        amplitude = torch.zeros(shape, device=device, dtype=dtype)
        phase = torch.zeros(shape, device=device, dtype=dtype)
        return cls(amplitude=amplitude, phase=phase)
    
    @classmethod
    def ones(cls, shape: Tuple[int, ...], device: str = "cpu",
             dtype: torch.dtype = torch.float32) -> 'ComplexWaveTensor':
        """创建等幅同相波函数"""
        amplitude = torch.ones(shape, device=device, dtype=dtype)
        phase = torch.zeros(shape, device=device, dtype=dtype)
        return cls(amplitude=amplitude, phase=phase)
    
    @classmethod
    def plane_wave(cls, shape: Tuple[int, ...], k: float = 1.0,
                   device: str = "cpu", dtype: torch.dtype = torch.float32) -> 'ComplexWaveTensor':
        """
        创建平面波: Ψ(x) = exp(i·k·x)
        
        Args:
            shape: 一维形状 (N,)
            k: 波数
        """
        if len(shape) != 1:
            raise ValueError("plane_wave requires 1D shape")
        n = shape[0]
        x = torch.linspace(0, 2 * np.pi, n, device=device, dtype=dtype)
        amplitude = torch.ones(n, device=device, dtype=dtype)
        phase = k * x
        return cls(amplitude=amplitude, phase=phase)
    
    # ───────── 转换方法 ─────────
    
    def to_complex(self) -> torch.Tensor:
        """转换为复数张量"""
        return self.complex_data
    
    def to_numpy(self) -> np.ndarray:
        """转换为numpy复数数组"""
        return self.complex_data.detach().cpu().numpy()
    
    def to_torch(self) -> torch.Tensor:
        """转换为PyTorch复数张量 (同 to_complex)"""
        return self.complex_data
    
    # ───────── 运算 ─────────
    
    def __add__(self, other: 'ComplexWaveTensor') -> 'ComplexWaveTensor':
        """波函数叠加 (干涉)"""
        if isinstance(other, ComplexWaveTensor):
            # 复数域叠加
            complex_sum = self.complex_data + other.complex_data
            return ComplexWaveTensor.from_complex(complex_sum)
        elif isinstance(other, (int, float)):
            # 标量加法 (仅加到振幅)
            return ComplexWaveTensor(
                amplitude=self.amplitude + other,
                phase=self.phase
            )
        else:
            raise TypeError(f"Unsupported type: {type(other)}")
    
    def __sub__(self, other: 'ComplexWaveTensor') -> 'ComplexWaveTensor':
        """波函数减法"""
        complex_diff = self.complex_data - other.complex_data
        return ComplexWaveTensor.from_complex(complex_diff)
    
    def __mul__(self, scalar: Union[float, torch.Tensor]) -> 'ComplexWaveTensor':
        """标量乘法"""
        if isinstance(scalar, (int, float)):
            scalar = torch.tensor(scalar, device=self.device, dtype=self.dtype)
        if isinstance(scalar, torch.Tensor):
            if scalar.ndim == 0 or scalar.shape == self.shape:
                return ComplexWaveTensor(
                    amplitude=self.amplitude * scalar.abs(),
                    phase=self.phase + torch.angle(scalar) if scalar.is_complex() else self.phase
                )
        raise TypeError(f"Unsupported type for multiplication: {type(scalar)}")
    
    def __truediv__(self, scalar: Union[float, torch.Tensor]) -> 'ComplexWaveTensor':
        """标量除法"""
        if isinstance(scalar, (int, float)):
            scalar = torch.tensor(scalar, device=self.device, dtype=self.dtype)
        return self * (1.0 / scalar)
    
    def __neg__(self) -> 'ComplexWaveTensor':
        """取负: 相位翻转π"""
        return ComplexWaveTensor(
            amplitude=self.amplitude,
            phase=self.phase + np.pi
        )
    
    def normalize(self) -> 'ComplexWaveTensor':
        """归一化: ∫|Ψ|² = 1"""
        n = self.norm
        if n < 1e-10:
            return self
        return ComplexWaveTensor(
            amplitude=self.amplitude / n,
            phase=self.phase
        )
    
    def interference_with(self, other: 'ComplexWaveTensor', 
                          alpha: float = 0.5) -> 'ComplexWaveTensor':
        """
        与另一个波函数干涉
        
        Ψ_out = √α·Ψ_self + √(1-α)·Ψ_other
        
        Args:
            other: 另一个波函数
            alpha: 混合权重 (0~1), 0.5表示等权重
        """
        # 确保形状一致 - 比较最后一个维度
        self_aligned = self
        other_aligned = other
        
        self_last_dim = self.shape[-1] if len(self.shape) > 0 else 1
        other_last_dim = other.shape[-1] if len(other.shape) > 0 else 1
        
        if self_last_dim != other_last_dim:
            target_size = max(self_last_dim, other_last_dim)
            
            # Helper function to interpolate a complex tensor's last dimension
            def interpolate_last_dim(cwt: ComplexWaveTensor, target: int) -> ComplexWaveTensor:
                c = cwt.to_complex()
                # Flatten all but last dim
                orig_shape = c.shape
                flat = c.reshape(-1, orig_shape[-1])
                # Interpolate each row
                real_interp = torch.nn.functional.interpolate(
                    flat.real.unsqueeze(1),  # [N, 1, D]
                    size=target, mode='linear', align_corners=True
                ).squeeze(1)  # [N, target]
                imag_interp = torch.nn.functional.interpolate(
                    flat.imag.unsqueeze(1),
                    size=target, mode='linear', align_corners=True
                ).squeeze(1)
                result = torch.complex(real_interp, imag_interp)
                new_shape = list(orig_shape[:-1]) + [target]
                return ComplexWaveTensor.from_complex(result.reshape(new_shape))
            
            # Interpolate self if needed
            if self_last_dim != target_size:
                self_aligned = interpolate_last_dim(self, target_size)
            
            # Interpolate other if needed
            if other_last_dim != target_size:
                other_aligned = interpolate_last_dim(other, target_size)
        
        w1 = torch.sqrt(torch.tensor(alpha, device=self_aligned.device))
        w2 = torch.sqrt(torch.tensor(1 - alpha, device=self_aligned.device))
        combined = w1 * self_aligned.complex_data + w2 * other_aligned.complex_data
        return ComplexWaveTensor.from_complex(combined)
    
    def phase_difference(self, other: 'ComplexWaveTensor') -> torch.Tensor:
        """计算相位差 Δφ = φ_self - φ_other"""
        return self.phase - other.phase
    
    def coherence(self, other: 'ComplexWaveTensor') -> torch.Tensor:
        """
        计算相干性 |<Ψ1|Ψ2>|²
        
        相干性 ∈ [0, 1], 1表示完全相干
        """
        # Ensure shape consistency - compare last dimension
        other_aligned = other
        
        self_last_dim = self.shape[-1] if len(self.shape) > 0 else 1
        other_last_dim = other.shape[-1] if len(other.shape) > 0 else 1
        
        if self_last_dim != other_last_dim:
            target_size = min(self_last_dim, other_last_dim)
            
            # Interpolate other to match self
            c = other.to_complex()
            orig_shape = c.shape
            flat = c.reshape(-1, orig_shape[-1])
            real_interp = torch.nn.functional.interpolate(
                flat.real.unsqueeze(1),
                size=target_size, mode='linear', align_corners=True
            ).squeeze(1)
            imag_interp = torch.nn.functional.interpolate(
                flat.imag.unsqueeze(1),
                size=target_size, mode='linear', align_corners=True
            ).squeeze(1)
            result = torch.complex(real_interp, imag_interp)
            new_shape = list(orig_shape[:-1]) + [target_size]
            other_aligned = ComplexWaveTensor.from_complex(result.reshape(new_shape))
        
        # 内积 <Ψ1|Ψ2>
        inner_product = torch.sum(self.complex_data.conj() * other_aligned.complex_data)
        norm1 = torch.sum(self.intensity)
        norm2 = torch.sum(other_aligned.intensity)
        if norm1 < 1e-10 or norm2 < 1e-10:
            return torch.tensor(0.0, device=self.device)
        coherence = torch.abs(inner_product) ** 2 / (norm1 * norm2)
        return coherence
    
    def entropy(self) -> float:
        """
        波函数熵 S = -∫|Ψ|² ln|Ψ|²
        
        衡量波函数的信息熵/不确定性
        """
        prob = self.intensity
        prob_sum = prob.sum()
        if prob_sum < 1e-10:
            return 0.0
        prob_normalized = prob / prob_sum
        # 避免 log(0)
        prob_safe = torch.clamp(prob_normalized, min=1e-10)
        entropy = -torch.sum(prob_safe * torch.log(prob_safe))
        return entropy.item()
    
    def apply_phase_shift(self, shift: Union[float, torch.Tensor]) -> 'ComplexWaveTensor':
        """应用相位偏移 φ → φ + shift"""
        return ComplexWaveTensor(
            amplitude=self.amplitude,
            phase=self.phase + shift
        )
    
    def apply_amplitude_mask(self, mask: torch.Tensor) -> 'ComplexWaveTensor':
        """应用振幅掩码 A → A * mask"""
        return ComplexWaveTensor(
            amplitude=self.amplitude * mask,
            phase=self.phase
        )
    
    def extract_slice(self, indices) -> 'ComplexWaveTensor':
        """提取切片"""
        return ComplexWaveTensor(
            amplitude=self.amplitude[indices],
            phase=self.phase[indices]
        )
    
    def concatenate(self, others: list, dim: int = 0) -> 'ComplexWaveTensor':
        """沿指定维度拼接多个波函数"""
        all_amplitudes = [self.amplitude] + [o.amplitude for o in others]
        all_phases = [self.phase] + [o.phase for o in others]
        return ComplexWaveTensor(
            amplitude=torch.cat(all_amplitudes, dim=dim),
            phase=torch.cat(all_phases, dim=dim)
        )
    
    def to(self, device: str) -> 'ComplexWaveTensor':
        """转移到指定设备"""
        return ComplexWaveTensor(
            amplitude=self.amplitude.to(device),
            phase=self.phase.to(device)
        )
    
    # ───────── 设备与精度转换 ─────────
    
    def cuda(self, device: Optional[Union[int, str, torch.device]] = None) -> 'ComplexWaveTensor':
        """转移到CUDA设备"""
        if device is None:
            target_device = 'cuda'
        elif isinstance(device, int):
            target_device = f'cuda:{device}'
        elif isinstance(device, (str, torch.device)):
            target_device = str(device)
        else:
            target_device = str(device)
        return self.to(target_device)
    
    def half(self) -> 'ComplexWaveTensor':
        """转换为float16精度"""
        return ComplexWaveTensor(
            amplitude=self.amplitude.half(),
            phase=self.phase.half()
        )
    
    def float(self) -> 'ComplexWaveTensor':
        """转换为float32精度"""
        return ComplexWaveTensor(
            amplitude=self.amplitude.float(),
            phase=self.phase.float()
        )
    
    # ───────── 批次处理 ─────────
    
    @classmethod
    def batch_stack(cls, waves: List['ComplexWaveTensor']) -> 'ComplexWaveTensor':
        """将多个波张量沿第0维堆叠为批次"""
        if not waves:
            raise ValueError("waves list must not be empty")
        shapes = {w.shape for w in waves}
        if len(shapes) > 1:
            raise ValueError(f"All waves must have the same shape, got {shapes}")
        return cls(
            amplitude=torch.stack([w.amplitude for w in waves], dim=0),
            phase=torch.stack([w.phase for w in waves], dim=0)
        )
    
    @property
    def batch_size(self) -> int:
        """批次大小（第0维大小）"""
        if self.amplitude.ndim == 0:
            return 1
        return self.shape[0]
    
    def to_batch(self) -> 'ComplexWaveTensor':
        """添加批次维度（unsqueeze(0)），使形状 [*dims] → [1, *dims]"""
        return ComplexWaveTensor(
            amplitude=self.amplitude.unsqueeze(0),
            phase=self.phase.unsqueeze(0)
        )
    
    @classmethod
    def from_batch(cls, batch: 'ComplexWaveTensor') -> 'ComplexWaveTensor':
        """移除批次维度（squeeze(0)，仅 batch_size=1 时有效）"""
        if batch.amplitude.ndim == 0:
            raise ValueError("Cannot remove batch dimension from scalar tensor")
        if batch.shape[0] != 1:
            raise ValueError(
                f"from_batch requires batch_size=1, got {batch.shape[0]}. "
                f"Use extract_slice to select a specific element first."
            )
        return cls(
            amplitude=batch.amplitude.squeeze(0),
            phase=batch.phase.squeeze(0)
        )
    
    def detach(self) -> 'ComplexWaveTensor':
        """从计算图分离"""
        return ComplexWaveTensor(
            amplitude=self.amplitude.detach(),
            phase=self.phase.detach()
        )
    
    def clone(self) -> 'ComplexWaveTensor':
        """深拷贝"""
        return ComplexWaveTensor(
            amplitude=self.amplitude.clone(),
            phase=self.phase.clone()
        )
    
    # ───────── 表示 ─────────
    
    def __repr__(self) -> str:
        return (f"ComplexWaveTensor(shape={tuple(self.shape)}, "
                f"norm={self.norm:.4f}, "
                f"entropy={self.entropy():.4f}, "
                f"device={self.device})")
    
    def __str__(self) -> str:
        complex_data = self.complex_data
        return f"Ψ = {complex_data}"

    # ───────── 张量池方法 ─────────

    @classmethod
    def from_pool(cls, shape: Tuple[int, ...], device: str = "cpu",
                  dtype: torch.dtype = torch.float32) -> 'ComplexWaveTensor':
        """从全局张量池创建复波张量，避免重复分配/释放内存"""
        global _global_tensor_pool
        amplitude = _global_tensor_pool.acquire(shape, device, dtype)
        phase = _global_tensor_pool.acquire(shape, device, dtype)
        return cls(amplitude=amplitude, phase=phase)

    def release_to_pool(self):
        """将 amplitude 和 phase 张量归还至全局张量池"""
        global _global_tensor_pool
        _global_tensor_pool.release(self.amplitude)
        _global_tensor_pool.release(self.phase)


# ───────── 全局张量池单例 ─────────

class TensorPool:
    """
    可复用张量池 — 按 (shape, dtype, device) 缓存张量，避免重复分配/释放。

    使用方式:
        pool = TensorPool()
        t = pool.acquire((32, 128), "cuda", torch.float32)
        ... 使用 t ...
        pool.release(t)
    """

    def __init__(self):
        self._cache: dict = {}          # key -> list of tensors
        self._pool_size: int = 0        # 当前池中张量总数
        self._hit_count: int = 0
        self._miss_count: int = 0

    @staticmethod
    def _make_key(shape: Tuple[int, ...], device: str, dtype: torch.dtype) -> tuple:
        return (tuple(shape), str(dtype), str(device))

    def acquire(self, shape: Tuple[int, ...], device: str = "cpu",
                dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """
        从池中获取一个张量。若池中有匹配的缓存则复用，否则分配新张量。

        Args:
            shape: 张量形状
            device: 设备 ("cpu" / "cuda" / "cuda:0" 等)
            dtype: 数据类型
        Returns:
            torch.Tensor
        """
        key = self._make_key(shape, device, dtype)
        cached = self._cache.get(key)
        if cached:
            self._hit_count += 1
            self._pool_size -= 1
            return cached.pop()
        else:
            self._miss_count += 1
            return torch.empty(shape, device=device, dtype=dtype)

    def release(self, tensor: torch.Tensor):
        """
        将张量归还至池中，供后续复用。

        Args:
            tensor: 待归还的张量
        """
        key = self._make_key(tensor.shape, str(tensor.device), tensor.dtype)
        self._cache.setdefault(key, []).append(tensor)
        self._pool_size += 1

    def clear(self):
        """清空池中所有缓存张量"""
        self._cache.clear()
        self._pool_size = 0

    def stats(self) -> dict:
        """
        返回池统计信息。

        Returns:
            dict with keys: pool_size, hit_count, miss_count, hit_rate, num_keys
        """
        total = self._hit_count + self._miss_count
        hit_rate = self._hit_count / total if total > 0 else 0.0
        return {
            "pool_size": self._pool_size,
            "hit_count": self._hit_count,
            "miss_count": self._miss_count,
            "hit_rate": hit_rate,
            "num_keys": len(self._cache),
        }


_global_tensor_pool = TensorPool()

