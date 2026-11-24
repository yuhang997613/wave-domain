"""
Agent波函数状态

Ψ_agent = (Ψ_emotion, Ψ_cognition, Ψ_meta, Ψ_phase, Ψ_memory)
"""

import torch
import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass, field

from wave_domain.core.wave_tensor import ComplexWaveTensor


@dataclass
class AgentWaveState:
    """
    Agent全域波函数状态
    
    每个Agent在任意时刻的完整波函数描述
    """
    # 情感波函数 (ELNN输出)
    emotion: Optional[ComplexWaveTensor] = None
    
    # 认知波函数 (认知层输出)
    cognition: Optional[ComplexWaveTensor] = None
    
    # 元认知波函数 (决策)
    meta: Optional[ComplexWaveTensor] = None
    
    # 同步相位 (Kuramoto相位)
    phase: float = 0.0
    
    # 自然频率 (Kuramoto ω_i)
    natural_freq: float = 1.0
    
    # 记忆原型库 [n_prototypes, dim]
    memory_prototypes: Optional[torch.Tensor] = None
    
    # 情感诊断信息
    emotion_diagnostics: Dict = field(default_factory=dict)
    
    # 感知缓存
    _perception: Optional[ComplexWaveTensor] = None
    
    def __post_init__(self):
        if self.memory_prototypes is None:
            self.memory_prototypes = torch.zeros(0, 128)
    
    @property
    def full_state(self) -> ComplexWaveTensor:
        """
        完整Agent波函数 (拼接所有分量)
        
        如果某些分量未设置，用零张量替代
        """
        components = []
        for comp in [self.emotion, self.cognition, self.meta]:
            if comp is not None:
                components.append(comp)
            else:
                # 使用默认形状
                shape = (128,)
                components.append(ComplexWaveTensor.zeros(shape, device=self.device))
        
        if len(components) == 0:
            return ComplexWaveTensor.zeros((128,), device=self.device)
        
        return components[0].concatenate(components[1:], dim=0)
    
    @property
    def device(self) -> str:
        if self.emotion is not None:
            return str(self.emotion.device)
        if self.cognition is not None:
            return str(self.cognition.device)
        if self.meta is not None:
            return str(self.meta.device)
        return "cpu"
    
    def has_emotion(self) -> bool:
        return self.emotion is not None
    
    def has_cognition(self) -> bool:
        return self.cognition is not None
    
    def has_meta(self) -> bool:
        return self.meta is not None
    
    def interference_with(self, other: 'AgentWaveState', 
                          alpha: float = 0.5) -> ComplexWaveTensor:
        """与另一个Agent波函数干涉"""
        return self.full_state.interference_with(other.full_state, alpha)
    
    def coherence_with(self, other: 'AgentWaveState') -> float:
        """与另一个Agent的相干性"""
        return self.full_state.coherence(other.full_state).item()
    
    def phase_difference(self, other: 'AgentWaveState') -> float:
        """与另一个Agent的相位差"""
        return self.phase - other.phase
    
    def set_perception(self, perception: ComplexWaveTensor):
        """设置感知输入"""
        self._perception = perception
    
    def get_perception(self) -> Optional[ComplexWaveTensor]:
        """获取感知输入"""
        return self._perception
    
    def update_memory(self, new_memory: torch.Tensor, max_prototypes: int = 256):
        """
        更新记忆原型库
        
        使用简单的FIFO策略
        """
        if new_memory.ndim == 1:
            new_memory = new_memory.unsqueeze(0)
        
        if self.memory_prototypes.shape[0] == 0:
            self.memory_prototypes = new_memory
        else:
            self.memory_prototypes = torch.cat([self.memory_prototypes, new_memory], dim=0)
        
        # 限制大小
        if self.memory_prototypes.shape[0] > max_prototypes:
            self.memory_prototypes = self.memory_prototypes[-max_prototypes:]
    
    def get_memory_similarity(self, query: torch.Tensor) -> torch.Tensor:
        """查询与记忆原型的相似度"""
        if self.memory_prototypes.shape[0] == 0:
            return torch.tensor(0.0)
        
        # 余弦相似度
        query_norm = query / (query.norm() + 1e-10)
        proto_norm = self.memory_prototypes / (self.memory_prototypes.norm(dim=1, keepdim=True) + 1e-10)
        similarity = torch.matmul(proto_norm, query_norm)
        return similarity
    
    def get_tension_level(self) -> float:
        """获取当前张力水平 (从情感诊断)"""
        return self.emotion_diagnostics.get('final_tension', 0.0)
    
    def get_emotion_valence(self) -> float:
        """获取情感效价 (正/负)"""
        approach = self.emotion_diagnostics.get('approach_mean', 0.0)
        withdrawal = self.emotion_diagnostics.get('withdrawal_mean', 0.0)
        return float(approach - withdrawal)
    
    def reset(self, dim: int = 128):
        """重置Agent状态"""
        self.emotion = ComplexWaveTensor.zeros((dim,))
        self.cognition = ComplexWaveTensor.zeros((dim,))
        self.meta = ComplexWaveTensor.zeros((dim,))
        self.phase = np.random.uniform(0, 2 * np.pi)
        self.emotion_diagnostics = {}
        self._perception = None
    
    def clone(self) -> 'AgentWaveState':
        """深拷贝"""
        return AgentWaveState(
            emotion=self.emotion.clone() if self.emotion else None,
            cognition=self.cognition.clone() if self.cognition else None,
            meta=self.meta.clone() if self.meta else None,
            phase=self.phase,
            natural_freq=self.natural_freq,
            memory_prototypes=self.memory_prototypes.clone() if self.memory_prototypes is not None else None,
            emotion_diagnostics=dict(self.emotion_diagnostics)
        )
    
    def to_dict(self) -> Dict:
        """转换为字典 (用于序列化)"""
        return {
            'phase': self.phase,
            'natural_freq': self.natural_freq,
            'emotion_norm': self.emotion.norm if self.emotion else 0.0,
            'cognition_norm': self.cognition.norm if self.cognition else 0.0,
            'meta_norm': self.meta.norm if self.meta else 0.0,
            'tension': self.get_tension_level(),
            'valence': self.get_emotion_valence(),
            'memory_size': self.memory_prototypes.shape[0],
            'emotion_diagnostics': self.emotion_diagnostics,
        }
    
    def __repr__(self) -> str:
        return (f"AgentWaveState(phase={self.phase:.3f}, "
                f"freq={self.natural_freq:.3f}, "
                f"tension={self.get_tension_level():.3f}, "
                f"valence={self.get_emotion_valence():.3f})")
