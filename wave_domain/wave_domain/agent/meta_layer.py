"""
元认知层 — 决策/反思/自我调控

最高层认知: 基于情感和认知状态做出高级决策，反思学习过程
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional

from wave_domain.core.wave_tensor import ComplexWaveTensor


class MetaCognitionLayer(nn.Module):
    """
    元认知层 — 决策与反思
    
    输入: 认知状态 + 情感状态
    输出: 行动决策 + 元认知诊断
    """
    
    def __init__(self, input_dim: int = 512, hidden_dim: int = 256,
                 output_dim: int = 128, reflection_enabled: bool = True):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.reflection_enabled = reflection_enabled
        
        # 融合层: 认知 + 情感
        self.fusion = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )
        
        # 决策网络
        self.decision_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
        
        # 反思网络 (如果启用)
        if reflection_enabled:
            self.reflection_net = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 4),  # 4个元认知维度
                nn.Sigmoid(),
            )
        
        # 不确定性评估
        self.uncertainty_net = nn.Linear(hidden_dim, 1)
        
        # 历史状态跟踪
        self.history = []
        self.max_history = 64
    
    def forward(self, cognition: torch.Tensor, 
                emotion: Optional[torch.Tensor] = None,
                context: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            cognition: 认知状态 [batch, cognition_dim]
            emotion: 情感状态 (可选) [batch, emotion_dim]
            context: 上下文 (可选)
        
        Returns:
            decision: 决策输出 [batch, output_dim]
            diagnostics: 元认知诊断信息
        """
        # 处理输入
        if isinstance(cognition, ComplexWaveTensor):
            cognition = cognition.to_complex().real
        if isinstance(emotion, ComplexWaveTensor):
            emotion = emotion.to_complex().real
        
        batch_size = cognition.shape[0]
        
        # 1. 融合认知和情感
        if emotion is not None:
            # 拼接认知和情感 (而非加法，避免维度对齐问题)
            fused = self.fusion(torch.cat([cognition, emotion], dim=-1))
        else:
            fused = self.fusion(cognition)
        
        # 2. 决策
        decision = self.decision_net(fused)
        
        # 3. 反思
        reflection = None
        if self.reflection_enabled:
            reflection = self.reflection_net(fused)
        
        # 4. 不确定性评估
        uncertainty = torch.sigmoid(self.uncertainty_net(fused))
        
        # 5. 更新历史
        self._update_history(fused.detach())
        
        # 6. 元认知诊断
        diagnostics = {
            'uncertainty': uncertainty.mean().item(),
            'decision_norm': decision.norm().item(),
            'fused_norm': fused.norm().item(),
        }
        if reflection is not None:
            diagnostics['reflection'] = reflection.mean(dim=0).tolist()
        
        return decision, diagnostics
    
    def _update_history(self, state: torch.Tensor):
        """更新历史状态"""
        self.history.append(state)
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
    
    def compute_stability(self) -> float:
        """
        计算认知稳定性
        
        基于历史状态的方差
        """
        if len(self.history) < 2:
            return 1.0
        stacked = torch.stack(self.history)
        variance = stacked.var(dim=0).mean().item()
        # 方差越小，稳定性越高
        return 1.0 / (1.0 + variance)
    
    def get_context_vector(self) -> torch.Tensor:
        """获取上下文向量 (历史状态平均)"""
        if not self.history:
            return torch.zeros(self.hidden_dim)
        return torch.stack(self.history).mean(dim=0)
