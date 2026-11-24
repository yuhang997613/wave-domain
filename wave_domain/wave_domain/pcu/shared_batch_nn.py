"""
SharedBatchNN — 共享神经网络批量推理层

将 N 个 Agent 的独立 NN 实例合并为 1 组共享 NN，
实现真正的批量并行推理，消除 O(N) 的循环开销。

架构:
  ┌─────────────────────────────────────────────────────┐
  │  SharedBatchNN                                      │
  │                                                      │
  │  inputs: [N, D]  (N 个 Agent 的感知输入堆叠)         │
  │                                                      │
  │  1. 共享 EmotionLayer    → [N, emotion_dim]           │
  │  2. 共享 CognitionLayer  → [N, cognition_dim]         │
  │  3. 共享 MetaLayer       → [N, meta_dim]              │
  │                                                      │
  │  每个 Agent 保留独立状态:                              │
  │    - phase, natural_freq, position                    │
  │    - emotion/cognition/meta (wave_state)              │
  │    - memory_prototypes (per-agent)                    │
  │    - meta_history (per-agent)                         │
  └─────────────────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.core.config import AgentConfig
from wave_domain.agent.emotion_layer import EmotionLayer
from wave_domain.agent.cognition_layer import CognitionLayer
from wave_domain.agent.meta_layer import MetaCognitionLayer


@dataclass
class AgentState:
    """每个 Agent 的独立状态 (不与 NN 参数绑定)"""
    agent_id: int
    phase: float = 0.0
    natural_freq: float = 1.0
    position: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    emotion: Optional[torch.Tensor] = None
    cognition: Optional[torch.Tensor] = None
    meta: Optional[torch.Tensor] = None
    memory_prototypes: Optional[torch.Tensor] = None
    meta_history: List[torch.Tensor] = field(default_factory=list)
    tension: float = 0.0
    valence: float = 0.0


class SharedBatchNN(nn.Module):
    """
    共享神经网络批量推理层
    
    所有 Agent 共享同一组 NN 参数，通过 batch 维度并行处理。
    对每个 Agent 的独立状态 (phase, memory, history) 在调用方维护。
    """
    
    def __init__(self, cfg: AgentConfig, device: str = "cpu"):
        super().__init__()
        self.cfg = cfg
        self.device = device
        
        # 共享的情感层
        self.emotion_layer = EmotionLayer(
            input_dim=cfg.elnn_config.input_dim,
            emotion_dim=cfg.elnn_config.emotion_dim,
            memory_dim=cfg.elnn_config.memory_dim,
            enable_band=cfg.elnn_config.band_activation
        )
        
        # 共享的认知层
        self.cognition_layer = CognitionLayer(
            input_dim=cfg.elnn_config.emotion_dim,
            hidden_dim=cfg.cognition_config.hidden_dim,
            output_dim=cfg.cognition_config.output_dim,
            attention_heads=cfg.cognition_config.attention_heads,
            working_memory_slots=cfg.cognition_config.working_memory_slots,
        )
        
        # 共享的元认知层
        self.meta_layer = MetaCognitionLayer(
            input_dim=cfg.cognition_config.output_dim + cfg.elnn_config.emotion_dim,
            hidden_dim=cfg.meta_config.hidden_dim,
            output_dim=cfg.meta_config.output_dim,
            reflection_enabled=cfg.meta_config.reflection_enabled,
        )
        
        self.to(device)
        
        # 统计
        self._n_batches = 0
        self._total_samples = 0
    
    def forward(self, perceptions: torch.Tensor,
                agent_states: List[AgentState],
                return_state: bool = True) -> Tuple[torch.Tensor, List[AgentState], Dict]:
        """
        批量三层认知推理
        
        Args:
            perceptions: [N, D] 批量感知输入
            agent_states: N 个 Agent 的独立状态
            return_state: 是否更新并返回 agent_states
        
        Returns:
            meta_outputs: [N, meta_dim] 批量元认知输出
            agent_states: 更新后的 Agent 状态列表
            diagnostics: 批量诊断信息
        """
        n = perceptions.shape[0]
        assert n == len(agent_states), f"Batch size mismatch: {n} vs {len(agent_states)}"
        
        self._n_batches += 1
        self._total_samples += n
        
        # 确保在正确设备上
        if perceptions.device.type != self.device:
            perceptions = perceptions.to(self.device)
        
        all_diagnostics = {}
        
        # ── 1. 批量情感层 ──
        with torch.no_grad():
            emotion_tensor, emotion_diag = self.emotion_layer(
                perceptions, return_diagnostics=True
            )
        all_diagnostics['emotion'] = emotion_diag
        
        # ── 2. 批量认知层 ──
        with torch.no_grad():
            cognition_tensor, cognition_diag = self.cognition_layer(
                emotion_tensor, emotion_diag
            )
        all_diagnostics['cognition'] = cognition_diag
        
        # ── 3. 批量元认知层 ──
        with torch.no_grad():
            meta_tensor, meta_diag = self.meta_layer(
                cognition_tensor, emotion_tensor
            )
        all_diagnostics['meta'] = meta_diag
        
        # ── 4. 更新 Agent 独立状态 ──
        if return_state:
            for i, state in enumerate(agent_states):
                state.emotion = emotion_tensor[i].detach()
                state.cognition = cognition_tensor[i].detach()
                state.meta = meta_tensor[i].detach()
                
                # 更新 memory_prototypes
                if state.memory_prototypes is None:
                    state.memory_prototypes = emotion_tensor[i].detach().clone()
                else:
                    state.memory_prototypes = (
                        0.9 * state.memory_prototypes + 0.1 * emotion_tensor[i].detach()
                    ).to(state.memory_prototypes.device)
                
                # 更新 meta_history
                state.meta_history.append(meta_tensor[i].detach())
                if len(state.meta_history) > 64:
                    state.meta_history = state.meta_history[-64:]
                
                # 更新 tension 和 valence
                state.tension = emotion_diag.get('final_tension', 0.0)
                state.valence = emotion_diag.get('approach_mean', 0.0) - emotion_diag.get('withdrawal_mean', 0.0)
                
                # 更新相位 (基于 tension)
                state.phase += 0.01 * state.tension
        
        return meta_tensor, agent_states, all_diagnostics
    
    def get_stats(self) -> Dict:
        return {
            'n_batches': self._n_batches,
            'total_samples': self._total_samples,
            'avg_batch_size': self._total_samples / max(1, self._n_batches),
            'emotion_layer_params': sum(p.numel() for p in self.emotion_layer.parameters()),
            'cognition_layer_params': sum(p.numel() for p in self.cognition_layer.parameters()),
            'meta_layer_params': sum(p.numel() for p in self.meta_layer.parameters()),
            'total_params': sum(p.numel() for p in self.parameters()),
        }