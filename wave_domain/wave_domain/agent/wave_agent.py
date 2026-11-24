"""
WaveAgent — 波域Agent完整实现

每个Agent是一个完整的认知实体:
- 情感层: ELNN (神经认知)
- 认知层: 注意力 + 工作记忆 + 预测编码
- 元认知层: 决策 + 反思 + 自我调控
- CPBL: 中枢-外周双向连接
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.core.config import AgentConfig
from wave_domain.agent.wave_state import AgentWaveState
from wave_domain.agent.emotion_layer import EmotionLayer
from wave_domain.agent.cognition_layer import CognitionLayer
from wave_domain.agent.meta_layer import MetaCognitionLayer
from wave_domain.agent.cpbl import BidirectionalLink


class WaveAgent:
    """
    波域Agent — 内建三层认知 + 波函数通信
    
    时序: 感知 → 情感 → 认知 → 元认知 → 决策 → 通信
    """
    
    def __init__(self, agent_id: int, cfg: AgentConfig, device: str = "cpu"):
        self.id = agent_id
        self.cfg = cfg
        self.device = device
        self.dtype = torch.float32
        
        # 三层认知网络
        self.emotion_layer = EmotionLayer(
            input_dim=cfg.elnn_config.input_dim,
            emotion_dim=cfg.elnn_config.emotion_dim,
            memory_dim=cfg.elnn_config.memory_dim,
            enable_band=cfg.elnn_config.band_activation
        ).to(device)
        
        self.cognition_layer = CognitionLayer(
            input_dim=cfg.elnn_config.emotion_dim,
            hidden_dim=cfg.cognition_config.hidden_dim,
            output_dim=cfg.cognition_config.output_dim,
            attention_heads=cfg.cognition_config.attention_heads,
            working_memory_slots=cfg.cognition_config.working_memory_slots,
        ).to(device)
        
        self.meta_layer = MetaCognitionLayer(
            input_dim=cfg.cognition_config.output_dim + cfg.elnn_config.emotion_dim,
            hidden_dim=cfg.meta_config.hidden_dim,
            output_dim=cfg.meta_config.output_dim,
            reflection_enabled=cfg.meta_config.reflection_enabled,
        ).to(device)
        
        # CPBL双向连接
        self.cpbl = BidirectionalLink(agent_id=agent_id)
        
        # 波函数状态
        self.wave_state = AgentWaveState()
        self.wave_state.phase = np.random.uniform(0, 2 * np.pi)
        self.wave_state.natural_freq = np.random.normal(cfg.mean_freq, cfg.freq_std)
        
        # 位置
        self.position = np.random.randn(cfg.world_dim)
        
        # 通信
        self._message_buffer: List[Tuple[int, ComplexWaveTensor]] = []
        self._received_messages: List[Tuple[int, ComplexWaveTensor]] = []
        self._perception: Optional[ComplexWaveTensor] = None
        
        # 评估模式
        self.eval()
    
    def train(self):
        self.emotion_layer.train()
        self.cognition_layer.train()
        self.meta_layer.train()
    
    def eval(self):
        self.emotion_layer.eval()
        self.cognition_layer.eval()
        self.meta_layer.eval()
    
    # ── 感知 ──
    
    def receive_perception(self, perception: ComplexWaveTensor):
        """接收感知输入"""
        self._perception = perception
    
    # ── 认知处理 ──
    
    def cognitive_step(self) -> Dict:
        """
        三层认知处理: 感知 → 情感 → 认知 → 元认知
        
        Returns:
            diagnostics: 处理诊断信息
        """
        all_diagnostics = {}
        
        if self._perception is None:
            return {'error': 'no perception received'}
        
        perception = self._perception.to(self.device)
        
        # 1. 情感层: ELNN处理感知
        with torch.no_grad():
            emotion_tensor, emotion_diag = self.emotion_layer(
                perception.to_torch(), 
                return_diagnostics=True
            )
        
        self.wave_state.emotion = ComplexWaveTensor.from_torch(emotion_tensor)
        self.wave_state.emotion_diagnostics = emotion_diag
        all_diagnostics['emotion'] = emotion_diag
        
        # 2. 认知层: 处理情感输出
        with torch.no_grad():
            cognition_tensor, cognition_diag = self.cognition_layer(
                emotion_tensor,
                emotion_diag
            )
        
        self.wave_state.cognition = ComplexWaveTensor.from_torch(cognition_tensor)
        all_diagnostics['cognition'] = cognition_diag
        
        # 3. 元认知层: 决策
        with torch.no_grad():
            meta_tensor, meta_diag = self.meta_layer(
                cognition_tensor,
                emotion_tensor
            )
        
        self.wave_state.meta = ComplexWaveTensor.from_torch(meta_tensor)
        all_diagnostics['meta'] = meta_diag
        
        # 4. 更新记忆
        self.wave_state.update_memory(emotion_tensor.mean(dim=0))
        
        # 5. CPBL: 上行状态汇报
        self.cpbl.ascending_report({
            'tension': self.wave_state.get_tension_level(),
            'valence': self.wave_state.get_emotion_valence(),
            'uncertainty': meta_diag.get('uncertainty', 0.0),
            'emotion_norm': self.wave_state.emotion.norm,
        })
        
        # 6. CPBL: 下行命令接收 (如果有)
        if self.cpbl.has_command():
            cmd = self.cpbl.receive_command()
            self._apply_command(cmd)
            all_diagnostics['command_applied'] = cmd.command_type if cmd else None
        
        # 7. 更新相位 (基于情感张力)
        tension = self.wave_state.get_tension_level()
        self.wave_state.phase += 0.01 * tension  # 张力影响相位演化
        
        return all_diagnostics
    
    def _apply_command(self, cmd):
        """应用中枢命令"""
        if cmd is None:
            return
        
        if cmd.command_type == "adjust":
            # 调整情感强度
            scale = cmd.parameters.get('scale', 1.0)
            if self.wave_state.emotion:
                self.wave_state.emotion = self.wave_state.emotion * scale
        elif cmd.command_type == "inhibit":
            # 抑制特定维度
            mask = cmd.parameters.get('mask', None)
            if mask and self.wave_state.emotion:
                self.wave_state.emotion = self.wave_state.emotion.apply_amplitude_mask(
                    torch.tensor(mask, device=self.device)
                )
        elif cmd.command_type == "excite":
            # 增强特定维度
            boost = cmd.parameters.get('boost', 0.1)
            if self.wave_state.emotion:
                self.wave_state.emotion = self.wave_state.emotion * (1 + boost)
    
    # ── 决策 ──
    
    def decide_action(self) -> ComplexWaveTensor:
        """基于元认知决策行动"""
        if self.wave_state.meta is None:
            # 如果没有元认知输出，使用情感输出作为默认行动
            action = self.wave_state.emotion or ComplexWaveTensor.zeros((128,), device=self.device)
        else:
            action = self.wave_state.meta
        
        # 探索噪声
        if self.cfg.enable_exploration:
            noise = ComplexWaveTensor.random(
                action.shape, device=self.device, 
                amplitude_dist="normal"
            ) * self.cfg.exploration_rate
            action = action + noise
        
        return action.normalize()
    
    # ── 通信 ──
    
    def send_message(self, target_id: int, message: ComplexWaveTensor):
        """发送消息到其他Agent"""
        if len(self._message_buffer) < self.cfg.max_message_targets:
            self._message_buffer.append((target_id, message))
    
    def receive_message(self, from_id: int, message: ComplexWaveTensor):
        """接收其他Agent消息"""
        self._received_messages.append((from_id, message))
    
    def get_messages_to_send(self) -> List[Tuple[int, ComplexWaveTensor]]:
        """获取待发送消息"""
        messages = self._message_buffer.copy()
        self._message_buffer.clear()
        return messages
    
    def get_received_messages(self) -> List[Tuple[int, ComplexWaveTensor]]:
        """获取已接收消息"""
        messages = self._received_messages.copy()
        self._received_messages.clear()
        return messages
    
    def process_received_messages(self):
        """处理接收到的消息 (融合到情感状态)"""
        messages = self.get_received_messages()
        if not messages:
            return
        
        # 融合消息到情感状态
        for from_id, msg in messages:
            if self.wave_state.emotion:
                self.wave_state.emotion = self.wave_state.emotion.interference_with(msg, alpha=0.8)
            else:
                self.wave_state.emotion = msg
    
    # ── 状态 ──
    
    def get_wave_state(self) -> AgentWaveState:
        """获取波函数状态"""
        return self.wave_state
    
    def get_position(self) -> np.ndarray:
        """获取位置"""
        return self.position
    
    def update_position(self, delta: np.ndarray):
        """更新位置"""
        self.position = self.position + delta
    
    def to_dict(self) -> Dict:
        """获取Agent状态摘要"""
        return {
            'id': self.id,
            'phase': self.wave_state.phase,
            'natural_freq': self.wave_state.natural_freq,
            'position': self.position.tolist(),
            'emotion_norm': self.wave_state.emotion.norm if self.wave_state.emotion else 0.0,
            'tension': self.wave_state.get_tension_level(),
            'valence': self.wave_state.get_emotion_valence(),
            'memory_size': self.wave_state.memory_prototypes.shape[0],
            'cpbl_status': self.cpbl.get_status(),
        }
    
    def __repr__(self) -> str:
        return (f"WaveAgent(id={self.id}, phase={self.wave_state.phase:.3f}, "
                f"freq={self.wave_state.natural_freq:.3f}, "
                f"tension={self.wave_state.get_tension_level():.3f})")
