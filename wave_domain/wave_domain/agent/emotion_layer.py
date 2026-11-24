"""
情感层 — 基于ELNN的情感液态网络

模拟边缘系统: 进/退张力、记忆再巩固、思念张力、EEG波段激活
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict, Optional

from wave_domain.core.wave_tensor import ComplexWaveTensor


class BidirectionalEmotionLayer(nn.Module):
    """
    双向情感动力学层
    
    dE/dt = approach_force - withdrawal_force + prediction_error
    
    模拟进/退张力 (趋近/回避)
    """
    
    def __init__(self, input_dim: int, emotion_dim: int = 8):
        super().__init__()
        self.input_dim = input_dim
        self.emotion_dim = emotion_dim
        
        # 进张力网络 (approach)
        self.approach_net = nn.Sequential(
            nn.Linear(input_dim, emotion_dim * 2),
            nn.Tanh(),
            nn.Linear(emotion_dim * 2, emotion_dim),
            nn.Sigmoid()  # [0, 1]
        )
        
        # 退张力网络 (withdrawal)
        self.withdrawal_net = nn.Sequential(
            nn.Linear(input_dim, emotion_dim * 2),
            nn.Tanh(),
            nn.Linear(emotion_dim * 2, emotion_dim),
            nn.Sigmoid()
        )
        
        # 情感状态 (可学习)
        self.emotion_state = nn.Parameter(torch.randn(emotion_dim) * 0.1)
        
        # 预测误差门控
        self.prediction_gate = nn.Linear(emotion_dim, emotion_dim)
    
    def forward(self, x: torch.Tensor, 
                prediction_error: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x: 输入 [batch, input_dim]
            prediction_error: 预测误差 (可选)
        
        Returns:
            emotion: 情感状态 [batch, emotion_dim]
            diagnostics: 诊断信息
        """
        batch_size = x.shape[0]
        
        # 计算进/退张力
        approach = self.approach_net(x)      # [batch, emotion_dim]
        withdrawal = self.withdrawal_net(x)  # [batch, emotion_dim]
        
        # 情感动态更新
        d_emotion = approach - withdrawal    # [batch, emotion_dim]
        
        # 加入预测误差
        if prediction_error is not None:
            pred_gate = torch.sigmoid(self.prediction_gate(prediction_error))
            d_emotion = d_emotion + pred_gate * prediction_error
        
        # 更新情感状态 (带衰减)
        decay = 0.9
        emotion = decay * self.emotion_state.unsqueeze(0).expand(batch_size, -1) + 0.1 * d_emotion
        
        diagnostics = {
            'approach_mean': approach.mean().item(),
            'withdrawal_mean': withdrawal.mean().item(),
            'tension_mean': (approach - withdrawal).mean().item(),
            'approach': approach,
            'withdrawal': withdrawal,
        }
        
        return emotion, diagnostics


class BandActivationLayer(nn.Module):
    """
    EEG波段激活层
    
    模拟 δ/θ/α/β/γ 五频段
    """
    
    BANDS = {
        'delta': (0.5, 4),     # 深睡
        'theta': (4, 8),       # 冥想
        'alpha': (8, 13),      # 放松
        'beta': (13, 30),      # 专注
        'gamma': (30, 100),    # 高度认知
    }
    
    def __init__(self, input_dim: int, emotion_dim: int = 8):
        super().__init__()
        self.input_dim = input_dim
        self.emotion_dim = emotion_dim
        self.n_bands = len(self.BANDS)
        
        # 每个波段的投影层
        self.band_projections = nn.ModuleDict({
            name: nn.Linear(input_dim, emotion_dim)
            for name in self.BANDS
        })
        
        # 波段权重 (可学习)
        self.band_weights = nn.Parameter(torch.ones(self.n_bands))
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x: 输入 [batch, input_dim]
        
        Returns:
            activated: 波段激活后的输出 [batch, emotion_dim]
            band_energies: 各波段能量
        """
        band_outputs = []
        band_energies = {}
        
        for name, proj in self.band_projections.items():
            band_out = proj(x)
            band_outputs.append(band_out)
            band_energies[name] = band_out.pow(2).mean().item()
        
        # 加权求和
        weights = torch.softmax(self.band_weights, dim=0)
        activated = sum(w * o for w, o in zip(weights, band_outputs))
        
        return activated, band_energies


class MemoryReconsolidationLayer(nn.Module):
    """
    记忆再巩固层
    
    M(t+1) = M(t) + α·(experience - retrieved)·salience·(1 + consolidation_direction)
    """
    
    def __init__(self, memory_dim: int = 64, n_prototypes: int = 128):
        super().__init__()
        self.memory_dim = memory_dim
        self.n_prototypes = n_prototypes
        
        # 记忆原型 (可学习)
        self.memory_prototypes = nn.Parameter(torch.randn(n_prototypes, memory_dim) * 0.1)
        
        # 显著性评估
        self.salience_net = nn.Sequential(
            nn.Linear(memory_dim, memory_dim // 2),
            nn.ReLU(),
            nn.Linear(memory_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # 检索网络
        self.retrieval_net = nn.Linear(memory_dim, n_prototypes)
        
        # 巩固方向
        self.consolidation_direction = nn.Parameter(torch.tensor(0.5))
        
        # 学习率
        self.alpha = 0.1
    
    def forward(self, experience: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            experience: 当前经验 [batch, memory_dim]
        
        Returns:
            retrieved: 检索到的记忆 [batch, memory_dim]
            diagnostics: 诊断信息
        """
        # 检索最相似的记忆原型
        retrieval_scores = self.retrieval_net(experience)  # [batch, n_prototypes]
        retrieval_weights = torch.softmax(retrieval_scores, dim=1)
        
        # 加权检索
        retrieved = torch.matmul(retrieval_weights, self.memory_prototypes)  # [batch, memory_dim]
        
        # 显著性评估
        salience = self.salience_net(experience)  # [batch, 1]
        
        # 记忆更新
        diff = experience - retrieved
        update = self.alpha * diff * salience * (1 + self.consolidation_direction)
        
        with torch.no_grad():
            # 更新最相关的原型
            top_indices = retrieval_weights.argmax(dim=1)  # [batch]
            for i in range(experience.shape[0]):
                idx = top_indices[i]
                self.memory_prototypes.data[idx] += update[i]
        
        diagnostics = {
            'salience_mean': salience.mean().item(),
            'retrieval_error': diff.pow(2).mean().item(),
            'consolidation_direction': self.consolidation_direction.item(),
        }
        
        return retrieved, diagnostics


class LongingTensionLayer(nn.Module):
    """
    思念张力层
    
    longing = craving × distance × uncertainty × time_factor
    """
    
    def __init__(self, emotion_dim: int = 8):
        super().__init__()
        self.emotion_dim = emotion_dim
        
        # 渴望强度
        self.craving_net = nn.Linear(emotion_dim, emotion_dim)
        
        # 不确定性评估
        self.uncertainty_net = nn.Linear(emotion_dim, 1)
    
    def forward(self, emotion: torch.Tensor, 
                target_emotion: Optional[torch.Tensor] = None,
                distance: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            emotion: 当前情感 [batch, emotion_dim]
            target_emotion: 目标情感 (可选)
            distance: 距离 (可选)
        
        Returns:
            longing: 思念张力 [batch, emotion_dim]
            diagnostics: 诊断信息
        """
        batch_size = emotion.shape[0]
        
        # 渴望强度
        craving = torch.sigmoid(self.craving_net(emotion))
        
        # 距离 (默认=1)
        if distance is None:
            distance = torch.ones(batch_size, 1, device=emotion.device)
        elif distance.ndim == 1:
            distance = distance.unsqueeze(1)
        
        # 不确定性
        uncertainty = torch.sigmoid(self.uncertainty_net(emotion))
        
        # 时间因子 (简化为常数)
        time_factor = 1.0
        
        # 思念张力
        longing = craving * distance * uncertainty * time_factor
        
        # 如果有目标情感，增加方向性
        if target_emotion is not None:
            direction = target_emotion - emotion
            longing = longing * torch.sigmoid(direction)
        
        diagnostics = {
            'craving_mean': craving.mean().item(),
            'distance_mean': distance.mean().item(),
            'uncertainty_mean': uncertainty.mean().item(),
            'longing_mean': longing.mean().item(),
        }
        
        return longing, diagnostics


class EmotionLayer(nn.Module):
    """
    情感层 — 完整ELNN
    
    整合: 双向情感 + 波段激活 + 记忆再巩固 + 思念张力
    """
    
    def __init__(self, input_dim: int = 129, emotion_dim: int = 8,
                 memory_dim: int = 64, enable_band: bool = True):
        super().__init__()
        self.input_dim = input_dim
        self.emotion_dim = emotion_dim
        self.enable_band = enable_band
        
        # 输入投影
        self.input_proj = nn.Linear(input_dim, emotion_dim)
        
        # 双向情感动力学
        self.bidirectional = BidirectionalEmotionLayer(emotion_dim, emotion_dim)
        
        # 波段激活
        if enable_band:
            self.band_activation = BandActivationLayer(emotion_dim, emotion_dim)
        
        # 记忆再巩固 (emotion_dim input/output)
        self.memory_reconsolidation = MemoryReconsolidationLayer(emotion_dim, 128)
        
        # 思念张力
        self.longing_tension = LongingTensionLayer(emotion_dim)
        
        # 输出投影
        self.output_proj = nn.Linear(emotion_dim, emotion_dim)
    
    def forward(self, x: torch.Tensor, 
                return_diagnostics: bool = False) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x: 输入波函数 [batch, input_dim] 或 ComplexWaveTensor
            return_diagnostics: 是否返回诊断信息
        
        Returns:
            output: 情感输出 [batch, emotion_dim]
            diagnostics: 诊断信息 (仅当 return_diagnostics=True)
        """
        all_diagnostics = {}
        
        # 处理输入
        if isinstance(x, ComplexWaveTensor):
            x = x.to_complex().real  # 取实部
        elif x.is_complex():
            x = x.real  # 确保输入为实数
        
        # 1. 输入投影
        projected = self.input_proj(x)
        
        # 2. 双向情感动力学
        emotion, bi_diag = self.bidirectional(projected)
        all_diagnostics.update(bi_diag)
        
        # 3. 波段激活
        if self.enable_band:
            emotion, band_diag = self.band_activation(emotion)
            all_diagnostics['band_energies'] = band_diag
        
        # 4. 记忆再巩固
        retrieved, mem_diag = self.memory_reconsolidation(emotion)
        all_diagnostics['memory'] = mem_diag
        
        # 5. 思念张力
        longing, long_diag = self.longing_tension(emotion)
        all_diagnostics['longing'] = long_diag
        
        # 6. 融合
        final_emotion = emotion + 0.1 * longing
        output = self.output_proj(final_emotion)
        
        # 7. 最终张力
        all_diagnostics['final_tension'] = all_diagnostics.get('tension_mean', 0.0)
        
        if return_diagnostics:
            return output, all_diagnostics
        return output, {}
