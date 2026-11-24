"""
认知层 — 注意力门控 + 工作记忆 + 预测编码

模拟前额叶皮层: 注意力控制、工作记忆维护、贝叶斯预测推断
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional

from wave_domain.core.wave_tensor import ComplexWaveTensor


class AttentionGate(nn.Module):
    """
    注意力门控机制
    
    控制信息流的激活和抑制
    """
    
    def __init__(self, dim: int, n_heads: int = 4):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        
        # 查询、键、值投影
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        
        # 输出投影
        self.out_proj = nn.Linear(dim, dim)
        
        # 缩放因子
        self.scale = self.head_dim ** -0.5
        
        # 门控网络
        self.gate_net = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, dim),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor, 
                context: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x: 输入 [batch, dim]
            context: 上下文 (可选)
        
        Returns:
            attended: 注意力输出
            diagnostics: 诊断信息
        """
        batch_size = x.shape[0]
        
        if context is None:
            context = x
        
        # 多头注意力
        q = self.q_proj(x).view(batch_size, self.n_heads, self.head_dim)
        k = self.k_proj(context).view(batch_size, self.n_heads, self.head_dim)
        v = self.v_proj(context).view(batch_size, self.n_heads, self.head_dim)
        
        # 注意力分数
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn_weights = torch.softmax(attn_scores, dim=-1)
        
        # 注意力输出
        attended = torch.matmul(attn_weights, v)
        attended = attended.reshape(batch_size, -1)
        attended = self.out_proj(attended)
        
        # 门控
        gate = self.gate_net(x)
        output = attended * gate
        
        diagnostics = {
            'attn_weights_mean': attn_weights.mean().item(),
            'gate_mean': gate.mean().item(),
            'output_norm': output.norm().item(),
        }
        
        return output, diagnostics


class WorkingMemory(nn.Module):
    """
    工作记忆模块
    
    维护短期信息的存储和更新
    """
    
    def __init__(self, dim: int, n_slots: int = 256):
        super().__init__()
        self.dim = dim
        self.n_slots = n_slots
        
        # 记忆槽
        self.slots = nn.Parameter(torch.randn(n_slots, dim) * 0.1)
        
        # 读写头
        self.read_head = nn.Linear(dim, n_slots)
        self.write_head = nn.Linear(dim, n_slots)
        
        # 遗忘门
        self.forget_gate = nn.Linear(dim, n_slots)
        
        # 更新率
        self.update_rate = 0.1
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x: 输入 [batch, dim]
        
        Returns:
            output: 读取的记忆内容
            diagnostics: 诊断信息
        """
        # 写注意力
        write_logits = self.write_head(x)  # [batch, n_slots]
        write_weights = torch.softmax(write_logits, dim=1)
        
        # 写更新 (带遗忘)
        forget_logits = self.forget_gate(x)
        forget_weights = torch.sigmoid(forget_logits)
        
        with torch.no_grad():
            # 聚合写入
            write_content = write_weights.transpose(-1, -2) @ x  # [n_slots, dim]
            # 更新记忆
            self.slots.data = self.slots.data * (1 - self.update_rate * forget_weights.mean(0).unsqueeze(1)) + \
                              self.update_rate * write_content
        
        # 读注意力
        read_logits = self.read_head(x)
        read_weights = torch.softmax(read_logits, dim=1)
        
        # 读取
        output = read_weights @ self.slots  # [batch, dim]
        
        diagnostics = {
            'write_entropy': -(write_weights * (write_weights + 1e-10).log()).sum().item(),
            'read_entropy': -(read_weights * (read_weights + 1e-10).log()).sum().item(),
            'slot_norm': self.slots.norm().item(),
        }
        
        return output, diagnostics


class PredictiveCoding(nn.Module):
    """
    预测编码 — 贝叶斯推断
    
    基于预测误差进行学习和更新
    """
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
        # 预测器
        self.predictor = nn.Linear(dim, dim)
        
        # 精度 (逆方差，可学习)
        self.log_precision = nn.Parameter(torch.zeros(dim))
        
        # 更新门
        self.update_gate = nn.Linear(dim * 2, dim)
    
    def forward(self, x: torch.Tensor, 
                prior: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Args:
            x: 观测值 [batch, dim]
            prior: 先验 (可选，默认用上一次预测)
        
        Returns:
            posterior: 后验估计
            prediction_error: 预测误差
            diagnostics: 诊断信息
        """
        if prior is None:
            prior = self.predictor(x)
        
        # 预测误差
        prediction_error = x - prior
        
        # 精度加权
        precision = torch.exp(self.log_precision)
        weighted_error = prediction_error * precision.unsqueeze(0)
        
        # 后验更新
        gate = torch.sigmoid(self.update_gate(torch.cat([x, prior], dim=1)))
        posterior = prior + gate * weighted_error
        
        diagnostics = {
            'prediction_error_norm': prediction_error.norm().item(),
            'precision_mean': precision.mean().item(),
            'gate_mean': gate.mean().item(),
        }
        
        return posterior, prediction_error, diagnostics


class CognitionLayer(nn.Module):
    """
    认知层 — 完整认知处理
    
    整合: 注意力 + 工作记忆 + 预测编码 + 逻辑推理
    """
    
    def __init__(self, input_dim: int = 256, hidden_dim: int = 512,
                 output_dim: int = 256, attention_heads: int = 4,
                 working_memory_slots: int = 256):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # 注意力门控
        self.attention = AttentionGate(input_dim, attention_heads)
        
        # 工作记忆
        self.working_memory = WorkingMemory(input_dim, working_memory_slots)
        
        # 预测编码
        self.predictive_coding = PredictiveCoding(input_dim)
        
        # 特征提取 (MLP)
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )
        
        # 残差连接
        self.residual_proj = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
    
    def forward(self, x: torch.Tensor, 
                emotion_diagnostics: Optional[Dict] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Args:
            x: 输入 [batch, input_dim] 或 ComplexWaveTensor
            emotion_diagnostics: 情感层诊断信息 (可选)
        
        Returns:
            output: 认知输出 [batch, output_dim]
            diagnostics: 诊断信息
        """
        all_diagnostics = {}
        
        # 处理输入
        if isinstance(x, ComplexWaveTensor):
            x = x.to_complex().real
        
        # 1. 注意力门控
        attended, attn_diag = self.attention(x)
        all_diagnostics['attention'] = attn_diag
        
        # 2. 工作记忆
        memory_output, mem_diag = self.working_memory(attended)
        all_diagnostics['working_memory'] = mem_diag
        
        # 3. 预测编码
        posterior, pred_error, pred_diag = self.predictive_coding(x)
        all_diagnostics['predictive_coding'] = pred_diag
        
        # 4. 特征提取 (融合注意力和记忆)
        fused = attended + 0.1 * memory_output + 0.1 * pred_error
        features = self.feature_extractor(fused)
        
        # 5. 残差连接
        output = features + self.residual_proj(x)
        
        # 6. 情感调制 (如果有)
        if emotion_diagnostics:
            tension = emotion_diagnostics.get('final_tension', 0.0)
            tension_tensor = torch.sigmoid(torch.tensor(tension, device=output.device))
            output = output * (1 + 0.1 * tension_tensor)
        
        return output, all_diagnostics
