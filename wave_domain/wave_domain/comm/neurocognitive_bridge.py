"""
Neurocognitive / Agent_Sync ↔ WaveDomain 认知同步桥接层

职责:
1. neurocognitive 整合系统 ↔ wave_domain 三级认知对接
   - EmotionCognitionIntegrator ↔ EmotionLayer
   - MetacognitiveMonitor ↔ MetaCognitionLayer
   - CrossModalAttention ↔ 波函数感知融合

2. agent_sync 同步系统 ↔ wave_domain Kuramoto 同步
   - Kuramoto 模型 ↔ WaveDomain Kuramoto
   - EmotionalCoupling ↔ 情感涌现
   - 同步序参量 ↔ 涌现强度

架构映射:
    neurocognitive                     wave_domain
    ──────────────                     ───────────
    EmotionCognitionIntegrator  ←→    EmotionLayer (ELNN)
    MetacognitiveMonitor       ←→    MetaCognitionLayer
    CrossModalAttention        ←→    ComplexWaveTensor interference
    TheoryOfMindModule         ←→    AgentWaveState emotion_diagnostics

    agent_sync                       wave_domain
    ────────────                     ───────────
    KuramotoModel              ←→    KuramotoSynchronizer
    EmotionalCoupling          ←→    EmotionEmergenceEngine
    SynchronizationMonitor     ←→    GlobalMonitor
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

# wave_domain imports
from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.agent.wave_agent import WaveAgent
from wave_domain.agent.wave_state import AgentWaveState
from wave_domain.sync.kuramoto import KuramotoModel, SyncResult
from wave_domain.emergence.emotion_emergence import EmotionEmergenceEngine, EmergenceConfig

# neurocognitive / agent_sync imports (graceful degradation)
try:
    from neurocognitive.integration import (
        MultimodalSubjectiveInteractiveIntegrator,
        MetacognitiveMonitor,
        IntegrationConfig,
    )
    HAS_NEUROCOGNITIVE = True
except ImportError:
    HAS_NEUROCOGNITIVE = False

try:
    from agent_sync.core.emotional_coupling import EmotionalCoupling
    HAS_EMOTIONAL_COUPLING = True
except ImportError:
    HAS_EMOTIONAL_COUPLING = False

try:
    from agent_sync.synchronization.kuramoto_model import KuramotoModel as ASKuramoto
    HAS_AGENT_SYNC = True
except ImportError:
    HAS_AGENT_SYNC = False


@dataclass
class NeurocognitiveConfig:
    """神经认知桥接配置"""
    # 认知层配置
    n_modalities: int = 3          # 模态数 (听觉/视觉/语义)
    modality_dim: int = 128        # 模态维度
    emotion_dim: int = 8           # 情感维度
    integration_dim: int = 256     # 整合维度
    
    # 同步配置
    n_agents: int = 100
    coupling_strength: float = 5.0
    sync_steps: int = 200
    
    # 涌现配置
    emergence_propagation_steps: int = 5
    resonance_steps: int = 3
    
    # 元认知配置
    confidence_threshold: float = 0.7
    uncertainty_threshold: float = 0.3


class NeurocognitiveWaveBridge:
    """
    神经认知 ↔ 波域桥接管理器
    
    功能:
    1. 多模态感知 → 波函数感知融合
    2. 情感-认知整合 → 三级认知处理
    3. 元认知监控 → 波域决策调控
    4. 情感耦合 → 情感涌现
    5. 同步监控 → Kuramoto序参量反馈
    """
    
    def __init__(self, cfg: Optional[NeurocognitiveConfig] = None,
                 device: str = "cpu"):
        self.cfg = cfg or NeurocognitiveConfig()
        self.device = device
        
        # ── 波域 Kuramoto 同步 ──
        self.wave_kuramoto = KuramotoModel(
            n_agents=self.cfg.n_agents,
            coupling_strength=self.cfg.coupling_strength
        )
        
        # ── 情感涌现引擎 ──
        emergence_cfg = EmergenceConfig()
        emergence_cfg.n_agents = self.cfg.n_agents
        emergence_cfg.emotion_dim = self.cfg.emotion_dim
        emergence_cfg.propagation_steps = self.cfg.emergence_propagation_steps
        emergence_cfg.resonance_steps = self.cfg.resonance_steps
        self.emergence_engine = EmotionEmergenceEngine(emergence_cfg)
        
        # ── neurocognitive 整合器 (如果可用) ──
        self.nc_integrator = None
        self.nc_monitor = None
        if HAS_NEUROCOGNITIVE:
            try:
                nc_cfg = IntegrationConfig()
                nc_cfg.integration_hidden_size = self.cfg.integration_dim
                self.nc_integrator = MultimodalSubjectiveInteractiveIntegrator(nc_cfg)
                self.nc_monitor = MetacognitiveMonitor(nc_cfg)
            except Exception:
                pass
        
        # ── agent_sync 情感耦合 (如果可用) ──
        self.emotional_coupling = None
        if HAS_EMOTIONAL_COUPLING:
            try:
                self.emotional_coupling = EmotionalCoupling(
                    n_agents=self.cfg.n_agents,
                    emotion_dim=self.cfg.emotion_dim
                )
            except Exception:
                pass
        
        # ── 同步统计 ──
        self.sync_history: List[Dict] = []
        self.emergence_history: List[Dict] = []
    
    def multimodal_to_wave(self, modalities: List[torch.Tensor]) -> ComplexWaveTensor:
        """
        多模态输入 → 波函数融合
        
        对应: CrossModalAttention → WaveTensor interference
        
        Args:
            modalities: [modality_1, modality_2, modality_3] (听觉/视觉/语义)
        """
        if not modalities:
            return ComplexWaveTensor.zeros((self.cfg.modality_dim,))
        
        # 将每个模态投影为复波张量
        waves = []
        for mod in modalities:
            if mod.ndim > 1:
                # Flatten if needed
                mod_flat = mod.view(mod.size(0), -1).mean(dim=0)
            else:
                mod_flat = mod
            
            # 截断或填充到目标维度
            target_dim = self.cfg.modality_dim
            if mod_flat.shape[0] > target_dim:
                mod_flat = mod_flat[:target_dim]
            
            wave = torch.zeros(target_dim, dtype=torch.complex64, device=self.device)
            real_len = min(mod_flat.shape[0], target_dim)
            wave[:real_len] = torch.complex(mod_flat[:real_len], torch.zeros(real_len))
            waves.append(ComplexWaveTensor.from_complex(wave))
        
        # 波函数干涉 (融合)
        combined = waves[0]
        for wave in waves[1:]:
            combined = combined + wave
        
        return combined.normalize()
    
    def sync_step(self, phases: np.ndarray, 
                  frequencies: Optional[np.ndarray] = None) -> Dict:
        """
        Kuramoto同步一步
        
        对应: agent_sync KuramotoModel → wave_domain Kuramoto
        
        Args:
            phases: [n_agents] 当前相位
            frequencies: [n_agents] 自然频率 (可选)
        """
        n = len(phases)
        if frequencies is None:
            frequencies = np.ones(n)
        
        result = self.wave_kuramoto.sync(
            phases.copy(),
            frequencies=frequencies,
            n_steps=self.cfg.sync_steps
        )
        
        sync_record = {
            'order_parameter': result.order_parameter,
            'synced_phases': result.synced_phases.tolist() if hasattr(result, 'synced_phases') else [],
        }
        self.sync_history.append(sync_record)
        
        return sync_record
    
    def emotion_coupling_step(self, agent_emotions: List[torch.Tensor],
                               adjacency: Optional[np.ndarray] = None) -> Dict:
        """
        情感耦合一步
        
        Args:
            agent_emotions: 每个Agent的情感向量 [emotion_dim]
            adjacency: 邻接矩阵 (可选)
        """
        n = len(agent_emotions)
        
        # 构建邻接矩阵
        if adjacency is None:
            adjacency = np.ones((n, n)) - np.eye(n)
        
        # 堆叠情感张量为 [n_agents, emotion_dim]
        # 确保所有情感向量维度一致
        target_dim = max(e.shape[0] if e.ndim > 0 else 1 for e in agent_emotions)
        emotions_list = []
        for e in agent_emotions:
            if e.ndim == 0:
                e = e.unsqueeze(0)
            if e.shape[0] < target_dim:
                e = torch.nn.functional.pad(e, (0, target_dim - e.shape[0]))
            emotions_list.append(e)
        
        emotions_tensor = torch.stack(emotions_list)  # [n, dim]
        adj_tensor = torch.tensor(adjacency, dtype=torch.float32)
        
        # 直接做情感传播 (简化版，不经过EmotionEmergenceEngine)
        propagated = emotions_tensor.clone()
        coupling = 0.3
        adj_norm = adj_tensor / torch.clamp(adj_tensor.sum(dim=1, keepdim=True), min=1e-10)
        for _ in range(5):
            neighbor_avg = adj_norm @ propagated
            propagated = propagated + coupling * (neighbor_avg - propagated)
        
        # 集体情感
        collective = propagated.mean(dim=0)
        
        # 涌现强度 (用方差衡量)
        emergence_strength = propagated.var().item()
        
        # 极化度
        polarization = min(1.0, emergence_strength * 10)
        
        emergence_record = {
            'emergence_strength': emergence_strength,
            'collective_emotion': collective.tolist(),
            'polarization': polarization,
        }
        self.emergence_history.append(emergence_record)
        
        return emergence_record
    
    def metacognitive_monitor(self, wave_agent: WaveAgent) -> Dict:
        """
        元认知监控
        
        对应: MetacognitiveMonitor → wave_domain MetaCognitionLayer
        
        评估Agent的:
        - 确定性 (certainty)
        - 置信度 (confidence)
        - 不确定性 (uncertainty)
        - 理解质量 (understanding_quality)
        """
        ws = wave_agent.wave_state
        
        # 从波函数状态提取监控指标
        if ws.emotion:
            emotion_intensity = ws.emotion.intensity.mean().item()
        else:
            emotion_intensity = 0.0
        
        if ws.cognition:
            cognition_norm = ws.cognition.intensity.mean().item()
        else:
            cognition_norm = 0.0
        
        if ws.meta:
            meta_confidence = ws.meta.intensity.mean().item()
        else:
            meta_confidence = 0.0
        
        # 确定性 = 认知强度 * (1 - 情感张力)
        certainty = cognition_norm * (1.0 - min(1.0, emotion_intensity))
        
        # 置信度 = 元认知强度
        confidence = meta_confidence
        
        # 不确定性 = 1 - 确定性
        uncertainty = 1.0 - certainty
        
        # 理解质量 = 综合指标
        understanding_quality = (certainty + confidence - uncertainty) / 2.0
        
        return {
            'certainty': certainty,
            'confidence': confidence,
            'uncertainty': uncertainty,
            'understanding_quality': understanding_quality,
            'emotion_intensity': emotion_intensity,
            'cognition_norm': cognition_norm,
            'meta_confidence': meta_confidence,
        }
    
    def full_cognitive_step(self, wave_agents: List[WaveAgent],
                            modalities: List[torch.Tensor] = None,
                            adjacency: Optional[np.ndarray] = None) -> Dict:
        """
        完整认知同步一步
        
        流程:
        1. 多模态感知融合
        2. Agent三级认知处理
        3. Kuramoto同步
        4. 情感涌现
        5. 元认知监控
        """
        n = len(wave_agents)
        results = {}
        
        # 1. 多模态感知 (如果有)
        if modalities:
            fused_perception = self.multimodal_to_wave(modalities)
        else:
            fused_perception = ComplexWaveTensor.random(
                (self.cfg.modality_dim,), device=self.device
            )
        
        # 2. Agent感知 + 认知处理
        agent_phases = []
        agent_emotions = []
        agent_metrics = {}
        
        for agent in wave_agents:
            agent.receive_perception(fused_perception)
            
            # 认知步 (三层)
            try:
                agent.cognitive_step()
            except Exception:
                pass
            
            # 提取相位
            agent_phases.append(agent.wave_state.phase)
            
            # 提取情感
            if agent.wave_state.emotion:
                emotion_tensor = agent.wave_state.emotion.to_complex().real.flatten()
                agent_emotions.append(emotion_tensor)
            else:
                agent_emotions.append(torch.zeros(self.cfg.emotion_dim))
            
            # 元认知监控
            agent_metrics[agent.id] = self.metacognitive_monitor(agent)
        
        # 3. Kuramoto同步
        phases_arr = np.array(agent_phases, dtype=np.float64)
        sync_result = self.sync_step(phases_arr)
        
        # 更新Agent相位
        synced_phases = sync_result.get('synced_phases', [])
        if synced_phases:
            for i, agent in enumerate(wave_agents):
                if i < len(synced_phases):
                    agent.wave_state.phase = synced_phases[i]
        
        # 4. 情感涌现
        emergence_result = self.emotion_coupling_step(
            agent_emotions, adjacency
        )
        
        results = {
            'sync': sync_result,
            'emergence': emergence_result,
            'agent_metrics': agent_metrics,
            'order_parameter': sync_result['order_parameter'],
            'emergence_strength': emergence_result['emergence_strength'],
        }
        
        return results
    
    def get_statistics(self) -> Dict:
        """获取桥接统计"""
        return {
            'n_sync_steps': len(self.sync_history),
            'n_emergence_steps': len(self.emergence_history),
            'latest_sync': self.sync_history[-1] if self.sync_history else None,
            'latest_emergence': self.emergence_history[-1] if self.emergence_history else None,
            'avg_order_parameter': (
                np.mean([s['order_parameter'] for s in self.sync_history])
                if self.sync_history else 0.0
            ),
            'avg_emergence_strength': (
                np.mean([e['emergence_strength'] for e in self.emergence_history])
                if self.emergence_history else 0.0
            ),
            'nc_integrator_available': self.nc_integrator is not None,
            'emotional_coupling_available': self.emotional_coupling is not None,
        }
