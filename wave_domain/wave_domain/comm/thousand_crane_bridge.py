"""
ThousandCrane ↔ WaveDomainSystem 全局整合桥接层

职责:
1. ThousandCraneCoordinator ↔ WaveDomainRTLComm 协同
2. 纸鹤纠缠网络 ↔ 波域纠缠管理器双向同步
3. 负载均衡 ↔ Kuramoto同步反馈
4. 故障检测 ↔ Agent状态监控联动
5. 拓扑感知路由 ↔ FDM通道分配

架构:
    papercrane.ThousandCraneCoordinator
           ↓ (CraneNode状态)
    ThousandCraneWaveDomainBridge
           ↓ (波函数通信)
    wave_domain.WaveDomainRTLComm
           ↓ (Kuramoto同步)
    wave_domain.EmotionEmergenceEngine
           ↓ (涌现反馈)
    papercrane.ThousandCraneCoordinator (负载均衡决策)
"""

import time
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import sys
from pathlib import Path
_weavesummer_root = Path(__file__).resolve().parent.parent.parent.parent
if str(_weavesummer_root) not in sys.path:
    sys.path.insert(0, str(_weavesummer_root))

try:
    from papercrane.thousand_crane import (
        ThousandCraneCoordinator, CraneNode, CoopOpcode, EntanglementGroup
    )
    HAS_THOUSAND_CRANE = True
except ImportError:
    HAS_THOUSAND_CRANE = False

from wave_domain.comm.rtl_wave_comm import WaveDomainRTLComm, RTLCommResult
from wave_domain.comm.papercrane_bridge import PapercraneWaveBridge
from wave_domain.comm.neurocognitive_bridge import NeurocognitiveWaveBridge, NeurocognitiveConfig
from wave_domain.comm.qtx_simulator import ConfigMode
from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.agent.wave_agent import WaveAgent
from wave_domain.core.config import WaveDomainConfig


@dataclass
class GlobalSystemState:
    """全局系统状态"""
    n_cranes: int = 0
    n_agents: int = 0
    n_entangled: int = 0
    avg_load: float = 0.0
    sync_order_param: float = 0.0
    emergence_strength: float = 0.0
    n_failed: int = 0
    total_messages: int = 0
    total_migrations: int = 0
    total_failovers: int = 0


class ThousandCraneWaveDomainBridge:
    """
    千纸鹤 ↔ 波域全局整合桥接管理器
    
    功能:
    1. 纸鹤注册 ↔ Agent创建 (自动双向映射)
    2. 协同协议 → 波函数通信 (RTL)
    3. 纠缠网络同步 ↔ 波域纠缠管理
    4. 负载均衡 ↔ Kuramoto同步 + 情感涌现
    5. 故障恢复 ↔ Agent状态监控
    6. 拓扑路由 ↔ FDM通道分配
    """
    
    def __init__(self, n_crane: int = 100, n_channels: int = 8,
                 config_mode: ConfigMode = ConfigMode.ADAPTIVE,
                 hb_timeout: float = 30.0, device: str = "cpu"):
        self.device = device
        
        # ── Papercrane 千纸鹤协调器 ──
        self.crane_coordinator = ThousandCraneCoordinator(
            hb_timeout=hb_timeout, max_entangled_peers=8
        )
        
        # ── WaveDomain 通信层 ──
        self.paper_bridge = PapercraneWaveBridge(
            n_crane=n_crane, n_channels=n_channels,
            config_mode=config_mode, device=device
        )
        
        # ── 神经认知桥接 ──
        self.neuro_bridge = NeurocognitiveWaveBridge(
            NeurocognitiveConfig(
                n_agents=n_crane,
                modality_dim=128,
                emotion_dim=8,
                coupling_strength=10.0,
            ),
            device=device,
        )
        
        # ── Agent列表 (用于认知同步) ──
        self._agents: List[WaveAgent] = []
        
        # ── 全局统计 ──
        self._global_sync_steps = 0
        self._global_cognitive_steps = 0
        self._sync_order_history: List[float] = []
        self._emergence_history: List[float] = []
    
    def register_crane(self, crane_id: int, x: int = None, y: int = None,
                       capabilities: List[int] = None) -> bool:
        """
        注册纸鹤 + 创建对应Agent
        
        同时注册到:
        1. ThousandCraneCoordinator
        2. PapercraneWaveBridge
        3. NeurocognitiveWaveBridge (通过Agent创建)
        """
        if x is None:
            x = crane_id >> 5
        if y is None:
            y = crane_id & 0x1F
        
        # 注册到千纸鹤协调器
        if not self.crane_coordinator.register_crane(
            crane_id, capabilities=capabilities
        ):
            return False
        
        # 注册到桥接层 (创建WaveAgent)
        self.paper_bridge.register_crane(crane_id, x=x, y=y,
                                         capabilities=capabilities)
        
        return True
    
    def create_entanglement(self, crane_a: int, crane_b: int,
                            group_id: str = None) -> bool:
        """
        创建纠缠对 (同步到两个系统)
        """
        # 千纸鹤纠缠
        ok1 = self.crane_coordinator.create_entanglement(
            crane_a, crane_b, group_id
        )
        # 波域纠缠
        ok2 = self.paper_bridge.create_entanglement(crane_a, crane_b)
        
        return ok1 and ok2
    
    def run_global_sync(self) -> Dict:
        """
        全局同步一步
        
        流程:
        1. 千纸鹤同步 (sync_all)
        2. 波函数通信同步 (broadcast)
        3. Kuramoto同步
        4. 情感涌现
        """
        # 1. 千纸鹤同步
        crane_sync = self.crane_coordinator.sync_all()
        
        # 2. 波函数通信同步 (从crane 0广播)
        comm_results = {}
        if 0 in self.paper_bridge.crane_agents:
            comm_results = self.paper_bridge.broadcast_sync(0)
        
        # 3. 获取Agent列表进行认知同步
        agents = []
        for cid, state in self.paper_bridge.crane_agents.items():
            if state.wave_agent and state.status != "failed":
                agents.append(state.wave_agent)
        
        self._agents = agents
        
        # 4. Kuramoto同步 + 情感涌现
        cognitive_result = {}
        if agents:
            cognitive_result = self.neuro_bridge.full_cognitive_step(agents)
            self._sync_order_history.append(cognitive_result.get('order_parameter', 0.0))
            self._emergence_history.append(cognitive_result.get('emergence_strength', 0.0))
            self._global_cognitive_steps += 1
        
        self._global_sync_steps += 1
        
        return {
            'crane_sync': crane_sync,
            'n_comm_results': len(comm_results),
            'cognitive': cognitive_result,
            'order_parameter': cognitive_result.get('order_parameter', 0.0),
            'emergence_strength': cognitive_result.get('emergence_strength', 0.0),
        }
    
    def run_heartbeat_check(self) -> List[int]:
        """心跳检测 + 故障恢复"""
        dead = self.crane_coordinator.heartbeat_check()
        
        # 同步到桥接层
        for cid in dead:
            if cid in self.paper_bridge.crane_agents:
                self.paper_bridge.crane_agents[cid].status = 'failed'
        
        return dead
    
    def run_failover(self, failed_crane: int) -> Dict:
        """故障切换"""
        # 千纸鹤故障切换
        result = self.crane_coordinator.failover(failed_crane)
        
        # 桥接层故障切换
        self.paper_bridge.process_coop_message(
            failed_crane, result.get('failover_to', -1), 4  # FAILOVER
        )
        
        return result
    
    def run_auto_balance(self, threshold: float = 0.3) -> List[Dict]:
        """
        自动负载均衡 (结合Kuramoto同步反馈)
        
        策略:
        1. 使用Kuramoto序参量调整同步强度
        2. 同步性高的组优先负载均衡
        3. 情感涌现强度影响迁移决策
        """
        migrations = self.crane_coordinator.auto_balance(threshold)
        
        # 根据同步序参量调整
        if self._sync_order_history:
            latest_order = self._sync_order_history[-1]
            # 同步性高 → 更多迁移 (组内协调好)
            if latest_order > 0.8:
                # 额外迁移以优化
                extra = self.crane_coordinator.auto_balance(threshold * 0.7)
                migrations.extend(extra)
        
        return migrations
    
    def send_crane_message(self, sender: int, receiver: int,
                           opcode: int, payload: Dict = None) -> Dict:
        """
        发送纸鹤消息 (通过RTL通信)
        """
        return self.paper_bridge.process_coop_message(
            sender, receiver, opcode, payload
        )
    
    def get_global_state(self) -> GlobalSystemState:
        """获取全局系统状态"""
        crane_stats = self.crane_coordinator.get_stats()
        paper_stats = self.paper_bridge.get_statistics()
        
        return GlobalSystemState(
            n_cranes=crane_stats['total_cranes'],
            n_agents=paper_stats['n_registered'],
            n_entangled=crane_stats['entangled'],
            avg_load=crane_stats['avg_load'],
            sync_order_param=(
                self._sync_order_history[-1] if self._sync_order_history else 0.0
            ),
            emergence_strength=(
                self._emergence_history[-1] if self._emergence_history else 0.0
            ),
            n_failed=crane_stats['failed'],
            total_messages=paper_stats['total_messages'],
            total_migrations=crane_stats['n_migrations'],
            total_failovers=crane_stats['n_failovers'],
        )
    
    def get_statistics(self) -> Dict:
        """获取全局统计"""
        state = self.get_global_state()
        return {
            'global_state': {
                'n_cranes': state.n_cranes,
                'n_agents': state.n_agents,
                'n_entangled': state.n_entangled,
                'avg_load': state.avg_load,
                'order_parameter': state.sync_order_param,
                'emergence_strength': state.emergence_strength,
                'n_failed': state.n_failed,
            },
            'paper_bridge': self.paper_bridge.get_statistics(),
            'neuro_bridge': self.neuro_bridge.get_statistics(),
            'crane_coordinator': self.crane_coordinator.get_stats(),
            'history': {
                'n_sync_steps': self._global_sync_steps,
                'n_cognitive_steps': self._global_cognitive_steps,
                'avg_order_parameter': (
                    np.mean(self._sync_order_history)
                    if self._sync_order_history else 0.0
                ),
                'avg_emergence_strength': (
                    np.mean(self._emergence_history)
                    if self._emergence_history else 0.0
                ),
            },
        }
