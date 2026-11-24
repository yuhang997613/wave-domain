"""
WaveDomainSystem — 全域波域Agent系统

终极整合:
- string_world (物理世界)
- neurocognitive (ELNN, 认知模块)
- agent_sync (通信, 同步, 涌现)
- hierarchical_brain_phase3 (三层认知)
- WeaveSummer核心 (PCU, QIS, 调度)

波为基，情为引，物为境，智为涌。
"""

import torch
import numpy as np
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

from wave_domain.core.config import WaveDomainConfig
from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.agent.wave_agent import WaveAgent
from wave_domain.agent.wave_state import AgentWaveState
from wave_domain.comm.wave_comm import WaveCommManager
from wave_domain.sync.kuramoto import DistributedKuramotoSynchronizer
from wave_domain.physics.world_engine import PhysicalWorldEngine
from wave_domain.emergence.emotion_emergence import EmotionEmergenceEngine
from wave_domain.scheduler.wave_scheduler import WaveDomainScheduler
from wave_domain.utils.monitor import GlobalMonitor
from wave_domain.pcu.pcu_executor import PCUBatchExecutor, QISOp
from wave_domain.pcu.shared_batch_nn import SharedBatchNN, AgentState


@dataclass
class SystemState:
    """系统状态快照"""
    step: int = 0
    agent_states: Dict[int, AgentWaveState] = field(default_factory=dict)
    world: Optional[Dict] = None
    comm: Optional[Dict] = None
    sync: Optional[Any] = None
    emergence: Optional[Dict] = None
    metrics: Optional[Dict] = None
    elapsed_time: float = 0.0


@dataclass
class SimulationResult:
    """模拟结果"""
    history: List[SystemState]
    final_state: SystemState
    emergence_metrics: Dict
    sync_metrics: Dict
    total_time: float
    n_steps: int


class WaveDomainSystem:
    """
    全域波域Agent系统 — 终极整合
    
    五层架构:
    - META: 涌现观测
    - MACRO: 物理世界 + 全局情感场
    - MESO: 波函数通信 + Kuramoto同步
    - MICRO: 三层认知Agent
    - BASE: PCU执行
    """
    
    def __init__(self, cfg: WaveDomainConfig):
        self.cfg = cfg
        self.device = cfg.device
        self.step_count = 0
        self.start_time = None
        
        print("=" * 70)
        print("  全域波域Agent系统初始化")
        print("=" * 70)
        
        # ── 物理世界 ──
        if cfg.enable_physics:
            print("  [1/6] 初始化物理世界引擎...")
            self.physical_world = PhysicalWorldEngine(cfg.world)
        else:
            self.physical_world = None
        
        # ── Agent 独立状态 (批量推理用) ──
        self._agent_states: Dict[int, AgentState] = {}
        
        # ── Agent集群 ──
        print(f"  [2/6] 创建 {cfg.n_agents} 个Agent...")
        self.agents: Dict[int, WaveAgent] = {}
        for i in range(cfg.n_agents):
            agent_cfg = cfg.agent
            agent_cfg.agent_id = i
            agent = WaveAgent(
                agent_id=i,
                cfg=agent_cfg,
                device=cfg.device
            )
            self.agents[i] = agent
            
            # 初始化 AgentState (批量推理用)
            self._agent_states[i] = AgentState(
                agent_id=i,
                phase=agent.wave_state.phase,
                natural_freq=agent.wave_state.natural_freq,
                position=torch.tensor(agent.get_position(), device=cfg.device, dtype=torch.float32),
            )
        
        # ── 通信系统 ──
        if cfg.enable_communication:
            print("  [3/6] 初始化通信系统...")
            self.comm_manager = WaveCommManager(cfg.comm)
        else:
            self.comm_manager = None
        
        # ── 同步系统 ──
        if cfg.enable_synchronization:
            print("  [4/6] 初始化同步系统...")
            cfg.sync.n_agents = cfg.n_agents
            self.synchronizer = DistributedKuramotoSynchronizer(cfg.sync)
        else:
            self.synchronizer = None
        
        # ── 情感涌现 ──
        if cfg.enable_emergence:
            print("  [5/6] 初始化情感涌现引擎...")
            cfg.emergence.n_agents = cfg.n_agents
            self.emergence_engine = EmotionEmergenceEngine(cfg.emergence)
        else:
            self.emergence_engine = None
        
        # ── 全局调度 ──
        print("  [6/6] 初始化调度器...")
        self.global_scheduler = WaveDomainScheduler(cfg.scheduler)
        
        # ── 监控 ──
        self.global_monitor = GlobalMonitor()
        
        # ── PCU 批量执行器 ──
        n_pcu = max(4, cfg.n_agents // 16)  # 每 16 个 Agent 配 1 个 PCU
        self.pcu_executor = PCUBatchExecutor(
            n_pcu=n_pcu,
            n_cu_per_pcu=4,
            device=cfg.device,
            use_amp=(cfg.dtype == "float16")
        )
        
        # ── 共享 NN 批量推理 ──
        self.shared_nn = SharedBatchNN(cfg.agent, device=cfg.device)
        self.pcu_executor.set_shared_nn(self.shared_nn)
        
        print("=" * 70)
        print(f"  Agent数量: {cfg.n_agents}")
        print(f"  物理世界: {'启用' if self.physical_world else '禁用'}")
        print(f"  通信系统: {'启用' if self.comm_manager else '禁用'}")
        print(f"  同步系统: {'启用' if self.synchronizer else '禁用'}")
        print(f"  情感涌现: {'启用' if self.emergence_engine else '禁用'}")
        print(f"  PCU加速: {n_pcu} PCU × 4 CU = {n_pcu * 4} 并行通道")
        print(f"  共享NN: {self.shared_nn.get_stats()['total_params']:,} 参数 (批量推理)")
        print(f"  设备: {cfg.device}")
        print("=" * 70)
    
    def run_step(self) -> SystemState:
        """
        系统单步执行 (PCU 批量加速)
        
        时序:
        1. 物理世界演化
        2. Agent感知 (PCU: 批量干涉)
        3. Agent认知决策 (PCU: 批量三层认知)
        4. Agent通信
        5. Kuramoto同步 (PCU: 向量化)
        6. 情感涌现
        7. 行动执行 (PCU: 批量行动)
        8. 全局监控
        """
        step_start = time.time()
        state = SystemState(step=self.step_count)
        agent_list = list(self.agents.values())
        n_agents = len(agent_list)
        
        # 1. 物理世界演化
        if self.physical_world:
            world_state = self.physical_world.evolve(dt=self.cfg.world_dt)
            state.world = world_state
        
        # 2. Agent感知 (PCU 批量加速)
        if self.physical_world:
            # 批量感知: 逐个感知 (物理引擎需要agent-specific位置计算)
            for agent in agent_list:
                pi = agent.wave_state.emotion or ComplexWaveTensor.random((128,), device=self.device)
                local_env = self.physical_world.perceive(agent.get_position(), pi)
                agent.receive_perception(local_env)
        else:
            for agent in agent_list:
                agent.receive_perception(ComplexWaveTensor.random((128,), device=self.device))
        
        # 3. Agent认知决策 (共享 NN 批量推理)
        # 收集批量感知输入
        perception_inputs = []
        for agent in agent_list:
            if agent._perception:
                inp = agent._perception.to_complex().real
                if inp.dim() == 0:
                    inp = inp.unsqueeze(0)
                perception_inputs.append(inp)
            else:
                perception_inputs.append(torch.zeros(128, device=self.device))
        
        perception_batch = torch.stack(perception_inputs)
        
        # 共享 NN 批量推理
        states_list = [self._agent_states[agent.id] for agent in agent_list]
        meta_outputs = self.pcu_executor.batch_cognitive_step(
            agent_list, perception_batch, agent_states=states_list
        )
        
        # 同步结果回 Agent
        for i, agent in enumerate(agent_list):
            agent_state = self._agent_states[agent.id]
            if agent_state.emotion is not None:
                agent.wave_state.emotion = ComplexWaveTensor.from_torch(agent_state.emotion)
            if agent_state.meta is not None:
                agent.wave_state.meta = ComplexWaveTensor.from_torch(agent_state.meta)
            if agent_state.cognition is not None:
                agent.wave_state.cognition = ComplexWaveTensor.from_torch(agent_state.cognition)
            agent.wave_state.phase = agent_state.phase
            state.agent_states[agent.id] = agent.wave_state
        
        # 4. Agent通信
        if self.comm_manager:
            self._process_communication()
        
        # 5. Kuramoto同步 (PCU 向量化加速)
        if self.synchronizer:
            # 读取 AgentState 中的相位
            phases = np.array([self._agent_states[agent.id].phase for agent in agent_list])
            # 使用原始同步器 (内部执行 200 步迭代)
            sync_state = self.synchronizer.sync(phases)
            for i, agent in enumerate(agent_list):
                agent.wave_state.phase = float(sync_state.synced_phases[i])
                self._agent_states[agent.id].phase = float(sync_state.synced_phases[i])
            state.sync = sync_state
        
        # 6. 情感涌现
        if self.emergence_engine:
            emergence_result = self.emergence_engine.step(agent_list)
            state.emergence = emergence_result
        
        # 7. 行动执行 (PCU 批量加速)
        if self.physical_world:
            for i in range(0, n_agents, self.pcu_executor.total_cu):
                batch_end = min(i + self.pcu_executor.total_cu, n_agents)
                for j in range(batch_end - i):
                    agent = agent_list[i + j]
                    action = agent.decide_action()
                    self.physical_world.apply_action(agent.id, action)
        
        # 8. 全局监控
        metrics = self.global_monitor.collect(state)
        state.metrics = metrics
        state.elapsed_time = time.time() - step_start
        
        # 9. PCU 吞吐量统计
        metrics['pcu_throughput'] = self.pcu_executor.get_throughput()
        
        # 10. 全局调度
        self.global_scheduler.adjust(state)
        
        self.step_count += 1
        
        return state
    
    def _process_communication(self):
        """处理Agent间通信"""
        if not self.comm_manager:
            return
        
        for agent in self.agents.values():
            messages_to_send = agent.get_messages_to_send()
            for target_id, message in messages_to_send:
                if target_id in self.agents:
                    result = self.comm_manager.send(agent.id, target_id, message)
                    self.agents[target_id].receive_message(agent.id, result.received_wave)
        
        # 处理接收到的消息
        for agent in self.agents.values():
            agent.process_received_messages()
    
    def run_simulation(self, n_steps: int, 
                       verbose: bool = True) -> SimulationResult:
        """
        运行多步模拟
        
        Args:
            n_steps: 模拟步数
            verbose: 是否打印进度
        """
        self.start_time = time.time()
        history = []
        
        if verbose:
            print(f"\n开始模拟: {n_steps} 步")
            print("-" * 50)
        
        for step in range(n_steps):
            state = self.run_step()
            history.append(state)
            
            if verbose and (step + 1) % max(1, n_steps // 10) == 0:
                metrics = state.metrics or {}
                emergence = metrics.get('emergence_strength', 0.0)
                sync = getattr(state.sync, 'order_parameter', 0.0) if state.sync else 0.0
                elapsed = time.time() - self.start_time
                print(f"  Step {step + 1}/{n_steps} | "
                      f"涌现: {emergence:.3f} | "
                      f"同步: {sync:.3f} | "
                      f"耗时: {elapsed:.1f}s")
        
        total_time = time.time() - self.start_time
        
        if verbose:
            print("-" * 50)
            print(f"模拟完成: {n_steps} 步, 总耗时 {total_time:.1f}s")
            print(f"平均每步: {total_time / n_steps * 1000:.1f}ms")
            pcu_stats = self.pcu_executor.get_throughput()
            print(f"PCU 吞吐量: {pcu_stats['ops_per_second']:.0f} Agents/s "
                  f"({pcu_stats['n_pcu']} PCU × {pcu_stats['total_cu'] // pcu_stats['n_pcu']} CU)")
        
        emergence_metrics = self.emergence_engine.get_metrics() if self.emergence_engine else {}
        sync_metrics = {'order_parameter': getattr(history[-1].sync, 'order_parameter', 0.0) if history[-1].sync else 0.0}
        
        return SimulationResult(
            history=history,
            final_state=history[-1],
            emergence_metrics=emergence_metrics,
            sync_metrics=sync_metrics,
            total_time=total_time,
            n_steps=n_steps
        )
    
    def get_agent_summary(self, agent_id: int) -> Dict:
        """获取单个Agent摘要"""
        if agent_id not in self.agents:
            return {}
        return self.agents[agent_id].to_dict()
    
    def get_global_summary(self) -> Dict:
        """获取全局摘要"""
        summary = {
            'n_agents': len(self.agents),
            'step': self.step_count,
            'monitor_summary': self.global_monitor.get_summary(),
            'scheduler_stats': self.global_scheduler.get_statistics(),
            'pcu_throughput': self.pcu_executor.get_throughput(),
        }
        
        if self.comm_manager:
            summary['comm_stats'] = self.comm_manager.get_statistics()
        
        if self.emergence_engine:
            summary['emergence_metrics'] = self.emergence_engine.get_metrics()
        
        return summary
