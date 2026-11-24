"""
CPBL 中枢-外周双向连接

模拟中枢神经系统与外周系统的双向通信:
- 下行命令: 中枢 → 外周 (任务分配、调度)
- 上行状态: 外周 → 中枢 (状态汇报、反馈)
"""

import torch
from typing import Dict, Optional, Any, List
from collections import deque
from dataclasses import dataclass


@dataclass
class DescendingCommand:
    """下行命令"""
    command_type: str  # "allocate", "adjust", "inhibit", "excite"
    target_id: int
    parameters: Dict[str, Any]
    priority: float = 0.5
    timestamp: float = 0.0


@dataclass
class AscendingState:
    """上行状态"""
    agent_id: int
    state: Dict[str, Any]
    timestamp: float = 0.0
    priority: float = 0.5


class DescendingCommandChannel:
    """
    下行命令通道 — 中枢 → 外周
    
    负责将中枢控制命令发送到外周Agent
    """
    
    def __init__(self, max_queue_size: int = 1000):
        self.command_queue: deque = deque(maxlen=max_queue_size)
        self.command_history: List[DescendingCommand] = []
    
    def send_command(self, command: DescendingCommand):
        """发送下行命令"""
        self.command_queue.append(command)
        self.command_history.append(command)
    
    def batch_commands(self, commands: List[DescendingCommand]):
        """批量发送命令"""
        for cmd in commands:
            self.command_queue.append(cmd)
            self.command_history.append(cmd)
    
    def get_commands_for_agent(self, agent_id: int) -> List[DescendingCommand]:
        """获取指定Agent的命令"""
        return [cmd for cmd in self.command_queue if cmd.target_id == agent_id]
    
    def get_all_pending_commands(self) -> List[DescendingCommand]:
        """获取所有待处理命令"""
        return list(self.command_queue)
    
    def clear_processed(self, agent_id: int):
        """清除已处理命令"""
        self.command_queue = deque(
            [cmd for cmd in self.command_queue if cmd.target_id != agent_id],
            maxlen=self.command_queue.maxlen
        )
    
    def get_statistics(self) -> Dict:
        """获取命令统计"""
        if not self.command_history:
            return {"total": 0}
        
        types = {}
        for cmd in self.command_history[-1000:]:
            types[cmd.command_type] = types.get(cmd.command_type, 0) + 1
        
        return {
            "total": len(self.command_history),
            "pending": len(self.command_queue),
            "types": types,
            "avg_priority": sum(c.priority for c in self.command_history[-100:]) / min(100, len(self.command_history)),
        }


class AscendingStateChannel:
    """
    上行状态通道 — 外周 → 中枢
    
    收集Agent状态并汇报给中枢
    """
    
    def __init__(self, max_queue_size: int = 10000):
        self.state_queue: deque = deque(maxlen=max_queue_size)
        self.aggregated_state: Dict[int, AscendingState] = {}
    
    def report_state(self, state: AscendingState):
        """汇报Agent状态"""
        self.state_queue.append(state)
        self.aggregated_state[state.agent_id] = state
    
    def batch_report(self, states: List[AscendingState]):
        """批量汇报"""
        for state in states:
            self.state_queue.append(state)
            self.aggregated_state[state.agent_id] = state
    
    def get_agent_state(self, agent_id: int) -> Optional[AscendingState]:
        """获取指定Agent的最新状态"""
        return self.aggregated_state.get(agent_id)
    
    def get_all_states(self) -> Dict[int, AscendingState]:
        """获取所有Agent状态"""
        return dict(self.aggregated_state)
    
    def collect_summary(self) -> Dict:
        """收集状态摘要"""
        if not self.aggregated_state:
            return {}
        
        return {
            "n_agents": len(self.aggregated_state),
            "avg_tension": sum(s.state.get('tension', 0) for s in self.aggregated_state.values()) / len(self.aggregated_state),
            "avg_valence": sum(s.state.get('valence', 0) for s in self.aggregated_state.values()) / len(self.aggregated_state),
            "avg_uncertainty": sum(s.state.get('uncertainty', 0) for s in self.aggregated_state.values()) / len(self.aggregated_state),
        }


class BidirectionalLink:
    """
    CPBL 双向连接
    
    整合下行命令和上行状态通道
    """
    
    def __init__(self, agent_id: int = -1):
        self.agent_id = agent_id
        self.descending = DescendingCommandChannel()
        self.ascending = AscendingStateChannel()
        self._command_buffer: List[DescendingCommand] = []
    
    def set_agent_id(self, agent_id: int):
        """设置Agent ID"""
        self.agent_id = agent_id
    
    # ── 上行接口 (Agent → 中枢) ──
    
    def ascending_report(self, state: Dict[str, Any]):
        """Agent向中枢汇报状态"""
        ascending_state = AscendingState(
            agent_id=self.agent_id,
            state=state
        )
        self.ascending.report_state(ascending_state)
    
    # ── 下行接口 (中枢 → Agent) ──
    
    def has_command(self) -> bool:
        """检查是否有待处理命令"""
        commands = self.descending.get_commands_for_agent(self.agent_id)
        return len(commands) > 0
    
    def receive_command(self) -> Optional[DescendingCommand]:
        """接收中枢命令"""
        commands = self.descending.get_commands_for_agent(self.agent_id)
        if commands:
            cmd = commands[0]
            self.descending.clear_processed(self.agent_id)
            return cmd
        return None
    
    def receive_all_commands(self) -> List[DescendingCommand]:
        """接收所有待处理命令"""
        commands = self.descending.get_commands_for_agent(self.agent_id)
        for cmd in commands:
            self.descending.clear_processed(cmd.target_id)
        return commands
    
    # ── 工具方法 ──
    
    def get_status(self) -> Dict:
        """获取连接状态"""
        return {
            "agent_id": self.agent_id,
            "pending_commands": len(self.descending.get_commands_for_agent(self.agent_id)),
            "command_stats": self.descending.get_statistics(),
            "ascending_summary": self.ascending.collect_summary(),
        }
