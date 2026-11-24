"""
全域监控模块

记录和监控系统各层指标
"""

from typing import Dict, List, Any, Optional
from collections import deque
import time


class GlobalMonitor:
    """
    全域系统监控
    
    收集和汇总:
    - Agent指标 (情感/认知/同步)
    - 通信指标 (质量/延迟)
    - 涌现指标 (强度/极化)
    - 物理世界指标
    - 性能指标
    """
    
    def __init__(self, history_size: int = 1000):
        self.history_size = history_size
        self.step_history: deque = deque(maxlen=history_size)
        self.start_time = time.time()
        self.n_steps = 0
        self.step_times: List[float] = []
    
    def collect(self, system_state: Any) -> Dict:
        """收集系统指标"""
        metrics = {}
        
        # 基础指标
        metrics['step'] = self.n_steps
        metrics['elapsed_time'] = time.time() - self.start_time
        
        # 从system_state提取
        if hasattr(system_state, 'agent_states'):
            metrics['n_agents'] = len(system_state.agent_states)
        
        if hasattr(system_state, 'emergence'):
            if system_state.emergence:
                metrics['emergence_strength'] = system_state.emergence.get('emergence_strength', 0.0)
                metrics['behavior_mode'] = system_state.emergence.get('emergence_state', {}).get('behavior_mode', 'unknown')
        
        if hasattr(system_state, 'sync'):
            if system_state.sync:
                metrics['sync_order'] = system_state.sync.order_parameter
        
        # 记录
        self.step_history.append(metrics)
        self.n_steps += 1
        
        return metrics
    
    def log(self, step: int, state: Any):
        """记录日志"""
        if step % 100 == 0:
            metrics = self.get_summary()
            print(f"[Step {step}] {metrics}")
    
    def get_summary(self) -> Dict:
        """获取摘要指标"""
        if not self.step_history:
            return {}
        
        recent = list(self.step_history)[-10:]
        summary = {}
        
        # 平均指标
        if 'emergence_strength' in recent[0]:
            summary['avg_emergence'] = sum(r.get('emergence_strength', 0) for r in recent) / len(recent)
        
        if 'sync_order' in recent[0]:
            summary['avg_sync'] = sum(r.get('sync_order', 0) for r in recent) / len(recent)
        
        summary['n_steps'] = self.n_steps
        summary['total_time'] = time.time() - self.start_time
        summary['avg_step_time'] = summary['total_time'] / max(1, self.n_steps)
        
        return summary
    
    def get_history(self, n: int = 100) -> List[Dict]:
        """获取历史数据"""
        return list(self.step_history)[-n:]
