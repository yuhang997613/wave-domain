"""
VizBridge — WaveDomainSystem 与可视化服务器之间的桥接

桥接器在系统每个 run_step() 之后收集并序列化数据，
推送到 WebSocket 服务器。支持步骤录制与回放。
"""

import json
import time
import os
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field

from wave_domain.viz.ws_server import (
    WaveVizServer,
    serialize_agent_states,
    serialize_emergence_metrics,
    serialize_sync_metrics,
    serialize_world_state,
)


class StepRecorder:
    """
    步骤录制器

    记录所有步骤的状态快照到文件，供后续回放使用。
    """

    def __init__(self, filepath: Optional[str] = None):
        self._steps: List[Dict[str, Any]] = []
        self._filepath = filepath
        self._recording = False

    def start(self, filepath: Optional[str] = None):
        """开始录制"""
        if filepath:
            self._filepath = filepath
        self._recording = True
        self._steps = []

    def stop(self):
        """停止录制"""
        self._recording = False

    def record(self, snapshot: Dict[str, Any]):
        """记录一个步骤快照"""
        if self._recording:
            self._steps.append(snapshot)

    def save(self, filepath: Optional[str] = None):
        """保存录制的步骤到文件"""
        path = filepath or self._filepath
        if path is None:
            raise ValueError("No filepath specified for saving")

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "version": "1.0",
                "n_steps": len(self._steps),
                "recorded_at": time.time(),
                "steps": self._steps,
            }, f)

    def load(self, filepath: Optional[str] = None) -> List[Dict[str, Any]]:
        """从文件加载录制的步骤"""
        path = filepath or self._filepath
        if path is None:
            raise ValueError("No filepath specified for loading")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._steps = data.get("steps", [])
        return self._steps

    def replay(self) -> List[Dict[str, Any]]:
        """返回所有录制的步骤（用于回放）"""
        return list(self._steps)

    @property
    def step_count(self) -> int:
        """已录制的步骤数"""
        return len(self._steps)

    @property
    def is_recording(self) -> bool:
        """是否正在录制"""
        return self._recording


class VizBridge:
    """
    可视化桥接器

    挂载到 WaveDomainSystem.run_step() 之后：
    1. 收集 agent_states, emergence_metrics, sync_metrics, world_state
    2. 序列化为 JSON
    3. 推送到 WebSocket 服务器
    4. 可选录制到 StepRecorder
    """

    def __init__(self, ws_server: WaveVizServer, recorder: Optional[StepRecorder] = None):
        self._ws_server = ws_server
        self._recorder = recorder
        self._step_count = 0
        self._last_push_time = 0.0

    def collect_snapshot(self, system_state) -> Dict[str, Any]:
        """
        收集系统状态的完整快照

        Args:
            system_state: SystemState 对象 (from WaveDomainSystem.run_step())

        Returns:
            包含所有序列化数据的字典
        """
        snapshot = {}

        # Agent 状态
        if hasattr(system_state, 'agent_states') and system_state.agent_states:
            snapshot["agent_states"] = serialize_agent_states(system_state.agent_states)

        # 涌现指标
        if hasattr(system_state, 'emergence') and system_state.emergence is not None:
            snapshot["emergence_metrics"] = serialize_emergence_metrics(system_state.emergence)

        # 同步指标
        if hasattr(system_state, 'sync') and system_state.sync is not None:
            snapshot["sync_metrics"] = serialize_sync_metrics(system_state.sync)

        # 物理世界状态
        if hasattr(system_state, 'world') and system_state.world is not None:
            snapshot["world_state"] = serialize_world_state(system_state.world)

        # 系统指标
        metrics = {}
        if hasattr(system_state, 'step'):
            metrics["step"] = system_state.step
        if hasattr(system_state, 'elapsed_time'):
            metrics["elapsed_time"] = system_state.elapsed_time
        if hasattr(system_state, 'metrics') and system_state.metrics:
            for k, v in system_state.metrics.items():
                if isinstance(v, (int, float, str, bool)):
                    metrics[k] = v
        snapshot["system_metrics"] = metrics

        return snapshot

    async def push_snapshot(self, system_state) -> Dict[str, Any]:
        """
        收集并推送系统状态快照

        Args:
            system_state: SystemState 对象

        Returns:
            收集的快照数据
        """
        snapshot = self.collect_snapshot(system_state)
        self._step_count += 1

        # 推送到 WebSocket
        await self._ws_server.broadcast_snapshot(snapshot)

        # 录制
        if self._recorder and self._recorder.is_recording:
            self._recorder.record(snapshot)

        return snapshot

    async def on_step(self, system_state):
        """
        在系统 run_step() 之后调用此方法

        Args:
            system_state: SystemState 对象
        """
        return await self.push_snapshot(system_state)

    @property
    def step_count(self) -> int:
        """已处理的步骤数"""
        return self._step_count