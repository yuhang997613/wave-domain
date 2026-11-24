"""
WebSocket 实时数据流服务器

使用 asyncio + websockets 库，向连接的可视化客户端推送实时数据流。

流类型:
- agent_states: Agent 波函数状态
- emergence_metrics: 涌现指标
- sync_metrics: 同步指标
- world_state: 物理世界状态
"""

import asyncio
import json
import time
import numpy as np
import torch
from typing import Dict, Set, Optional, Any, List
from dataclasses import dataclass, field

from wave_domain.core.wave_tensor import ComplexWaveTensor


def _serialize_complex_wave_tensor(cwt: ComplexWaveTensor) -> Dict[str, Any]:
    """将 ComplexWaveTensor 序列化为 JSON 兼容的振幅/相位列表"""
    amp = cwt.amplitude.detach().cpu()
    ph = cwt.phase.detach().cpu()
    return {
        "amplitude": amp.flatten().tolist(),
        "phase": ph.flatten().tolist(),
        "shape": list(cwt.shape),
        "norm": cwt.norm if hasattr(cwt, 'norm') and not isinstance(cwt.norm, torch.Tensor) else float(amp.norm().item()),
        "entropy": cwt.entropy() if hasattr(cwt, 'entropy') else 0.0,
    }


def _serialize_agent_state(agent_id: int, wave_state) -> Dict[str, Any]:
    """序列化单个 Agent 的波函数状态"""
    data = {
        "agent_id": agent_id,
        "phase": float(wave_state.phase),
        "natural_freq": float(wave_state.natural_freq),
        "tension": float(wave_state.get_tension_level() if hasattr(wave_state, 'get_tension_level') else 0.0),
        "valence": float(wave_state.get_emotion_valence() if hasattr(wave_state, 'get_emotion_valence') else 0.0),
    }

    if wave_state.emotion is not None:
        data["emotion"] = _serialize_complex_wave_tensor(wave_state.emotion)
    if wave_state.cognition is not None:
        data["cognition"] = _serialize_complex_wave_tensor(wave_state.cognition)
    if wave_state.meta is not None:
        data["meta"] = _serialize_complex_wave_tensor(wave_state.meta)

    return data


def serialize_agent_states(agent_states: Dict[int, Any]) -> List[Dict]:
    """序列化所有 Agent 状态"""
    return [_serialize_agent_state(aid, ws) for aid, ws in agent_states.items()]


def serialize_emergence_metrics(emergence: Optional[Dict]) -> Dict[str, Any]:
    """序列化涌现指标"""
    if emergence is None:
        return {}
    result = {}
    for key in ["emergence_strength", "collective_resonance", "polarization_degree",
                "behavior_mode", "emotion_consistency", "sync_order"]:
        if key in emergence:
            result[key] = emergence[key]
    if "metrics" in emergence:
        for k, v in emergence["metrics"].items():
            if isinstance(v, (int, float, str, bool)):
                result[k] = v
            elif isinstance(v, np.integer):
                result[k] = int(v)
            elif isinstance(v, np.floating):
                result[k] = float(v)
    return result


def serialize_sync_metrics(sync_state) -> Dict[str, Any]:
    """序列化同步指标"""
    if sync_state is None:
        return {}
    return {
        "order_parameter": float(getattr(sync_state, 'order_parameter', 0.0)),
        "phase_locking_value": float(getattr(sync_state, 'phase_locking_value', 0.0)),
        "coherence": float(getattr(sync_state, 'coherence', 0.0)),
    }


def serialize_world_state(world: Optional[Dict]) -> Dict[str, Any]:
    """序列化物理世界状态"""
    if world is None:
        return {}
    result = {}
    for key, value in world.items():
        if isinstance(value, (int, float, str, bool)):
            result[key] = value
        elif isinstance(value, np.ndarray):
            result[key] = value.flatten().tolist()
        elif isinstance(value, torch.Tensor):
            result[key] = value.detach().cpu().flatten().tolist()
        elif isinstance(value, (list, tuple)):
            result[key] = str(value)
    return result


@dataclass
class _ClientInfo:
    """客户端连接信息"""
    websocket: Any
    subscribed: Set[str] = field(default_factory=lambda: {"agent_states", "emergence_metrics", "sync_metrics", "world_state"})
    last_heartbeat: float = field(default_factory=time.time)


class WaveVizServer:
    """
    WebSocket 实时数据流服务器

    - 启动在 port 8765
    - 支持多客户端连接
    - 流类型: agent_states, emergence_metrics, sync_metrics, world_state
    - 速率限制: 最大 30 fps
    - 心跳检测
    """

    def __init__(self, host: str = "localhost", port: int = 8765,
                 max_fps: float = 30.0, heartbeat_interval: float = 5.0,
                 heartbeat_timeout: float = 15.0):
        self.host = host
        self.port = port
        self.max_fps = max_fps
        self.min_frame_interval = 1.0 / max_fps if max_fps > 0 else 0.0
        self.heartbeat_interval = heartbeat_interval
        self.heartbeat_timeout = heartbeat_timeout

        self._server = None
        self._clients: Dict[int, _ClientInfo] = {}
        self._running = False
        self._last_frame_time = 0.0
        self._push_count = 0
        self._lock = asyncio.Lock()
        self._heartbeat_task = None

        # 存储最新数据供新客户端补发
        self._latest_data: Dict[str, Any] = {}

    async def start(self):
        """启动 WebSocket 服务器"""
        if self._running:
            return

        try:
            import websockets
        except ImportError:
            raise RuntimeError("websockets library is required. Install with: pip install websockets")

        self._running = True
        self._server = await websockets.serve(
            self._handle_client,
            self.host,
            self.port,
        )
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

    async def stop(self):
        """停止 WebSocket 服务器"""
        self._running = False
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            self._heartbeat_task = None
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        # 关闭所有客户端连接
        for client_info in list(self._clients.values()):
            try:
                await client_info.websocket.close()
            except Exception:
                pass
        self._clients.clear()

    async def push_data(self, data_type: str, data: Dict[str, Any]):
        """
        推送数据到所有已订阅该类型的客户端

        Args:
            data_type: 流类型 (agent_states, emergence_metrics, sync_metrics, world_state)
            data: 序列化后的数据字典
        """
        if not self._running:
            return

        now = time.time()
        if now - self._last_frame_time < self.min_frame_interval:
            return
        self._last_frame_time = now

        async with self._lock:
            self._push_count += 1
            self._latest_data[data_type] = data

            message = json.dumps({
                "type": data_type,
                "step": self._push_count,
                "timestamp": now,
                "data": data,
            })

            dead_clients = []
            for ws_key, client_info in self._clients.items():
                if data_type in client_info.subscribed:
                    try:
                        await client_info.websocket.send(message)
                    except Exception:
                        dead_clients.append(ws_key)

            for ws_key in dead_clients:
                del self._clients[ws_key]

    async def broadcast_snapshot(self, snapshot: Dict[str, Any]):
        """
        推送完整的系统快照（所有流类型）

        Args:
            snapshot: {"agent_states": ..., "emergence_metrics": ..., "sync_metrics": ..., "world_state": ...}
        """
        if not self._running:
            return

        now = time.time()
        if now - self._last_frame_time < self.min_frame_interval:
            return
        self._last_frame_time = now

        async with self._lock:
            self._push_count += 1
            self._latest_data = snapshot

            message = json.dumps({
                "type": "snapshot",
                "step": self._push_count,
                "timestamp": now,
                "data": snapshot,
            })

            dead_clients = []
            for ws_key, client_info in self._clients.items():
                try:
                    await client_info.websocket.send(message)
                except Exception:
                    dead_clients.append(ws_key)

            for ws_key in dead_clients:
                del self._clients[ws_key]

    async def _handle_client(self, websocket, path: str = "/"):
        """处理客户端连接"""
        client_key = id(websocket)
        client_info = _ClientInfo(websocket=websocket)
        self._clients[client_key] = client_info

        try:
            # 发送初始化数据
            await websocket.send(json.dumps({
                "type": "init",
                "step": self._push_count,
                "timestamp": time.time(),
                "data": self._latest_data,
            }))

            # 接收客户端消息
            async for raw_message in websocket:
                try:
                    msg = json.loads(raw_message)
                    await self._handle_client_message(client_info, msg)
                except json.JSONDecodeError:
                    pass
        except Exception:
            pass
        finally:
            self._clients.pop(client_key, None)

    async def _handle_client_message(self, client_info: _ClientInfo, msg: Dict):
        """处理客户端消息"""
        msg_type = msg.get("type", "")

        if msg_type == "subscribe":
            streams = msg.get("streams", [])
            if streams:
                client_info.subscribed = set(streams)
            else:
                client_info.subscribed = {"agent_states", "emergence_metrics", "sync_metrics", "world_state"}

        elif msg_type in ("ping", "pong"):
            client_info.last_heartbeat = time.time()

    async def _heartbeat_loop(self):
        """心跳检测循环"""
        while self._running:
            await asyncio.sleep(self.heartbeat_interval)
            now = time.time()
            dead_clients = []

            for ws_key, client_info in self._clients.items():
                if now - client_info.last_heartbeat > self.heartbeat_timeout:
                    dead_clients.append(ws_key)
                else:
                    try:
                        await client_info.websocket.send(json.dumps({"type": "ping", "timestamp": now}))
                    except Exception:
                        dead_clients.append(ws_key)

            for ws_key in dead_clients:
                self._clients.pop(ws_key, None)

    @property
    def client_count(self) -> int:
        """当前连接的客户端数量"""
        return len(self._clients)

    @property
    def push_count(self) -> int:
        """已推送的帧数"""
        return self._push_count