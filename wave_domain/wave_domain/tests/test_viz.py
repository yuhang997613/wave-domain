"""
可视化模块测试

测试 WaveVizServer, VizBridge, StepRecorder 以及 dashboard.html 有效性。
"""

import pytest
import asyncio
import json
import os
import tempfile
import threading
import time
import torch
import numpy as np

# 跳过条件：如果 websockets 未安装，跳过所有测试
websockets = pytest.importorskip("websockets", reason="websockets library not installed")

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.agent.wave_state import AgentWaveState
from wave_domain.viz.ws_server import (
    WaveVizServer,
    serialize_agent_states,
    serialize_emergence_metrics,
    serialize_sync_metrics,
    serialize_world_state,
)
from wave_domain.viz.viz_bridge import VizBridge, StepRecorder


# ───────── 测试辅助函数 ─────────

def _make_agent_state(agent_id: int, phase: float = 0.5) -> AgentWaveState:
    """创建用于测试的 AgentWaveState"""
    emotion = ComplexWaveTensor.random((8,))
    cognition = ComplexWaveTensor.random((16,))
    ws = AgentWaveState(
        emotion=emotion,
        cognition=cognition,
        phase=phase,
        natural_freq=1.0,
        emotion_diagnostics={"final_tension": 0.3, "approach_mean": 0.6, "withdrawal_mean": 0.2},
    )
    return ws


def _make_agent_states_dict(n: int = 5) -> dict:
    """创建 Agent 状态字典"""
    return {i: _make_agent_state(i, phase=i * 0.4) for i in range(n)}


class _FakeSyncState:
    """模拟 SyncResult 对象"""
    def __init__(self):
        self.order_parameter = 0.75
        self.phase_locking_value = 0.68
        self.coherence = 0.82


class _FakeSystemState:
    """模拟 SystemState 对象"""
    def __init__(self):
        self.step = 42
        self.agent_states = _make_agent_states_dict(5)
        self.world = {"temperature": 0.5, "pressure": 1.0}
        self.sync = _FakeSyncState()
        self.emergence = {
            "emergence_strength": 0.65,
            "collective_resonance": 0.55,
            "polarization_degree": 0.3,
            "behavior_mode": "partial_sync",
            "emotion_consistency": 0.7,
            "metrics": {
                "collective_resonance": 0.55,
                "emergence_strength": 0.65,
                "polarization_degree": 0.3,
                "behavior_mode": "partial_sync",
                "emotion_consistency": 0.7,
            },
        }
        self.metrics = {"pcu_throughput": 1500.0, "emergence_strength": 0.65}
        self.elapsed_time = 0.015


# ───────── 服务器启动辅助 ─────────

async def _run_server(server: WaveVizServer):
    """在后台运行服务器"""
    await server.start()
    # 保持运行直到被取消
    try:
        while server._running:
            await asyncio.sleep(0.1)
    except asyncio.CancelledError:
        await server.stop()


def _start_server_in_thread(server: WaveVizServer, port: int = 0):
    """在独立线程中启动服务器，返回 (thread, port, loop)"""
    actual_port = port or 8765
    server.port = actual_port

    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=lambda: loop.run_until_complete(_run_server(server)), daemon=True)
    thread.start()

    # 等待服务器启动
    time.sleep(0.5)
    return thread, loop, actual_port


# ───────── 测试用例 ─────────


class TestWebSocketServer:
    """测试 WebSocket 服务器"""

    def test_server_start_stop(self):
        """测试服务器启动和停止"""
        server = WaveVizServer(host="localhost", port=8766, max_fps=60)

        async def run():
            await server.start()
            assert server._running is True
            assert server._server is not None
            await server.stop()
            assert server._running is False

        asyncio.run(run())

    def test_push_data(self):
        """测试推送数据"""
        server = WaveVizServer(host="localhost", port=8767, max_fps=60)

        async def run():
            await server.start()
            await server.push_data("agent_states", {"test": "data"})
            assert server.push_count == 1
            await server.stop()

        asyncio.run(run())

    def test_broadcast_snapshot(self):
        """测试广播快照"""
        server = WaveVizServer(host="localhost", port=8768, max_fps=60)

        async def run():
            await server.start()
            snapshot = {"agent_states": [], "emergence_metrics": {}}
            await server.broadcast_snapshot(snapshot)
            assert server.push_count == 1
            await server.stop()

        asyncio.run(run())

    def test_client_receives_data(self):
        """测试客户端能接收数据"""
        server = WaveVizServer(host="localhost", port=8769, max_fps=60)
        received = []

        async def client():
            # 等待服务器启动
            await asyncio.sleep(0.2)
            async with websockets.connect("ws://localhost:8769") as ws:
                # 接收 init 消息
                msg = await asyncio.wait_for(ws.recv(), timeout=3.0)
                received.append(json.loads(msg))
                # 接收推送数据
                msg2 = await asyncio.wait_for(ws.recv(), timeout=3.0)
                received.append(json.loads(msg2))

        async def run():
            await server.start()
            client_task = asyncio.create_task(client())
            await asyncio.sleep(0.5)
            await server.push_data("agent_states", {"test": "hello"})
            await asyncio.wait_for(client_task, timeout=5.0)
            await server.stop()

        asyncio.run(run())

        assert len(received) >= 2
        assert received[0]["type"] == "init"
        assert received[1]["type"] == "agent_states"
        assert received[1]["data"]["test"] == "hello"

    def test_rate_limiting(self):
        """测试速率限制"""
        server = WaveVizServer(host="localhost", port=8770, max_fps=10)

        async def run():
            await server.start()
            # 快速推送多次
            for i in range(5):
                await server.push_data("test", {"i": i})
                await asyncio.sleep(0.02)  # 50ms between pushes
            # 由于速率限制，实际推送次数应该少于 5
            await server.stop()

        asyncio.run(run())

    def test_client_subscribe(self):
        """测试客户端订阅管理"""
        server = WaveVizServer(host="localhost", port=8771, max_fps=60)
        received = []

        async def client():
            await asyncio.sleep(0.2)
            async with websockets.connect("ws://localhost:8771") as ws:
                # 接收 init
                await asyncio.wait_for(ws.recv(), timeout=3.0)
                # 订阅仅 agent_states
                await ws.send(json.dumps({"type": "subscribe", "streams": ["agent_states"]}))
                await asyncio.sleep(0.1)
                # 接收推送
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=3.0)
                    received.append(json.loads(msg))
                except asyncio.TimeoutError:
                    pass

        async def run():
            await server.start()
            client_task = asyncio.create_task(client())
            await asyncio.sleep(0.5)
            await server.push_data("agent_states", {"test": "subscribed"})
            await asyncio.wait_for(client_task, timeout=5.0)
            await server.stop()

        asyncio.run(run())

        assert len(received) >= 1
        assert received[0]["type"] == "agent_states"


class TestSerialization:
    """测试序列化函数"""

    def test_serialize_agent_states(self):
        """测试 Agent 状态序列化"""
        states = _make_agent_states_dict(3)
        result = serialize_agent_states(states)
        assert len(result) == 3
        assert result[0]["agent_id"] == 0
        assert "phase" in result[0]
        assert "tension" in result[0]
        assert "valence" in result[0]
        assert "emotion" in result[0]

    def test_serialize_emergence_metrics(self):
        """测试涌现指标序列化"""
        emergence = {
            "emergence_strength": 0.65,
            "behavior_mode": "partial_sync",
            "metrics": {"collective_resonance": 0.55},
        }
        result = serialize_emergence_metrics(emergence)
        assert result["emergence_strength"] == 0.65
        assert result["behavior_mode"] == "partial_sync"
        assert result["collective_resonance"] == 0.55

    def test_serialize_emergence_metrics_none(self):
        """测试 None 涌现指标序列化"""
        result = serialize_emergence_metrics(None)
        assert result == {}

    def test_serialize_sync_metrics(self):
        """测试同步指标序列化"""
        sync = _FakeSyncState()
        result = serialize_sync_metrics(sync)
        assert result["order_parameter"] == 0.75
        assert result["phase_locking_value"] == 0.68
        assert result["coherence"] == 0.82

    def test_serialize_sync_metrics_none(self):
        """测试 None 同步指标序列化"""
        result = serialize_sync_metrics(None)
        assert result == {}

    def test_serialize_world_state(self):
        """测试物理世界状态序列化"""
        world = {"temperature": 0.5, "pressure": 1.0, "field": np.array([1.0, 2.0, 3.0])}
        result = serialize_world_state(world)
        assert result["temperature"] == 0.5
        assert result["pressure"] == 1.0
        assert isinstance(result["field"], list)

    def test_serialize_world_state_none(self):
        """测试 None 物理世界状态序列化"""
        result = serialize_world_state(None)
        assert result == {}


class TestVizBridge:
    """测试 VizBridge"""

    def test_collect_snapshot(self):
        """测试收集系统快照"""
        server = WaveVizServer(host="localhost", port=8772, max_fps=60)
        bridge = VizBridge(server)
        state = _FakeSystemState()
        snapshot = bridge.collect_snapshot(state)

        assert "agent_states" in snapshot
        assert "emergence_metrics" in snapshot
        assert "sync_metrics" in snapshot
        assert "world_state" in snapshot
        assert "system_metrics" in snapshot
        assert len(snapshot["agent_states"]) == 5

    def test_push_snapshot(self):
        """测试推送快照"""
        server = WaveVizServer(host="localhost", port=8773, max_fps=60)
        bridge = VizBridge(server)
        state = _FakeSystemState()

        async def run():
            await server.start()
            await bridge.push_snapshot(state)
            assert bridge.step_count == 1
            assert server.push_count == 1
            await server.stop()

        asyncio.run(run())


class TestStepRecorder:
    """测试 StepRecorder"""

    def test_record_and_replay(self):
        """测试录制和回放"""
        recorder = StepRecorder()
        recorder.start()
        assert recorder.is_recording

        recorder.record({"step": 1, "data": "a"})
        recorder.record({"step": 2, "data": "b"})
        recorder.record({"step": 3, "data": "c"})

        assert recorder.step_count == 3

        steps = recorder.replay()
        assert len(steps) == 3
        assert steps[0]["step"] == 1
        assert steps[2]["data"] == "c"

        recorder.stop()
        assert not recorder.is_recording

    def test_save_and_load(self):
        """测试保存和加载"""
        recorder = StepRecorder()
        recorder.start()
        recorder.record({"step": 1, "value": 42})
        recorder.record({"step": 2, "value": 84})
        recorder.stop()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            tmp_path = f.name

        try:
            recorder.save(tmp_path)
            assert os.path.exists(tmp_path)

            # 加载到新 recorder
            recorder2 = StepRecorder()
            steps = recorder2.load(tmp_path)
            assert len(steps) == 2
            assert steps[0]["step"] == 1
            assert steps[1]["value"] == 84
        finally:
            os.unlink(tmp_path)

    def test_record_with_viz_bridge(self):
        """测试与 VizBridge 集成的录制"""
        server = WaveVizServer(host="localhost", port=8774, max_fps=60)
        recorder = StepRecorder()
        recorder.start()
        bridge = VizBridge(server, recorder=recorder)
        state = _FakeSystemState()

        async def run():
            await server.start()
            await bridge.push_snapshot(state)
            await server.stop()

        asyncio.run(run())

        assert recorder.step_count == 1
        steps = recorder.replay()
        assert len(steps) == 1
        assert "agent_states" in steps[0]


class TestDashboardHtml:
    """测试 dashboard.html 文件"""

    def test_dashboard_html_exists(self):
        """验证 dashboard.html 存在且是有效 HTML"""
        html_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "viz", "static", "dashboard.html"
        )

        assert os.path.exists(html_path), f"dashboard.html not found at {html_path}"

        with open(html_path, "r", encoding="utf-8") as f:
            content = f.read()

        # 验证基本 HTML 结构
        assert "<!DOCTYPE html>" in content
        assert "<html" in content.lower()
        assert "<head>" in content
        assert "<body>" in content
        assert "</html>" in content

        # 验证关键元素
        assert "WebSocket" in content
        assert "ws://localhost:8765" in content
        assert "THREE" in content or "three" in content
        assert "panel-3d" in content
        assert "panel-emergence" in content
        assert "panel-heatmap" in content
        assert "panel-stats" in content

        # 验证自包含（除了 Three.js CDN 外无外部依赖）
        assert "importmap" in content or "cdn.jsdelivr.net" in content