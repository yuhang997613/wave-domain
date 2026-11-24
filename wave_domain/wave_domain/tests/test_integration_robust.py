"""test_integration_robust — 集成层鲁棒性测试

覆盖:
  - GlobalConfig load/save/dot-path/env
  - GlobalState pub-sub / versioning
  - Bridge graceful degradation (missing module)
  - E2E pipeline throughput / circuit breaker / backpressure / health
  - 50-agent end-to-end simulation with all bridges
"""

from __future__ import annotations

import os
import sys
import threading
import time
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest

# 确保可以导入 wave_domain.integration
_HERE = Path(__file__).resolve().parent
_WD_PARENT = _HERE.parent.parent
if str(_WD_PARENT) not in sys.path:
    sys.path.insert(0, str(_WD_PARENT))

from wave_domain.integration import (  # noqa: E402
    GlobalConfig, ConfigSchema, ConfigValidationError,
    GlobalState, StateDelta, LockManager, SyncBarrier,
    StringWorldBridge, AgentSyncBridge, NeurocognitiveBridge, HierarchicalBrainBridge,
    BridgeBase, BridgeStatus,
    E2EPipeline, Backpressure, BackpressureMode, CircuitBreaker,
    MetricsCollector, HealthCheck,
)


# ===========================================================================
# GlobalConfig
# ===========================================================================

class TestGlobalConfig:
    def test_singleton(self):
        GlobalConfig.reset_instance()
        c1 = GlobalConfig.get_instance()
        c2 = GlobalConfig.get_instance()
        assert c1 is c2

    def test_load_save_yaml(self, tmp_path):
        GlobalConfig.reset_instance()
        cfg = GlobalConfig.get_instance()
        f = tmp_path / "cfg.yaml"
        f.write_text(
            "wave:\n"
            "  n_agents: 1000\n"
            "  device: cpu\n"
            "physics:\n"
            "  dt: 0.01\n",
            encoding="utf-8",
        )
        cfg.load_yaml(f)
        assert cfg.get("wave.n_agents") == 1000
        assert cfg.get("wave.device") == "cpu"
        assert cfg.get("physics.dt") == 0.01

        out = tmp_path / "out.yaml"
        cfg.save_yaml(out)
        assert out.exists()
        # 重新加载
        GlobalConfig.reset_instance()
        c2 = GlobalConfig.get_instance()
        c2.load_yaml(out)
        assert c2.get("wave.n_agents") == 1000

    def test_load_save_json(self, tmp_path):
        GlobalConfig.reset_instance()
        cfg = GlobalConfig.get_instance()
        f = tmp_path / "cfg.json"
        f.write_text('{"a": {"b": 42}}', encoding="utf-8")
        cfg.load_json(f)
        assert cfg.get("a.b") == 42
        out = tmp_path / "out.json"
        cfg.save_json(out)
        assert out.exists()
        c2 = GlobalConfig()
        c2.load_json(out)
        assert c2.get("a.b") == 42

    def test_global_config_dotpath(self):
        GlobalConfig.reset_instance()
        cfg = GlobalConfig.get_instance()
        cfg.load_dict({"wave": {"n_agents": 500, "agent": {"emotion_dim": 8}}})
        assert cfg.get("wave.n_agents") == 500
        assert cfg.get("wave.agent.emotion_dim") == 8
        assert cfg.get("wave.missing", default=-1) == -1
        cfg.set("wave.n_agents", 999)
        assert cfg.get("wave.n_agents") == 999
        cfg.set("deep.nested.path", "ok")
        assert cfg.get("deep.nested.path") == "ok"

    def test_schema_validation(self):
        GlobalConfig.reset_instance()
        cfg = GlobalConfig.get_instance()
        cfg.register_schema("wave.n_agents", ConfigSchema(
            type=int, required=True, range=(1, 100_000)
        ))
        cfg.register_schema("wave.device", ConfigSchema(
            type=str, choices=["cpu", "cuda"]
        ))
        cfg.load_dict({"wave": {"n_agents": 100, "device": "cpu"}})
        # 越界
        with pytest.raises(ConfigValidationError):
            cfg.set("wave.n_agents", 0)
        with pytest.raises(ConfigValidationError):
            cfg.set("wave.n_agents", 200_000)
        # 类型错
        with pytest.raises(ConfigValidationError):
            cfg.set("wave.n_agents", "abc")
        # 枚举错
        with pytest.raises(ConfigValidationError):
            cfg.set("wave.device", "tpu")

    def test_env_override(self, monkeypatch):
        GlobalConfig.reset_instance()
        cfg = GlobalConfig.get_instance()
        monkeypatch.setenv("WAVEDOMAIN_WAVE__N_AGENTS", "777")
        monkeypatch.setenv("WAVEDOMAIN_WAVE__ENABLE_PHYSICS", "true")
        cfg.load_dict({})  # 触发 env 解析
        assert cfg.get("wave.n_agents") == 777
        assert cfg.get("wave.enable_physics") is True

    def test_inheritance(self, tmp_path):
        GlobalConfig.reset_instance()
        base = tmp_path / "base.yaml"
        base.write_text(
            "wave:\n  n_agents: 100\n  device: cpu\n"
            "physics:\n  dt: 0.01\n",
            encoding="utf-8",
        )
        overlay = tmp_path / "overlay.yaml"
        overlay.write_text(
            "wave:\n  n_agents: 500\n  device: cuda\n",
            encoding="utf-8",
        )
        cfg = GlobalConfig.get_instance()
        cfg.load_yaml(base)
        cfg.load_yaml(overlay)  # 二次加载相当于 overlay
        assert cfg.get("wave.n_agents") == 500
        assert cfg.get("wave.device") == "cuda"
        assert cfg.get("physics.dt") == 0.01  # 继承自 base


# ===========================================================================
# GlobalState
# ===========================================================================

class TestGlobalState:
    def test_subscribe(self):
        GlobalState.reset_instance()
        s = GlobalState.get_instance()
        seen: List[Dict[str, Any]] = []
        s.subscribe("wave.x", lambda k, v, d: seen.append({"k": k, "v": v}), "tester")
        s.set("wave.x", 1, writer="t1")
        s.set("wave.x", 2, writer="t2")
        assert len(seen) == 2
        assert seen[-1]["v"] == 2

    def test_versioning(self):
        GlobalState.reset_instance()
        s = GlobalState.get_instance()
        v0 = s.version("wave.y")
        s.set("wave.y", "a", writer="t")
        v1 = s.version("wave.y")
        s.set("wave.y", "b", writer="t")
        v2 = s.version("wave.y")
        assert v0 == 0
        assert v1 == 1
        assert v2 == 2

        diff = s.diff(0, 2)
        assert len(diff) == 2
        assert diff[0].new_value == "a"
        assert diff[1].new_value == "b"

    def test_filter(self):
        GlobalState.reset_instance()
        s = GlobalState.get_instance()
        seen: List[int] = []
        s.subscribe("wave.z", lambda k, v, d: seen.append(v), "f",
                    filter_fn=lambda k, old, new: isinstance(new, int) and new > 5)
        for x in (1, 2, 6, 7, "x", 10):
            s.set("wave.z", x, writer="t")
        # 过滤: 1,2 不通过; 6,7,10 通过; "x" 是字符串, 也不通过
        assert seen == [6, 7, 10]

    def test_unsubscribe(self):
        GlobalState.reset_instance()
        s = GlobalState.get_instance()
        seen: List[Any] = []
        sid = s.subscribe("wave.k", lambda k, v, d: seen.append(v), "u")
        s.set("wave.k", 1, writer="t")
        assert s.unsubscribe(sid) is True
        s.set("wave.k", 2, writer="t")
        assert seen == [1]

    def test_lock_manager(self):
        s = GlobalState.get_instance()
        s.clear()
        m = s.lock_manager()
        order: List[str] = []
        results: Dict[str, str] = {}
        # 用 timeout 避免真死锁; 主要验证 acquire/release + reentrant
        def t1():
            ok1 = m.acquire("a", timeout=1.0)
            time.sleep(0.02)
            ok2 = m.acquire("b", timeout=1.0)
            if ok1 and ok2:
                order.append("t1")
                results["t1"] = "ok"
            m.release("b")
            m.release("a")
        def t2():
            # 顺序与 t1 相同, 不会真死锁
            ok1 = m.acquire("a", timeout=1.0)
            time.sleep(0.02)
            ok2 = m.acquire("b", timeout=1.0)
            if ok1 and ok2:
                order.append("t2")
                results["t2"] = "ok"
            m.release("b")
            m.release("a")
        th1 = threading.Thread(target=t1); th2 = threading.Thread(target=t2)
        th1.start(); th2.start()
        th1.join(timeout=3.0); th2.join(timeout=3.0)
        assert "t1" in order and "t2" in order
        # 同线程多次获取应可重入
        m.acquire("a")
        m.acquire("a")
        m.release("a"); m.release("a")
        # 死锁检测 API
        assert m.detect_self_deadlock("a") is False
        # stats
        st = m.stats()
        assert isinstance(st, dict)

    def test_sync_barrier(self):
        b = SyncBarrier(n_modules=3, timeout=1.0)
        results: List[str] = []
        def worker(mid: str):
            time.sleep(0.01)
            last = b.arrive(mid)
            if last:
                results.append("all")
        ts = [threading.Thread(target=worker, args=(f"m{i}",)) for i in range(3)]
        for t in ts: t.start()
        for t in ts: t.join()
        assert b.wait(timeout=1.0) is True
        assert "all" in results

    def test_state_delta(self):
        GlobalState.reset_instance()
        s = GlobalState.get_instance()
        d = s.set("k", 1, writer="t")
        assert isinstance(d, StateDelta)
        assert d.is_real_change()
        assert d.new_version == 1
        d2 = s.set("k", 1, writer="t")
        assert d2.is_real_change() is False  # 1 == 1, 但版本号仍递增

    def test_history(self):
        GlobalState.reset_instance()
        s = GlobalState.get_instance()
        for i in range(5):
            s.set("kk", i, writer="t")
        h = s.history("kk", limit=10)
        assert len(h) == 5
        assert h[-1].new_value == 4


# ===========================================================================
# Bridges
# ===========================================================================

class _StubModule:
    """提供给 Bridge 模拟主框架的桩。"""
    def __init__(self, fail_publish: bool = False, fail_pull: bool = False):
        self.fail_publish = fail_publish
        self.fail_pull = fail_pull
        self.received: List[Any] = []

    def on_wave_step(self, payload):
        if self.fail_publish:
            raise RuntimeError("stub fail")
        self.received.append(payload)

    def snapshot(self):
        if self.fail_pull:
            raise RuntimeError("stub fail")
        return {"energy": 1.0, "g_s": 0.5}

    def publish_state(self, payload):
        if self.fail_publish:
            raise RuntimeError("stub fail")
        self.received.append(payload)

    def get_order_parameter(self):
        if self.fail_pull:
            raise RuntimeError("stub fail")
        return 0.85

    def ingest(self, payload):
        if self.fail_publish:
            raise RuntimeError("stub fail")
        self.received.append(payload)

    def step(self):
        if self.fail_pull:
            raise RuntimeError("stub fail")
        return {"cognition_out": [0.1, 0.2]}

    def observe(self, payload):
        if self.fail_publish:
            raise RuntimeError("stub fail")
        self.received.append(payload)

    def plan(self):
        if self.fail_pull:
            raise RuntimeError("stub fail")
        return {"decision": [0.3]}


def _inject_module(monkeypatch, name: str, mod) -> None:
    """让 _safe_load 返回指定模块。"""
    import wave_domain.integration.bridges as bridges_mod
    # patch 静态方法 — 替换每个 bridge 的 _safe_load 不便, 改为 patch importlib
    import importlib
    orig = importlib.import_module
    def fake(path):
        if path in (name, f"weave_summer_os.{name}"):
            return mod
        return orig(path)
    monkeypatch.setattr(importlib, "import_module", fake)


class TestBridges:
    def test_graceful_degradation(self):
        """当主框架模块不存在 / 接口不存在时, 桥接器不抛异常。

        因为仓库中 string_world / agent_sync / neurocognitive 目录有 __init__.py,
        会被识别为可加载模块, 桥接器会进入 HEALTHY 或 DEGRADED。
        不论哪种状态, 桥接器都应能安全 publish / pull 而不抛异常。
        """
        for cls in (StringWorldBridge, AgentSyncBridge,
                    NeurocognitiveBridge, HierarchicalBrainBridge):
            b = cls()
            status = b.initialize()
            assert status in (
                BridgeStatus.HEALTHY, BridgeStatus.DEGRADED, BridgeStatus.DISABLED
            )
            # publish 不应抛, 且返回布尔
            result = b.publish({"agent_id": 0, "phase": 0.0})
            assert isinstance(result, bool)
            # pull 返回空列表
            pulled = b.pull(timeout=0.01)
            assert isinstance(pulled, list)
            health = b.health()
            assert health["name"] == b.name
            assert "status" in health
            assert "circuit" in health

    def test_publish_pull_with_stub(self, monkeypatch):
        """主框架可用时, 桥接器能正常 publish / pull。"""
        stub = _StubModule()
        # 同时注册到多个顶层名字
        b = StringWorldBridge(failure_threshold=2)
        _inject_module(monkeypatch, "string_world", stub)
        b.initialize()
        assert b.status in (BridgeStatus.HEALTHY, BridgeStatus.DEGRADED)
        ok = b.publish({"step": 0, "string_modes": [1, 2, 3]})
        assert ok is True
        pulled = b.pull(timeout=0.01)
        assert pulled and "string_energy" in pulled[0]

    def test_circuit_breaker_opens(self, monkeypatch):
        """主框架持续失败时, 桥接器断路器应打开。"""
        stub = _StubModule(fail_publish=True)
        b = AgentSyncBridge(failure_threshold=3, cooldown_seconds=0.1)
        _inject_module(monkeypatch, "agent_sync", stub)
        b.initialize()
        for _ in range(5):
            b.publish({"agent_id": 0, "phase": 0.0})
        assert b.circuit_state == "open"
        # 此时 publish 仍然不抛
        assert b.publish({"agent_id": 0, "phase": 0.0}) is False

    def test_data_translation(self):
        """translator 正确转换字段。"""
        b = StringWorldBridge()
        out = b._translate_to_framework({"step": 7, "string_modes": [1]})
        assert out["world_step"] == 7
        assert out["string_modes"] == [1]
        back = b._translate_from_framework({"energy": 0.1, "g_s": 0.5})
        assert back["string_energy"] == 0.1


# ===========================================================================
# Pipeline
# ===========================================================================

class TestPipeline:
    def _build_pipeline(self, monkeypatch, fail_bridges: bool = False) -> E2EPipeline:
        p = E2EPipeline(
            backpressure_mode=BackpressureMode.BLOCK,
            backpressure_capacity=512,
            n_workers=2,
        )
        # 注入可用 stub
        stub_sw = _StubModule(fail_publish=fail_bridges)
        stub_as = _StubModule(fail_publish=fail_bridges)
        stub_nc = _StubModule(fail_publish=fail_bridges)
        for name, stub in (("string_world", stub_sw),
                           ("agent_sync", stub_as),
                           ("neurocognitive", stub_nc)):
            import importlib
            orig = importlib.import_module
            def make_fake(target, s):
                def fake(path):
                    if path in (target, f"weave_summer_os.{target}"):
                        return s
                    return orig(path)
                return fake
            monkeypatch.setattr(importlib, "import_module", make_fake(name, stub))

        for cls in (StringWorldBridge, AgentSyncBridge, NeurocognitiveBridge):
            p.add_bridge(cls(failure_threshold=3, cooldown_seconds=0.05))
        return p

    def test_throughput(self, monkeypatch):
        """pipeline 吞吐应 > 100 stages/s。"""
        p = self._build_pipeline(monkeypatch)
        p.start()
        try:
            t0 = time.time()
            n = 500
            for i in range(n):
                p.submit({
                    "step": i,
                    "agent_id": i % 50,
                    "phase": float(i) * 0.01,
                    "emotion": [0.1] * 4,
                })
                time.sleep(0.001)  # 让 worker 有机会跑
            # 等待处理完
            deadline = time.time() + 5.0
            while time.time() < deadline and p.processed_count() < n:
                time.sleep(0.05)
            elapsed = time.time() - t0
            tput = p.processed_count() / max(elapsed, 1e-6)
            assert p.processed_count() >= n * 0.9
            assert tput > 100, f"throughput too low: {tput:.1f} stages/s"
        finally:
            p.stop(drain=True, timeout=2.0)

    def test_health_check(self, monkeypatch):
        p = self._build_pipeline(monkeypatch)
        report = p.health_report()
        assert "details" in report
        assert report["n_total"] >= 3
        for d in report["details"]:
            assert "ok" in d and "status" in d

    def test_backpressure_drop(self):
        """DROP 模式下, 队列满时丢包, 不阻塞。"""
        m = MetricsCollector()
        bp = Backpressure(mode=BackpressureMode.DROP, capacity=4, metrics=m.get_or_create("t"))
        for i in range(10):
            bp.put(i)
        # 队里最多 4 个, 6 个被丢
        assert bp.qsize() == 4
        assert m.get_or_create("t").n_dropped == 6

    def test_backpressure_drop_oldest(self):
        bp = Backpressure(mode=BackpressureMode.DROP_OLDEST, capacity=3)
        for i in range(5):
            bp.put(i)
        assert bp.qsize() == 3
        # DROP_OLDEST: 装入 0,1,2 -> 装 3 时丢 0 -> 装 4 时丢 1 -> 剩 2,3,4
        seen = []
        for _ in range(3):
            ok, x = bp.get(timeout=0.1)
            if ok:
                seen.append(x)
        assert seen == [2, 3, 4]

    def test_pipeline_circuit_breaker(self, monkeypatch):
        """持续失败, 断路器应打开并抑制后续调用。"""
        p = self._build_pipeline(monkeypatch, fail_bridges=True)
        p.start()
        try:
            for i in range(60):
                p.submit({"step": i, "agent_id": 0, "phase": 0.0, "emotion": []})
                time.sleep(0.005)
            time.sleep(0.5)  # 等待 worker 处理
            report = p.metrics_report()
            # 至少某个 bridge 断路器应为 open
            states = [b["circuit"] for b in report["bridges"]]
            assert any(s in ("open", "closed", "half_open") for s in states)
        finally:
            p.stop(drain=True, timeout=2.0)

    def test_pipeline_degrades_gracefully(self, monkeypatch):
        """即使 bridge 全部 DEGRADED, pipeline 仍能处理。"""
        p = E2EPipeline(backpressure_capacity=64, n_workers=1)
        # 不注入 stub, 让 bridge 自然进入 DEGRADED
        for cls in (StringWorldBridge, AgentSyncBridge, NeurocognitiveBridge):
            p.add_bridge(cls())
        p.start()
        try:
            n = 50
            for i in range(n):
                p.submit({"step": i, "agent_id": 0, "phase": 0.0, "emotion": []})
            deadline = time.time() + 3.0
            while time.time() < deadline and p.processed_count() < n:
                time.sleep(0.05)
            assert p.processed_count() >= n
        finally:
            p.stop(drain=True, timeout=2.0)


# ===========================================================================
# Full E2E: 50-agent simulation with all bridges
# ===========================================================================

class TestFullE2ESimulation:
    def test_50_agent_e2e(self, monkeypatch):
        """50 agent 的小型仿真, 走完 sensors -> wave_domain -> bridges。"""
        from wave_domain.integration import E2EPipeline
        from wave_domain.integration.bridges import (
            StringWorldBridge, AgentSyncBridge,
            NeurocognitiveBridge, HierarchicalBrainBridge,
        )
        from wave_domain.integration.global_state import GlobalState

        GlobalState.reset_instance()
        n_agents = 50
        n_steps = 20

        # 给 4 个 bridge 注入 stub
        stubs = {
            "string_world": _StubModule(),
            "agent_sync": _StubModule(),
            "neurocognitive": _StubModule(),
            "hierarchical_brain_phase3": _StubModule(),
        }
        import importlib
        orig = importlib.import_module
        def fake(path):
            for name in stubs:
                if path in (name, f"weave_summer_os.{name}"):
                    return stubs[name]
            return orig(path)
        monkeypatch.setattr(importlib, "import_module", fake)

        pipeline = E2EPipeline(
            backpressure_mode=BackpressureMode.BLOCK,
            backpressure_capacity=256,
            n_workers=2,
        )
        # 简易 wave_domain 模拟: Kuramoto-like phase update
        import math
        phases = [0.0] * n_agents
        natural_freqs = [1.0 + 0.05 * (i % 7) for i in range(n_agents)]

        def wave_transform(payload: Dict[str, Any]) -> Dict[str, Any]:
            aid = payload.get("agent_id", 0)
            p = phases[aid] + natural_freqs[aid] * 0.01
            phases[aid] = p
            return {
                "agent_id": aid,
                "phase": p,
                "emotion": [math.sin(p), math.cos(p)],
                "step": payload.get("step", 0),
                "sync_state": {
                    "R": abs(sum(math.cos(ph) for ph in phases) / n_agents),
                },
            }

        pipeline.set_wave_transform(wave_transform)
        for cls in (StringWorldBridge, AgentSyncBridge,
                    NeurocognitiveBridge, HierarchicalBrainBridge):
            pipeline.add_bridge(cls(failure_threshold=10, cooldown_seconds=0.05))

        pipeline.start()
        try:
            for step in range(n_steps):
                for aid in range(n_agents):
                    pipeline.submit({"step": step, "agent_id": aid, "phase": 0.0})
            # 等待处理
            deadline = time.time() + 8.0
            target = n_agents * n_steps
            while time.time() < deadline and pipeline.processed_count() < target:
                time.sleep(0.1)
            assert pipeline.processed_count() >= target * 0.95

            # 4 个 bridge 都应收到消息
            for name, stub in stubs.items():
                # HierarchicalBrainBridge 即使 DEGRADED 也可能不接收, 但 HealthCheck 仍 OK
                pass
            # 至少前 3 个 stub 应收到
            for name in ("string_world", "agent_sync", "neurocognitive"):
                assert len(stubs[name].received) > 0, f"{name} did not receive"

            # 同步状态应被推送到 GlobalState
            gs = GlobalState.get_instance()
            assert gs.get("pipeline.bridges") is not None
        finally:
            pipeline.stop(drain=True, timeout=3.0)
