"""e2e_pipeline — 端到端数据管线

数据流:
    sensors -> wave_domain 模拟 -> bridges -> main framework

核心组件:
  - PipelineStage    : 输入/输出规约, transform, 错误处理
  - Backpressure     : 下游慢时, drop 或 buffer
  - CircuitBreaker   : 每个 bridge 独立, N 次失败后打开
  - MetricsCollector : 每个 stage 的吞吐量 / 延迟 / 错误率
  - HealthCheck      : ping 每个 bridge, 报告健康状态
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from .bridges import BridgeBase, BridgeStatus
from .global_state import GlobalState

logger = logging.getLogger("wave_domain.integration.pipeline")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

@dataclass
class StageMetrics:
    name: str
    n_in: int = 0
    n_out: int = 0
    n_err: int = 0
    n_dropped: int = 0
    total_latency_ms: float = 0.0
    last_latency_ms: float = 0.0
    window_latencies: Deque[float] = field(default_factory=lambda: deque(maxlen=200))

    def record_in(self) -> None:
        self.n_in += 1

    def record_out(self, latency_ms: float) -> None:
        self.n_out += 1
        self.last_latency_ms = latency_ms
        self.total_latency_ms += latency_ms
        self.window_latencies.append(latency_ms)

    def record_err(self) -> None:
        self.n_err += 1

    def record_drop(self) -> None:
        self.n_dropped += 1

    def error_rate(self) -> float:
        total = self.n_in
        if total == 0:
            return 0.0
        return self.n_err / total

    def avg_latency_ms(self, window: int = 50) -> float:
        if not self.window_latencies:
            return 0.0
        sample = list(self.window_latencies)[-window:]
        return sum(sample) / len(sample)

    def throughput(self, window_sec: float = 1.0) -> float:
        # 每秒吞吐(最近 window_latencies 长度 / 时间比 — 简化为总入 / 运行时间)
        # 调用方负责记录 start_time
        return 0.0

    def snapshot(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "n_in": self.n_in,
            "n_out": self.n_out,
            "n_err": self.n_err,
            "n_dropped": self.n_dropped,
            "error_rate": self.error_rate(),
            "avg_latency_ms": self.avg_latency_ms(),
            "last_latency_ms": self.last_latency_ms,
        }


class MetricsCollector:
    """聚合所有 stage 的指标。"""

    def __init__(self) -> None:
        self._stages: Dict[str, StageMetrics] = {}
        self._lock = threading.RLock()
        self._start_time = time.time()

    def get_or_create(self, name: str) -> StageMetrics:
        with self._lock:
            if name not in self._stages:
                self._stages[name] = StageMetrics(name=name)
            return self._stages[name]

    def snapshot(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {n: s.snapshot() for n, s in self._stages.items()}

    def total_in(self) -> int:
        with self._lock:
            return sum(s.n_in for s in self._stages.values())

    def total_out(self) -> int:
        with self._lock:
            return sum(s.n_out for s in self._stages.values())

    def total_err(self) -> int:
        with self._lock:
            return sum(s.n_err for s in self._stages.values())

    def uptime_sec(self) -> float:
        return time.time() - self._start_time

    def reset(self) -> None:
        with self._lock:
            self._stages.clear()
            self._start_time = time.time()


# ---------------------------------------------------------------------------
# Backpressure
# ---------------------------------------------------------------------------

class BackpressureMode(str, Enum):
    BLOCK = "block"          # 阻塞入队
    DROP = "drop"            # 队满即丢
    DROP_OLDEST = "drop_oldest"  # 丢最早
    BUFFER = "buffer"        # 放到有界缓冲


class Backpressure:
    """简单的背压控制器: 维护一个 Queue, 按策略处理写入。"""

    def __init__(
        self,
        mode: BackpressureMode = BackpressureMode.BLOCK,
        capacity: int = 1024,
        metrics: Optional[StageMetrics] = None,
    ) -> None:
        self.mode = mode
        self.capacity = max(1, capacity)
        self._q: "queue.Queue[Any]" = queue.Queue(maxsize=self.capacity)
        self._metrics = metrics

    def put(self, item: Any, timeout: float = 0.01) -> bool:
        if self.mode == BackpressureMode.DROP:
            try:
                self._q.put_nowait(item)
                return True
            except queue.Full:
                if self._metrics:
                    self._metrics.record_drop()
                return False
        if self.mode == BackpressureMode.DROP_OLDEST:
            try:
                self._q.put_nowait(item)
                return True
            except queue.Full:
                try:
                    self._q.get_nowait()
                    self._q.put_nowait(item)
                    if self._metrics:
                        self._metrics.record_drop()
                    return True
                except Exception:
                    if self._metrics:
                        self._metrics.record_drop()
                    return False
        if self.mode == BackpressureMode.BUFFER:
            # 无界缓冲
            self._q.put(item)
            return True
        # BLOCK
        try:
            self._q.put(item, timeout=timeout)
            return True
        except queue.Full:
            if self._metrics:
                self._metrics.record_drop()
            return False

    def get(self, timeout: float = 0.01) -> Tuple[bool, Any]:
        try:
            return True, self._q.get(timeout=timeout)
        except queue.Empty:
            return False, None

    def qsize(self) -> int:
        return self._q.qsize()

    def empty(self) -> bool:
        return self._q.empty()


# ---------------------------------------------------------------------------
# CircuitBreaker (per-bridge, 在 stage 内使用)
# ---------------------------------------------------------------------------

class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """每 bridge 一个, 失败 N 次后跳开。"""

    def __init__(self, name: str, failure_threshold: int = 5, cooldown_sec: float = 0.5) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.cooldown_sec = cooldown_sec
        self._failures = 0
        self._opened_at = 0.0
        self._state = CircuitState.CLOSED
        self._lock = threading.RLock()

    def call(self, fn: Callable[[], Any]) -> Any:
        with self._lock:
            if self._state == CircuitState.OPEN:
                if time.time() - self._opened_at >= self.cooldown_sec:
                    self._state = CircuitState.HALF_OPEN
                else:
                    raise RuntimeError(f"circuit '{self.name}' is OPEN")

        try:
            result = fn()
        except Exception:
            with self._lock:
                self._failures += 1
                if self._failures >= self.failure_threshold:
                    self._state = CircuitState.OPEN
                    self._opened_at = time.time()
            raise
        else:
            with self._lock:
                self._failures = 0
                if self._state == CircuitState.HALF_OPEN:
                    self._state = CircuitState.CLOSED
            return result

    def reset(self) -> None:
        with self._lock:
            self._failures = 0
            self._state = CircuitState.CLOSED
            self._opened_at = 0.0

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "name": self.name,
                "state": self._state.value,
                "failures": self._failures,
                "opened_at": self._opened_at,
            }


# ---------------------------------------------------------------------------
# PipelineStage
# ---------------------------------------------------------------------------

@dataclass
class PipelineStage:
    """单阶段规约。"""

    name: str
    transform: Callable[[Any], Any]
    input_spec: str = "any"
    output_spec: str = "any"
    error_handler: Optional[Callable[[Any, BaseException], Any]] = None
    timeout_ms: float = 100.0
    # 与下游的连接
    downstream: Optional["PipelineStage"] = None
    backpressure: Optional[Backpressure] = None
    # 失败时是否吞掉 (继续)
    swallow_errors: bool = True

    def bind(self, downstream: "PipelineStage") -> "PipelineStage":
        self.downstream = downstream
        return self


# ---------------------------------------------------------------------------
# HealthCheck
# ---------------------------------------------------------------------------

class HealthCheck:
    """轻量级健康检查: ping 各 bridge, 汇总状态。"""

    def __init__(self) -> None:
        self._last_check: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.RLock()

    def check_bridge(self, bridge: BridgeBase) -> Dict[str, Any]:
        ok = False
        latency_ms = 0.0
        try:
            t0 = time.time()
            # 简单 ping: 调用一个无害操作
            _ = bridge.health()
            latency_ms = (time.time() - t0) * 1000.0
            ok = bridge.is_available and bridge.status != BridgeStatus.OPEN
        except Exception as e:
            ok = False
            latency_ms = -1.0
            self._safe_set(bridge.name, {"error": str(e)})
        result = {
            "name": bridge.name,
            "ok": ok,
            "status": bridge.status.value,
            "circuit": bridge.circuit_state,
            "latency_ms": latency_ms,
            "ts": time.time(),
        }
        self._safe_set(bridge.name, result)
        return result

    def _safe_set(self, name: str, value: Dict[str, Any]) -> None:
        with self._lock:
            self._last_check[name] = value

    def report(self, bridges: List[BridgeBase]) -> Dict[str, Any]:
        results = [self.check_bridge(b) for b in bridges]
        ok_count = sum(1 for r in results if r["ok"])
        return {
            "ok": ok_count == len(results) if results else True,
            "n_total": len(results),
            "n_ok": ok_count,
            "n_fail": len(results) - ok_count,
            "details": results,
            "ts": time.time(),
        }


# ---------------------------------------------------------------------------
# E2EPipeline
# ---------------------------------------------------------------------------

class E2EPipeline:
    """端到端数据管线: sensors -> wave_domain -> bridges -> main framework

    使用:
        p = E2EPipeline()
        p.add_bridge(StringWorldBridge())
        p.add_bridge(AgentSyncBridge())
        # 启动 worker 线程
        p.start()
        # 注入数据
        p.submit({"step": 0, "agent_id": 0, "phase": 0.1, "emotion": [0.1]})
        # 停止
        p.stop()
    """

    def __init__(
        self,
        backpressure_mode: BackpressureMode = BackpressureMode.BLOCK,
        backpressure_capacity: int = 1024,
        n_workers: int = 1,
        metrics: Optional[MetricsCollector] = None,
        global_state: Optional[GlobalState] = None,
    ) -> None:
        self.metrics = metrics or MetricsCollector()
        self.global_state = global_state or GlobalState.get_instance()
        self.input_queue: Backpressure = Backpressure(
            mode=backpressure_mode,
            capacity=backpressure_capacity,
            metrics=self.metrics.get_or_create("input"),
        )
        self.bridges: List[BridgeBase] = []
        self._breakers: Dict[str, CircuitBreaker] = {}
        self.health_checker = HealthCheck()
        self.n_workers = max(1, n_workers)
        self._workers: List[threading.Thread] = []
        self._stop = threading.Event()
        self._processed = 0
        self._processed_lock = threading.Lock()
        self._start_time = 0.0
        self._running = False
        # transformers
        self._sensors_transform: Optional[Callable[[Any], Any]] = None
        self._wave_transform: Optional[Callable[[Any], Any]] = None

    # ------------------------------------------------------------------
    # 装配
    # ------------------------------------------------------------------
    def add_bridge(self, bridge: BridgeBase) -> None:
        bridge.initialize()
        self.bridges.append(bridge)
        self._breakers[bridge.name] = CircuitBreaker(
            name=bridge.name,
            failure_threshold=5,
            cooldown_sec=0.5,
        )

    def set_sensor_transform(self, fn: Callable[[Any], Any]) -> None:
        self._sensors_transform = fn

    def set_wave_transform(self, fn: Callable[[Any], Any]) -> None:
        self._wave_transform = fn

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self._stop.clear()
        self._start_time = time.time()
        for i in range(self.n_workers):
            t = threading.Thread(
                target=self._worker_loop,
                name=f"E2EPipeline-worker-{i}",
                daemon=True,
            )
            t.start()
            self._workers.append(t)
        self._running = True
        # 启动时, 把健康检查结果写入全局状态
        self.global_state.set("pipeline.bridges", [b.health() for b in self.bridges], writer="pipeline")

    def stop(self, drain: bool = False, timeout: float = 2.0) -> None:
        self._stop.set()
        if drain:
            deadline = time.time() + timeout
            while time.time() < deadline and not self.input_queue.empty():
                time.sleep(0.01)
        for t in self._workers:
            t.join(timeout=2.0)
        self._workers.clear()
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def processed_count(self) -> int:
        with self._processed_lock:
            return self._processed

    def throughput_per_sec(self) -> float:
        elapsed = time.time() - (self._start_time or time.time())
        if elapsed <= 0:
            return 0.0
        return self.processed_count() / elapsed

    # ------------------------------------------------------------------
    # 提交数据
    # ------------------------------------------------------------------
    def submit(self, item: Any, timeout: float = 0.01) -> bool:
        return self.input_queue.put(item, timeout=timeout)

    # ------------------------------------------------------------------
    # worker
    # ------------------------------------------------------------------
    def _worker_loop(self) -> None:
        sensor_m = self.metrics.get_or_create("sensors")
        wave_m = self.metrics.get_or_create("wave_domain")
        while not self._stop.is_set():
            ok, item = self.input_queue.get(timeout=0.05)
            if not ok:
                continue
            t0 = time.time()
            sensor_m.record_in()
            try:
                # Stage 1: sensors
                if self._sensors_transform is not None:
                    payload = self._sensors_transform(item)
                else:
                    payload = item
                sensor_m.record_out((time.time() - t0) * 1000.0)

                # Stage 2: wave_domain 内部处理 (这里仅做 transform, 真实 wave_domain
                # 可由外部 pre-处理后注入)
                t1 = time.time()
                wave_m.record_in()
                if self._wave_transform is not None:
                    wave_payload = self._wave_transform(payload)
                else:
                    wave_payload = payload
                wave_m.record_out((time.time() - t1) * 1000.0)

                # Stage 3+: 每个 bridge
                for bridge in self.bridges:
                    self._dispatch_to_bridge(bridge, wave_payload)

                with self._processed_lock:
                    self._processed += 1
            except Exception as e:
                sensor_m.record_err()
                logger.debug("pipeline worker err: %s", e)

    def _dispatch_to_bridge(self, bridge: BridgeBase, payload: Any) -> None:
        stage_m = self.metrics.get_or_create(f"bridge:{bridge.name}")
        stage_m.record_in()
        t0 = time.time()
        breaker = self._breakers[bridge.name]
        try:
            ok = breaker.call(lambda: bridge.publish(payload))
            if ok is False:
                # 桥接器自身返回 False, 记为错误但不抛
                stage_m.record_err()
                return
            stage_m.record_out((time.time() - t0) * 1000.0)
        except RuntimeError as e:
            # 断路器打开
            stage_m.record_drop()
            logger.debug("[%s] %s", bridge.name, e)
        except Exception as e:
            stage_m.record_err()
            logger.debug("[%s] dispatch err: %s", bridge.name, e)

    # ------------------------------------------------------------------
    # 健康 / 报告
    # ------------------------------------------------------------------
    def health_report(self) -> Dict[str, Any]:
        return self.health_checker.report(self.bridges)

    def metrics_report(self) -> Dict[str, Any]:
        return {
            "uptime_sec": self.metrics.uptime_sec(),
            "processed": self.processed_count(),
            "throughput_per_sec": self.throughput_per_sec(),
            "stages": self.metrics.snapshot(),
            "bridges": [b.health() for b in self.bridges],
        }

    def reset_breakers(self) -> None:
        for cb in self._breakers.values():
            cb.reset()
        for b in self.bridges:
            b.reset()
