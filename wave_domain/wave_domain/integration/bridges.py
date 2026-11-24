"""bridges — 主框架各子系统的桥接器

每个 Bridge 都包含三件套:
  - data translator : wave_domain 数据格式 <-> 主框架数据格式
  - event router    : 主框架事件 -> wave_domain 状态变更
  - circuit breaker : 失败 N 次后短路, 保护 wave_domain

所有 Bridge 对缺失的主框架模块都具备 graceful degradation:
  - 模块不存在时不抛异常
  - 调用失败时返回 None / 记录日志 / 触发断路器
  - 即使主框架不可用, wave_domain 仍可继续运行
"""

from __future__ import annotations

import abc
import importlib
import logging
import sys
import time
import traceback
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# 让本文件能找到 WeaveSummer 顶层目录的模块
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_WS_OS = _REPO_ROOT / "weave_summer_os"
# 把 weave_summer_os 的父目录加入 sys.path, 这样能 import "string_world" / "agent_sync" / "neurocognitive"
if _REPO_ROOT.exists() and str(_REPO_ROOT) not in sys.path:
    pass  # already added
# 同时把 weave_summer_os 自身也加入 (用于 import weave_summer_os.string_world)
if _WS_OS.exists() and str(_WS_OS) not in sys.path:
    sys.path.insert(0, str(_WS_OS))

logger = logging.getLogger("wave_domain.integration.bridges")


# ---------------------------------------------------------------------------
# 状态枚举 & 计数器
# ---------------------------------------------------------------------------

class BridgeStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    OPEN = "open"           # 断路器跳开
    DISABLED = "disabled"   # 主框架模块未找到
    UNKNOWN = "unknown"


@dataclass
class BridgeCircuitBreaker:
    """简单断路器: 连续 N 次失败 -> OPEN, cooldown 后转 HALF_OPEN, 成功一次后恢复。"""

    failure_threshold: int = 5
    cooldown_seconds: float = 1.0
    _failures: int = 0
    _opened_at: float = 0.0
    _state: str = "closed"  # closed / open / half_open

    def call(self, fn: Callable[[], Any]) -> Any:
        if self._state == "open":
            if time.time() - self._opened_at >= self.cooldown_seconds:
                self._state = "half_open"
            else:
                raise RuntimeError("circuit breaker is OPEN")
        try:
            result = fn()
        except Exception:
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._state = "open"
                self._opened_at = time.time()
            raise
        else:
            self._failures = 0
            if self._state == "half_open":
                self._state = "closed"
            return result

    def reset(self) -> None:
        self._failures = 0
        self._opened_at = 0.0
        self._state = "closed"

    @property
    def state(self) -> str:
        return self._state

    @property
    def failure_count(self) -> int:
        return self._failures


# ---------------------------------------------------------------------------
# 基类
# ---------------------------------------------------------------------------

class BridgeBase(abc.ABC):
    """所有桥接器基类。

    子类需实现:
      - `name` 属性
      - `_load_module()` : 尝试导入主框架模块
      - `_translate_to_framework(payload)` : wave_domain -> framework
      - `_translate_from_framework(payload)` : framework -> wave_domain
      - `publish(event)` : 向主框架发送事件
      - `pull(timeout)` : 从主框架拉取数据
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        cooldown_seconds: float = 1.0,
        enabled: bool = True,
    ) -> None:
        self._cb = BridgeCircuitBreaker(
            failure_threshold=failure_threshold,
            cooldown_seconds=cooldown_seconds,
        )
        self._enabled = enabled
        self._status = BridgeStatus.UNKNOWN
        self._module = None
        self._module_error: Optional[str] = None
        self._last_event_at = 0.0
        self._n_published = 0
        self._n_received = 0
        self._n_failures = 0
        self._event_log: List[Dict[str, Any]] = []
        self._event_log_limit = 100

    # ------------------------------------------------------------------
    # 抽象接口
    # ------------------------------------------------------------------
    @property
    @abc.abstractmethod
    def name(self) -> str: ...

    @abc.abstractmethod
    def _load_module(self) -> Any: ...

    @abc.abstractmethod
    def _translate_to_framework(self, payload: Any) -> Any: ...

    @abc.abstractmethod
    def _translate_from_framework(self, payload: Any) -> Any: ...

    @abc.abstractmethod
    def publish(self, event: Dict[str, Any]) -> bool: ...

    @abc.abstractmethod
    def pull(self, timeout: float = 0.0) -> List[Dict[str, Any]]: ...

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------
    def initialize(self) -> BridgeStatus:
        """尝试加载主框架模块, 失败时进入 DISABLED/DEGRADED。"""
        if not self._enabled:
            self._status = BridgeStatus.DISABLED
            return self._status
        try:
            self._module = self._cb.call(self._load_module)
            if self._module is None:
                self._status = BridgeStatus.DEGRADED
            else:
                self._status = BridgeStatus.HEALTHY
        except Exception as e:
            self._module_error = f"{type(e).__name__}: {e}"
            self._status = BridgeStatus.DEGRADED
            logger.warning("[%s] module load failed: %s", self.name, self._module_error)
        return self._status

    @property
    def status(self) -> BridgeStatus:
        if self._cb.state == "open":
            return BridgeStatus.OPEN
        return self._status

    @property
    def circuit_state(self) -> str:
        return self._cb.state

    @property
    def is_available(self) -> bool:
        return self._enabled and self._status in (BridgeStatus.HEALTHY, BridgeStatus.DEGRADED)

    def health(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "circuit": self._cb.state,
            "module_error": self._module_error,
            "n_published": self._n_published,
            "n_received": self._n_received,
            "n_failures": self._n_failures,
            "last_event_at": self._last_event_at,
        }

    # ------------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------------
    def _safe_load(self, module_path: str) -> Any:
        """动态导入模块; 失败时返回 None。"""
        try:
            return importlib.import_module(module_path)
        except Exception as e:
            self._module_error = f"import {module_path} failed: {type(e).__name__}: {e}"
            return None

    def _record_event(self, direction: str, payload: Any, ok: bool, error: str = "") -> None:
        self._last_event_at = time.time()
        self._event_log.append({
            "direction": direction,
            "ok": ok,
            "error": error,
            "ts": self._last_event_at,
            "payload_type": type(payload).__name__,
        })
        if len(self._event_log) > self._event_log_limit:
            self._event_log = self._event_log[-self._event_log_limit:]

    def _handle_failure(self, op: str, exc: BaseException) -> None:
        self._n_failures += 1
        logger.debug("[%s] %s failed: %s\n%s", self.name, op, exc, traceback.format_exc())

    def reset(self) -> None:
        self._cb.reset()
        self._n_published = 0
        self._n_received = 0
        self._n_failures = 0
        self._event_log.clear()


# ---------------------------------------------------------------------------
# StringWorldBridge — 桥接到 weave_summer_os.string_world
# ---------------------------------------------------------------------------

class StringWorldBridge(BridgeBase):
    """桥接到 string_world (弦世界 / 物理世界)。

    数据格式转换:
      - wave_domain.physics.world_engine -> string_world 物理量
      - 物理引擎世界步进回调
    """

    @property
    def name(self) -> str:
        return "string_world"

    def _load_module(self) -> Any:
        # string_world 在仓库顶层
        for path in ("string_world", "weave_summer_os.string_world"):
            mod = self._safe_load(path)
            if mod is not None:
                return mod
        return None

    def _translate_to_framework(self, payload: Any) -> Dict[str, Any]:
        """wave_domain 物理状态 -> string_world 物理量 dict。"""
        if isinstance(payload, dict):
            return {
                "world_step": payload.get("step", 0),
                "string_modes": payload.get("string_modes", []),
                "tda_summary": payload.get("tda", {}),
                "compact_dim": payload.get("compact_dim", 6),
            }
        return {"raw": payload}

    def _translate_from_framework(self, payload: Any) -> Dict[str, Any]:
        if isinstance(payload, dict):
            return {
                "string_energy": payload.get("energy", 0.0),
                "coupling_constant": payload.get("g_s", 1.0),
                "extra": payload,
            }
        return {"raw": payload}

    def publish(self, event: Dict[str, Any]) -> bool:
        if not self.is_available:
            return False
        try:
            translated = self._translate_to_framework(event)
            return self._cb.call(lambda: self._do_publish(translated)) is not False
        except Exception as e:
            self._handle_failure("publish", e)
            return False

    def _do_publish(self, translated: Dict[str, Any]) -> bool:
        # 若主框架可用, 尝试调用其注入点 (允许抛异常, 让外层断路器计数)
        if self._module is not None and hasattr(self._module, "on_wave_step"):
            self._module.on_wave_step(translated)
        self._n_published += 1
        self._record_event("out", translated, ok=True)
        return True

    def pull(self, timeout: float = 0.0) -> List[Dict[str, Any]]:
        if not self.is_available:
            return []
        out: List[Dict[str, Any]] = []
        try:
            data = self._cb.call(self._do_pull)
            if data is not None:
                if isinstance(data, list):
                    for d in data:
                        out.append(self._translate_from_framework(d))
                else:
                    out.append(self._translate_from_framework(data))
                self._n_received += len(out)
        except Exception as e:
            self._handle_failure("pull", e)
        return out

    def _do_pull(self) -> Any:
        if self._module is not None and hasattr(self._module, "snapshot"):
            try:
                return self._module.snapshot()
            except Exception:
                return None
        return None


# ---------------------------------------------------------------------------
# AgentSyncBridge — 桥接到 weave_summer_os.agent_sync
# ---------------------------------------------------------------------------

class AgentSyncBridge(BridgeBase):
    """桥接到 agent_sync (通信 / 同步 / 涌现)。

    接收 wave_domain 的 agent 状态, 推送到主框架的 agent_sync 群组,
    拉取主框架同步指标, 写回 wave_domain。
    """

    @property
    def name(self) -> str:
        return "agent_sync"

    def _load_module(self) -> Any:
        for path in ("agent_sync", "weave_summer_os.agent_sync"):
            mod = self._safe_load(path)
            if mod is not None:
                return mod
        return None

    def _translate_to_framework(self, payload: Any) -> Dict[str, Any]:
        if isinstance(payload, dict):
            return {
                "agent_id": payload.get("agent_id", -1),
                "phase": payload.get("phase", 0.0),
                "emotion": payload.get("emotion", []),
                "sync_state": payload.get("sync_state", {}),
            }
        return {"raw": payload}

    def _translate_from_framework(self, payload: Any) -> Dict[str, Any]:
        if isinstance(payload, dict):
            return {
                "order_parameter": payload.get("R", 0.0),
                "mean_phase": payload.get("mean_phase", 0.0),
                "cluster_assignments": payload.get("clusters", []),
            }
        return {"raw": payload}

    def publish(self, event: Dict[str, Any]) -> bool:
        if not self.is_available:
            return False
        try:
            translated = self._translate_to_framework(event)
            return self._cb.call(lambda: self._do_publish(translated)) is not False
        except Exception as e:
            self._handle_failure("publish", e)
            return False

    def _do_publish(self, translated: Dict[str, Any]) -> bool:
        if self._module is not None and hasattr(self._module, "publish_state"):
            self._module.publish_state(translated)
        self._n_published += 1
        self._record_event("out", translated, ok=True)
        return True

    def pull(self, timeout: float = 0.0) -> List[Dict[str, Any]]:
        if not self.is_available:
            return []
        out: List[Dict[str, Any]] = []
        try:
            data = self._cb.call(self._do_pull)
            if data is not None:
                if isinstance(data, list):
                    for d in data:
                        out.append(self._translate_from_framework(d))
                else:
                    out.append(self._translate_from_framework(data))
                self._n_received += len(out)
        except Exception as e:
            self._handle_failure("pull", e)
        return out

    def _do_pull(self) -> Any:
        if self._module is not None and hasattr(self._module, "get_order_parameter"):
            try:
                R = self._module.get_order_parameter()
                return {"R": R, "mean_phase": 0.0}
            except Exception:
                return None
        return None


# ---------------------------------------------------------------------------
# NeurocognitiveBridge — 桥接到 weave_summer_os.neurocognitive
# ---------------------------------------------------------------------------

class NeurocognitiveBridge(BridgeBase):
    """桥接到 neurocognitive (ELNN, 情感液态网络, 认知模块)。"""

    @property
    def name(self) -> str:
        return "neurocognitive"

    def _load_module(self) -> Any:
        for path in ("neurocognitive", "weave_summer_os.neurocognitive"):
            mod = self._safe_load(path)
            if mod is not None:
                return mod
        return None

    def _translate_to_framework(self, payload: Any) -> Dict[str, Any]:
        if isinstance(payload, dict):
            return {
                "perception": payload.get("perception", []),
                "emotion_state": payload.get("emotion_state", []),
                "tension": payload.get("tension", 0.0),
            }
        return {"raw": payload}

    def _translate_from_framework(self, payload: Any) -> Dict[str, Any]:
        if isinstance(payload, dict):
            return {
                "cognition": payload.get("cognition_out", []),
                "meta": payload.get("meta_out", []),
                "reflection": payload.get("reflection", {}),
            }
        return {"raw": payload}

    def publish(self, event: Dict[str, Any]) -> bool:
        if not self.is_available:
            return False
        try:
            translated = self._translate_to_framework(event)
            return self._cb.call(lambda: self._do_publish(translated)) is not False
        except Exception as e:
            self._handle_failure("publish", e)
            return False

    def _do_publish(self, translated: Dict[str, Any]) -> bool:
        if self._module is not None and hasattr(self._module, "ingest"):
            self._module.ingest(translated)
        self._n_published += 1
        self._record_event("out", translated, ok=True)
        return True

    def pull(self, timeout: float = 0.0) -> List[Dict[str, Any]]:
        if not self.is_available:
            return []
        out: List[Dict[str, Any]] = []
        try:
            data = self._cb.call(self._do_pull)
            if data is not None:
                if isinstance(data, list):
                    for d in data:
                        out.append(self._translate_from_framework(d))
                else:
                    out.append(self._translate_from_framework(data))
                self._n_received += len(out)
        except Exception as e:
            self._handle_failure("pull", e)
        return out

    def _do_pull(self) -> Any:
        if self._module is not None and hasattr(self._module, "step"):
            try:
                return self._module.step()
            except Exception:
                return None
        return None


# ---------------------------------------------------------------------------
# HierarchicalBrainBridge — 桥接到 weave_summer_os.hierarchical_brain_phase3
# ---------------------------------------------------------------------------

class HierarchicalBrainBridge(BridgeBase):
    """桥接到 hierarchical_brain_phase3 (三层认知: 微观 / 中观 / 宏观)。

    该模块在 weave_summer_os 中可能尚未存在; 桥接器以 graceful degradation
    方式运行, 即便模块缺失也保证 wave_domain 不中断。
    """

    @property
    def name(self) -> str:
        return "hierarchical_brain_phase3"

    def _load_module(self) -> Any:
        for path in ("hierarchical_brain_phase3",
                     "weave_summer_os.hierarchical_brain_phase3"):
            mod = self._safe_load(path)
            if mod is not None:
                return mod
        return None  # 模块不存在, 但不应抛异常

    def _translate_to_framework(self, payload: Any) -> Dict[str, Any]:
        if isinstance(payload, dict):
            return {
                "layer_micro": payload.get("micro", []),
                "layer_meso": payload.get("meso", []),
                "layer_macro": payload.get("macro", []),
            }
        return {"raw": payload}

    def _translate_from_framework(self, payload: Any) -> Dict[str, Any]:
        if isinstance(payload, dict):
            return {
                "decision": payload.get("decision", []),
                "meta_plan": payload.get("meta_plan", {}),
            }
        return {"raw": payload}

    def publish(self, event: Dict[str, Any]) -> bool:
        if not self.is_available:
            return False
        try:
            translated = self._translate_to_framework(event)
            return self._cb.call(lambda: self._do_publish(translated)) is not False
        except Exception as e:
            self._handle_failure("publish", e)
            return False

    def _do_publish(self, translated: Dict[str, Any]) -> bool:
        if self._module is not None and hasattr(self._module, "observe"):
            self._module.observe(translated)
        self._n_published += 1
        self._record_event("out", translated, ok=True)
        return True

    def pull(self, timeout: float = 0.0) -> List[Dict[str, Any]]:
        if not self.is_available:
            return []
        out: List[Dict[str, Any]] = []
        try:
            data = self._cb.call(self._do_pull)
            if data is not None:
                if isinstance(data, list):
                    for d in data:
                        out.append(self._translate_from_framework(d))
                else:
                    out.append(self._translate_from_framework(data))
                self._n_received += len(out)
        except Exception as e:
            self._handle_failure("pull", e)
        return out

    def _do_pull(self) -> Any:
        if self._module is not None and hasattr(self._module, "plan"):
            try:
                return self._module.plan()
            except Exception:
                return None
        return None
