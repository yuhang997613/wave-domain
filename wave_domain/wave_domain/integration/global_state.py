"""global_state — 跨模块全局状态同步

设计目标:
  - GlobalState  : 跨模块共享状态 (string_world, agent_sync, neurocognitive, wave_domain)
  - StateVersion : 每个 key 的单调递增版本号
  - StateSubscriber : pub-sub 模式, 状态变化时通知观察者
  - StateDelta  : 跟踪版本之间的 diff
  - LockManager : 每个 key 的可重入锁, 支持死锁检测
  - SyncBarrier : 等待 N 个模块完成发布后再继续
"""

from __future__ import annotations

import copy
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Version
# ---------------------------------------------------------------------------

@dataclass
class StateVersion:
    """单个 key 的版本号封装。"""

    key: str
    version: int = 0
    timestamp: float = 0.0
    writer: str = ""

    def __lt__(self, other: "StateVersion") -> bool:  # pragma: no cover
        return self.version < other.version

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StateVersion):
            return False
        return self.key == other.key and self.version == other.version


# ---------------------------------------------------------------------------
# Delta
# ---------------------------------------------------------------------------

@dataclass
class StateDelta:
    """状态差异对象, 记录一次 set 操作的 diff。"""

    key: str
    old_value: Any
    new_value: Any
    old_version: int
    new_version: int
    writer: str
    timestamp: float

    def is_real_change(self) -> bool:
        return self.old_value != self.new_value

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "old_version": self.old_version,
            "new_version": self.new_version,
            "writer": self.writer,
            "timestamp": self.timestamp,
        }


# ---------------------------------------------------------------------------
# Subscriber
# ---------------------------------------------------------------------------

@dataclass
class StateSubscriber:
    """状态观察者, 收到通知时调用 on_change 回调。"""

    subscriber_id: str
    callback: Callable[[str, Any, StateDelta], None]
    keys: Optional[Set[str]] = None  # None = 订阅所有
    filter_fn: Optional[Callable[[str, Any, Any], bool]] = None
    _dropped: int = 0  # 因异常而丢失的事件数


# ---------------------------------------------------------------------------
# LockManager
# ---------------------------------------------------------------------------

class LockManager:
    """每个 key 一个 RLock, 支持死锁检测 (按线程 id 集合)。"""

    def __init__(self) -> None:
        self._locks: Dict[str, "threading.RLock"] = {}
        self._owners: Dict[str, Set[int]] = {}  # key -> holding thread ids
        self._meta = threading.RLock()

    def get_lock(self, key: str) -> threading.RLock:
        with self._meta:
            if key not in self._locks:
                self._locks[key] = threading.RLock()
                self._owners[key] = set()
            return self._locks[key]

    def acquire(self, key: str, timeout: Optional[float] = None) -> bool:
        lock = self.get_lock(key)
        got = lock.acquire(timeout=timeout) if timeout is not None else _acquire_no_timeout(lock)
        if got:
            with self._meta:
                self._owners[key].add(threading.get_ident())
        return got

    def release(self, key: str) -> None:
        lock = self.get_lock(key)
        try:
            lock.release()
        except RuntimeError:
            return
        with self._meta:
            self._owners[key].discard(threading.get_ident())

    def holders(self, key: str) -> Set[int]:
        with self._meta:
            return set(self._owners.get(key, set()))

    def detect_self_deadlock(self, key: str) -> bool:
        return threading.get_ident() in self.holders(key)

    def stats(self) -> Dict[str, int]:
        with self._meta:
            return {k: len(v) for k, v in self._owners.items()}


def _acquire_no_timeout(lock: "threading.RLock") -> bool:
    lock.acquire()
    return True


# ---------------------------------------------------------------------------
# SyncBarrier
# ---------------------------------------------------------------------------

class SyncBarrier:
    """等待 N 个模块完成发布后再放行, 带超时。"""

    def __init__(self, n_modules: int, timeout: float = 30.0) -> None:
        self.n = n_modules
        self.timeout = timeout
        self._event = threading.Event()
        self._arrived: Set[str] = set()
        self._lock = threading.Lock()
        self._cancelled = False

    def arrive(self, module_id: str) -> bool:
        """一个模块报告完成。返回是否所有人都已到达。"""
        with self._lock:
            if self._cancelled:
                return False
            self._arrived.add(module_id)
            if len(self._arrived) >= self.n:
                self._event.set()
                return True
            return False

    def wait(self, timeout: Optional[float] = None) -> bool:
        """等待所有模块到达。返回是否成功。"""
        if len(self._arrived) >= self.n:
            return True
        return self._event.wait(timeout=timeout or self.timeout)

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            self._event.set()

    def reset(self) -> None:
        with self._lock:
            self._arrived.clear()
            self._event.clear()
            self._cancelled = False

    def arrived_count(self) -> int:
        with self._lock:
            return len(self._arrived)


# ---------------------------------------------------------------------------
# GlobalState
# ---------------------------------------------------------------------------

class GlobalState:
    """跨模块共享状态, 带版本号、pub-sub、差分跟踪。

    使用:
        state = GlobalState.get_instance()
        state.set("wave.n_agents", 1000, writer="wave_domain")
        state.subscribe("wave.n_agents", cb, subscriber_id="agent_sync")
        v = state.version("wave.n_agents")
    """

    _instance: Optional["GlobalState"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._values: Dict[str, Any] = {}
        self._versions: Dict[str, StateVersion] = {}
        self._subscribers: Dict[str, List[StateSubscriber]] = {}
        self._all_subs: List[StateSubscriber] = []
        self._history: List[StateDelta] = []  # 最近 delta
        self._history_limit = 1000
        self._lock_mgr = LockManager()
        self._sub_lock = threading.RLock()
        self._data_lock = threading.RLock()
        self._counters_lock = threading.Lock()
        self._global_counter = 0

    # ------------------------------------------------------------------
    @classmethod
    def get_instance(cls) -> "GlobalState":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        with cls._lock:
            cls._instance = None

    # ------------------------------------------------------------------
    # get / set / version
    # ------------------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        with self._data_lock:
            return copy.deepcopy(self._values.get(key, default))

    def set(self, key: str, value: Any, writer: str = "") -> StateDelta:
        """原子写入; 触发版本递增和通知。"""
        with self._data_lock:
            old = self._values.get(key, _MISSING)
            old_v = self._versions.get(key, StateVersion(key=key)).version
            new_v = old_v + 1
            self._values[key] = copy.deepcopy(value)
            version = StateVersion(
                key=key,
                version=new_v,
                timestamp=time.time(),
                writer=writer,
            )
            self._versions[key] = version
            delta = StateDelta(
                key=key,
                old_value=old if old is not _MISSING else None,
                new_value=copy.deepcopy(value),
                old_version=old_v,
                new_version=new_v,
                writer=writer,
                timestamp=version.timestamp,
            )
            with self._counters_lock:
                self._global_counter += 1
            self._record_delta(delta)
        # 在 data_lock 外通知, 避免回调中死锁
        self._notify(key, value, delta)
        return delta

    def version(self, key: str) -> int:
        with self._data_lock:
            return self._versions.get(key, StateVersion(key=key)).version

    def version_obj(self, key: str) -> StateVersion:
        with self._data_lock:
            return self._versions.get(key, StateVersion(key=key))

    # ------------------------------------------------------------------
    # subscribe / unsubscribe
    # ------------------------------------------------------------------
    def subscribe(
        self,
        keys: Optional[Union[str, List[str], Set[str]]],
        callback: Callable[[str, Any, StateDelta], None],
        subscriber_id: Optional[str] = None,
        filter_fn: Optional[Callable[[str, Any, Any], bool]] = None,
    ) -> str:
        sid = subscriber_id or f"sub-{uuid.uuid4().hex[:8]}"
        norm: Optional[Set[str]] = None
        if isinstance(keys, str):
            norm = {keys}
        elif keys is not None:
            norm = set(keys)
        sub = StateSubscriber(
            subscriber_id=sid,
            callback=callback,
            keys=norm,
            filter_fn=filter_fn,
        )
        with self._sub_lock:
            if norm is None:
                self._all_subs.append(sub)
            else:
                for k in norm:
                    self._subscribers.setdefault(k, []).append(sub)
        return sid

    def unsubscribe(self, subscriber_id: str) -> bool:
        removed = False
        with self._sub_lock:
            self._all_subs = [s for s in self._all_subs if s.subscriber_id != subscriber_id]
            for k, lst in list(self._subscribers.items()):
                new_lst = [s for s in lst if s.subscriber_id != subscriber_id]
                if len(new_lst) != len(lst):
                    self._subscribers[k] = new_lst
                    removed = True
        return removed

    def _notify(self, key: str, value: Any, delta: StateDelta) -> None:
        with self._sub_lock:
            targets = list(self._all_subs) + list(self._subscribers.get(key, []))
        for sub in targets:
            try:
                if sub.filter_fn is not None:
                    try:
                        if not sub.filter_fn(key, delta.old_value, value):
                            continue
                    except Exception:
                        sub._dropped += 1
                        continue
                sub.callback(key, value, delta)
            except Exception:
                sub._dropped += 1

    # ------------------------------------------------------------------
    # diff / history
    # ------------------------------------------------------------------
    def _record_delta(self, delta: StateDelta) -> None:
        self._history.append(delta)
        if len(self._history) > self._history_limit:
            self._history = self._history[-self._history_limit:]

    def diff(self, old_version: int, new_version: int) -> List[StateDelta]:
        """返回两个全局 counter 之间的所有 delta (粗粒度)。"""
        with self._data_lock:
            return [d for d in self._history
                    if old_version < d.new_version <= new_version]

    def history(self, key: Optional[str] = None, limit: int = 50) -> List[StateDelta]:
        with self._data_lock:
            items = self._history if key is None else [d for d in self._history if d.key == key]
        return list(items[-limit:])

    def global_counter(self) -> int:
        with self._counters_lock:
            return self._global_counter

    # ------------------------------------------------------------------
    # locks
    # ------------------------------------------------------------------
    def lock_manager(self) -> LockManager:
        return self._lock_mgr

    def with_lock(self, key: str, fn: Callable[[], Any]) -> Any:
        if not self._lock_mgr.acquire(key):
            raise TimeoutError(f"failed to acquire lock for {key}")
        try:
            return fn()
        finally:
            self._lock_mgr.release(key)

    # ------------------------------------------------------------------
    # diagnostics
    # ------------------------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        with self._data_lock, self._sub_lock, self._counters_lock:
            return {
                "n_keys": len(self._values),
                "n_subscribers": len(self._all_subs) + sum(len(v) for v in self._subscribers.values()),
                "n_history": len(self._history),
                "global_counter": self._global_counter,
                "lock_holders": self._lock_mgr.stats(),
            }

    def keys(self) -> List[str]:
        with self._data_lock:
            return list(self._values.keys())

    def clear(self) -> None:
        with self._data_lock:
            self._values.clear()
            self._versions.clear()
            self._history.clear()
            self._global_counter = 0


_MISSING = object()
