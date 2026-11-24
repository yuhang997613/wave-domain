"""SubsystemRegistry — 子系统注册表

允许子系统的 encode/decode 函数动态注册, 统一管理跨子系统的桥接。

用法:
    from weave_bridge import register_subsystem

    def my_encode(obj) -> WavePacket:
        ...

    def my_decode(wp) -> obj:
        ...

    register_subsystem(
        name="my_subsystem",
        encode_fn=my_encode,
        decode_fn=my_decode,
        native_type=MyClass,
    )
"""
from __future__ import annotations

from typing import Callable, Dict, Type, Any, Optional
from .wave_packet import WavePacket


class SubsystemEntry:
    """单个子系统的注册条目"""

    def __init__(self, name: str, encode_fn: Callable, decode_fn: Callable,
                 native_type: Optional[Type] = None, version: str = "1.0"):
        self.name = name
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn
        self.native_type = native_type
        self.version = version

    def encode(self, obj: Any) -> WavePacket:
        """编码: 原生对象 → WavePacket"""
        if isinstance(obj, WavePacket):
            return obj
        return self.encode_fn(obj)

    def decode(self, wp: WavePacket) -> Any:
        """解码: WavePacket → 原生对象"""
        return self.decode_fn(wp)

    def __repr__(self) -> str:
        return f"SubsystemEntry({self.name!r}, v{self.version})"


class SubsystemRegistry:
    """全局子系统注册表"""

    def __init__(self):
        self._entries: Dict[str, SubsystemEntry] = {}

    def register(self, name: str, encode_fn: Callable, decode_fn: Callable,
                 native_type: Optional[Type] = None, version: str = "1.0") -> SubsystemEntry:
        """注册一个子系统"""
        if name in self._entries:
            # 覆盖 (允许版本更新)
            pass
        entry = SubsystemEntry(name, encode_fn, decode_fn, native_type, version)
        self._entries[name] = entry
        return entry

    def get(self, name: str) -> SubsystemEntry:
        """获取子系统条目"""
        if name not in self._entries:
            raise KeyError(f"未注册的子系统: {name!r}; 已注册: {list(self._entries.keys())}")
        return self._entries[name]

    def has(self, name: str) -> bool:
        return name in self._entries

    def list(self) -> list:
        return list(self._entries.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def __repr__(self) -> str:
        return f"SubsystemRegistry({len(self._entries)} subsystems: {list(self._entries.keys())})"


# 全局单例
registry = SubsystemRegistry()


def register_subsystem(name: str, encode_fn: Callable, decode_fn: Callable,
                        native_type: Optional[Type] = None, version: str = "1.0") -> SubsystemEntry:
    """注册子系统的便捷函数"""
    return registry.register(name, encode_fn, decode_fn, native_type, version)


# ============================================================
# 默认注册: 通用 numpy 数组
# ============================================================
def _np_encode(obj):
    import numpy as np
    if isinstance(obj, np.ndarray):
        return WavePacket(psi=obj.astype(np.complex128).flatten(), origin="numpy", domain="array")
    if isinstance(obj, (list, tuple)):
        return WavePacket(psi=np.asarray(obj, dtype=np.complex128).flatten(),
                          origin="numpy", domain="array")
    raise ValueError(f"np_encode: 不支持 {type(obj).__name__}")


def _np_decode(wp):
    return wp.psi


register_subsystem("numpy", _np_encode, _np_decode, native_type=None, version="1.0")
