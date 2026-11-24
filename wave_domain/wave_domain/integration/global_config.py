"""global_config — 统一配置管理中心

设计目标:
  - 全局唯一配置源 (Single Source of Truth)
  - dot-path 访问 (例如 config.get("wave.n_agents"))
  - YAML / JSON 加载和保存
  - 环境变量覆盖 (WAVEDOMAIN_* 前缀)
  - Schema 校验 (必填字段, 类型, 范围)
  - 配置继承 (base + overlay)
  - 线程安全的单例模式
"""

from __future__ import annotations

import copy
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

# YAML 是可选的, 缺失时降级到 JSON
try:
    import yaml  # type: ignore
    _HAS_YAML = True
except ImportError:  # pragma: no cover
    _HAS_YAML = False


ENV_PREFIX = "WAVEDOMAIN_"


class ConfigValidationError(ValueError):
    """配置校验失败时抛出。"""


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

@dataclass
class ConfigSchema:
    """轻量级 schema 描述。

    支持的字段:
      - type: 期望的 Python 类型 (或类型元组)
      - required: 必填
      - default: 缺省值
      - choices: 枚举候选
      - range: (min, max) 数值范围
      - validator: 自定义校验函数 (value -> None or raise)
    """

    type: Optional[Union[type, Tuple[type, ...]]] = None
    required: bool = False
    default: Any = None
    choices: Optional[List[Any]] = None
    range: Optional[Tuple[float, float]] = None
    validator: Optional[Callable[[Any], None]] = None
    description: str = ""

    def validate(self, key: str, value: Any) -> None:
        if value is None:
            if self.required:
                raise ConfigValidationError(f"config key '{key}' is required")
            return
        if self.type is not None and not isinstance(value, self.type):
            raise ConfigValidationError(
                f"config key '{key}' expected type {self.type}, got {type(value).__name__}"
            )
        if self.choices is not None and value not in self.choices:
            raise ConfigValidationError(
                f"config key '{key}' value {value!r} not in choices {self.choices!r}"
            )
        if self.range is not None and isinstance(value, (int, float)):
            lo, hi = self.range
            if value < lo or value > hi:
                raise ConfigValidationError(
                    f"config key '{key}' value {value} out of range [{lo}, {hi}]"
                )
        if self.validator is not None:
            self.validator(value)


# ---------------------------------------------------------------------------
# GlobalConfig
# ---------------------------------------------------------------------------

class GlobalConfig:
    """统一配置管理。

    使用方式:
        cfg = GlobalConfig.get_instance()
        cfg.load_yaml("config.yaml")
        n = cfg.get("wave.n_agents", default=100)
        cfg.set("wave.n_agents", 200)
        cfg.save("config.yaml")
    """

    _instance: Optional["GlobalConfig"] = None
    _lock = threading.Lock()

    # ------------------------------------------------------------------
    # 构造 / 单例
    # ------------------------------------------------------------------
    def __init__(self) -> None:
        self._data: Dict[str, Any] = {}
        self._schema: Dict[str, ConfigSchema] = {}
        self._sources: List[str] = []  # 记录加载来源 (按顺序)
        self._env_overrides: Dict[str, Any] = {}
        self._rwlock = threading.RLock()

    # ------------------------------------------------------------------
    @classmethod
    def get_instance(cls) -> "GlobalConfig":
        """线程安全的单例访问。"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """重置单例 (测试用)。"""
        with cls._lock:
            cls._instance = None

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------
    def register_schema(self, key: str, schema: ConfigSchema) -> None:
        """注册某 key 的 schema, 支持 dot-path。"""
        with self._rwlock:
            self._schema[key] = schema

    def register_schema_dict(self, schema_dict: Dict[str, ConfigSchema]) -> None:
        for k, v in schema_dict.items():
            self.register_schema(k, v)

    # ------------------------------------------------------------------
    # 加载 / 保存
    # ------------------------------------------------------------------
    def load_yaml(self, path: Union[str, Path]) -> None:
        """从 YAML 加载配置, 合并到当前配置之上。"""
        if not _HAS_YAML:
            raise RuntimeError("PyYAML not installed, cannot load YAML")
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"config file not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        self._merge(data)
        self._sources.append(f"yaml:{p}")
        self._apply_env_overrides()
        self._validate_all()

    def load_json(self, path: Union[str, Path]) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"config file not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        self._merge(data)
        self._sources.append(f"json:{p}")
        self._apply_env_overrides()
        self._validate_all()

    def load_dict(self, data: Dict[str, Any], source: str = "dict") -> None:
        self._merge(data)
        self._sources.append(source)
        self._apply_env_overrides()
        self._validate_all()

    def save_yaml(self, path: Union[str, Path]) -> None:
        if not _HAS_YAML:
            raise RuntimeError("PyYAML not installed, cannot save YAML")
        with self._rwlock:
            data = copy.deepcopy(self._data)
        with Path(path).open("w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)

    def save_json(self, path: Union[str, Path]) -> None:
        with self._rwlock:
            data = copy.deepcopy(self._data)
        with Path(path).open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # dot-path 访问
    # ------------------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        """dot-path 读取, 例如 get("wave.n_agents")。"""
        with self._rwlock:
            node = self._data
            for part in key.split("."):
                if isinstance(node, dict) and part in node:
                    node = node[part]
                else:
                    return default
            return node

    def set(self, key: str, value: Any, validate: bool = True) -> None:
        """dot-path 写入, 自动创建中间 dict。"""
        with self._rwlock:
            parts = key.split(".")
            node = self._data
            for part in parts[:-1]:
                if part not in node or not isinstance(node[part], dict):
                    node[part] = {}
                node = node[part]
            node[parts[-1]] = value
            if validate:
                self._validate_key(key)

    def has(self, key: str) -> bool:
        with self._rwlock:
            return self._dig(self._data, key) is not _MISSING

    def delete(self, key: str) -> None:
        with self._rwlock:
            parts = key.split(".")
            node = self._data
            for part in parts[:-1]:
                if part not in node:
                    return
                node = node[part]
            node.pop(parts[-1], None)

    def to_dict(self) -> Dict[str, Any]:
        with self._rwlock:
            return copy.deepcopy(self._data)

    # ------------------------------------------------------------------
    # 环境变量
    # ------------------------------------------------------------------
    def _apply_env_overrides(self) -> None:
        """WAVEDOMAIN_WAVE__N_AGENTS=200 -> data.wave.n_agents=200 (int)"""
        prefix = ENV_PREFIX
        for env_key, env_val in os.environ.items():
            if not env_key.startswith(prefix):
                continue
            # 双下划线转 dot
            path_part = env_key[len(prefix):].lower().replace("__", ".")
            if not path_part:
                continue
            value: Any = env_val
            # 尝试解析
            if env_val.lower() in ("true", "false"):
                value = env_val.lower() == "true"
            else:
                try:
                    if "." in env_val:
                        value = float(env_val)
                    else:
                        value = int(env_val)
                except ValueError:
                    pass
            self._set_path(path_part, value)
            self._env_overrides[path_part] = value

    def get_env_overrides(self) -> Dict[str, Any]:
        with self._rwlock:
            return dict(self._env_overrides)

    # ------------------------------------------------------------------
    # Schema 校验
    # ------------------------------------------------------------------
    def _validate_key(self, key: str) -> None:
        if key in self._schema:
            self._schema[key].validate(key, self._dig(self._data, key))

    def _validate_all(self) -> None:
        for key, schema in self._schema.items():
            schema.validate(key, self._dig(self._data, key))

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------
    def _merge(self, overlay: Dict[str, Any]) -> None:
        with self._rwlock:
            self._data = _deep_merge(self._data, overlay)

    def _set_path(self, dot_path: str, value: Any) -> None:
        parts = dot_path.split(".")
        node = self._data
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                node[part] = {}
            node = node[part]
        node[parts[-1]] = value

    def _dig(self, data: Dict[str, Any], key: str) -> Any:
        node = data
        for part in key.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return _MISSING
        return node

    # ------------------------------------------------------------------
    def __repr__(self) -> str:  # pragma: no cover
        return f"GlobalConfig(sources={self._sources}, keys={list(self._data.keys())})"


_MISSING = object()


def _deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    """递归合并, overlay 优先; 非 dict 值直接覆盖。"""
    out = copy.deepcopy(base)
    for k, v in overlay.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
