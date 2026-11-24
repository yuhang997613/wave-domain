"""真实 papercrane 集成 — v2 (深度利用内部状态)

充分利用真实 Papercrane 的丰富内部状态, 而非 fallback 到空波。

编码策略 (按优先级, 越靠前越具体):
  1. agentic     — SmartPapercrane._output_history (智能体输出历史)
  2. trained     — emb.matrix (已训练嵌入矩阵, 最有意义)
  3. memorized   — memory.long_term (累积知识)
  4. layerwise   — _layers 权重聚合 (结构化但未训练)
  5. predictive  — predict()/infer() 输出 (动态推理)
  6. structural  — cfg.variant + dim + n_layers 编码 (架构指纹, 永远可解)
  7. empty       — 零波 (最后兜底)

每个策略都返回 (psi, domain, metadata) 三元组, metadata 解释来源。
"""
from __future__ import annotations

import numpy as np
from typing import Optional, Any, TYPE_CHECKING, Tuple, Dict, List
from ..core.wave_packet import WavePacket
from ..core.registry import register_subsystem

if TYPE_CHECKING:
    from papercrane.papercrane import Papercrane
    from papercrane.intelligence.agent import SmartPapercrane


# ============================================================
# 策略工厂
# ============================================================
def _safe_complex(psi: np.ndarray) -> np.ndarray:
    """确保 psi 是复数 1D, 长度>0, 归一化"""
    psi = np.asarray(psi, dtype=np.complex128).flatten()
    if psi.size == 0:
        return np.array([1.0 + 0j], dtype=np.complex128)
    n = np.linalg.norm(psi)
    if n > 0:
        psi = psi / n
    return psi


def _strategy_agentic(obj) -> Optional[WavePacket]:
    """1. agentic: SmartPapercrane._output_history"""
    if hasattr(obj, '_output_history') and obj._output_history:
        try:
            psi = np.asarray(obj._output_history[-1], dtype=np.complex128).flatten()
            if psi.size == 0:
                return None
            return WavePacket(
                psi=_safe_complex(psi),
                origin="papercrane",
                domain="agentic",
                frequency=0.0,
                phase=0.0,
                amplitude=float(len(obj._output_history)),
                entropy=0.0,
                metadata={
                    "strategy": "agentic",
                    "n_outputs": len(obj._output_history),
                    "last_output_dim": psi.size,
                },
            )
        except Exception:
            pass
    return None


def _strategy_trained(obj) -> Optional[WavePacket]:
    """2. trained: emb.matrix 嵌入矩阵"""
    emb = getattr(obj, 'emb', None)
    if emb is None:
        return None
    matrix = getattr(emb, '_matrix', None)
    if matrix is None or not isinstance(matrix, np.ndarray) or matrix.size == 0:
        return None
    try:
        # 矩阵 → 复数波: 用 SVD 第一主成分方向, 或矩阵 Frobenius 范数统计
        flat = matrix.flatten().astype(np.complex128)
        # 抽取 SVD 主方向 (单向量, 维度 = emb.dim)
        if matrix.ndim == 2 and min(matrix.shape) > 1:
            try:
                u, s, vh = np.linalg.svd(matrix, full_matrices=False)
                # 选最大奇异值对应的右奇异向量
                psi = vh[0].astype(np.complex128)
                domain = "trained_svd"
                meta_extra = {
                    "svd_top_singular": float(s[0]),
                    "svd_rank": int(np.sum(s > 1e-10)),
                    "matrix_shape": list(matrix.shape),
                }
            except Exception:
                psi = flat[:emb.dim] if hasattr(emb, 'dim') else flat[:64]
                domain = "trained_flat"
                meta_extra = {"matrix_shape": list(matrix.shape)}
        else:
            psi = flat[:64]
            domain = "trained_flat"
            meta_extra = {"matrix_shape": list(matrix.shape)}
        # 补充: 用 Frobenius 范数作为 metadata
        fro = float(np.linalg.norm(matrix))
        return WavePacket(
            psi=_safe_complex(psi),
            origin="papercrane",
            domain=domain,
            frequency=fro,
            phase=0.0,
            amplitude=fro,
            entropy=0.0,
            metadata={
                "strategy": "trained",
                "frobenius_norm": fro,
                **meta_extra,
            },
        )
    except Exception:
        return None


def _strategy_memorized(obj) -> Optional[WavePacket]:
    """3. memorized: memory.long_term 累积知识"""
    mem = getattr(obj, 'memory', None)
    if mem is None:
        return None
    long_term = getattr(mem, 'long_term', None)
    if not long_term:
        return None
    try:
        # 聚合所有记忆向量
        vecs: List[np.ndarray] = []
        keys: List[str] = []
        for k, v in list(long_term.items())[:32]:  # 限制 32 条
            if isinstance(v, np.ndarray) and v.size > 0:
                vecs.append(v.flatten().astype(np.float64))
                keys.append(k)
        if not vecs:
            return None
        # 拼接 + 截断
        flat = np.concatenate(vecs)[:128]
        return WavePacket(
            psi=_safe_complex(flat),
            origin="papercrane",
            domain="memorized",
            frequency=float(len(long_term)),
            phase=0.0,
            amplitude=float(len(vecs)),
            entropy=0.0,
            metadata={
                "strategy": "memorized",
                "n_keys": len(long_term),
                "n_used": len(vecs),
                "keys_sample": keys[:8],
            },
        )
    except Exception:
        return None


def _strategy_layerwise(obj) -> Optional[WavePacket]:
    """4. layerwise: 聚合 _layers 权重 (结构性, 即使未训练)"""
    layers = getattr(obj, '_layers', None)
    if not layers:
        # 尝试 gru (V3 / WaveGRU)
        gru = getattr(obj, 'gru', None)
        if gru is not None:
            try:
                # WaveGRU 实际权重: W_z/U_z/W_r/U_r/W_h/U_h/W_out
                # 用这些生成结构性波
                w_attrs = ['W_z', 'U_z', 'W_r', 'U_r', 'W_h', 'U_h', 'W_out']
                parts: List[np.ndarray] = []
                for a in w_attrs:
                    v = getattr(gru, a, None)
                    if isinstance(v, np.ndarray) and v.size > 0:
                        parts.append(v.flatten().astype(np.float64))
                if parts:
                    w = np.concatenate(parts)[:128]
                    if w.size > 0:
                        return WavePacket(
                            psi=_safe_complex(w),
                            origin="papercrane",
                            domain="layerwise_gru",
                            frequency=float(w.size),
                            phase=0.0,
                            amplitude=float(np.linalg.norm(w)),
                            metadata={
                                "strategy": "layerwise_gru",
                                "layer": "gru",
                                "input_dim": int(getattr(gru, 'input_dim', 0)),
                                "hidden_dim": int(getattr(gru, 'hidden_dim', 0)),
                            },
                        )
            except Exception:
                return None
        return None
    try:
        weights: List[np.ndarray] = []
        for layer in layers:
            w = getattr(layer, 'W', None)
            if isinstance(w, np.ndarray) and w.size > 0:
                weights.append(w.flatten().astype(np.float64))
        if not weights:
            return None
        flat = np.concatenate(weights)[:128]
        return WavePacket(
            psi=_safe_complex(flat),
            origin="papercrane",
            domain="layerwise",
            frequency=float(len(layers)),
            phase=0.0,
            amplitude=float(np.linalg.norm(flat)),
            metadata={
                "strategy": "layerwise",
                "n_layers": len(layers),
                "layer_types": [type(l).__name__ for l in layers[:8]],
            },
        )
    except Exception:
        return None


def _strategy_predictive(obj) -> Optional[WavePacket]:
    """5. predictive: 用 predict()/infer() 一次推理"""
    if not hasattr(obj, 'predict') or not callable(obj.predict):
        return None
    try:
        # 准备 context tokens
        vocab = []
        emb = getattr(obj, 'emb', None)
        if emb is not None:
            vocab = getattr(emb, '_vocab', []) or []
        if not vocab:
            vocab = ["hello", "wave", "bridge", "weave"]
        ctx = vocab[: min(len(vocab), max(2, getattr(obj.cfg, 'ctx_len', 2)))]
        psi = obj.predict(ctx)
        if not isinstance(psi, np.ndarray) or psi.size == 0:
            return None
        return WavePacket(
            psi=_safe_complex(psi),
            origin="papercrane",
            domain="predictive",
            frequency=0.0,
            phase=0.0,
            amplitude=float(np.linalg.norm(psi)),
            metadata={
                "strategy": "predictive",
                "ctx_len": len(ctx),
                "ctx_sample": ctx[:4],
                "_step": getattr(obj, '_step', 0),
            },
        )
    except Exception:
        return None


def _strategy_structural(obj) -> Optional[WavePacket]:
    """6. structural: cfg.variant + dim + n_layers 编码 (架构指纹)"""
    cfg = getattr(obj, 'cfg', None)
    if cfg is None:
        return None
    try:
        # 6 维 one-hot (CraneVariant 有 6 个值)
        variant = getattr(cfg, 'variant', 0)
        if hasattr(variant, 'value'):
            variant_int = int(variant.value)
        else:
            variant_int = int(variant) if isinstance(variant, (int, np.integer)) else 0
        one_hot = np.zeros(6, dtype=np.complex128)
        if 0 <= variant_int < 6:
            one_hot[variant_int] = 1.0
        else:
            one_hot[0] = 1.0  # 未知 variant 默认 V1
        # 数值特征 (归一化)
        dim_norm = float(getattr(cfg, 'dim', 64)) / 256.0
        n_layers_norm = float(getattr(cfg, 'n_layers', 2)) / 8.0
        pcu_norm = float(getattr(cfg, 'pcu_count', 8)) / 64.0
        n_experts_norm = float(getattr(cfg, 'n_experts', 4)) / 16.0
        fold_int = int(getattr(cfg, 'fold_strategy', 0)) if hasattr(getattr(cfg, 'fold_strategy', 0), 'value') is False else 0
        # 拼接成 10 维
        psi = np.concatenate([
            one_hot,  # 6 维
            np.array([dim_norm, n_layers_norm, pcu_norm, n_experts_norm], dtype=np.complex128),  # 4 维
        ])
        # 补到 16 维
        if psi.size < 16:
            psi = np.concatenate([psi, np.zeros(16 - psi.size, dtype=np.complex128)])
        elif psi.size > 16:
            psi = psi[:16]
        return WavePacket(
            psi=_safe_complex(psi),
            origin="papercrane",
            domain="structural",
            frequency=dim_norm,
            phase=float(np.angle(psi.sum() + 1e-10)),
            amplitude=n_layers_norm,
            metadata={
                "strategy": "structural",
                "variant": variant_int,
                "variant_name": _variant_name(variant_int),
                "dim": int(getattr(cfg, 'dim', 64)),
                "n_layers": int(getattr(cfg, 'n_layers', 2)),
                "pcu_count": int(getattr(cfg, 'pcu_count', 8)),
                "n_experts": int(getattr(cfg, 'n_experts', 4)),
                "crane_id": getattr(obj, 'id', 'unknown'),
            },
        )
    except Exception:
        return None


def _variant_name(v: int) -> str:
    names = {
        0: "V1_QWT_WATT",
        1: "V2_SSM_GRAD",
        2: "V3_GRU_COMPOSITE",
        3: "WORD_SSM_MANIFOLD",
        4: "PROPER_ADAMW",
        5: "FINAL_CHAR",
    }
    return names.get(v, f"V{v}")


# 策略列表 (按优先级)
STRATEGIES = [
    _strategy_agentic,
    _strategy_trained,
    _strategy_memorized,
    _strategy_layerwise,
    _strategy_predictive,
    _strategy_structural,
]


# ============================================================
# 主编码器
# ============================================================
def _papercrane_encode(obj) -> WavePacket:
    """Papercrane → WavePacket

    按优先级尝试 6 种策略, 每种都利用 Papercrane 不同的真实内部状态.
    即使是新鲜创建的 Papercrane, _strategy_structural 也能产生有意义的波
    (编码架构指纹).
    """
    for strategy in STRATEGIES:
        try:
            wp = strategy(obj)
            if wp is not None:
                # 标记 crane_id (如有)
                if hasattr(obj, 'id') and 'crane_id' not in wp.metadata:
                    wp.metadata['crane_id'] = obj.id
                return wp
        except Exception:
            continue

    # 终极兜底
    return WavePacket(psi=np.zeros(8, dtype=np.complex128),
                      origin="papercrane", domain="empty",
                      metadata={"strategy": "empty", "reason": "all strategies failed"})


# ============================================================
# 解码器 (扩展)
# ============================================================
def _papercrane_decode(wp: WavePacket) -> np.ndarray:
    """WavePacket → papercrane 友好 ndarray (兼容模式)

    默认模式: 返回 psi 一维数组
    """
    return wp.psi


def _papercrane_apply_to_papercrane(
    wp: WavePacket,
    papercrane_obj,
    mode: str = "none",
) -> Dict[str, Any]:
    """把 WavePacket 应用回 Papercrane (有副作用)

    Args:
        wp: 输入波
        papercrane_obj: 目标 Papercrane
        mode:
            "none"      - 不修改, 只返回诊断
            "add_memory" - 把波作为 memory 键
            "update_emb" - 把波加到 emb (破坏性, 仅测试用)
    Returns:
        {"applied": bool, "mode": str, "effect": str}
    """
    result = {"applied": False, "mode": mode, "effect": "none"}
    if mode == "none":
        result["effect"] = "no-op"
        return result
    if mode == "add_memory":
        mem = getattr(papercrane_obj, 'memory', None)
        if mem is not None and hasattr(mem, 'remember'):
            try:
                key = f"wave_{wp.metadata.get('strategy', 'unknown')}_{id(wp) & 0xFFFF:04x}"
                mem.remember(key, wp.psi.astype(np.float64))
                result["applied"] = True
                result["effect"] = f"added memory key {key}"
            except Exception as e:
                result["effect"] = f"memory error: {e}"
        return result
    if mode == "update_emb":
        emb = getattr(papercrane_obj, 'emb', None)
        if emb is not None and hasattr(emb, 'update'):
            try:
                # 用 wp 的 psi 作为 token 梯度
                grad = wp.psi.real.astype(np.float64) * 0.01
                # 找一个存在的 token, 或者用 'wave' 占位
                tokens = getattr(emb, '_vocab', []) or ['wave']
                emb_dim = getattr(emb, 'dim', 64)
                # 调整 grad 尺寸到 emb_dim
                if grad.shape[0] < emb_dim:
                    grad = np.tile(grad, emb_dim // grad.shape[0] + 1)[:emb_dim]
                elif grad.shape[0] > emb_dim:
                    grad = grad[:emb_dim]
                for t in tokens[: min(len(tokens), 8)]:
                    emb.update(t, grad, 0.001)
                result["applied"] = True
                result["effect"] = f"updated {min(len(tokens), 8)} embeddings"
            except Exception as e:
                result["effect"] = f"update error: {e}"
        return result
    result["effect"] = f"unknown mode {mode}"
    return result


# ============================================================
# 注册到 SubsystemRegistry
# ============================================================
try:
    register_subsystem(
        name="papercrane",
        encode_fn=_papercrane_encode,
        decode_fn=_papercrane_decode,
        native_type=None,  # 多种类
        version="2.0",  # 升级到 v2
    )
except Exception:
    pass


# ============================================================
# 便捷函数 (顶层 API)
# ============================================================
def encode_papercrane(papercrane_obj) -> WavePacket:
    """便捷编码: papercrane → WavePacket (利用真实内部状态)"""
    return _papercrane_encode(papercrane_obj)


def decode_to_papercrane(wp: WavePacket) -> np.ndarray:
    """便捷解码: WavePacket → papercrane 格式 (默认返回 psi 数组)"""
    return _papercrane_decode(wp)


def apply_wave_to_papercrane(
    wp: WavePacket,
    papercrane_obj,
    mode: str = "add_memory",
) -> Dict[str, Any]:
    """便捷: 把波应用到 Papercrane

    Args:
        wp: 输入波
        papercrane_obj: 目标
        mode: "add_memory" | "update_emb" | "none"
    """
    return _papercrane_apply_to_papercrane(wp, papercrane_obj, mode=mode)


def is_papercrane_available() -> bool:
    """检查 papercrane 是否可用"""
    try:
        from papercrane.papercrane import Papercrane
        return True
    except ImportError:
        return False


def explain_strategy(obj) -> Dict[str, Any]:
    """诊断: 解释 encode 会用哪个策略

    Returns:
        {
            "selected": str,        # 实际选中的策略
            "available": [str, ...], # 所有可用的策略
            "crane_id": str,
            "variant": str,
            "n_layers": int,
            "dim": int,
        }
    """
    info = {
        "available": [],
        "selected": None,
        "crane_id": getattr(obj, 'id', 'unknown'),
    }
    cfg = getattr(obj, 'cfg', None)
    if cfg is not None:
        variant = getattr(cfg, 'variant', 0)
        if hasattr(variant, 'value'):
            variant_int = int(variant.value)
        else:
            variant_int = int(variant)
        info['variant'] = _variant_name(variant_int)
        info['dim'] = int(getattr(cfg, 'dim', 64))
        info['n_layers'] = int(getattr(cfg, 'n_layers', 2))

    # 测试每个策略是否可用
    strategy_names = {
        _strategy_agentic: "agentic",
        _strategy_trained: "trained",
        _strategy_memorized: "memorized",
        _strategy_layerwise: "layerwise",
        _strategy_predictive: "predictive",
        _strategy_structural: "structural",
    }
    for s, name in strategy_names.items():
        try:
            wp = s(obj)
            if wp is not None:
                info['available'].append(name)
                if info['selected'] is None:
                    info['selected'] = name
        except Exception:
            pass
    return info
