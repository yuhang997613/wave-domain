"""WP-1: Calabi-Yau → papercrane 嵌入

把 string_world 的 CalabiYauState 嵌入 papercrane.WaveEmbedding,
实现弦论态在波域中的高效表示与运算。
"""
from __future__ import annotations

import numpy as np
import math
from typing import Optional, TYPE_CHECKING

from ..core.wave_packet import WavePacket

if TYPE_CHECKING:
    from papercrane.wave_embedding import WaveEmbedding


class CalabiYauWaveEmbedding:
    """Calabi-Yau 态 → WavePacket 桥接

    设计:
        - 输入: CalabiYauState (有 coordinates 字段) 或 np.ndarray
        - 中间: WaveEmbedding (papercrane) 把坐标嵌入 dim 维复空间
        - 输出: WavePacket

    注意: 此桥接**不要求** string_world 已完整安装;
          CalabiYauState 字段名是启发式的, 失败时回退到原始数组处理。
    """

    def __init__(self, dim: int = 256, mode: str = "trainable"):
        """
        Args:
            dim: 嵌入维度
            mode: 嵌入模式 (trainable / random / hash)
        """
        self.dim = dim
        self.mode = mode
        self._embed = None
        self._try_init_embed()

    def _try_init_embed(self):
        """尝试从 papercrane 导入 WaveEmbedding, 失败则回退"""
        try:
            from papercrane.wave_embedding import WaveEmbedding
            self._embed = WaveEmbedding(dim=self.dim, mode=self.mode)
        except Exception:
            self._embed = None

    def encode(self, cy_state) -> WavePacket:
        """Calabi-Yau 态 → WavePacket

        Args:
            cy_state: CalabiYauState 对象 或 np.ndarray
        """
        coords = self._extract_coords(cy_state)
        psi = self._embed_coords(coords)
        return WavePacket(psi=psi, origin="string_world", domain="calabi_yau")

    def decode(self, wp: WavePacket):
        """WavePacket → Calabi-Yau 坐标"""
        coords = self._decode_psi(wp.psi)
        return coords

    def _extract_coords(self, cy_state) -> np.ndarray:
        """提取坐标"""
        if isinstance(cy_state, np.ndarray):
            return cy_state.astype(np.complex128).flatten()
        if hasattr(cy_state, 'coordinates'):
            return np.asarray(cy_state.coordinates, dtype=np.complex128).flatten()
        if hasattr(cy_state, 'coords'):
            return np.asarray(cy_state.coords, dtype=np.complex128).flatten()
        if hasattr(cy_state, 'moduli'):
            return np.asarray(cy_state.moduli, dtype=np.complex128).flatten()
        # 兜底: 当作数组
        try:
            return np.asarray(cy_state, dtype=np.complex128).flatten()
        except Exception as e:
            raise TypeError(f"无法提取 Calabi-Yau 坐标: {type(cy_state).__name__}, {e}")

    def _embed_coords(self, coords: np.ndarray) -> np.ndarray:
        """坐标 → dim 维复数张量"""
        if self._embed is not None:
            try:
                # 优先用 papercrane.WaveEmbedding
                psi = self._embed(coords)
                # 确保是复数
                if not np.iscomplexobj(psi):
                    psi = psi.astype(np.complex128)
                # 归一化
                n = np.linalg.norm(psi)
                if n > 0:
                    psi = psi / n
                return psi
            except Exception:
                pass
        # 回退: 简单填充
        return self._simple_embed(coords)

    def _simple_embed(self, coords: np.ndarray) -> np.ndarray:
        """简单嵌入 (无 papercrane 时)"""
        flat = coords.flatten().real.astype(np.float64)
        n = len(flat)
        if n < self.dim:
            padded = np.zeros(self.dim)
            padded[:n] = flat
            flat = padded
        else:
            flat = flat[:self.dim]
        # 归一化
        norm = np.linalg.norm(flat)
        if norm > 0:
            flat = flat / norm
        # 加相位
        phase = np.sum(flat) % (2 * np.pi)
        return flat.astype(np.complex128) * np.exp(1j * phase)

    def _decode_psi(self, psi: np.ndarray) -> np.ndarray:
        """psi → 坐标"""
        if self._embed is not None and hasattr(self._embed, 'inverse'):
            try:
                return np.asarray(self._embed.inverse(psi))
            except Exception:
                pass
        # 回退: 取实部
        return psi.real

    def to_wave_packet(self, cy_state) -> WavePacket:
        """便捷方法"""
        return self.encode(cy_state)

    def roundtrip_test(self, cy_state, atol: float = 1e-5) -> bool:
        """验证往返精度"""
        wp = self.encode(cy_state)
        coords_back = self.decode(wp)
        coords_orig = self._extract_coords(cy_state)
        if len(coords_back) != len(coords_orig):
            # 维度不匹配时, 截断
            min_len = min(len(coords_back), len(coords_orig))
            return bool(np.allclose(coords_back[:min_len].real,
                                     coords_orig[:min_len].real,
                                     atol=atol))
        return bool(np.allclose(coords_back.real, coords_orig.real, atol=atol))

    def __repr__(self) -> str:
        return f"CalabiYauWaveEmbedding(dim={self.dim}, mode={self.mode}, has_embed={self._embed is not None})"
