"""
视觉感知 — 将 2D 图像编码为波域张量

核心组件:
- VisualEncoder: CNN 编码器 (Conv2D → flatten → project)
- ColorChannelExtractor: RGB → 3 波通道
- MotionDetector: 帧差 → 运动向量 → 波相位偏移
- PatternRecognizer: 模板匹配 → 波振幅调制

纯 numpy 实现，无 torch 依赖。
"""

import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass

import torch

from wave_domain.core.wave_tensor import ComplexWaveTensor


# ───────── 工具函数 ─────────

def _numpy_to_wave(amplitude: np.ndarray, phase: np.ndarray) -> ComplexWaveTensor:
    """将 numpy 振幅/相位数组转换为 ComplexWaveTensor"""
    amp_tensor = torch.from_numpy(np.ascontiguousarray(amplitude)).float()
    phase_tensor = torch.from_numpy(np.ascontiguousarray(phase)).float()
    return ComplexWaveTensor(amplitude=amp_tensor, phase=phase_tensor)


def _conv2d_numpy(image: np.ndarray, kernel: np.ndarray,
                  stride: int = 1, padding: int = 0) -> np.ndarray:
    """
    纯 numpy 实现的 2D 卷积

    Args:
        image: 输入图像 (H, W) 或 (C, H, W)
        kernel: 卷积核 (kH, kW) 或 (C_out, C_in, kH, kW)
        stride: 步长
        padding: 填充
    """
    if image.ndim == 2:
        image = image[np.newaxis, np.newaxis, :, :]  # (1, 1, H, W)
    elif image.ndim == 3:
        image = image[np.newaxis, :, :, :]  # (1, C, H, W)

    if kernel.ndim == 2:
        kernel = kernel[np.newaxis, np.newaxis, :, :]  # (1, 1, kH, kW)
    elif kernel.ndim == 3:
        kernel = kernel[np.newaxis, :, :, :]  # (1, C, kH, kW)

    n, c_in, h, w = image.shape
    c_out, c_in_k, kh, kw = kernel.shape
    assert c_in == c_in_k, f"通道不匹配: image {c_in}, kernel {c_in_k}"

    if padding > 0:
        image = np.pad(image, ((0, 0), (0, 0), (padding, padding), (padding, padding)),
                       mode='constant', constant_values=0)

    _, _, h_pad, w_pad = image.shape
    h_out = (h_pad - kh) // stride + 1
    w_out = (w_pad - kw) // stride + 1

    output = np.zeros((n, c_out, h_out, w_out), dtype=np.float64)

    for i in range(h_out):
        for j in range(w_out):
            h_start = i * stride
            w_start = j * stride
            patch = image[:, :, h_start:h_start + kh, w_start:w_start + kw]
            output[:, :, i, j] = np.sum(patch * kernel, axis=(1, 2, 3))

    return output


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)


# ───────── VisualEncoder ─────────

class VisualEncoder:
    """
    视觉编码器: Conv2D 层 → flatten → 投影到波维度

    简单 CNN:
        Conv(3→8, 3x3) → ReLU → Pool(2x2)
        Conv(8→16, 3x3) → ReLU → Pool(2x2)
        Flatten → Linear → wave_dim

    Args:
        wave_dim: 输出波张量维度
        seed: 随机种子
    """

    def __init__(self, wave_dim: int = 128, seed: int = 42):
        self.wave_dim = wave_dim
        rng = np.random.RandomState(seed)

        # Conv1: 3→8, 3x3
        self.conv1_weight = rng.randn(8, 3, 3, 3) * 0.1
        self.conv1_bias = np.zeros(8)

        # Conv2: 8→16, 3x3
        self.conv2_weight = rng.randn(16, 8, 3, 3) * 0.1
        self.conv2_bias = np.zeros(16)

        # 投影矩阵 (延迟初始化，取决于输入尺寸)
        self._proj_weight = None
        self._proj_bias = None
        self._rng = rng

    def _init_proj(self, flat_dim: int):
        """延迟初始化投影层"""
        if self._proj_weight is None or self._proj_weight.shape[1] != flat_dim:
            self._proj_weight = self._rng.randn(self.wave_dim, flat_dim) * 0.01
            self._proj_bias = np.zeros(self.wave_dim)

    def encode(self, image: np.ndarray) -> ComplexWaveTensor:
        """
        将 2D 图像编码为波张量

        Args:
            image: 输入图像 (H, W, 3) 或 (H, W), 值域 [0, 255] 或 [0, 1]

        Returns:
            ComplexWaveTensor, shape (wave_dim,)
        """
        # 归一化到 [0, 1]
        img = image.astype(np.float64)
        if img.max() > 1.0:
            img = img / 255.0

        # 确保通道维度在前: (C, H, W)，且 C=3
        if img.ndim == 2:
            # 灰度 → 3通道 (复制)
            img = np.stack([img, img, img], axis=0)  # (3, H, W)
        elif img.ndim == 3 and img.shape[2] == 3:
            img = img.transpose(2, 0, 1)  # (3, H, W)
        elif img.ndim == 3 and img.shape[0] != 3:
            # 任意单通道 → 3通道
            img = np.stack([img[0], img[0], img[0]], axis=0)  # (3, H, W)

        # Conv1 + ReLU + MaxPool(2x2)
        x = _conv2d_numpy(img, self.conv1_weight, stride=1, padding=1)
        x = x[0] + self.conv1_bias[:, np.newaxis, np.newaxis]
        x = _relu(x)
        # MaxPool 2x2
        c, h, w = x.shape
        h2, w2 = h // 2, w // 2
        x = x[:, :h2 * 2, :w2 * 2].reshape(c, h2, 2, w2, 2).max(axis=(2, 4))

        # Conv2 + ReLU + MaxPool(2x2)
        x = _conv2d_numpy(x, self.conv2_weight, stride=1, padding=1)
        x = x[0] + self.conv2_bias[:, np.newaxis, np.newaxis]
        x = _relu(x)
        c, h, w = x.shape
        h2, w2 = h // 2, w // 2
        if h2 > 0 and w2 > 0:
            x = x[:, :h2 * 2, :w2 * 2].reshape(c, h2, 2, w2, 2).max(axis=(2, 4))

        # Flatten
        flat = x.flatten()
        flat_dim = flat.shape[0]

        # 投影
        self._init_proj(flat_dim)
        projected = self._proj_weight @ flat + self._proj_bias

        # 转为波张量: 振幅 = |projected|, 相位 = sign(projected) * π/2
        amplitude = np.abs(projected)
        phase = np.where(projected >= 0, 0.0, np.pi)

        return _numpy_to_wave(amplitude, phase)


# ───────── ColorChannelExtractor ─────────

class ColorChannelExtractor:
    """
    颜色通道提取器: 将 RGB 图像分离为 3 个波通道

    R → 红色波通道 (高振幅, 低相位)
    G → 绿色波通道 (中振幅, 中相位)
    B → 蓝色波通道 (低振幅, 高相位)

    Args:
        target_dim: 每个通道的目标波维度
    """

    def __init__(self, target_dim: int = 64):
        self.target_dim = target_dim

    def extract(self, image: np.ndarray) -> Tuple[ComplexWaveTensor, ComplexWaveTensor, ComplexWaveTensor]:
        """
        分离 RGB 为 3 个波通道

        Args:
            image: (H, W, 3) RGB 图像

        Returns:
            (red_wave, green_wave, blue_wave) 各 shape (target_dim,)
        """
        img = image.astype(np.float64)
        if img.max() > 1.0:
            img = img / 255.0

        r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]

        def channel_to_wave(channel: np.ndarray, phase_offset: float) -> ComplexWaveTensor:
            flat = channel.flatten()
            # 下采样或上采样到 target_dim
            indices = np.linspace(0, len(flat) - 1, self.target_dim).astype(int)
            sampled = flat[indices]
            amplitude = np.abs(sampled)
            phase = np.full(self.target_dim, phase_offset) + sampled * np.pi
            return _numpy_to_wave(amplitude, phase)

        red_wave = channel_to_wave(r, phase_offset=0.0)
        green_wave = channel_to_wave(g, phase_offset=2 * np.pi / 3)
        blue_wave = channel_to_wave(b, phase_offset=4 * np.pi / 3)

        return red_wave, green_wave, blue_wave


# ───────── MotionDetector ─────────

class MotionDetector:
    """
    运动检测器: 帧差分 → 运动向量 → 波相位偏移

    通过相邻帧差分检测运动区域，计算运动向量，
    将运动方向编码为相位偏移，运动强度编码为振幅。

    Args:
        threshold: 运动检测阈值
        block_size: 运动向量计算块大小
    """

    def __init__(self, threshold: float = 0.05, block_size: int = 8):
        self.threshold = threshold
        self.block_size = block_size

    def detect(self, frame_prev: np.ndarray, frame_curr: np.ndarray) -> ComplexWaveTensor:
        """
        检测两帧之间的运动，编码为波张量

        Args:
            frame_prev: 前一帧 (H, W) 或 (H, W, 3)
            frame_curr: 当前帧 (H, W) 或 (H, W, 3)

        Returns:
            ComplexWaveTensor, shape (n_blocks,), 每个块的运动编码
        """
        # 转灰度
        prev = self._to_gray(frame_prev)
        curr = self._to_gray(frame_curr)

        # 帧差分
        diff = np.abs(curr.astype(np.float64) - prev.astype(np.float64))
        if diff.max() > 1.0:
            diff = diff / 255.0

        h, w = diff.shape
        bs = self.block_size
        n_h = h // bs
        n_w = w // bs

        if n_h == 0 or n_w == 0:
            # 图像太小，直接返回
            mean_motion = float(np.mean(diff))
            amp = np.array([mean_motion])
            pha = np.array([0.0])
            return _numpy_to_wave(amp, pha)

        amplitudes = []
        phases = []

        for i in range(n_h):
            for j in range(n_w):
                block = diff[i * bs:(i + 1) * bs, j * bs:(j + 1) * bs]
                motion_strength = np.mean(block)

                if motion_strength > self.threshold:
                    # 计算块内运动方向 (简化: 用梯度方向近似)
                    block_prev = prev[i * bs:(i + 1) * bs, j * bs:(j + 1) * bs].astype(np.float64)
                    block_curr = curr[i * bs:(i + 1) * bs, j * bs:(j + 1) * bs].astype(np.float64)

                    # 水平和垂直位移估计
                    dx = np.mean(block_curr - np.roll(block_prev, 1, axis=1))
                    dy = np.mean(block_curr - np.roll(block_prev, 1, axis=0))

                    direction = np.arctan2(dy, dx)
                else:
                    direction = 0.0
                    motion_strength = 0.0

                amplitudes.append(motion_strength)
                phases.append(direction)

        amplitude = np.array(amplitudes)
        phase = np.array(phases)

        return _numpy_to_wave(amplitude, phase)

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        """转灰度"""
        if frame.ndim == 3 and frame.shape[2] == 3:
            return 0.299 * frame[:, :, 0] + 0.587 * frame[:, :, 1] + 0.114 * frame[:, :, 2]
        return frame


# ───────── PatternRecognizer ─────────

class PatternRecognizer:
    """
    模式识别器: 模板匹配 → 波振幅调制

    在图像中搜索模板，匹配强度编码为波振幅，
    匹配位置编码为波相位。

    Args:
        method: 匹配方法 ("ncc" 归一化互相关, "ssd" 平方差和)
    """

    def __init__(self, method: str = "ncc"):
        self.method = method

    def recognize(self, image: np.ndarray, template: np.ndarray) -> ComplexWaveTensor:
        """
        在图像中匹配模板，返回波张量

        Args:
            image: 输入图像 (H, W) 或 (H, W, C)
            template: 模板 (th, tw) 或 (th, tw, C)

        Returns:
            ComplexWaveTensor, shape (n_positions,), 每个滑动位置的匹配度
        """
        img = image.astype(np.float64)
        tmpl = template.astype(np.float64)

        if img.ndim == 3:
            img = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        if tmpl.ndim == 3:
            tmpl = 0.299 * tmpl[:, :, 0] + 0.587 * tmpl[:, :, 1] + 0.114 * tmpl[:, :, 2]

        h, w = img.shape
        th, tw = tmpl.shape

        if th > h or tw > w:
            # 模板大于图像，返回零波
            return _numpy_to_wave(np.array([0.0]), np.array([0.0]))

        # 归一化
        tmpl_norm = tmpl - np.mean(tmpl)
        tmpl_std = np.std(tmpl)
        if tmpl_std < 1e-10:
            tmpl_std = 1.0

        h_out = h - th + 1
        w_out = w - tw + 1

        scores = []
        positions = []

        for i in range(h_out):
            for j in range(w_out):
                patch = img[i:i + th, j:j + tw]
                patch_norm = patch - np.mean(patch)
                patch_std = np.std(patch)
                if patch_std < 1e-10:
                    patch_std = 1.0

                if self.method == "ncc":
                    ncc = np.sum(patch_norm * tmpl_norm) / (patch_std * tmpl_std * th * tw)
                    scores.append(ncc)
                else:  # ssd
                    ssd = np.sum((patch - tmpl) ** 2) / (th * tw)
                    scores.append(-ssd)  # 取负，越大越好

                # 位置编码为相位
                pos_phase = np.arctan2(i, j + 1)
                positions.append(pos_phase)

        amplitude = np.abs(np.array(scores))
        phase = np.array(positions)

        return _numpy_to_wave(amplitude, phase)
