"""
Communication Protocol — 联邦学习通信协议

模拟网络通信与优化:
- Message: 类型化消息 (梯度, 模型, 控制)
- CommunicationChannel: 模拟信道 (延迟, 带宽, 丢包)
- Compression: 梯度压缩 (top-k, random-k, 量化)
- AsyncProtocol: 异步通信与陈旧度处理
- BandwidthMonitor: 追踪每客户端带宽使用
- CommunicationCost: 估算总通信成本
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from enum import Enum
import time
import math


# ═══════════════════════════════════════════════════════
# Message — 类型化消息
# ═══════════════════════════════════════════════════════

class MessageType(Enum):
    """消息类型"""
    GRADIENT = "gradient"
    MODEL = "model"
    CONTROL = "control"


@dataclass
class Message:
    """
    类型化消息 — 联邦学习通信的基本单元

    属性:
        msg_type: 消息类型
        sender_id: 发送者ID
        receiver_id: 接收者ID
        data: 消息数据 (梯度字典/模型参数/控制指令)
        round_id: 轮次ID
        timestamp: 发送时间戳
        size_bytes: 消息大小 (字节)
    """
    msg_type: MessageType
    sender_id: int
    receiver_id: int
    data: Dict[str, torch.Tensor]
    round_id: int = 0
    timestamp: float = field(default_factory=time.time)
    size_bytes: int = 0

    def __post_init__(self):
        """计算消息大小"""
        if self.size_bytes == 0 and self.data:
            total_elements = sum(t.numel() for t in self.data.values())
            self.size_bytes = total_elements * 4  # float32 = 4 bytes


# ═══════════════════════════════════════════════════════
# Compression — 梯度压缩
# ═══════════════════════════════════════════════════════

class Compression:
    """
    梯度压缩 — 减少通信开销

    方法:
    - top_k: 保留绝对值最大的k个元素
    - random_k: 随机选择k个元素
    - quantization: 量化为有限精度
    """

    @staticmethod
    def top_k(
        gradients: Dict[str, torch.Tensor], k_ratio: float = 0.1
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Top-K压缩 — 保留绝对值最大的k比例元素

        Args:
            gradients: 梯度字典
            k_ratio: 保留比例 (0~1)

        Returns:
            compressed: 压缩后的梯度
            mask: 压缩掩码 (用于重建)
        """
        compressed = {}
        mask = {}
        for name, grad in gradients.items():
            flat = grad.flatten()
            k = max(1, int(flat.numel() * k_ratio))

            # 找到绝对值最大的k个位置
            _, top_indices = torch.topk(flat.abs(), k)
            top_mask = torch.zeros_like(flat)
            top_mask[top_indices] = 1.0

            compressed_flat = flat * top_mask
            compressed[name] = compressed_flat.reshape(grad.shape)
            mask[name] = top_mask.reshape(grad.shape)

        return compressed, mask

    @staticmethod
    def random_k(
        gradients: Dict[str, torch.Tensor], k_ratio: float = 0.1, seed: Optional[int] = None
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Random-K压缩 — 随机选择k比例元素

        Args:
            gradients: 梯度字典
            k_ratio: 保留比例
            seed: 随机种子

        Returns:
            compressed: 压缩后的梯度
            mask: 压缩掩码
        """
        rng = np.random.RandomState(seed)
        compressed = {}
        mask = {}
        for name, grad in gradients.items():
            flat = grad.flatten()
            k = max(1, int(flat.numel() * k_ratio))

            # 随机选择k个位置
            indices = rng.choice(flat.numel(), size=k, replace=False)
            rand_mask = torch.zeros_like(flat)
            rand_mask[indices] = 1.0

            compressed_flat = flat * rand_mask
            compressed[name] = compressed_flat.reshape(grad.shape)
            mask[name] = rand_mask.reshape(grad.shape)

        return compressed, mask

    @staticmethod
    def quantize(
        gradients: Dict[str, torch.Tensor], n_bits: int = 8
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
        """
        量化压缩 — 将梯度量化为n_bits位

        方法: 均匀量化
        1. 计算梯度范围 [min, max]
        2. 量化到 2^n_bits 个级别
        3. 反量化回浮点

        Args:
            gradients: 梯度字典
            n_bits: 量化位数

        Returns:
            quantized: 量化后的梯度
            scale_info: 量化缩放信息 (用于重建)
        """
        n_levels = 2 ** n_bits
        quantized = {}
        scale_info = {}

        for name, grad in gradients.items():
            grad_min = grad.min().item()
            grad_max = grad.max().item()

            # 避免除零
            grad_range = max(grad_max - grad_min, 1e-8)

            # 量化
            normalized = (grad - grad_min) / grad_range
            quantized_indices = torch.clamp(
                (normalized * (n_levels - 1)).round(), 0, n_levels - 1
            )

            # 反量化
            dequantized = quantized_indices / (n_levels - 1) * grad_range + grad_min
            quantized[name] = dequantized
            scale_info[name] = (grad_min, grad_range)

        return quantized, scale_info

    @staticmethod
    def compression_ratio(
        original: Dict[str, torch.Tensor],
        compressed: Dict[str, torch.Tensor],
    ) -> float:
        """
        计算压缩率 (非零元素比例)

        Args:
            original: 原始梯度
            compressed: 压缩后的梯度

        Returns:
            ratio: 压缩率 (0~1, 越小压缩越多)
        """
        total_orig = sum(t.numel() for t in original.values())
        total_nonzero = sum(
            (t != 0).sum().item() for t in compressed.values()
        )
        return total_nonzero / max(1, total_orig)


# ═══════════════════════════════════════════════════════
# CommunicationChannel — 模拟通信信道
# ═══════════════════════════════════════════════════════

@dataclass
class ChannelConfig:
    """信道配置"""
    latency_ms: float = 10.0       # 基础延迟 (毫秒)
    jitter_ms: float = 2.0         # 延迟抖动
    bandwidth_mbps: float = 100.0  # 带宽 (Mbps)
    packet_loss_rate: float = 0.0  # 丢包率 (0~1)


class CommunicationChannel:
    """
    模拟通信信道 — 带延迟、带宽限制和丢包

    用于测试联邦学习在不同网络条件下的表现。
    """

    def __init__(self, config: ChannelConfig = ChannelConfig()):
        """
        Args:
            config: 信道配置
        """
        self.config = config
        self._delivered: List[Message] = []
        self._dropped: List[Message] = []
        self._total_bytes_sent: int = 0
        self._total_bytes_dropped: int = 0

    def send(self, message: Message) -> bool:
        """
        发送消息 (模拟丢包)

        Args:
            message: 待发送的消息

        Returns:
            delivered: 是否成功送达
        """
        self._total_bytes_sent += message.size_bytes

        # 模拟丢包
        if np.random.random() < self.config.packet_loss_rate:
            self._dropped.append(message)
            self._total_bytes_dropped += message.size_bytes
            return False

        # 计算传输延迟
        transfer_time_ms = (
            message.size_bytes * 8 / (self.config.bandwidth_mbps * 1e6) * 1000
        )
        jitter = np.random.uniform(
            -self.config.jitter_ms, self.config.jitter_ms
        )
        total_delay_ms = self.config.latency_ms + transfer_time_ms + jitter

        # 记录送达消息 (带延迟)
        self._delivered.append(message)
        return True

    def get_stats(self) -> Dict[str, Any]:
        """获取信道统计"""
        total_messages = len(self._delivered) + len(self._dropped)
        return {
            "total_sent": total_messages,
            "delivered": len(self._delivered),
            "dropped": len(self._dropped),
            "drop_rate": len(self._dropped) / max(1, total_messages),
            "total_bytes_sent": self._total_bytes_sent,
            "total_bytes_dropped": self._total_bytes_dropped,
            "bandwidth_mbps": self.config.bandwidth_mbps,
            "latency_ms": self.config.latency_ms,
        }

    def reset(self):
        """重置信道统计"""
        self._delivered.clear()
        self._dropped.clear()
        self._total_bytes_sent = 0
        self._total_bytes_dropped = 0


# ═══════════════════════════════════════════════════════
# AsyncProtocol — 异步通信协议
# ═══════════════════════════════════════════════════════

@dataclass
class StaleGradient:
    """陈旧梯度"""
    client_id: int
    gradients: Dict[str, torch.Tensor]
    staleness: int  # 落后当前轮次的数量
    weight: float


class AsyncProtocol:
    """
    异步通信协议 — 处理陈旧梯度

    当客户端的梯度上传延迟时，其梯度可能基于旧的全局模型。
    需要根据陈旧度调整梯度的权重。

    策略:
    - constant: 所有梯度等权 (忽略陈旧度)
    - linear: 权重 = 1 / (1 + τ), τ为陈旧度
    - polynomial: 权重 = 1 / (1 + τ)^α
    - exponential: 权重 = β^τ
    """

    def __init__(self, staleness_policy: str = "linear", alpha: float = 1.0, beta: float = 0.9):
        """
        Args:
            staleness_policy: 陈旧度策略
            alpha: 多项式衰减指数
            beta: 指数衰减因子
        """
        self.staleness_policy = staleness_policy
        self.alpha = alpha
        self.beta = beta
        self.current_round = 0
        self._buffer: List[StaleGradient] = []

    def compute_weight(self, staleness: int) -> float:
        """
        根据陈旧度计算权重

        Args:
            staleness: 陈旧度 (落后轮数)

        Returns:
            weight: 权重
        """
        if staleness <= 0:
            return 1.0

        if self.staleness_policy == "constant":
            return 1.0
        elif self.staleness_policy == "linear":
            return 1.0 / (1.0 + staleness)
        elif self.staleness_policy == "polynomial":
            return 1.0 / (1.0 + staleness) ** self.alpha
        elif self.staleness_policy == "exponential":
            return self.beta ** staleness
        else:
            raise ValueError(f"Unknown staleness policy: {self.staleness_policy}")

    def submit_gradient(
        self,
        client_id: int,
        gradients: Dict[str, torch.Tensor],
        gradient_round: int,
    ) -> float:
        """
        提交梯度到异步缓冲区

        Args:
            client_id: 客户端ID
            gradients: 梯度
            gradient_round: 梯度对应的轮次

        Returns:
            weight: 根据陈旧度计算的权重
        """
        staleness = self.current_round - gradient_round
        weight = self.compute_weight(staleness)

        self._buffer.append(StaleGradient(
            client_id=client_id,
            gradients=gradients,
            staleness=staleness,
            weight=weight,
        ))
        return weight

    def aggregate_buffer(self) -> Dict[str, torch.Tensor]:
        """
        聚合缓冲区中的梯度 (加权平均)

        Returns:
            aggregated: 聚合后的梯度
        """
        if not self._buffer:
            return {}

        total_weight = sum(sg.weight for sg in self._buffer)
        if total_weight <= 0:
            total_weight = 1.0

        aggregated = {}
        for name in self._buffer[0].gradients.keys():
            weighted_sum = sum(
                (sg.weight / total_weight) * sg.gradients[name]
                for sg in self._buffer
            )
            aggregated[name] = weighted_sum

        return aggregated

    def advance_round(self):
        """推进到下一轮"""
        self.current_round += 1

    def clear_buffer(self):
        """清空缓冲区"""
        self._buffer.clear()


# ═══════════════════════════════════════════════════════
# BandwidthMonitor — 带宽监控
# ═══════════════════════════════════════════════════════

class BandwidthMonitor:
    """
    带宽监控 — 追踪每客户端的带宽使用

    记录:
    - 每客户端上传/下载字节数
    - 总带宽消耗
    - 带宽利用率
    """

    def __init__(self):
        self._upload_bytes: Dict[int, int] = {}
        self._download_bytes: Dict[int, int] = {}
        self._message_count: Dict[int, int] = {}

    def record_upload(self, client_id: int, bytes_sent: int):
        """记录上传字节数"""
        self._upload_bytes[client_id] = self._upload_bytes.get(client_id, 0) + bytes_sent
        self._message_count[client_id] = self._message_count.get(client_id, 0) + 1

    def record_download(self, client_id: int, bytes_received: int):
        """记录下载字节数"""
        self._download_bytes[client_id] = self._download_bytes.get(client_id, 0) + bytes_received

    def get_client_usage(self, client_id: int) -> Dict[str, Any]:
        """获取指定客户端的带宽使用"""
        return {
            "client_id": client_id,
            "upload_bytes": self._upload_bytes.get(client_id, 0),
            "download_bytes": self._download_bytes.get(client_id, 0),
            "total_bytes": self._upload_bytes.get(client_id, 0) + self._download_bytes.get(client_id, 0),
            "message_count": self._message_count.get(client_id, 0),
        }

    def get_total_usage(self) -> Dict[str, Any]:
        """获取总带宽使用"""
        total_upload = sum(self._upload_bytes.values())
        total_download = sum(self._download_bytes.values())
        return {
            "total_upload_bytes": total_upload,
            "total_download_bytes": total_download,
            "total_bytes": total_upload + total_download,
            "n_clients": len(self._upload_bytes),
            "avg_upload_per_client": total_upload / max(1, len(self._upload_bytes)),
        }

    def reset(self):
        """重置监控"""
        self._upload_bytes.clear()
        self._download_bytes.clear()
        self._message_count.clear()


# ═══════════════════════════════════════════════════════
# CommunicationCost — 通信成本估算
# ═══════════════════════════════════════════════════════

class CommunicationCost:
    """
    通信成本估算 — 估算联邦训练的总通信成本

    考虑:
    - 模型参数量
    - 客户端数量
    - 训练轮数
    - 压缩率
    """

    @staticmethod
    def estimate_per_round(
        n_params: int,
        n_clients: int,
        bytes_per_param: int = 4,
        compression_ratio: float = 1.0,
    ) -> Dict[str, float]:
        """
        估算每轮通信成本

        Args:
            n_params: 模型参数数量
            n_clients: 客户端数量
            bytes_per_param: 每参数字节数
            compression_ratio: 压缩率 (1.0 = 无压缩)

        Returns:
            cost: 通信成本信息
        """
        # 每客户端上传量 (梯度)
        upload_per_client = n_params * bytes_per_param * compression_ratio
        # 每客户端下载量 (全局模型)
        download_per_client = n_params * bytes_per_param

        total_upload = upload_per_client * n_clients
        total_download = download_per_client * n_clients
        total_per_round = total_upload + total_download

        return {
            "upload_per_client_bytes": upload_per_client,
            "download_per_client_bytes": download_per_client,
            "total_upload_bytes": total_upload,
            "total_download_bytes": total_download,
            "total_per_round_bytes": total_per_round,
            "total_per_round_mb": total_per_round / (1024 * 1024),
        }

    @staticmethod
    def estimate_total(
        n_params: int,
        n_clients: int,
        n_rounds: int,
        bytes_per_param: int = 4,
        compression_ratio: float = 1.0,
    ) -> Dict[str, float]:
        """
        估算总通信成本

        Args:
            n_params: 模型参数数量
            n_clients: 客户端数量
            n_rounds: 训练轮数
            bytes_per_param: 每参数字节数
            compression_ratio: 压缩率

        Returns:
            cost: 总通信成本信息
        """
        per_round = CommunicationCost.estimate_per_round(
            n_params, n_clients, bytes_per_param, compression_ratio
        )
        total_bytes = per_round["total_per_round_bytes"] * n_rounds

        return {
            "total_bytes": total_bytes,
            "total_mb": total_bytes / (1024 * 1024),
            "total_gb": total_bytes / (1024 * 1024 * 1024),
            "per_round_mb": per_round["total_per_round_mb"],
            "n_rounds": n_rounds,
            "n_clients": n_clients,
            "n_params": n_params,
            "compression_ratio": compression_ratio,
        }
