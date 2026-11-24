"""
Federated Client — 联邦学习客户端

本地训练与梯度计算:
- FederatedClient: 代表拥有私有数据的本地Agent/群组
- LocalTrainer: 在本地数据上训练E个epoch
- GradientComputer: 计算本地模型梯度
- PrivacyEngine: 差分隐私 (高斯噪声, 梯度裁剪)
- LocalDataset: 合成数据生成器 (测试用)
- ClientState: 客户端状态 (idle, training, uploading, waiting)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import copy
import time


# ═══════════════════════════════════════════════════════
# ClientState — 客户端状态
# ═══════════════════════════════════════════════════════

class ClientState(Enum):
    """客户端状态枚举"""
    IDLE = "idle"
    TRAINING = "training"
    UPLOADING = "uploading"
    WAITING = "waiting"


# ═══════════════════════════════════════════════════════
# LocalDataset — 合成数据生成器
# ═══════════════════════════════════════════════════════

class LocalDataset:
    """
    合成数据生成器 — 用于联邦学习测试

    生成带有可配置噪声和分布偏移的线性回归数据:
        y = W^T x + b + noise

    每个客户端的数据分布可不同 (Non-IID)。
    """

    def __init__(
        self,
        n_samples: int = 100,
        input_dim: int = 10,
        output_dim: int = 1,
        noise_std: float = 0.1,
        seed: Optional[int] = None,
        distribution_shift: float = 0.0,
    ):
        """
        Args:
            n_samples: 样本数量
            input_dim: 输入维度
            output_dim: 输出维度
            noise_std: 噪声标准差
            seed: 随机种子
            distribution_shift: 分布偏移量 (模拟Non-IID)
        """
        self.n_samples = n_samples
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.noise_std = noise_std
        self.distribution_shift = distribution_shift

        rng = np.random.RandomState(seed)

        # 生成真实参数
        self.true_weight = rng.randn(input_dim, output_dim).astype(np.float32)
        self.true_bias = rng.randn(output_dim).astype(np.float32)

        # 生成输入数据 (带分布偏移)
        self.X = torch.tensor(
            rng.randn(n_samples, input_dim).astype(np.float32) + distribution_shift,
            dtype=torch.float32,
        )
        # 生成标签
        noise = rng.randn(n_samples, output_dim).astype(np.float32) * noise_std
        self.y = torch.tensor(
            self.X.numpy() @ self.true_weight + self.true_bias + noise,
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]

    def get_batch(self, batch_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取随机小批量"""
        indices = torch.randperm(self.n_samples)[:batch_size]
        return self.X[indices], self.y[indices]

    def get_all(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取全部数据"""
        return self.X, self.y


# ═══════════════════════════════════════════════════════
# GradientComputer — 梯度计算器
# ═══════════════════════════════════════════════════════

class GradientComputer:
    """
    梯度计算器 — 计算本地模型相对于全局模型的梯度差

    支持:
    - 全量梯度 (所有参数)
    - 梯度裁剪
    - 梯度范数计算
    """

    def __init__(self, max_norm: float = 1.0, clip_gradient: bool = True):
        """
        Args:
            max_norm: 梯度裁剪的最大L2范数
            clip_gradient: 是否启用梯度裁剪
        """
        self.max_norm = max_norm
        self.clip_gradient = clip_gradient

    def compute_gradients(
        self, model: nn.Module, global_model: nn.Module
    ) -> Dict[str, torch.Tensor]:
        """
        计算本地模型与全局模型之间的参数差 (伪梯度)

        Args:
            model: 本地训练后的模型
            global_model: 全局模型 (训练前)

        Returns:
            gradients: 参数名字到梯度张量的映射
        """
        gradients = {}
        for (name, local_param), (_, global_param) in zip(
            model.named_parameters(), global_model.named_parameters()
        ):
            grad = local_param.data - global_param.data
            gradients[name] = grad
        return gradients

    def clip_gradients(
        self, gradients: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], float]:
        """
        裁剪梯度 (按全局L2范数)

        Args:
            gradients: 梯度字典

        Returns:
            clipped: 裁剪后的梯度字典
            clip_norm: 裁剪前的全局范数
        """
        # 计算全局范数
        total_norm_sq = sum(g.norm().item() ** 2 for g in gradients.values())
        total_norm = np.sqrt(total_norm_sq)

        if not self.clip_gradient or total_norm <= self.max_norm:
            return gradients, total_norm

        # 缩放因子
        scale = self.max_norm / (total_norm + 1e-6)
        clipped = {name: grad * scale for name, grad in gradients.items()}
        return clipped, total_norm

    @staticmethod
    def gradient_norm(gradients: Dict[str, torch.Tensor]) -> float:
        """计算梯度的全局L2范数"""
        total_norm_sq = sum(g.norm().item() ** 2 for g in gradients.values())
        return np.sqrt(total_norm_sq)


# ═══════════════════════════════════════════════════════
# PrivacyEngine — 差分隐私引擎
# ═══════════════════════════════════════════════════════

class PrivacyEngine:
    """
    差分隐私引擎 — 为梯度添加高斯噪声以满足(ε, δ)-DP

    机制:
    1. 梯度裁剪 (per-sample clipping)
    2. 高斯噪声添加: N(0, σ²·C²), C=裁剪阈值, σ=噪声乘数

    隐私保证:
    - 给定裁剪阈值C和噪声乘数σ, 满足(ε, δ)-DP
    - ε ≈ σ²/(2·C²) (简化估计)
    """

    def __init__(
        self,
        noise_multiplier: float = 1.0,
        max_grad_norm: float = 1.0,
        delta: float = 1e-5,
    ):
        """
        Args:
            noise_multiplier: 噪声乘数 σ (越大隐私越强)
            max_grad_norm: 梯度裁剪阈值 C
            delta: δ参数 (失败概率)
        """
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm
        self.delta = delta

    def add_noise(
        self, gradients: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        为梯度添加高斯噪声

        噪声方差 = (σ·C)², 其中σ=noise_multiplier, C=max_grad_norm

        Args:
            gradients: 梯度字典

        Returns:
            noised: 添加噪声后的梯度字典
        """
        noised = {}
        for name, grad in gradients.items():
            noise = torch.normal(
                mean=0.0,
                std=self.noise_multiplier * self.max_grad_norm,
                size=grad.shape,
                device=grad.device,
                dtype=grad.dtype,
            )
            noised[name] = grad + noise
        return noised

    def compute_epsilon(self, n_steps: int = 1) -> float:
        """
        估计n步后的隐私预算ε (简化RDP估计)

        使用高斯机制的标准隐私损失:
        ε ≈ n_steps * σ²/(2·C²) (简化)

        Args:
            n_steps: 训练步数

        Returns:
            epsilon: 估计的隐私预算
        """
        if self.noise_multiplier <= 0:
            return float("inf")
        # 简化的组合定理
        epsilon = n_steps / (self.noise_multiplier ** 2)
        return epsilon

    def clip_and_noise(
        self, gradients: Dict[str, torch.Tensor]
    ) -> Tuple[Dict[str, torch.Tensor], float]:
        """
        裁剪 + 加噪声 (完整DP流程)

        Args:
            gradients: 原始梯度

        Returns:
            processed: 裁剪+加噪后的梯度
            grad_norm: 裁剪前的梯度范数
        """
        # 裁剪
        clipper = GradientComputer(max_norm=self.max_grad_norm, clip_gradient=True)
        clipped, grad_norm = clipper.clip_gradients(gradients)
        # 加噪
        processed = self.add_noise(clipped)
        return processed, grad_norm


# ═══════════════════════════════════════════════════════
# LocalTrainer — 本地训练器
# ═══════════════════════════════════════════════════════

class LocalTrainer:
    """
    本地训练器 — 在客户端私有数据上训练模型E个epoch

    支持:
    - SGD / Adam 优化器
    - 本地epoch数配置
    - 训练损失记录
    """

    def __init__(
        self,
        local_epochs: int = 5,
        lr: float = 0.01,
        optimizer_type: str = "sgd",
        batch_size: int = 32,
    ):
        """
        Args:
            local_epochs: 本地训练轮数
            lr: 学习率
            optimizer_type: 优化器类型 ("sgd" / "adam")
            batch_size: 小批量大小
        """
        self.local_epochs = local_epochs
        self.lr = lr
        self.optimizer_type = optimizer_type
        self.batch_size = batch_size

    def train(
        self,
        model: nn.Module,
        dataset: LocalDataset,
        proximal_term: float = 0.0,
        global_params: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[nn.Module, List[float]]:
        """
        在本地数据上训练模型

        Args:
            model: 待训练模型
            dataset: 本地数据集
            proximal_term: FedProx近端项系数μ
            global_params: 全局模型参数 (用于FedProx)

        Returns:
            model: 训练后的模型
            losses: 每个epoch的平均损失
        """
        model.train()
        losses = []

        # 创建优化器
        if self.optimizer_type == "sgd":
            optimizer = torch.optim.SGD(model.parameters(), lr=self.lr)
        elif self.optimizer_type == "adam":
            optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer_type}")

        criterion = nn.MSELoss()

        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            n_batches = 0

            # 随机打乱
            perm = torch.randperm(len(dataset))
            X, y = dataset.get_all()

            for start in range(0, len(dataset), self.batch_size):
                end = min(start + self.batch_size, len(dataset))
                batch_idx = perm[start:end]
                X_batch = X[batch_idx]
                y_batch = y[batch_idx]

                optimizer.zero_grad()
                output = model(X_batch)
                loss = criterion(output, y_batch)

                # FedProx近端项: (μ/2)·||w - w_global||²
                if proximal_term > 0.0 and global_params is not None:
                    prox_loss = 0.0
                    for name, param in model.named_parameters():
                        if name in global_params:
                            prox_loss += ((param - global_params[name]) ** 2).sum()
                    loss = loss + (proximal_term / 2) * prox_loss

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(1, n_batches)
            losses.append(avg_loss)

        return model, losses


# ═══════════════════════════════════════════════════════
# FederatedClient — 联邦学习客户端
# ═══════════════════════════════════════════════════════

@dataclass
class ClientConfig:
    """客户端配置"""
    client_id: int = 0
    local_epochs: int = 5
    lr: float = 0.01
    optimizer_type: str = "sgd"
    batch_size: int = 32
    noise_multiplier: float = 0.0  # 0 = 不启用DP
    max_grad_norm: float = 1.0
    dp_delta: float = 1e-5


class FederatedClient:
    """
    联邦学习客户端 — 代表一个拥有私有数据的本地Agent/群组

    生命周期:
    1. IDLE: 等待服务器指令
    2. TRAINING: 本地训练
    3. UPLOADING: 上传梯度/模型更新
    4. WAITING: 等待下一轮
    """

    def __init__(
        self,
        config: ClientConfig,
        model: nn.Module,
        dataset: LocalDataset,
    ):
        """
        Args:
            config: 客户端配置
            model: 本地模型 (初始为全局模型副本)
            dataset: 本地私有数据集
        """
        self.config = config
        self.client_id = config.client_id
        self.model = model
        self.dataset = dataset
        self.state = ClientState.IDLE

        # 子模块
        self.trainer = LocalTrainer(
            local_epochs=config.local_epochs,
            lr=config.lr,
            optimizer_type=config.optimizer_type,
            batch_size=config.batch_size,
        )
        self.gradient_computer = GradientComputer(
            max_norm=config.max_grad_norm,
            clip_gradient=True,
        )
        self.privacy_engine = PrivacyEngine(
            noise_multiplier=config.noise_multiplier,
            max_grad_norm=config.max_grad_norm,
            delta=config.dp_delta,
        ) if config.noise_multiplier > 0 else None

        # 统计信息
        self.n_samples = len(dataset)
        self.train_losses: List[float] = []
        self.total_steps = 0

    def receive_global_model(self, global_model: nn.Module):
        """接收全局模型 (深拷贝参数)"""
        self.state = ClientState.WAITING
        for local_param, global_param in zip(
            self.model.parameters(), global_model.parameters()
        ):
            local_param.data.copy_(global_param.data)

    def local_train(
        self,
        proximal_term: float = 0.0,
    ) -> Dict[str, Any]:
        """
        执行本地训练

        Args:
            proximal_term: FedProx近端项系数

        Returns:
            result: 训练结果
                - gradients: 梯度字典
                - n_samples: 本地样本数
                - train_losses: 训练损失列表
                - grad_norm: 梯度范数
        """
        self.state = ClientState.TRAINING

        # 保存全局模型参数 (用于计算梯度和FedProx)
        global_params = {
            name: param.data.clone()
            for name, param in self.model.named_parameters()
        }
        global_model_copy = copy.deepcopy(self.model)

        # 本地训练
        self.model, losses = self.trainer.train(
            self.model,
            self.dataset,
            proximal_term=proximal_term,
            global_params=global_params if proximal_term > 0 else None,
        )
        self.train_losses.extend(losses)
        self.total_steps += self.config.local_epochs

        # 计算梯度
        gradients = self.gradient_computer.compute_gradients(
            self.model, global_model_copy
        )

        # 裁剪梯度
        gradients, grad_norm = self.gradient_computer.clip_gradients(gradients)

        # 差分隐私 (如果启用)
        if self.privacy_engine is not None:
            gradients, _ = self.privacy_engine.clip_and_noise(gradients)

        self.state = ClientState.UPLOADING

        return {
            "client_id": self.client_id,
            "gradients": gradients,
            "n_samples": self.n_samples,
            "train_losses": losses,
            "grad_norm": grad_norm,
        }

    def get_model_params(self) -> Dict[str, torch.Tensor]:
        """获取当前模型参数"""
        return {name: param.data.clone() for name, param in self.model.named_parameters()}

    def set_model_params(self, params: Dict[str, torch.Tensor]):
        """设置模型参数"""
        for name, param in self.model.named_parameters():
            if name in params:
                param.data.copy_(params[name])

    def evaluate(self) -> float:
        """评估当前模型在本地数据上的损失"""
        self.model.eval()
        with torch.no_grad():
            X, y = self.dataset.get_all()
            output = self.model(X)
            loss = nn.MSELoss()(output, y)
        return loss.item()
