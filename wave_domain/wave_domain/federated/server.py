"""
Federated Server — 联邦学习服务器

协调训练轮次与全局模型管理:
- FederatedServer: 协调训练轮次
- AggregationStrategy: FedAvg, FedProx, FedNova, SCAFFOLD
- ClientSelector: 随机/优先级/资源感知选择
- RoundManager: 跟踪轮次进度、超时处理
- GlobalModel: 共享模型状态与版本控制
- ConvergenceDetector: 检测收敛 (损失平台, 梯度范数)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from enum import Enum
import copy
import time
import math

from wave_domain.federated.client import FederatedClient, ClientState


# ═══════════════════════════════════════════════════════
# AggregationStrategy — 聚合策略
# ═══════════════════════════════════════════════════════

class AggregationStrategy(Enum):
    """聚合策略枚举"""
    FEDAVG = "fedavg"
    FEDPROX = "fedprox"
    FEDNOVA = "fednova"
    SCAFFOLD = "scaffold"


def fedavg_aggregate(
    gradients_list: List[Dict[str, torch.Tensor]],
    weights: List[float],
) -> Dict[str, torch.Tensor]:
    """
    FedAvg聚合 — 加权平均梯度

    w_{t+1} = w_t - Σ_k (n_k/n) · Δw_k

    Args:
        gradients_list: 各客户端的梯度字典列表
        weights: 各客户端的权重 (通常为 n_k/n)

    Returns:
        aggregated: 聚合后的梯度字典
    """
    if not gradients_list:
        raise ValueError("gradients_list must not be empty")

    # 归一化权重
    total_weight = sum(weights)
    norm_weights = [w / total_weight for w in weights]

    aggregated = {}
    for name in gradients_list[0].keys():
        weighted_sum = sum(
            norm_weights[k] * gradients_list[k][name]
            for k in range(len(gradients_list))
        )
        aggregated[name] = weighted_sum
    return aggregated


def fedprox_aggregate(
    gradients_list: List[Dict[str, torch.Tensor]],
    weights: List[float],
    mu: float = 0.01,
) -> Dict[str, torch.Tensor]:
    """
    FedProx聚合 — 带近端项的FedAvg

    与FedAvg聚合方式相同，近端项在客户端本地训练时已处理。
    此函数等价于FedAvg，但保留接口以便扩展。

    Args:
        gradients_list: 各客户端的梯度字典列表
        weights: 各客户端的权重
        mu: 近端项系数 (客户端训练时使用)

    Returns:
        aggregated: 聚合后的梯度字典
    """
    return fedavg_aggregate(gradients_list, weights)


def fednova_aggregate(
    gradients_list: List[Dict[str, torch.Tensor]],
    weights: List[float],
    local_steps: List[int],
) -> Dict[str, torch.Tensor]:
    """
    FedNova聚合 — 标准化梯度聚合

    Δw_{t+1} = Σ_k (n_k/n) · (Δw_k / τ_k)

    其中τ_k是客户端k的本地步数，消除本地步数不一致的影响。

    Args:
        gradients_list: 各客户端的梯度字典列表
        weights: 各客户端的权重
        local_steps: 各客户端的本地训练步数

    Returns:
        aggregated: 聚合后的梯度字典
    """
    if not gradients_list:
        raise ValueError("gradients_list must not be empty")

    total_weight = sum(weights)
    norm_weights = [w / total_weight for w in weights]

    aggregated = {}
    for name in gradients_list[0].keys():
        weighted_sum = sum(
            norm_weights[k] * gradients_list[k][name] / max(1, local_steps[k])
            for k in range(len(gradients_list))
        )
        aggregated[name] = weighted_sum
    return aggregated


def scaffold_aggregate(
    gradients_list: List[Dict[str, torch.Tensor]],
    weights: List[float],
    c_global: Dict[str, torch.Tensor],
    c_local_list: List[Dict[str, torch.Tensor]],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """
    SCAFFOLD聚合 — 使用控制变量修正客户端漂移

    Δw_{t+1} = Σ_k (n_k/n) · (Δw_k + c_k - c_global)
    c_{global, t+1} = c_global + (1/K)·Σ_k (c_k - c_global)

    Args:
        gradients_list: 各客户端的梯度字典列表
        weights: 各客户端的权重
        c_global: 全局控制变量
        c_local_list: 各客户端的本地控制变量

    Returns:
        aggregated_gradients: 聚合后的梯度字典
        new_c_global: 更新后的全局控制变量
    """
    if not gradients_list:
        raise ValueError("gradients_list must not be empty")

    total_weight = sum(weights)
    norm_weights = [w / total_weight for w in weights]
    K = len(gradients_list)

    # 聚合梯度 (加上控制变量修正)
    aggregated = {}
    for name in gradients_list[0].keys():
        weighted_sum = sum(
            norm_weights[k] * (
                gradients_list[k][name]
                + (c_local_list[k].get(name, 0) - c_global.get(name, 0))
            )
            for k in range(len(gradients_list))
        )
        aggregated[name] = weighted_sum

    # 更新全局控制变量
    new_c_global = {}
    for name in c_global.keys():
        delta_c = sum(
            (c_local_list[k].get(name, 0) - c_global.get(name, 0))
            for k in range(K)
        ) / K
        new_c_global[name] = c_global[name] + delta_c

    return aggregated, new_c_global


# ═══════════════════════════════════════════════════════
# ClientSelector — 客户端选择器
# ═══════════════════════════════════════════════════════

class ClientSelector:
    """
    客户端选择器 — 每轮选择参与训练的客户端子集

    策略:
    - random: 随机选择K个客户端
    - priority: 按优先级选择 (如数据量、历史损失)
    - resource_aware: 资源感知选择 (考虑计算能力)
    """

    def __init__(self, strategy: str = "random"):
        """
        Args:
            strategy: 选择策略 ("random" / "priority" / "resource_aware")
        """
        self.strategy = strategy

    def select(
        self,
        clients: List[FederatedClient],
        n_select: int,
        priorities: Optional[Dict[int, float]] = None,
        resources: Optional[Dict[int, float]] = None,
    ) -> List[FederatedClient]:
        """
        选择n_select个客户端

        Args:
            clients: 全部客户端列表
            n_select: 选择数量
            priorities: 客户端优先级 (client_id -> priority)
            resources: 客户端计算资源 (client_id -> resource_score)

        Returns:
            selected: 被选中的客户端列表
        """
        n_select = min(n_select, len(clients))
        if n_select <= 0:
            return []

        if self.strategy == "random":
            indices = np.random.choice(len(clients), size=n_select, replace=False)
            return [clients[i] for i in indices]

        elif self.strategy == "priority":
            if priorities is None:
                priorities = {c.client_id: 1.0 for c in clients}
            # 按优先级降序排列
            sorted_clients = sorted(
                clients,
                key=lambda c: priorities.get(c.client_id, 0.0),
                reverse=True,
            )
            return sorted_clients[:n_select]

        elif self.strategy == "resource_aware":
            if resources is None:
                resources = {c.client_id: 1.0 for c in clients}
            if priorities is None:
                priorities = {c.client_id: 1.0 for c in clients}
            # 综合优先级和资源
            scores = {
                c.client_id: priorities.get(c.client_id, 1.0)
                * resources.get(c.client_id, 1.0)
                for c in clients
            }
            sorted_clients = sorted(
                clients,
                key=lambda c: scores.get(c.client_id, 0.0),
                reverse=True,
            )
            return sorted_clients[:n_select]

        else:
            raise ValueError(f"Unknown selection strategy: {self.strategy}")


# ═══════════════════════════════════════════════════════
# GlobalModel — 全局模型
# ═══════════════════════════════════════════════════════

class GlobalModel:
    """
    全局模型 — 共享模型状态与版本控制

    维护:
    - 模型参数
    - 版本号 (每轮聚合后递增)
    - 历史参数 (可选)
    """

    def __init__(self, model: nn.Module):
        """
        Args:
            model: 初始全局模型
        """
        self.model = model
        self.version = 0
        self._history: List[Dict[str, torch.Tensor]] = []

    def get_params(self) -> Dict[str, torch.Tensor]:
        """获取当前全局模型参数 (深拷贝)"""
        return {name: param.data.clone() for name, param in self.model.named_parameters()}

    def set_params(self, params: Dict[str, torch.Tensor]):
        """设置全局模型参数"""
        for name, param in self.model.named_parameters():
            if name in params:
                param.data.copy_(params[name])

    def apply_gradients(self, gradients: Dict[str, torch.Tensor], lr: float = 1.0):
        """
        应用聚合梯度更新全局模型

        梯度定义为 Δw = w_local - w_global (客户端模型更新方向)
        聚合后: w_{t+1} = w_t + lr · Σ_k (n_k/n) · Δw_k

        当lr=1.0时等价于标准FedAvg: w_{t+1} = Σ_k (n_k/n) · w_k

        Args:
            gradients: 聚合后的梯度
            lr: 全局学习率
        """
        for name, param in self.model.named_parameters():
            if name in gradients:
                param.data.add_(lr * gradients[name])
        self.version += 1

    def save_snapshot(self):
        """保存当前参数快照"""
        self._history.append(self.get_params())

    def get_snapshot(self, version: int) -> Optional[Dict[str, torch.Tensor]]:
        """获取指定版本的参数快照"""
        if 0 <= version < len(self._history):
            return self._history[version]
        return None

    @property
    def param_count(self) -> int:
        """模型参数总量"""
        return sum(p.numel() for p in self.model.parameters())


# ═══════════════════════════════════════════════════════
# ConvergenceDetector — 收敛检测器
# ═══════════════════════════════════════════════════════

class ConvergenceDetector:
    """
    收敛检测器 — 检测联邦训练是否收敛

    检测条件:
    1. 损失平台: 连续patience轮损失变化 < threshold
    2. 梯度范数: 全局梯度范数 < threshold
    """

    def __init__(
        self,
        patience: int = 5,
        loss_threshold: float = 1e-4,
        grad_norm_threshold: float = 1e-3,
    ):
        """
        Args:
            patience: 连续多少轮满足条件则判定收敛
            loss_threshold: 损失变化阈值
            grad_norm_threshold: 梯度范数阈值
        """
        self.patience = patience
        self.loss_threshold = loss_threshold
        self.grad_norm_threshold = grad_norm_threshold

        self.loss_history: List[float] = []
        self.grad_norm_history: List[float] = []
        self._consecutive_count = 0

    def update(self, loss: float, grad_norm: float) -> bool:
        """
        更新检测器并判断是否收敛

        Args:
            loss: 当前轮次的全局损失
            grad_norm: 当前轮次的全局梯度范数

        Returns:
            converged: 是否已收敛
        """
        self.loss_history.append(loss)
        self.grad_norm_history.append(grad_norm)

        # 检查损失平台
        loss_plateau = False
        if len(self.loss_history) >= 2:
            loss_change = abs(self.loss_history[-1] - self.loss_history[-2])
            loss_plateau = loss_change < self.loss_threshold

        # 检查梯度范数
        grad_small = grad_norm < self.grad_norm_threshold

        # 综合判断
        if loss_plateau or grad_small:
            self._consecutive_count += 1
        else:
            self._consecutive_count = 0

        return self._consecutive_count >= self.patience

    @property
    def is_converged(self) -> bool:
        """是否已收敛"""
        return self._consecutive_count >= self.patience

    def reset(self):
        """重置检测器"""
        self.loss_history.clear()
        self.grad_norm_history.clear()
        self._consecutive_count = 0


# ═══════════════════════════════════════════════════════
# RoundManager — 轮次管理器
# ═══════════════════════════════════════════════════════

@dataclass
class RoundStatus:
    """轮次状态"""
    round_id: int = 0
    n_selected: int = 0
    n_responded: int = 0
    start_time: float = 0.0
    end_time: float = 0.0
    timed_out: bool = False
    loss: float = 0.0
    grad_norm: float = 0.0


class RoundManager:
    """
    轮次管理器 — 跟踪训练轮次进度和超时

    功能:
    - 记录每轮状态
    - 超时处理
    - 轮次历史
    """

    def __init__(self, timeout_seconds: float = 60.0):
        """
        Args:
            timeout_seconds: 每轮超时时间 (秒)
        """
        self.timeout_seconds = timeout_seconds
        self.current_round = 0
        self.round_history: List[RoundStatus] = []
        self._round_start_time: float = 0.0
        self._n_responded: int = 0
        self._n_selected: int = 0

    def start_round(self, n_selected: int):
        """开始新一轮"""
        self.current_round += 1
        self._round_start_time = time.time()
        self._n_selected = n_selected
        self._n_responded = 0

    def client_responded(self):
        """记录一个客户端响应"""
        self._n_responded += 1

    def is_timeout(self) -> bool:
        """检查是否超时"""
        elapsed = time.time() - self._round_start_time
        return elapsed > self.timeout_seconds

    def is_round_complete(self) -> bool:
        """检查轮次是否完成"""
        return self._n_responded >= self._n_selected

    def end_round(self, loss: float = 0.0, grad_norm: float = 0.0) -> RoundStatus:
        """结束当前轮次"""
        status = RoundStatus(
            round_id=self.current_round,
            n_selected=self._n_selected,
            n_responded=self._n_responded,
            start_time=self._round_start_time,
            end_time=time.time(),
            timed_out=self.is_timeout(),
            loss=loss,
            grad_norm=grad_norm,
        )
        self.round_history.append(status)
        return status

    def get_round_summary(self) -> Dict[str, Any]:
        """获取轮次历史摘要"""
        if not self.round_history:
            return {"total_rounds": 0}
        losses = [r.loss for r in self.round_history]
        return {
            "total_rounds": len(self.round_history),
            "final_loss": losses[-1],
            "min_loss": min(losses),
            "avg_loss": np.mean(losses),
            "timeout_count": sum(1 for r in self.round_history if r.timed_out),
        }


# ═══════════════════════════════════════════════════════
# FederatedServer — 联邦学习服务器
# ═══════════════════════════════════════════════════════

@dataclass
class ServerConfig:
    """服务器配置"""
    n_rounds: int = 50
    n_select_per_round: int = 5
    global_lr: float = 1.0
    strategy: AggregationStrategy = AggregationStrategy.FEDAVG
    selection_strategy: str = "random"
    proximal_mu: float = 0.01
    timeout_seconds: float = 60.0
    convergence_patience: int = 5
    convergence_loss_threshold: float = 1e-4
    convergence_grad_norm_threshold: float = 1e-3


class FederatedServer:
    """
    联邦学习服务器 — 协调训练轮次

    流程:
    1. 选择客户端子集
    2. 分发全局模型
    3. 客户端本地训练
    4. 收集梯度更新
    5. 聚合梯度
    6. 更新全局模型
    7. 检测收敛
    """

    def __init__(
        self,
        config: ServerConfig,
        model: nn.Module,
        clients: List[FederatedClient],
    ):
        """
        Args:
            config: 服务器配置
            model: 初始全局模型
            clients: 客户端列表
        """
        self.config = config
        self.global_model = GlobalModel(model)
        self.clients = clients
        self.n_clients = len(clients)

        # 子模块
        self.selector = ClientSelector(strategy=config.selection_strategy)
        self.round_manager = RoundManager(timeout_seconds=config.timeout_seconds)
        self.convergence_detector = ConvergenceDetector(
            patience=config.convergence_patience,
            loss_threshold=config.convergence_loss_threshold,
            grad_norm_threshold=config.convergence_grad_norm_threshold,
        )

        # SCAFFOLD控制变量
        self._c_global: Dict[str, torch.Tensor] = {}

        # 统计
        self.round_losses: List[float] = []
        self.round_grad_norms: List[float] = []

    def _init_scaffold(self):
        """初始化SCAFFOLD控制变量"""
        for name, param in self.global_model.model.named_parameters():
            self._c_global[name] = torch.zeros_like(param.data)

    def run_round(self) -> Dict[str, Any]:
        """
        执行一轮联邦训练

        Returns:
            round_info: 轮次信息
        """
        # 1. 选择客户端
        selected = self.selector.select(
            self.clients, self.config.n_select_per_round
        )
        n_selected = len(selected)

        self.round_manager.start_round(n_selected)

        # 2. 分发全局模型 & 3. 本地训练
        gradients_list = []
        weights = []
        local_steps = []
        c_local_list = []

        for client in selected:
            # 分发全局模型
            client.receive_global_model(self.global_model.model)

            # 本地训练
            proximal_mu = 0.0
            if self.config.strategy == AggregationStrategy.FEDPROX:
                proximal_mu = self.config.proximal_mu

            result = client.local_train(proximal_term=proximal_mu)
            gradients_list.append(result["gradients"])
            weights.append(result["n_samples"])
            local_steps.append(result.get("train_losses", [0] * self.config.n_select_per_round).__len__())

            # SCAFFOLD: 收集本地控制变量
            if self.config.strategy == AggregationStrategy.SCAFFOLD:
                c_local = {
                    name: torch.zeros_like(param)
                    for name, param in client.model.named_parameters()
                }
                c_local_list.append(c_local)

            self.round_manager.client_responded()

        # 4. 聚合梯度
        if self.config.strategy == AggregationStrategy.FEDAVG:
            aggregated = fedavg_aggregate(gradients_list, weights)

        elif self.config.strategy == AggregationStrategy.FEDPROX:
            aggregated = fedprox_aggregate(
                gradients_list, weights, mu=self.config.proximal_mu
            )

        elif self.config.strategy == AggregationStrategy.FEDNOVA:
            aggregated = fednova_aggregate(gradients_list, weights, local_steps)

        elif self.config.strategy == AggregationStrategy.SCAFFOLD:
            if not self._c_global:
                self._init_scaffold()
            aggregated, self._c_global = scaffold_aggregate(
                gradients_list, weights, self._c_global, c_local_list
            )
        else:
            raise ValueError(f"Unknown strategy: {self.config.strategy}")

        # 5. 计算聚合梯度范数
        grad_norm = math.sqrt(
            sum(g.norm().item() ** 2 for g in aggregated.values())
        )

        # 6. 更新全局模型
        self.global_model.apply_gradients(aggregated, lr=self.config.global_lr)

        # 7. 评估全局损失
        total_loss = 0.0
        total_samples = 0
        for client in selected:
            client.receive_global_model(self.global_model.model)
            loss = client.evaluate()
            total_loss += loss * client.n_samples
            total_samples += client.n_samples
        avg_loss = total_loss / max(1, total_samples)

        self.round_losses.append(avg_loss)
        self.round_grad_norms.append(grad_norm)

        # 8. 收敛检测
        converged = self.convergence_detector.update(avg_loss, grad_norm)

        # 结束轮次
        self.round_manager.end_round(loss=avg_loss, grad_norm=grad_norm)

        return {
            "round": self.round_manager.current_round,
            "n_selected": n_selected,
            "loss": avg_loss,
            "grad_norm": grad_norm,
            "converged": converged,
        }

    def run(self, n_rounds: Optional[int] = None) -> Dict[str, Any]:
        """
        运行联邦训练

        Args:
            n_rounds: 训练轮数 (None则使用配置值)

        Returns:
            summary: 训练摘要
        """
        if n_rounds is None:
            n_rounds = self.config.n_rounds

        for r in range(n_rounds):
            info = self.run_round()
            if info["converged"]:
                break

        return {
            "total_rounds": self.round_manager.current_round,
            "final_loss": self.round_losses[-1] if self.round_losses else 0.0,
            "converged": self.convergence_detector.is_converged,
            "loss_history": self.round_losses,
            "grad_norm_history": self.round_grad_norms,
            "round_summary": self.round_manager.get_round_summary(),
        }

    def get_global_model(self) -> nn.Module:
        """获取全局模型"""
        return self.global_model.model
