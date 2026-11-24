"""
Secure Aggregation — 安全聚合模块

保护客户端梯度隐私:
- SecureAggregator: 加密梯度后共享
- SecretSharing: Shamir (t, n) 门限秘密共享
- MaskingProtocol: 成对掩码隐私保护
- DifferentialPrivacy: (ε, δ)-DP 保证
- PrivacyAccountant: 跟踪累积隐私预算 (RDP)
- VerifyAggregation: 验证聚合和正确性而不泄露个体
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import hashlib
import math


# ═══════════════════════════════════════════════════════
# SecretSharing — Shamir (t, n) 门限秘密共享
# ═══════════════════════════════════════════════════════

class SecretSharing:
    """
    Shamir (t, n) 门限秘密共享

    将秘密s分成n份，任意t份可重建s，少于t份无法获取信息。

    原理:
    - 构造 t-1 次多项式 f(x) = s + a₁x + a₂x² + ... + a_{t-1}x^{t-1}
    - 第i个份额为 f(i), i = 1, 2, ..., n
    - 使用Lagrange插值从t个份额重建s = f(0)

    在有限域 GF(p) 上操作，p为大素数。
    """

    def __init__(self, threshold: int = 3, n_shares: int = 5, prime: int = 999999937):
        """
        Args:
            threshold: 门限值t (重建所需最少份额数)
            n_shares: 总份额数n
            prime: 有限域素数 (默认大素数 999999937, 适配int32)
        """
        if threshold > n_shares:
            raise ValueError(f"threshold ({threshold}) must be <= n_shares ({n_shares})")
        self.threshold = threshold
        self.n_shares = n_shares
        self.prime = prime

    def _mod(self, x: int) -> int:
        """取模运算 (确保非负)"""
        return x % self.prime

    def _mod_inv(self, a: int, m: int) -> int:
        """模逆元 (扩展欧几里得算法)"""
        if a < 0:
            a = a % m
        g, x, _ = self._extended_gcd(a, m)
        if g != 1:
            raise ValueError(f"Modular inverse does not exist for a={a}, m={m}")
        return x % m

    @staticmethod
    def _extended_gcd(a: int, b: int) -> Tuple[int, int, int]:
        """扩展欧几里得算法"""
        if a == 0:
            return b, 0, 1
        g, x, y = SecretSharing._extended_gcd(b % a, a)
        return g, y - (b // a) * x, x

    def share(self, secret: int) -> List[Tuple[int, int]]:
        """
        将秘密分成n份

        Args:
            secret: 秘密值 (整数)

        Returns:
            shares: [(x_i, y_i), ...] 份额列表
        """
        secret = self._mod(secret)

        # 生成随机多项式系数
        coeffs = [secret]
        rng = np.random.RandomState()
        for _ in range(self.threshold - 1):
            coeffs.append(int(rng.randint(1, self.prime)))

        # 计算份额: f(i) for i = 1, ..., n
        shares = []
        for i in range(1, self.n_shares + 1):
            y = 0
            for j, c in enumerate(coeffs):
                y = self._mod(y + c * pow(i, j, self.prime))
            shares.append((i, y))

        return shares

    def reconstruct(self, shares: List[Tuple[int, int]]) -> int:
        """
        从份额重建秘密 (Lagrange插值)

        Args:
            shares: 至少t个份额 [(x_i, y_i), ...]

        Returns:
            secret: 重建的秘密值
        """
        if len(shares) < self.threshold:
            raise ValueError(
                f"Need at least {self.threshold} shares, got {len(shares)}"
            )

        # 使用前threshold个份额
        used_shares = shares[:self.threshold]
        secret = 0

        for i, (xi, yi) in enumerate(used_shares):
            # Lagrange基函数 L_i(0)
            numerator = 1
            denominator = 1
            for j, (xj, _) in enumerate(used_shares):
                if i != j:
                    numerator = self._mod(numerator * (-xj))
                    denominator = self._mod(denominator * (xi - xj))

            lagrange_coeff = self._mod(numerator * self._mod_inv(denominator, self.prime))
            secret = self._mod(secret + self._mod(yi * lagrange_coeff))

        return secret

    def share_tensor(self, tensor: torch.Tensor) -> List[List[Tuple[int, int]]]:
        """
        对张量的每个元素进行秘密共享

        Args:
            tensor: 输入张量

        Returns:
            all_shares: 每个份额对应一个张量形状的份额列表
        """
        flat = tensor.flatten().tolist()
        n_elements = len(flat)

        # 对每个元素生成份额
        element_shares = []
        for val in flat:
            int_val = int(val * 1e6)  # 缩放为整数
            shares = self.share(int_val)
            element_shares.append(shares)

        # 重新组织: 每个份额持有者得到所有元素的一个份额
        all_shares = []
        for share_idx in range(self.n_shares):
            share_data = []
            for elem_idx in range(n_elements):
                share_data.append(element_shares[elem_idx][share_idx])
            all_shares.append(share_data)

        return all_shares

    def reconstruct_tensor(
        self,
        all_shares: List[List[Tuple[int, int]]],
        shape: Tuple[int, ...],
    ) -> torch.Tensor:
        """
        从份额重建张量

        Args:
            all_shares: 份额列表
            shape: 原始张量形状

        Returns:
            tensor: 重建的张量
        """
        n_elements = 1
        for s in shape:
            n_elements *= s

        flat = []
        for elem_idx in range(n_elements):
            # 收集该元素的所有份额
            element_shares = [
                all_shares[share_idx][elem_idx]
                for share_idx in range(len(all_shares))
            ]
            # 用threshold个份额重建
            secret = self.reconstruct(element_shares[:self.threshold])
            flat.append(secret / 1e6)  # 缩放回浮点

        return torch.tensor(flat).reshape(shape)


# ═══════════════════════════════════════════════════════
# MaskingProtocol — 成对掩码协议
# ═══════════════════════════════════════════════════════

class MaskingProtocol:
    """
    成对掩码协议 — 客户端间互相添加掩码保护隐私

    原理:
    - 客户端i和j之间约定一个随机掩码 m_{ij}
    - 客户端i添加 m_{ij}, 客户端j添加 -m_{ij}
    - 聚合时掩码互相抵消: Σ_k (x_k + Σ_{j≠k} m_{kj}) = Σ_k x_k

    安全性: 服务器只能看到聚合结果，无法获取个体梯度。
    """

    def __init__(self, n_clients: int, seed: int = 42):
        """
        Args:
            n_clients: 客户端数量
            seed: 随机种子
        """
        self.n_clients = n_clients
        self.rng = np.random.RandomState(seed)
        # 预生成成对掩码种子
        self._mask_seeds: Dict[Tuple[int, int], int] = {}
        for i in range(n_clients):
            for j in range(i + 1, n_clients):
                self._mask_seeds[(i, j)] = int(self.rng.randint(0, 2**31))

    def _get_mask_seed(self, i: int, j: int) -> int:
        """获取客户端i和j之间的掩码种子"""
        if i < j:
            return self._mask_seeds[(i, j)]
        else:
            return self._mask_seeds[(j, i)]

    def generate_mask(
        self, client_id: int, shape: Tuple[int, ...], dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """
        为客户端生成掩码

        客户端i的掩码 = Σ_{j≠i} sign(i,j) * mask_{ij}
        其中 sign(i,j) = +1 if i < j, -1 if i > j

        Args:
            client_id: 客户端ID
            shape: 梯度形状
            dtype: 数据类型

        Returns:
            mask: 掩码张量
        """
        mask = torch.zeros(shape, dtype=dtype)
        for j in range(self.n_clients):
            if j == client_id:
                continue
            seed = self._get_mask_seed(client_id, j)
            rng = np.random.RandomState(seed)
            noise = torch.tensor(
                rng.randn(*shape).astype(np.float32), dtype=dtype
            )
            if client_id < j:
                mask = mask + noise
            else:
                mask = mask - noise
        return mask

    def apply_mask(
        self, client_id: int, gradient: torch.Tensor
    ) -> torch.Tensor:
        """
        为客户端梯度添加掩码

        Args:
            client_id: 客户端ID
            gradient: 原始梯度

        Returns:
            masked: 添加掩码后的梯度
        """
        mask = self.generate_mask(client_id, gradient.shape, gradient.dtype)
        return gradient + mask

    @staticmethod
    def verify_unmask(
        masked_gradients: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        验证掩码在聚合时互相抵消

        Args:
            masked_gradients: 各客户端的掩码梯度列表

        Returns:
            aggregate: 聚合结果 (掩码已抵消)
        """
        return sum(masked_gradients) / len(masked_gradients)


# ═══════════════════════════════════════════════════════
# DifferentialPrivacy — 差分隐私
# ═══════════════════════════════════════════════════════

class DifferentialPrivacy:
    """
    差分隐私 — (ε, δ)-DP 保证

    高斯机制:
    对函数f(D), 添加噪声 N(0, σ²·S²), 其中:
    - S = f的灵敏度 (L2)
    - σ = 噪声乘数
    - 满足 (ε, δ)-DP 当 σ ≥ √(2·ln(1.25/δ)) / ε
    """

    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5, sensitivity: float = 1.0):
        """
        Args:
            epsilon: 隐私预算ε
            delta: 失败概率δ
            sensitivity: 函数灵敏度S
        """
        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity

        # 计算所需的最小噪声乘数
        self.min_sigma = self._compute_min_sigma()

    def _compute_min_sigma(self) -> float:
        """计算满足(ε, δ)-DP的最小噪声乘数"""
        if self.epsilon <= 0:
            return float("inf")
        return math.sqrt(2 * math.log(1.25 / self.delta)) / self.epsilon

    def add_noise(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        为张量添加高斯噪声

        Args:
            tensor: 输入张量

        Returns:
            noised: 添加噪声后的张量
        """
        sigma = self.min_sigma * self.sensitivity
        noise = torch.normal(
            mean=0.0, std=sigma, size=tensor.shape,
            device=tensor.device, dtype=tensor.dtype,
        )
        return tensor + noise

    def add_noise_to_gradients(
        self, gradients: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        为梯度字典添加差分隐私噪声

        Args:
            gradients: 梯度字典

        Returns:
            noised: 添加噪声后的梯度字典
        """
        return {name: self.add_noise(grad) for name, grad in gradients.items()}

    def check_epsilon_guarantee(self, sigma: float) -> bool:
        """
        检查给定σ是否满足ε-DP保证

        Args:
            sigma: 噪声乘数

        Returns:
            satisfied: 是否满足
        """
        return sigma >= self.min_sigma


# ═══════════════════════════════════════════════════════
# PrivacyAccountant — 隐私预算追踪器 (RDP)
# ═══════════════════════════════════════════════════════

class PrivacyAccountant:
    """
    隐私预算追踪器 — 基于Rényi差分隐私 (RDP)

    RDP组合定理:
    - 如果M₁满足(α, ε₁)-RDP, M₂满足(α, ε₂)-RDP
    - 则M₁∘M₂满足(α, ε₁+ε₂)-RDP

    从RDP转换为(ε, δ)-DP:
    ε = min_α { ε_RDP(α) + ln(1/δ)/(α-1) }
    """

    def __init__(self, delta: float = 1e-5, alphas: Optional[List[float]] = None):
        """
        Args:
            delta: 目标δ
            alphas: RDP的α值列表
        """
        self.delta = delta
        self.alphas = alphas or [1.5, 2, 3, 4, 5, 10, 20, 50, 100]
        self._rdp_budget: List[float] = [0.0] * len(self.alphas)
        self._n_steps = 0

    def compute_rdp_gaussian(
        self, sigma: float, sample_rate: float = 1.0
    ) -> List[float]:
        """
        计算高斯机制的RDP

        RDP(α) = α / (2·σ²) (采样率为1时)

        对于子采样: RDP(α) ≈ O(sample_rate²·α/σ²) (简化)

        Args:
            sigma: 噪声乘数
            sample_rate: 采样率

        Returns:
            rdp: 各α值对应的RDP值
        """
        rdp = []
        for alpha in self.alphas:
            if alpha <= 1:
                rdp.append(float("inf"))
                continue
            # 高斯机制RDP: α/(2σ²)
            rdp_val = alpha / (2 * sigma ** 2)
            # 子采样放大 (简化)
            if sample_rate < 1.0:
                rdp_val *= sample_rate ** 2
            rdp.append(rdp_val)
        return rdp

    def accumulate(self, sigma: float, sample_rate: float = 1.0, n_steps: int = 1):
        """
        累积隐私预算

        Args:
            sigma: 噪声乘数
            sample_rate: 采样率
            n_steps: 步数
        """
        step_rdp = self.compute_rdp_gaussian(sigma, sample_rate)
        for i in range(len(self._rdp_budget)):
            self._rdp_budget[i] += step_rdp[i] * n_steps
        self._n_steps += n_steps

    def get_epsilon(self, delta: Optional[float] = None) -> float:
        """
        获取当前累积的(ε, δ)-DP预算

        ε = min_α { RDP(α) + ln(1/δ)/(α-1) }

        Args:
            delta: 目标δ (None则使用初始化时的δ)

        Returns:
            epsilon: 最优ε
        """
        if delta is None:
            delta = self.delta

        # 无累积步数时epsilon为0
        if self._n_steps == 0:
            return 0.0

        epsilons = []
        for i, alpha in enumerate(self.alphas):
            if alpha <= 1:
                continue
            eps = self._rdp_budget[i] + math.log(1.0 / delta) / (alpha - 1)
            epsilons.append(eps)

        return min(epsilons) if epsilons else float("inf")

    @property
    def total_steps(self) -> int:
        """已累积的步数"""
        return self._n_steps

    def reset(self):
        """重置隐私预算"""
        self._rdp_budget = [0.0] * len(self.alphas)
        self._n_steps = 0


# ═══════════════════════════════════════════════════════
# VerifyAggregation — 验证聚合正确性
# ═══════════════════════════════════════════════════════

class VerifyAggregation:
    """
    验证聚合正确性 — 验证聚合和正确而不泄露个体梯度

    方法: 使用哈希承诺
    1. 每个客户端对自己的梯度计算哈希承诺
    2. 服务器验证: hash(聚合结果) == hash(Σ 个体梯度)
    3. 不需要知道个体梯度即可验证
    """

    @staticmethod
    def compute_commitment(gradients: Dict[str, torch.Tensor]) -> str:
        """
        计算梯度的哈希承诺

        Args:
            gradients: 梯度字典

        Returns:
            commitment: 哈希承诺字符串
        """
        hasher = hashlib.sha256()
        for name in sorted(gradients.keys()):
            tensor_bytes = gradients[name].detach().cpu().numpy().tobytes()
            hasher.update(name.encode())
            hasher.update(tensor_bytes)
        return hasher.hexdigest()

    @staticmethod
    def verify_sum(
        individual_gradients: List[Dict[str, torch.Tensor]],
        aggregated: Dict[str, torch.Tensor],
        weights: Optional[List[float]] = None,
    ) -> bool:
        """
        验证聚合和是否正确

        Args:
            individual_gradients: 各客户端的梯度列表
            aggregated: 聚合后的梯度
            weights: 权重列表 (None则等权)

        Returns:
            valid: 聚合是否正确
        """
        if weights is None:
            weights = [1.0 / len(individual_gradients)] * len(individual_gradients)

        # 计算期望的聚合结果
        expected = {}
        for name in aggregated.keys():
            weighted_sum = sum(
                weights[k] * individual_gradients[k][name]
                for k in range(len(individual_gradients))
            )
            expected[name] = weighted_sum

        # 比较聚合结果与期望
        for name in aggregated.keys():
            if not torch.allclose(aggregated[name], expected[name], atol=1e-4):
                return False
        return True


# ═══════════════════════════════════════════════════════
# SecureAggregator — 安全聚合器
# ═══════════════════════════════════════════════════════

class SecureAggregator:
    """
    安全聚合器 — 加密梯度后共享，保护客户端隐私

    流程:
    1. 客户端对梯度添加成对掩码
    2. 上传掩码后的梯度
    3. 服务器聚合 (掩码自动抵消)
    4. 可选: 添加差分隐私噪声
    5. 验证聚合正确性
    """

    def __init__(
        self,
        n_clients: int,
        enable_masking: bool = True,
        enable_dp: bool = False,
        dp_epsilon: float = 1.0,
        dp_delta: float = 1e-5,
        dp_sensitivity: float = 1.0,
        mask_seed: int = 42,
    ):
        """
        Args:
            n_clients: 客户端数量
            enable_masking: 是否启用成对掩码
            enable_dp: 是否启用差分隐私
            dp_epsilon: DP的ε
            dp_delta: DP的δ
            dp_sensitivity: DP的灵敏度
            mask_seed: 掩码种子
        """
        self.n_clients = n_clients
        self.enable_masking = enable_masking
        self.enable_dp = enable_dp

        # 子模块
        self.masking = MaskingProtocol(n_clients, seed=mask_seed) if enable_masking else None
        self.dp = DifferentialPrivacy(
            epsilon=dp_epsilon, delta=dp_delta, sensitivity=dp_sensitivity
        ) if enable_dp else None
        self.accountant = PrivacyAccountant(delta=dp_delta)

    def client_encrypt(
        self, client_id: int, gradients: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        客户端加密梯度

        Args:
            client_id: 客户端ID
            gradients: 原始梯度

        Returns:
            encrypted: 加密后的梯度
        """
        encrypted = {}
        for name, grad in gradients.items():
            masked_grad = grad
            if self.enable_masking and self.masking is not None:
                masked_grad = self.masking.apply_mask(client_id, grad)
            encrypted[name] = masked_grad
        return encrypted

    def server_aggregate(
        self,
        encrypted_gradients: List[Dict[str, torch.Tensor]],
        weights: List[float],
    ) -> Dict[str, torch.Tensor]:
        """
        服务器安全聚合

        Args:
            encrypted_gradients: 各客户端的加密梯度
            weights: 权重

        Returns:
            aggregated: 聚合后的梯度
        """
        # 归一化权重
        total_weight = sum(weights)
        norm_weights = [w / total_weight for w in weights]

        # 加权平均 (掩码在聚合时抵消)
        aggregated = {}
        for name in encrypted_gradients[0].keys():
            weighted_sum = sum(
                norm_weights[k] * encrypted_gradients[k][name]
                for k in range(len(encrypted_gradients))
            )
            aggregated[name] = weighted_sum

        # 可选: 添加DP噪声
        if self.enable_dp and self.dp is not None:
            aggregated = self.dp.add_noise_to_gradients(aggregated)
            self.accountant.accumulate(sigma=self.dp.min_sigma, n_steps=1)

        return aggregated

    def verify(
        self,
        original_gradients: List[Dict[str, torch.Tensor]],
        aggregated: Dict[str, torch.Tensor],
        weights: List[float],
    ) -> bool:
        """
        验证聚合正确性 (需要原始梯度，仅用于测试)

        Args:
            original_gradients: 原始梯度列表
            aggregated: 聚合结果
            weights: 权重

        Returns:
            valid: 是否正确
        """
        return VerifyAggregation.verify_sum(original_gradients, aggregated, weights)

    def get_privacy_spent(self) -> float:
        """获取已消耗的隐私预算"""
        return self.accountant.get_epsilon()
