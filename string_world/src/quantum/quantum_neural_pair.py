"""
量子化神经对 (Quantum Neural Pair, QNP)
=========================================

Phase 2 核心模块：实现神经-弦纠缠态

核心思想：
- 神经态 |ψ_N⟩ 和 弦态 |ψ_S⟩ 之间存在量子纠缠
- QNP 是这对纠缠态的数学描述
- 纠缠熵 S(ρ_N) = S(ρ_S) = N（H-M10 ATFT-4）

核心公式：
|ψ⟩ = α|ψ_N⟩ ⊗ |ψ_S⟩ + β|ψ_N^⊥⟩ ⊗ |ψ_S^⊥⟩

创建时间：2026-04-19
理论依据：H-M10 ATFT-4
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import scipy.linalg as la

# ============================================================================
# 1. 数据结构
# ============================================================================

@dataclass
class QNPState:
    """量子化神经对状态"""
    neural_state: torch.Tensor      # |ψ_N⟩ [D_N]
    string_state: torch.Tensor       # |ψ_S⟩ [D_S]
    entanglement_vector: torch.Tensor  # [D_N * D_S] 展平的联合态
    alpha: float                     # 纠缠振幅 α
    beta: float                      # 纠缠振幅 β
    phase: float                     # 相对相位

    @property
    def is_entangled(self) -> bool:
        """判断是否为纠缠态"""
        return abs(self.alpha - 0.5) > 0.01  # α ≠ 0.5 → 纠缠


@dataclass
class EntanglementMetrics:
    """纠缠度量"""
    neural_entropy: float            # S(ρ_N)
    string_entropy: float           # S(ρ_S)
    concurrence: float              # Wootters 并发度
    schmidt_rank: int               # Schmidt 秩
    schmidt_numbers: np.ndarray     # Schmidt 系数
    purity_neural: float            # μ_N = Tr(ρ_N²)
    purity_string: float            # μ_S = Tr(ρ_S²)
    n_from_atft4: float             # ATFT-4 计算的 N


# ============================================================================
# 2. 量子化神经对
# ============================================================================

class QuantumNeuralPair:
    """
    量子化神经对

    表示神经 Hilbert 空间 H_N 和弦 Hilbert 空间 H_S 的纠缠态

    数学形式：
        |ψ⟩ = α|ψ_N⟩ ⊗ |ψ_S⟩ + β|ψ_N^⊥⟩ ⊗ |ψ_S^⊥⟩

    其中 |ψ_N^⊥⟩ 和 |ψ_S^⊥⟩ 是正交补空间
    """

    def __init__(
        self,
        neural_dim: int,
        string_dim: int,
        entanglement_strength: float = 0.5,
        device: str = "cpu",
    ):
        """
        初始化 QNP

        Args:
            neural_dim: 神经 Hilbert 空间维度
            string_dim: 弦 Hilbert 空间维度
            entanglement_strength: 纠缠强度 α（0=可分，1=最大纠缠）
            device: 计算设备
        """
        self.neural_dim = neural_dim
        self.string_dim = string_dim
        self.device = torch.device(device)

        # 纠缠振幅
        self.alpha = entanglement_strength
        self.beta = np.sqrt(1 - entanglement_strength ** 2)
        self.relative_phase = 0.0

        # 初始化基态
        self._initialize_states()

    def _initialize_states(self):
        """初始化神经态和弦态"""
        # 神经态：|ψ_N⟩ = (|0⟩ + |1⟩)/√2
        self.neural_base = torch.zeros(self.neural_dim, device=self.device)
        self.neural_base[0] = 1.0 / np.sqrt(2)
        if self.neural_dim > 1:
            self.neural_base[1] = 1.0 / np.sqrt(2)

        # 神经正交补
        self.neural_perp = torch.zeros(self.neural_dim, device=self.device)
        self.neural_perp[0] = 1.0 / np.sqrt(2)
        if self.neural_dim > 1:
            self.neural_perp[1] = -1.0 / np.sqrt(2)

        # 弦态：类似构造
        self.string_base = torch.zeros(self.string_dim, device=self.device)
        self.string_base[0] = 1.0 / np.sqrt(2)
        if self.string_dim > 1:
            self.string_base[1] = 1.0 / np.sqrt(2)

        self.string_perp = torch.zeros(self.string_dim, device=self.device)
        self.string_perp[0] = 1.0 / np.sqrt(2)
        if self.string_dim > 1:
            self.string_perp[1] = -1.0 / np.sqrt(2)

    def create_joint_state(self) -> torch.Tensor:
        """
        创建联合态向量

        |ψ⟩ = α|ψ_N⟩ ⊗ |ψ_S⟩ + β|ψ_N^⊥⟩ ⊗ |ψ_S^⊥⟩
        """
        # 张量积：|ψ_N⟩ ⊗ |ψ_S⟩
        term1 = torch.kron(self.neural_base, self.string_base)

        # 张量积：|ψ_N^⊥⟩ ⊗ |ψ_S^⊥⟩
        term2 = torch.kron(self.neural_perp, self.string_perp)

        # 相位因子
        phase = np.exp(1j * self.relative_phase)

        # 联合态
        joint = self.alpha * term1 + self.beta * phase * term2

        # 归一化
        norm = torch.norm(joint)
        if norm > 1e-10:
            joint = joint / norm

        return joint

    def compute_reduced_density_matrix(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算约化密度矩阵

        ρ_N = Tr_S(|ψ⟩⟨ψ|)
        ρ_S = Tr_N(|ψ⟩⟨ψ|)

        使用部分迹
        """
        joint = self.create_joint_state()
        joint_np = joint.cpu().detach().numpy()

        # 转实部（假设态是实数或取模平方）
        rho_joint = np.outer(joint_np, joint_np.conj())

        # 神经约化密度矩阵 ρ_N = Tr_S(ρ)
        D_N, D_S = self.neural_dim, self.string_dim
        rho_neural = np.zeros((D_N, D_N), dtype=complex)
        rho_string = np.zeros((D_S, D_S), dtype=complex)

        for i in range(D_N):
            for j in range(D_N):
                for k in range(D_S):
                    rho_neural[i, j] += rho_joint[i * D_S + k, j * D_S + k]

        for i in range(D_S):
            for j in range(D_S):
                for k in range(D_N):
                    rho_string[i, j] += rho_joint[k * D_S + i, k * D_S + j]

        return (
            torch.tensor(rho_neural.real, device=self.device),
            torch.tensor(rho_string.real, device=self.device),
        )

    def compute_entanglement_entropy(self) -> float:
        """
        计算纠缠熵

        S(ρ_N) = S(ρ_S) = -Tr(ρ_N log ρ_N)
        """
        rho_neural, rho_string = self.compute_reduced_density_matrix()
        rho_np = rho_neural.cpu().detach().numpy()

        # 特征值
        eigenvalues = la.eigvalsh(rho_np)
        eigenvalues = eigenvalues[eigenvalues > 1e-10]  # 过滤零特征值

        # Von Neumann 熵
        S = -np.sum(eigenvalues * np.log2(eigenvalues))

        return float(S)

    def schmidt_decomposition(self) -> Tuple[int, np.ndarray]:
        """
        Schmidt 分解

        返回：
            - Schmidt 秩 K
            - Schmidt 系数 λ_i
        """
        joint = self.create_joint_state()
        joint_np = joint.cpu().detach().numpy()

        # 重塑为 D_N × D_S 矩阵
        D_N, D_S = self.neural_dim, self.string_dim
        M = joint_np.reshape(D_N, D_S)

        # SVD
        try:
            U, s, Vh = la.svd(M, full_matrices=False)
        except:
            return 1, np.array([1.0])

        # Schmidt 系数
        schmidt_numbers = s ** 2  # |λ_i|²

        # Schmidt 秩（显著奇异值数量）
        threshold = 1e-6 * np.max(s)
        rank = np.sum(s > threshold)

        return int(rank), schmidt_numbers

    def compute_concurrence(self) -> float:
        """
        计算 Wootters 并发度

        C = |⟨ψ|σ_y ⊗ σ_y|ψ*⟩|
        """
        if self.neural_dim == 2 and self.string_dim == 2:
            C = 2 * self.alpha * self.beta
            return float(abs(C))
        else:
            _, schmidt_numbers = self.schmidt_decomposition()
            eigenvalues = np.sqrt(schmidt_numbers)
            if len(eigenvalues) >= 2:
                eigenvalues_sorted = np.sort(eigenvalues)[::-1]
                C = max(0, eigenvalues_sorted[0] - eigenvalues_sorted[1])
                return float(C)
            return 0.0

    def compute_purity(self) -> Tuple[float, float]:
        """
        计算纯度

        μ = Tr(ρ²)
        - μ = 1: 纯态
        - μ < 1: 混态
        """
        rho_neural, rho_string = self.compute_reduced_density_matrix()
        rho_N = rho_neural.cpu().detach().numpy()
        rho_S = rho_string.cpu().detach().numpy()

        mu_N = np.trace(rho_N @ rho_N).real
        mu_S = np.trace(rho_S @ rho_S).real

        return float(mu_N), float(mu_S)

    def verify_atft4(self) -> Dict[str, Any]:
        """
        验证 ATFT-4：N = ch(E)·Â(M)

        简化验证：纠缠熵与 Schmidt 度量的对应关系
        """
        S = self.compute_entanglement_entropy()
        rank, schmidt_numbers = self.schmidt_decomposition()
        schmidt_sum = np.sum(schmidt_numbers)

        # ATFT-4 的简化验证
        atft4_value = float(rank)  # Schmidt 秩作为 ATFT-4 度量

        error = abs(S - atft4_value)

        return {
            'verified': error < 0.5,
            'S_neural': S,
            'S_string': S,
            'atft4_value': atft4_value,
            'error': error,
            'schmidt_rank': rank,
            'schmidt_numbers': schmidt_numbers,
        }

    def compute_all_metrics(self) -> EntanglementMetrics:
        """计算所有纠缠度量"""
        S = self.compute_entanglement_entropy()
        rank, schmidt_numbers = self.schmidt_decomposition()
        mu_N, mu_S = self.compute_purity()
        C = self.compute_concurrence()
        atft4 = self.verify_atft4()

        return EntanglementMetrics(
            neural_entropy=S,
            string_entropy=S,
            concurrence=C,
            schmidt_rank=rank,
            schmidt_numbers=schmidt_numbers,
            purity_neural=mu_N,
            purity_string=mu_S,
            n_from_atft4=atft4['atft4_value'],
        )


# ============================================================================
# 3. 神经-弦纠缠层（可学习）
# ============================================================================

class EntangledNeuralStringLayer(nn.Module):
    """
    纠缠神经-弦层

    实现神经计算与弦论的纠缠编码

    前向传播：
        1. 神经编码：x → |ψ_N⟩
        2. 弦编码：context → |ψ_S⟩
        3. 纠缠门：|ψ⟩ = α|ψ_N⟩ ⊗ |ψ_S⟩ + β|ψ_N^⊥⟩ ⊗ |ψ_S^⊥⟩
        4. 解码：测量 |ψ⟩ → output
    """

    def __init__(
        self,
        neural_dim: int,
        string_dim: int,
        output_dim: int,
        entanglement_temperature: float = 1.0,
    ):
        super().__init__()
        self.neural_dim = neural_dim
        self.string_dim = string_dim
        self.output_dim = output_dim

        # 编码器：神经
        self.neural_encoder = nn.Sequential(
            nn.Linear(neural_dim, neural_dim * 2),
            nn.Tanh(),
            nn.Linear(neural_dim * 2, neural_dim),
        )

        # 编码器：弦
        self.string_encoder = nn.Sequential(
            nn.Linear(string_dim, string_dim * 2),
            nn.Tanh(),
            nn.Linear(string_dim * 2, string_dim),
        )

        # 纠缠参数（可学习）
        self.alpha_param = nn.Parameter(torch.tensor(0.5))
        self.relative_phase = nn.Parameter(torch.tensor(0.0))

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(neural_dim + string_dim, output_dim),
            nn.Tanh(),
        )

    def encode_neural(self, x: torch.Tensor) -> torch.Tensor:
        """编码神经输入"""
        return F.normalize(self.neural_encoder(x), dim=-1)

    def encode_string(self, context: torch.Tensor) -> torch.Tensor:
        """编码弦上下文"""
        return F.normalize(self.string_encoder(context), dim=-1)

    def entangle(
        self,
        neural_state: torch.Tensor,
        string_state: torch.Tensor,
    ) -> torch.Tensor:
        """
        纠缠两个态

        Args:
            neural_state: [batch, D_N]
            string_state: [batch, D_S]

        Returns:
            纠缠态展平 [batch, D_N * D_S]
        """
        batch_size = neural_state.shape[0]

        # 计算 α（使用 sigmoid 归一化）
        alpha = torch.sigmoid(self.alpha_param)
        beta = torch.sqrt(1 - alpha ** 2 + 1e-8)

        # 张量积
        neural_expanded = neural_state.unsqueeze(-1)
        string_expanded = string_state.unsqueeze(-2)
        term1 = neural_expanded * string_expanded

        # 简化正交补
        neural_perp = torch.flip(neural_state, dims=[-1])
        string_perp = torch.flip(string_state, dims=[-1])
        neural_perp_expanded = neural_perp.unsqueeze(-1)
        string_perp_expanded = string_perp.unsqueeze(-2)
        term2 = neural_perp_expanded * string_perp_expanded

        # 纠缠态
        entangled = alpha.view(batch_size, 1, 1) * term1 + \
                    beta.view(batch_size, 1, 1) * term2.real

        # 展平
        entangled = entangled.reshape(batch_size, -1)

        # 归一化
        norm = torch.norm(entangled, dim=-1, keepdim=True)
        entangled = entangled / (norm + 1e-8)

        return entangled

    def decode(self, entangled_state: torch.Tensor) -> torch.Tensor:
        """从纠缠态解码"""
        return self.decoder(entangled_state)

    def forward(
        self,
        neural_input: torch.Tensor,
        string_context: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            neural_input: [batch, neural_dim]
            string_context: [batch, string_dim]

        Returns:
            {
                'output': 解码输出,
                'entangled_state': 纠缠态,
                'alpha': 纠缠振幅,
                'metrics': 纠缠度量,
            }
        """
        neural_encoded = self.encode_neural(neural_input)
        string_encoded = self.encode_string(string_context)
        entangled = self.entangle(neural_encoded, string_encoded)
        output = self.decode(entangled)
        alpha = torch.sigmoid(self.alpha_param).item()

        return {
            'output': output,
            'entangled_state': entangled,
            'alpha': alpha,
            'metrics': {
                'alpha': alpha,
                'beta': np.sqrt(1 - alpha ** 2),
            }
        }


# ============================================================================
# 4. 神经-弦耦合动力学
# ============================================================================

class NeuralStringCouplingDynamics(nn.Module):
    """
    神经-弦耦合动力学

    实现神经计算与弦论的同步演化

    方程：
        d|ψ_N⟩/dt = -i ω_N |ψ_N⟩ + K_NS |ψ_S⟩
        d|ψ_S⟩/dt = -i ω_S |ψ_S⟩ + K_SN |ψ_N⟩
    """

    def __init__(
        self,
        neural_dim: int,
        string_dim: int,
        omega_neural: float = 1.0,
        omega_string: float = 1.0,
    ):
        super().__init__()
        self.neural_dim = neural_dim
        self.string_dim = string_dim
        self.omega_N = omega_neural
        self.omega_S = omega_string
        self.coupling_NtoS = nn.Parameter(torch.tensor(0.5))
        self.coupling_StoN = nn.Parameter(torch.tensor(0.5))
        self.gamma_N = 0.1
        self.gamma_S = 0.1

    def compute_derivatives(
        self,
        neural_state: torch.Tensor,
        string_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """计算态的时间导数"""
        d_neural = -1j * self.omega_N * neural_state
        d_neural = d_neural - self.gamma_N * neural_state
        d_neural = d_neural + self.coupling_StoN * string_state.mean(dim=-1, keepdim=True)

        d_string = -1j * self.omega_S * string_state
        d_string = d_string - self.gamma_S * string_state
        d_string = d_string + self.coupling_NtoS * neural_state.mean(dim=-1, keepdim=True)

        return d_neural, d_string

    def evolve(
        self,
        neural_init: torch.Tensor,
        string_init: torch.Tensor,
        T: float,
        dt: float = 0.01,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """长时间演化"""
        n_steps = int(T / dt)
        neural = neural_init.clone()
        string = string_init.clone()

        neural_traj = [neural]
        string_traj = [string]

        for _ in range(n_steps):
            d_neural, d_string = self.compute_derivatives(neural, string)
            neural = neural + d_neural * dt
            string = string + d_string * dt
            neural_traj.append(neural)
            string_traj.append(string)

        return neural_traj, string_traj


# ============================================================================
# 5. 导出
# ============================================================================

__all__ = [
    "QuantumNeuralPair",
    "EntangledNeuralStringLayer",
    "NeuralStringCouplingDynamics",
    "QNPState",
    "EntanglementMetrics",
]
