"""WP-4: 情感注入同步 — EmotionInjectedSync

把 neurocognitive.emotional_liquid_network (EmotionLNN) 的情感状态
注入到 SharedKuramotoEngine, 调制耦合强度 K:

    K_eff(t) = K_base + α · emotion_norm(t)

数学基础: 情感-耦合共振
- 高张力 (tension↑) → 耦合↑ → 群体同步增强
- 高趋近 (approach↑) → 频率ω↑ → 个体差异增大
- 预测误差大 → 瞬态耦合扰动

优雅降级: 如果 neurocognitive 不可用, 使用纯 numpy 情感动力学
"""
from __future__ import annotations

import numpy as np
import math
from typing import Optional, Dict, List, Any, Tuple
from ..core.wave_packet import WavePacket
from ..sync.kuramoto_shared import SharedKuramotoEngine


# ============================================================
# 情感源: 优先用 neurocognitive, 不可用时用纯 numpy 简化版
# ============================================================
class EmotionSource:
    """情感源 (EmotionLNN 包装 / 简化版)"""

    def __init__(self, dim: int = 8, use_neurocognitive: bool = True):
        """
        Args:
            dim: 情感维度
            use_neurocognitive: 是否尝试加载 neurocognitive.EmotionLNN
        """
        self.dim = dim
        self.lnn = None
        self._avail = False
        self._hidden_dim = 64  # 默认 hidden dim for fallback

        if use_neurocognitive:
            try:
                from neurocognitive.emotional_liquid_network import EmotionalLiquidNetwork
                # 默认 input_dim=129 (Wave-LM), emotion_dim=dim
                # num_neurons=hidden_dim 避免维度不匹配 (LNN 内部 Linear 假设一致)
                self.lnn = EmotionalLiquidNetwork(
                    input_dim=129,
                    emotion_dim=dim,
                    hidden_dim=128,
                    num_neurons=128,
                )
                self.lnn.eval()
                # 冒烟测试: 跑一次 forward 看是否崩
                try:
                    import torch
                    x_test = torch.zeros(1, 1, 129)
                    with torch.no_grad():
                        _, _ = self.lnn.forward(x_test, None, None, dt=0.1)
                    self._avail = True
                except Exception:
                    # 真实 LNN 不可用, 用 fallback
                    self.lnn = None
                    self._avail = False
                # 推断 hidden dim
                self._hidden_dim = self.lnn.hidden_dim if (self.lnn and hasattr(self.lnn, 'hidden_dim')) else 128
            except Exception:
                # 不可用时降级到纯 numpy 实现
                self.lnn = None
                self._avail = False

        # 状态
        self.emotion = np.zeros(dim, dtype=np.float64)
        self._emotion_state = None  # 真实 LNN 状态
        self._memory_state = None
        self.tension = 0.0
        self.diagnostics: Dict[str, float] = {}

    @property
    def is_neurocognitive(self) -> bool:
        return self._avail

    def step(self, emotion_input: Optional[np.ndarray] = None, dt: float = 0.1) -> Dict[str, float]:
        """推进情感动力学

        Args:
            emotion_input: 外部情感输入 (None 时用 0)
            dt: 时间步

        Returns:
            诊断字典 {emotion, tension, approach, withdrawal, ...}
        """
        if emotion_input is None:
            emotion_input = np.zeros(self.dim, dtype=np.float64)
        else:
            emotion_input = np.asarray(emotion_input, dtype=np.float64)
            if len(emotion_input) != self.dim:
                # 截断或填充
                if len(emotion_input) < self.dim:
                    emotion_input = np.concatenate([
                        emotion_input, np.zeros(self.dim - len(emotion_input))
                    ])
                else:
                    emotion_input = emotion_input[:self.dim]

        if self.lnn is not None:
            # 用真实 EmotionLNN
            # API: forward(x: (batch, seq, features), initial_emotion, initial_memory, dt)
            # input_dim=129 需要完整波函数输入
            import torch
            with torch.no_grad():
                # 构造 (1, 1, 129) 输入: 前 dim 维放 emotion_input, 其余 0
                x_full = torch.zeros(1, 1, 129, dtype=torch.float32)
                x_full[0, 0, :min(len(emotion_input), 129)] = torch.tensor(
                    emotion_input[:min(len(emotion_input), 129)], dtype=torch.float32
                )
                init_e = self._emotion_state if self._emotion_state is not None else None
                init_m = self._memory_state if self._memory_state is not None else None
                e_seq, diag = self.lnn.forward(x_full, init_e, init_m, dt=dt)
                # e_seq: (batch, seq, emotion_dim) → 取最后一步
                self.emotion = e_seq[0, -1, :self.dim].cpu().numpy()
                # 保存状态
                self._emotion_state = e_seq[:, -1, :].detach()
                # memory 推断
                if hasattr(self.lnn, 'memory_dim'):
                    self._memory_state = torch.zeros(1, self.lnn.memory_dim)
            # tension 从 diagnostics 取
            self.tension = float(diag.get('tension', diag.get('tension_mean', 0.0)))
            self.diagnostics = {k: float(v) if hasattr(v, 'item') else v
                                for k, v in diag.items() if k != 'time_steps'}
        else:
            # 简化版: dE/dt = -E/τ + 趋近 - 退缩
            tau = 0.1
            decay = math.exp(-dt / tau)
            approach = 0.5 * (1.0 - self.emotion) * (1.0 - emotion_input)
            withdrawal = 0.3 * (1.0 + self.emotion) * (1.0 + emotion_input)
            d_emotion = (approach - withdrawal) * dt
            self.emotion = self.emotion * decay + d_emotion
            self.emotion = np.tanh(self.emotion)
            self.tension = float(np.linalg.norm(self.emotion - emotion_input))
            self.diagnostics = {
                'approach_mean': float(approach.mean()),
                'withdrawal_mean': float(withdrawal.mean()),
                'tension_mean': self.tension,
                'prediction_error_norm': float(np.linalg.norm(self.emotion - emotion_input)),
                'net_force': float(np.linalg.norm(approach - withdrawal)),
            }

        self.diagnostics['emotion_norm'] = float(np.linalg.norm(self.emotion))
        return self.diagnostics

    def to_coupling_matrix(self) -> np.ndarray:
        """把当前情感状态转耦合强度矩阵 (NxN)

        K_ij = K_base + α · emotion_i · emotion_j
        """
        e = self.emotion
        n = len(e)
        return float(self.tension) * np.outer(e, e) / (np.linalg.norm(e) ** 2 + 1e-12)


# ============================================================
# EmotionInjectedSync: 情感驱动 Kuramoto 同步
# ============================================================
class EmotionInjectedSync:
    """情感注入同步

    工作流:
        1. 情感源 (EmotionLNN) 推进一步
        2. 情感状态 → 耦合强度调制
        3. Kuramoto 引擎用调制后的 K 演化相位
        4. 序参量 r 反映情感-同步耦合效应

    数学模型:
        dθ_i/dt = ω_i + K_eff/N · Σ sin(θ_j - θ_i) + β · emotion_i
        K_eff = K_base · (1 + α · tension)
    """

    def __init__(
        self,
        sync_engine: Optional[SharedKuramotoEngine] = None,
        emotion_source: Optional[EmotionSource] = None,
        K_base: float = 1.0,
        alpha: float = 0.5,  # 情感-耦合强度系数
        beta: float = 0.1,   # 情感对相位的直接扰动
    ):
        """
        Args:
            sync_engine: 共享 Kuramoto 引擎 (None 时创建默认)
            emotion_source: 情感源 (None 时创建默认)
            K_base: 基础耦合强度
            alpha: 情感张力 → 耦合调制系数
            beta: 情感 → 相位直接扰动
        """
        self.K_base = K_base
        self.alpha = alpha
        self.beta = beta

        self.sync = sync_engine or SharedKuramotoEngine(K=K_base)
        self.emotion = emotion_source or EmotionSource()

        # 历史
        self.history: List[Dict[str, Any]] = []

        # 确保情感源维度与 Kuramoto 客户端数匹配
        self._sync_dim = 0

    def attach_clients(self, names_and_phases: Dict[str, np.ndarray]) -> None:
        """附加多个客户端

        Args:
            names_and_phases: {name: phases} 字典
        """
        for name, phases in names_and_phases.items():
            self.sync.attach(name, np.asarray(phases))
        # 记录总维度
        self._sync_dim = sum(
            len(p) for p in self.sync._clients.values()
        )

    def step(self, emotion_input: Optional[np.ndarray] = None, dt: float = 0.1) -> Dict[str, Any]:
        """推进一步: 情感 + 同步

        Args:
            emotion_input: 外部情感输入
            dt: 时间步

        Returns:
            状态字典 {r, K_eff, tension, emotion, per_client_r}
        """
        # 1. 情感推进一步
        diag = self.emotion.step(emotion_input, dt=dt)
        emotion_norm = diag.get('emotion_norm', 0.0)
        tension = self.emotion.tension

        # 2. 调制耦合强度
        K_eff = self.K_base * (1.0 + self.alpha * tension)
        self.sync.K = K_eff

        # 3. 在情感驱动下推 Kuramoto
        per_client_r = self.sync.step(steps=10)
        r_global = self.sync.order_parameter()

        # 4. 情感直接扰动相位
        if self.beta > 0 and self._sync_dim > 0:
            for name in list(self.sync._clients.keys()):
                n = len(self.sync._clients[name])
                # 把情感子集扰动到相位
                e = self.emotion.emotion[:n] if n <= len(self.emotion.emotion) else self.emotion.emotion
                self.sync._clients[name] = (
                    self.sync._clients[name] + self.beta * e
                ) % (2 * np.pi)

        # 记录
        snap = {
            'r_global': r_global,
            'K_eff': K_eff,
            'tension': tension,
            'emotion_norm': emotion_norm,
            'per_client_r': per_client_r,
            'emotion': self.emotion.emotion.copy(),
            **diag,
        }
        self.history.append(snap)
        return snap

    def run(self, n_steps: int = 50, emotion_inputs: Optional[List[np.ndarray]] = None) -> List[Dict[str, Any]]:
        """连续推 n_steps 步

        Args:
            n_steps: 步数
            emotion_inputs: 每步的情感输入列表 (None 时用 0)

        Returns:
            每步的状态列表
        """
        snaps = []
        for i in range(n_steps):
            ei = emotion_inputs[i] if emotion_inputs and i < len(emotion_inputs) else None
            snap = self.step(ei, dt=0.1)
            snaps.append(snap)
        return snaps

    def to_wave_packets(self) -> List[WavePacket]:
        """把当前情感+同步状态转 WavePacket 列表

        每个客户端 = 一个 WavePacket, psi 编码情感向量
        """
        packets = []
        e = self.emotion.emotion
        e_norm = np.linalg.norm(e)
        if e_norm > 0:
            psi = (e / e_norm).astype(np.complex128)
        else:
            psi = np.zeros(len(e), dtype=np.complex128)
        for name, phases in self.sync._clients.items():
            # 振幅 = 该客户端的同步度
            r = self.sync.order_parameter()
            amp = float(r)
            wp = WavePacket(
                psi=psi,
                origin=f"emotion_sync_{name}",
                domain="emotion_injected",
                frequency=float(self.sync._natural_freqs.get(name, np.zeros(1))[0]),
                phase=float(np.mean(phases)),
                amplitude=amp,
                entropy=0.0,
                timestamp=0.0,
                metadata={
                    "emotion_norm": float(np.linalg.norm(e)),
                    "tension": self.emotion.tension,
                    "K_eff": self.sync.K,
                    "r_global": r,
                    "client": name,
                },
            )
            packets.append(wp)
        return packets

    def summary(self) -> str:
        """生成可读摘要"""
        if not self.history:
            return "EmotionInjectedSync: 暂无数据"
        h = self.history[-1]
        lines = [
            "EmotionInjectedSync Summary:",
            f"  emotion dim:    {self.emotion.dim}",
            f"  is neurocognitive: {self.emotion.is_neurocognitive}",
            f"  K_eff:          {h['K_eff']:.4f}",
            f"  tension:        {h['tension']:.4f}",
            f"  emotion_norm:   {h['emotion_norm']:.4f}",
            f"  r_global:       {h['r_global']:.4f}",
            f"  per_client_r:   {h['per_client_r']}",
            f"  history len:    {len(self.history)}",
        ]
        return "\n".join(lines)
