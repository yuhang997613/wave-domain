"""
PCU 执行器 — 硬件 PCU 原语的软件级批量加速

架构:
  ┌─────────────────────────────────────────────────────┐
  │  PCUBatchExecutor (N PCU × 4 CU = 4N 并行通道)       │
  │                                                      │
  │  ┌──────────┐  ┌──────────┐       ┌──────────┐      │
  │  │  PCU 0   │  │  PCU 1   │  ...  │ PCU N-1  │      │
  │  │ 4×CU     │  │ 4×CU     │       │ 4×CU     │      │
  │  │ 64KB RAM │  │ 64KB RAM │       │ 64KB RAM │      │
  │  └──────────┘  └──────────┘       └──────────┘      │
  │       │             │                   │           │
  │       └─────────────┼───────────────────┘           │
  │                     │                               │
  │              QIS 指令集 (18条)                       │
  │    WCONV | WATT | WPOOL | WMIX | MRT | MWT | ...    │
  └─────────────────────────────────────────────────────┘

QIS (Quantum Instruction Set) 18条波场指令:
  类别 1 — 波函数变换: WCONV, WATT, WPOOL, WMIX
  类别 2 — 复波运算:   CADD, CMUL, CPHASE, CNORM
  类别 3 — 张量操作:   TENSOR, TMATMUL, TTRANSPOSE, TSLICE
  类别 4 — 内存操作:   MRT (Memory Read Tensor), MWT (Memory Write Tensor)
  类别 5 — 控制流:     LOOP, JMP, COND, HALT
  类别 6 — 同步:       BARRIER, SYNC
"""

import torch
import numpy as np
import time
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass, field
from enum import IntEnum

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.pcu.shared_batch_nn import SharedBatchNN, AgentState


# ═══════════════════════════════════════════════════════
# QIS 指令集定义
# ═══════════════════════════════════════════════════════

class QISOp(IntEnum):
    """QIS 18条波场指令编码 (5-bit opcode)"""
    # 类别 1: 波函数变换 (0x00-0x03)
    WCONV = 0x00     # Wave Convolution: Ψ_out = Ψ_a ⊗ Ψ_b
    WATT = 0x01      # Wave Attention: softmax(Q·K^T/√d)·V
    WPOOL = 0x02     # Wave Pooling: max/avg over wave dimensions
    WMIX = 0x03      # Wave Mixing: α·Ψ_a + (1-α)·Ψ_b
    
    # 类别 2: 复波运算 (0x04-0x07)
    CADD = 0x04      # Complex Add: (a+bi) + (c+di)
    CMUL = 0x05      # Complex Multiply: (a+bi)(c+di) = (ac-bd)+(ad+bc)i
    CPHASE = 0x06    # Complex Phase Shift: Ψ → Ψ·exp(iΔφ)
    CNORM = 0x07     # Complex Normalize: Ψ → Ψ/|Ψ|
    
    # 类别 3: 张量操作 (0x08-0x0B)
    TENSOR = 0x08    # Tensor Reshape/Transpose
    TMATMUL = 0x09   # Tensor Matrix Multiply
    TTRANSPOSE = 0x0A  # Tensor Transpose
    TSLICE = 0x0B    # Tensor Slice
    
    # 类别 4: 内存操作 (0x0C-0x0D)
    MRT = 0x0C       # Memory Read Tensor: eMRAM[addr] → register
    MWT = 0x0D       # Memory Write Tensor: register → eMRAM[addr]
    
    # 类别 5: 控制流 (0x0E-0x11)
    LOOP = 0x0E      # Loop begin
    JMP = 0x0F       # Jump
    COND = 0x10      # Conditional branch
    HALT = 0x11      # Halt execution
    
    # 类别 6: 同步 (0x12-0x13)
    BARRIER = 0x12   # Barrier synchronization
    SYNC = 0x13      # Sync all PCUs


@dataclass
class WaveInstruction:
    """QIS 波场指令"""
    op: QISOp
    src_a: int = 0    # 源操作数A (寄存器索引)
    src_b: int = 0    # 源操作数B (寄存器索引)
    dst: int = 0      # 目标寄存器索引
    imm: float = 0.0  # 立即数
    mem_addr: int = 0 # 内存地址 (用于 MRT/MWT)
    
    def encode(self) -> int:
        """编码为 32-bit 指令字"""
        instr = 0
        instr |= (self.op.value & 0x1F) << 27
        instr |= (self.src_a & 0x3F) << 21
        instr |= (self.src_b & 0x3F) << 15
        instr |= (self.dst & 0x3F) << 9
        instr |= (self.mem_addr & 0x1FF)
        return instr
    
    @classmethod
    def decode(cls, instr: int) -> 'WaveInstruction':
        """从 32-bit 指令字解码"""
        return cls(
            op=QISOp((instr >> 27) & 0x1F),
            src_a=(instr >> 21) & 0x3F,
            src_b=(instr >> 15) & 0x3F,
            dst=(instr >> 9) & 0x3F,
            mem_addr=instr & 0x1FF,
        )


class QISInstructionSet:
    """QIS 指令集 — 18条波场指令的软件实现"""
    
    def __init__(self, device: str = "cpu"):
        self.device = device
    
    def execute(self, op: QISOp, registers: List[torch.Tensor],
                mem_addr: int = 0, imm: float = 0.0) -> torch.Tensor:
        """执行单条 QIS 指令"""
        if op == QISOp.WCONV:
            return self._wconv(registers[0], registers[1])
        elif op == QISOp.WATT:
            return self._watt(registers[0], registers[1], registers[2] if len(registers) > 2 else None)
        elif op == QISOp.WPOOL:
            return self._wpool(registers[0])
        elif op == QISOp.WMIX:
            return self._wmix(registers[0], registers[1], alpha=imm)
        elif op == QISOp.CADD:
            return registers[0] + registers[1]
        elif op == QISOp.CMUL:
            return self._cmul(registers[0], registers[1])
        elif op == QISOp.CPHASE:
            return self._cphase(registers[0], imm)
        elif op == QISOp.CNORM:
            return self._cnorm(registers[0])
        elif op == QISOp.TMATMUL:
            return torch.matmul(registers[0], registers[1])
        elif op == QISOp.TTRANSPOSE:
            return registers[0].transpose(-2, -1)
        else:
            raise ValueError(f"Unsupported QIS op: {op}")
    
    def _wconv(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """波函数卷积: 1D convolution"""
        # 确保形状兼容
        if a.dim() == 1:
            a = a.unsqueeze(0).unsqueeze(0)  # [1, 1, D]
        elif a.dim() == 2:
            a = a.unsqueeze(1)  # [B, 1, D]
        if b.dim() == 1:
            b = b.unsqueeze(0).unsqueeze(0)
        elif b.dim() == 2:
            b = b.unsqueeze(1)
        
        kernel_size = min(b.shape[-1], a.shape[-1] // 2 + 1)
        result = torch.nn.functional.conv1d(
            a, b[:, :, :kernel_size],
            padding=kernel_size // 2
        )
        return result.squeeze(1) if result.shape[1] == 1 else result
    
    def _watt(self, q: torch.Tensor, k: torch.Tensor, v: Optional[torch.Tensor] = None) -> torch.Tensor:
        """波函数注意力: softmax(Q·K^T/√d)·V"""
        if v is None:
            v = k
        d = q.shape[-1]
        scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(d)
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, v)
    
    def _wpool(self, x: torch.Tensor) -> torch.Tensor:
        """波函数池化: 振幅加权平均"""
        if x.is_complex():
            weights = torch.abs(x)
        else:
            weights = x.abs()
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-10)
        return (x * weights).sum(dim=-1)
    
    def _wmix(self, a: torch.Tensor, b: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
        """波函数混合: α·a + (1-α)·b"""
        alpha = max(0.0, min(1.0, alpha))
        return alpha * a + (1 - alpha) * b
    
    def _cmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """复数乘法"""
        if a.is_complex() and b.is_complex():
            return a * b
        elif a.is_complex():
            return a * b
        else:
            return a * b
    
    def _cphase(self, x: torch.Tensor, delta: float) -> torch.Tensor:
        """相位偏移: x → x·exp(i·δ)"""
        if x.is_complex():
            return x * torch.exp(torch.tensor(1j * delta, device=x.device, dtype=x.dtype))
        return x
    
    def _cnorm(self, x: torch.Tensor) -> torch.Tensor:
        """归一化"""
        norm = torch.norm(x)
        if norm > 1e-10:
            return x / norm
        return x


# ═══════════════════════════════════════════════════════
# PCU 仿真器 — 模拟硬件 PCU 执行
# ═══════════════════════════════════════════════════════

@dataclass
class PCUState:
    """单个 PCU 状态"""
    pcu_id: int
    registers: List[torch.Tensor] = field(default_factory=list)  # 64个通用寄存器
    emram: Dict[int, torch.Tensor] = field(default_factory=dict)  # 64KB eMRAM (稀疏)
    cycle_count: int = 0
    n_ops_executed: int = 0
    idle: bool = True
    
    def __post_init__(self):
        # 初始化 64 个寄存器
        self.registers = [torch.zeros(1) for _ in range(64)]


class PCUEmulator:
    """
    单 PCU 仿真器 — 模拟 1 PCU = 4 CU + 64KB eMRAM
    
    4 个 CU 可并行执行 4 条 QIS 指令 (每周期 4 条)
    """
    
    def __init__(self, pcu_id: int = 0, device: str = "cpu"):
        self.pcu_id = pcu_id
        self.device = device
        self.state = PCUState(pcu_id=pcu_id)
        self.qis = QISInstructionSet(device=device)
        self.n_cu = 4  # 4 CU per PCU
        
        # 执行统计
        self._total_cycles = 0
        self._total_ops = 0
    
    def load_instruction(self, instr: WaveInstruction) -> bool:
        """加载指令到 CU 队列 (返回是否成功)"""
        self.state.idle = False
        return True
    
    def tick(self, instructions: List[WaveInstruction]) -> List[torch.Tensor]:
        """
        执行一个周期 (最多 4 条指令并行)
        
        Returns:
            results: 每条指令的结果
        """
        results = []
        n_instr = min(len(instructions), self.n_cu)
        
        for i in range(n_instr):
            instr = instructions[i]
            regs = []
            
            # 获取源操作数
            if instr.src_a < len(self.state.registers):
                regs.append(self.state.registers[instr.src_a])
            if instr.src_b < len(self.state.registers):
                regs.append(self.state.registers[instr.src_b])
            
            # 执行 QIS 指令
            try:
                result = self.qis.execute(instr.op, regs, instr.mem_addr, instr.imm)
                if instr.dst < len(self.state.registers):
                    self.state.registers[instr.dst] = result
                results.append(result)
                self._total_ops += 1
            except Exception:
                results.append(torch.zeros(1))
        
        self._total_cycles += 1
        self.state.cycle_count += 1
        
        return results
    
    def mrt(self, addr: int, shape: Tuple[int, ...]) -> torch.Tensor:
        """MRT: Memory Read Tensor — 从 eMRAM 读取"""
        if addr in self.state.emram:
            return self.state.emram[addr]
        return torch.zeros(1)
    
    def mwt(self, addr: int, data: torch.Tensor):
        """MWT: Memory Write Tensor — 写入 eMRAM"""
        self.state.emram[addr] = data.detach().clone()
    
    def get_stats(self) -> Dict:
        return {
            'pcu_id': self.pcu_id,
            'total_cycles': self._total_cycles,
            'total_ops': self._total_ops,
            'ops_per_cycle': self._total_ops / max(1, self._total_cycles),
            'n_registers_used': sum(1 for r in self.state.registers if r.numel() > 1),
            'emram_entries': len(self.state.emram),
        }


# ═══════════════════════════════════════════════════════
# PCU 批量执行器 — 核心加速引擎
# ═══════════════════════════════════════════════════════

class PCUBatchExecutor:
    """
    PCU 批量并行执行器
    
    将 N 个 Agent 的操作映射到 M 个 PCU 上并行执行。
    实现方式: 使用 PyTorch 向量化操作模拟 4N 路 CU 并行。
    
    映射策略:
    - 每个 Agent 的认知处理 → 分配到 1 个 PCU (使用 4 CU 并行)
    - N 个 Agent → ceil(N/4) 个 PCU 批量处理
    - 批量操作: batch_size = min(N, n_pcu * 4) 路并行
    """
    
    def __init__(self, n_pcu: int = 64, n_cu_per_pcu: int = 4,
                 device: str = "cpu", use_amp: bool = False):
        """
        Args:
            n_pcu: PCU 数量
            n_cu_per_pcu: 每 PCU 的 CU 数 (硬件固定为 4)
            device: 计算设备
            use_amp: 是否使用自动混合精度 (fp16)
        """
        self.n_pcu = n_pcu
        self.n_cu_per_pcu = n_cu_per_pcu
        self.total_cu = n_pcu * n_cu_per_pcu
        self.device = device
        self.use_amp = use_amp
        
        # QIS 指令集
        self.qis = QISInstructionSet(device=device)
        
        # PCU 仿真器 (用于统计)
        self.pcus: List[PCUEmulator] = [
            PCUEmulator(pcu_id=i, device=device)
            for i in range(n_pcu)
        ]
        
        # 批量执行统计
        self._n_batches = 0
        self._total_items = 0
        self._batch_times: List[float] = []
        
        # 预分配 CU 寄存器 (64 registers × n_pcu)
        self._cu_registers: Dict[int, torch.Tensor] = {}
        
        # 共享 NN (可选，用于批量推理加速)
        self.shared_nn: Optional[SharedBatchNN] = None
    
    def set_shared_nn(self, shared_nn: SharedBatchNN):
        """设置共享神经网络，启用真正的批量推理"""
        self.shared_nn = shared_nn
    
    def batch_cognitive_step(self, agents: List[Any],
                              perceptions: torch.Tensor,
                              agent_states: Optional[List[AgentState]] = None) -> torch.Tensor:
        """
        批量执行三层认知处理 (模拟 PCU 阵列并行)
        
        当 shared_nn 可用时，使用真正的批量推理 (O(1) 次 NN 调用)
        否则回退到逐个 agent 的循环调用 (O(N) 次 NN 调用)
        
        Args:
            agents: Agent 列表
            perceptions: [N, D] 批量感知输入
            agent_states: [N] AgentState 列表 (共享 NN 模式时需要)
        
        Returns:
            meta_outputs: [N, meta_dim] 批量元认知输出
        """
        t0 = time.perf_counter()
        n = len(agents)
        self._n_batches += 1
        self._total_items += n
        
        # 确保在正确设备上
        if perceptions.device.type != self.device:
            perceptions = perceptions.to(self.device)
        
        # ── 共享 NN 批量推理 (快速路径) ──
        if self.shared_nn is not None and agent_states is not None:
            meta_outputs, agent_states, _ = self.shared_nn(
                perceptions, agent_states, return_state=True
            )
            elapsed = time.perf_counter() - t0
            self._batch_times.append(elapsed)
            return meta_outputs
        
        # ── 回退: 逐个 agent 处理 ──
        # 批量情感层
        emotion_outputs = []
        for i in range(0, n, self.total_cu):
            batch_end = min(i + self.total_cu, n)
            batch_perceptions = perceptions[i:batch_end]
            
            batch_emotions = []
            for j in range(batch_end - i):
                agent_idx = i + j
                agent = agents[agent_idx]
                inp = batch_perceptions[j]
                if inp.dim() == 0:
                    inp = inp.unsqueeze(0)
                with torch.no_grad():
                    emo, _ = agent.emotion_layer(inp.real if inp.is_complex() else inp, return_diagnostics=True)
                batch_emotions.append(emo)
            emotion_outputs.extend(batch_emotions)
        
        emotions = torch.stack([e.mean(dim=-1) if e.dim() > 1 else e for e in emotion_outputs])
        
        # 批量认知层
        cognition_outputs = self.qis._watt(emotions, emotions, emotions)
        
        # 批量元认知层
        meta_input = torch.cat([cognition_outputs, emotions], dim=-1)
        meta_outputs = []
        for i in range(0, n, self.total_cu):
            batch_end = min(i + self.total_cu, n)
            batch_meta = []
            for j in range(batch_end - i):
                agent_idx = i + j
                agent = agents[agent_idx]
                inp = meta_input[j]
                if inp.dim() == 0:
                    inp = inp.unsqueeze(0)
                with torch.no_grad():
                    meta, _ = agent.meta_layer(inp.unsqueeze(0), emotions[j].unsqueeze(0))
                batch_meta.append(meta.squeeze(0))
            meta_outputs.extend(batch_meta)
        
        meta_tensor = torch.stack(meta_outputs)
        
        elapsed = time.perf_counter() - t0
        self._batch_times.append(elapsed)
        
        return meta_tensor
    
    def batch_wave_ops(self, waves: torch.Tensor, op: QISOp,
                       imm: float = 0.0) -> torch.Tensor:
        """
        批量波函数操作 (模拟 PCU CU 阵列并行执行)
        
        Args:
            waves: [N, D] 或 [N, D] 复数张量
            op: QIS 操作码
            imm: 立即数
        """
        # 按 CU 数量分批次
        n = waves.shape[0]
        results = []
        
        for i in range(0, n, self.total_cu):
            batch = waves[i:i + self.total_cu]
            result = self.qis.execute(op, [batch], imm=imm)
            results.append(result)
        
        return torch.cat(results, dim=0) if len(results) > 1 else results[0]
    
    def batch_kuramoto_sync(self, phases: torch.Tensor,
                            freq: torch.Tensor,
                            coupling: float = 1.0,
                            dt: float = 0.01) -> torch.Tensor:
        """
        批量 Kuramoto 同步 (PCU 并行加速)
        
        dθ_i/dt = ω_i + K/N · Σ_j sin(θ_j - θ_i)
        
        使用向量化操作避免 O(N²) 循环
        """
        n = phases.shape[0]
        
        # 向量化: θ_j - θ_i = θ_j - θ_i^T (广播)
        phase_diff = phases.unsqueeze(1) - phases.unsqueeze(0)  # [N, N]
        sin_diff = torch.sin(phase_diff)  # [N, N]
        
        # 耦合项: K/N · Σ_j sin(θ_j - θ_i)
        coupling_term = coupling / n * sin_diff.sum(dim=1)  # [N]
        
        # 更新: θ_i += (ω_i + coupling_term) * dt
        new_phases = phases + (freq + coupling_term) * dt
        
        return new_phases % (2 * np.pi)
    
    def batch_emotion_propagation(self, emotions: torch.Tensor,
                                   adjacency: torch.Tensor,
                                   coupling: float = 0.1,
                                   steps: int = 3) -> torch.Tensor:
        """
        批量情感传播 (PCU 并行加速)
        
        E_i(t+1) = E_i(t) + α·Σ A_ij·(E_j - E_i)
        
        Args:
            emotions: [N, D] 情感张量
            adjacency: [N, N] 邻接矩阵
        """
        n = emotions.shape[0]
        
        # 行归一化邻接矩阵
        row_sums = adjacency.sum(dim=1, keepdim=True).clamp(min=1e-10)
        adj_norm = adjacency / row_sums
        
        propagated = emotions
        for _ in range(steps):
            # 向量化: neighbor_avg = A_norm @ E
            neighbor_avg = adj_norm @ propagated
            diff = neighbor_avg - propagated
            propagated = propagated + coupling * diff
        
        return propagated
    
    def batch_physical_perceive(self, env_wave: ComplexWaveTensor,
                                 agent_positions: torch.Tensor,
                                 agent_waves: List[ComplexWaveTensor]) -> torch.Tensor:
        """
        批量物理世界感知 (PCU 并行加速)
        
        Args:
            env_wave: 环境波函数
            agent_positions: [N, 3] agent 位置
            agent_waves: N 个 agent 波函数
        
        Returns:
            perceived: [N, D] 感知结果
        """
        n = len(agent_waves)
        env_data = env_wave.to_complex()  # [D]
        
        perceived = []
        # 批量处理：按 CU 数量分批次
        for i in range(0, n, self.total_cu):
            batch_end = min(i + self.total_cu, n)
            batch_waves = agent_waves[i:batch_end]
            
            # 堆叠波函数
            batch_data = torch.stack([w.to_complex() for w in batch_waves])
            
            # 批量干涉: env_wave ⊗ agent_wave
            alpha = 0.6
            w1 = np.sqrt(alpha)
            w2 = np.sqrt(1 - alpha)
            batch_result = w1 * env_data.unsqueeze(0) + w2 * batch_data
            
            perceived.append(batch_result)
        
        return torch.cat(perceived, dim=0)
    
    def get_throughput(self) -> Dict:
        """获取吞吐量统计"""
        if not self._batch_times:
            return {'ops_per_second': 0.0, 'avg_batch_time_ms': 0.0}
        
        avg_batch_time = sum(self._batch_times) / len(self._batch_times)
        avg_items_per_batch = self._total_items / max(1, self._n_batches)
        ops_per_second = self._total_items / max(0.001, sum(self._batch_times))
        
        return {
            'n_batches': self._n_batches,
            'total_items': self._total_items,
            'avg_batch_time_ms': avg_batch_time * 1000,
            'avg_items_per_batch': avg_items_per_batch,
            'ops_per_second': ops_per_second,
            'total_cu': self.total_cu,
            'n_pcu': self.n_pcu,
            'device': self.device,
        }
    
    def get_pcu_stats(self) -> List[Dict]:
        """获取所有 PCU 统计"""
        return [pcu.get_stats() for pcu in self.pcus]