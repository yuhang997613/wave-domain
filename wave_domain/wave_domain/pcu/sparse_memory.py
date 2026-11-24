"""
SparseTensor and PagedMemory — 大规模 Agent 内存管理

面向 10K+ Agent 部署场景:
- SparseTensor: COO-format sparse tensor for wave states, with pack/unpack methods
- PagedMemory: Paged loading for agent states, 4KB pages, LRU eviction, page fault handling
- SparseMemoryPool: Memory pool for sparse wave tensors, 64MB pool, slab allocation
"""

import torch
import numpy as np
import time
import threading
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from collections import OrderedDict

from wave_domain.core.wave_tensor import ComplexWaveTensor


# ═══════════════════════════════════════════════════════
# SparseTensor — COO-format sparse tensor for wave states
# ═══════════════════════════════════════════════════════

@dataclass
class SparseTensor:
    """
    COO-format sparse tensor for wave states.

    稀疏波状态张量，用于存储大规模 Agent 中只有部分活跃的状态。
    格式: indices [2, nnz], values [nnz], shape [M, N]
    """
    indices: torch.Tensor   # [2, nnz] 坐标 (row, col)
    values: torch.Tensor    # [nnz] 非零值
    shape: Tuple[int, ...]

    def __post_init__(self):
        if self.indices.ndim != 2 or self.indices.shape[0] != 2:
            raise ValueError(f"indices must be [2, nnz], got shape {self.indices.shape}")
        if self.values.ndim != 1:
            raise ValueError(f"values must be [nnz], got shape {self.values.shape}")
        if self.indices.shape[1] != self.values.shape[0]:
            raise ValueError(
                f"indices cols ({self.indices.shape[1]}) != values len ({self.values.shape[0]})"
            )

    @property
    def nnz(self) -> int:
        return self.values.shape[0]

    @property
    def density(self) -> float:
        total = 1
        for s in self.shape:
            total *= s
        return self.nnz / max(1, total)

    @classmethod
    def from_dense(cls, tensor: torch.Tensor, threshold: float = 0.0) -> 'SparseTensor':
        """
        从稠密张量创建稀疏张量。

        Args:
            tensor: 稠密张量 [M, N]
            threshold: 低于此值的元素视为零
        """
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim > 2:
            tensor = tensor.reshape(tensor.shape[0], -1)

        mask = tensor.abs() > threshold
        indices = torch.nonzero(mask, as_tuple=False).t()  # [2, nnz]
        values = tensor[mask]

        return cls(indices=indices, values=values, shape=tensor.shape)

    def to_dense(self) -> torch.Tensor:
        """转换为稠密张量 [M, N]"""
        dense = torch.zeros(self.shape, device=self.values.device, dtype=self.values.dtype)
        rows = self.indices[0]
        cols = self.indices[1]
        dense[rows, cols] = self.values
        return dense

    @classmethod
    def from_wave_tensor(cls, wave: ComplexWaveTensor, threshold: float = 0.01) -> 'SparseTensor':
        """从 ComplexWaveTensor 创建稀疏张量（合并 amplitude 和 phase）"""
        # 使用 intensity 作为稀疏性判断
        intensity = wave.intensity  # [*dims]
        if intensity.ndim == 1:
            intensity = intensity.unsqueeze(0)
        if intensity.ndim > 2:
            intensity = intensity.reshape(intensity.shape[0], -1)

        mask = intensity > threshold
        indices = torch.nonzero(mask, as_tuple=False).t()

        # 存储复数数据
        complex_data = wave.to_complex()  # [*dims]
        if complex_data.ndim == 1:
            complex_data = complex_data.unsqueeze(0)
        if complex_data.ndim > 2:
            complex_data = complex_data.reshape(complex_data.shape[0], -1)

        values = complex_data[mask]

        return cls(indices=indices, values=values, shape=complex_data.shape)

    def to_wave_tensor(self) -> ComplexWaveTensor:
        """转换为 ComplexWaveTensor"""
        dense = self.to_dense()
        return ComplexWaveTensor.from_complex(dense)

    def pack(self) -> bytes:
        """
        打包为字节序列（用于网络传输/持久化）。

        Format: [shape_dims:u8][dims:u32*shape_dims][nnz:u32][indices_dtype_len:u8][indices_dtype:str]
                [values_dtype_len:u8][values_dtype:str][indices:raw][values:raw]
        """
        import struct
        shape_bytes = struct.pack(f'<B{len(self.shape)}I', len(self.shape), *self.shape)
        nnz_bytes = struct.pack('<I', self.nnz)

        # dtype 信息
        indices_dtype_str = str(self.indices.dtype).encode('utf-8')
        values_dtype_str = str(self.values.dtype).encode('utf-8')

        dtype_bytes = struct.pack('<B', len(indices_dtype_str))
        dtype_bytes += indices_dtype_str
        dtype_bytes += struct.pack('<B', len(values_dtype_str))
        dtype_bytes += values_dtype_str

        indices_flat = self.indices.numpy().tobytes()
        values_flat = self.values.numpy().tobytes()

        return shape_bytes + nnz_bytes + dtype_bytes + indices_flat + values_flat

    @classmethod
    def unpack(cls, data: bytes) -> 'SparseTensor':
        """
        从字节序列解包。

        Args:
            data: 由 pack() 生成的字节序列
        """
        import struct
        import numpy as np
        offset = 0
        shape_dims = struct.unpack_from('<B', data, offset)[0]
        offset += 1
        shape = struct.unpack_from(f'<{shape_dims}I', data, offset)
        offset += 4 * shape_dims
        nnz = struct.unpack_from('<I', data, offset)[0]
        offset += 4

        # 读取 dtype
        indices_dtype_len = struct.unpack_from('<B', data, offset)[0]
        offset += 1
        indices_dtype_str = data[offset:offset + indices_dtype_len].decode('utf-8')
        offset += indices_dtype_len

        values_dtype_len = struct.unpack_from('<B', data, offset)[0]
        offset += 1
        values_dtype_str = data[offset:offset + values_dtype_len].decode('utf-8')
        offset += values_dtype_len

        # 读取 indices（转换 torch dtype 字符串为 numpy 兼容格式）
        _indices_dtype_str = indices_dtype_str.replace("torch.", "")
        indices_dtype = np.dtype(_indices_dtype_str)
        indices_size = nnz * 2 * indices_dtype.itemsize
        indices_np = np.frombuffer(
            data[offset:offset + indices_size],
            dtype=indices_dtype
        ).reshape(2, nnz)
        indices = torch.from_numpy(indices_np.copy()).long()
        offset += indices_size

        # 读取 values
        _values_dtype_str = values_dtype_str.replace("torch.", "")
        values_dtype = np.dtype(_values_dtype_str)
        values_size = nnz * values_dtype.itemsize
        values_np = np.frombuffer(
            data[offset:offset + values_size],
            dtype=values_dtype
        )
        values = torch.from_numpy(values_np.copy())

        return cls(indices=indices, values=values, shape=shape)

    def __repr__(self) -> str:
        return f"SparseTensor(shape={self.shape}, nnz={self.nnz}, density={self.density:.6f})"


# ═══════════════════════════════════════════════════════
# PagedMemory — Paged loading for agent states
# ═══════════════════════════════════════════════════════

PAGE_SIZE = 4096  # 4KB pages


@dataclass
class MemoryPage:
    """单个内存页，存储一批 agent 状态"""
    page_id: int
    agent_range: Tuple[int, int]  # [start_agent_id, end_agent_id)
    data: Dict[str, torch.Tensor] = field(default_factory=dict)
    dirty: bool = False
    last_access: float = 0.0


class PagedMemory:
    """
    Paged memory for agent states.

    将 Agent 状态分页存储，按需加载，LRU 淘汰。
    支持 page fault 处理（从后备存储加载缺失页）。

    使用场景:
        - 10K+ Agent 无法全部放入 GPU 显存
        - 按需加载活跃 Agent 的页
        - 通过 LRU 淘汰非活跃 Agent 的页
    """

    def __init__(self, total_agents: int, agent_state_dim: int = 128,
                 max_pages: int = 256, device: str = "cpu",
                 backend_storage: Optional[Dict[int, Dict[str, torch.Tensor]]] = None):
        """
        Args:
            total_agents: 总 Agent 数量
            agent_state_dim: 每个 Agent 状态向量的维度
            max_pages: 最大缓存页数
            device: 设备
            backend_storage: 后备存储（模拟磁盘/远程存储），key=agent_id, value=状态字典
        """
        self.total_agents = total_agents
        self.agent_state_dim = agent_state_dim
        self.max_pages = max_pages
        self.device = device

        # 计算每页可容纳的 Agent 数
        # 每个 Agent 状态: agent_state_dim * 4 bytes (float32)
        agent_state_bytes = agent_state_dim * 4
        self.agents_per_page = max(1, PAGE_SIZE // agent_state_bytes)

        # 计算总页数
        self.total_pages = (total_agents + self.agents_per_page - 1) // self.agents_per_page

        # 页缓存: page_id -> MemoryPage
        self._pages: OrderedDict[int, MemoryPage] = OrderedDict()
        self._lock = threading.RLock()

        # 后备存储
        self._backend = backend_storage or {}

        # 统计
        self._page_faults: int = 0
        self._page_hits: int = 0
        self._evictions: int = 0
        self._total_bytes_loaded: int = 0

        # 预分配页
        for page_id in range(min(max_pages, self.total_pages)):
            self._allocate_page(page_id)

    def _agent_to_page(self, agent_id: int) -> int:
        """将 agent_id 映射到页号"""
        return agent_id // self.agents_per_page

    def _agent_range(self, page_id: int) -> Tuple[int, int]:
        """获取页涵盖的 agent_id 范围"""
        start = page_id * self.agents_per_page
        end = min(start + self.agents_per_page, self.total_agents)
        return start, end

    def _allocate_page(self, page_id: int) -> MemoryPage:
        """分配新页（从后备存储加载或初始化）"""
        start, end = self._agent_range(page_id)
        n_agents_in_page = end - start

        data = {}
        if start in self._backend:
            data = self._backend[start]
        else:
            data = {
                'states': torch.zeros(n_agents_in_page, self.agent_state_dim,
                                       device=self.device, dtype=torch.float32),
                'phases': torch.zeros(n_agents_in_page, device=self.device, dtype=torch.float32),
                'freqs': torch.ones(n_agents_in_page, device=self.device, dtype=torch.float32),
            }

        page = MemoryPage(
            page_id=page_id,
            agent_range=(start, end),
            data=data,
            last_access=time.time(),
        )
        self._pages[page_id] = page
        return page

    def _evict_lru(self):
        """淘汰最久未使用的页"""
        if not self._pages:
            return

        # 找到最久未访问的页
        lru_page_id = min(self._pages.keys(), key=lambda pid: self._pages[pid].last_access)

        page = self._pages[lru_page_id]
        # 如果脏页，写回后备存储
        if page.dirty:
            self._backend[page.page_id] = {k: v.clone() for k, v in page.data.items()}
            page.dirty = False

        del self._pages[lru_page_id]
        self._evictions += 1

    def _handle_page_fault(self, page_id: int) -> MemoryPage:
        """处理缺页异常：加载缺失页"""
        with self._lock:
            self._page_faults += 1

            # 如果缓存已满，淘汰 LRU
            while len(self._pages) >= self.max_pages:
                self._evict_lru()

            return self._allocate_page(page_id)

    def read(self, agent_ids: List[int]) -> Dict[str, torch.Tensor]:
        """
        读取一批 Agent 的状态。

        Args:
            agent_ids: Agent ID 列表

        Returns:
            states: [N, agent_state_dim] 状态张量
            phases: [N] 相位
            freqs: [N] 频率
        """
        n = len(agent_ids)
        result_states = torch.zeros(n, self.agent_state_dim, device=self.device)
        result_phases = torch.zeros(n, device=self.device)
        result_freqs = torch.ones(n, device=self.device)

        # 按页分组
        page_groups: Dict[int, List[Tuple[int, int]]] = {}
        for out_idx, agent_id in enumerate(agent_ids):
            page_id = self._agent_to_page(agent_id)
            page_groups.setdefault(page_id, []).append((out_idx, agent_id))

        for page_id, mappings in page_groups.items():
            # 检查页是否在缓存中
            with self._lock:
                if page_id in self._pages:
                    page = self._pages[page_id]
                    page.last_access = time.time()
                    self._page_hits += 1
                else:
                    page = self._handle_page_fault(page_id)

            # 提取数据
            start = page.agent_range[0]
            for out_idx, agent_id in mappings:
                local_idx = agent_id - start
                if local_idx < result_states.shape[0]:
                    result_states[out_idx] = page.data['states'][local_idx]
                    result_phases[out_idx] = page.data['phases'][local_idx]
                    result_freqs[out_idx] = page.data['freqs'][local_idx]

        return {
            'states': result_states,
            'phases': result_phases,
            'freqs': result_freqs,
        }

    def write(self, agent_ids: List[int], states: torch.Tensor,
              phases: Optional[torch.Tensor] = None,
              freqs: Optional[torch.Tensor] = None):
        """
        写入一批 Agent 的状态。

        Args:
            agent_ids: Agent ID 列表
            states: [N, agent_state_dim] 状态张量
            phases: [N] 相位
            freqs: [N] 频率
        """
        # 按页分组
        page_groups: Dict[int, List[Tuple[int, int]]] = {}
        for out_idx, agent_id in enumerate(agent_ids):
            page_id = self._agent_to_page(agent_id)
            page_groups.setdefault(page_id, []).append((out_idx, agent_id))

        for page_id, mappings in page_groups.items():
            with self._lock:
                if page_id not in self._pages:
                    self._handle_page_fault(page_id)
                page = self._pages[page_id]
                page.last_access = time.time()
                page.dirty = True

            start = page.agent_range[0]
            for out_idx, agent_id in mappings:
                local_idx = agent_id - start
                page.data['states'][local_idx] = states[out_idx].to(page.data['states'].device)
                if phases is not None:
                    page.data['phases'][local_idx] = phases[out_idx].to(page.data['phases'].device)
                if freqs is not None:
                    page.data['freqs'][local_idx] = freqs[out_idx].to(page.data['freqs'].device)

    def flush(self):
        """将所有脏页写回后备存储"""
        with self._lock:
            for page_id, page in list(self._pages.items()):
                if page.dirty:
                    self._backend[page_id] = {k: v.clone() for k, v in page.data.items()}
                    page.dirty = False

    def get_stats(self) -> Dict:
        """获取分页内存统计"""
        with self._lock:
            total = self._page_faults + self._page_hits
            hit_rate = self._page_hits / max(1, total)
            return {
                'total_pages': self.total_pages,
                'cached_pages': len(self._pages),
                'max_pages': self.max_pages,
                'page_hits': self._page_hits,
                'page_faults': self._page_faults,
                'evictions': self._evictions,
                'hit_rate': hit_rate,
                'agents_per_page': self.agents_per_page,
                'total_agents': self.total_agents,
                'page_size_bytes': PAGE_SIZE,
                'total_bytes_loaded': self._total_bytes_loaded,
            }


# ═══════════════════════════════════════════════════════
# SparseMemoryPool — Memory pool for sparse wave tensors
# ═══════════════════════════════════════════════════════

class SlabAllocator:
    """Slab 分配器：按大小类预分配内存块"""

    def __init__(self, size_classes: List[int], num_slabs_per_class: int = 32):
        self.size_classes = sorted(size_classes)
        self.num_slabs_per_class = num_slabs_per_class
        self._free: Dict[int, List[torch.Tensor]] = {}
        self._allocated: Dict[int, int] = {}

        for sz in size_classes:
            self._free[sz] = []
            self._allocated[sz] = 0

    def allocate(self, size: int, device: str = "cpu") -> torch.Tensor:
        """分配指定大小的内存块"""
        # 找到合适的大小类
        chosen_class = None
        for sz in self.size_classes:
            if sz >= size:
                chosen_class = sz
                break

        if chosen_class is None:
            chosen_class = size

        if chosen_class not in self._free:
            self._free[chosen_class] = []
            self._allocated[chosen_class] = 0

        if self._free[chosen_class]:
            tensor = self._free[chosen_class].pop()
            tensor.zero_()
            return tensor

        self._allocated[chosen_class] += 1
        return torch.zeros(chosen_class, device=device, dtype=torch.float32)

    def free(self, tensor: torch.Tensor):
        """归还内存块"""
        sz = tensor.shape[0]
        if sz not in self._free:
            self._free[sz] = []
        self._free[sz].append(tensor)

    def get_stats(self) -> Dict:
        return {
            'size_classes': len(self.size_classes),
            'total_allocated': sum(v for v in self._allocated.values()),
            'total_free': sum(len(v) for v in self._free.values()),
            'by_class': {
                sz: {'allocated': self._allocated.get(sz, 0), 'free': len(self._free.get(sz, []))}
                for sz in self.size_classes
            }
        }


class SparseMemoryPool:
    """
    Memory pool for sparse wave tensors.

    64MB 总池，slab 分配。
    面向大规模稀疏 wave tensor 的高效内存管理。
    """

    POOL_SIZE = 64 * 1024 * 1024  # 64MB

    def __init__(self, pool_size: int = POOL_SIZE, device: str = "cpu"):
        self.pool_size = pool_size
        self.device = device

        # 大小类（字节）：4KB, 16KB, 64KB, 256KB, 1MB
        size_classes = [4 * 1024, 16 * 1024, 64 * 1024, 256 * 1024, 1 * 1024 * 1024]
        self.slab = SlabAllocator(size_classes, num_slabs_per_class=pool_size // (64 * 1024))

        # 预分配底层大块
        self._base_tensor = torch.zeros(pool_size // 4, device=device, dtype=torch.float32)  # 浮点单元
        self._offset = 0
        self._lock = threading.RLock()

        # 统计
        self._total_allocations = 0
        self._total_frees = 0
        self._peak_usage = 0

    def acquire(self, num_elements: int) -> torch.Tensor:
        """
        从池中分配张量（返回底层 base_tensor 的视图）。

        Args:
            num_elements: 元素数量

        Returns:
            torch.Tensor: 预分配内存的视图
        """
        with self._lock:
            self._total_allocations += 1
            if self._offset + num_elements <= self._base_tensor.shape[0]:
                view = self._base_tensor[self._offset:self._offset + num_elements]
                self._offset += num_elements
                self._peak_usage = max(self._peak_usage, self._offset)
                return view
            else:
                # 池已满，回退到独立分配
                return torch.zeros(num_elements, device=self.device, dtype=torch.float32)

    def acquire_sparse(self, nnz: int, shape: Tuple[int, ...]) -> SparseTensor:
        """
        从池中分配稀疏张量。

        Args:
            nnz: 非零元素数
            shape: 张量形状
        """
        indices = self.acquire(2 * nnz).reshape(2, nnz).long()
        values = self.acquire(nnz).to(torch.complex64)
        return SparseTensor(indices=indices, values=values, shape=shape)

    def acquire_wave(self, shape: Tuple[int, ...]) -> ComplexWaveTensor:
        """
        从池中分配复波张量。

        Args:
            shape: 张量形状
        """
        total = 1
        for s in shape:
            total *= s
        amplitude = self.acquire(total).reshape(shape)
        phase = self.acquire(total).reshape(shape)
        return ComplexWaveTensor(amplitude=amplitude, phase=phase)

    def reset(self):
        """重置池（偏移归零，复用已分配内存）"""
        with self._lock:
            self._offset = 0

    def get_stats(self) -> Dict:
        with self._lock:
            usage_mb = self._offset * 4 / (1024 * 1024)
            peak_mb = self._peak_usage * 4 / (1024 * 1024)
            return {
                'pool_size_mb': self.pool_size / (1024 * 1024),
                'current_usage_mb': usage_mb,
                'peak_usage_mb': peak_mb,
                'utilization': self._offset / max(1, self._base_tensor.shape[0]),
                'total_allocations': self._total_allocations,
                'total_frees': self._total_frees,
                'slab_stats': self.slab.get_stats(),
            }