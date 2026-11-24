"""
PCU 加速模块 — 基于硬件PCU原语的批量并行执行

PCU = 4 CU + 64KB eMRAM + NoC 5-port (硬件不变恒量)
QIS: 18条波场指令 (WCONV/WATT/WPOOL/WMIX/MRT/...)
"""

from wave_domain.pcu.pcu_executor import (
    QISOp,
    PCUEmulator,
    PCUBatchExecutor,
    WaveInstruction,
    QISInstructionSet,
)
from wave_domain.pcu.shared_batch_nn import (
    SharedBatchNN,
    AgentState,
)
from wave_domain.pcu.sparse_memory import (
    SparseTensor,
    PagedMemory,
    MemoryPage,
    SparseMemoryPool,
    SlabAllocator,
)
from wave_domain.pcu.distributed_cluster import (
    PCUNode,
    PCUNodeConfig,
    NodeStats,
    DistributedCluster,
    LoadBalancer,
    ClusterSync,
    MessageTag,
    run_parallel_cluster,
)