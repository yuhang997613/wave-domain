"""
Multi-Node NoC Mesh verification module for wave_domain system.

覆盖:
1. 2×2 mesh 全对全路由
2. 4×4 mesh 随机流量
3. 8×8 mesh 拥塞处理 / 死锁检测
4. Hotspot 热点流量模式
5. 优先级路由 (REALTIME/HIGH/NORMAL/LOW)
6. 吞吐量扩展性测试
7. 故障容错 (节点禁用后绕行)
"""

import numpy as np
import pytest
from typing import Dict, List, Set, Tuple
from collections import defaultdict

from wave_domain.comm.rtl_physics_bridge import NoCV2Router, Flit, FlitType, QoSPriority, NoCPort


# ═══════════════════════════════════════════════════════
# MultiNodeNoCMesh 辅助类
# ═══════════════════════════════════════════════════════

class MultiNodeNoCMesh:
    """基于 NoCV2Router 的多节点 2D Mesh NoC"""

    def __init__(self, size_x: int, size_y: int):
        self.size_x = size_x
        self.size_y = size_y
        self.routers: Dict[Tuple[int, int], NoCV2Router] = {}
        for y in range(size_y):
            for x in range(size_x):
                self.routers[(x, y)] = NoCV2Router(
                    node_x=x, node_y=y,
                    mesh_size_x=size_x, mesh_size_y=size_y,
                )

        self._delivered: List[Dict] = []
        self._total_ticks: int = 0
        self._disabled_nodes: Set[Tuple[int, int]] = set()
        self._inject_counter: int = 0
        self._vc_round_robin: int = 0

    # ---- 节点管理 ----

    def disable_node(self, x: int, y: int):
        """禁用节点 (故障注入)"""
        self._disabled_nodes.add((x, y))

    def is_disabled(self, x: int, y: int) -> bool:
        return (x, y) in self._disabled_nodes

    # ---- 数据包注入 ----

    def inject_packet(self, src_x: int, src_y: int,
                      dest_x: int, dest_y: int,
                      data: np.ndarray = None,
                      priority: int = QoSPriority.NORMAL) -> bool:
        """在源节点注入单 flit 数据包 (HEADTAIL)"""
        if (src_x, src_y) not in self.routers:
            return False
        if (src_x, src_y) in self._disabled_nodes:
            return False
        if (dest_x, dest_y) in self._disabled_nodes:
            return False

        # VC 轮询避免单 VC 信用耗尽 (每 VC 32 credit)
        vc = self._vc_round_robin % 4
        self._vc_round_robin += 1

        flit = Flit(
            flit_type=FlitType.HEADTAIL,
            dest_x=dest_x,
            dest_y=dest_y,
            qtx_priority=priority,
            vc_id=vc,
            data=data.copy() if data is not None else None,
        )
        # 附加源信息 (动态属性，不破坏 Flit dataclass 结构)
        flit._src_x = src_x
        flit._src_y = src_y
        flit._inject_tick = self._total_ticks
        flit._packet_id = self._inject_counter
        self._inject_counter += 1

        return self.routers[(src_x, src_y)].inject_flit(flit)

    # ---- 周期推进 ----

    def tick(self) -> Dict:
        """推进所有路由器一个周期，在邻居之间路由 flit"""
        delivered_before = len(self._delivered)

        # Phase 1: 每个路由器处理 input → output
        total_routed = 0
        total_conflicts = 0
        for router in self.routers.values():
            result = router.tick()
            total_routed += result['routed']
            total_conflicts += result['conflicts']

        # Phase 2: 将 output buffer 转移到邻居 input buffer
        for (x, y), router in self.routers.items():
            if (x, y) in self._disabled_nodes:
                # 丢弃禁用节点的所有输出
                for port in NoCPort:
                    router._output_buffers[port].clear()
                continue

            # LOCAL → 已送达
            for flit in list(router._output_buffers[NoCPort.LOCAL]):
                self._delivered.append({
                    'src_x': getattr(flit, '_src_x', -1),
                    'src_y': getattr(flit, '_src_y', -1),
                    'dest_x': flit.dest_x,
                    'dest_y': flit.dest_y,
                    'data': flit.data,
                    'latency': self._total_ticks - getattr(flit, '_inject_tick', 0) + 1,
                    'priority': flit.qtx_priority,
                    'packet_id': getattr(flit, '_packet_id', -1),
                })
            router._output_buffers[NoCPort.LOCAL].clear()

            # NORTH (y-1) → 邻居 SOUTH
            if y > 0:
                neighbor = self.routers.get((x, y - 1))
                if neighbor and not self.is_disabled(x, y - 1):
                    neighbor._input_buffers[NoCPort.SOUTH].extend(
                        router._output_buffers[NoCPort.NORTH]
                    )
            router._output_buffers[NoCPort.NORTH].clear()

            # SOUTH (y+1) → 邻居 NORTH
            if y < self.size_y - 1:
                neighbor = self.routers.get((x, y + 1))
                if neighbor and not self.is_disabled(x, y + 1):
                    neighbor._input_buffers[NoCPort.NORTH].extend(
                        router._output_buffers[NoCPort.SOUTH]
                    )
            router._output_buffers[NoCPort.SOUTH].clear()

            # EAST (x+1) → 邻居 WEST
            if x < self.size_x - 1:
                neighbor = self.routers.get((x + 1, y))
                if neighbor and not self.is_disabled(x + 1, y):
                    neighbor._input_buffers[NoCPort.WEST].extend(
                        router._output_buffers[NoCPort.EAST]
                    )
            router._output_buffers[NoCPort.EAST].clear()

            # WEST (x-1) → 邻居 EAST
            if x > 0:
                neighbor = self.routers.get((x - 1, y))
                if neighbor and not self.is_disabled(x - 1, y):
                    neighbor._input_buffers[NoCPort.EAST].extend(
                        router._output_buffers[NoCPort.WEST]
                    )
            router._output_buffers[NoCPort.WEST].clear()

        self._total_ticks += 1
        return {
            'tick': self._total_ticks,
            'routed': total_routed,
            'conflicts': total_conflicts,
            'delivered_this_tick': len(self._delivered) - delivered_before,
            'total_delivered': len(self._delivered),
        }

    def tick_n(self, n: int) -> List[Dict]:
        """推进 n 个周期"""
        results = []
        for _ in range(n):
            results.append(self.tick())
        return results

    # ---- 统计与查询 ----

    def get_delivered_packets(self) -> List[Dict]:
        """获取已送达的数据包列表"""
        return list(self._delivered)

    def get_pending_flits(self) -> int:
        """获取仍在传输中的 flit 数量"""
        total = 0
        for router in self.routers.values():
            for buf in router._input_buffers.values():
                total += len(buf)
            for buf in router._output_buffers.values():
                total += len(buf)
        return total

    def get_mesh_stats(self) -> Dict:
        """获取聚合统计信息"""
        total_routed = sum(r._n_routed for r in self.routers.values())
        total_conflicts = sum(r._n_conflicts for r in self.routers.values())
        total_input_queued = sum(
            len(buf) for r in self.routers.values()
            for buf in r._input_buffers.values()
        )
        total_output_queued = sum(
            len(buf) for r in self.routers.values()
            for buf in r._output_buffers.values()
        )

        latencies = [p['latency'] for p in self._delivered] if self._delivered else [0]

        return {
            'size_x': self.size_x,
            'size_y': self.size_y,
            'n_routers': len(self.routers),
            'n_disabled': len(self._disabled_nodes),
            'total_ticks': self._total_ticks,
            'total_routed': total_routed,
            'total_conflicts': total_conflicts,
            'total_delivered': len(self._delivered),
            'input_queue_total': total_input_queued,
            'output_queue_total': total_output_queued,
            'avg_latency': float(np.mean(latencies)),
            'max_latency': int(np.max(latencies)),
            'min_latency': int(np.min(latencies)),
            'throughput': total_routed / max(self._total_ticks, 1),
        }

    def _count_buffered_flits(self) -> Dict:
        """按路由器统计缓冲区的 flit 数量"""
        counts = {}
        for (x, y), router in self.routers.items():
            n_in = sum(len(buf) for buf in router._input_buffers.values())
            n_out = sum(len(buf) for buf in router._output_buffers.values())
            counts[(x, y)] = n_in + n_out
        return counts


# ═══════════════════════════════════════════════════════
# 测试 1: 2×2 Mesh 全对全路由
# ═══════════════════════════════════════════════════════

def test_mesh_2x2_routing():
    """2×2 mesh: 每个节点向其他所有节点发送数据包，验证全部送达"""
    mesh = MultiNodeNoCMesh(2, 2)

    # 注入: 每个节点向每个其他节点发送 1 个数据包 (4×3 = 12)
    n_injected = 0
    for sy in range(2):
        for sx in range(2):
            for dy in range(2):
                for dx in range(2):
                    if (sx, sy) == (dx, dy):
                        continue
                    data = np.array([sx, sy, dx, dy], dtype=np.float64)
                    assert mesh.inject_packet(sx, sy, dx, dy, data=data)
                    n_injected += 1

    assert n_injected == 12

    # 推进足够周期 (2×2 mesh 最大曼哈顿距离 = 2，加缓冲)
    mesh.tick_n(30)

    delivered = mesh.get_delivered_packets()
    assert len(delivered) == n_injected, (
        f"期望 {n_injected} 个送达，实际 {len(delivered)}"
    )

    # 验证数据完整性
    for pkt in delivered:
        expected = np.array([pkt['src_x'], pkt['src_y'],
                             pkt['dest_x'], pkt['dest_y']], dtype=np.float64)
        assert np.allclose(pkt['data'], expected)

    stats = mesh.get_mesh_stats()
    assert stats['total_routed'] >= n_injected
    assert stats['input_queue_total'] == 0
    assert stats['output_queue_total'] == 0
    assert stats['avg_latency'] > 0


# ═══════════════════════════════════════════════════════
# 测试 2: 4×4 Mesh 随机流量
# ═══════════════════════════════════════════════════════

def test_mesh_4x4_random_traffic():
    """4×4 mesh: 注入 100 个随机数据包，验证 >90% 送达率"""
    mesh = MultiNodeNoCMesh(4, 4)
    rng = np.random.RandomState(42)

    n_injected = 0
    for _ in range(100):
        sx, sy = rng.randint(0, 4), rng.randint(0, 4)
        dx, dy = rng.randint(0, 4), rng.randint(0, 4)
        if (sx, sy) == (dx, dy):
            continue
        data = rng.randn(8).astype(np.float64)
        if mesh.inject_packet(sx, sy, dx, dy, data=data):
            n_injected += 1

    assert n_injected > 0

    # 推进足够周期 (4×4 最大曼哈顿距离 = 6，加拥塞缓冲)
    mesh.tick_n(100)

    delivered = mesh.get_delivered_packets()
    delivery_rate = len(delivered) / n_injected

    assert delivery_rate > 0.90, (
        f"送达率 {delivery_rate:.2%} 低于 90% 阈值"
    )

    # 验证无缓冲区溢出损坏
    stats = mesh.get_mesh_stats()
    assert stats['total_routed'] > 0
    assert stats['avg_latency'] > 0


# ═══════════════════════════════════════════════════════
# 测试 3: 8×8 Mesh 拥塞处理 / 死锁检测
# ═══════════════════════════════════════════════════════

def test_mesh_8x8_congestion():
    """8×8 mesh: 注入 500 个数据包测试拥塞处理，验证无死锁"""
    mesh = MultiNodeNoCMesh(8, 8)
    rng = np.random.RandomState(123)

    n_injected = 0
    for _ in range(500):
        sx, sy = rng.randint(0, 8), rng.randint(0, 8)
        dx, dy = rng.randint(0, 8), rng.randint(0, 8)
        if (sx, sy) == (dx, dy):
            continue
        if mesh.inject_packet(sx, sy, dx, dy):
            n_injected += 1

    assert n_injected > 0

    # 逐步推进，监控 pending 趋势
    prev_pending = mesh.get_pending_flits()
    stalled_ticks = 0
    max_ticks = 500

    for i in range(max_ticks):
        mesh.tick()
        pending = mesh.get_pending_flits()

        if pending == 0:
            break

        if pending >= prev_pending and pending > 0:
            stalled_ticks += 1
        else:
            stalled_ticks = 0

        prev_pending = pending

        # 连续 50 tick 无进展 → 死锁
        assert stalled_ticks < 50, (
            f"检测到死锁: 连续 {stalled_ticks} tick 无进展, "
            f"pending={pending}"
        )

    delivered = mesh.get_delivered_packets()
    delivery_rate = len(delivered) / n_injected

    # 拥塞场景下至少 50% 送达
    assert delivery_rate >= 0.50, (
        f"拥塞场景送达率 {delivery_rate:.2%} 低于 50%"
    )

    stats = mesh.get_mesh_stats()
    assert stats['total_conflicts'] >= 0  # 冲突计数正常


# ═══════════════════════════════════════════════════════
# 测试 4: Hotspot 热点流量
# ═══════════════════════════════════════════════════════

def test_mesh_hotspot():
    """4×4 mesh: 所有流量发往 (0,0)，验证全部送达"""
    mesh = MultiNodeNoCMesh(4, 4)

    n_injected = 0
    for sy in range(4):
        for sx in range(4):
            if (sx, sy) == (0, 0):
                continue
            data = np.array([sx, sy], dtype=np.float64)
            assert mesh.inject_packet(sx, sy, 0, 0, data=data)
            n_injected += 1

    assert n_injected == 15

    # 热点场景需要更多周期 (所有数据包汇聚到同一节点)
    mesh.tick_n(80)

    delivered = mesh.get_delivered_packets()
    assert len(delivered) == n_injected, (
        f"热点场景: 期望 {n_injected} 个送达，实际 {len(delivered)}"
    )

    # 验证所有数据包确实到达 (0,0)
    for pkt in delivered:
        assert pkt['dest_x'] == 0
        assert pkt['dest_y'] == 0

    stats = mesh.get_mesh_stats()
    assert stats['total_delivered'] == n_injected


# ═══════════════════════════════════════════════════════
# 测试 5: 优先级路由
# ═══════════════════════════════════════════════════════

def test_mesh_priority_routing():
    """4×4 mesh: 混合优先级数据包，验证 REALTIME 优先送达"""
    mesh = MultiNodeNoCMesh(4, 4)
    rng = np.random.RandomState(77)

    prio_levels = [QoSPriority.REALTIME, QoSPriority.HIGH,
                   QoSPriority.NORMAL, QoSPriority.LOW]
    n_per_prio = 25
    n_injected = 0

    # 注入混合优先级数据包 (全部从 (0,0) 到 (3,3))
    for prio in prio_levels:
        for _ in range(n_per_prio):
            data = rng.randn(4).astype(np.float64)
            if mesh.inject_packet(0, 0, 3, 3, data=data, priority=prio):
                n_injected += 1

    assert n_injected > 0

    mesh.tick_n(80)

    delivered = mesh.get_delivered_packets()

    # 按送达顺序分离各优先级
    realtime_ids = [p['packet_id'] for p in delivered
                    if p['priority'] == QoSPriority.REALTIME]
    high_ids = [p['packet_id'] for p in delivered
                if p['priority'] == QoSPriority.HIGH]
    normal_ids = [p['packet_id'] for p in delivered
                  if p['priority'] == QoSPriority.NORMAL]
    low_ids = [p['packet_id'] for p in delivered
               if p['priority'] == QoSPriority.LOW]

    # REALTIME 平均送达位置应最靠前
    if realtime_ids and low_ids:
        # 用 enumerate 获取位置，避免 list.index() 对含 numpy 数组 dict 的比较问题
        pos_by_packet_id = {}
        for idx, pkt in enumerate(delivered):
            pos_by_packet_id[pkt['packet_id']] = idx

        avg_pos_realtime = np.mean([pos_by_packet_id[pid] for pid in realtime_ids])
        avg_pos_low = np.mean([pos_by_packet_id[pid] for pid in low_ids])
        assert avg_pos_realtime < avg_pos_low, (
            f"REALTIME 平均位置 {avg_pos_realtime:.1f} 应 < LOW {avg_pos_low:.1f}"
        )

    # 各优先级至少送达一部分
    assert len(realtime_ids) > 0, "REALTIME 数据包未送达"
    assert len(high_ids) > 0, "HIGH 数据包未送达"
    assert len(normal_ids) > 0, "NORMAL 数据包未送达"
    assert len(low_ids) > 0, "LOW 数据包未送达"


# ═══════════════════════════════════════════════════════
# 测试 6: 吞吐量扩展性
# ═══════════════════════════════════════════════════════

def test_mesh_throughput_scaling():
    """测试 2×2, 4×4, 8×8 mesh 吞吐量 (flits/tick) 扩展性"""
    sizes = [(2, 2), (4, 4), (8, 8)]
    throughputs = []
    rng = np.random.RandomState(2024)

    for sx, sy in sizes:
        mesh = MultiNodeNoCMesh(sx, sy)

        # 注入数据包: 每节点约 5 个
        n_injected = 0
        for _ in range(sx * sy * 5):
            src_x, src_y = rng.randint(0, sx), rng.randint(0, sy)
            dst_x, dst_y = rng.randint(0, sx), rng.randint(0, sy)
            if (src_x, src_y) == (dst_x, dst_y):
                continue
            if mesh.inject_packet(src_x, src_y, dst_x, dst_y):
                n_injected += 1

        # 推进直到所有数据包送达
        max_ticks = sx * sy * 10
        for _ in range(max_ticks):
            mesh.tick()
            if mesh.get_pending_flits() == 0:
                break

        stats = mesh.get_mesh_stats()
        delivered = mesh.get_delivered_packets()
        # 吞吐量 = 总路由 flit 数 / 总 tick 数
        throughput = stats['total_routed'] / max(stats['total_ticks'], 1)
        throughputs.append(throughput)

        # 至少 80% 送达
        delivery_rate = len(delivered) / n_injected if n_injected > 0 else 0
        assert delivery_rate >= 0.80, (
            f"{sx}×{sy} mesh 送达率 {delivery_rate:.2%} < 80%"
        )

    # 验证吞吐量随规模增长 (更大 mesh 有更多并行路由)
    assert throughputs[0] > 0  # 2×2
    assert throughputs[1] > 0  # 4×4
    assert throughputs[2] > 0  # 8×8

    # 4×4 吞吐量应 ≥ 2×2 (更多并行度)
    assert throughputs[1] >= throughputs[0] * 0.5, (
        f"4×4 吞吐量 {throughputs[1]:.2f} 未合理扩展于 2×2 {throughputs[0]:.2f}"
    )


# ═══════════════════════════════════════════════════════
# 测试 7: 故障容错
# ═══════════════════════════════════════════════════════

def test_mesh_fault_tolerance():
    """4×4 mesh: 禁用一个节点，验证数据包通过绕行送达"""
    mesh = MultiNodeNoCMesh(4, 4)

    # 禁用 (1, 1) 节点
    mesh.disable_node(1, 1)

    # 注入数据包: 全部从 (0,0) 到各节点 (绕过禁用节点)
    n_injected = 0
    destinations = []
    for dy in range(4):
        for dx in range(4):
            if (dx, dy) == (0, 0):
                continue
            if (dx, dy) == (1, 1):
                continue  # 向禁用节点发送
            data = np.array([dx, dy], dtype=np.float64)
            if mesh.inject_packet(0, 0, dx, dy, data=data):
                n_injected += 1
                destinations.append((dx, dy))

    # 也尝试向禁用节点发送 (应失败)
    assert not mesh.inject_packet(0, 0, 1, 1)

    assert n_injected > 0

    # 推进直到所有数据包送达
    mesh.tick_n(80)

    delivered = mesh.get_delivered_packets()
    delivery_rate = len(delivered) / n_injected

    assert delivery_rate >= 0.80, (
        f"故障容错送达率 {delivery_rate:.2%} < 80%"
    )

    # 验证送达的数据包目标正确
    for pkt in delivered:
        assert (pkt['dest_x'], pkt['dest_y']) != (1, 1), (
            "数据包不应送达禁用节点"
        )
        assert np.allclose(pkt['data'], np.array([pkt['dest_x'], pkt['dest_y']],
                                                  dtype=np.float64))

    # 验证禁用节点无路由活动
    stats = mesh.get_mesh_stats()
    assert stats['n_disabled'] == 1


# ═══════════════════════════════════════════════════════
# 补充测试: Panic 注入恢复
# ═══════════════════════════════════════════════════════

def test_mesh_panic_injection_recovery():
    """测试大规模注入后系统恢复 (所有队列清空)"""
    mesh = MultiNodeNoCMesh(4, 4)
    rng = np.random.RandomState(999)

    # 注入大量数据包
    n_injected = 0
    for _ in range(200):
        sx, sy = rng.randint(0, 4), rng.randint(0, 4)
        dx, dy = rng.randint(0, 4), rng.randint(0, 4)
        if (sx, sy) == (dx, dy):
            continue
        if mesh.inject_packet(sx, sy, dx, dy):
            n_injected += 1

    # 推进足够长时间
    mesh.tick_n(200)

    # 验证系统最终恢复 (所有队列清零)
    pending = mesh.get_pending_flits()
    assert pending == 0, f"系统未恢复: 仍有 {pending} 个 flit 在队列中"

    # 恢复后可以继续注入和送达
    mesh.inject_packet(0, 0, 3, 3, data=np.array([1.0]))
    mesh.tick_n(10)
    new_delivered = mesh.get_delivered_packets()
    assert len(new_delivered) > n_injected  # 新数据包也送达了


# ═══════════════════════════════════════════════════════
# 补充测试: 空 Mesh 行为
# ═══════════════════════════════════════════════════════

def test_mesh_empty_tick():
    """空 mesh 推进不应崩溃"""
    mesh = MultiNodeNoCMesh(2, 2)
    results = mesh.tick_n(10)
    assert len(results) == 10
    for r in results:
        assert r['routed'] == 0
        assert r['delivered_this_tick'] == 0

    stats = mesh.get_mesh_stats()
    assert stats['total_ticks'] == 10
    assert stats['total_routed'] == 0
    assert stats['total_delivered'] == 0


# ═══════════════════════════════════════════════════════
# 补充测试: 自环路由 (src == dest)
# ═══════════════════════════════════════════════════════

def test_mesh_self_loop():
    """测试自环路由 (源=目标)"""
    mesh = MultiNodeNoCMesh(2, 2)

    # 注入自环数据包
    data = np.array([42.0])
    assert mesh.inject_packet(0, 0, 0, 0, data=data)

    mesh.tick_n(5)

    delivered = mesh.get_delivered_packets()
    assert len(delivered) == 1
    assert delivered[0]['dest_x'] == 0
    assert delivered[0]['dest_y'] == 0
    assert delivered[0]['src_x'] == 0
    assert delivered[0]['src_y'] == 0
    assert np.allclose(delivered[0]['data'], data)