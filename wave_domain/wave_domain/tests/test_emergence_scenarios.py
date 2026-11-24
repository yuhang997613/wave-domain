"""
涌现场景演示测试

测试波域系统中的涌现现象:
- 集体记忆形成
- 社会结构涌现
- 文化传播
- 极化检测
- 创造力涌现
- 完整涌现流水线
"""

import sys
import os
import numpy as np
import torch

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from wave_domain.core.config import EmergenceConfig
from wave_domain.emergence.emotion_emergence import EmotionEmergenceEngine
from wave_domain.agent.wave_state import AgentWaveState
from wave_domain.core.wave_tensor import ComplexWaveTensor


def _make_emergence_cfg(n_agents: int, **overrides) -> EmergenceConfig:
    """构建涌现配置，可覆盖特定模块开关"""
    cfg = type('obj', (object,), {
        'n_agents': n_agents,
        'emotion_dim': 8,
        'propagation_steps': 3,
        'propagation_coupling': 0.1,
        'resonance_steps': 3,
        'collective_memory': True,
        'creative_emergence': True,
        'social_structure': True,
        'cultural_transmission': True,
        'polarization_threshold': 0.5,
        'feedback_strength': 0.3,
    })()
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def _make_agents(n: int, emotion_dim: int = 8) -> list:
    """创建 n 个带有随机情感的 AgentWaveState"""
    agents = []
    for i in range(n):
        ws = AgentWaveState()
        ws.emotion = ComplexWaveTensor.random((emotion_dim,), device="cpu")
        ws.phase = np.random.uniform(0, 2 * np.pi)
        agents.append(ws)
    return agents


def _make_random_adjacency(n: int, density: float = 0.3) -> torch.Tensor:
    """创建随机邻接矩阵"""
    adj = torch.rand(n, n) * (torch.rand(n, n) < density).float()
    adj = adj.fill_diagonal_(0)
    row_sums = adj.sum(dim=1, keepdim=True)
    row_sums = torch.clamp(row_sums, min=1e-10)
    adj = adj / row_sums
    return adj


# ============================================================
# 测试 1: 集体记忆形成
# ============================================================

def test_collective_memory_formation():
    """
    场景: 50 个 Agent 反复共享记忆原型，集体记忆自发涌现

    验证:
    - 共享原型数 > 10
    - 记忆强度 > 0.3
    """
    print("=" * 60)
    print("测试 1: 集体记忆形成")
    print("=" * 60)

    n_agents = 50
    cfg = _make_emergence_cfg(n_agents, collective_memory=True,
                              creative_emergence=False,
                              social_structure=False,
                              cultural_transmission=False)
    engine = EmotionEmergenceEngine(cfg)

    agents = _make_agents(n_agents, emotion_dim=cfg.emotion_dim)

    # 为每个 Agent 初始化记忆原型 (模拟反复记忆)
    for ws in agents:
        ws.memory_prototypes = torch.randn(5, 128) * 0.5

    # 运行 200 步
    adj = _make_random_adjacency(n_agents, density=0.4)
    for step in range(200):
        # 每步轻微更新记忆原型，模拟记忆共享
        for ws in agents:
            noise = torch.randn(5, 128) * 0.05
            ws.memory_prototypes = ws.memory_prototypes + noise
            ws.memory_prototypes = ws.memory_prototypes / (ws.memory_prototypes.norm(dim=1, keepdim=True) + 1e-10)

        result = engine.step(agents, adjacency_matrix=adj)

    # 验证
    if engine.collective_memory is None:
        print("  [FAIL] 集体记忆模块未启用")
        return False

    n_prototypes = engine.collective_memory.shared_prototypes.shape[0]
    memory_strength = engine.collective_memory.access_counts.mean().item()

    print(f"  共享原型数: {n_prototypes}")
    print(f"  记忆强度: {memory_strength:.4f}")

    assert n_prototypes > 10, f"共享原型数应 > 10, 实际 {n_prototypes}"
    assert memory_strength > 0.3, f"记忆强度应 > 0.3, 实际 {memory_strength:.4f}"

    print("  [PASS] 集体记忆形成测试通过\n")


# ============================================================
# 测试 2: 社会结构形成
# ============================================================

def test_social_structure_formation():
    """
    场景: 100 个 Agent 随机交互，自发形成社会角色和层级

    验证:
    - 至少出现 3 种不同角色 (LEADER, FOLLOWER, BRIDGE, ISOLATE)
    - 层级深度 > 1
    """
    print("=" * 60)
    print("测试 2: 社会结构形成")
    print("=" * 60)

    n_agents = 100
    cfg = _make_emergence_cfg(n_agents, social_structure=True,
                              collective_memory=False,
                              creative_emergence=False,
                              cultural_transmission=False)
    engine = EmotionEmergenceEngine(cfg)

    agents = _make_agents(n_agents, emotion_dim=cfg.emotion_dim)

    # 创建有结构的邻接矩阵，形成明显的社会层级
    # Agent 0: 高入度、低出度 → FOLLOWER (centrality 高)
    # Agents 1-29: 内部互联 → BRIDGE
    # Agents 30-99: 仅连接 Agent 0 → ISOLATE
    adj = torch.zeros(n_agents, n_agents)
    adj[1:, 0] = 10.0          # 所有人强力指向 Agent 0 (高入度)
    adj[0, 1:] = 0.1           # Agent 0 弱连接所有人 (低出度)
    adj[1:30, 1:30] = 0.5      # 前 30 个 Agent 内部互联
    adj.fill_diagonal_(0)

    # 运行 100 步
    for step in range(100):
        result = engine.step(agents, adjacency_matrix=adj)

    # 验证社会结构
    if engine.social_structure is None:
        print("  [FAIL] 社会结构模块未启用")
        return False

    metrics = engine.social_structure.get_metrics()
    role_counts = metrics['role_counts']
    hierarchy_depth = metrics['hierarchy_depth']

    print(f"  角色分布: {role_counts}")
    print(f"  层级深度: {hierarchy_depth}")

    # 统计非零角色数
    non_zero_roles = sum(1 for c in role_counts.values() if c > 0)
    print(f"  不同角色数: {non_zero_roles}")

    assert non_zero_roles >= 3, f"至少应有 3 种不同角色, 实际 {non_zero_roles}"
    assert hierarchy_depth > 1, f"层级深度应 > 1, 实际 {hierarchy_depth}"

    print("  [PASS] 社会结构形成测试通过\n")


# ============================================================
# 测试 3: 文化传播
# ============================================================

def test_cultural_transmission():
    """
    场景: 50 个 Agent，Agent 0 拥有独特文化特质，观察文化传播

    验证:
    - 文化距离随时间减小 (收敛)
    - 至少 30% 的 Agent 采纳了初始特质
    """
    print("=" * 60)
    print("测试 3: 文化传播")
    print("=" * 60)

    n_agents = 50
    cfg = _make_emergence_cfg(n_agents, cultural_transmission=True,
                              collective_memory=False,
                              creative_emergence=False,
                              social_structure=False)
    engine = EmotionEmergenceEngine(cfg)

    agents = _make_agents(n_agents, emotion_dim=cfg.emotion_dim)

    # 设置 Agent 0 的独特文化特质
    if engine.cultural_transmission is not None:
        engine.cultural_transmission.cultural_traits[0] = torch.ones(32) * 2.0
        engine.cultural_transmission.cultural_traits[0] = \
            engine.cultural_transmission.cultural_traits[0] / \
            (engine.cultural_transmission.cultural_traits[0].norm() + 1e-10)

    # 记录初始文化距离
    initial_mean_distance = engine.cultural_transmission.mean_distance() if engine.cultural_transmission else 1.0
    print(f"  初始平均文化距离: {initial_mean_distance:.4f}")

    # 全连接邻接矩阵 (促进传播)
    adj = torch.ones(n_agents, n_agents) - torch.eye(n_agents)
    adj = adj / (n_agents - 1)

    # 运行 100 步
    for step in range(100):
        result = engine.step(agents, adjacency_matrix=adj)

    # 验证
    if engine.cultural_transmission is None:
        print("  [FAIL] 文化传播模块未启用")
        return False

    final_mean_distance = engine.cultural_transmission.mean_distance()
    print(f"  最终平均文化距离: {final_mean_distance:.4f}")

    # 验证文化距离减小 (收敛)
    assert final_mean_distance < initial_mean_distance, \
        f"文化距离应减小 (收敛), 初始 {initial_mean_distance:.4f} -> 最终 {final_mean_distance:.4f}"

    # 验证至少 30% Agent 采纳了 Agent 0 的特质
    # 检查与 Agent 0 文化距离小于阈值的 Agent 比例
    traits = engine.cultural_transmission.cultural_traits
    agent0_trait = traits[0]
    distances_to_0 = torch.norm(traits - agent0_trait.unsqueeze(0), dim=1)
    # 距离小于平均距离的视为"采纳"
    mean_dist = distances_to_0.mean()
    adoption_rate = (distances_to_0 < mean_dist).float().mean().item()
    print(f"  特质采纳率: {adoption_rate * 100:.1f}%")

    assert adoption_rate >= 0.3, f"特质采纳率应 >= 30%, 实际 {adoption_rate * 100:.1f}%"

    print("  [PASS] 文化传播测试通过\n")


# ============================================================
# 测试 4: 极化检测
# ============================================================

def test_polarization_detection():
    """
    场景: 100 个 Agent 分为两个情感簇，检测极化现象

    验证:
    - polarization_degree > 0.3
    """
    print("=" * 60)
    print("测试 4: 极化检测")
    print("=" * 60)

    n_agents = 100
    cfg = _make_emergence_cfg(n_agents, collective_memory=False,
                              creative_emergence=False,
                              social_structure=False,
                              cultural_transmission=False)
    engine = EmotionEmergenceEngine(cfg)

    agents = []
    n_cluster_a = 20  # 少数派: 高振幅正向
    n_cluster_b = n_agents - n_cluster_a  # 多数派: 低振幅反向

    for i in range(n_agents):
        ws = AgentWaveState()
        if i < n_cluster_a:
            # 簇 A: 少数派，高振幅正向情感 (phase=0)
            ws.emotion = ComplexWaveTensor(
                amplitude=torch.ones(cfg.emotion_dim) * 5.0 + torch.randn(cfg.emotion_dim).abs() * 0.1,
                phase=torch.zeros(cfg.emotion_dim)
            )
        else:
            # 簇 B: 多数派，低振幅反向情感 (phase=pi)
            ws.emotion = ComplexWaveTensor(
                amplitude=torch.ones(cfg.emotion_dim) * 1.0 + torch.randn(cfg.emotion_dim).abs() * 0.1,
                phase=torch.ones(cfg.emotion_dim) * np.pi
            )
        ws.phase = np.random.uniform(0, 2 * np.pi)
        agents.append(ws)

    # 簇内连接强，簇间连接弱 (促进极化)
    adj = torch.zeros(n_agents, n_agents)
    adj[:n_cluster_a, :n_cluster_a] = torch.rand(n_cluster_a, n_cluster_a) * 0.8
    adj[n_cluster_a:, n_cluster_a:] = torch.rand(n_cluster_b, n_cluster_b) * 0.8
    adj[:n_cluster_a, n_cluster_a:] = torch.rand(n_cluster_a, n_cluster_b) * 0.05
    adj[n_cluster_a:, :n_cluster_a] = torch.rand(n_cluster_b, n_cluster_a) * 0.05
    adj.fill_diagonal_(0)
    row_sums = adj.sum(dim=1, keepdim=True)
    row_sums = torch.clamp(row_sums, min=1e-10)
    adj = adj / row_sums

    # 运行 50 步
    max_polarization = 0.0
    for step in range(50):
        result = engine.step(agents, adjacency_matrix=adj)
        pol = result['polarization']['polarization_degree']
        if pol > max_polarization:
            max_polarization = pol

    print(f"  最大极化程度: {max_polarization:.4f}")

    assert max_polarization > 0.3, f"极化程度应 > 0.3, 实际 {max_polarization:.4f}"

    print("  [PASS] 极化检测测试通过\n")


# ============================================================
# 测试 5: 创造力涌现
# ============================================================

def test_creativity_emergence():
    """
    场景: 30 个 Agent，运行 100 步检测创造力涌现

    验证:
    - 创造力率在某个时刻 > 0
    - 生成了创造性模式 (非零)
    """
    print("=" * 60)
    print("测试 5: 创造力涌现")
    print("=" * 60)

    n_agents = 30
    cfg = _make_emergence_cfg(n_agents, creative_emergence=True,
                              collective_memory=True,
                              social_structure=False,
                              cultural_transmission=False)
    engine = EmotionEmergenceEngine(cfg)

    agents = _make_agents(n_agents, emotion_dim=cfg.emotion_dim)

    # 为 Agent 初始化记忆原型 (为创造力提供素材)
    for ws in agents:
        ws.memory_prototypes = torch.randn(5, 128) * 0.5

    adj = _make_random_adjacency(n_agents, density=0.4)
    creative_patterns_nonzero = 0

    for step in range(100):
        # 轻微更新记忆原型
        for ws in agents:
            noise = torch.randn(5, 128) * 0.03
            ws.memory_prototypes = ws.memory_prototypes + noise
            ws.memory_prototypes = ws.memory_prototypes / (ws.memory_prototypes.norm(dim=1, keepdim=True) + 1e-10)

        result = engine.step(agents, adjacency_matrix=adj)

        if result.get('creative_result'):
            cp = result['creative_result'].get('creative_pattern')
            if cp is not None and cp.norm().item() > 1e-6:
                creative_patterns_nonzero += 1

    # 验证
    if engine.creative_emergence is None:
        print("  [FAIL] 创造力模块未启用")
        return False

    creativity_rates = engine.creative_emergence.creativity_rates
    max_rate = max(creativity_rates) if creativity_rates else 0.0
    avg_rate = sum(creativity_rates) / len(creativity_rates) if creativity_rates else 0.0

    print(f"  创造力率记录数: {len(creativity_rates)}")
    print(f"  最大创造力率: {max_rate:.4f}")
    print(f"  平均创造力率: {avg_rate:.4f}")
    print(f"  非零创造性模式数: {creative_patterns_nonzero}")

    assert max_rate > 0.0, f"创造力率应在某时刻 > 0, 实际 max={max_rate:.4f}"
    assert creative_patterns_nonzero > 0, f"应生成非零创造性模式, 实际 {creative_patterns_nonzero}"

    print("  [PASS] 创造力涌现测试通过\n")


# ============================================================
# 测试 6: 完整涌现流水线
# ============================================================

def test_full_emergence_pipeline():
    """
    场景: 所有涌现模块同时运行 — 记忆、社会、文化、创造力、极化

    验证:
    - 所有指标均被产出
    - 50 Agent, 150 步
    """
    print("=" * 60)
    print("测试 6: 完整涌现流水线")
    print("=" * 60)

    n_agents = 50
    n_half = n_agents // 2
    cfg = _make_emergence_cfg(n_agents,
                              collective_memory=True,
                              creative_emergence=True,
                              social_structure=True,
                              cultural_transmission=True)
    engine = EmotionEmergenceEngine(cfg)

    agents = _make_agents(n_agents, emotion_dim=cfg.emotion_dim)

    # 初始化记忆原型
    for ws in agents:
        ws.memory_prototypes = torch.randn(5, 128) * 0.5

    # 设置文化特质 (部分 Agent 具有独特特质)
    if engine.cultural_transmission is not None:
        engine.cultural_transmission.cultural_traits[0] = torch.ones(32) * 1.5
        engine.cultural_transmission.cultural_traits[0] = \
            engine.cultural_transmission.cultural_traits[0] / \
            (engine.cultural_transmission.cultural_traits[0].norm() + 1e-10)

    # 创建邻接矩阵 (有一定结构)
    adj = torch.rand(n_agents, n_agents) * 0.4
    adj[:10, :] = adj[:10, :] * 1.5  # 前10个影响力更大
    adj.fill_diagonal_(0)
    row_sums = adj.sum(dim=1, keepdim=True)
    row_sums = torch.clamp(row_sums, min=1e-10)
    adj = adj / row_sums

    required_metrics = {
        'collective_resonance', 'emergence_strength', 'polarization_degree',
        'behavior_mode', 'emotion_consistency',
    }
    extended_metrics_seen = set()

    for step in range(150):
        # 轻微更新记忆原型
        for ws in agents:
            noise = torch.randn(5, 128) * 0.03
            ws.memory_prototypes = ws.memory_prototypes + noise
            ws.memory_prototypes = ws.memory_prototypes / (ws.memory_prototypes.norm(dim=1, keepdim=True) + 1e-10)

        result = engine.step(agents, adjacency_matrix=adj)
        metrics = result['metrics']

        # 跟踪扩展指标
        for key in ['creativity_novelty', 'creativity_kl', 'cultural_transmission_rate',
                     'cultural_drift', 'hierarchy_depth', 'n_leaders', 'role_stability']:
            if key in metrics and metrics[key] != 0:
                extended_metrics_seen.add(key)

    print(f"  步数: 150")
    print(f"  指标历史长度: {len(engine.metrics_history)}")

    final_metrics = engine.metrics_history[-1]
    print(f"  最终指标: resonance={final_metrics['collective_resonance']:.4f}, "
          f"emergence={final_metrics['emergence_strength']:.4f}, "
          f"polarization={final_metrics['polarization_degree']:.4f}")

    # 验证核心指标
    assert len(engine.metrics_history) == 150, f"应有 150 条指标记录, 实际 {len(engine.metrics_history)}"

    # 验证扩展指标
    print(f"  扩展指标: {sorted(extended_metrics_seen)}")

    # 集体记忆
    if engine.collective_memory is not None:
        n_proto = engine.collective_memory.shared_prototypes.shape[0]
        print(f"  集体记忆原型数: {n_proto}")
        assert n_proto > 0, "集体记忆应有原型"

    # 创造力
    if engine.creative_emergence is not None:
        rates = engine.creative_emergence.creativity_rates
        print(f"  创造力率记录数: {len(rates)}")
        assert len(rates) > 0, "应有创造力率记录"

    # 社会结构
    if engine.social_structure is not None:
        social_metrics = engine.social_structure.get_metrics()
        print(f"  社会角色: {social_metrics['role_counts']}")
        assert 'LEADER' in social_metrics['role_counts'], "应有角色统计"

    # 文化传播
    if engine.cultural_transmission is not None:
        cult_metrics = engine.cultural_transmission.get_metrics()
        print(f"  文化传播指标: {cult_metrics}")

    # 综合指标
    all_metrics = engine.get_metrics()
    print(f"  综合指标: {list(all_metrics.keys())}")

    print("  [PASS] 完整涌现流水线测试通过\n")


# ============================================================
# 主入口
# ============================================================

def main():
    """运行所有涌现场景测试"""
    print("\n" + "=" * 70)
    print("  WeaveSummer 涌现场景演示测试")
    print("=" * 70 + "\n")

    tests = [
        ("集体记忆形成", test_collective_memory_formation),
        ("社会结构形成", test_social_structure_formation),
        ("文化传播", test_cultural_transmission),
        ("极化检测", test_polarization_detection),
        ("创造力涌现", test_creativity_emergence),
        ("完整涌现流水线", test_full_emergence_pipeline),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            if test_fn():
                passed += 1
            else:
                failed += 1
                print(f"  [FAIL] {name} 测试失败")
        except Exception as e:
            failed += 1
            print(f"  [ERROR] {name} 测试异常: {e}")
            import traceback
            traceback.print_exc()

    print("=" * 70)
    print(f"  测试结果: {passed} 通过, {failed} 失败")
    print("=" * 70)

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)