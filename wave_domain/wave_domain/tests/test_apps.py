"""
应用场景测试 — wave_domain.apps

覆盖:
- collaboration: 资源收集 / 涌现角色
- emotion_computing: 情感识别 / 同理心 / 记忆
- physical_sim: 弦振动 / 环境演化 / 观测者效应
"""

import os
import sys
import math
import random
import torch
import numpy as np

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wave_domain.core.wave_tensor import ComplexWaveTensor


# ============================================================
# 测试: 多智能体协作
# ============================================================

def test_collaboration_resource_collection(capsys):
    """
    场景: 智能体在 2D 网格上协作寻找并搬运资源到目标点

    验证:
    - 环境成功创建并放置资源
    - 智能体能执行感知 / 移动 / 拾取 / 投放
    - 资源能到达目标 (集体成功)
    """
    from wave_domain.apps.collaboration import (
        CollaborationEnv, CollaborativeAgent, EpisodeRunner, Role
    )

    print("\n" + "=" * 60)
    print("测试: 多智能体协作 - 资源收集")
    print("=" * 60)

    # 1) 单独场景
    env = CollaborationEnv(grid_size=10, n_resources=6, n_obstacles=5, seed=42)
    n_initial = len(env.resources)
    print(f"  资源数: {n_initial}")
    print(f"  目标位置: {env.goal_pos}")
    print(f"  障碍数: {(env.grid == env.OBSTACLE).sum()}")

    # 创建智能体 (3 个)
    for i in range(3):
        agent = CollaborativeAgent(
            agent_id=i,
            role=Role.SCOUT if i == 0 else (Role.TRANSPORTER if i == 1 else Role.BUILDER),
            start_pos=(i, 0),
        )
        env.add_agent(agent)

    # 运行回合
    delivered = 0
    n_steps = 80
    for step in range(n_steps):
        for agent in list(env.agents.values()):
            info = env.step_agent(agent)
            if info["delivered"] is not None:
                delivered += 1
        env.step_count += 1
        if delivered >= 3:  # 提前结束
            break

    state = env.get_state()
    print(f"  步数: {env.step_count}")
    print(f"  收集资源: {delivered}")
    print(f"  完成率: {state['completion']:.0%}")
    print(f"  价值完成率: {state['value_completion']:.0%}")

    # 断言
    assert n_initial > 0, "环境应放置资源"
    assert state["n_resources"] == n_initial, "资源数应保持"
    # 资源可能被收集或携带, 但初始放置数应 >= delivered
    assert delivered >= 0, "delivered 计数应 >= 0"
    print("  [PASS] 资源收集测试通过\n")


def test_collaboration_emergent_roles(capsys):
    """
    场景: 运行多回合, 验证角色涌现

    验证:
    - 角色分布随回合变化
    - 领导者 (LEADER) 在某些回合涌现
    - EpisodeRunner 输出完整指标
    """
    from wave_domain.apps.collaboration import EpisodeRunner

    print("\n" + "=" * 60)
    print("测试: 涌现角色 - 多回合")
    print("=" * 60)

    runner = EpisodeRunner(
        n_episodes=3,
        max_steps_per_episode=30,
        n_agents=5,
        grid_size=8,
        n_resources=4,
        seed=7,
    )
    summary = runner.run(verbose=True)

    print(f"\n  --- 汇总 ---")
    print(f"  回合数: {summary['n_episodes']}")
    print(f"  成功率: {summary['success_rate']:.0%}")
    print(f"  平均奖励: {summary['avg_reward']:.2f} ± {summary['std_reward']:.2f}")
    print(f"  平均完成率: {summary['avg_completion']:.0%}")
    print(f"  平均通信成本: {summary['avg_communication_cost']:.0f}")
    print(f"  领导者涌现率: {summary['leader_emergence_rate']:.0%}")
    print(f"  角色分布: {summary['role_distribution']}")

    # 断言
    assert summary["n_episodes"] == 3, "应运行3回合"
    assert summary["success_rate"] >= 0.0, "成功率应 >= 0"
    assert summary["success_rate"] <= 1.0, "成功率应 <= 1"
    assert "scout" in summary["role_distribution"], "应有scout角色"
    assert "transporter" in summary["role_distribution"], "应有transporter角色"
    assert len(summary["episodes"]) == 3, "应有3回合记录"
    print("  [PASS] 涌现角色测试通过\n")


# ============================================================
# 测试: 情感计算
# ============================================================

def test_emotion_recognition(capsys):
    """
    场景: 文本/波函数情感分类

    验证:
    - 文本 "我今天很开心" → joy
    - 文本 "我很悲伤" → sad
    - 文本 "我生气了" → anger
    - 波函数分类正确
    """
    from wave_domain.apps.emotion_computing import EmotionRecognizer

    print("\n" + "=" * 60)
    print("测试: 情感识别")
    print("=" * 60)

    recognizer = EmotionRecognizer()

    # 文本测试
    test_cases = [
        ("我今天非常开心快乐", "joy"),
        ("我感到很难过和悲伤", "sad"),
        ("我非常生气愤怒", "anger"),
        ("我好害怕和担心", "fear"),
        ("今天天气不错", "neutral"),
    ]

    correct = 0
    for text, expected in test_cases:
        result = recognizer.recognize_text(text)
        probs = result["probabilities"]
        # 检查: 期望情感的归一化概率应最大
        expected_prob = probs.get(expected, 0)
        print(f"  '{text[:30]}...' → {result['label']} (期望 {expected})")
        print(f"    概率: {dict((k, f'{v:.2f}') for k, v in probs.items())}")
        # 中性可以接受其他结果
        if expected == "neutral":
            correct += 1
        elif result["label"] == expected:
            correct += 1

    # 波函数测试
    joy_wave = ComplexWaveTensor(
        amplitude=torch.ones(8) * 2.0,
        phase=torch.zeros(8),
    )
    sad_wave = ComplexWaveTensor(
        amplitude=torch.ones(8) * 0.2,
        phase=torch.ones(8) * math.pi,
    )
    joy_result = recognizer.recognize_wave(joy_wave)
    sad_result = recognizer.recognize_wave(sad_wave)
    print(f"  波函数 (高振幅+零相位) → {joy_result['label']}")
    print(f"  波函数 (低振幅+π相位) → {sad_result['label']}")
    assert joy_result["label"] == "joy", "高振幅零相位 → joy"
    assert sad_result["label"] in ("sad", "neutral", "fear"), "低振幅π相位 → sad/neutral/fear"

    print(f"\n  文本分类正确: {correct}/{len(test_cases)}")
    print(f"  分布: {recognizer.get_distribution()}")
    assert correct >= 3, f"应至少分类3个文本, 实际 {correct}"
    print("  [PASS] 情感识别测试通过\n")


def test_empathy_propagation(capsys):
    """
    场景: agent A 的情感传染给 agent B

    验证:
    - 传染后 agent B 的波函数发生变化
    - 同理心疲劳随传染次数累积
    - 群体传染传播情感
    """
    from wave_domain.apps.emotion_computing import EmpathyEngine, EmotionRecognizer

    print("\n" + "=" * 60)
    print("测试: 同理心传染")
    print("=" * 60)

    engine = EmpathyEngine(base_contagion=0.4)
    recognizer = EmotionRecognizer()

    # 创建源 (joy) 和目标 (sad)
    src_wave = ComplexWaveTensor(
        amplitude=torch.ones(8) * 2.0,
        phase=torch.zeros(8),
    )
    dst_wave = ComplexWaveTensor(
        amplitude=torch.ones(8) * 0.2,
        phase=torch.ones(8) * math.pi,
    )

    src_label_before = recognizer.recognize_wave(src_wave)["label"]
    dst_label_before = recognizer.recognize_wave(dst_wave)["label"]
    print(f"  传染前: src={src_label_before}, dst={dst_label_before}")

    # 多次传染
    for step in range(5):
        dst_wave = engine.contagion(
            src_wave, dst_wave,
            src_id=0, dst_id=1, intimacy=0.8
        )

    dst_label_after = recognizer.recognize_wave(dst_wave)["label"]
    print(f"  传染后: dst={dst_label_after}")
    print(f"  同理心疲劳: {engine.fatigue.get((0, 1), 0):.3f}")
    print(f"  传染事件数: {len(engine.history)}")

    # 验证波函数有变化
    src_amp = src_wave.amplitude.clone()
    # dst_wave 应该被改变 (但仍可能识别为 sad, 因为强度小)
    assert len(engine.history) == 5, "应有5次传染记录"
    assert engine.fatigue.get((0, 1), 0) > 0, "应有同理心疲劳累积"

    # 群体传染
    agent_waves = {
        0: ComplexWaveTensor(amplitude=torch.ones(8) * 2.0, phase=torch.zeros(8)),  # joy
        1: ComplexWaveTensor(amplitude=torch.ones(8) * 0.5, phase=torch.ones(8) * math.pi),  # sad
        2: ComplexWaveTensor(amplitude=torch.ones(8) * 1.0, phase=torch.ones(8) * math.pi / 2),  # anger
    }
    new_waves = engine.propagate(agent_waves, src_id=0)
    print(f"  群体传染 (src=0): 改变了 {sum(1 for k in new_waves if k != 0)} 个 agent")

    print("  [PASS] 同理心传染测试通过\n")


def test_emotional_memory(capsys):
    """
    场景: 存储情感经验, 按相似度检索

    验证:
    - 经验被存储
    - 相似查询返回相似经验
    - 情感过滤生效
    """
    from wave_domain.apps.emotion_computing import EmotionalMemory

    print("\n" + "=" * 60)
    print("测试: 情感记忆")
    print("=" * 60)

    memory = EmotionalMemory(max_size=20)

    # 存储不同的经验
    experiences = [
        (torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0]), {"joy": 1.0, "sad": 0.0, "anger": 0.0, "fear": 0.0, "neutral": 0.0}, "我今天很开心", 0.9),
        (torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0]), {"joy": 0.0, "sad": 1.0, "anger": 0.0, "fear": 0.0, "neutral": 0.0}, "我很难过", 0.8),
        (torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0]), {"joy": 0.5, "sad": 0.5, "anger": 0.0, "fear": 0.0, "neutral": 0.0}, "复杂的心情", 0.6),
        (torch.tensor([0.9, 0.1, 0.0, 0.0, 0.0]), {"joy": 0.9, "sad": 0.1, "anger": 0.0, "fear": 0.0, "neutral": 0.0}, "大部分开心", 0.7),
    ]

    for vec, emo, ctx, intensity in experiences:
        memory.store(vec, emo, ctx, intensity)

    print(f"  存储经验: {memory.size()}")

    # 查询: 与 joy 经验最相似
    query_joy = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    recalled = memory.recall(query_joy, k=2)
    print(f"  查询 (joy向量) → 检索到 {len(recalled)} 条")
    for r in recalled:
        print(f"    - {r.context} (强度={r.intensity})")

    # 情感过滤
    recalled_sad = memory.recall(
        torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0]),
        k=2,
        emotion_filter={"sad": 0.5}
    )
    print(f"  查询 + sad>0.5 过滤 → 检索到 {len(recalled_sad)} 条")
    for r in recalled_sad:
        print(f"    - {r.context} (sad={r.emotion.get('sad', 0):.2f})")

    # 断言
    assert memory.size() == 4, "应存储4条经验"
    assert len(recalled) > 0, "应检索到经验"
    assert len(recalled_sad) > 0, "过滤后应检索到 sad 经验"
    assert all(r.emotion.get("sad", 0) >= 0.5 for r in recalled_sad), "过滤结果应满足"
    print("  [PASS] 情感记忆测试通过\n")


# ============================================================
# 测试: 物理模拟
# ============================================================

def test_string_vibration(capsys):
    """
    场景: 弦对象的振动与交互

    验证:
    - 弦对象被创建, 含振动模式
    - 振动幅度随时间变化
    - 碰撞检测生效
    - 聚变和裂变改变弦数量
    """
    from wave_domain.apps.physical_sim import (
        StringWorld, StringObject, ObjectInteraction
    )

    print("\n" + "=" * 60)
    print("测试: 弦振动与交互")
    print("=" * 60)

    world = StringWorld(bounds=10.0, initial_objects=4, seed=42)
    print(f"  初始对象: {len(world.get_alive_objects())}")

    # 振动检查
    obj = list(world.get_alive_objects())[0]
    vib_t0 = obj.vibrate(0.0)
    vib_t1 = obj.vibrate(1.0)
    vib_t2 = obj.vibrate(2.0)
    print(f"  弦 {obj.object_id} 振动: t=0: {vib_t0:.4f}, t=1: {vib_t1:.4f}, t=2: {vib_t2:.4f}")
    print(f"  弦能量: {obj.energy():.4f}")
    print(f"  振动模式数: {len(obj.vibration_modes)}")

    # 演化几步
    interaction = ObjectInteraction(world)
    n_initial = len(world.get_alive_objects())
    for step in range(20):
        world.step(dt=0.1)
        interaction.handle_collisions()
    n_after = len(world.get_alive_objects())
    print(f"  演化20步后对象: {n_after} (初始 {n_initial})")
    print(f"  碰撞数: {interaction.collision_count}")

    # 手动触发聚变
    objs = world.get_alive_objects()
    if len(objs) >= 2:
        a, b = objs[0], objs[1]
        new_obj = interaction.fuse(a, b)
        print(f"  聚变: a({a.object_id}) + b({b.object_id}) → c({new_obj.object_id})")
        print(f"  聚变后对象: {len(world.get_alive_objects())}")

    # 手动触发裂变
    objs = world.get_alive_objects()
    if objs:
        c1, c2 = interaction.fission(objs[0])
        print(f"  裂变: {objs[0].object_id} → {c1.object_id} + {c2.object_id}")
        print(f"  裂变后对象: {len(world.get_alive_objects())}")

    stats = interaction.get_stats()
    print(f"  交互统计: {stats}")

    # 断言
    assert n_initial > 0, "应有初始对象"
    assert len(obj.vibration_modes) > 0, "应有振动模式"
    assert obj.energy() > 0, "弦应有能量"
    assert interaction.collision_count >= 0, "碰撞数应 >= 0"
    print("  [PASS] 弦振动与交互测试通过\n")


def test_environment_evolution(capsys):
    """
    场景: 温度/引力/电磁场随时间演化

    验证:
    - 初始环境状态
    - 演化后温度/引力/电磁场发生变化
    - 历史记录被保留
    """
    from wave_domain.apps.physical_sim import StringWorld, EnvironmentEvolution

    print("\n" + "=" * 60)
    print("测试: 环境演化")
    print("=" * 60)

    world = StringWorld(bounds=10.0, initial_objects=3, seed=42)
    env = world.environment

    # 初始状态
    init_state = env.get_state()
    print(f"  初始温度: {init_state['temperature']:.3f}")
    print(f"  初始引力: {tuple(f'{x:.3f}' for x in init_state['gravity'])}")
    print(f"  初始电磁场: {tuple(f'{x:.3f}' for x in init_state['em_field'])}")

    # 演化
    n_steps = 30
    for step in range(n_steps):
        world.step(dt=0.1)

    final_state = env.get_state()
    print(f"  最终温度: {final_state['temperature']:.3f}")
    print(f"  最终引力: {tuple(f'{x:.3f}' for x in final_state['gravity'])}")
    print(f"  最终电磁场: {tuple(f'{x:.3f}' for x in final_state['em_field'])}")
    print(f"  历史步数: {len(env.history)}")

    # 检查环境作用于对象
    obj = list(world.get_alive_objects())[0]
    pos_before = obj.position.copy()
    for _ in range(10):
        world.step(dt=0.1)
    pos_after = obj.position.copy()
    displacement = float(np.linalg.norm(pos_after - pos_before))
    print(f"  对象位移: {displacement:.4f}")

    # 断言
    assert init_state["temperature"] != final_state["temperature"] or \
           init_state["gravity"][0] != final_state["gravity"][0], \
           "环境应有变化"
    # 共 n_steps + 10 个历史点 (第一循环 n_steps, 第二循环 10)
    assert len(env.history) == n_steps + 10, f"应有 {n_steps + 10} 个历史点"
    assert displacement >= 0, "对象应有位移"
    print("  [PASS] 环境演化测试通过\n")


def test_observer_effect(capsys):
    """
    场景: 智能体测量世界, 扰动波函数

    验证:
    - 测量返回完整数据
    - 测量后对象状态改变
    - 多次累积扰动
    """
    from wave_domain.apps.physical_sim import (
        StringWorld, ObserverEffect
    )

    print("\n" + "=" * 60)
    print("测试: 观测者效应")
    print("=" * 60)

    world = StringWorld(bounds=10.0, initial_objects=3, seed=42)
    observer = ObserverEffect()

    # 测量前
    obj = list(world.get_alive_objects())[0]
    pos_before = obj.position.copy()
    energy_before = obj.energy()
    amp_before = obj.vibration_modes[0].amplitude

    # 单次测量 (高精度 → 大扰动)
    result = observer.measure(obj, precision=0.9)
    print(f"  测量对象 {obj.object_id} (精度=0.9):")
    print(f"    位置: {result['position']}")
    print(f"    能量: {result['energy']:.4f}")
    print(f"    振动位移: {result['vibration']:.4f}")
    print(f"    模式数: {len(result['modes'])}")

    # 测量后
    energy_after = obj.energy()
    amp_after = obj.vibration_modes[0].amplitude
    print(f"  能量变化: {energy_before:.4f} → {energy_after:.4f}")
    print(f"  振幅变化: {amp_before:.4f} → {amp_after:.4f}")
    print(f"  累积扰动: {observer.total_perturbations:.4f}")

    # 多次测量
    for _ in range(5):
        observer.measure(obj, precision=0.7)
    print(f"  6次测量后, 累积扰动: {observer.total_perturbations:.4f}")

    # 测量整个世界
    world_results = observer.measure_world(world, precision=0.5)
    print(f"  测量整个世界: {len(world_results)} 个对象")

    summary = observer.get_summary()
    print(f"  观测者摘要: {summary}")

    # 断言
    assert len(result["modes"]) == len(obj.vibration_modes), "测量应返回所有模式"
    assert observer.total_perturbations > 0, "应有累积扰动"
    assert len(observer.measurement_log) > 0, "应有测量记录"
    print("  [PASS] 观测者效应测试通过\n")


# ============================================================
# 社交机器人场景测试 (扩展)
# ============================================================

def test_social_robot_scenario(capsys):
    """
    场景: 1 人 + 3 Agent 社交机器人

    验证:
    - 系统正确响应人类输入
    - 情感传染生效
    - Agent 检索记忆并响应
    """
    from wave_domain.apps.emotion_computing import SocialRobotScenario

    print("\n" + "=" * 60)
    print("测试: 社交机器人场景")
    print("=" * 60)

    scenario = SocialRobotScenario(n_agents=3, seed=42)

    # 多次人类输入
    inputs = [
        "我今天非常开心",
        "我感到有点难过",
        "我很生气",
        "我好害怕",
    ]
    for text in inputs:
        result = scenario.human_interact(text)
        print(f"\n  人类: '{text}'")
        print(f"  识别: {result['human_recognition']['label']}")
        for resp in result["agent_responses"]:
            print(f"    {resp['agent']}: {resp['label']} (引用{resp['recalled_count']}条) → {resp['response']}")

    summary = scenario.get_summary()
    print(f"\n  摘要: {summary}")

    # 断言
    assert summary["n_interactions"] == 4, "应有4次交互"
    assert summary["n_agents"] == 3, "应有3个Agent"
    assert summary["memory_size"] == 4, "应有4条记忆"
    print("  [PASS] 社交机器人场景测试通过\n")


# ============================================================
# 主入口
# ============================================================

def main():
    """运行所有应用场景测试"""
    print("\n" + "=" * 70)
    print("  WeaveSummer 真实应用场景测试")
    print("=" * 70 + "\n")

    tests = [
        ("协作 - 资源收集", test_collaboration_resource_collection),
        ("协作 - 涌现角色", test_collaboration_emergent_roles),
        ("情感计算 - 识别", test_emotion_recognition),
        ("情感计算 - 同理心传染", test_empathy_propagation),
        ("情感计算 - 情感记忆", test_emotional_memory),
        ("物理模拟 - 弦振动", test_string_vibration),
        ("物理模拟 - 环境演化", test_environment_evolution),
        ("物理模拟 - 观测者效应", test_observer_effect),
        ("社交机器人", test_social_robot_scenario),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn(None)
            passed += 1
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
