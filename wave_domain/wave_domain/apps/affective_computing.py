"""
情感计算应用 — 波域系统下的情感识别与调控

基于波函数的情感计算框架:
- 情感识别: 从波状态分类情感 (Valence-Arousal-Dominance模型)
- 情感调控: 调整Agent参数以达到目标情感状态
- 情绪追踪: 追踪情绪随时间变化的转移概率
- 情感交互: 基于情感状态的Agent间交互规则
- 同理心模型: 基于波相似性的Agent间同理心

情感维度:
  Valence (效价): 正负性, 从波函数振幅正负推断
  Arousal (唤醒度): 激活程度, 从波函数振幅大小推断
  Dominance (支配度): 控制感, 从波函数相干性推断
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import defaultdict

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.system import WaveDomainSystem
from wave_domain.pcu.shared_batch_nn import AgentState


# ============================================================
# 情感识别器
# ============================================================

class EmotionRecognizer:
    """
    情感识别器

    从波函数状态中提取VAD情感维度:
    - Valence (效价): 从振幅相位关系推断正负情感
    - Arousal (唤醒度): 从波函数振幅强度推断
    - Dominance (支配度): 从波函数相干性/熵推断

    VAD ∈ [-1, 1]³
    """

    # 基本情感类别 (VAD中心)
    EMOTION_CATEGORIES = {
        'joy':       (0.8, 0.6, 0.7),    # 快乐
        'sadness':   (-0.7, -0.3, -0.4),  # 悲伤
        'anger':     (-0.6, 0.7, 0.5),    # 愤怒
        'fear':      (-0.7, 0.6, -0.6),   # 恐惧
        'surprise':  (0.4, 0.7, 0.1),     # 惊讶
        'disgust':   (-0.5, 0.3, 0.2),    # 厌恶
        'neutral':   (0.0, 0.0, 0.0),     # 中性
        'calm':      (0.3, -0.5, 0.3),    # 平静
        'excited':   (0.7, 0.8, 0.5),     # 兴奋
        'anxious':   (-0.4, 0.5, -0.5),   # 焦虑
    }

    def __init__(self):
        self.recognition_history: List[Dict] = []

    def recognize(self, wave_state) -> Tuple[float, float, float, str]:
        """
        从波状态识别情感

        Args:
            wave_state: AgentWaveState 实例

        Returns:
            (valence, arousal, dominance, emotion_label)
        """
        emotion_wave = wave_state.emotion

        if emotion_wave is None:
            return (0.0, 0.0, 0.0, 'neutral')

        # Valence: 从振幅和相位的关系推断
        # 相位接近0 → 正向, 相位接近π → 负向
        amp = emotion_wave.amplitude
        phase = emotion_wave.phase

        # 计算平均相位 (加权)
        mean_phase = (phase * amp).sum() / (amp.sum() + 1e-10)
        valence = float(torch.cos(mean_phase).item())  # cos(0)=1(正), cos(π)=-1(负)

        # Arousal: 从振幅强度推断
        arousal = float(torch.tanh(amp.mean()).item() * 2 - 1)
        arousal = max(-1.0, min(1.0, arousal))

        # Dominance: 从波函数熵推断 (低熵=高支配度)
        entropy = emotion_wave.entropy()
        max_entropy = np.log(amp.numel()) if amp.numel() > 0 else 1.0
        dominance = float(1.0 - 2.0 * entropy / (max_entropy + 1e-10))
        dominance = max(-1.0, min(1.0, dominance))

        # 匹配最接近的情感类别
        label = self._classify_emotion(valence, arousal, dominance)

        result = {
            'valence': valence,
            'arousal': arousal,
            'dominance': dominance,
            'label': label,
            'entropy': entropy,
        }
        self.recognition_history.append(result)

        return (valence, arousal, dominance, label)

    def _classify_emotion(self, valence: float, arousal: float, dominance: float) -> str:
        """根据VAD坐标分类到最近的情感类别"""
        best_label = 'neutral'
        best_dist = float('inf')

        for label, (v, a, d) in self.EMOTION_CATEGORIES.items():
            dist = (valence - v) ** 2 + (arousal - a) ** 2 + (dominance - d) ** 2
            if dist < best_dist:
                best_dist = dist
                best_label = label

        return best_label

    def batch_recognize(self, wave_states: List) -> List[Dict]:
        """批量识别多个Agent的情感"""
        results = []
        for i, ws in enumerate(wave_states):
            v, a, d, label = self.recognize(ws)
            results.append({
                'agent_id': i,
                'valence': v,
                'arousal': a,
                'dominance': d,
                'label': label,
            })
        return results

    def get_emotion_distribution(self) -> Dict[str, int]:
        """获取情感分布统计"""
        dist = defaultdict(int)
        for r in self.recognition_history[-100:]:
            dist[r['label']] += 1
        return dict(dist)

    def get_summary(self) -> Dict:
        """获取识别器摘要"""
        if not self.recognition_history:
            return {'n_recognitions': 0}

        recent = self.recognition_history[-100:]
        avg_valence = np.mean([r['valence'] for r in recent])
        avg_arousal = np.mean([r['arousal'] for r in recent])
        avg_dominance = np.mean([r['dominance'] for r in recent])

        return {
            'n_recognitions': len(self.recognition_history),
            'avg_valence': avg_valence,
            'avg_arousal': avg_arousal,
            'avg_dominance': avg_dominance,
            'distribution': self.get_emotion_distribution(),
        }


# ============================================================
# 情感调控器
# ============================================================

class EmotionRegulator:
    """
    情感调控器

    根据目标情感状态调整Agent参数:
    - 调整波函数振幅/相位以改变情感
    - 通过相位偏移改变效价
    - 通过振幅缩放改变唤醒度
    - 通过波函数熵调节改变支配度

    调控策略:
    - 渐进式: 每步微调，避免剧烈变化
    - 目标导向: 逐步逼近目标VAD
    """

    def __init__(self, learning_rate: float = 0.05):
        self.lr = learning_rate
        self.recognizer = EmotionRecognizer()
        self.regulation_history: List[Dict] = []

    def regulate(self, wave_state, target: Tuple[float, float, float]) -> Dict:
        """
        调控Agent情感状态向目标VAD靠近

        Args:
            wave_state: AgentWaveState 实例
            target: (target_valence, target_arousal, target_dominance)

        Returns:
            调控结果
        """
        emotion_wave = wave_state.emotion
        if emotion_wave is None:
            return {'error': 'no emotion wave'}

        # 识别当前情感
        v, a, d, _ = self.recognizer.recognize(wave_state)
        tv, ta, td = target

        # 计算误差
        error_v = tv - v
        error_a = ta - a
        error_d = td - d

        # 调控Valence: 相位偏移
        phase_shift = error_v * self.lr * np.pi * 0.5
        new_wave = emotion_wave.apply_phase_shift(phase_shift)

        # 调控Arousal: 振幅缩放
        amp_scale = 1.0 + error_a * self.lr
        new_wave = ComplexWaveTensor(
            amplitude=new_wave.amplitude * amp_scale,
            phase=new_wave.phase
        )

        # 调控Dominance: 熵调节
        if abs(error_d) > 0.01:
            if error_d > 0:  # 需要增加支配度 → 降低熵 (集中振幅)
                # 增强最大振幅分量
                amp = new_wave.amplitude
                max_idx = torch.argmax(amp)
                amp[max_idx] *= (1.0 + self.lr)
            else:  # 需要降低支配度 → 增加熵 (分散振幅)
                amp = new_wave.amplitude
                noise = torch.randn_like(amp) * self.lr * 0.1
                amp = amp + noise
            new_wave = ComplexWaveTensor(
                amplitude=torch.clamp(amp, min=0.0),
                phase=new_wave.phase
            )

        # 应用调控
        wave_state.emotion = new_wave.normalize()

        # 记录
        new_v, new_a, new_d, _ = self.recognizer.recognize(wave_state)
        result = {
            'before': (v, a, d),
            'after': (new_v, new_a, new_d),
            'target': target,
            'error': (error_v, error_a, error_d),
            'improvement': (
                abs(error_v) - abs(tv - new_v),
                abs(error_a) - abs(ta - new_a),
                abs(error_d) - abs(td - new_d),
            ),
        }
        self.regulation_history.append(result)
        return result

    def batch_regulate(self, system: WaveDomainSystem,
                       targets: Dict[int, Tuple[float, float, float]]) -> Dict[int, Dict]:
        """批量调控多个Agent"""
        results = {}
        for agent_id, target in targets.items():
            if agent_id in system.agents:
                agent = system.agents[agent_id]
                result = self.regulate(agent.wave_state, target)
                results[agent_id] = result
        return results

    def get_summary(self) -> Dict:
        """获取调控器摘要"""
        if not self.regulation_history:
            return {'n_regulations': 0}

        recent = self.regulation_history[-100:]
        avg_improvement = np.mean([
            np.mean(r['improvement']) for r in recent
        ])

        return {
            'n_regulations': len(self.regulation_history),
            'avg_improvement': avg_improvement,
            'latest_error': self.regulation_history[-1]['error'],
        }


# ============================================================
# 情绪追踪器
# ============================================================

class MoodTracker:
    """
    情绪追踪器

    追踪Agent群体的情绪变化:
    - 情绪状态转移概率矩阵
    - 情绪持续时间统计
    - 情绪稳定性分析
    - 群体情绪热力图

    情绪状态机:
    emotions = [joy, sadness, anger, fear, neutral, calm, excited, anxious]
    每步记录每个Agent的情绪标签，计算转移概率
    """

    EMOTIONS = ['joy', 'sadness', 'anger', 'fear', 'surprise', 'disgust', 'neutral', 'calm', 'excited', 'anxious']

    def __init__(self):
        self.recognizer = EmotionRecognizer()
        self.mood_history: List[Dict[int, str]] = []  # step → agent_id → emotion_label
        self.transition_counts: Dict[Tuple[str, str], int] = defaultdict(int)
        self.emotion_durations: Dict[str, List[int]] = defaultdict(list)
        self.current_emotions: Dict[int, str] = {}
        self._duration_counters: Dict[Tuple[int, str], int] = defaultdict(int)

    def track(self, system: WaveDomainSystem) -> Dict:
        """追踪当前步的情绪状态"""
        step_moods = {}

        for agent_id, agent in system.agents.items():
            _, _, _, label = self.recognizer.recognize(agent.wave_state)
            step_moods[agent_id] = label

            # 更新转移概率
            if agent_id in self.current_emotions:
                prev_label = self.current_emotions[agent_id]
                if prev_label != label:
                    self.transition_counts[(prev_label, label)] += 1
                    # 记录持续时间
                    duration = self._duration_counters[(agent_id, prev_label)]
                    self.emotion_durations[prev_label].append(duration)
                    self._duration_counters[(agent_id, label)] = 0

            self._duration_counters[(agent_id, label)] += 1
            self.current_emotions[agent_id] = label

        self.mood_history.append(step_moods)
        return step_moods

    def get_transition_matrix(self) -> Dict[str, Dict[str, float]]:
        """获取情绪转移概率矩阵"""
        matrix = {e: {e2: 0.0 for e2 in self.EMOTIONS} for e in self.EMOTIONS}

        for (from_e, to_e), count in self.transition_counts.items():
            total = sum(self.transition_counts.get((from_e, e), 0) for e in self.EMOTIONS)
            if total > 0:
                matrix[from_e][to_e] = count / total

        return matrix

    def get_emotion_stability(self) -> float:
        """计算情绪稳定性 (1 - 转移率)"""
        durations = []
        for emo_durs in self.emotion_durations.values():
            durations.extend(emo_durs)

        if not durations:
            return 0.0

        mean_duration = np.mean(durations)
        max_possible = len(self.mood_history) if self.mood_history else 1
        return min(mean_duration / max(max_possible * 0.1, 1), 1.0)

    def get_mood_summary(self) -> Dict:
        """获取情绪摘要"""
        if not self.mood_history:
            return {'n_steps': 0}

        # 统计当前情绪分布
        dist = defaultdict(int)
        for label in self.current_emotions.values():
            dist[label] += 1

        # 主要情绪
        dominant = max(dist, key=dist.get) if dist else 'neutral'

        return {
            'n_steps': len(self.mood_history),
            'current_distribution': dict(dist),
            'dominant_emotion': dominant,
            'stability': self.get_emotion_stability(),
            'transition_matrix': self.get_transition_matrix(),
            'avg_durations': {
                e: np.mean(durs).item() if durs else 0
                for e, durs in self.emotion_durations.items()
            },
        }


# ============================================================
# 情感交互规则
# ============================================================

class AffectiveInteraction:
    """
    情感交互规则

    基于情感状态的Agent间交互规则:
    - 情感传染: 相似情感的Agent产生共振
    - 情感互补: 相反情感的Agent互相调节
    - 情感回避: 冲突情感的Agent减少交互
    - 情感吸引: 正面情感的Agent更受欢迎
    """

    def __init__(self):
        self.recognizer = EmotionRecognizer()
        self.interaction_log: List[Dict] = []

    def compute_interaction_weight(self, agent1, agent2) -> float:
        """
        计算两个Agent之间的交互权重

        基于情感相似性和互补性:
        - 相似情感: 正向加权 (共振)
        - 互补情感: 适中加权 (调节)
        - 冲突情感: 负向加权 (回避)

        Returns:
            交互权重 ∈ [0, 1]
        """
        v1, a1, d1, _ = self.recognizer.recognize(agent1.wave_state)
        v2, a2, d2, _ = self.recognizer.recognize(agent2.wave_state)

        # 情感距离
        emotion_dist = np.sqrt((v1 - v2) ** 2 + (a1 - a2) ** 2 + (d1 - d2) ** 2)

        # 波函数相干性
        if agent1.wave_state.emotion is not None and agent2.wave_state.emotion is not None:
            wave_coherence = agent1.wave_state.emotion.coherence(agent2.wave_state.emotion).item()
        else:
            wave_coherence = 0.5

        # 综合权重: 近距离高相干 → 高权重
        weight = np.exp(-emotion_dist) * wave_coherence
        weight = max(0.0, min(1.0, weight))

        return weight

    def apply_contagion(self, agent1, agent2, strength: float = 0.1):
        """
        情感传染: agent1的情感影响agent2

        传染规则:
        - 高唤醒度情感更容易传染
        - 情感相似时传染更快
        """
        if agent1.wave_state.emotion is None or agent2.wave_state.emotion is None:
            return

        v1, a1, d1, _ = self.recognizer.recognize(agent1.wave_state)
        v2, a2, d2, _ = self.recognizer.recognize(agent2.wave_state)

        weight = self.compute_interaction_weight(agent1, agent2)
        contagion = strength * weight * abs(a1)  # 高唤醒度传染更强

        # 波干涉: agent2的情感向agent1偏移
        if agent2.wave_state.emotion is not None:
            agent2.wave_state.emotion = agent2.wave_state.emotion.interference_with(
                agent1.wave_state.emotion, alpha=1.0 - contagion
            )

    def apply_complement(self, agent1, agent2, strength: float = 0.05):
        """
        情感互补: 效价相反时互相调节
        """
        v1, a1, d1, _ = self.recognizer.recognize(agent1.wave_state)
        v2, a2, d2, _ = self.recognizer.recognize(agent2.wave_state)

        # 效价符号相反 → 互补
        if v1 * v2 < 0:
            if agent1.wave_state.emotion is not None:
                # 向中性方向偏移
                shift = strength * v2  # 反方向调节
                agent1.wave_state.emotion = agent1.wave_state.emotion.apply_phase_shift(
                    -shift * np.pi * 0.1
                )

    def step_interactions(self, system: WaveDomainSystem):
        """
        执行一步情感交互

        对所有Agent对计算交互并应用规则
        """
        agents = list(system.agents.values())
        n = len(agents)
        interaction_count = 0
        contagion_count = 0
        complement_count = 0

        for i in range(n):
            for j in range(i + 1, n):
                weight = self.compute_interaction_weight(agents[i], agents[j])

                if weight > 0.5:
                    interaction_count += 1
                    self.apply_contagion(agents[i], agents[j], strength=0.1)
                    contagion_count += 1

                if weight < 0.3:
                    self.apply_complement(agents[i], agents[j], strength=0.05)
                    complement_count += 1

        self.interaction_log.append({
            'interactions': interaction_count,
            'contagions': contagion_count,
            'complements': complement_count,
        })

    def get_summary(self) -> Dict:
        """获取交互摘要"""
        if not self.interaction_log:
            return {'n_steps': 0}

        avg_interactions = np.mean([log['interactions'] for log in self.interaction_log])
        avg_contagions = np.mean([log['contagions'] for log in self.interaction_log])

        return {
            'n_steps': len(self.interaction_log),
            'avg_interactions': avg_interactions,
            'avg_contagions': avg_contagions,
        }


# ============================================================
# 同理心模型
# ============================================================

class EmpathyModel:
    """
    同理心模型

    基于波函数相似性建模Agent间的同理心:
    - 同理心强度 ∝ 波函数相干性
    - 情感镜像: 高同理心Agent会镜像对方情感
    - 同理心衰减: 持续负面情感会导致同理心疲劳
    - 同理心学习: 成功的情感调节会增强同理心

    同理心矩阵 E[i][j] ∈ [0, 1]
    """

    def __init__(self, n_agents: int):
        self.n_agents = n_agents
        self.recognizer = EmotionRecognizer()
        self.empathy_matrix = torch.eye(n_agents) * 0.5  # 初始同理心
        self.empathy_fatigue = torch.zeros(n_agents)  # 同理心疲劳
        self.mirroring_history: List[Dict] = []

    def compute_empathy(self, agent1_id: int, agent2_id: int,
                        system: WaveDomainSystem) -> float:
        """
        计算两个Agent间的同理心

        基于:
        - 波函数相干性 (主要因素)
        - 情感状态相似性
        - 历史交互频率
        """
        if agent1_id not in system.agents or agent2_id not in system.agents:
            return 0.0

        a1 = system.agents[agent1_id]
        a2 = system.agents[agent2_id]

        if a1.wave_state.emotion is None or a2.wave_state.emotion is None:
            return 0.5

        # 波函数相干性
        coherence = a1.wave_state.emotion.coherence(a2.wave_state.emotion).item()

        # 情感VAD相似性
        v1, a1v, d1, _ = self.recognizer.recognize(a1.wave_state)
        v2, a2v, d2, _ = self.recognizer.recognize(a2.wave_state)
        emotion_sim = 1.0 - np.sqrt((v1 - v2) ** 2 + (a1v - a2v) ** 2 + (d1 - d2) ** 2) / np.sqrt(3)

        # 综合
        empathy = 0.7 * coherence + 0.3 * emotion_sim
        empathy = max(0.0, min(1.0, empathy))

        return empathy

    def update_empathy_matrix(self, system: WaveDomainSystem):
        """更新同理心矩阵"""
        agents = list(system.agents.values())
        n = len(agents)

        for i in range(n):
            for j in range(n):
                if i != j:
                    raw_empathy = self.compute_empathy(agents[i].id, agents[j].id, system)
                    # 应用疲劳衰减
                    fatigue = self.empathy_fatigue[i].item()
                    self.empathy_matrix[i, j] = raw_empathy * (1.0 - 0.3 * fatigue)

    def apply_mirroring(self, agent1_id: int, agent2_id: int,
                        system: WaveDomainSystem, strength: float = 0.1):
        """
        情感镜像: agent1镜像agent2的情感

        高同理心 → 强镜像效果
        """
        empathy = self.empathy_matrix[agent1_id, agent2_id].item()

        if empathy < 0.3:
            return

        a1 = system.agents[agent1_id]
        a2 = system.agents[agent2_id]

        if a1.wave_state.emotion is None or a2.wave_state.emotion is None:
            return

        mirror_strength = strength * empathy
        a1.wave_state.emotion = a1.wave_state.emotion.interference_with(
            a2.wave_state.emotion, alpha=1.0 - mirror_strength
        )

        # 记录
        self.mirroring_history.append({
            'from': agent1_id,
            'to': agent2_id,
            'empathy': empathy,
            'strength': mirror_strength,
        })

    def update_fatigue(self, system: WaveDomainSystem):
        """
        更新同理心疲劳

        持续负面情感 → 增加疲劳
        正面情感交互 → 恢复疲劳
        """
        for agent_id, agent in system.agents.items():
            _, _, _, label = self.recognizer.recognize(agent.wave_state)

            if label in ['sadness', 'fear', 'anger', 'anxious']:
                self.empathy_fatigue[agent_id] += 0.02
            elif label in ['joy', 'calm', 'excited']:
                self.empathy_fatigue[agent_id] -= 0.01

            self.empathy_fatigue[agent_id] = torch.clamp(self.empathy_fatigue[agent_id], 0.0, 1.0)

    def step(self, system: WaveDomainSystem):
        """执行一步同理心更新"""
        self.update_empathy_matrix(system)
        self.update_fatigue(system)

        # 随机采样Agent对进行镜像
        agents = list(system.agents.values())
        n = len(agents)
        if n >= 2:
            n_pairs = min(n // 2, 20)
            for _ in range(n_pairs):
                i, j = np.random.choice(n, 2, replace=False)
                self.apply_mirroring(agents[i].id, agents[j].id, system)

    def get_empathy_stats(self) -> Dict:
        """获取同理心统计"""
        e = self.empathy_matrix
        return {
            'mean_empathy': float(e.mean()),
            'max_empathy': float(e.max()),
            'min_empathy': float(e.min()),
            'mean_fatigue': float(self.empathy_fatigue.mean()),
            'high_empathy_pairs': int((e > 0.7).sum().item()),
            'n_mirroring_events': len(self.mirroring_history),
        }