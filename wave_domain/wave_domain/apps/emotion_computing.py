"""
情感计算 — 识别、同理心、记忆与社交机器人

模块:
- EmotionRecognizer: 从文本/波函数识别情感 (joy/sad/anger/fear/neutral)
- EmpathyEngine: 情感传染 — agent A 影响 agent B
- MoodRegulation: 自我情感调控, 朝基线收敛
- EmotionalMemory: 情感记忆的存储与相似度检索
- SocialRobotScenario: 1 人 + 3 Agent 的社交机器人场景

情感维度模型:
  - joy:      振幅高 + 相位接近 0
  - sad:      振幅低 + 相位接近 π
  - anger:    振幅高 + 相位接近 π/2
  - fear:     振幅中 + 相位接近 3π/2
  - neutral:  振幅稳定 + 熵较高

同理心传染:
  Ψ_B ← √(1-α)·Ψ_B + √α·Ψ_A
"""

import math
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

import torch
import numpy as np

from wave_domain.core.wave_tensor import ComplexWaveTensor


# ============================================================
# 情感词典 (轻量级, 无外部依赖)
# ============================================================

EMOTION_LEXICON: Dict[str, Dict[str, float]] = {
    # 中文
    "快乐":   {"joy": 1.0, "sad": 0.0, "anger": 0.0, "fear": 0.0},
    "高兴":   {"joy": 0.9, "sad": 0.0, "anger": 0.0, "fear": 0.0},
    "开心":   {"joy": 0.9, "sad": 0.0, "anger": 0.0, "fear": 0.0},
    "喜欢":   {"joy": 0.7, "sad": 0.0, "anger": 0.0, "fear": 0.0},
    "爱":     {"joy": 0.8, "sad": 0.0, "anger": 0.0, "fear": 0.0},
    "悲伤":   {"joy": 0.0, "sad": 1.0, "anger": 0.0, "fear": 0.0},
    "难过":   {"joy": 0.0, "sad": 0.9, "anger": 0.0, "fear": 0.0},
    "失望":   {"joy": 0.0, "sad": 0.8, "anger": 0.0, "fear": 0.0},
    "哭":     {"joy": 0.0, "sad": 0.9, "anger": 0.0, "fear": 0.0},
    "愤怒":   {"joy": 0.0, "sad": 0.0, "anger": 1.0, "fear": 0.0},
    "生气":   {"joy": 0.0, "sad": 0.0, "anger": 0.9, "fear": 0.0},
    "讨厌":   {"joy": 0.0, "sad": 0.2, "anger": 0.7, "fear": 0.0},
    "害怕":   {"joy": 0.0, "sad": 0.0, "anger": 0.0, "fear": 1.0},
    "恐惧":   {"joy": 0.0, "sad": 0.0, "anger": 0.0, "fear": 0.9},
    "担心":   {"joy": 0.0, "sad": 0.3, "anger": 0.0, "fear": 0.6},
    "焦虑":   {"joy": 0.0, "sad": 0.2, "anger": 0.1, "fear": 0.7},
    # English
    "happy":   {"joy": 0.9, "sad": 0.0, "anger": 0.0, "fear": 0.0},
    "joy":     {"joy": 1.0, "sad": 0.0, "anger": 0.0, "fear": 0.0},
    "love":    {"joy": 0.8, "sad": 0.0, "anger": 0.0, "fear": 0.0},
    "sad":     {"joy": 0.0, "sad": 1.0, "anger": 0.0, "fear": 0.0},
    "angry":   {"joy": 0.0, "sad": 0.0, "anger": 1.0, "fear": 0.0},
    "hate":    {"joy": 0.0, "sad": 0.0, "anger": 0.9, "fear": 0.0},
    "fear":    {"joy": 0.0, "sad": 0.0, "anger": 0.0, "fear": 1.0},
    "anxious": {"joy": 0.0, "sad": 0.2, "anger": 0.1, "fear": 0.7},
    "neutral": {"joy": 0.2, "sad": 0.2, "anger": 0.2, "fear": 0.2},
    # 否定词
    "不":      {"joy": -0.3, "sad": 0.0, "anger": 0.0, "fear": 0.0},
    "not":     {"joy": -0.3, "sad": 0.0, "anger": 0.0, "fear": 0.0},
    "no":      {"joy": -0.2, "sad": 0.0, "anger": 0.1, "fear": 0.0},
    "never":   {"joy": -0.2, "sad": 0.1, "anger": 0.1, "fear": 0.0},
    "没":      {"joy": -0.2, "sad": 0.1, "anger": 0.0, "fear": 0.0},
}

EMOTION_LABELS = ("joy", "sad", "anger", "fear", "neutral")


# ============================================================
# 情感识别器
# ============================================================

class EmotionRecognizer:
    """
    情感识别器 — 从文本或波函数识别情感

    输入:
    - text: 字符串
    - wave: ComplexWaveTensor

    输出:
    - 情感标签 (joy/sad/anger/fear/neutral)
    - 各类情感概率 (0~1)
    """

    def __init__(self):
        self.history: List[Dict] = []

    def recognize_text(self, text: str) -> Dict[str, float]:
        """从文本识别情感"""
        scores = {"joy": 0.0, "sad": 0.0, "anger": 0.0, "fear": 0.0, "neutral": 0.1}
        text_lower = text.lower()
        for word, weights in EMOTION_LEXICON.items():
            if word in text_lower:
                for emo, val in weights.items():
                    if emo == "neutral":
                        continue
                    if val < 0:
                        # 否定: 反向影响
                        for k in scores:
                            if k != "neutral":
                                scores[k] = max(0.0, scores[k] + val * 0.3)
                    else:
                        scores[emo] = min(1.0, scores[emo] + val)

        # 如果没有明显信号, 中性
        if max(scores[k] for k in scores if k != "neutral") < 0.1:
            scores["neutral"] = 1.0

        # 归一化
        total = sum(scores.values()) + 1e-9
        probs = {k: v / total for k, v in scores.items()}
        label = max(probs, key=probs.get)

        result = {
            "text": text,
            "label": label,
            "probabilities": probs,
            "source": "text",
        }
        self.history.append(result)
        return result

    def recognize_wave(self, wave: ComplexWaveTensor) -> Dict[str, float]:
        """
        从波函数识别情感

        规则:
        - 高振幅 + 相位接近 0       → joy
        - 高振幅 + 相位接近 π/2     → anger
        - 低振幅 + 相位接近 π       → sad
        - 中振幅 + 相位接近 3π/2    → fear
        - 中等振幅 + 熵较高         → neutral
        """
        amp = wave.amplitude
        phase = wave.phase

        # 平均振幅
        mean_amp = float(amp.mean().item())
        # 平均相位 (按振幅加权)
        weight = amp / (amp.sum() + 1e-9)
        mean_phase = float((phase * weight).sum().item())

        # 归一化相位到 [0, 2π)
        mean_phase = mean_phase % (2 * math.pi)

        # 各类情感得分
        score_joy = mean_amp * math.exp(-((mean_phase - 0.0) ** 2) / 0.5)
        score_anger = mean_amp * math.exp(-((mean_phase - math.pi / 2) ** 2) / 0.5)
        score_sad = (1.0 - mean_amp) * math.exp(-((mean_phase - math.pi) ** 2) / 0.5)
        score_fear = (1.0 - mean_amp) * math.exp(-((mean_phase - 3 * math.pi / 2) ** 2) / 0.5)

        # 中性得分: 振幅不太高 + 熵较高
        entropy = wave.entropy()
        max_entropy = math.log(amp.numel()) if amp.numel() > 1 else 1.0
        score_neutral = (1.0 - mean_amp) * (entropy / (max_entropy + 1e-9))

        scores = {
            "joy": score_joy,
            "anger": score_anger,
            "sad": score_sad,
            "fear": score_fear,
            "neutral": score_neutral + 0.1,
        }
        total = sum(scores.values()) + 1e-9
        probs = {k: v / total for k, v in scores.items()}
        label = max(probs, key=probs.get)

        result = {
            "label": label,
            "probabilities": probs,
            "mean_amplitude": mean_amp,
            "mean_phase": mean_phase,
            "source": "wave",
        }
        self.history.append(result)
        return result

    def recognize(self, input_data) -> Dict[str, float]:
        """统一接口: 接受文本字符串或 ComplexWaveTensor"""
        if isinstance(input_data, str):
            return self.recognize_text(input_data)
        elif isinstance(input_data, ComplexWaveTensor):
            return self.recognize_wave(input_data)
        else:
            raise TypeError(f"Unsupported input type: {type(input_data)}")

    def get_distribution(self) -> Dict[str, int]:
        """历史识别结果分布"""
        dist: Dict[str, int] = defaultdict(int)
        for r in self.history:
            dist[r["label"]] += 1
        return dict(dist)


# ============================================================
# 同理心引擎 (情感传染)
# ============================================================

class EmpathyEngine:
    """
    同理心引擎 — 情感传染

    机制:
    - agent A 的情绪波函数向 agent B 传播
    - 传染强度取决于波相干性 + 关系亲密度
    - 持续传染导致"同理心疲劳"
    """

    def __init__(self, base_contagion: float = 0.3):
        self.base_contagion = base_contagion
        self.fatigue: Dict[Tuple[int, int], float] = {}  # (src, dst) -> fatigue [0,1]
        self.history: List[Dict] = []

    def contagion(self,
                  src_wave: ComplexWaveTensor,
                  dst_wave: ComplexWaveTensor,
                  src_id: int = 0,
                  dst_id: int = 1,
                  intimacy: float = 0.5) -> ComplexWaveTensor:
        """
        情感传染: src 感染 dst

        Returns:
            传染后的 dst 波函数
        """
        # 相干性
        try:
            if src_wave.shape[-1] != dst_wave.shape[-1]:
                # 对齐维度
                target = min(src_wave.shape[-1], dst_wave.shape[-1])
                s_amp = src_wave.amplitude[..., :target]
                d_amp = dst_wave.amplitude[..., :target]
                s_phase = src_wave.phase[..., :target]
                d_phase = dst_wave.phase[..., :target]
                src_aligned = ComplexWaveTensor(amplitude=s_amp, phase=s_phase)
                dst_aligned = ComplexWaveTensor(amplitude=d_amp, phase=d_phase)
                coh = src_aligned.coherence(dst_aligned).item()
            else:
                coh = src_wave.coherence(dst_wave).item()
        except Exception:
            coh = 0.5

        # 同理心疲劳
        key = (src_id, dst_id)
        fatigue = self.fatigue.get(key, 0.0)

        # 传染强度
        alpha = self.base_contagion * (0.5 + 0.5 * coh) * (0.5 + 0.5 * intimacy) * (1.0 - 0.5 * fatigue)
        alpha = max(0.0, min(1.0, alpha))

        # 波函数干涉
        try:
            new_wave = dst_wave.interference_with(src_wave, alpha=1.0 - alpha)
        except Exception:
            new_wave = dst_wave

        # 疲劳累积
        self.fatigue[key] = min(1.0, fatigue + 0.05 * alpha)

        self.history.append({
            "src": src_id, "dst": dst_id,
            "alpha": alpha, "coherence": coh, "intimacy": intimacy,
            "fatigue": self.fatigue[key],
        })
        return new_wave

    def propagate(self, agent_waves: Dict[int, ComplexWaveTensor],
                  intimacy_matrix: Optional[Dict[Tuple[int, int], float]] = None,
                  src_id: Optional[int] = None) -> Dict[int, ComplexWaveTensor]:
        """
        全员情感传染: src 或群体平均情绪传播到其他人
        """
        if intimacy_matrix is None:
            intimacy_matrix = {(i, j): 0.5 for i in agent_waves for j in agent_waves if i != j}

        new_waves = dict(agent_waves)

        if src_id is not None:
            for dst_id, dst_wave in agent_waves.items():
                if dst_id == src_id:
                    continue
                intimacy = intimacy_matrix.get((src_id, dst_id), 0.5)
                new_waves[dst_id] = self.contagion(
                    agent_waves[src_id], dst_wave, src_id, dst_id, intimacy
                )
        else:
            ids = list(agent_waves.keys())
            for dst_id in ids:
                accum = []
                for src_id in ids:
                    if src_id == dst_id:
                        continue
                    intimacy = intimacy_matrix.get((src_id, dst_id), 0.5)
                    new = self.contagion(
                        agent_waves[src_id], agent_waves[dst_id],
                        src_id, dst_id, intimacy
                    )
                    accum.append((src_id, intimacy, new))
                if accum:
                    best = max(accum, key=lambda x: x[1])
                    new_waves[dst_id] = best[2]

        return new_waves

    def reset_fatigue(self):
        self.fatigue.clear()


# ============================================================
# 情感调控
# ============================================================

class MoodRegulation:
    """
    情感调控 — 智能体将自身情感朝基线收敛

    机制:
    - 每步施加调控力, 使情感向基线接近
    - 调控速率 learning_rate 控制收敛速度
    - 策略: 渐进式 (避免剧烈情感波动)
    """

    def __init__(self, learning_rate: float = 0.1):
        self.lr = learning_rate
        self.recognizer = EmotionRecognizer()
        self.history: List[Dict] = []

    def regulate(self,
                 wave: ComplexWaveTensor,
                 baseline: Dict[str, float]) -> ComplexWaveTensor:
        """
        调控波函数情感向基线
        """
        # 当前情感
        current = self.recognizer.recognize_wave(wave)["probabilities"]

        # 计算每种情感的误差
        errors = {k: baseline.get(k, 0.0) - current.get(k, 0.0) for k in EMOTION_LABELS}

        # 调控策略: 通过相位 + 振幅变化施加力
        phase_adjust = (
            -errors.get("joy", 0) * 0.3
            + errors.get("sad", 0) * 0.3
            -errors.get("anger", 0) * 0.3
            + errors.get("fear", 0) * 0.3
        )
        amp_adjust = (
            errors.get("joy", 0) * 0.2
            - errors.get("sad", 0) * 0.2
            - errors.get("anger", 0) * 0.2
        )

        new_phase = wave.phase + phase_adjust * self.lr
        new_amp = wave.amplitude * (1.0 + amp_adjust * self.lr)
        new_amp = torch.clamp(new_amp, min=0.01, max=2.0)

        new_wave = ComplexWaveTensor(amplitude=new_amp, phase=new_phase)

        # 记录
        new_probs = self.recognizer.recognize_wave(new_wave)["probabilities"]
        self.history.append({
            "before": current,
            "after": new_probs,
            "baseline": baseline,
            "errors": errors,
        })
        return new_wave


# ============================================================
# 情感记忆
# ============================================================

@dataclass
class EmotionalExperience:
    """单次情感经验"""
    vector: torch.Tensor         # 经验向量 (情感编码)
    emotion: Dict[str, float]    # 情感分布
    context: str                 # 上下文
    intensity: float             # 强度
    timestamp: float             # 时间戳


class EmotionalMemory:
    """
    情感记忆库 — 存储情感经验并按相似度检索

    检索规则:
    - 余弦相似度
    - top-k 返回
    - 时间衰减 (越近越重要)
    """

    def __init__(self, max_size: int = 100, decay: float = 0.95):
        self.max_size = max_size
        self.decay = decay
        self.experiences: List[EmotionalExperience] = []
        self.t = 0

    def store(self, vector: torch.Tensor, emotion: Dict[str, float],
              context: str = "", intensity: float = 1.0):
        """存储一条情感经验"""
        exp = EmotionalExperience(
            vector=vector.detach().clone().flatten(),
            emotion=dict(emotion),
            context=context,
            intensity=float(intensity),
            timestamp=self.t,
        )
        self.experiences.append(exp)
        self.t += 1

        # 限制大小
        if len(self.experiences) > self.max_size:
            self.experiences = self.experiences[-self.max_size:]

    def recall(self, query: torch.Tensor, k: int = 3,
               emotion_filter: Optional[Dict[str, float]] = None) -> List[EmotionalExperience]:
        """
        检索最相似的 k 条经验
        """
        if not self.experiences:
            return []

        query = query.detach().flatten()
        scores = []
        for i, exp in enumerate(self.experiences):
            # 维度对齐
            dim = min(query.numel(), exp.vector.numel())
            q = query[:dim]
            v = exp.vector[:dim]
            # 余弦相似度
            sim = float(torch.dot(q, v) / ((q.norm() * v.norm()) + 1e-9))
            # 时间衰减
            dt = self.t - exp.timestamp
            time_weight = self.decay ** dt
            # 强度加权
            intensity_weight = exp.intensity
            # 情感过滤
            if emotion_filter:
                ok = True
                for emo, thresh in emotion_filter.items():
                    if exp.emotion.get(emo, 0) < thresh:
                        ok = False
                        break
                if not ok:
                    continue
            scores.append((sim * time_weight * intensity_weight, i))

        scores.sort(reverse=True)
        top = scores[:k]
        return [self.experiences[i] for _, i in top]

    def size(self) -> int:
        return len(self.experiences)


# ============================================================
# 社交机器人场景
# ============================================================

class SocialRobotScenario:
    """
    社交机器人场景 — 1 人 + 3 Agent

    工作流:
    1. 人类表达情感 (文本输入)
    2. EmotionRecognizer 识别
    3. EmpathyEngine 将情感传染给 3 个 Agent
    4. Agent 基于 MoodRegulation 调整自身情感
    5. 情感经验存入 EmotionalMemory
    6. Agent 检索记忆生成响应
    """

    def __init__(self, n_agents: int = 3, seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.n_agents = n_agents
        self.recognizer = EmotionRecognizer()
        self.empathy = EmpathyEngine(base_contagion=0.4)
        self.mood_regulator = MoodRegulation(learning_rate=0.15)
        self.memory = EmotionalMemory(max_size=50)

        # Agent 状态
        self.agent_waves: List[ComplexWaveTensor] = []
        self.agent_names = [f"Robot-{i + 1}" for i in range(n_agents)]
        for i in range(n_agents):
            phase_offset = i * 0.5
            wave = ComplexWaveTensor(
                amplitude=torch.ones(8) * 0.5,
                phase=torch.linspace(0, 2 * math.pi, 8) + phase_offset,
            )
            self.agent_waves.append(wave)

        # 历史
        self.interaction_history: List[Dict] = []

    def human_interact(self, text: str) -> Dict:
        """人类输入文本, 系统响应"""
        # 1) 识别
        recognition = self.recognizer.recognize_text(text)

        # 2) 构造"人"波函数
        human_wave = self._emotion_to_wave(recognition["probabilities"])

        # 3) 情感传染给所有 Agent
        new_agent_waves: List[ComplexWaveTensor] = []
        for i, agent_wave in enumerate(self.agent_waves):
            new_wave = self.empathy.contagion(
                human_wave, agent_wave,
                src_id=-1, dst_id=i,
                intimacy=0.7,
            )
            new_agent_waves.append(new_wave)
        self.agent_waves = new_agent_waves

        # 4) Agent 情感调控
        for i in range(self.n_agents):
            baseline = self._agent_baseline(i)
            self.agent_waves[i] = self.mood_regulator.regulate(
                self.agent_waves[i], baseline
            )

        # 5) 记忆: 存储人类表达的情感
        emotion_vec = torch.tensor(
            [recognition["probabilities"][e] for e in EMOTION_LABELS],
            dtype=torch.float32,
        )
        intensity = max(recognition["probabilities"].values())
        self.memory.store(
            emotion_vec, recognition["probabilities"],
            context=text, intensity=intensity,
        )

        # 6) Agent 检索记忆生成响应
        agent_responses = []
        for i, wave in enumerate(self.agent_waves):
            wave_vec = wave.amplitude
            recalled = self.memory.recall(wave_vec, k=2)
            agent_emotion = self.recognizer.recognize_wave(wave)
            response = self._generate_response(i, agent_emotion["label"], recalled)
            agent_responses.append({
                "agent": self.agent_names[i],
                "label": agent_emotion["label"],
                "probabilities": agent_emotion["probabilities"],
                "recalled_count": len(recalled),
                "response": response,
            })

        result = {
            "human_text": text,
            "human_recognition": recognition,
            "agent_responses": agent_responses,
            "human_wave_norm": float(human_wave.norm),
        }
        self.interaction_history.append(result)
        return result

    def _emotion_to_wave(self, probs: Dict[str, float]) -> ComplexWaveTensor:
        """情感分布 → 波函数"""
        max_emo = max(probs, key=probs.get)
        phase_map = {
            "joy": 0.0,
            "anger": math.pi / 2,
            "sad": math.pi,
            "fear": 3 * math.pi / 2,
            "neutral": math.pi,
        }
        base_phase = phase_map.get(max_emo, 0.0)
        phase = torch.linspace(0, 2 * math.pi, 8) + base_phase
        intensity = sum(v for k, v in probs.items() if k != "neutral")
        amp = torch.ones(8) * (0.3 + 0.7 * intensity)
        return ComplexWaveTensor(amplitude=amp, phase=phase)

    def _agent_baseline(self, agent_idx: int) -> Dict[str, float]:
        """Agent 性格基线: 不同 Agent 有不同基线"""
        baselines = [
            {"joy": 0.6, "neutral": 0.3, "sad": 0.05, "anger": 0.025, "fear": 0.025},
            {"neutral": 0.7, "joy": 0.15, "sad": 0.1, "anger": 0.025, "fear": 0.025},
            {"joy": 0.3, "fear": 0.3, "neutral": 0.3, "sad": 0.05, "anger": 0.05},
        ]
        return baselines[agent_idx % len(baselines)]

    def _generate_response(self, agent_idx: int, emotion_label: str,
                           recalled: List[EmotionalExperience]) -> str:
        """生成 Agent 响应文本"""
        response_templates = {
            "joy": "我感受到您的快乐, 我们一起分享这份喜悦!",
            "sad": "我理解您的难过, 我会陪伴在您身边.",
            "anger": "我感受到您的愤怒, 请深呼吸, 我会倾听.",
            "fear": "不要害怕, 我会保护您, 让我们一起面对.",
            "neutral": "感谢分享, 我在认真倾听您的话语.",
        }
        base = response_templates.get(emotion_label, "我听到了您的话.")
        if recalled:
            base += f" (引用 {len(recalled)} 条相关记忆)"
        return base

    def get_summary(self) -> Dict:
        return {
            "n_interactions": len(self.interaction_history),
            "n_agents": self.n_agents,
            "emotion_distribution": self.recognizer.get_distribution(),
            "memory_size": self.memory.size(),
            "empathy_fatigue_count": len(self.empathy.fatigue),
        }
