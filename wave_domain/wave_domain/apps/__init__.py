"""
wave_domain.apps — 真实世界应用场景

提供可独立运行的波域Agent应用场景:
- collaboration: 多智能体协作任务 (Scout/Transporter/Builder)
- emotion_computing: 情感计算应用 (情感识别/同理心/记忆/社交机器人)
- physical_sim: 物理世界模拟 (弦论世界/环境演化/观测者效应)
"""

from wave_domain.apps.collaboration import (
    CollaborationEnv,
    CollaborativeAgent,
    EpisodeRunner,
)

from wave_domain.apps.emotion_computing import (
    EmotionRecognizer,
    EmpathyEngine,
    MoodRegulation,
    EmotionalMemory,
    SocialRobotScenario,
)

from wave_domain.apps.physical_sim import (
    StringWorld,
    StringObject,
    EnvironmentEvolution,
    ObjectInteraction,
    ObserverEffect,
)

__all__ = [
    # collaboration
    "CollaborationEnv",
    "CollaborativeAgent",
    "EpisodeRunner",
    # emotion_computing
    "EmotionRecognizer",
    "EmpathyEngine",
    "MoodRegulation",
    "EmotionalMemory",
    "SocialRobotScenario",
    # physical_sim
    "StringWorld",
    "StringObject",
    "EnvironmentEvolution",
    "ObjectInteraction",
    "ObserverEffect",
]
