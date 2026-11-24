"""WP-4: 情感注入 — EmotionInjectedSync"""
from .emotion_to_sync import (
    EmotionSource,
    EmotionInjectedSync,
)


def is_emotion_source_available() -> bool:
    """检查 neurocognitive.emotional_liquid_network 是否可用"""
    try:
        from neurocognitive.emotional_liquid_network import EmotionalLiquidNetwork
        return True
    except Exception:
        return False


__all__ = [
    "EmotionSource",
    "EmotionInjectedSync",
    "is_emotion_source_available",
]
