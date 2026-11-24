"""
wave_domain.perception — 多模态感知模块

将视觉、音频、文本、触觉等外部信号编码为波域张量 (ComplexWaveTensor)。

感知为桥，信号为源，波为归。
"""

from wave_domain.perception.vision import (
    VisualEncoder,
    ColorChannelExtractor,
    MotionDetector,
    PatternRecognizer,
)
from wave_domain.perception.audio import (
    AudioEncoder,
    FFTExtractor,
    SpectrogramBuilder,
    PitchDetector,
    VoiceActivityDetector,
)
from wave_domain.perception.text import (
    TextEncoder,
    SimpleTokenizer,
    EmbeddingLayer,
    SentimentExtractor,
    SemanticSimilarity,
)
from wave_domain.perception.tactile import (
    TactileEncoder,
    PressureMap,
    TemperatureSensor,
    VibrationSensor,
    TextureClassifier,
)
from wave_domain.perception.fusion import (
    ModalFusion,
    AttentionFusion,
    TemporalAlignment,
    ConfidenceWeighting,
    FusionResult,
)

__all__ = [
    # vision
    "VisualEncoder",
    "ColorChannelExtractor",
    "MotionDetector",
    "PatternRecognizer",
    # audio
    "AudioEncoder",
    "FFTExtractor",
    "SpectrogramBuilder",
    "PitchDetector",
    "VoiceActivityDetector",
    # text
    "TextEncoder",
    "SimpleTokenizer",
    "EmbeddingLayer",
    "SentimentExtractor",
    "SemanticSimilarity",
    # tactile
    "TactileEncoder",
    "PressureMap",
    "TemperatureSensor",
    "VibrationSensor",
    "TextureClassifier",
    # fusion
    "ModalFusion",
    "AttentionFusion",
    "TemporalAlignment",
    "ConfidenceWeighting",
    "FusionResult",
]
