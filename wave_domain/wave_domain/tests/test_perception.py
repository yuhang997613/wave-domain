"""
多模态感知测试 — wave_domain.perception

覆盖:
- 视觉: VisualEncoder, MotionDetector
- 音频: AudioEncoder, FFTExtractor, PitchDetector
- 文本: TextEncoder, SentimentExtractor
- 触觉: TactileEncoder, PressureMap
- 融合: ModalFusion, AttentionFusion, ConfidenceWeighting
"""

import os
import sys
import numpy as np
import torch

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wave_domain.core.wave_tensor import ComplexWaveTensor
from wave_domain.perception.vision import VisualEncoder, ColorChannelExtractor, MotionDetector, PatternRecognizer
from wave_domain.perception.audio import AudioEncoder, FFTExtractor, SpectrogramBuilder, PitchDetector, VoiceActivityDetector
from wave_domain.perception.text import TextEncoder, SimpleTokenizer, EmbeddingLayer, SentimentExtractor, SemanticSimilarity
from wave_domain.perception.tactile import TactileEncoder, PressureMap, TemperatureSensor, VibrationSensor, TextureClassifier
from wave_domain.perception.fusion import ModalFusion, AttentionFusion, TemporalAlignment, ConfidenceWeighting, FusionResult


# ============================================================
# 视觉感知测试
# ============================================================

def test_visual_encoder():
    """测试: 将图像编码为波张量"""
    print("\n" + "=" * 60)
    print("测试: VisualEncoder - 图像编码为波张量")
    print("=" * 60)

    encoder = VisualEncoder(wave_dim=64, seed=42)

    # 测试 RGB 图像
    image = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
    wave = encoder.encode(image)

    print(f"  输入图像: {image.shape}")
    print(f"  输出波张量: shape={tuple(wave.shape)}, norm={wave.norm:.4f}")
    print(f"  振幅范围: [{wave.amplitude.min():.4f}, {wave.amplitude.max():.4f}]")
    print(f"  相位范围: [{wave.phase.min():.4f}, {wave.phase.max():.4f}]")

    assert wave.shape == torch.Size([64]), f"输出维度应为 64, 实际 {tuple(wave.shape)}"
    assert wave.norm >= 0, "范数应 >= 0"
    assert torch.all(wave.amplitude >= 0), "振幅应 >= 0"

    # 测试灰度图像
    gray_image = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
    wave_gray = encoder.encode(gray_image)
    print(f"  灰度图像编码: shape={tuple(wave_gray.shape)}, norm={wave_gray.norm:.4f}")
    assert wave_gray.shape == torch.Size([64])

    print("  [PASS] VisualEncoder 测试通过\n")


def test_motion_detector():
    """测试: 帧间运动检测"""
    print("\n" + "=" * 60)
    print("测试: MotionDetector - 帧间运动检测")
    print("=" * 60)

    detector = MotionDetector(threshold=0.05, block_size=8)

    # 静止帧 (相同)
    frame1 = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
    frame2 = frame1.copy()
    wave_static = detector.detect(frame1, frame2)
    print(f"  静止帧: shape={tuple(wave_static.shape)}, norm={wave_static.norm:.4f}")

    # 运动帧 (不同)
    frame3 = np.random.randint(0, 256, (32, 32), dtype=np.uint8)
    wave_motion = detector.detect(frame1, frame3)
    print(f"  运动帧: shape={tuple(wave_motion.shape)}, norm={wave_motion.norm:.4f}")

    # 运动帧应有更大的范数
    assert wave_motion.norm >= wave_static.norm, "运动帧波范数应 >= 静止帧"
    assert wave_static.shape[0] > 0, "输出维度应 > 0"

    # RGB 帧
    frame_rgb1 = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
    frame_rgb2 = np.random.randint(0, 256, (32, 32, 3), dtype=np.uint8)
    wave_rgb = detector.detect(frame_rgb1, frame_rgb2)
    print(f"  RGB帧: shape={tuple(wave_rgb.shape)}, norm={wave_rgb.norm:.4f}")
    assert wave_rgb.shape[0] > 0

    print("  [PASS] MotionDetector 测试通过\n")


# ============================================================
# 音频感知测试
# ============================================================

def test_audio_encoder():
    """测试: 音频波形编码为波张量"""
    print("\n" + "=" * 60)
    print("测试: AudioEncoder - 音频编码为波张量")
    print("=" * 60)

    encoder = AudioEncoder(wave_dim=64, sample_rate=16000)

    # 生成正弦波
    t = np.linspace(0, 1, 16000)
    waveform = np.sin(2 * np.pi * 440 * t)  # 440 Hz A4 音
    wave = encoder.encode(waveform)

    print(f"  输入波形: length={len(waveform)}")
    print(f"  输出波张量: shape={tuple(wave.shape)}, norm={wave.norm:.4f}")
    print(f"  振幅范围: [{wave.amplitude.min():.4f}, {wave.amplitude.max():.4f}]")

    assert wave.shape == torch.Size([64]), f"输出维度应为 64, 实际 {tuple(wave.shape)}"
    assert wave.norm > 0, "正弦波编码后范数应 > 0"

    # 静音
    silence = np.zeros(16000)
    wave_silence = encoder.encode(silence)
    print(f"  静音编码: norm={wave_silence.norm:.4f}")
    assert wave_silence.norm < wave.norm, "静音范数应 < 正弦波"

    print("  [PASS] AudioEncoder 测试通过\n")


def test_fft_extractor():
    """测试: FFT 频率提取"""
    print("\n" + "=" * 60)
    print("测试: FFTExtractor - FFT 频率提取")
    print("=" * 60)

    extractor = FFTExtractor(n_fft=512, n_bins=32, sample_rate=16000)

    # 生成 440 Hz 正弦波
    t = np.linspace(0, 1, 16000)
    waveform = np.sin(2 * np.pi * 440 * t)
    wave = extractor.extract(waveform)

    print(f"  输入: 440Hz 正弦波")
    print(f"  输出波张量: shape={tuple(wave.shape)}, norm={wave.norm:.4f}")
    print(f"  振幅范围: [{wave.amplitude.min():.4f}, {wave.amplitude.max():.4f}]")

    assert wave.shape == torch.Size([32]), f"输出维度应为 32, 实际 {tuple(wave.shape)}"
    assert wave.norm > 0, "FFT 提取后范数应 > 0"

    # 多频信号
    multi_freq = np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 1000 * t)
    wave_multi = extractor.extract(multi_freq)
    print(f"  多频信号: norm={wave_multi.norm:.4f}")
    assert wave_multi.norm > 0

    print("  [PASS] FFTExtractor 测试通过\n")


def test_pitch_detector():
    """测试: 基频检测"""
    print("\n" + "=" * 60)
    print("测试: PitchDetector - 基频检测")
    print("=" * 60)

    detector = PitchDetector(sample_rate=16000, min_freq=50, max_freq=800)

    # 生成 440 Hz 正弦波
    t = np.linspace(0, 1, 16000)
    waveform = np.sin(2 * np.pi * 440 * t)
    wave = detector.detect(waveform)

    print(f"  输入: 440Hz 正弦波")
    print(f"  输出: shape={tuple(wave.shape)}")
    print(f"  振幅 (基频归一化, 置信度, 谐波性): {wave.amplitude.tolist()}")
    print(f"  相位: {wave.phase.tolist()}")

    assert wave.shape == torch.Size([3]), f"输出维度应为 3, 实际 {tuple(wave.shape)}"
    # 基频归一化值应在合理范围
    pitch_norm = float(wave.amplitude[0])
    confidence = float(wave.amplitude[1])
    print(f"  基频归一化: {pitch_norm:.4f}, 置信度: {confidence:.4f}")
    assert 0 <= pitch_norm <= 1, "基频归一化应在 [0, 1]"
    assert 0 <= confidence <= 1, "置信度应在 [0, 1]"

    # 静音
    silence = np.zeros(16000)
    wave_silence = detector.detect(silence)
    print(f"  静音: 基频={float(wave_silence.amplitude[0]):.4f}, 置信度={float(wave_silence.amplitude[1]):.4f}")

    print("  [PASS] PitchDetector 测试通过\n")


# ============================================================
# 文本感知测试
# ============================================================

def test_text_encoder():
    """测试: 文本编码为波张量"""
    print("\n" + "=" * 60)
    print("测试: TextEncoder - 文本编码为波张量")
    print("=" * 60)

    encoder = TextEncoder(wave_dim=64, embed_dim=32, seed=42)

    # 英文文本
    wave_en = encoder.encode("hello world")
    print(f"  英文: 'hello world' → shape={tuple(wave_en.shape)}, norm={wave_en.norm:.4f}")

    # 中文文本
    wave_cn = encoder.encode("你好世界")
    print(f"  中文: '你好世界' → shape={tuple(wave_cn.shape)}, norm={wave_cn.norm:.4f}")

    # 空文本
    wave_empty = encoder.encode("")
    print(f"  空文本: '' → shape={tuple(wave_empty.shape)}, norm={wave_empty.norm:.4f}")

    assert wave_en.shape == torch.Size([64]), f"输出维度应为 64, 实际 {tuple(wave_en.shape)}"
    assert wave_cn.shape == torch.Size([64])
    assert wave_empty.shape == torch.Size([64])

    # 不同文本应产生不同波张量
    wave_a = encoder.encode("happy")
    wave_b = encoder.encode("sad")
    diff = float(torch.sum(torch.abs(wave_a.amplitude - wave_b.amplitude)).detach())
    print(f"  'happy' vs 'sad' 振幅差: {diff:.4f}")
    assert diff > 0, "不同文本应产生不同编码"

    print("  [PASS] TextEncoder 测试通过\n")


def test_sentiment_extractor():
    """测试: 情感提取"""
    print("\n" + "=" * 60)
    print("测试: SentimentExtractor - 情感提取")
    print("=" * 60)

    extractor = SentimentExtractor(wave_dim=32)

    # 正面情感
    wave_pos = extractor.extract("I am very happy and joyful")
    print(f"  正面: 'I am very happy and joyful' → norm={wave_pos.norm:.4f}")

    # 负面情感
    wave_neg = extractor.extract("I feel sad and terrible")
    print(f"  负面: 'I feel sad and terrible' → norm={wave_neg.norm:.4f}")

    # 中性
    wave_neu = extractor.extract("The weather is cloudy")
    print(f"  中性: 'The weather is cloudy' → norm={wave_neu.norm:.4f}")

    # 中文正面
    wave_cn_pos = extractor.extract("我非常开心快乐")
    print(f"  中文正面: '我非常开心快乐' → norm={wave_cn_pos.norm:.4f}")

    # 中文负面
    wave_cn_neg = extractor.extract("我很难过悲伤")
    print(f"  中文负面: '我很难过悲伤' → norm={wave_cn_neg.norm:.4f}")

    assert wave_pos.shape == torch.Size([32]), f"输出维度应为 32"
    assert wave_neg.shape == torch.Size([32])

    # 正面和负面情感的相位应不同
    mean_phase_pos = float(torch.mean(wave_pos.phase).detach())
    mean_phase_neg = float(torch.mean(wave_neg.phase).detach())
    print(f"  正面平均相位: {mean_phase_pos:.4f}, 负面平均相位: {mean_phase_neg:.4f}")
    # 正面相位应较低 (接近0), 负面相位应较高 (接近π)
    assert mean_phase_pos < mean_phase_neg, "正面情感相位应 < 负面情感相位"

    print("  [PASS] SentimentExtractor 测试通过\n")


# ============================================================
# 触觉感知测试
# ============================================================

def test_tactile_encoder():
    """测试: 触觉数据编码"""
    print("\n" + "=" * 60)
    print("测试: TactileEncoder - 触觉数据编码")
    print("=" * 60)

    encoder = TactileEncoder(wave_dim=64)

    # 正常触觉数据
    pressure = np.array([50.0, 30.0, 70.0, 20.0])
    temperature = np.array([25.0, 30.0, 20.0, 35.0])
    vibration = np.array([0.1, 0.5, 0.2, 0.8])
    wave = encoder.encode(pressure, temperature, vibration)

    print(f"  输入: pressure={pressure}, temp={temperature}, vib={vibration}")
    print(f"  输出: shape={tuple(wave.shape)}, norm={wave.norm:.4f}")

    assert wave.shape == torch.Size([64]), f"输出维度应为 64, 实际 {tuple(wave.shape)}"
    assert wave.norm > 0, "触觉编码后范数应 > 0"

    # 高压力
    high_pressure = np.array([90.0, 95.0, 85.0, 100.0])
    wave_high = encoder.encode(high_pressure, temperature, vibration)
    print(f"  高压力: norm={wave_high.norm:.4f}")

    # 高压力应产生更大振幅
    mean_amp_low = float(torch.mean(wave.amplitude).detach())
    mean_amp_high = float(torch.mean(wave_high.amplitude).detach())
    print(f"  平均振幅: 正常={mean_amp_low:.4f}, 高压={mean_amp_high:.4f}")
    assert mean_amp_high > mean_amp_low, "高压力应产生更大振幅"

    print("  [PASS] TactileEncoder 测试通过\n")


def test_pressure_map():
    """测试: 压力分布编码"""
    print("\n" + "=" * 60)
    print("测试: PressureMap - 压力分布编码")
    print("=" * 60)

    pmap = PressureMap(target_dim=32, grid_size=(8, 8))

    # 均匀压力
    uniform = np.ones((8, 8)) * 50.0
    wave_uniform = pmap.encode(uniform)
    print(f"  均匀压力: shape={tuple(wave_uniform.shape)}, norm={wave_uniform.norm:.4f}")

    # 集中压力 (中心高)
    centered = np.zeros((8, 8))
    centered[3:5, 3:5] = 100.0
    wave_centered = pmap.encode(centered)
    print(f"  集中压力: shape={tuple(wave_centered.shape)}, norm={wave_centered.norm:.4f}")

    # 梯度压力
    gradient = np.tile(np.linspace(0, 100, 8), (8, 1))
    wave_gradient = pmap.encode(gradient)
    print(f"  梯度压力: shape={tuple(wave_gradient.shape)}, norm={wave_gradient.norm:.4f}")

    assert wave_uniform.shape == torch.Size([32]), f"输出维度应为 32"
    assert wave_centered.shape == torch.Size([32])
    assert wave_gradient.shape == torch.Size([32])

    # 梯度压力应有更大的相位变化 (因为有梯度)
    phase_var_uniform = float(torch.var(wave_uniform.phase).detach())
    phase_var_gradient = float(torch.var(wave_gradient.phase).detach())
    print(f"  相位方差: 均匀={phase_var_uniform:.4f}, 梯度={phase_var_gradient:.4f}")

    print("  [PASS] PressureMap 测试通过\n")


# ============================================================
# 多模态融合测试
# ============================================================

def test_modal_fusion():
    """测试: 多模态融合"""
    print("\n" + "=" * 60)
    print("测试: ModalFusion - 多模态融合 (vision + audio + text)")
    print("=" * 60)

    # 创建各模态波张量
    vision_wave = ComplexWaveTensor.random((64,), amplitude_dist="uniform")
    audio_wave = ComplexWaveTensor.random((48,), amplitude_dist="uniform")
    text_wave = ComplexWaveTensor.random((80,), amplitude_dist="uniform")

    modality_waves = {
        "vision": vision_wave,
        "audio": audio_wave,
        "text": text_wave,
    }

    # 测试不同融合方法
    for method in ["average", "weighted", "interference"]:
        fusion = ModalFusion(target_dim=64, method=method)
        result = fusion.fuse(modality_waves)

        print(f"\n  方法: {method}")
        print(f"    统一波: shape={tuple(result.unified_wave.shape)}, norm={result.unified_wave.norm:.4f}")
        print(f"    贡献: {result.contributions}")
        print(f"    置信度: {result.confidence_scores}")

        assert result.unified_wave.shape == torch.Size([64]), f"统一波维度应为 64"
        assert len(result.contributions) == 3, "应有 3 个模态贡献"
        assert abs(sum(result.contributions.values()) - 1.0) < 0.1, "贡献总和应接近 1"

    print("\n  [PASS] ModalFusion 测试通过\n")


def test_attention_fusion():
    """测试: 注意力加权融合"""
    print("\n" + "=" * 60)
    print("测试: AttentionFusion - 注意力加权融合")
    print("=" * 60)

    attention = AttentionFusion(target_dim=64, temperature=1.0)

    # 创建不同能量的模态
    high_energy = ComplexWaveTensor(
        amplitude=torch.ones(64) * 2.0,
        phase=torch.zeros(64),
    )
    low_energy = ComplexWaveTensor(
        amplitude=torch.ones(64) * 0.1,
        phase=torch.zeros(64),
    )
    medium_energy = ComplexWaveTensor(
        amplitude=torch.ones(64) * 1.0,
        phase=torch.zeros(64),
    )

    modality_waves = {
        "high": high_energy,
        "low": low_energy,
        "medium": medium_energy,
    }

    result = attention.fuse(modality_waves)

    print(f"  统一波: shape={tuple(result.unified_wave.shape)}, norm={result.unified_wave.norm:.4f}")
    print(f"  注意力权重: {result.contributions}")
    print(f"  置信度: {result.confidence_scores}")

    assert result.method == "attention", "方法应为 attention"
    assert result.unified_wave.shape == torch.Size([64])

    # 高能量模态应获得更高注意力权重
    high_weight = result.contributions.get("high", 0)
    low_weight = result.contributions.get("low", 0)
    print(f"  高能量权重: {high_weight:.4f}, 低能量权重: {low_weight:.4f}")
    assert high_weight > low_weight, "高能量模态应获得更高注意力权重"

    print("  [PASS] AttentionFusion 测试通过\n")


def test_confidence_weighting():
    """测试: 置信度加权融合"""
    print("\n" + "=" * 60)
    print("测试: ConfidenceWeighting - 置信度加权融合")
    print("=" * 60)

    cw = ConfidenceWeighting(target_dim=64, min_confidence=0.1)

    # 创建模态波张量
    wave_a = ComplexWaveTensor.random((64,))
    wave_b = ComplexWaveTensor.random((64,))
    wave_c = ComplexWaveTensor.random((64,))

    modality_waves = {
        "modality_a": wave_a,
        "modality_b": wave_b,
        "modality_c": wave_c,
    }

    # 手动指定置信度
    confidence_scores = {
        "modality_a": 0.9,
        "modality_b": 0.5,
        "modality_c": 0.1,  # 低于阈值
    }

    result = cw.fuse(modality_waves, confidence_scores=confidence_scores)

    print(f"  统一波: shape={tuple(result.unified_wave.shape)}, norm={result.unified_wave.norm:.4f}")
    print(f"  贡献: {result.contributions}")
    print(f"  置信度: {result.confidence_scores}")

    assert result.method == "confidence_weighting"
    assert result.unified_wave.shape == torch.Size([64])

    # 高置信度模态应有更大贡献
    contrib_a = result.contributions.get("modality_a", 0)
    contrib_b = result.contributions.get("modality_b", 0)
    print(f"  modality_a 贡献: {contrib_a:.4f}, modality_b 贡献: {contrib_b:.4f}")
    assert contrib_a > contrib_b, "高置信度模态应有更大贡献"

    # 自动估算置信度
    result_auto = cw.fuse(modality_waves)
    print(f"  自动估算置信度: {result_auto.confidence_scores}")
    assert len(result_auto.confidence_scores) == 3

    print("  [PASS] ConfidenceWeighting 测试通过\n")


# ============================================================
# 主入口
# ============================================================

def main():
    """运行所有感知测试"""
    print("\n" + "=" * 70)
    print("  WeaveSummer 多模态感知测试")
    print("=" * 70 + "\n")

    tests = [
        ("视觉 - 图像编码", test_visual_encoder),
        ("视觉 - 运动检测", test_motion_detector),
        ("音频 - 波形编码", test_audio_encoder),
        ("音频 - FFT提取", test_fft_extractor),
        ("音频 - 基频检测", test_pitch_detector),
        ("文本 - 文本编码", test_text_encoder),
        ("文本 - 情感提取", test_sentiment_extractor),
        ("触觉 - 触觉编码", test_tactile_encoder),
        ("触觉 - 压力分布", test_pressure_map),
        ("融合 - 多模态融合", test_modal_fusion),
        ("融合 - 注意力融合", test_attention_fusion),
        ("融合 - 置信度加权", test_confidence_weighting),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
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
