"""
文本/语言感知 — 将文本编码为波域张量

核心组件:
- TextEncoder: 文本 → 波张量
- SimpleTokenizer: 词级分词 + 词表
- EmbeddingLayer: token → 嵌入向量 → 波振幅
- SentimentExtractor: 关键词情感 → 波效价
- SemanticSimilarity: 文本嵌入余弦相似度
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass
import re
import hashlib

import torch

from wave_domain.core.wave_tensor import ComplexWaveTensor


def _numpy_to_wave(amplitude: np.ndarray, phase: np.ndarray) -> ComplexWaveTensor:
    """将 numpy 振幅/相位数组转换为 ComplexWaveTensor"""
    amp_tensor = torch.from_numpy(np.ascontiguousarray(amplitude)).float()
    phase_tensor = torch.from_numpy(np.ascontiguousarray(phase)).float()
    return ComplexWaveTensor(amplitude=amp_tensor, phase=phase_tensor)


# ───────── SimpleTokenizer ─────────

class SimpleTokenizer:
    """
    简单词级分词器

    支持:
    - 按空格/标点分词
    - 词表构建与查找
    - 特殊 token: <PAD>, <UNK>

    Args:
        max_vocab_size: 最大词表大小
        min_freq: 最小词频
    """

    PAD_TOKEN = "<PAD>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, max_vocab_size: int = 10000, min_freq: int = 1):
        self.max_vocab_size = max_vocab_size
        self.min_freq = min_freq
        self.token2id: Dict[str, int] = {}
        self.id2token: Dict[int, str] = {}
        self.word_freq: Dict[str, int] = {}
        self._built = False

        # 预留特殊 token
        self.token2id[self.PAD_TOKEN] = 0
        self.token2id[self.UNK_TOKEN] = 1
        self.id2token[0] = self.PAD_TOKEN
        self.id2token[1] = self.UNK_TOKEN

    def tokenize(self, text: str) -> List[str]:
        """
        分词: 小写化 + 按空格/标点分割

        Args:
            text: 输入文本

        Returns:
            token 列表
        """
        text = text.lower().strip()
        # 按非字母数字字符分割
        tokens = re.findall(r'[a-z\u4e00-\u9fff]+', text)
        return tokens

    def build_vocab(self, texts: List[str]):
        """
        从文本列表构建词表

        Args:
            texts: 文本列表
        """
        self.word_freq = {}
        for text in texts:
            tokens = self.tokenize(text)
            for token in tokens:
                self.word_freq[token] = self.word_freq.get(token, 0) + 1

        # 按频率排序
        sorted_words = sorted(self.word_freq.items(), key=lambda x: -x[1])

        # 添加到词表
        idx = len(self.token2id)
        for word, freq in sorted_words:
            if freq < self.min_freq:
                break
            if idx >= self.max_vocab_size:
                break
            if word not in self.token2id:
                self.token2id[word] = idx
                self.id2token[idx] = word
                idx += 1

        self._built = True

    def encode(self, text: str) -> List[int]:
        """
        编码文本为 token ID 列表

        Args:
            text: 输入文本

        Returns:
            token ID 列表
        """
        tokens = self.tokenize(text)
        return [self.token2id.get(t, self.token2id[self.UNK_TOKEN]) for t in tokens]

    def decode(self, ids: List[int]) -> str:
        """解码 token ID 列表为文本"""
        tokens = [self.id2token.get(i, self.UNK_TOKEN) for i in ids]
        return " ".join(tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.token2id)


# ───────── EmbeddingLayer ─────────

class EmbeddingLayer:
    """
    嵌入层: token ID → 嵌入向量 → 波振幅

    使用确定性哈希初始化嵌入矩阵。

    Args:
        vocab_size: 词表大小
        embed_dim: 嵌入维度
        seed: 随机种子
    """

    def __init__(self, vocab_size: int = 1000, embed_dim: int = 64, seed: int = 42):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        rng = np.random.RandomState(seed)
        self.embeddings = rng.randn(vocab_size, embed_dim) * 0.1

    def forward(self, token_ids: List[int]) -> np.ndarray:
        """
        前向传播: token IDs → 嵌入矩阵

        Args:
            token_ids: token ID 列表

        Returns:
            嵌入矩阵 (len(token_ids), embed_dim)
        """
        result = np.zeros((len(token_ids), self.embed_dim))
        for i, tid in enumerate(token_ids):
            if 0 <= tid < self.vocab_size:
                result[i] = self.embeddings[tid]
        return result

    def get_embedding(self, token_id: int) -> np.ndarray:
        """获取单个 token 的嵌入向量"""
        if 0 <= token_id < self.vocab_size:
            return self.embeddings[token_id].copy()
        return np.zeros(self.embed_dim)


# ───────── TextEncoder ─────────

class TextEncoder:
    """
    文本编码器: 文本 → 波张量

    流程: 分词 → 嵌入 → 平均池化 → 投影 → 波张量

    Args:
        wave_dim: 输出波维度
        embed_dim: 嵌入维度
        seed: 随机种子
    """

    def __init__(self, wave_dim: int = 128, embed_dim: int = 64, seed: int = 42):
        self.wave_dim = wave_dim
        self.embed_dim = embed_dim
        self.tokenizer = SimpleTokenizer()
        self.embedding = EmbeddingLayer(vocab_size=10000, embed_dim=embed_dim, seed=seed)
        rng = np.random.RandomState(seed + 1)
        self.proj_weight = rng.randn(wave_dim, embed_dim) * 0.01
        self.proj_bias = np.zeros(wave_dim)

    def encode(self, text: str) -> ComplexWaveTensor:
        """
        编码文本为波张量

        Args:
            text: 输入文本

        Returns:
            ComplexWaveTensor, shape (wave_dim,)
        """
        # 分词
        token_ids = self.tokenizer.encode(text)

        if not token_ids or all(tid <= 1 for tid in token_ids):
            # 空文本或全是 UNK，用哈希生成确定性编码
            h = hashlib.md5(text.encode()).hexdigest()
            values = np.array([int(h[i:i+2], 16) / 255.0 for i in range(0, min(len(h), self.wave_dim * 2), 2)])
            if len(values) < self.wave_dim:
                values = np.pad(values, (0, self.wave_dim - len(values)))
            amplitude = np.abs(values[:self.wave_dim])
            phase = np.where(values[:self.wave_dim] >= 0.5, np.pi, 0.0)
            return _numpy_to_wave(amplitude, phase)

        # 嵌入
        embeds = self.embedding.forward(token_ids)  # (n_tokens, embed_dim)

        # 平均池化
        pooled = np.mean(embeds, axis=0)  # (embed_dim,)

        # 投影
        projected = self.proj_weight @ pooled + self.proj_bias  # (wave_dim,)

        # 转为波张量
        amplitude = np.abs(projected)
        phase = np.where(projected >= 0, 0.0, np.pi)

        return _numpy_to_wave(amplitude, phase)


# ───────── SentimentExtractor ─────────

class SentimentExtractor:
    """
    情感提取器: 关键词情感 → 波效价

    基于关键词匹配提取情感极性:
    - 正面词 → 正相位 (0)
    - 负面词 → 负相位 (π)
    - 情感强度 → 振幅

    Args:
        wave_dim: 输出波维度
    """

    # 预定义情感词典
    POSITIVE_WORDS = {
        "happy", "good", "great", "excellent", "wonderful", "amazing", "love",
        "joy", "beautiful", "fantastic", "awesome", "nice", "best", "perfect",
        "开心", "快乐", "幸福", "美好", "优秀", "喜欢", "爱", "棒", "好", "赞",
    }

    NEGATIVE_WORDS = {
        "sad", "bad", "terrible", "awful", "horrible", "hate", "angry",
        "fear", "ugly", "worst", "poor", "fail", "pain", "suffer",
        "难过", "悲伤", "痛苦", "糟糕", "讨厌", "恨", "生气", "害怕", "差", "坏",
    }

    INTENSIFIERS = {
        "very", "extremely", "really", "so", "quite", "deeply",
        "非常", "特别", "极其", "很", "太", "超",
    }

    def __init__(self, wave_dim: int = 64):
        self.wave_dim = wave_dim

    def extract(self, text: str) -> ComplexWaveTensor:
        """
        提取文本情感并编码为波张量

        Args:
            text: 输入文本

        Returns:
            ComplexWaveTensor, shape (wave_dim,), 效价编码
        """
        text_lower = text.lower()
        tokens = re.findall(r'[a-z\u4e00-\u9fff]+', text_lower)

        positive_count = sum(1 for t in tokens if t in self.POSITIVE_WORDS)
        negative_count = sum(1 for t in tokens if t in self.NEGATIVE_WORDS)
        intensifier_count = sum(1 for t in tokens if t in self.INTENSIFIERS)

        total = positive_count + negative_count
        intensity_boost = 1.0 + 0.5 * intensifier_count

        if total == 0:
            # 中性情感
            valence = 0.0
            strength = 0.1
        else:
            valence = (positive_count - negative_count) / total  # [-1, 1]
            strength = min(1.0, total * 0.3 * intensity_boost)

        # 编码为波张量
        amplitude = np.full(self.wave_dim, strength)
        # 效价: 正面 → 相位 0, 负面 → 相位 π, 中性 → 相位 π/2
        base_phase = (1 - valence) / 2 * np.pi  # valence=1→0, valence=-1→π

        # 添加位置变化
        phase = base_phase + np.linspace(0, np.pi, self.wave_dim) * 0.1 * strength

        return _numpy_to_wave(amplitude, phase)


# ───────── SemanticSimilarity ─────────

class SemanticSimilarity:
    """
    语义相似度: 文本嵌入余弦相似度

    使用 TextEncoder 编码文本，计算余弦相似度。

    Args:
        embed_dim: 嵌入维度
        seed: 随机种子
    """

    def __init__(self, embed_dim: int = 64, seed: int = 42):
        self.encoder = TextEncoder(wave_dim=embed_dim, embed_dim=32, seed=seed)

    def similarity(self, text_a: str, text_b: str) -> float:
        """
        计算两段文本的语义相似度

        Args:
            text_a: 文本 A
            text_b: 文本 B

        Returns:
            余弦相似度 [-1, 1]
        """
        wave_a = self.encoder.encode(text_a)
        wave_b = self.encoder.encode(text_b)

        # 使用波函数的复数表示计算余弦相似度
        vec_a = wave_a.complex_data.detach().cpu().numpy()
        vec_b = wave_b.complex_data.detach().cpu().numpy()

        # 取实部
        vec_a_real = vec_a.real
        vec_b_real = vec_b.real

        # 余弦相似度
        dot = np.dot(vec_a_real, vec_b_real)
        norm_a = np.linalg.norm(vec_a_real)
        norm_b = np.linalg.norm(vec_b_real)

        if norm_a < 1e-10 or norm_b < 1e-10:
            return 0.0

        return float(dot / (norm_a * norm_b))

    def similarity_matrix(self, texts: List[str]) -> np.ndarray:
        """
        计算文本列表的相似度矩阵

        Args:
            texts: 文本列表

        Returns:
            相似度矩阵 (n, n)
        """
        n = len(texts)
        matrix = np.eye(n)
        for i in range(n):
            for j in range(i + 1, n):
                sim = self.similarity(texts[i], texts[j])
                matrix[i, j] = sim
                matrix[j, i] = sim
        return matrix
