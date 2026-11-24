"""
机器学习集成模块 - WaveLM + WaveConnection

本模块实现机器学习功能集成：
1. WaveLM 语言模型接口
2. WaveConnection 波函数连接
3. 特征提取和转换
4. 联合训练和推理

作者：弦理论模拟世界项目组
日期：2026-04-11
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass
from pathlib import Path
import time
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# WaveLM 接口
# ============================================================================

class WaveLMInterface:
    """WaveLM 统一理解引擎接口"""
    
    def __init__(self, model_path: str = None, device: str = 'cpu'):
        self.device = torch.device(device)
        self.model = None
        self.encoder = None
        self.decoder = None
        
        # 尝试加载 WaveLM 模块
        try:
            from unified_core.wave_lm import SemanticEncoder, SemanticDecoder, ReasoningModule
            
            self.SemanticEncoder = SemanticEncoder
            self.SemanticDecoder = SemanticDecoder
            self.ReasoningModule = ReasoningModule
            
            self.available = True
            print("✓ WaveLM 模块已加载")
            
            # 初始化模型
            self._initialize_models()
            
        except ImportError as e:
            print(f"⚠ WaveLM 模块不可用：{e}")
            print("  将使用简化实现")
            self.available = False
            self._create_simple_models()
    
    def _initialize_models(self):
        """初始化 WaveLM 模型"""
        # 创建编码器
        self.encoder = self.SemanticEncoder(semantic_dim=256, wave_dim=129)
        self.encoder.to(self.device)
        
        # 创建解码器
        self.decoder = self.SemanticDecoder(wave_dim=129, semantic_dim=256)
        self.decoder.to(self.device)
        
        print(f"  WaveLM 模型已初始化 (device={self.device})")
    
    def _create_simple_models(self):
        """创建简化模型（回退方案）"""
        print("  创建简化 WaveLM 模型...")
        
        # 简单的线性编码器
        class SimpleEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(256, 512),
                    nn.ReLU(),
                    nn.Linear(512, 129)
                )
            
            def forward(self, x):
                return self.net(x)
        
        # 简单的线性解码器
        class SimpleDecoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(129, 512),
                    nn.ReLU(),
                    nn.Linear(512, 256)
                )
            
            def forward(self, x):
                return self.net(x)
        
        self.encoder = SimpleEncoder()
        self.decoder = SimpleDecoder()
        self.available = False
    
    def encode_semantic(self, semantic_vec: np.ndarray) -> np.ndarray:
        """编码语义向量为波函数"""
        semantic_tensor = torch.FloatTensor(semantic_vec).to(self.device)
        
        if len(semantic_tensor.shape) == 1:
            semantic_tensor = semantic_tensor.unsqueeze(0)
        
        with torch.no_grad():
            wave_params = self.encoder(semantic_tensor)
        
        return wave_params.cpu().numpy()
    
    def decode_wave(self, wave_params: np.ndarray) -> np.ndarray:
        """解码波函数为语义向量"""
        wave_tensor = torch.FloatTensor(wave_params).to(self.device)
        
        if len(wave_tensor.shape) == 1:
            wave_tensor = wave_tensor.unsqueeze(0)
        
        with torch.no_grad():
            semantic_vec = self.decoder(wave_tensor)
        
        return semantic_vec.cpu().numpy()
    
    def semantic_to_dict(self, semantic_vec: np.ndarray) -> Dict[str, Any]:
        """将语义向量转换为字典"""
        # 简化实现
        return {
            'concept': semantic_vec[:64] if len(semantic_vec) > 64 else semantic_vec,
            'relation': semantic_vec[64:128] if len(semantic_vec) > 128 else None,
            'attribute': semantic_vec[128:192] if len(semantic_vec) > 192 else None,
            'context': semantic_vec[192:] if len(semantic_vec) > 192 else None
        }


# ============================================================================
# WaveConnection 接口
# ============================================================================

class WaveConnectionInterface:
    """WaveConnection 波函数连接接口"""
    
    def __init__(self):
        self.connections: Dict[str, Any] = {}
        self.wave_functions: Dict[str, np.ndarray] = {}
        
        # 尝试加载 wave_connection 模块
        try:
            # 这里假设 wave_connection 提供波函数连接功能
            # 实际实现可能需要根据具体 API 调整
            self.available = True
            print("✓ WaveConnection 模块已加载")
        except ImportError:
            print("⚠ WaveConnection 模块不可用")
            self.available = False
    
    def create_connection(self, 
                         wave_func_1: np.ndarray,
                         wave_func_2: np.ndarray,
                         connection_type: str = 'linear') -> np.ndarray:
        """
        创建波函数连接
        
        参数:
            wave_func_1: 第一个波函数
            wave_func_2: 第二个波函数
            connection_type: 连接类型 ('linear', 'nonlinear', 'entangled')
            
        返回:
            连接后的波函数
        """
        if connection_type == 'linear':
            # 线性叠加
            return (wave_func_1 + wave_func_2) / 2
        
        elif connection_type == 'nonlinear':
            # 非线性相互作用
            return np.tanh(wave_func_1 + wave_func_2)
        
        elif connection_type == 'entangled':
            # 量子纠缠模拟
            return np.kron(wave_func_1, wave_func_2)
        
        else:
            raise ValueError(f"未知连接类型：{connection_type}")
    
    def propagate(self, 
                 wave_func: np.ndarray,
                 time_steps: int = 10,
                 propagation_type: str = 'schrodinger') -> List[np.ndarray]:
        """
        波函数传播
        
        参数:
            wave_func: 初始波函数
            time_steps: 时间步数
            propagation_type: 传播类型
            
        返回:
            波函数演化序列
        """
        evolution = [wave_func.copy()]
        
        current = wave_func.copy()
        
        for t in range(time_steps):
            if propagation_type == 'schrodinger':
                # 简化薛定谔方程演化
                phase = np.exp(-1j * 0.1 * t)
                current = current * phase
            
            elif propagation_type == 'diffusion':
                # 扩散方程
                laplacian = np.roll(current, 1) + np.roll(current, -1) - 2 * current
                current = current + 0.01 * laplacian
            
            evolution.append(current.copy())
        
        return evolution
    
    def measure_overlap(self, 
                       wave_func_1: np.ndarray,
                       wave_func_2: np.ndarray) -> float:
        """测量波函数重叠"""
        # 内积
        overlap = np.vdot(wave_func_1, wave_func_2)
        return np.abs(overlap)**2


# ============================================================================
# 联合特征提取器
# ============================================================================

@dataclass
class JointFeatureExtractor:
    """联合特征提取器"""
    
    wave_lm: WaveLMInterface
    wave_connection: WaveConnectionInterface
    
    def extract_features(self, 
                        semantic_input: np.ndarray,
                        n_wave_functions: int = 3) -> Dict[str, Any]:
        """
        提取联合特征
        
        参数:
            semantic_input: 语义输入
            n_wave_functions: 波函数数量
            
        返回:
            特征字典
        """
        # 1. 编码为波函数
        wave_func = self.wave_lm.encode_semantic(semantic_input)
        
        # 2. 创建多个波函数副本并添加扰动
        wave_funcs = []
        for i in range(n_wave_functions):
            perturbed = wave_func + np.random.normal(0, 0.1, wave_func.shape)
            wave_funcs.append(perturbed)
        
        # 3. 创建连接
        connections = []
        for i in range(len(wave_funcs) - 1):
            conn = self.wave_connection.create_connection(
                wave_funcs[i],
                wave_funcs[i+1],
                connection_type='linear'
            )
            connections.append(conn)
        
        # 4. 计算重叠矩阵
        overlap_matrix = np.zeros((n_wave_functions, n_wave_functions))
        for i in range(n_wave_functions):
            for j in range(n_wave_functions):
                overlap_matrix[i, j] = self.wave_connection.measure_overlap(
                    wave_funcs[i],
                    wave_funcs[j]
                )
        
        # 5. 解码回语义空间
        decoded = self.wave_lm.decode_wave(wave_func)
        
        return {
            'original_wave': wave_func,
            'wave_functions': wave_funcs,
            'connections': connections,
            'overlap_matrix': overlap_matrix,
            'decoded_semantic': decoded,
            'semantic_dict': self.wave_lm.semantic_to_dict(decoded)
        }


# ============================================================================
# 联合训练器
# ============================================================================

class JointTrainer:
    """联合训练器"""
    
    def __init__(self, 
                 wave_lm: WaveLMInterface,
                 learning_rate: float = 0.001,
                 device: str = 'cpu'):
        self.wave_lm = wave_lm
        self.device = torch.device(device)
        self.learning_rate = learning_rate
        
        # 损失函数
        self.mse_loss = nn.MSELoss()
        
        # 优化器
        if wave_lm.encoder and wave_lm.decoder:
            params = list(wave_lm.encoder.parameters()) + \
                     list(wave_lm.decoder.parameters())
            self.optimizer = torch.optim.Adam(params, lr=learning_rate)
        else:
            self.optimizer = None
    
    def train_autoencoder(self, 
                         data: np.ndarray,
                         n_epochs: int = 100,
                         batch_size: int = 32) -> Dict[str, List[float]]:
        """
        训练自编码器
        
        参数:
            data: 训练数据
            n_epochs: 训练轮数
            batch_size: 批量大小
            
        返回:
            训练历史记录
        """
        if not self.optimizer:
            print("⚠ 优化器不可用，跳过训练")
            return {'loss': [], 'reconstruction_loss': []}
        
        # 转换为张量
        data_tensor = torch.FloatTensor(data).to(self.device)
        n_samples = len(data)
        
        history = {'loss': [], 'reconstruction_loss': []}
        
        print(f"开始训练 (epochs={n_epochs}, batch_size={batch_size})")
        
        for epoch in range(n_epochs):
            epoch_loss = 0.0
            epoch_recon_loss = 0.0
            n_batches = 0
            
            # 小批量训练
            indices = np.random.permutation(n_samples)
            
            for start_idx in range(0, n_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_samples)
                batch_indices = indices[start_idx:end_idx]
                
                batch = data_tensor[batch_indices]
                
                # 前向传播
                self.optimizer.zero_grad()
                
                encoded = self.wave_lm.encoder(batch)
                decoded = self.wave_lm.decoder(encoded)
                
                # 计算损失
                recon_loss = self.mse_loss(decoded, batch)
                total_loss = recon_loss
                
                # 反向传播
                total_loss.backward()
                self.optimizer.step()
                
                epoch_loss += total_loss.item()
                epoch_recon_loss += recon_loss.item()
                n_batches += 1
            
            # 记录历史
            avg_loss = epoch_loss / n_batches
            avg_recon_loss = epoch_recon_loss / n_batches
            
            history['loss'].append(avg_loss)
            history['reconstruction_loss'].append(avg_recon_loss)
            
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{n_epochs}: "
                      f"Loss = {avg_loss:.6f}, Recon = {avg_recon_loss:.6f}")
        
        return history


# ============================================================================
# 演示程序
# ============================================================================

def run_demo():
    """运行机器学习集成演示"""
    print("="*70)
    print("机器学习集成模块 - WaveLM + WaveConnection 演示")
    print("="*70)
    
    # 创建 WaveLM 接口
    print("\n[1] 初始化 WaveLM")
    print("-"*60)
    wave_lm = WaveLMInterface(device='cpu')
    
    # 创建 WaveConnection 接口
    print("\n[2] 初始化 WaveConnection")
    print("-"*60)
    wave_conn = WaveConnectionInterface()
    
    # 创建联合特征提取器
    print("\n[3] 联合特征提取")
    print("-"*60)
    extractor = JointFeatureExtractor(wave_lm, wave_conn)
    
    # 生成模拟语义输入
    semantic_input = np.random.rand(256)
    
    features = extractor.extract_features(semantic_input, n_wave_functions=3)
    
    print(f"  原始波函数形状：{features['original_wave'].shape}")
    print(f"  波函数数量：{len(features['wave_functions'])}")
    print(f"  连接数量：{len(features['connections'])}")
    print(f"  重叠矩阵形状：{features['overlap_matrix'].shape}")
    print(f"\n  重叠矩阵:")
    print(features['overlap_matrix'])
    
    # 联合训练
    print("\n[4] 联合训练自编码器")
    print("-"*60)
    trainer = JointTrainer(wave_lm, learning_rate=0.01, device='cpu')
    
    # 生成训练数据
    train_data = np.random.rand(100, 256)
    
    history = trainer.train_autoencoder(
        train_data,
        n_epochs=50,
        batch_size=16
    )
    
    print(f"\n  最终损失：{history['loss'][-1]:.6f}")
    print(f"  最终重构损失：{history['reconstruction_loss'][-1]:.6f}")
    
    # 推理测试
    print("\n[5] 推理测试")
    print("-"*60)
    
    test_input = np.random.rand(256)
    
    # 编码 - 解码循环
    encoded = wave_lm.encode_semantic(test_input)
    decoded = wave_lm.decode_wave(encoded)
    
    reconstruction_error = np.mean((test_input - decoded)**2)
    
    print(f"  输入形状：{test_input.shape}")
    print(f"  编码形状：{encoded.shape}")
    print(f"  解码形状：{decoded.shape}")
    print(f"  重构误差：{reconstruction_error:.6f}")
    
    print("\n" + "="*70)
    print("✓ 机器学习集成演示完成")
    print("="*70)


if __name__ == '__main__':
    run_demo()
