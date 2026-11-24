# 先进计算物理平台文档

## 平台概述

先进计算物理平台（Advanced Computational Physics Platform）是一个集成了全息对偶计算、量子信息处理、云计算和机器学习增强的综合性物理计算框架。

### 核心特性

1. **全息对偶计算** - AdS/CFT 对应原理实现
2. **量子信息处理** - 纠缠熵、量子态层析成像
3. **机器学习增强** - 物理信息神经网络（PINN）
4. **云计算集成** - 分布式计算架构

---

## 安装指南

### 系统要求

- Python 3.8+
- NumPy 1.20+
- PyTorch 1.9+
- SciPy 1.7+

### 快速安装

```bash
# 克隆仓库
cd string_world

# 安装依赖
pip install numpy torch scipy

# 可选：GPU 加速
pip install cupy-cuda12x

# 可选：分布式计算
pip install mpi4py
```

### 验证安装

```bash
cd examples
python advanced_physics_platform.py
```

---

## 使用教程

### 1. 平台初始化

```python
from advanced_physics_platform import PlatformConfig, AdvancedPhysicsPlatform

# 创建配置
config = PlatformConfig(
    use_gpu=True,              # 启用 GPU 加速
    use_mpi=False,             # 启用 MPI
    precision='float64',       # 计算精度
    cloud_provider='local',    # 云服务商
    n_workers=4,               # 工作节点数
    max_memory_gb=16.0         # 最大内存
)

# 创建平台
platform = AdvancedPhysicsPlatform(config)
```

### 2. 全息对偶实验

#### Ryu-Takayanagi 纠缠熵

```python
# 计算 RT 纠缠熵
boundary_region = np.array([[0, 0, 0], [1, 0, 0]])

def bulk_metric(z, x):
    return 1.0

entropy = platform.holographic.compute_ryu_takayanagi_entropy(
    boundary_region, bulk_metric
)

print(f"RT 纠缠熵：{entropy:.6f}")
```

#### GKPW 关联子

```python
# 计算两点关联子
operators = ['scalar', 'scalar']
positions = [
    np.array([0, 0, 0, 0]),
    np.array([1, 0, 0, 0])
]

correlator = platform.holographic.compute_gkpW_correlator(
    operators, positions
)

print(f"两点关联子：{correlator:.6f}")
```

### 3. 量子信息实验

#### Bell 态纠缠熵

```python
# 创建 Bell 态
state = platform.quantum_info.create_quantum_state('bell')

# 计算纠缠熵
entropy = platform.quantum_info.compute_entanglement_entropy(state, [0])

print(f"Bell 态纠缠熵：{entropy:.6f}")
print(f"理论值：ln(2) = {np.log(2):.6f}")
```

#### 量子态层析成像

```python
# 模拟测量
measurements = {
    'Z': np.array([100, 0]),
    'X': np.array([50, 50]),
    'Y': np.array([50, 50])
}

# 重构量子态
reconstructed = platform.quantum_info.quantum_state_tomography(
    measurements, method='mle'
)

print(f"重构密度矩阵:\n{reconstructed}")
```

### 4. 机器学习实验

#### 函数逼近

```python
# 运行函数逼近实验
result = platform.run_ml_experiment('function_approximation')

print(f"训练历史：{result['training_history']['loss']}")
print(f"最终损失：{result['final_loss']:.6e}")
```

#### 自定义 PINN 模型

```python
import torch
import torch.nn as nn

# 创建 PINN 模型
model = platform.ml_simulator.create_pinn(
    input_dim=2,
    output_dim=1,
    hidden_layers=[50, 50, 50]
)

# 定义 PDE 算符
def pde_operator(x, u, gradients):
    # 示例：Laplace 方程
    return torch.sum(gradients**2, dim=1, keepdim=True)

# 准备数据
domain_points = np.random.rand(1000, 2).astype(np.float64)
boundary_points = np.array([[0, 0], [1, 1]])

# 训练
history = platform.ml_simulator.train_pinn(
    pde_operator=pde_operator,
    domain_points=domain_points,
    boundary_points=boundary_points,
    n_epochs=1000
)
```

---

## API 参考

### PlatformConfig

配置类，控制平台行为。

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| use_gpu | bool | True | 启用 GPU 加速 |
| use_mpi | bool | False | 启用 MPI |
| precision | str | 'float64' | 计算精度 ('float32' 或 'float64') |
| cloud_provider | str | 'aws' | 云服务商 ('aws', 'azure', 'gcp', 'local') |
| n_workers | int | 4 | 工作节点数 |
| max_memory_gb | float | 16.0 | 最大内存 (GB) |
| ml_backend | str | 'pytorch' | ML 后端 ('pytorch', 'tensorflow') |
| model_type | str | 'pinn' | 模型类型 ('pinn', 'cnn', 'transformer') |

### HolographicDuality

全息对偶计算引擎。

#### compute_ryu_takayanagi_entropy

计算 Ryu-Takayanagi 纠缠熵。

```python
def compute_ryu_takayanagi_entropy(
    boundary_region: np.ndarray,
    bulk_metric: Callable
) -> float
```

**参数**:
- `boundary_region`: 边界区域定义 (n×3 数组)
- `bulk_metric`: 体空间度规函数

**返回**: 纠缠熵 (float)

**公式**: S = Area(γ_A) / (4G_N)

#### compute_gkpW_correlator

计算 GKPW 关联子。

```python
def compute_gkpW_correlator(
    operators: List[str],
    positions: List[np.ndarray]
) -> complex
```

**参数**:
- `operators`: 算符列表
- `positions`: 位置列表

**返回**: 关联子值 (复数)

**公式**: ⟨O(x₁)O(x₂)...⟩ = δⁿZ_CFT / δφ₀(x₁)...

### QuantumInformationProcessor

量子信息处理器。

#### create_quantum_state

创建量子态。

```python
def create_quantum_state(
    state_type: str = 'bell',
    parameters: Dict[str, float] = None
) -> np.ndarray
```

**支持的态类型**:
- `'bell'`: Bell 态
- `'ghz'`: GHZ 态
- `'w'`: W 态
- `'random'`: 随机纯态

#### compute_entanglement_entropy

计算纠缠熵。

```python
def compute_entanglement_entropy(
    state: np.ndarray,
    subsystem: List[int]
) -> float
```

**参数**:
- `state`: 量子态矢量
- `subsystem`: 子系统索引列表

**返回**: von Neumann 熵

**公式**: S = -Tr(ρ_A log ρ_A)

#### quantum_state_tomography

量子态层析成像。

```python
def quantum_state_tomography(
    measurements: Dict[str, np.ndarray],
    method: str = 'mle'
) -> np.ndarray
```

**支持的方法**:
- `'mle'`: 最大似然估计
- `'linear'`: 线性反演

### MLPhysicsSimulator

机器学习物理模拟器。

#### create_pinn

创建物理信息神经网络。

```python
def create_pinn(
    input_dim: int = 2,
    output_dim: int = 1,
    hidden_layers: List[int] = None
) -> PhysicsInformedNeuralNetwork
```

#### train_pinn

训练 PINN 模型。

```python
def train_pinn(
    pde_operator: Callable,
    domain_points: np.ndarray,
    boundary_points: np.ndarray,
    initial_points: np.ndarray = None,
    n_epochs: int = 10000
) -> Dict[str, List[float]]
```

**返回**: 训练历史字典
- `'loss'`: 总损失
- `'pde_loss'`: PDE 残差损失
- `'boundary_loss'`: 边界条件损失

---

## 实验示例

### 示例 1: AdS/CFT 对应验证

```python
"""验证 AdS/CFT 对应原理"""
import numpy as np
from advanced_physics_platform import PlatformConfig, AdvancedPhysicsPlatform

config = PlatformConfig()
platform = AdvancedPhysicsPlatform(config)

# 计算不同距离的关联子
distances = np.linspace(0.1, 2.0, 20)
correlators = []

for d in distances:
    operators = ['scalar', 'scalar']
    positions = [np.array([0, 0, 0, 0]), np.array([d, 0, 0, 0])]
    correlator = platform.holographic.compute_gkpW_correlator(operators, positions)
    correlators.append(correlator)

# 验证标度律：⟨O(x)O(y)⟩ ∝ 1/|x-y|^(2Δ)
import matplotlib.pyplot as plt

plt.loglog(distances, correlators, 'o-', label='Numerical')
plt.loglog(distances, 1/distances**8, '--', label='1/r^8 (Δ=4)')
plt.xlabel('Distance')
plt.ylabel('Correlator')
plt.legend()
plt.show()
```

### 示例 2: 量子纠缠分析

```python
"""分析不同量子态的纠缠特性"""
import numpy as np
from advanced_physics_platform import PlatformConfig, AdvancedPhysicsPlatform

config = PlatformConfig()
platform = AdvancedPhysicsPlatform(config)

# 创建不同类型的量子态
states = {
    'Bell': platform.quantum_info.create_quantum_state('bell'),
    'GHZ': platform.quantum_info.create_quantum_state('ghz'),
    'W': platform.quantum_info.create_quantum_state('w')
}

# 计算纠缠熵
for name, state in states.items():
    entropy = platform.quantum_info.compute_entanglement_entropy(state, [0])
    print(f"{name}态纠缠熵：{entropy:.6f}")
```

### 示例 3: PINN 求解波动方程

```python
"""使用 PINN 求解一维波动方程"""
import numpy as np
import torch
from advanced_physics_platform import PlatformConfig, MLPhysicsSimulator

config = PlatformConfig(use_gpu=False)
ml_simulator = MLPhysicsSimulator(config)

# 创建模型
model = ml_simulator.create_pinn(input_dim=2, output_dim=1)

# 定义波动方程算符：∂²u/∂t² - c²∂²u/∂x² = 0
def wave_equation(x, u, gradients):
    # 简化实现
    return u

# 生成数据
n_points = 1000
x_domain = np.random.rand(n_points, 2).astype(np.float64)  # (x, t)
x_boundary = np.array([[0, 0], [1, 0], [0, 1], [1, 1]]).astype(np.float64)

# 训练
history = ml_simulator.train_pinn(
    pde_operator=wave_equation,
    domain_points=x_domain,
    boundary_points=x_boundary,
    n_epochs=5000
)

# 可视化训练历史
import matplotlib.pyplot as plt

plt.semilogy(history['loss'], label='Total Loss')
plt.semilogy(history['pde_loss'], '--', label='PDE Loss')
plt.semilogy(history['boundary_loss'], ':', label='Boundary Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()
```

---

## 性能优化

### GPU 加速

启用 GPU 加速：

```python
config = PlatformConfig(use_gpu=True)
```

验证 GPU 可用：

```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU count: {torch.cuda.device_count()}")
```

### 并行计算

使用 MPI 并行：

```python
config = PlatformConfig(use_mpi=True, n_workers=8)
```

### 精度控制

使用混合精度加速：

```python
config = PlatformConfig(precision='float32')  # 单精度
```

---

## 故障排除

### 常见问题

**Q: GPU 不可用**
```python
# 检查 CUDA 安装
import torch
print(torch.cuda.is_available())

# 如果没有 GPU，使用 CPU
config = PlatformConfig(use_gpu=False)
```

**Q: MPI 初始化失败**
```python
# 检查 MPI 安装
try:
    from mpi4py import MPI
    print("MPI available")
except ImportError:
    print("MPI not available, using multiprocessing fallback")
```

**Q: 内存不足**
```python
# 减少计算规模
config = PlatformConfig(max_memory_gb=8.0)

# 或使用更低精度
config = PlatformConfig(precision='float32')
```

---

## 引用

如果您在研究中使用了本平台，请引用：

```bibtex
@software{AdvancedPhysicsPlatform2026,
  title = {先进计算物理平台},
  author = {弦理论模拟世界项目组},
  year = {2026},
  url = {https://github.com/your-repo/string_world}
}
```

---

## 许可证

MIT License

---

## 联系方式

- 项目主页：https://github.com/your-repo/string_world
- 问题反馈：https://github.com/your-repo/string_world/issues

---

*文档版本：v1.0*  
*最后更新：2026-04-14*
