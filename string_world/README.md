# 弦理论模拟世界 (String World)

## 项目概述

弦理论模拟世界是一个基于弦理论的混沌模拟世界底层系统，通过量子化神经对实现波函数与拓扑数据分析 (TDA) 的深度集成，利用光脉冲通信机制在真空域外建立稳定、低延迟的通信网络。

### 核心特性

- **量子化神经对波函数**: 结合量子力学与神经网络的智能波函数管理
- **拓扑数据分析 (TDA)**: 基于代数拓扑的复杂数据分析
- **光脉冲通信**: 超快光脉冲量子通信协议
- **弦振动模拟**: 基于弦理论的振动模式模拟
- **混沌系统管理**: 动态平衡维护与自适应控制
- **自相似概率云**: 分形结构的概率分布生成

## 快速开始

### 安装依赖

```bash
cd string_world
pip install -r requirements.txt
```

### 基础示例

```python
from src.core import ComplexTensor, QuantumState

# 创建复数张量
tensor = ComplexTensor.random((2, 2))
print(f"张量范数：{tensor.norm()}")

# 创建量子态
ground = QuantumState.ground_state(n_levels=2)
excited = QuantumState.excited_state(n=1, n_levels=2)

# 创建叠加态
superposition = QuantumState.superposition(
    [ground, excited],
    coefficients=[1/np.sqrt(2), 1/np.sqrt(2)]
)

# 计算保真度
fidelity = ground.fidelity(excited)
print(f"保真度：{fidelity}")
```

## 项目结构

```
string_world/
├── src/
│   ├── core/           # 核心数据结构
│   ├── quantum/        # 量子化模块
│   ├── tda/           # TDA 模块
│   ├── comm/          # 通信模块
│   ├── string/        # 弦振动模块
│   ├── chaos/         # 混沌控制模块
│   └── viz/           # 可视化模块
├── tests/
│   ├── unit/          # 单元测试
│   └── integration/   # 集成测试
├── docs/              # 文档
├── examples/          # 示例代码
├── configs/           # 配置文件
├── requirements.txt   # 依赖清单
└── README.md         # 本文件
```

## 模块说明

### 1. 核心模块 (core)

提供基础数据结构：
- `ComplexTensor`: 复数张量，支持量子态表示
- `QuantumState`: 量子态类，支持叠加、纠缠
- `DensityMatrix`: 密度矩阵
- `MeasurementResult`: 测量结果

### 2. 量子化模块 (quantum)

实现量子化神经对与波函数引擎：
- `QuantumNeuralPair`: 量子神经对
- `WaveFunction`: 波函数表示与演化
- `SchrodingerSolver`: 薛定谔方程求解器
- `EntanglementManager`: 纠缠管理

### 3. TDA 模块 (tda)

拓扑数据分析：
- `PersistentHomology`: 持久同调计算
- `TopologicalFeature`: 拓扑特征提取
- `ManifoldAnalyzer`: 流形分析

### 4. 通信模块 (comm)

光脉冲通信协议：
- `LightPulse`: 光脉冲生成
- `VacuumChannel`: 真空通信通道
- `QuantumModulation`: 量子调制
- `NetworkRouter`: 网络路由

### 5. 弦振动模块 (string)

弦振动模拟：
- `StringVibration`: 弦振动
- `ResonanceMode`: 共振模式
- `ProbabilityCloud`: 概率云

### 6. 混沌控制模块 (chaos)

混沌系统管理：
- `DynamicEquilibrium`: 动态平衡
- `StateMonitor`: 状态监控
- `AdaptiveController`: 自适应控制

### 7. 可视化模块 (viz)

数据可视化：
- 2D/3D 可视化
- 交互式界面
- 实时渲染

## 配置

编辑 `configs/config.yaml` 文件配置系统参数：

```yaml
simulation:
  grid_size: [100, 100, 100]
  time_step: 1.0e-18
  total_time: 1.0e-15
  precision: "double"
  gpu_accelerate: true

quantum:
  planck_constant: 1.054571817e-34
  particle_mass: 9.10938356e-31

string:
  tension: 1.0e-7
  length: 1.0e-35
  boundary_conditions: "fixed"
```

## 测试

运行测试：

```bash
# 单元测试
pytest tests/unit/ -v

# 集成测试
pytest tests/integration/ -v

# 覆盖率测试
pytest --cov=src --cov-report=html
```

## 性能要求

- **计算性能**: GPU 加速比 >= 50x
- **通信性能**: 吞吐量 >= 10 Gbps, 延迟 < 1ms
- **数值精度**: 双精度浮点数，局部误差 < 10⁻⁸
- **实时性能**: 控制回路延迟 < 1ms, 采样率 >= 1 kHz

## 依赖项

核心依赖：
- NumPy >= 1.24
- SciPy >= 1.10
- PyTorch >= 2.0
- GUDHI >= 3.8
- Matplotlib >= 3.7

完整依赖清单见 `requirements.txt`

## 开发指南

### 代码风格

遵循 PEP 8 规范，使用类型注解：

```python
def calculate_energy(state: QuantumState, 
                    hamiltonian: ComplexTensor) -> float:
    """计算能量期望值"""
    return ...
```

### 提交代码

1. Fork 项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

### 代码质量检查

```bash
# 代码格式化
black src/ tests/

# 类型检查
mypy src/

# 代码检查
flake8 src/
pylint src/
```

## 文档

生成文档：

```bash
cd docs
sphinx-quickstart
sphinx-apidoc -o . ../src
make html
```

## 许可证

本项目采用 MIT 许可证

## 联系方式

- 项目主页：[GitHub 仓库]
- 问题反馈：[GitHub Issues]
- 邮件列表：[string-world@groups.io]

## 致谢

感谢所有贡献者和支持者！

---

**注意**: 这是一个科研性质的模拟系统，用于理论物理研究和教学演示。
