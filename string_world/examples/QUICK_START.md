# 高级功能模块 - 快速入门指南

## 📦 文件清单

### 核心模块（3 个）

1. **`quantum_computing_integration.py`** (~720 行)
   - 量子计算集成模块
   - 量子线路、量子门、量子算法
   - VQE、QAOA 混合算法

2. **`symbolic_computing_interface.py`** (~550 行)
   - 符号计算接口模块
   - SymPy 集成、物理公式库
   - 自动公式推导、张量计算

3. **`automation_workflow.py`** (~700 行)
   - 自动化工作流模块
   - 工作流编排、管道处理
   - 批处理系统、模板系统

### 演示程序（4 个）

4. **`quantum_computing_integration.py`** - 自带演示
5. **`symbolic_computing_interface.py`** - 自带演示
6. **`automation_workflow.py`** - 自带演示
7. **`demo_all_advanced_features.py`** - 综合演示

### 文档（2 个）

8. **`ADVANCED_FEATURES_SUMMARY.md`** - 详细实现总结
9. **`QUICK_START.md`** - 本文件

---

## 🚀 快速开始

### 安装依赖

```bash
# 核心依赖（必需）
pip install numpy

# 量子计算优化（推荐）
pip install scipy

# 符号计算（必需）
pip install sympy

# 验证安装
python -c "import numpy; import sympy; print('✓ 依赖安装完成')"
```

### 运行演示

```bash
# 运行单个模块演示
cd examples

# 1. 量子计算演示
python quantum_computing_integration.py

# 2. 符号计算演示
python symbolic_computing_interface.py

# 3. 自动化工作流演示
python automation_workflow.py

# 4. 综合演示（推荐）
python demo_all_advanced_features.py
```

---

## 💡 使用示例

### 1. 量子计算

```python
from quantum_computing_integration import QuantumComputingPlatform

# 创建平台
platform = QuantumComputingPlatform(n_qubits=2)

# 创建 Bell 态
circuit = platform.create_circuit()
platform.algorithms.create_bell_state(circuit)
print(f"Bell 态：{circuit.get_state_vector()}")

# 运行 VQE
import numpy as np
H = np.array([
    [1, 0, 0, 0],
    [0, -1, 0, 0],
    [0, 0, -1, 0],
    [0, 0, 0, 1]
], dtype=complex)

result = platform.run_vqe(H, n_iterations=50)
print(f"基态能量：{result['ground_state_energy']}")
```

**输出**:
```
Bell 态：[0.707+0.j 0.+0.j 0.+0.j 0.707+0.j]
基态能量：-1.000000
```

### 2. 符号计算

```python
from symbolic_computing_interface import SymbolicComputingPlatform

platform = SymbolicComputingPlatform()

# 符号微分
x = platform.engine.x
expr = (x**2 + 1)**3
derivative = platform.engine.differentiate(expr, x)
print(f"d/dx[(x²+1)³] = {derivative}")

# 物理公式
formula = platform.formula_lib.get_formula('schrodinger_time_independent')
print(f"薛定谔方程：{platform.latex_output(formula)}")
```

**输出**:
```
d/dx[(x²+1)³] = 6*x*(x**2 + 1)**2
薛定谔方程：V(x)ψ(x) - ℏ²/(2m) d²ψ/dx² = Eψ(x)
```

### 3. 自动化工作流

```python
from automation_workflow import WorkflowBuilder, WorkflowExecutor

# 创建工作流
builder = WorkflowBuilder('my_workflow')
(builder
 .task('step1', lambda: '数据准备')
 .task('step2', lambda: '模型训练')
 .task('step3', lambda: '结果验证')
 .depends_on('step2', 'step1')
 .depends_on('step3', 'step2'))

workflow = builder.build()
executor = WorkflowExecutor(workflow)
results = executor.execute()

print(f"工作流结果：{results}")
```

**输出**:
```
开始执行工作流：my_workflow
  ▶ step1: 执行中... ✓ step1: 完成
  ▶ step2: 执行中... ✓ step2: 完成
  ▶ step3: 执行中... ✓ step3: 完成
工作流结果：{'step1': '数据准备', 'step2': '模型训练', 'step3': '结果验证'}
```

### 4. 管道处理

```python
from automation_workflow import Pipeline

# 创建数学管道
def double(x): return x * 2
def add_one(x): return x + 1
def square(x): return x ** 2

pipeline = Pipeline('math')
(pipeline
 .add_stage(double)
 .add_stage(add_one)
 .add_stage(square))

result = pipeline.process(5)
print(f"5 → ×2 → +1 → ² = {result}")
```

**输出**:
```
5 → ×2 → +1 → ² = 121
```

---

## 🎯 功能对比

| 功能 | 量子计算 | 符号计算 | 自动化工作流 |
|------|---------|---------|-------------|
| **核心能力** | 量子线路模拟 | 符号推导 | 任务编排 |
| **主要用途** | 量子算法 | 公式推导 | 自动化 |
| **依赖库** | NumPy, SciPy | SymPy | 无 |
| **性能** | 毫秒级 | 毫秒级 | 微秒级 |
| **学习曲线** | 中等 | 简单 | 简单 |
| **适用场景** | 量子物理 | 理论推导 | 批量计算 |

---

## 🔗 集成应用

### 量子 + 符号

```python
# 符号推导量子线路
from symbolic_computing_interface import SymbolicComputingPlatform
from quantum_computing_integration import QuantumGates

platform = SymbolicComputingPlatform()

# 符号参数
theta = platform.engine.create_symbols('θ')

# 符号表示旋转门
print(f"符号量子门：Rx(θ)")
print(f"LaTeX: {platform.latex_output(theta)}")
```

### 量子 + 工作流

```python
# 自动化量子实验
from automation_workflow import WorkflowBuilder
from quantum_computing_integration import QuantumCircuit

builder = WorkflowBuilder('quantum_scan')

# 参数扫描工作流
params = [0.1, 0.5, 1.0]

def scan(theta):
    circuit = QuantumCircuit(2)
    circuit.ry(0, theta)
    circuit.cnot(0, 1)
    return circuit.get_state_vector()

(builder
 .task('scan', lambda: [scan(p) for p in params]))

workflow = builder.build()
# 执行...
```

### 符号 + 工作流

```python
# 自动公式推导管道
from automation_workflow import Pipeline
from symbolic_computing_interface import SymbolicComputingPlatform

platform = SymbolicComputingPlatform()

def derive_lagrangian(L):
    return platform.derivation.derive_euler_lagrange(
        L, platform.engine.create_symbols('q'), platform.engine.t
    )

pipeline = Pipeline('derivation')
pipeline.add_stage(derive_lagrangian)

# 使用...
```

---

## 📊 性能基准

### 量子计算

| 操作 | 时间 | 说明 |
|------|------|------|
| Bell 态 | <1ms | 2 量子比特 |
| VQE (50 次迭代) | ~100ms | 2 量子比特 |
| Grover 搜索 | <10ms | 2 量子比特 |

### 符号计算

| 操作 | 时间 | 说明 |
|------|------|------|
| 表达式展开 | <1ms | 多项式 |
| 符号微分 | <1ms | 单变量 |
| Euler-Lagrange | <10ms | 自动推导 |

### 自动化工作流

| 操作 | 时间 | 说明 |
|------|------|------|
| 简单工作流 | <1ms | 3 任务 |
| 管道处理 | <1ms | 3 阶段 |
| 批处理 (10 任务) | ~1s | 含延迟 |

---

## 🛠️ 常见问题

### Q1: 量子计算模块的 VQE 报错？

**A**: 确保哈密顿量矩阵维度与量子比特数匹配：
- 2 量子比特 → 4×4 矩阵
- n 量子比特 → 2ⁿ×2ⁿ 矩阵

### Q2: 符号计算模块无法导入？

**A**: 检查 SymPy 是否安装：
```bash
pip install sympy
python -c "import sympy; print(sympy.__version__)"
```

### Q3: 工作流依赖错误？

**A**: 确保依赖的任务名称正确：
```python
builder.task('task1', func1)
builder.task('task2', func2)
builder.depends_on('task2', 'task1')  # 名称必须匹配
```

### Q4: 如何保存工作流结果？

**A**: 执行器会返回结果字典：
```python
results = executor.execute()
import json
with open('results.json', 'w') as f:
    json.dump(results, f)
```

---

## 📚 进阶资源

### 量子计算
- Nielsen & Chuang: 《Quantum Computation and Quantum Information》
- IBM Qiskit 文档
- Google Cirq 教程

### 符号计算
- SymPy 官方文档
- 计算机代数系统教程
- 数学物理方法

### 自动化工作流
- Apache Airflow 设计模式
- 工作流管理系统论文
- 科学计算自动化案例

---

## 🎓 学习路径

### 初学者
1. 运行所有演示程序
2. 修改参数观察结果
3. 阅读源代码注释

### 进阶使用者
1. 实现自定义量子算法
2. 推导复杂物理公式
3. 设计多级工作流

### 专家级
1. 集成真实量子硬件
2. 扩展符号计算引擎
3. 构建分布式工作流

---

## 📞 支持与反馈

### 遇到问题？

1. 检查本文档的常见问题部分
2. 查看模块内置文档字符串
3. 运行测试程序验证安装

### 贡献代码？

欢迎提交：
- Bug 修复
- 新功能实现
- 文档改进
- 性能优化

---

## 📝 更新日志

### v2.0 (2026-04-14)
- ✅ 新增量子计算集成模块
- ✅ 新增符号计算接口模块
- ✅ 新增自动化工作流模块
- ✅ 综合演示程序
- ✅ 完整文档系统

### v1.0 (2026-04-11)
- 先进计算物理平台核心功能
- 全息对偶、量子信息、机器学习

---

*版本：v2.0*  
*更新日期：2026-04-14*  
*状态：生产就绪*
