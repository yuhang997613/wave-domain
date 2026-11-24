# 基础可视化模块文档

## 概述

成功实现了弦理论模拟世界的基础可视化模块，提供多种物理量的可视化功能。

## 已生成的可视化图形

所有图形已保存至 `visualization_output/` 目录：

### 1. 波函数可视化 (`wavefunction_gaussian_packet.png`)
- **内容**: 高斯波包的完整可视化
- **包含**:
  - 波函数实部 Re(ψ)
  - 波函数虚部 Im(ψ)
  - 概率密度 |ψ|²
  - 相位分布
- **应用**: 量子态分析、波包演化研究

### 2. 弦振动模式 (`string_vibration_modes.png`)
- **内容**: 弦的前 5 个振动模式
- **包含**:
  - 模式 n=1, 2, 3, 4, 5
  - 每个模式的频率标注
  - 位移分布曲线
- **应用**: 弦理论模拟、谐波分析

### 3. 量子态概率分布 (`quantum_state_probability.png`)
- **内容**: 量子比特叠加态的概率分布
- **示例**: |ψ⟩ = (|0⟩ + |1⟩) / √2
- **包含**:
  - |0⟩ 和 |1⟩ 的概率
  - 数值标签
- **应用**: 量子信息、量子计算可视化

### 4. Bloch 球表示 (`bloch_sphere.png`)
- **内容**: 单量子比特的 Bloch 球表示
- **包含**:
  - Bloch 球面
  - Bloch 向量 (红色)
  - 基矢 |0⟩ 和 |1⟩ 标注
- **应用**: 量子态几何表示

### 5. Bell 测试 CHSH 结果 (`bell_test_chsh_results.png`)
- **内容**: CHSH Bell 不等式测试结果
- **包含**:
  - 四个关联函数 E(a,b), E(a,b'), E(a',b), E(a',b')
  - CHSH 参数 S 与经典极限、量子最大值对比
- **应用**: 量子纠缠验证、Bell 不等式测试

### 6. Bell 测试统计 (`bell_test_statistics.png`)
- **内容**: Bell 不等式违反统计
- **包含**:
  - S 值分布直方图
  - 违反比例饼图
- **应用**: 统计分析、实验结果展示

## 可视化器类

### 1. `WaveFunctionVisualizer` - 波函数可视化器

**方法**:
- `plot_wavefunction(psi, grid, title)`: 绘制波函数 (实部、虚部、概率密度、相位)
- `plot_time_evolution(psi_history, grid, title)`: 3D 时间演化
- `animate_evolution(psi_history, grid, interval, save_path)`: 创建动画

**示例**:
```python
from src.visualization import WaveFunctionVisualizer

viz = WaveFunctionVisualizer()
psi = np.exp(-0.5 * x**2) * np.exp(1j * k * x)
viz.plot_wavefunction(psi, x, title="高斯波包")
```

### 2. `StringVibrationVisualizer` - 弦振动可视化器

**方法**:
- `plot_string_modes(string_system, n_modes, title)`: 绘制振动模式
- `animate_string(string_system, mode_index, n_frames, save_path)`: 创建振动动画

**示例**:
```python
from src.visualization import StringVibrationVisualizer

viz = StringVibrationVisualizer()
viz.plot_string_modes(string_sys, n_modes=5, title="弦振动模式")
```

### 3. `QuantumStateVisualizer` - 量子态可视化器

**方法**:
- `plot_bloch_sphere(state_vector, title)`: Bloch 球表示
- `plot_probability_distribution(state_vector, basis_labels, title)`: 概率分布

**示例**:
```python
from src.visualization import QuantumStateVisualizer

viz = QuantumStateVisualizer()
state = np.array([1/np.sqrt(2), 1/np.sqrt(2)])
viz.plot_bloch_sphere(state)
```

### 4. `BellTestVisualizer` - Bell 测试可视化器

**方法**:
- `plot_chsh_results(results, title)`: CHSH 测试结果
- `plot_violation_statistics(stats, title)`: 违反统计

**示例**:
```python
from src.visualization import BellTestVisualizer
from src.validation import BellTestExperiment

experiment = BellTestExperiment()
result = experiment.run_chsh_test()

viz = BellTestVisualizer()
viz.plot_chsh_results(result)
```

## 配置选项

### `VisualizationConfig`

```python
@dataclass
class VisualizationConfig:
    figsize: Tuple[int, int] = (12, 8)      # 图形大小
    dpi: int = 100                           # 分辨率
    style: str = 'seaborn-v0_8-darkgrid'    # 样式
    colormap: str = 'viridis'                # 颜色映射
    animation_fps: int = 30                  # 动画帧率
    output_dir: str = 'visualization_output' # 输出目录
```

**使用示例**:
```python
config = VisualizationConfig(
    figsize=(15, 10),
    dpi=150,
    colormap='plasma',
    output_dir='my_output'
)
viz = WaveFunctionVisualizer(config)
```

## 运行测试

```bash
# 运行完整可视化测试
python examples/test_visualization.py

# 单独测试纠缠态可视化
python src/validation/entangled_state.py
```

## 输出文件

所有可视化结果保存在 `visualization_output/` 目录：

```
visualization_output/
├── wavefunction_gaussian_packet.png    # 波函数可视化
├── string_vibration_modes.png          # 弦振动模式
├── quantum_state_probability.png       # 量子态概率
├── bloch_sphere.png                    # Bloch 球
├── bell_test_chsh_results.png          # CHSH 结果
└── bell_test_statistics.png            # Bell 测试统计
```

## 功能特点

✅ **波函数完整可视化**: 实部、虚部、概率密度、相位
✅ **时间演化**: 3D 曲面图展示波函数随时间演化
✅ **弦振动模式**: 多模式同时显示，标注频率
✅ **量子态表示**: Bloch 球和概率分布
✅ **Bell 测试**: CHSH 结果和统计分析
✅ **高质量输出**: PNG 格式，100 DPI，边框裁剪
✅ **可配置**: 大小、样式、颜色映射可定制
✅ **动画支持**: 支持创建和保存动画

## 依赖

- `matplotlib >= 3.5.0`
- `numpy >= 1.20.0`
- `seaborn` (可选，用于样式)

## 注意事项

1. **中文字体**: 如果中文显示不正常，需要安装中文字体或修改字体配置
2. **非交互式后端**: 使用 `matplotlib.use('Agg')` 避免 GUI 问题
3. **内存**: 大型动画可能消耗较多内存，建议适当调整帧数

## 总结

基础可视化模块已成功实现，包含：
- ✅ 4 个专业可视化器
- ✅ 6 种可视化类型
- ✅ 完整的测试和示例
- ✅ 高质量图形输出

这为弦理论模拟世界提供了完整的可视化支持！
