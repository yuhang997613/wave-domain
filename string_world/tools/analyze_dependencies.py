"""
弦理论模拟世界 - 模块依赖关系可视化

生成模块依赖图和数据流图 (文本版本)
"""

from pathlib import Path


def create_dependency_graph():
    """创建模块依赖关系图 (文本版本)"""
    
    print("\n" + "="*70)
    print("模块依赖关系图")
    print("="*70)
    
    diagram = """
┌─────────────────────────────────────────────────────────────────┐
│                    integration (系统集成层)                       │
│              依赖：所有模块 | 统一接口、性能优化                    │
└─────────────────────────────────────────────────────────────────┘
                              ↑
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        │                     │                     │
┌───────┴──────────┐  ┌──────┴──────┐    ┌────────┴────────┐
│  phenomenology   │  │ validation  │    │  visualization  │
│    (唯象学层)     │  │   (验证)    │    │    (可视化)     │
│  粒子物理、宇宙学 │  │ Bell 不等式  │    │   3D 渲染、绘图   │
└───────┬──────────┘  └─────────────┘    └─────────────────┘
        │
        │ 4 维有效理论
        │
┌───────┴───────────────────────────────────────────────────────┐
│          dimensional_reduction (维度约化层)                     │
│        KK 理论、有效作用量、粒子谱                              │
└───────┬───────────────────────────────────────────────────────┘
        │
        │ 流形参数
        │
┌───────┴───────────────────────────────────────────────────────┐
│            compactification (紧致化层) ⭐                        │
│      Ricci 平坦流形、模空间、稳定性、通量紧致化                   │
└───────┬───────────────────────────────────────────────────────┘
        │
        │ 紧致化方案
        │
┌───────┴───────────────────────────────────────────────────────┐
│              m_theory (M 理论层) ⭐ 核心理论                      │
│        11 维超引力、膜理论、对偶性网络                            │
└───────┬───────────────────────────────────────────────────────┘
        │
        │ 度规、曲率、算符
        │
┌───────┴───────────────┐     ┌─────────────────────────────┐
│ differential_geometry │     │        quantum              │
│   (微分几何基础)       │     │      (量子力学基础)          │
│  张量、形式、协变导数   │     │    算符、态、路径积分        │
└───────────────────────┘     └─────────────────────────────┘
    """
    
    print(diagram)
    print("\n图例说明:")
    print("  ↑ 依赖方向")
    print("  ⭐ 核心关键模块")
    print("="*70)
    
    return None


def create_data_flow_diagram():
    """创建数据流图 (文本版本)"""
    
    print("\n" + "="*70)
    print("数据流图：从 M 理论到实验观测")
    print("="*70)
    
    diagram = """
┌──────────────────┐
│  M 理论输入       │
│  (11 维超引力)     │
└────┬─────────────┘
     │ 紧致化方案
     ↓
┌──────────────────┐
│   紧致化         │
│  (Calabi-Yau/G2) │
└────┬─────────────┘
     │ 流形几何
     ↓
┌──────────────────┐
│   维度约化       │
│   (KK 分解)       │
└────┬─────────────┘
     │ 约化
     ↓
┌──────────────────┐
│  4 维有效理论     │
│  (N=1 SUGRA)     │
└────┬─────────────┘
     │ 对称性破缺
     ↓
┌──────────────────┐
│   粒子谱         │
│  (质量、耦合)     │
└────┬─────────────┘
     │ 微扰计算
     ↓
┌──────────────────┐
│   观测量         │
│  (截面、功率谱)   │
└────┬─────────────┘
     │ 对比
     ↓
┌──────────────────┐
│   实验数据       │
│  (LHC, CMB)      │
└────┬─────────────┘
     │ χ²检验
     ↓
┌──────────────────┐
│   验证结果       │
│  (通过/失败)      │
└──────────────────┘
     ↑
     │ 限制参数 (反馈)
     └───────────────────┘
    """
    
    print(diagram)
    print("="*70)
    
    return None


def print_module_tree():
    """打印模块树状结构"""
    
    src_path = Path('c:/Users/lenovo/Desktop/GIT.DEMO/string_world/src')
    
    print("\n" + "="*70)
    print("弦理论模拟世界 - 模块树状结构")
    print("="*70)
    
    modules = {
        '基础数学层': ['differential_geometry', 'quantum', 'core'],
        '物理理论层': ['m_theory', 'calabi_yau', 'string_vib'],
        '紧致化层': ['compactification', 'dimensional_reduction', 'projection'],
        '唯象学层': ['phenomenology', 'validation'],
        '分析控制层': ['tda', 'chaos', 'comm'],
        '系统集成层': ['integration', 'visualization'],
    }
    
    for layer_name, module_list in modules.items():
        print(f"\n{layer_name}:")
        print("-" * 70)
        
        for module in module_list:
            module_path = src_path / module
            if module_path.exists():
                py_files = list(module_path.glob('*.py'))
                print(f"  {module}/")
                for f in sorted(py_files):
                    if f.name != '__init__.py':
                        print(f"    ├─ {f.name}")
                print(f"    └─ __init__.py (导出接口)")
    
    print("\n" + "="*70)


def print_integration_paths():
    """打印关键集成路径"""
    
    print("\n" + "="*70)
    print("关键集成路径")
    print("="*70)
    
    paths = [
        {
            'name': '从 M 理论到标准模型',
            'steps': [
                '1. M 理论 (11 维超引力)',
                '2. 选择紧致化流形 (Calabi-Yau 3 倍)',
                '3. 计算模空间参数',
                '4. KK 维度约化',
                '5. 得到 4 维 N=1 超对称理论',
                '6. 超对称破缺到标准模型',
                '7. 计算粒子质量和耦合',
                '8. 与 LHC 数据对比',
            ]
        },
        {
            'name': '暴胀宇宙学预言',
            'steps': [
                '1. 从弦理论导出暴胀子势',
                '2. 计算慢滚参数 (ε, η)',
                '3. 预言谱指数 n_s 和张量比 r',
                '4. 与 Planck 卫星数据对比',
                '5. 限制弦理论参数空间',
            ]
        },
        {
            'name': '暗物质候选者识别',
            'steps': [
                '1. 紧致化得到超对称粒子谱',
                '2. 识别最轻超对称伴子 (LSP)',
                '3. 计算遗迹密度 Ωh²',
                '4. 计算直接探测截面',
                '5. 与 XENON/LZ 实验对比',
            ]
        },
    ]
    
    for i, path in enumerate(paths, 1):
        print(f"\n路径 {i}: {path['name']}")
        print("-" * 70)
        for step in path['steps']:
            print(f"  {step}")
    
    print("\n" + "="*70)


if __name__ == '__main__':
    print("弦理论模拟世界 - 模块依赖关系分析工具\n")
    
    # 打印模块树
    print_module_tree()
    
    # 打印集成路径
    print_integration_paths()
    
    # 生成图表
    print("\n生成可视化图表...")
    create_dependency_graph()
    create_data_flow_diagram()
    print("\n✓ 所有图表生成完成")
    
    print("\n分析完成!\n")
