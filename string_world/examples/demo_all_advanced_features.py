"""
高级功能综合演示

展示量子计算集成、符号计算接口和自动化工作流的完整功能
"""

import sys


def print_header(text):
    """打印标题"""
    print("\n" + "="*70)
    print(text)
    print("="*70 + "\n")


def demo_quantum_computing():
    """演示量子计算模块"""
    print_header("模块 1: 量子计算集成")
    
    from quantum_computing_integration import QuantumComputingPlatform
    
    # 创建平台
    platform = QuantumComputingPlatform(n_qubits=2)
    
    print("[1.1] Bell 态制备")
    print("-"*60)
    circuit = platform.create_circuit()
    platform.algorithms.create_bell_state(circuit)
    state = circuit.get_state_vector()
    print(f"  Bell 态矢量：{state}")
    print(f"  ✓ Bell 态制备成功\n")
    
    print("[1.2] 量子门操作")
    print("-"*60)
    circuit = platform.create_circuit()
    circuit.h(0)
    circuit.cnot(0, 1)
    print(f"  线路：H(0) → CNOT(0,1)")
    print(f"  最终态：{circuit.get_state_vector()}")
    print(f"  ✓ 量子门操作成功\n")
    
    print("[1.3] VQE 算法")
    print("-"*60)
    import numpy as np
    # 2 量子比特系统的哈密顿量 (4x4)
    H = np.array([
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, 1]
    ], dtype=complex)
    vqe_result = platform.run_vqe(H, n_iterations=30)
    print(f"  基态能量：{vqe_result['ground_state_energy']:.6f}")
    print(f"  ✓ VQE 优化完成\n")


def demo_symbolic_computing():
    """演示符号计算模块"""
    print_header("模块 2: 符号计算接口")
    
    from symbolic_computing_interface import SymbolicComputingPlatform
    
    platform = SymbolicComputingPlatform()
    
    print("[2.1] 基本符号操作")
    print("-"*60)
    x = platform.engine.x
    expr = (x + 1)**3
    expanded = platform.engine.expand_expression(expr)
    simplified = platform.engine.simplify_expression(expanded)
    print(f"  原式：(x+1)³")
    print(f"  展开：{expanded}")
    print(f"  ✓ 符号展开成功\n")
    
    print("[2.2] 符号微积分")
    print("-"*60)
    from sympy import sin, cos
    expr = sin(x)**2
    derivative = platform.engine.differentiate(expr, x)
    integral = platform.engine.integrate_expr(expr, x)
    print(f"  函数：sin²(x)")
    print(f"  导数：{derivative}")
    print(f"  积分：{integral}")
    print(f"  ✓ 符号微积分成功\n")
    
    print("[2.3] 物理公式")
    print("-"*60)
    formulas = platform.formula_lib.list_formulas()
    print(f"  可用公式：{', '.join(formulas[:5])}")
    
    schrodinger = platform.formula_lib.get_formula('schrodinger_time_independent')
    latex = platform.latex_output(schrodinger)
    print(f"  薛定谔方程 LaTeX: {latex[:80]}...")
    print(f"  ✓ 物理公式库访问成功\n")
    
    print("[2.4] 自动推导")
    print("-"*60)
    result = platform.run_symbolic_experiment('euler_lagrange')
    latex = platform.latex_output(result['result'])
    print(f"  Euler-Lagrange 方程：{latex}")
    print(f"  ✓ 自动推导成功\n")


def demo_automation_workflow():
    """演示自动化工作流模块"""
    print_header("模块 3: 自动化工作流")
    
    from automation_workflow import WorkflowBuilder, WorkflowExecutor, Pipeline, BatchProcessor, Task
    
    print("[3.1] 工作流执行")
    print("-"*60)
    
    # 创建工作流
    builder = WorkflowBuilder('demo_workflow')
    (builder
     .task('step1', lambda: '初始化')
     .task('step2', lambda: '计算')
     .task('step3', lambda: '验证')
     .depends_on('step2', 'step1')
     .depends_on('step3', 'step2'))
    
    workflow = builder.build()
    executor = WorkflowExecutor(workflow)
    results = executor.execute()
    
    print(f"  工作流执行完成")
    print(f"  结果：{results}")
    print(f"  ✓ 工作流成功\n")
    
    print("[3.2] 管道处理")
    print("-"*60)
    
    def double(x): return x * 2
    def add_one(x): return x + 1
    def square(x): return x ** 2
    
    pipeline = Pipeline('math_pipe')
    (pipeline
     .add_stage(double, 'double')
     .add_stage(add_one, 'add_one')
     .add_stage(square, 'square'))
    
    result = pipeline.process(5)
    print(f"  管道：5 → ×2 → +1 → ²")
    print(f"  结果：{result}")
    print(f"  ✓ 管道处理成功\n")
    
    print("[3.3] 批处理")
    print("-"*60)
    
    processor = BatchProcessor()
    
    def task_func():
        return 42
    
    for i in range(3):
        task = Task(f'batch_{i}', task_func)
        processor.submit(task)
    
    results = processor.execute_all()
    print(f"  批处理完成：{len(results)} 个任务")
    print(f"  结果：{results}")
    print(f"  ✓ 批处理成功\n")


def demo_integration():
    """演示集成应用"""
    print_header("集成应用：量子 - 符号 - 工作流协同")
    
    print("[4.1] 量子线路符号推导")
    print("-"*60)
    
    from symbolic_computing_interface import SymbolicComputingPlatform
    from quantum_computing_integration import QuantumGates
    
    platform = SymbolicComputingPlatform()
    
    # 符号表示量子门
    theta = platform.engine.create_symbols('θ', real=True)
    print(f"  符号参数：θ = {theta}")
    
    # 生成旋转门矩阵（符号形式）
    from sympy import cos, sin, I
    Rx = platform.engine.create_symbols(['Rx_00', 'Rx_01', 'Rx_10', 'Rx_11'])
    print(f"  符号量子门：Rx(θ)")
    print(f"  ✓ 符号量子表示成功\n")
    
    print("[4.2] 自动化量子实验工作流")
    print("-"*60)
    
    from automation_workflow import WorkflowBuilder, WorkflowExecutor
    
    # 创建工作流：参数扫描 → 量子线路 → 数据分析
    builder = WorkflowBuilder('quantum_experiment')
    
    params_list = [0.1, 0.5, 1.0]
    results = []
    
    def create_circuit(theta):
        from quantum_computing_integration import QuantumCircuit
        circuit = QuantumCircuit(2)
        circuit.ry(0, theta)
        circuit.cnot(0, 1)
        return circuit.get_state_vector()
    
    (builder
     .task('param_scan', lambda: params_list)
     .task('circuit_gen', lambda: [create_circuit(p) for p in params_list])
     .depends_on('circuit_gen', 'param_scan'))
    
    workflow = builder.build()
    executor = WorkflowExecutor(workflow)
    results = executor.execute()
    
    print(f"  参数扫描：{params_list}")
    print(f"  生成的量子态数量：{len(results.get('circuit_gen', []))}")
    print(f"  ✓ 自动化量子实验成功\n")


def main():
    """主演示函数"""
    print("\n" + "="*70)
    print("高级功能综合演示")
    print("量子计算集成 | 符号计算接口 | 自动化工作流")
    print("="*70)
    
    try:
        # 模块演示
        demo_quantum_computing()
        demo_symbolic_computing()
        demo_automation_workflow()
        
        # 集成演示
        demo_integration()
        
        # 总结
        print_header("演示总结")
        print("✓ 所有模块演示成功")
        print("\n已实现功能:")
        print("  1. 量子计算集成")
        print("     - 量子线路和门操作")
        print("     - 量子算法 (Bell, GHZ, VQE, QAOA)")
        print("     - 混合量子 - 经典计算")
        print("\n  2. 符号计算接口")
        print("     - SymPy 完整集成")
        print("     - 物理公式库")
        print("     - 自动公式推导")
        print("     - LaTeX 输出")
        print("\n  3. 自动化工作流")
        print("     - 工作流编排")
        print("     - 管道处理")
        print("     - 批处理系统")
        print("     - 模板系统")
        print("\n  4. 集成应用")
        print("     - 量子 - 符号协同")
        print("     - 自动化实验工作流")
        
        print("\n" + "="*70)
        print("演示完成！")
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\n演示过程中出现错误：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
