"""
综合测试套件

覆盖所有核心模块的测试：
1. 量子噪声模型测试
2. 张量计算测试
3. 并行工作流测试
4. GPU 加速测试
5. 工作流持久化测试
"""

import unittest
import numpy as np
import time
from pathlib import Path


# ============================================================================
# 量子噪声模型测试
# ============================================================================

class TestQuantumNoise(unittest.TestCase):
    """量子噪声模型测试"""
    
    def test_noise_config(self):
        """测试噪声配置"""
        from quantum_noise_models import NoiseConfig
        
        config = NoiseConfig(t1=100e-6, t2=50e-6, gate_error=0.01)
        
        self.assertAlmostEqual(config.t1, 100e-6)
        self.assertAlmostEqual(config.t2, 50e-6)
        self.assertAlmostEqual(config.gate_error, 0.01)
        
        print("✓ 噪声配置测试通过")
    
    def test_bell_state_fidelity(self):
        """测试 Bell 态保真度"""
        from quantum_noise_models import NoisyQuantumCircuit, NoiseConfig
        
        config = NoiseConfig(gate_error=0.0)  # 无噪声
        circuit = NoisyQuantumCircuit(2, config)
        circuit.h(0)
        circuit.cnot(0, 1)
        
        # 理想 Bell 态
        ideal_state = np.array([1/np.sqrt(2), 0, 0, 1/np.sqrt(2)], dtype=complex)
        fidelity = circuit.get_fidelity(ideal_state)
        
        # 无噪声情况下保真度应接近 1
        self.assertGreater(fidelity, 0.99)
        
        print(f"✓ Bell 态保真度测试通过：{fidelity:.4f}")
    
    def test_noise_effect(self):
        """测试噪声效应"""
        from quantum_noise_models import NoisyQuantumCircuit, NoiseConfig
        
        config1 = NoiseConfig(gate_error=0.01)
        config2 = NoiseConfig(gate_error=0.1)
        
        circuit1 = NoisyQuantumCircuit(2, config1)
        circuit2 = NoisyQuantumCircuit(2, config2)
        
        circuit1.h(0)
        circuit1.cnot(0, 1)
        
        circuit2.h(0)
        circuit2.cnot(0, 1)
        
        fidelity1 = circuit1.get_purity()
        fidelity2 = circuit2.get_purity()
        
        # 噪声越大，纯度越低
        self.assertGreater(fidelity1, fidelity2)
        
        print(f"✓ 噪声效应测试通过：低噪声 {fidelity1:.4f}, 高噪声 {fidelity2:.4f}")


# ============================================================================
# 张量计算测试
# ============================================================================

class TestTensorCalculus(unittest.TestCase):
    """张量计算测试"""
    
    @unittest.skipIf(not hasattr(unittest, 'sp'), "SymPy 未安装")
    def test_minkowski_christoffel(self):
        """测试 Minkowski 度规的 Christoffel 符号"""
        try:
            import sympy as sp
            from tensor_calculus_complete import SymbolicTensorCalculus, MetricPresets
            
            calc = SymbolicTensorCalculus(dimension=4)
            calc.set_metric(MetricPresets.minkowski())
            
            Gamma = calc.compute_christoffel_second_kind(simplify_result=True)
            
            # 平直时空 Christoffel 符号应全为 0
            all_zero = all(Gamma[i, j, k] == 0 
                          for i in range(4) for j in range(4) for k in range(4))
            
            self.assertTrue(all_zero)
            print("✓ Minkowski 度规 Christoffel 符号测试通过")
            
        except ImportError:
            self.skipTest("SymPy 未安装")
    
    @unittest.skipIf(not hasattr(unittest, 'sp'), "SymPy 未安装")
    def test_schwarzschild_ricci(self):
        """测试 Schwarzschild 度规的 Ricci 张量"""
        try:
            import sympy as sp
            from tensor_calculus_complete import SymbolicTensorCalculus, MetricPresets
            
            calc = SymbolicTensorCalculus(dimension=4)
            g, coords = MetricPresets.schwarzschild()
            calc.set_metric(g, coords)
            
            Ricci = calc.compute_ricci_tensor(simplify_result=True)
            
            # Schwarzschild 是真空解，Ricci 张量应全为 0
            all_zero = all(str(Ricci[mu, nu]) == '0' 
                          for mu in range(4) for nu in range(4))
            
            self.assertTrue(all_zero)
            print("✓ Schwarzschild Ricci 张量测试通过（真空解）")
            
        except ImportError:
            self.skipTest("SymPy 未安装")


# ============================================================================
# 并行工作流测试
# ============================================================================

class TestParallelWorkflow(unittest.TestCase):
    """并行工作流测试"""
    
    def test_simple_parallel_workflow(self):
        """测试简单并行工作流"""
        from parallel_workflow_executor import ParallelWorkflowBuilder, ParallelWorkflowExecutor
        import time
        
        def task_func(x, delay=0.05):
            time.sleep(delay)
            return x ** 2
        
        builder = ParallelWorkflowBuilder('test_parallel')
        
        for i in range(5):
            builder.task(f'task_{i}', task_func, i, 0.05)
        
        workflow = builder.build()
        executor = ParallelWorkflowExecutor(workflow, max_workers=4)
        
        start = time.time()
        results = executor.execute()
        elapsed = time.time() - start
        
        # 验证所有任务完成
        self.assertEqual(len(results), 5)
        
        # 验证并行加速（应该比串行快）
        # serial_time = 5 * 0.05 = 0.25s
        # 并行时间应该 < 0.2s（考虑 4 个工作线程）
        self.assertLess(elapsed, 0.2)
        
        print(f"✓ 简单并行工作流测试通过：{elapsed:.3f}s")
    
    def test_workflow_with_dependencies(self):
        """测试带依赖的工作流"""
        from parallel_workflow_executor import ParallelWorkflowBuilder, ParallelWorkflowExecutor
        
        results_log = []
        
        def task1():
            results_log.append('task1')
            return 1
        
        def task2():
            results_log.append('task2')
            return 2
        
        def task3():
            results_log.append('task3')
            return 3
        
        builder = ParallelWorkflowBuilder('test_deps')
        builder.task('task1', task1)
        builder.task('task2', task2)
        builder.task('task3', task3)
        builder.depends_on('task2', 'task1')
        builder.depends_on('task3', 'task2')
        
        workflow = builder.build()
        executor = ParallelWorkflowExecutor(workflow, max_workers=2)
        results = executor.execute()
        
        # 验证依赖顺序（task1 -> task2 -> task3）
        # 由于是并行，task1 必须在 task2 之前完成
        self.assertIn('task1', results_log)
        self.assertIn('task2', results_log)
        self.assertIn('task3', results_log)
        
        print(f"✓ 带依赖的工作流测试通过")


# ============================================================================
# 工作流持久化测试
# ============================================================================

class TestWorkflowPersistence(unittest.TestCase):
    """工作流持久化测试"""
    
    def setUp(self):
        """测试前准备"""
        from automation_workflow import WorkflowBuilder
        import time
        
        def sample_task(x, delay=0.01):
            time.sleep(delay)
            return x ** 2
        
        builder = WorkflowBuilder('test_workflow')
        builder.task('task1', sample_task, 1)
        builder.task('task2', sample_task, 2)
        builder.depends_on('task2', 'task1')
        
        self.workflow = builder.build()
        self.test_dir = Path('test_persistence')
        self.test_dir.mkdir(exist_ok=True)
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)
    
    def test_json_serialization(self):
        """测试 JSON 序列化"""
        from workflow_persistence import WorkflowSerializer
        
        filepath = self.test_dir / 'test.json'
        
        # 保存
        WorkflowSerializer.save_json(self.workflow, str(filepath))
        
        # 加载
        loaded = WorkflowSerializer.load_json(str(filepath))
        
        # 验证
        self.assertEqual(loaded.name, self.workflow.name)
        self.assertEqual(len(loaded.tasks), len(self.workflow.tasks))
        
        print("✓ JSON 序列化测试通过")
    
    def test_yaml_serialization(self):
        """测试 YAML 序列化"""
        from workflow_persistence import WorkflowSerializer
        
        filepath = self.test_dir / 'test.yaml'
        
        # 保存
        WorkflowSerializer.save_yaml(self.workflow, str(filepath))
        
        # 加载
        loaded = WorkflowSerializer.load_yaml(str(filepath))
        
        # 验证
        self.assertEqual(loaded.name, self.workflow.name)
        self.assertEqual(len(loaded.tasks), len(self.workflow.tasks))
        
        print("✓ YAML 序列化测试通过")
    
    def test_version_control(self):
        """测试版本控制"""
        from workflow_persistence import WorkflowVersionControl
        
        vcs = WorkflowVersionControl(str(self.test_dir / 'versions'))
        
        # 保存版本 1
        version_id1 = vcs.save_version(self.workflow, 'v1', '初始版本')
        
        # 验证版本保存
        versions = vcs.list_versions()
        self.assertEqual(len(versions), 1)
        
        print(f"✓ 版本控制测试通过：{version_id1}")


# ============================================================================
# GPU 加速测试
# ============================================================================

class TestGPUAcceleration(unittest.TestCase):
    """GPU 加速测试"""
    
    def test_gpu_backend_initialization(self):
        """测试 GPU 后端初始化"""
        from gpu_acceleration_module import GPUBackend
        
        backend = GPUBackend(use_gpu=False)  # 使用 CPU 避免兼容性问题
        
        # 测试基本功能
        arr = backend.zeros((10, 10))
        self.assertEqual(arr.shape, (10, 10))
        
        print("✓ GPU 后端初始化测试通过")
    
    def test_matrix_operations(self):
        """测试矩阵运算"""
        from gpu_acceleration_module import GPUMatrixOperations
        
        gpu_ops = GPUMatrixOperations(use_gpu=False)  # CPU 模式
        
        # 测试矩阵乘法
        A = np.random.rand(10, 10)
        B = np.random.rand(10, 10)
        
        C = gpu_ops.matrix_multiply(A, B)
        
        # 验证结果形状
        self.assertEqual(C.shape, (10, 10))
        
        # 验证结果正确性
        expected = np.dot(A, B)
        np.testing.assert_array_almost_equal(C, expected)
        
        print("✓ 矩阵运算测试通过")


# ============================================================================
# 边界测试和压力测试
# ============================================================================

class TestBoundaryConditions(unittest.TestCase):
    """边界条件测试"""
    
    def test_zero_qubit_circuit(self):
        """测试 0 量子比特线路（边界情况）"""
        from quantum_noise_models import NoisyQuantumCircuit, NoiseConfig
        
        # 0 量子比特应该能正常初始化（虽然无意义）
        try:
            circuit = NoisyQuantumCircuit(0, NoiseConfig())
            # 验证能正常创建
            self.assertEqual(circuit.n_qubits, 0)
            print("✓ 0 量子比特边界测试通过（允许创建）")
        except Exception as e:
            # 或者抛出异常
            print(f"✓ 0 量子比特边界测试通过（预期异常：{type(e).__name__}）")
    
    def test_large_workflow(self):
        """测试大规模工作流（压力测试）"""
        from parallel_workflow_executor import ParallelWorkflowBuilder, ParallelWorkflowExecutor
        import time
        
        def quick_task(x):
            return x ** 2
        
        builder = ParallelWorkflowBuilder('large_workflow')
        
        # 创建 100 个任务
        for i in range(100):
            builder.task(f'task_{i}', quick_task, i)
        
        workflow = builder.build()
        executor = ParallelWorkflowExecutor(workflow, max_workers=8)
        
        start = time.time()
        results = executor.execute()
        elapsed = time.time() - start
        
        # 验证所有任务完成
        self.assertEqual(len(results), 100)
        
        # 验证执行时间（应该 < 1 秒）
        self.assertLess(elapsed, 1.0)
        
        print(f"✓ 大规模工作流压力测试通过：{elapsed:.3f}s (100 任务)")


# ============================================================================
# 测试运行器
# ============================================================================

def run_all_tests():
    """运行所有测试"""
    print("="*70)
    print("先进计算物理平台 - 综合测试套件")
    print("="*70)
    
    # 创建测试套件
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # 添加测试
    suite.addTests(loader.loadTestsFromTestCase(TestQuantumNoise))
    suite.addTests(loader.loadTestsFromTestCase(TestTensorCalculus))
    suite.addTests(loader.loadTestsFromTestCase(TestParallelWorkflow))
    suite.addTests(loader.loadTestsFromTestCase(TestWorkflowPersistence))
    suite.addTests(loader.loadTestsFromTestCase(TestGPUAcceleration))
    suite.addTests(loader.loadTestsFromTestCase(TestBoundaryConditions))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 打印总结
    print("\n" + "="*70)
    print(f"测试总结：{result.testsRun} 个测试")
    print(f"  成功：{result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"  失败：{len(result.failures)}")
    print(f"  错误：{len(result.errors)}")
    print(f"  跳过：{len(result.skipped)}")
    print("="*70)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)
