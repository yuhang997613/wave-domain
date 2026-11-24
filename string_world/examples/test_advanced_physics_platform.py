"""
先进计算物理平台单元测试

测试所有核心组件的功能和性能
"""

import unittest
import numpy as np
import torch
import time
from advanced_physics_platform import (
    PlatformConfig,
    AdvancedPhysicsPlatform,
    HolographicDuality,
    QuantumInformationProcessor,
    MLPhysicsSimulator
)


class TestHolographicDuality(unittest.TestCase):
    """全息对偶模块测试"""
    
    def setUp(self):
        self.config = PlatformConfig()
        self.holographic = HolographicDuality(self.config)
    
    def test_rt_entropy_calculation(self):
        """测试 Ryu-Takayanagi 熵计算"""
        boundary_region = np.array([[0, 0, 0], [1, 0, 0]])
        
        def bulk_metric(z, x):
            return 1.0
        
        entropy = self.holographic.compute_ryu_takayanagi_entropy(
            boundary_region, bulk_metric
        )
        
        # 熵应该是正数
        self.assertGreater(entropy, 0)
        print(f"✓ RT 熵计算：{entropy:.6f}")
    
    def test_two_point_correlator(self):
        """测试两点关联子"""
        operators = ['scalar', 'scalar']
        positions = [
            np.array([0, 0, 0, 0]),
            np.array([1, 0, 0, 0])
        ]
        
        correlator = self.holographic.compute_gkpW_correlator(
            operators, positions
        )
        
        # 关联子应该是正实数
        self.assertGreater(correlator, 0)
        print(f"✓ 两点关联子：{correlator:.6f}")
    
    def test_three_point_correlator(self):
        """测试三点关联子"""
        operators = ['scalar', 'scalar', 'scalar']
        positions = [
            np.array([0, 0, 0, 0]),
            np.array([1, 0, 0, 0]),
            np.array([0, 1, 0, 0])
        ]
        
        correlator = self.holographic.compute_gkpW_correlator(
            operators, positions
        )
        
        # 关联子应该是有限的
        self.assertTrue(np.isfinite(correlator))
        print(f"✓ 三点关联子：{correlator:.6f}")


class TestQuantumInformation(unittest.TestCase):
    """量子信息模块测试"""
    
    def setUp(self):
        self.config = PlatformConfig()
        self.quantum = QuantumInformationProcessor(self.config, n_qubits=2)
    
    def test_bell_state_creation(self):
        """测试 Bell 态创建"""
        state = self.quantum.create_quantum_state('bell')
        
        # Bell 态应该是归一化的
        norm = np.linalg.norm(state)
        self.assertAlmostEqual(norm, 1.0, places=6)
        print(f"✓ Bell 态归一化：{norm:.6f}")
    
    def test_ghz_state_creation(self):
        """测试 GHZ 态创建"""
        state = self.quantum.create_quantum_state('ghz')
        
        # GHZ 态应该是归一化的
        norm = np.linalg.norm(state)
        self.assertAlmostEqual(norm, 1.0, places=6)
        print(f"✓ GHZ 态归一化：{norm:.6f}")
    
    def test_entanglement_entropy_bell_state(self):
        """测试 Bell 态的纠缠熵"""
        state = self.quantum.create_quantum_state('bell')
        entropy = self.quantum.compute_entanglement_entropy(state, [0])
        
        # Bell 态的纠缠熵应该是 ln(2)
        expected_entropy = np.log(2)
        self.assertAlmostEqual(entropy, expected_entropy, places=5)
        print(f"✓ Bell 态纠缠熵：{entropy:.6f} (理论值：{expected_entropy:.6f})")
    
    def test_density_matrix(self):
        """测试密度矩阵计算"""
        state = self.quantum.create_quantum_state('bell')
        rho = self.quantum.compute_density_matrix(state)
        
        # 密度矩阵应该是厄米的
        self.assertTrue(np.allclose(rho, rho.conj().T))
        
        # 迹应该为 1
        trace = np.trace(rho)
        self.assertAlmostEqual(trace, 1.0, places=6)
        print(f"✓ 密度矩阵迹：{trace:.6f}")
    
    def test_fidelity(self):
        """测试保真度计算"""
        state1 = self.quantum.create_quantum_state('bell')
        state2 = self.quantum.create_quantum_state('bell')
        
        fidelity = self.quantum.compute_fidelity(state1, state2)
        
        # 相同态的保真度应该是 1
        self.assertAlmostEqual(fidelity, 1.0, places=6)
        print(f"✓ 自保真度：{fidelity:.6f}")


class TestMLPhysicsSimulator(unittest.TestCase):
    """机器学习模拟器测试"""
    
    def setUp(self):
        self.config = PlatformConfig(use_gpu=False)  # CPU 测试
        self.ml_simulator = MLPhysicsSimulator(self.config)
    
    def test_pinn_creation(self):
        """测试 PINN 模型创建"""
        model = self.ml_simulator.create_pinn(
            input_dim=2,
            output_dim=1,
            hidden_layers=[20, 20, 20]
        )
        
        # 模型不应该为 None
        self.assertIsNotNone(model)
        print(f"✓ PINN 模型创建成功")
    
    def test_function_approximation(self):
        """测试函数逼近"""
        # 生成训练数据
        n_points = 50
        x_train = np.random.rand(n_points, 1).astype(np.float64)
        y_train = np.sin(2 * np.pi * x_train).astype(np.float64)
        
        # 创建模型
        model = torch.nn.Sequential(
            torch.nn.Linear(1, 20),
            torch.nn.Tanh(),
            torch.nn.Linear(20, 1)
        )
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        criterion = torch.nn.MSELoss()
        
        # 训练
        x_tensor = torch.tensor(x_train, dtype=torch.float64)
        y_tensor = torch.tensor(y_train, dtype=torch.float64)
        
        initial_loss = None
        final_loss = None
        
        for epoch in range(200):
            optimizer.zero_grad()
            output = model(x_tensor)
            loss = criterion(output, y_tensor)
            loss.backward()
            optimizer.step()
            
            if epoch == 0:
                initial_loss = loss.item()
            if epoch == 199:
                final_loss = loss.item()
        
        # 损失应该下降
        self.assertLess(final_loss, initial_loss)
        print(f"✓ 训练损失：{initial_loss:.6f} → {final_loss:.6f}")
    
    def test_prediction(self):
        """测试预测功能"""
        # 创建简单模型
        model = torch.nn.Linear(1, 1)
        
        # 测试输入
        x_test = np.array([[0.5]], dtype=np.float64)
        
        with torch.no_grad():
            prediction = model(torch.tensor(x_test, dtype=torch.float64))
        
        # 预测应该是有限值
        self.assertTrue(np.isfinite(prediction.numpy()))
        print(f"✓ 预测值：{prediction.item():.6f}")


class TestPlatformIntegration(unittest.TestCase):
    """平台集成测试"""
    
    def setUp(self):
        self.config = PlatformConfig(
            use_gpu=False,
            cloud_provider='local',
            n_workers=2
        )
        self.platform = AdvancedPhysicsPlatform(self.config)
    
    def test_platform_initialization(self):
        """测试平台初始化"""
        # 平台应该成功初始化
        self.assertIsNotNone(self.platform)
        self.assertIsNotNone(self.platform.holographic)
        self.assertIsNotNone(self.platform.quantum_info)
        self.assertIsNotNone(self.platform.ml_simulator)
        print(f"✓ 平台初始化成功")
    
    def test_holographic_experiment(self):
        """测试全息实验"""
        result = self.platform.run_holographic_experiment('rt_entropy')
        
        self.assertIn('entropy', result)
        self.assertGreater(result['entropy'], 0)
        print(f"✓ 全息实验完成：熵={result['entropy']:.6f}")
    
    def test_quantum_experiment(self):
        """测试量子实验"""
        result = self.platform.run_quantum_experiment('entanglement')
        
        self.assertIn('entropy', result)
        self.assertAlmostEqual(result['entropy'], np.log(2), places=5)
        print(f"✓ 量子实验完成：熵={result['entropy']:.6f}")
    
    def test_ml_experiment(self):
        """测试 ML 实验"""
        result = self.platform.run_ml_experiment('function_approximation')
        
        self.assertIn('final_loss', result)
        self.assertLess(result['final_loss'], 1.0)
        print(f"✓ ML 实验完成：损失={result['final_loss']:.6e}")
    
    def test_platform_report(self):
        """测试平台报告生成"""
        report = self.platform.generate_platform_report()
        
        # 报告应该包含所有模块
        self.assertIn('全息对偶', report)
        self.assertIn('量子信息', report)
        self.assertIn('机器学习', report)
        print(f"✓ 平台报告生成成功")


class TestPerformanceBenchmarks(unittest.TestCase):
    """性能基准测试"""
    
    def test_rt_entropy_performance(self):
        """测试 RT 熵计算性能"""
        config = PlatformConfig()
        holographic = HolographicDuality(config)
        
        boundary_region = np.array([[0, 0, 0], [1, 0, 0]])
        
        def bulk_metric(z, x):
            return 1.0
        
        # 多次运行取平均
        n_runs = 10
        times = []
        
        for _ in range(n_runs):
            start = time.time()
            holographic.compute_ryu_takayanagi_entropy(boundary_region, bulk_metric)
            end = time.time()
            times.append(end - start)
        
        avg_time = np.mean(times)
        print(f"✓ RT 熵计算平均时间：{avg_time*1000:.2f} ms")
    
    def test_entanglement_entropy_performance(self):
        """测试纠缠熵计算性能"""
        config = PlatformConfig()
        quantum = QuantumInformationProcessor(config, n_qubits=2)
        
        state = quantum.create_quantum_state('bell')
        
        # 多次运行取平均
        n_runs = 100
        times = []
        
        for _ in range(n_runs):
            start = time.time()
            quantum.compute_entanglement_entropy(state, [0])
            end = time.time()
            times.append(end - start)
        
        avg_time = np.mean(times)
        print(f"✓ 纠缠熵计算平均时间：{avg_time*1000:.2f} ms")
    
    def test_ml_training_performance(self):
        """测试 ML 训练性能"""
        config = PlatformConfig(use_gpu=False)
        ml_simulator = MLPhysicsSimulator(config)
        
        # 创建模型
        model = ml_simulator.create_pinn(input_dim=1, output_dim=1)
        
        # 训练数据
        n_points = 100
        x_train = np.random.rand(n_points, 1).astype(np.float64)
        y_train = np.sin(2 * np.pi * x_train).astype(np.float64)
        
        # 定义简单 PDE 算符
        def pde_operator(x, u, gradients):
            return u  # 简化
        
        # 边界点
        boundary_points = np.array([[0.0], [1.0]])
        
        start = time.time()
        history = ml_simulator.train_pinn(
            pde_operator=pde_operator,
            domain_points=x_train,
            boundary_points=boundary_points,
            n_epochs=100
        )
        end = time.time()
        
        total_time = end - start
        print(f"✓ ML 训练时间 (100 epochs): {total_time:.2f} s")


def run_all_tests():
    """运行所有测试"""
    print("="*70)
    print("先进计算物理平台单元测试")
    print("="*70)
    
    # 创建测试套件
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # 添加测试
    suite.addTests(loader.loadTestsFromTestCase(TestHolographicDuality))
    suite.addTests(loader.loadTestsFromTestCase(TestQuantumInformation))
    suite.addTests(loader.loadTestsFromTestCase(MLPhysicsSimulator))
    suite.addTests(loader.loadTestsFromTestCase(TestPlatformIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestPerformanceBenchmarks))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 打印总结
    print("\n" + "="*70)
    print(f"测试总结：{result.testsRun} 个测试")
    print(f"  成功：{result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"  失败：{len(result.failures)}")
    print(f"  错误：{len(result.errors)}")
    print("="*70)
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)
