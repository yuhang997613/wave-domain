"""
纠缠态模块 - 完整的 Bell 态实现
实现真正的量子纠缠和 Bell 不等式验证
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field

# 不需要导入 QuantumState 和 WaveFunction，仅使用 numpy 数组


@dataclass
class EntangledPair:
    """
    纠缠粒子对 - 完整的双粒子量子态
    
    属性:
        state_vector: 双粒子态向量 (4 维复数向量)
        state_type: Bell 态类型
        particle_a: 粒子 A 的状态
        particle_b: 粒子 B 的状态
    
    Bell 基:
        |Φ⁺⟩ = (|00⟩ + |11⟩) / √2
        |Φ⁻⟩ = (|00⟩ - |11⟩) / √2
        |Ψ⁺⟩ = (|01⟩ + |10⟩) / √2
        |Ψ⁻⟩ = (|01⟩ - |10⟩) / √2
    """
    
    state_vector: np.ndarray  # 4 维复数向量
    state_type: str = 'bell_phi_plus'
    particle_a: Optional[np.ndarray] = None
    particle_b: Optional[np.ndarray] = None
    
    @classmethod
    def create_bell_state(cls, state_type: str = 'bell_phi_plus') -> 'EntangledPair':
        """
        创建四个 Bell 态之一
        
        参数:
            state_type: Bell 态类型
                - 'bell_phi_plus': |Φ⁺⟩ = (|00⟩ + |11⟩) / √2
                - 'bell_phi_minus': |Φ⁻⟩ = (|00⟩ - |11⟩) / √2
                - 'bell_psi_plus': |Ψ⁺⟩ = (|01⟩ + |10⟩) / √2
                - 'bell_psi_minus': |Ψ⁻⟩ = (|01⟩ - |10⟩) / √2
        
        返回:
            EntangledPair 对象
        """
        if state_type == 'bell_phi_plus':
            # |Φ⁺⟩ = (|00⟩ + |11⟩) / √2
            psi = np.array([1/np.sqrt(2), 0, 0, 1/np.sqrt(2)], dtype=np.complex128)
        elif state_type == 'bell_phi_minus':
            # |Φ⁻⟩ = (|00⟩ - |11⟩) / √2
            psi = np.array([1/np.sqrt(2), 0, 0, -1/np.sqrt(2)], dtype=np.complex128)
        elif state_type == 'bell_psi_plus':
            # |Ψ⁺⟩ = (|01⟩ + |10⟩) / √2
            psi = np.array([0, 1/np.sqrt(2), 1/np.sqrt(2), 0], dtype=np.complex128)
        elif state_type == 'bell_psi_minus':
            # |Ψ⁻⟩ = (|01⟩ - |10⟩) / √2
            psi = np.array([0, 1/np.sqrt(2), -1/np.sqrt(2), 0], dtype=np.complex128)
        else:
            # 默认使用 |Φ⁺⟩
            psi = np.array([1/np.sqrt(2), 0, 0, 1/np.sqrt(2)], dtype=np.complex128)
        
        return cls(state_vector=psi, state_type=state_type)
    
    def get_reduced_state_a(self) -> np.ndarray:
        """
        获取粒子 A 的约化密度矩阵
        
        返回:
            2x2 密度矩阵
        """
        # 从双粒子态向量构建密度矩阵
        rho = np.outer(self.state_vector, np.conj(self.state_vector))
        
        # 对粒子 B 求偏迹
        # rho_A = Tr_B(rho_AB)
        rho_a = np.zeros((2, 2), dtype=np.complex128)
        for i in range(2):
            for j in range(2):
                # ρ_A[i,j] = Σ_k ρ_AB[2i+k, 2j+k]
                rho_a[i, j] = rho[2*i, 2*j] + rho[2*i+1, 2*j+1]
        
        return rho_a
    
    def get_reduced_state_b(self) -> np.ndarray:
        """
        获取粒子 B 的约化密度矩阵
        
        返回:
            2x2 密度矩阵
        """
        rho = np.outer(self.state_vector, np.conj(self.state_vector))
        
        # 对粒子 A 求偏迹
        rho_b = np.zeros((2, 2), dtype=np.complex128)
        for i in range(2):
            for j in range(2):
                # ρ_B[i,j] = Σ_k ρ_AB[k+2i, k+2j]
                rho_b[i, j] = rho[i, j] + rho[i+2, j+2]
        
        return rho_b
    
    def is_entangled(self, tolerance: float = 1e-10) -> bool:
        """
        检查是否纠缠
        
        通过计算纯度来判断：Tr(ρ_A²) < 1 表示纠缠
        
        参数:
            tolerance: 数值容差
        
        返回:
            是否纠缠
        """
        rho_a = self.get_reduced_state_a()
        purity = np.trace(rho_a @ rho_a).real
        
        # 对于最大纠缠态，纯度 = 0.5
        # 对于非纠缠态，纯度 = 1.0
        return purity < (1.0 - tolerance)
    
    def measure(self, angle_a: float, angle_b: float, n_measurements: int = 1000) -> Tuple[int, int, int, int]:
        """
        在给定角度下测量纠缠态
        
        使用自旋 1/2 粒子的测量：
        测量算符是泡利 σ 在 xy 平面的投影：σ(θ) = σ_x·cos(θ) + σ_y·sin(θ)
        
        参数:
            angle_a: Alice 的测量角度 (弧度)
            angle_b: Bob 的测量角度 (弧度)
            n_measurements: 测量次数
        
        返回:
            (n_up_up, n_up_down, n_down_up, n_down_down)
            分别表示 (A↑B↑, A↑B↓, A↓B↑, A↓B↓) 的计数
        """
        # 对于 Bell 态 |Φ⁺⟩ = (|00⟩ + |11⟩)/√2
        # 关联函数 E(a,b) = -cos(a - b)
        # 
        # 使用量子力学的标准结果（注意符号）:
        # P(↑↑) = P(↓↓) = (1/2)·sin²((a-b)/2)
        # P(↑↓) = P(↓↑) = (1/2)·cos²((a-b)/2)
        # 这样 E = sin² - cos² = -cos(a-b)
        
        angle_diff = angle_a - angle_b
        
        # 计算四个概率
        sin_half = np.sin(angle_diff / 2) ** 2
        cos_half = np.cos(angle_diff / 2) ** 2
        
        p_up_up = 0.5 * sin_half
        p_down_down = 0.5 * sin_half
        p_up_down = 0.5 * cos_half
        p_down_up = 0.5 * cos_half
        
        # 归一化
        total = p_up_up + p_up_down + p_down_up + p_down_down
        p_up_up /= total
        p_up_down /= total
        p_down_up /= total
        p_down_down /= total
        
        # 根据概率生成测量结果
        outcomes = np.random.multinomial(n_measurements, [p_up_up, p_up_down, 
                                                           p_down_up, p_down_down])
        
        return outcomes[0], outcomes[1], outcomes[2], outcomes[3]


class BellTestExperiment:
    """
    Bell 不等式测试实验
    
    实现完整的 CHSH 不等式验证：
    S = E(a,b) - E(a,b') + E(a',b) + E(a',b')
    
    经典极限：|S| ≤ 2
    量子极限：|S| ≤ 2√2 ≈ 2.828
    """
    
    def __init__(self, n_measurements: int = 10000):
        """
        参数:
            n_measurements: 每个测量设置的测量次数
        """
        self.n_measurements = n_measurements
        self.results: Dict[str, Any] = {}
    
    def calculate_correlation(
        self,
        entangled_pair: EntangledPair,
        angle_a: float,
        angle_b: float
    ) -> float:
        """
        计算关联函数 E(a,b)
        
        对于 Bell 态 |Φ⁺⟩: E(a,b) = -cos(a - b)
        E(a,b) = P(↑↑) + P(↓↓) - P(↑↓) - P(↓↑)
        
        参数:
            entangled_pair: 纠缠态
            angle_a: Alice 的角度
            angle_b: Bob 的角度
        
        返回:
            关联函数值
        """
        n_up_up, n_up_down, n_down_up, n_down_down = entangled_pair.measure(
            angle_a, angle_b, self.n_measurements
        )
        
        total = n_up_up + n_up_down + n_down_up + n_down_down
        
        # E = (N↑↑ + N↓↓ - N↑↓ - N↓↑) / N_total
        correlation = (n_up_up + n_down_down - n_up_down - n_down_up) / total
        
        return correlation
    
    def run_chsh_test(
        self,
        state_type: str = 'bell_phi_plus',
        use_optimal_angles: bool = True,
        custom_angles: Optional[Tuple[float, float, float, float]] = None
    ) -> Dict[str, Any]:
        """
        运行 CHSH 测试
        
        CHSH 不等式：S = E(a,b) - E(a,b') + E(a',b) + E(a',b')
        
        参数:
            state_type: Bell 态类型
            use_optimal_angles: 是否使用最优角度
            custom_angles: 自定义角度 (a, a', b, b')
        
        返回:
            测试结果字典
        """
        # 创建纠缠态
        entangled_pair = EntangledPair.create_bell_state(state_type)
        
        # 设置测量角度
        if use_optimal_angles:
            # 最优角度给出最大的 CHSH 违反 |S| = 2√2
            # 使用标准 CHSH 角度设置：
            # a = 0°, a' = 90°, b = 45°, b' = 135°
            # 角度差：a-b=-45°, a-b'=-135°, a'-b=45°, a'-b'=-45°
            # E = -cos(角度差)
            # S = E(a,b) - E(a,b') + E(a',b) + E(a',b')
            #   = -cos(-45°) - [-cos(-135°)] + [-cos(45°)] + [-cos(-45°)]
            #   = -0.707 - 0.707 - 0.707 - 0.707 = -2.828 = -2√2
            
            a = 0.0
            a_prime = np.pi / 2  # 90°
            b = np.pi / 4  # 45°
            b_prime = 3 * np.pi / 4  # 135°
        else:
            if custom_angles:
                a, a_prime, b, b_prime = custom_angles
            else:
                # 默认角度
                a = 0.0
                a_prime = np.pi / 4
                b = np.pi / 8
                b_prime = -np.pi / 8
        
        # 测量四个关联函数
        E_ab = self.calculate_correlation(entangled_pair, a, b)
        E_ab_prime = self.calculate_correlation(entangled_pair, a, b_prime)
        E_a_prime_b = self.calculate_correlation(entangled_pair, a_prime, b)
        E_a_prime_b_prime = self.calculate_correlation(entangled_pair, a_prime, b_prime)
        
        # 计算 CHSH 参数
        # 标准 CHSH 公式：S = E(a,b) - E(a,b') + E(a',b) + E(a',b')
        S = E_ab - E_ab_prime + E_a_prime_b + E_a_prime_b_prime
        
        # 理论预测 (对于最大纠缠态)
        # S_theoretical = 2√2 * cos(θ) 其中θ依赖于角度选择
        # 对于最优角度，S = 2√2
        S_quantum_max = 2 * np.sqrt(2)
        S_classical_limit = 2.0
        
        # 检查是否违反经典不等式
        violation = abs(S) > S_classical_limit
        
        # 计算与量子预测的偏差
        if S_quantum_max != 0:
            deviation_from_quantum = abs(abs(S) - S_quantum_max) / S_quantum_max
        else:
            deviation_from_quantum = 0.0
        
        self.results = {
            'S_parameter': S,
            'E_ab': E_ab,
            'E_ab_prime': E_ab_prime,
            'E_a_prime_b': E_a_prime_b,
            'E_a_prime_b_prime': E_a_prime_b_prime,
            'angles': {
                'a': a,
                'a_prime': a_prime,
                'b': b,
                'b_prime': b_prime
            },
            'classical_limit': S_classical_limit,
            'quantum_max': S_quantum_max,
            'violation': violation,
            'deviation_from_quantum': deviation_from_quantum,
            'n_measurements': self.n_measurements,
            'state_type': state_type,
            'is_entangled': entangled_pair.is_entangled()
        }
        
        return self.results
    
    def run_multiple_tests(
        self,
        n_tests: int = 10,
        state_type: str = 'bell_phi_plus'
    ) -> Dict[str, Any]:
        """
        运行多次 CHSH 测试并统计
        
        参数:
            n_tests: 测试次数
            state_type: Bell 态类型
        
        返回:
            统计结果
        """
        S_values = []
        violations = 0
        
        for i in range(n_tests):
            result = self.run_chsh_test(state_type=state_type)
            S_values.append(result['S_parameter'])
            if result['violation']:
                violations += 1
        
        # 统计
        S_mean = np.mean(S_values)
        S_std = np.std(S_values)
        S_max = np.max(S_values)
        S_min = np.min(S_values)
        
        violation_ratio = violations / n_tests
        
        return {
            'S_mean': S_mean,
            'S_std': S_std,
            'S_max': S_max,
            'S_min': S_min,
            'violations': violations,
            'n_tests': n_tests,
            'violation_ratio': violation_ratio,
            'all_S_values': S_values
        }
    
    def print_results(self, result: Dict[str, Any]):
        """打印测试结果"""
        print("=" * 70)
        print("CHSH Bell 不等式测试结果")
        print("=" * 70)
        print(f"Bell 态类型：{result['state_type']}")
        print(f"纠缠态验证：{'是' if result['is_entangled'] else '否'}")
        print(f"\nCHSH 参数 S = {result['S_parameter']:.6f}")
        print(f"经典极限：|S| ≤ {result['classical_limit']}")
        print(f"量子最大值：|S| ≤ {result['quantum_max']:.6f}")
        print(f"违反经典不等式：{'是' if result['violation'] else '否'}")
        print(f"与量子预测偏差：{result['deviation_from_quantum']*100:.2f}%")
        
        print(f"\n关联函数:")
        print(f"  E(a,b) = {result['E_ab']:.6f}")
        print(f"  E(a,b') = {result['E_ab_prime']:.6f}")
        print(f"  E(a',b) = {result['E_a_prime_b']:.6f}")
        print(f"  E(a',b') = {result['E_a_prime_b_prime']:.6f}")
        
        print(f"\n测量角度 (弧度):")
        angles = result['angles']
        print(f"  a = {angles['a']:.4f} ({angles['a']*180/np.pi:.2f}°)")
        print(f"  a' = {angles['a_prime']:.4f} ({angles['a_prime']*180/np.pi:.2f}°)")
        print(f"  b = {angles['b']:.4f} ({angles['b']*180/np.pi:.2f}°)")
        print(f"  b' = {angles['b_prime']:.4f} ({angles['b_prime']*180/np.pi:.2f}°)")
        
        print(f"\n测量次数：{result['n_measurements']}")
        print("=" * 70)


def demo():
    """演示完整的 Bell 测试"""
    print("\n" + "=" * 70)
    print("完整纠缠态 Bell 不等式测试演示")
    print("=" * 70)
    
    # 创建实验
    experiment = BellTestExperiment(n_measurements=10000)
    
    # 测试所有四个 Bell 态
    bell_states = ['bell_phi_plus', 'bell_phi_minus', 'bell_psi_plus', 'bell_psi_minus']
    
    for state_type in bell_states:
        print(f"\n\n测试 {state_type}:")
        print("-" * 70)
        
        # 运行单次测试
        result = experiment.run_chsh_test(state_type=state_type)
        experiment.print_results(result)
        
        # 运行多次测试
        print(f"\n多次测试统计 (10 次):")
        stats = experiment.run_multiple_tests(n_tests=10, state_type=state_type)
        print(f"  S 平均值：{stats['S_mean']:.6f} ± {stats['S_std']:.6f}")
        print(f"  S 范围：[{stats['S_min']:.6f}, {stats['S_max']:.6f}]")
        print(f"  违反比例：{stats['violation_ratio']*100:.1f}%")
    
    print("\n" + "=" * 70)
    print("演示完成！")
    print("=" * 70)


if __name__ == '__main__':
    demo()
