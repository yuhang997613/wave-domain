"""
弦理论模拟世界 - 物理验证模块

本模块实现物理验证功能:
1. 与谐振子解析解对比
2. Bell 不等式验证
3. 弦理论能量量子化验证
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
from numpy.typing import NDArray
from scipy import linalg


@dataclass
class HarmonicOscillatorValidator:
    """
    谐振子验证器
    
    验证量子模块的谐振子模拟是否与解析解一致
    
    解析解:
        E_n = ℏω(n + 1/2)
        ψ_n(x) = (mω/πℏ)^(1/4) * (1/√(2^n n!)) * H_n(ξ) * e^(-ξ²/2)
        其中 ξ = √(mω/ℏ) x
    """
    
    hbar: float = 1.0  # 约化普朗克常数
    m: float = 1.0     # 质量
    omega: float = 1.0 # 角频率
    n_levels: int = 5  # 能级数
    
    def analytical_energy(self, n: int) -> float:
        """
        计算谐振子解析解能量
        
        参数:
            n: 量子数
        
        返回:
            能量本征值
        """
        return self.hbar * self.omega * (n + 0.5)
    
    def analytical_wavefunction(self, n: int, x: NDArray) -> NDArray:
        """
        计算谐振子解析解波函数
        
        参数:
            n: 量子数
            x: 位置数组
        
        返回:
            波函数值
        """
        # 无量纲化坐标
        xi = np.sqrt(self.m * self.omega / self.hbar) * x
        
        # Hermite 多项式
        H_n = self._hermite_polynomial(n, xi)
        
        # 归一化系数
        norm = (self.m * self.omega / (np.pi * self.hbar))**(1/4) / np.sqrt(2**n * self._factorial(n))
        
        # 波函数
        psi = norm * H_n * np.exp(-xi**2 / 2)
        
        return psi
    
    def _hermite_polynomial(self, n: int, x: NDArray) -> NDArray:
        """
        计算 Hermite 多项式
        
        参数:
            n: 阶数
            x: 自变量
        
        返回:
            Hermite 多项式值
        """
        if n == 0:
            return np.ones_like(x)
        elif n == 1:
            return 2 * x
        else:
            H_nm2 = np.ones_like(x)
            H_nm1 = 2 * x
            for k in range(2, n + 1):
                H_n = 2 * x * H_nm1 - 2 * (k - 1) * H_nm2
                H_nm2 = H_nm1
                H_nm1 = H_n
            return H_n
    
    def _factorial(self, n: int) -> int:
        """计算阶乘"""
        if n <= 1:
            return 1
        return n * self._factorial(n - 1)
    
    def validate_energies(self, 
                         computed_energies: NDArray,
                         tolerance: float = 0.01) -> Dict[str, float]:
        """
        验证能量本征值
        
        参数:
            computed_energies: 计算得到的能量
            tolerance: 容差
        
        返回:
            验证结果
        """
        n_computed = len(computed_energies)
        analytical_energies = np.array([self.analytical_energy(n) for n in range(n_computed)])
        
        # 计算相对误差
        relative_errors = np.abs(computed_energies - analytical_energies) / np.abs(analytical_energies)
        
        # 统计
        max_error = np.max(relative_errors)
        mean_error = np.mean(relative_errors)
        passed = max_error < tolerance
        
        return {
            'max_relative_error': max_error,
            'mean_relative_error': mean_error,
            'passed': passed,
            'tolerance': tolerance,
            'n_levels': n_computed
        }
    
    def validate_wavefunctions(self,
                              computed_wavefunctions: NDArray,
                              x_grid: NDArray,
                              tolerance: float = 0.05) -> Dict[str, float]:
        """
        验证波函数
        
        参数:
            computed_wavefunctions: 计算的波函数 (n_levels, n_points)
            x_grid: 位置网格
            tolerance: 容差
        
        返回:
            验证结果
        """
        n_levels = computed_wavefunctions.shape[0]
        
        errors = []
        overlaps = []
        
        for n in range(n_levels):
            # 解析解波函数
            psi_analytical = self.analytical_wavefunction(n, x_grid)
            
            # 计算的波函数
            psi_computed = computed_wavefunctions[n]
            
            # 归一化
            psi_analytical = psi_analytical / np.sqrt(np.trapz(np.abs(psi_analytical)**2, x_grid))
            psi_computed = psi_computed / np.sqrt(np.trapz(np.abs(psi_computed)**2, x_grid))
            
            # 计算重叠积分
            overlap = np.abs(np.trapz(np.conj(psi_analytical) * psi_computed, x_grid))
            overlaps.append(overlap)
            
            # 计算误差
            error = np.sqrt(np.trapz(np.abs(psi_analytical - psi_computed)**2, x_grid))
            errors.append(error)
        
        # 统计
        max_error = np.max(errors)
        mean_error = np.mean(errors)
        min_overlap = np.min(overlaps)
        mean_overlap = np.mean(overlaps)
        
        passed = min_overlap > (1 - tolerance)
        
        return {
            'max_error': max_error,
            'mean_error': mean_error,
            'min_overlap': min_overlap,
            'mean_overlap': mean_overlap,
            'passed': passed,
            'tolerance': tolerance,
            'n_levels': n_levels
        }
    
    def create_hamiltonian(self, n_points: int = 100, 
                          x_range: Tuple[float, float] = (-5, 5)) -> NDArray:
        """
        创建谐振子哈密顿量矩阵
        
        参数:
            n_points: 网格点数
            x_range: 位置范围
        
        返回:
            哈密顿量矩阵
        """
        # 创建网格
        x = np.linspace(x_range[0], x_range[1], n_points)
        dx = x[1] - x[0]
        
        # 动能算符 (二阶导数)
        kinetic = np.zeros((n_points, n_points))
        for i in range(n_points):
            if i > 0:
                kinetic[i, i-1] = -1
            kinetic[i, i] = 2
            if i < n_points - 1:
                kinetic[i, i+1] = -1
        kinetic = kinetic / (2 * self.m * dx**2)
        
        # 势能算符
        potential = np.diag(0.5 * self.m * self.omega**2 * x**2)
        
        # 哈密顿量
        H = kinetic + potential
        
        return H


@dataclass
class BellInequalityValidator:
    """
    Bell 不等式验证器 (CHSH 不等式)
    
    CHSH 不等式:
        S = E(a,b) - E(a,b') + E(a',b) + E(a',b')
        |S| ≤ 2 (经典)
        |S| ≤ 2√2 (量子)
    """
    
    n_measurements: int = 1000  # 测量次数
    
    def create_bell_state(self, state_type: str = 'phi_plus') -> NDArray:
        """
        创建 Bell 态
        
        参数:
            state_type: Bell 态类型 ('phi_plus', 'phi_minus', 'psi_plus', 'psi_minus')
        
        返回:
            Bell 态向量
        """
        if state_type == 'phi_plus':
            # |Φ⁺⟩ = (|00⟩ + |11⟩) / √2
            return np.array([1/np.sqrt(2), 0, 0, 1/np.sqrt(2)])
        elif state_type == 'phi_minus':
            # |Φ⁻⟩ = (|00⟩ - |11⟩) / √2
            return np.array([1/np.sqrt(2), 0, 0, -1/np.sqrt(2)])
        elif state_type == 'psi_plus':
            # |Ψ⁺⟩ = (|01⟩ + |10⟩) / √2
            return np.array([0, 1/np.sqrt(2), 1/np.sqrt(2), 0])
        elif state_type == 'psi_minus':
            # |Ψ⁻⟩ = (|01⟩ - |10⟩) / √2
            return np.array([0, 1/np.sqrt(2), -1/np.sqrt(2), 0])
        else:
            raise ValueError(f"Unknown state type: {state_type}")
    
    def measurement_operator(self, theta: float, phi: float = 0.0) -> NDArray:
        """
        创建测量算符
        
        参数:
            theta: 极角
            phi: 方位角
        
        返回:
            测量算符 (Pauli 矩阵的线性组合)
        """
        # Pauli 矩阵
        sigma_x = np.array([[0, 1], [1, 0]])
        sigma_y = np.array([[0, -1j], [1j, 0]])
        sigma_z = np.array([[1, 0], [0, -1]])
        
        # 测量方向
        n_x = np.sin(theta) * np.cos(phi)
        n_y = np.sin(theta) * np.sin(phi)
        n_z = np.cos(theta)
        
        # 测量算符
        M = n_x * sigma_x + n_y * sigma_y + n_z * sigma_z
        
        return M
    
    def chsh_operator(self, 
                     theta_a: float, theta_ap: float,
                     theta_b: float, theta_bp: float,
                     phi_a: float = 0.0, phi_ap: float = 0.0,
                     phi_b: float = 0.0, phi_bp: float = 0.0) -> NDArray:
        """
        创建 CHSH 算符
        
        参数:
            theta_a, theta_ap: Alice 的测量角度
            theta_b, theta_bp: Bob 的测量角度
            phi_a, phi_ap: Alice 的方位角
            phi_b, phi_bp: Bob 的方位角
        
        返回:
            CHSH 算符
        """
        # 测量算符
        A = self.measurement_operator(theta_a, phi_a)
        Ap = self.measurement_operator(theta_ap, phi_ap)
        B = self.measurement_operator(theta_b, phi_b)
        Bp = self.measurement_operator(theta_bp, phi_bp)
        
        # 张量积
        AB = np.kron(A, B)
        ABp = np.kron(A, Bp)
        ApB = np.kron(Ap, B)
        ApBp = np.kron(Ap, Bp)
        
        # CHSH 算符
        S_op = AB - ABp + ApB + ApBp
        
        return S_op
    
    def compute_chsh_expectation(self,
                                state: NDArray,
                                theta_a: float, theta_ap: float,
                                theta_b: float, theta_bp: float,
                                phi_a: float = 0.0, phi_ap: float = 0.0,
                                phi_b: float = 0.0, phi_bp: float = 0.0) -> complex:
        """
        计算 CHSH 期望值
        
        参数:
            state: 量子态
            theta_a, theta_ap: Alice 的测量角度
            theta_b, theta_bp: Bob 的测量角度
            phi_a, phi_ap: Alice 的方位角
            phi_b, phi_bp: Bob 的方位角
        
        返回:
            CHSH 期望值
        """
        # CHSH 算符
        S_op = self.chsh_operator(theta_a, theta_ap, theta_b, theta_bp,
                                 phi_a, phi_ap, phi_b, phi_bp)
        
        # 期望值
        expectation = np.vdot(state, S_op @ state)
        
        return expectation
    
    def validate_chsh_violation(self,
                               state_type: str = 'phi_plus',
                               n_tests: int = 10) -> Dict[str, Any]:
        """
        验证 CHSH 不等式违背
        
        参数:
            state_type: Bell 态类型
            n_tests: 测试次数
        
        返回:
            验证结果
        """
        # 创建 Bell 态
        state = self.create_bell_state(state_type)
        
        # 最优测量角度 (使 CHSH 值最大)
        # Alice: a = 0, a' = π/2
        # Bob: b = π/4, b' = 3π/4
        theta_a = 0.0
        theta_ap = np.pi / 2
        theta_b = np.pi / 4
        theta_bp = 3 * np.pi / 4
        
        # 计算 CHSH 值
        chsh_value = self.compute_chsh_expectation(
            state, theta_a, theta_ap, theta_b, theta_bp
        )
        
        # 经典上限和量子上限
        classical_bound = 2.0
        quantum_bound = 2 * np.sqrt(2)
        
        # 判断是否违背
        violated = np.abs(chsh_value) > classical_bound
        
        # 理论值 (应该是 2√2)
        theoretical_value = quantum_bound
        
        # 相对误差
        relative_error = np.abs(np.abs(chsh_value) - theoretical_value) / theoretical_value
        
        return {
            'chsh_value': float(np.abs(chsh_value)),
            'classical_bound': classical_bound,
            'quantum_bound': quantum_bound,
            'violated': violated,
            'theoretical_value': theoretical_value,
            'relative_error': relative_error,
            'state_type': state_type,
            'passed': violated and relative_error < 0.01
        }
    
    def simulate_measurements(self,
                             state: NDArray,
                             theta_a: float, theta_b: float,
                             n_measurements: Optional[int] = None) -> Tuple[float, float]:
        """
        模拟量子测量
        
        参数:
            state: 量子态
            theta_a: Alice 的测量角度
            theta_b: Bob 的测量角度
            n_measurements: 测量次数
        
        返回:
            关联函数值
        """
        if n_measurements is None:
            n_measurements = self.n_measurements
        
        # 测量算符
        A = self.measurement_operator(theta_a)
        B = self.measurement_operator(theta_b)
        
        # 联合测量算符
        AB = np.kron(A, B)
        
        # 期望值
        expectation = np.vdot(state, AB @ state)
        
        # 模拟测量结果
        results = []
        for _ in range(n_measurements):
            # 随机测量结果 (±1)
            prob_plus = (1 + expectation.real) / 2
            result = 1 if np.random.random() < prob_plus else -1
            results.append(result)
        
        # 统计平均值
        mean_result = np.mean(results)
        
        return expectation.real, mean_result


@dataclass
class StringTheoryValidator:
    """
    弦理论验证器
    
    验证弦振动模块的能量量子化
    """
    
    def validate_energy_quantization(self,
                                    string_modes: List[Any],
                                    tolerance: float = 0.05) -> Dict[str, Any]:
        """
        验证弦能量量子化
        
        参数:
            string_modes: 弦模式列表
            tolerance: 容差
        
        返回:
            验证结果
        """
        if not string_modes:
            return {'passed': False, 'error': 'No string modes provided'}
        
        # 提取能量
        energies = []
        mode_numbers = []
        
        for mode in string_modes:
            if hasattr(mode, 'energy'):
                energies.append(mode.energy)
                mode_numbers.append(mode.mode_number if hasattr(mode, 'mode_number') else len(energies))
        
        if len(energies) < 2:
            return {'passed': False, 'error': 'Not enough modes'}
        
        # 检查能量是否等间距 (谐振子特征)
        energy_diffs = np.diff(energies)
        mean_diff = np.mean(energy_diffs)
        std_diff = np.std(energy_diffs)
        
        # 相对标准差
        relative_std = std_diff / mean_diff if mean_diff > 0 else float('inf')
        
        # 判断是否量子化
        quantized = relative_std < tolerance
        
        return {
            'passed': quantized,
            'mean_energy_spacing': mean_diff,
            'std_energy_spacing': std_diff,
            'relative_std': relative_std,
            'n_modes': len(energies),
            'energies': energies[:10],  # 只显示前 10 个
            'tolerance': tolerance
        }
    
    def validate_mode_frequencies(self,
                                 string_modes: List[Any],
                                 length: float = 1.0,
                                 tension: float = 100.0,
                                 linear_density: float = 0.01,
                                 tolerance: float = 0.05) -> Dict[str, Any]:
        """
        验证弦模式频率
        
        理论频率: f_n = n * v / (2L) = n / (2L) * √(T/μ)
        
        参数:
            string_modes: 弦模式列表
            length: 弦长度
            tension: 张力
            linear_density: 线密度
            tolerance: 容差
        
        返回:
            验证结果
        """
        if not string_modes:
            return {'passed': False, 'error': 'No string modes provided'}
        
        # 波速
        v = np.sqrt(tension / linear_density)
        
        # 理论基频
        f_1 = v / (2 * length)
        
        # 提取频率
        frequencies = []
        mode_numbers = []
        
        for mode in string_modes:
            if hasattr(mode, 'frequency'):
                frequencies.append(mode.frequency)
                mode_numbers.append(mode.mode_number if hasattr(mode, 'mode_number') else len(frequencies))
        
        if len(frequencies) < 2:
            return {'passed': False, 'error': 'Not enough modes'}
        
        # 计算理论频率
        theoretical_frequencies = np.array(mode_numbers) * f_1
        
        # 计算相对误差
        relative_errors = np.abs(np.array(frequencies) - theoretical_frequencies) / theoretical_frequencies
        
        # 统计
        max_error = np.max(relative_errors)
        mean_error = np.mean(relative_errors)
        
        passed = max_error < tolerance
        
        return {
            'passed': passed,
            'max_relative_error': max_error,
            'mean_relative_error': mean_error,
            'n_modes': len(frequencies),
            'frequencies': frequencies[:10],
            'theoretical_frequencies': theoretical_frequencies[:10].tolist(),
            'tolerance': tolerance
        }


def run_physics_validation() -> Dict[str, Any]:
    """
    运行完整的物理验证
    
    返回:
        验证结果汇总
    """
    results = {}
    
    # 1. 谐振子验证
    print("运行谐振子验证...")
    ho_validator = HarmonicOscillatorValidator()
    
    # 创建哈密顿量并求解
    H = ho_validator.create_hamiltonian(n_points=100)
    eigenvalues, eigenvectors = np.linalg.eigh(H)
    
    # 验证能量
    energy_result = ho_validator.validate_energies(eigenvalues[:5])
    results['harmonic_oscillator_energy'] = energy_result
    
    # 验证波函数
    x_grid = np.linspace(-5, 5, 100)
    wavefunctions = eigenvectors[:, :5].T
    wavefunction_result = ho_validator.validate_wavefunctions(wavefunctions, x_grid)
    results['harmonic_oscillator_wavefunctions'] = wavefunction_result
    
    # 2. Bell 不等式验证
    print("运行 Bell 不等式验证...")
    bell_validator = BellInequalityValidator()
    chsh_result = bell_validator.validate_chsh_violation(state_type='phi_plus')
    results['bell_inequality_chsh'] = chsh_result
    
    # 3. 弦理论验证 (需要弦振动模块数据)
    print("弦理论验证需要弦振动模块数据，跳过...")
    results['string_theory'] = {'status': 'skipped', 'reason': 'Requires string vibration data'}
    
    return results


def main():
    """主函数"""
    print("=" * 70)
    print("弦理论模拟世界 - 物理验证")
    print("=" * 70 + "\n")
    
    try:
        # 运行物理验证
        results = run_physics_validation()
        
        # 打印结果
        print("\n" + "=" * 70)
        print("物理验证结果")
        print("=" * 70)
        
        # 谐振子验证
        print("\n1. 谐振子验证:")
        print(f"   能量验证：{'✓ 通过' if results['harmonic_oscillator_energy']['passed'] else '✗ 失败'}")
        print(f"   最大相对误差：{results['harmonic_oscillator_energy']['max_relative_error']*100:.2f}%")
        print(f"   平均相对误差：{results['harmonic_oscillator_energy']['mean_relative_error']*100:.2f}%")
        
        print(f"\n   波函数验证：{'✓ 通过' if results['harmonic_oscillator_wavefunctions']['passed'] else '✗ 失败'}")
        print(f"   最小重叠积分：{results['harmonic_oscillator_wavefunctions']['min_overlap']*100:.2f}%")
        print(f"   平均重叠积分：{results['harmonic_oscillator_wavefunctions']['mean_overlap']*100:.2f}%")
        
        # Bell 不等式验证
        print("\n2. Bell 不等式验证 (CHSH):")
        print(f"   CHSH 值：{results['bell_inequality_chsh']['chsh_value']:.4f}")
        print(f"   经典上限：{results['bell_inequality_chsh']['classical_bound']}")
        print(f"   量子上限：{results['bell_inequality_chsh']['quantum_bound']:.4f}")
        print(f"   违背经典不等式：{'✓ 是' if results['bell_inequality_chsh']['violated'] else '✗ 否'}")
        print(f"   相对误差：{results['bell_inequality_chsh']['relative_error']*100:.2f}%")
        
        # 弦理论验证
        print("\n3. 弦理论验证:")
        print(f"   状态：{results['string_theory']['status']}")
        if results['string_theory']['status'] == 'skipped':
            print(f"   原因：{results['string_theory']['reason']}")
        
        print("\n" + "=" * 70)
        print("物理验证完成！✓")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n✗ 验证失败：{e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
