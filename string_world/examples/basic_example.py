"""
弦理论模拟世界 - 基础示例

本示例演示核心数据结构的基本用法
"""

import numpy as np
import sys
from pathlib import Path

# 添加 src 到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / 'src'))

from core import ComplexTensor, QuantumState, DensityMatrix


def example_complex_tensor():
    """复数张量示例"""
    print("=" * 60)
    print("复数张量示例")
    print("=" * 60)
    
    # 创建随机复数张量
    tensor = ComplexTensor.random((2, 2), seed=42)
    print(f"\n随机张量：{tensor}")
    print(f"张量数据:\n{tensor.data}")
    print(f"张量范数：{tensor.norm():.6f}")
    
    # 归一化
    normalized = tensor.normalize()
    print(f"\n归一化后范数：{normalized.norm():.6f}")
    
    # 创建单位张量
    identity = ComplexTensor.identity(2)
    print(f"\n单位张量:\n{identity.data}")
    
    # 张量积
    result = tensor.tensor_product(identity)
    print(f"\n张量积形状：{result.shape}")
    
    # 厄米共轭
    dagger = tensor.dagger()
    print(f"\n厄米共轭:\n{dagger.data}")
    
    print()


def example_quantum_state():
    """量子态示例"""
    print("=" * 60)
    print("量子态示例")
    print("=" * 60)
    
    # 创建基态
    ground = QuantumState.ground_state(n_levels=2)
    print(f"\n基态：{ground}")
    print(f"态向量：{ground.state_vector.data}")
    
    # 创建激发态
    excited = QuantumState.excited_state(n=1, n_levels=2)
    print(f"\n激发态：{excited}")
    print(f"态向量：{excited.state_vector.data}")
    
    # 创建叠加态
    super_pos = QuantumState.superposition(
        [ground, excited],
        coefficients=[1/np.sqrt(2), 1/np.sqrt(2)]
    )
    print(f"\n叠加态：{super_pos}")
    print(f"态向量：{super_pos.state_vector.data}")
    
    # 计算保真度
    fidelity_ground = ground.fidelity(super_pos)
    fidelity_excited = excited.fidelity(super_pos)
    print(f"\n与基态的保真度：{fidelity_ground:.6f}")
    print(f"与激发态的保真度：{fidelity_excited:.6f}")
    
    # 纠缠
    entangled = ground.entangle_with(excited)
    print(f"\n纠缠态：{entangled}")
    print(f"纠缠态形状：{entangled.state_vector.shape}")
    
    # 转换为密度矩阵
    density = super_pos.to_density_matrix()
    print(f"\n密度矩阵纯度：{density.purity():.6f}")
    print(f"冯·诺依曼熵：{density.von_neumann_entropy():.6f}")
    
    print()


def example_time_evolution():
    """时间演化示例"""
    print("=" * 60)
    print("时间演化示例")
    print("=" * 60)
    
    # 创建初始态 (基态)
    initial_state = QuantumState.ground_state(n_levels=2)
    print(f"\n初始态：{initial_state}")
    
    # 创建哈密顿量 (简单的 2x2 矩阵)
    # H = ℏω σ_x (Rabi 振荡)
    omega = 1.0e15  # 角频率
    hbar = 1.054571817e-34  # 普朗克常数
    
    hamiltonian_data = np.array([
        [0, hbar * omega / 2],
        [hbar * omega / 2, 0]
    ], dtype=np.complex128)
    
    hamiltonian = ComplexTensor(data=hamiltonian_data)
    print(f"哈密顿量:\n{hamiltonian.data}")
    
    # 时间演化
    dt = 1.0e-18  # 1 阿秒
    n_steps = 10
    
    print(f"\n时间演化 {n_steps} 步，每步 {dt*1e18:.1f} 阿秒")
    print("-" * 60)
    
    current_state = initial_state
    for i in range(n_steps):
        # 计算处于基态的概率
        prob_ground = current_state.fidelity(initial_state)
        
        print(f"t = {i*dt*1e15:.2f} fs: "
              f"P(ground) = {prob_ground:.6f}")
        
        # 演化一步
        current_state = current_state.evolve(hamiltonian, dt)
    
    print("-" * 60)
    print(f"\n最终态：{current_state}")
    
    print()


def example_density_matrix():
    """密度矩阵示例"""
    print("=" * 60)
    print("密度矩阵示例")
    print("=" * 60)
    
    # 纯态密度矩阵
    pure_state = QuantumState.superposition(
        [QuantumState.ground_state(2), 
         QuantumState.excited_state(1, 2)],
        coefficients=[1/np.sqrt(2), 1/np.sqrt(2)]
    )
    rho_pure = pure_state.to_density_matrix()
    
    print(f"纯态密度矩阵:")
    print(f"纯度：{rho_pure.purity():.6f} (应该接近 1)")
    print(f"熵：{rho_pure.von_neumann_entropy():.6f} (应该接近 0)")
    print(f"矩阵:\n{rho_pure.matrix.data}")
    
    # 混合态密度矩阵 (手动创建)
    # ρ = p|0⟩⟨0| + (1-p)|1⟩⟨1|
    p = 0.7
    mixed_data = np.array([
        [p, 0],
        [0, 1-p]
    ], dtype=np.complex128)
    rho_mixed = DensityMatrix(matrix=ComplexTensor(data=mixed_data))
    
    print(f"\n混合态密度矩阵 (p={p}):")
    print(f"纯度：{rho_mixed.purity():.6f} (应该 < 1)")
    print(f"熵：{rho_mixed.von_neumann_entropy():.6f} (应该 > 0)")
    print(f"矩阵:\n{rho_mixed.matrix.data}")
    
    print()


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("弦理论模拟世界 - 核心功能演示")
    print("=" * 60 + "\n")
    
    # 运行示例
    example_complex_tensor()
    example_quantum_state()
    example_time_evolution()
    example_density_matrix()
    
    print("=" * 60)
    print("演示完成!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
