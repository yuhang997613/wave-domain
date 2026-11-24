"""
基础可视化模块
提供弦理论模拟世界的各种可视化功能
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.gridspec as gridspec
from dataclasses import dataclass
import os
from pathlib import Path


@dataclass
class VisualizationConfig:
    """可视化配置"""
    figsize: Tuple[int, int] = (12, 8)
    dpi: int = 100
    style: str = 'seaborn-v0_8-darkgrid'
    colormap: str = 'viridis'
    animation_fps: int = 30
    output_dir: str = 'visualization_output'


class BaseVisualizer:
    """基础可视化器"""
    
    def __init__(self, config: VisualizationConfig = None):
        """
        参数:
            config: 可视化配置
        """
        self.config = config or VisualizationConfig()
        self.figures: Dict[str, plt.Figure] = {}
        self.axes: Dict[str, plt.Axes] = {}
        
        # 设置样式
        plt.style.use(self.config.style)
        
        # 创建输出目录
        self.output_dir = Path(self.config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def save_figure(self, fig: plt.Figure, name: str, format: str = 'png'):
        """
        保存图形
        
        参数:
            fig: matplotlib 图形
            name: 文件名
            format: 文件格式 (png, pdf, svg)
        """
        filepath = self.output_dir / f"{name}.{format}"
        fig.savefig(filepath, dpi=self.config.dpi, bbox_inches='tight')
        print(f"图形已保存至：{filepath}")
    
    def close_all(self):
        """关闭所有图形"""
        plt.close('all')


class WaveFunctionVisualizer(BaseVisualizer):
    """波函数可视化器"""
    
    def plot_wavefunction(self, psi: np.ndarray, grid: np.ndarray, 
                         title: str = "波函数", show: bool = True):
        """
        绘制波函数
        
        参数:
            psi: 波函数 (复数数组)
            grid: 空间网格
            title: 标题
            show: 是否显示
        
        返回:
            fig, axes
        """
        fig, axes = plt.subplots(2, 2, figsize=self.config.figsize)
        
        # 1. 实部
        ax = axes[0, 0]
        ax.plot(grid, np.real(psi), 'b-', linewidth=2, label='Re(ψ)')
        ax.set_xlabel('位置 x')
        ax.set_ylabel('ψ(x)')
        ax.set_title('波函数实部')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # 2. 虚部
        ax = axes[0, 1]
        ax.plot(grid, np.imag(psi), 'r-', linewidth=2, label='Im(ψ)')
        ax.set_xlabel('位置 x')
        ax.set_ylabel('ψ(x)')
        ax.set_title('波函数虚部')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # 3. 概率密度 |ψ|²
        ax = axes[1, 0]
        probability = np.abs(psi) ** 2
        ax.fill_between(grid, probability, alpha=0.5, color='green')
        ax.plot(grid, probability, 'g-', linewidth=2, label='|ψ|²')
        ax.set_xlabel('位置 x')
        ax.set_ylabel('概率密度')
        ax.set_title('概率密度分布')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # 4. 相位
        ax = axes[1, 1]
        phase = np.angle(psi)
        ax.plot(grid, phase, 'purple', linewidth=2, label='相位')
        ax.set_xlabel('位置 x')
        ax.set_ylabel('相位 (弧度)')
        ax.set_title('波函数相位')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if show:
            plt.show()
        
        return fig, axes
    
    def plot_time_evolution(self, psi_history: List[np.ndarray], 
                           grid: np.ndarray, times: np.ndarray = None,
                           title: str = "波函数时间演化"):
        """
        绘制波函数时间演化
        
        参数:
            psi_history: 波函数历史 (列表)
            grid: 空间网格
            times: 时间数组
            title: 标题
        """
        fig = plt.figure(figsize=self.config.figsize)
        
        if times is None:
            times = np.arange(len(psi_history))
        
        ax = fig.add_subplot(111, projection='3d')
        
        # 创建网格
        X, T = np.meshgrid(grid, times)
        
        # 概率密度
        Z = np.abs(np.array(psi_history)) ** 2
        
        # 绘制 3D 曲面
        surf = ax.plot_surface(T, X, Z, cmap=self.config.colormap, 
                              alpha=0.8, edgecolor='none')
        
        ax.set_xlabel('时间 t')
        ax.set_ylabel('位置 x')
        ax.set_zlabel('概率密度 |ψ|²')
        ax.set_title(title)
        
        # 添加颜色条
        fig.colorbar(surf, shrink=0.5, aspect=10, label='概率密度')
        
        plt.tight_layout()
        plt.show()
        
        return fig, ax
    
    def animate_evolution(self, psi_history: List[np.ndarray], 
                         grid: np.ndarray, interval: int = 50,
                         save_path: str = None):
        """
        创建波函数演化动画
        
        参数:
            psi_history: 波函数历史
            grid: 空间网格
            interval: 帧间隔 (ms)
            save_path: 保存路径
        
        返回:
            animation
        """
        fig, ax = plt.subplots(figsize=self.config.figsize)
        
        line_real, = ax.plot([], [], 'b-', linewidth=2, label='Re(ψ)')
        line_imag, = ax.plot([], [], 'r-', linewidth=2, label='Im(ψ)')
        ax_fill = ax.fill_between([], [], [], alpha=0.3, color='green')[0]
        
        ax.set_xlim(grid.min(), grid.max())
        psi_max = max(np.max(np.abs(p)) for p in psi_history)
        ax.set_ylim(-psi_max * 1.1, psi_max * 1.1)
        ax.set_xlabel('位置 x')
        ax.set_ylabel('ψ(x)')
        ax.set_title('波函数时间演化')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        text_time = ax.text(0.02, 0.95, '', transform=ax.transAxes)
        
        def init():
            line_real.set_data([], [])
            line_imag.set_data([], [])
            text_time.set_text('')
            return line_real, line_imag, text_time
        
        def update(frame):
            psi = psi_history[frame]
            line_real.set_data(grid, np.real(psi))
            line_imag.set_data(grid, np.imag(psi))
            text_time.set_text(f't = {frame}')
            return line_real, line_imag, text_time
        
        anim = FuncAnimation(fig, update, init_func=init, 
                            frames=len(psi_history), interval=interval,
                            blit=True)
        
        if save_path:
            anim.save(save_path, writer='pillow', fps=1000//interval)
            print(f"动画已保存至：{save_path}")
        
        return anim


class StringVibrationVisualizer(BaseVisualizer):
    """弦振动可视化器"""
    
    def plot_string_modes(self, string_system, n_modes: int = 5,
                         title: str = "弦振动模式"):
        """
        绘制弦振动模式
        
        参数:
            string_system: 弦振动系统
            n_modes: 模式数量
            title: 标题
        """
        fig, axes = plt.subplots(n_modes, 1, figsize=(10, 2*n_modes))
        if n_modes == 1:
            axes = [axes]
        
        modes = string_system.get_modes()[:n_modes]
        
        for i, mode in enumerate(modes):
            ax = axes[i]
            x = np.linspace(0, string_system.length, 100)
            # 使用 get_wave_function 方法，t=0 时刻
            y = mode.get_wave_function(x, t=0.0)
            
            ax.plot(x, y, 'b-', linewidth=2)
            ax.fill_between(x, y, alpha=0.3)
            ax.set_title(f'模式 n={i+1}, f = {mode.frequency:.2f} Hz')
            ax.set_xlabel('位置 x')
            ax.set_ylabel('位移 y')
            ax.grid(True, alpha=0.3)
            ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        return fig, axes
    
    def animate_string(self, string_system, mode_index: int = 0,
                      n_frames: int = 100, interval: int = 50,
                      save_path: str = None):
        """
        创建弦振动动画
        
        参数:
            string_system: 弦振动系统
            mode_index: 模式索引
            n_frames: 帧数
            interval: 帧间隔 (ms)
            save_path: 保存路径
        """
        modes = string_system.get_modes()
        if mode_index >= len(modes):
            print(f"错误：模式索引 {mode_index} 超出范围 (0-{len(modes)-1})")
            return None
        
        mode = modes[mode_index]
        x = np.linspace(0, string_system.length, 100)
        
        fig, ax = plt.subplots(figsize=(10, 4))
        line, = ax.plot([], [], 'b-', linewidth=2)
        ax.set_xlim(0, string_system.length)
        ax.set_ylim(-1.5, 1.5)
        ax.set_xlabel('位置 x')
        ax.set_ylabel('位移 y')
        ax.set_title(f'弦振动 - 模式 n={mode_index+1}, f = {mode.frequency:.2f} Hz')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        
        text_time = ax.text(0.02, 0.95, '', transform=ax.transAxes)
        
        # 振动周期
        period = 1.0 / mode.frequency
        t = np.linspace(0, period, n_frames)
        
        def init():
            line.set_data([], [])
            text_time.set_text('')
            return line, text_time
        
        def update(frame):
            # 使用 get_wave_function 方法
            try:
                y = mode.get_wave_function(x, t[frame])
            except:
                # 简化：使用简谐振动
                y = np.sin((mode_index+1) * np.pi * x / string_system.length) * \
                    np.cos(2 * np.pi * mode.frequency * t[frame])
            
            line.set_data(x, y)
            text_time.set_text(f't = {t[frame]*1000:.1f} ms')
            return line, text_time
        
        anim = FuncAnimation(fig, update, init_func=init, 
                            frames=n_frames, interval=interval,
                            blit=True)
        
        if save_path:
            anim.save(save_path, writer='pillow', fps=1000//interval)
            print(f"动画已保存至：{save_path}")
        
        return anim


class QuantumStateVisualizer(BaseVisualizer):
    """量子态可视化器"""
    
    def plot_bloch_sphere(self, state_vector: np.ndarray, 
                         title: str = "Bloch 球表示"):
        """
        绘制 Bloch 球表示 (对于单量子比特)
        
        参数:
            state_vector: 量子态向量
            title: 标题
        """
        fig = plt.figure(figsize=(8, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # 绘制 Bloch 球
        u = np.linspace(0, 2 * np.pi, 100)
        v = np.linspace(0, np.pi, 100)
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones(np.size(u)), np.cos(v))
        
        ax.plot_surface(x, y, z, color='lightblue', alpha=0.3, 
                       edgecolor='none')
        
        # 计算 Bloch 向量
        # |ψ⟩ = cos(θ/2)|0⟩ + e^(iφ)|1⟩
        alpha, beta = state_vector[0], state_vector[1]
        
        # 归一化
        norm = np.sqrt(np.abs(alpha)**2 + np.abs(beta)**2)
        alpha /= norm
        beta /= norm
        
        # 计算角度
        theta = 2 * np.arccos(np.abs(alpha))
        phi = np.angle(beta) - np.angle(alpha)
        
        # Bloch 向量坐标
        bx = np.sin(theta) * np.cos(phi)
        by = np.sin(theta) * np.sin(phi)
        bz = np.cos(theta)
        
        # 绘制 Bloch 向量
        ax.quiver(0, 0, 0, bx, by, bz, color='red', 
                 linewidth=2, arrow_length_ratio=0.1)
        ax.scatter([bx], [by], [bz], color='red', s=50)
        
        # 设置坐标轴
        ax.set_xlim([-1, 1])
        ax.set_ylim([-1, 1])
        ax.set_zlim([-1, 1])
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(title)
        
        # 标注基矢
        ax.text(0, 0, 1.1, '|0⟩', ha='center')
        ax.text(0, 0, -1.1, '|1⟩', ha='center')
        
        plt.tight_layout()
        plt.show()
        
        return fig, ax
    
    def plot_probability_distribution(self, state_vector: np.ndarray,
                                     basis_labels: List[str] = None,
                                     title: str = "概率分布"):
        """
        绘制概率分布
        
        参数:
            state_vector: 量子态向量
            basis_labels: 基矢标签
            title: 标题
        """
        probabilities = np.abs(state_vector) ** 2
        
        if basis_labels is None:
            basis_labels = [f'|{i}⟩' for i in range(len(state_vector))]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(probabilities))
        
        bars = ax.bar(x, probabilities, color='steelblue', alpha=0.7)
        
        # 添加数值标签
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=10)
        
        ax.set_xlabel('基矢')
        ax.set_ylabel('概率')
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(basis_labels)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.show()
        
        return fig, ax


class BellTestVisualizer(BaseVisualizer):
    """Bell 测试可视化器"""
    
    def plot_chsh_results(self, results: Dict[str, Any],
                         title: str = "CHSH 测试结果"):
        """
        绘制 CHSH 测试结果
        
        参数:
            results: 测试结果字典
            title: 标题
        """
        fig, axes = plt.subplots(1, 2, figsize=self.config.figsize)
        
        # 1. 关联函数
        ax = axes[0]
        correlations = ['E(a,b)', 'E(a,b\')', 'E(a\',b)', 'E(a\',b\')']
        values = [
            results['E_ab'],
            results['E_ab_prime'],
            results['E_a_prime_b'],
            results['E_a_prime_b_prime']
        ]
        
        colors = ['blue' if v < 0 else 'red' for v in values]
        bars = ax.bar(correlations, values, color=colors, alpha=0.7)
        ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        ax.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
        ax.axhline(y=-1, color='gray', linestyle='--', alpha=0.5)
        ax.set_ylabel('关联函数值')
        ax.set_title('关联函数')
        ax.grid(True, alpha=0.3, axis='y')
        
        # 旋转 x 轴标签
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        
        # 2. CHSH 参数
        ax = axes[1]
        S = results['S_parameter']
        S_classical = results['classical_limit']
        S_quantum = results['quantum_max']
        
        x = [0, 1, 2]
        y = [S_classical, S_quantum, abs(S)]
        labels = ['经典极限\n|S|≤2', '量子最大值\n|S|≤2√2', f'实验值\n|S|={abs(S):.3f}']
        colors = ['gray', 'green', 'red' if abs(S) > S_classical else 'blue']
        
        bars = ax.bar(x, y, color=colors, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel('|S| 值')
        ax.set_title('CHSH 参数')
        ax.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{y[i]:.3f}',
                   ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        return fig, axes
    
    def plot_violation_statistics(self, stats: Dict[str, Any],
                                 title: str = "Bell 不等式违反统计"):
        """
        绘制违反统计
        
        参数:
            stats: 统计字典
            title: 标题
        """
        fig, axes = plt.subplots(1, 2, figsize=self.config.figsize)
        
        # 1. S 值分布
        ax = axes[0]
        S_values = stats.get('all_S_values', [])
        
        if S_values:
            ax.hist(S_values, bins=10, edgecolor='black', alpha=0.7)
            ax.axvline(x=stats['S_mean'], color='red', linestyle='-', 
                      linewidth=2, label=f'平均值：{stats["S_mean"]:.3f}')
            ax.axvline(x=2.0, color='gray', linestyle='--', 
                      linewidth=2, label='经典极限')
            ax.axvline(x=2*np.sqrt(2), color='green', linestyle='--', 
                      linewidth=2, label=f'量子最大值：{2*np.sqrt(2):.3f}')
            ax.set_xlabel('S 值')
            ax.set_ylabel('频数')
            ax.set_title('S 值分布')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # 2. 违反比例
        ax = axes[1]
        violation_ratio = stats.get('violation_ratio', 0)
        n_tests = stats.get('n_tests', 0)
        
        categories = ['违反', '未违反']
        counts = [int(violation_ratio * n_tests), int((1-violation_ratio) * n_tests)]
        colors = ['red', 'blue']
        
        wedges, texts, autotexts = ax.pie(counts, labels=categories, 
                                         colors=colors, autopct='%1.1f%%',
                                         startangle=90)
        ax.set_title(f'违反比例 ({n_tests}次测试)')
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        return fig, axes


def demo():
    """演示可视化功能"""
    print("=" * 70)
    print("基础可视化功能演示")
    print("=" * 70)
    
    # 1. 波函数可视化
    print("\n[1/5] 波函数可视化...")
    psi = np.exp(-0.5 * np.linspace(-5, 5, 100)**2) * \
          np.exp(1j * 2 * np.linspace(-5, 5, 100))
    grid = np.linspace(-5, 5, 100)
    
    wf_viz = WaveFunctionVisualizer()
    wf_viz.plot_wavefunction(psi, grid, title="高斯波包")
    
    # 2. 弦振动可视化
    print("\n[2/5] 弦振动可视化...")
    from src.string_vib import StringVibration
    string_sys = StringVibration(length=1.0, tension=100.0, 
                                mass_density=0.01, modes=[])
    string_viz = StringVibrationVisualizer()
    string_viz.plot_string_modes(string_sys, n_modes=3)
    
    # 3. 量子态可视化
    print("\n[3/5] 量子态可视化...")
    from src.quantum import QuantumNeuralPair
    from src.core import QuantumState
    state = QuantumState.from_vector(np.array([1/np.sqrt(2), 1/np.sqrt(2)]), 
                                    basis='computational')
    qm_viz = QuantumStateVisualizer()
    qm_viz.plot_probability_distribution(state.state_vector.data,
                                        title="量子比特概率分布")
    
    # 4. Bell 测试可视化
    print("\n[4/5] Bell 测试可视化...")
    from src.validation import BellTestExperiment
    experiment = BellTestExperiment(n_measurements=10000)
    result = experiment.run_chsh_test(state_type='bell_phi_plus')
    bell_viz = BellTestVisualizer()
    bell_viz.plot_chsh_results(result)
    
    # 5. 保存所有图形
    print("\n[5/5] 保存图形...")
    print(f"图形将保存至：{wf_viz.output_dir}")
    
    print("\n" + "=" * 70)
    print("演示完成！")
    print("=" * 70)


if __name__ == '__main__':
    demo()
