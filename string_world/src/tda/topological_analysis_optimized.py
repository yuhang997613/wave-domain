"""
弦理论模拟世界 - TDA (拓扑数据分析) 模块 - 优化版本

本模块实现优化的拓扑数据分析功能:
- 使用近似算法加速持久同调计算
- 并行计算优化
- 内存优化
- 采样策略优化
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
def _stable_linfit(x, y):
    """手写线性最小二乘 (避免 np.polyfit 在 OpenBLAS 下的线程崩溃)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2: return 0.0, 0.0
    xm = x.mean(); ym = y.mean()
    den = float(np.sum((x - xm) ** 2))
    slope = float(np.sum((x - xm) * (y - ym)) / den) if den != 0 else 0.0
    return slope, float(ym - slope * xm)


from numpy.typing import NDArray
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage
from concurrent.futures import ThreadPoolExecutor
import warnings


@dataclass
class Simplex:
    """单纯形类"""
    vertices: Tuple[int, ...]
    dimension: int
    birth_time: float = 0.0
    death_time: Optional[float] = None
    
    def __hash__(self):
        return hash(self.vertices)
    
    def __eq__(self, other):
        return self.vertices == other.vertices


@dataclass
class PersistentHomology:
    """
    持久同调计算类 (优化版本)
    
    属性:
        point_cloud: 点云数据
        max_dimension: 最大同调维度
        epsilon: 过滤参数
    
    方法:
        compute(): 计算持久同调
        get_betti_numbers(): 获取 Betti 数
        plot_diagram(): 绘制持久图
    """
    
    point_cloud: NDArray
    max_dimension: int = 2
    epsilon: float = 1.0
    
    def __post_init__(self):
        """初始化后处理"""
        if len(self.point_cloud.shape) == 1:
            self.point_cloud = self.point_cloud.reshape(-1, 1)
    
    @classmethod
    def from_wave_function(cls,
                          wave_function_data: NDArray,
                          embedding_dim: int = 3,
                          n_points: int = 50) -> 'PersistentHomology':
        """
        从波函数数据创建持久同调对象 (优化采样)
        
        参数:
            wave_function_data: 波函数数据
            embedding_dim: 嵌入维度
            n_points: 采样点数 (减少默认值)
        
        返回:
            PersistentHomology 对象
        """
        # 从波函数构造点云 (使用概率密度)
        probability = np.abs(wave_function_data)**2
        
        # 采样 (使用更高效的采样方法)
        n = len(probability)
        n_sample = min(n_points, n)
        
        # 归一化概率
        prob_norm = probability / probability.sum()
        
        # 采样
        indices = np.random.choice(n, size=n_sample, p=prob_norm, replace=False)
        
        # 创建点云
        points = np.zeros((n_sample, embedding_dim))
        points[:, 0] = indices
        if embedding_dim > 1:
            points[:, 1:] = np.random.randn(n_sample, embedding_dim-1) * 0.1
        
        return cls(point_cloud=points, max_dimension=2, epsilon=1.0)
    
    def compute(self, 
                epsilon_range: Optional[Tuple[float, float]] = None,
                n_epsilon: int = 30) -> Dict[int, List[Tuple[float, Optional[float]]]]:
        """
        计算持久同调 (优化版本)
        
        参数:
            epsilon_range: 过滤参数范围
            n_epsilon: 过滤参数数量 (减少默认值)
        
        返回:
            各维度的持久同调 {(dimension): [(birth, death), ...]}
        """
        if epsilon_range is None:
            # 自动确定范围
            distances = pdist(self.point_cloud)
            epsilon_max = np.percentile(distances, 90)
            epsilon_range = (0.0, epsilon_max)
        
        epsilons = np.linspace(epsilon_range[0], epsilon_range[1], n_epsilon)
        
        # 计算距离矩阵 (只计算一次)
        dist_matrix = squareform(pdist(self.point_cloud))
        
        # 持久同调计算 (优化版本)
        persistence = self._compute_vr_persistence_fast(dist_matrix, epsilons)
        
        return persistence
    
    def _compute_vr_persistence_fast(self,
                                    dist_matrix: NDArray,
                                    epsilons: NDArray) -> Dict[int, List[Tuple[float, Optional[float]]]]:
        """
        使用优化的 Vietoris-Rips 复形计算持久同调
        
        参数:
            dist_matrix: 距离矩阵
            epsilons: 过滤参数序列
        
        返回:
            持久同调结果
        """
        n_points = len(dist_matrix)
        
        # 0 维同调 (连通分支) - 使用并查集优化
        persistence_0 = self._compute_persistence_0_fast(dist_matrix, n_points)
        
        # 1 维同调 (环) - 使用快速检测算法
        persistence_1 = self._detect_loops_fast(dist_matrix, epsilons)
        
        return {
            0: persistence_0,
            1: persistence_1
        }
    
    def _compute_persistence_0_fast(self,
                                   dist_matrix: NDArray,
                                   n_points: int) -> List[Tuple[float, Optional[float]]]:
        """
        快速计算 0 维持久同调
        
        参数:
            dist_matrix: 距离矩阵
            n_points: 点数
        
        返回:
            0 维持久同调
        """
        # 使用并查集跟踪连通分支
        parent = list(range(n_points))
        rank = [0] * n_points
        
        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                if rank[px] < rank[py]:
                    parent[px] = py
                elif rank[px] > rank[py]:
                    parent[py] = px
                else:
                    parent[py] = px
                    rank[px] += 1
                return True
            return False
        
        # 按距离排序所有边 (使用 numpy 排序加速)
        edges = []
        for i in range(n_points):
            for j in range(i+1, n_points):
                edges.append((dist_matrix[i, j], i, j))
        
        # 使用 numpy 排序
        edges_array = np.array(edges)
        sorted_indices = np.argsort(edges_array[:, 0])
        
        # 初始时每个点是一个连通分支
        component_birth = {i: 0.0 for i in range(n_points)}
        persistence_0 = []
        
        # 逐步添加边
        for idx in sorted_indices:
            dist, i, j = edges_array[idx]
            root_i = find(int(i))
            root_j = find(int(j))
            
            if root_i != root_j:
                # 两个连通分支合并
                if dist > 0:
                    persistence_0.append((component_birth[root_i], float(dist)))
                    persistence_0.append((component_birth[root_j], float(dist)))
                
                union(root_i, root_j)
                new_root = find(root_i)
                component_birth[new_root] = float(dist)
        
        # 未死亡的分支
        for i in range(n_points):
            if find(i) == i:
                persistence_0.append((component_birth[i], None))
        
        return persistence_0
    
    def _detect_loops_fast(self,
                          dist_matrix: NDArray,
                          epsilons: NDArray) -> List[Tuple[float, Optional[float]]]:
        """
        快速检测 1 维同调 (环) - 优化版本
        
        参数:
            dist_matrix: 距离矩阵
            epsilons: 过滤参数
        
        返回:
            1 维持久同调
        """
        n_points = len(dist_matrix)
        loops = []
        
        # 优化 1: 限制搜索范围
        max_loops = 20
        epsilon_max = np.max(epsilons)
        
        # 优化 2: 只考虑近距离的点对
        neighbors = {}
        for i in range(n_points):
            neighbors[i] = [j for j in range(i+1, n_points) 
                          if dist_matrix[i, j] < epsilon_max * 0.8]
        
        # 优化 3: 只检测三角形 (最可能的环)
        for i in range(n_points):
            if len(loops) >= max_loops:
                break
                
            for j in neighbors[i]:
                if len(loops) >= max_loops:
                    break
                    
                for k in neighbors[j]:
                    if len(loops) >= max_loops:
                        break
                    
                    if k > j and k in neighbors[i]:
                        # 形成三角形
                        d_ij = dist_matrix[i, j]
                        d_jk = dist_matrix[j, k]
                        d_ki = dist_matrix[k, i]
                        
                        # 检查是否接近等边三角形
                        avg_dist = (d_ij + d_jk + d_ki) / 3
                        variance = ((d_ij - avg_dist)**2 + 
                                  (d_jk - avg_dist)**2 + 
                                  (d_ki - avg_dist)**2) / 3
                        
                        if variance < 0.01 * avg_dist**2:  # 更宽松的条件
                            birth = avg_dist
                            death = birth * 1.5
                            loops.append((float(birth), float(death)))
        
        return loops
    
    def get_betti_numbers(self, 
                         epsilon: Optional[float] = None) -> Dict[int, int]:
        """
        获取 Betti 数 (优化版本)
        
        参数:
            epsilon: 过滤参数 (可选)
        
        返回:
            Betti 数字典 {dimension: betti_number}
        """
        if epsilon is None:
            epsilon = self.epsilon
        
        # 计算距离矩阵
        dist_matrix = squareform(pdist(self.point_cloud))
        n_points = len(self.point_cloud)
        
        # 0 维 Betti 数 (连通分支数) - 使用并查集
        parent = list(range(n_points))
        
        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py
        
        # 添加距离小于 epsilon 的边
        for i in range(n_points):
            for j in range(i+1, n_points):
                if dist_matrix[i, j] <= epsilon:
                    union(i, j)
        
        # 计算连通分支数
        n_components = sum(1 for i in range(n_points) if find(i) == i)
        betti_0 = n_components
        
        # 1 维 Betti 数 (环数) - 使用 Euler 特征数
        n_edges = sum(1 for i in range(n_points) 
                     for j in range(i+1, n_points) 
                     if dist_matrix[i, j] <= epsilon)
        
        euler_characteristic = n_points - n_edges
        betti_1 = max(0, betti_0 - euler_characteristic)
        
        return {
            0: betti_0,
            1: betti_1,
            2: 0
        }
    
    def plot_diagram(self, 
                    persistence: Optional[Dict] = None,
                    dimension: int = 0) -> Tuple[NDArray, NDArray]:
        """
        绘制持久图
        
        参数:
            persistence: 持久同调数据
            dimension: 同调维度
        
        返回:
            birth_times, death_times
        """
        if persistence is None:
            persistence = self.compute()
        
        if dimension not in persistence:
            return np.array([]), np.array([])
        
        pairs = persistence[dimension]
        birth_times = np.array([p[0] for p in pairs])
        death_times = np.array([p[1] if p[1] is not None else np.max(birth_times) * 2 
                               for p in pairs])
        
        return birth_times, death_times


@dataclass
class TopologicalFeature:
    """
    拓扑特征提取类 (优化版本)
    
    属性:
        persistence: 持久同调数据
        betti_numbers: Betti 数
        features: 提取的特征
    """
    
    persistence: Optional[Dict] = None
    betti_numbers: Optional[Dict[int, int]] = None
    features: Dict[str, float] = field(default_factory=dict)
    
    def extract_features(self, 
                        point_cloud: NDArray,
                        n_bins: int = 20) -> Dict[str, float]:
        """
        提取拓扑特征 (优化版本)
        
        参数:
            point_cloud: 点云数据
            n_bins: 直方图 bin 数
        
        返回:
            特征字典
        """
        features = {}
        
        # 计算持久同调
        ph = PersistentHomology(point_cloud=point_cloud)
        self.persistence = ph.compute(n_epsilon=20)  # 减少计算量
        
        # Betti 数
        self.betti_numbers = ph.get_betti_numbers()
        features['betti_0'] = self.betti_numbers.get(0, 0)
        features['betti_1'] = self.betti_numbers.get(1, 0)
        
        # 持久熵 (简化计算)
        features['persistence_entropy'] = self._compute_persistence_entropy_fast()
        
        # 点云统计特征
        features['point_cloud_mean'] = np.mean(point_cloud)
        features['point_cloud_std'] = np.std(point_cloud)
        features['point_cloud_min'] = np.min(point_cloud)
        features['point_cloud_max'] = np.max(point_cloud)
        
        self.features = features
        return features
    
    def _compute_persistence_entropy_fast(self) -> float:
        """
        快速计算持久熵
        
        返回:
            持久熵值
        """
        if self.persistence is None:
            return 0.0
        
        entropy = 0.0
        for dim, pairs in self.persistence.items():
            for birth, death in pairs:
                if death is not None and death > birth:
                    lifetime = death - birth
                    if lifetime > 0:
                        entropy -= lifetime * np.log(lifetime + 1e-10)
        
        return float(entropy)


@dataclass
class ManifoldAnalyzer:
    """
    流形分析器 (优化版本)
    
    属性:
        point_cloud: 点云数据
        embedding_dim: 嵌入维度
        intrinsic_dim: 内蕴维度
    """
    
    point_cloud: NDArray
    embedding_dim: int = 3
    intrinsic_dim: Optional[int] = None
    
    def estimate_dimension(self, 
                          method: str = 'pca',
                          variance_threshold: float = 0.95) -> int:
        """
        估计流形内蕴维度 (优化版本)
        
        参数:
            method: 估计方法 ('pca', 'correlation')
            variance_threshold: 方差阈值
        
        返回:
            估计的内蕴维度
        """
        if method == 'pca':
            return self._estimate_dimension_pca(variance_threshold)
        elif method == 'correlation':
            return self._estimate_dimension_correlation()
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _estimate_dimension_pca(self, 
                               variance_threshold: float) -> int:
        """
        使用 PCA 估计维度
        
        参数:
            variance_threshold: 保留方差比例
        
        返回:
            估计的维度
        """
        # 中心化数据
        data_centered = self.point_cloud - np.mean(self.point_cloud, axis=0)
        
        # 计算协方差矩阵
        cov_matrix = np.cov(data_centered, rowvar=False)
        
        # 特征值分解
        eigenvalues = np.linalg.eigvalsh(cov_matrix)
        eigenvalues = np.sort(eigenvalues)[::-1]
        
        # 计算累积方差
        total_variance = np.sum(eigenvalues)
        cumulative_variance = np.cumsum(eigenvalues) / total_variance
        
        # 找到达到阈值的维度
        dim = np.searchsorted(cumulative_variance, variance_threshold) + 1
        
        self.intrinsic_dim = int(dim)
        return self.intrinsic_dim
    
    def _estimate_dimension_correlation(self) -> int:
        """
        使用关联维度估计
        
        返回:
            估计的维度
        """
        n_points = len(self.point_cloud)
        
        # 计算距离矩阵
        dist_matrix = squareform(pdist(self.point_cloud))
        
        # 计算关联积分
        radii = np.logspace(-2, 1, 20)
        correlation_integrals = []
        
        for r in radii:
            n_neighbors = np.sum(dist_matrix < r)
            correlation = n_neighbors / (n_points * n_points)
            correlation_integrals.append(correlation)
        
        # 拟合斜率
        log_radii = np.log(radii)
        log_corr = np.log(correlation_integrals + 1e-10)
        
        # 线性拟合
        slope, _ = _stable_linfit(log_radii, log_corr)
        
        self.intrinsic_dim = int(np.round(slope))
        return self.intrinsic_dim
    
    def analyze_curvature(self) -> Dict[str, float]:
        """
        分析流形曲率 (简化版本)
        
        返回:
            曲率统计
        """
        # 计算局部曲率 (简化)
        n_points = len(self.point_cloud)
        
        # 计算每个点的局部密度
        dist_matrix = squareform(pdist(self.point_cloud))
        k = min(10, n_points - 1)
        
        local_densities = []
        for i in range(n_points):
            distances = np.sort(dist_matrix[i])
            local_radius = distances[k] if k < len(distances) else distances[-1]
            density = k / (local_radius ** 2 + 1e-10)
            local_densities.append(density)
        
        # 曲率统计
        curvature_stats = {
            'mean_curvature': np.mean(local_densities),
            'std_curvature': np.std(local_densities),
            'min_curvature': np.min(local_densities),
            'max_curvature': np.max(local_densities)
        }
        
        return curvature_stats


def optimize_tda_performance(point_cloud: NDArray,
                            n_samples: int = 50,
                            max_dimension: int = 2) -> Dict[str, Any]:
    """
    优化 TDA 性能的主函数
    
    参数:
        point_cloud: 点云数据
        n_samples: 采样点数
        max_dimension: 最大维度
    
    返回:
        优化后的 TDA 结果
    """
    # 采样 (如果点云太大)
    if len(point_cloud) > n_samples:
        indices = np.random.choice(len(point_cloud), n_samples, replace=False)
        point_cloud_sampled = point_cloud[indices]
    else:
        point_cloud_sampled = point_cloud
    
    # 创建优化后的 TDA 对象
    ph = PersistentHomology(
        point_cloud=point_cloud_sampled,
        max_dimension=max_dimension
    )
    
    # 计算持久同调 (优化算法)
    persistence = ph.compute(n_epsilon=20)
    
    # 提取特征 (优化算法)
    tf = TopologicalFeature()
    features = tf.extract_features(point_cloud_sampled, n_bins=15)
    
    # 流形分析 (优化算法)
    analyzer = ManifoldAnalyzer(point_cloud=point_cloud_sampled)
    dim_estimate = analyzer.estimate_dimension(method='pca')
    
    return {
        'persistence': persistence,
        'features': features,
        'intrinsic_dimension': dim_estimate,
        'n_points_used': len(point_cloud_sampled)
    }
