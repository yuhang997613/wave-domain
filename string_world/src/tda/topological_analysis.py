"""
弦理论模拟世界 - TDA (拓扑数据分析) 模块

本模块实现拓扑数据分析功能:
- PersistentHomology: 持久同调计算
- TopologicalFeature: 拓扑特征提取
- ManifoldAnalyzer: 流形分析器
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage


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
    持久同调计算类
    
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
                          n_points: int = 100) -> 'PersistentHomology':
        """
        从波函数数据创建持久同调对象
        
        参数:
            wave_function_data: 波函数数据
            embedding_dim: 嵌入维度
            n_points: 采样点数
        
        返回:
            PersistentHomology 对象
        """
        # 从波函数构造点云 (使用概率密度)
        probability = np.abs(wave_function_data)**2
        
        # 采样
        n = len(probability)
        indices = np.random.choice(n, size=min(n_points, n), p=probability/probability.sum())
        
        # 创建点云 (简化：使用索引作为坐标)
        points = np.zeros((len(indices), embedding_dim))
        for i, idx in enumerate(indices):
            points[i, 0] = idx
            for d in range(1, embedding_dim):
                points[i, d] = np.random.randn() * 0.1
        
        return cls(point_cloud=points)
    
    def compute(self, 
                epsilon_range: Optional[Tuple[float, float]] = None,
                n_epsilon: int = 50) -> Dict[int, List[Tuple[float, Optional[float]]]]:
        """
        计算持久同调
        
        参数:
            epsilon_range: 过滤参数范围
            n_epsilon: 过滤参数数量
        
        返回:
            各维度的持久同调 {(dimension): [(birth, death), ...]}
        """
        if epsilon_range is None:
            # 自动确定范围
            distances = pdist(self.point_cloud)
            epsilon_max = np.percentile(distances, 90)
            epsilon_range = (0.0, epsilon_max)
        
        epsilons = np.linspace(epsilon_range[0], epsilon_range[1], n_epsilon)
        
        # 计算距离矩阵
        dist_matrix = squareform(pdist(self.point_cloud))
        
        # 持久同调计算 (简化实现，实际应使用 GUDHI 或 Ripser)
        persistence = self._compute_vr_persistence(dist_matrix, epsilons)
        
        return persistence
    
    def _compute_vr_persistence(self,
                               dist_matrix: NDArray,
                               epsilons: NDArray) -> Dict[int, List[Tuple[float, Optional[float]]]]:
        """
        使用 Vietoris-Rips 复形计算持久同调
        
        参数:
            dist_matrix: 距离矩阵
            epsilons: 过滤参数序列
        
        返回:
            持久同调结果
        """
        n_points = len(dist_matrix)
        
        # 0 维同调 (连通分支)
        persistence_0 = []
        
        # 使用并查集跟踪连通分支
        parent = list(range(n_points))
        
        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x, y):
            px, py = find(x), find(y)
            if px != py:
                parent[px] = py
                return True
            return False
        
        # 初始时每个点是一个连通分支
        n_components = n_points
        birth_times = [0.0] * n_components
        
        # 按距离排序所有边
        edges = []
        for i in range(n_points):
            for j in range(i+1, n_points):
                edges.append((dist_matrix[i, j], i, j))
        
        edges.sort()
        
        # 逐步添加边
        component_birth = {i: 0.0 for i in range(n_points)}
        component_deaths = {}
        
        for dist, i, j in edges:
            root_i = find(i)
            root_j = find(j)
            
            if root_i != root_j:
                # 两个连通分支合并
                if dist > 0:
                    persistence_0.append((component_birth[root_i], dist))
                    persistence_0.append((component_birth[root_j], dist))
                
                union(root_i, root_j)
                new_root = find(root_i)
                component_birth[new_root] = dist
        
        # 未死亡的分支
        for i in range(n_points):
            if find(i) == i:
                persistence_0.append((component_birth[i], None))
        
        # 1 维同调 (环) - 简化实现
        persistence_1 = self._detect_loops(dist_matrix, epsilons)
        
        return {
            0: persistence_0,
            1: persistence_1
        }
    
    def _detect_loops(self,
                     dist_matrix: NDArray,
                     epsilons: NDArray) -> List[Tuple[float, Optional[float]]]:
        """
        检测 1 维同调 (环)
        
        参数:
            dist_matrix: 距离矩阵
            epsilons: 过滤参数
        
        返回:
            1 维持久同调
        """
        # 简化实现：使用启发式方法检测环
        # 实际应使用完整的同调计算
        
        n_points = len(dist_matrix)
        loops = []
        
        # 检测三角形 (3-环)
        for i in range(n_points):
            for j in range(i+1, n_points):
                for k in range(j+1, n_points):
                    # 检查是否形成三角形
                    d_ij = dist_matrix[i, j]
                    d_jk = dist_matrix[j, k]
                    d_ki = dist_matrix[k, i]
                    
                    # 如果三边长度接近，可能是一个环
                    if (abs(d_ij - d_jk) < 0.1 and 
                        abs(d_jk - d_ki) < 0.1 and
                        d_ij < np.max(epsilons)):
                        birth = (d_ij + d_jk + d_ki) / 3
                        death = birth * 1.5  # 简化
                        loops.append((birth, death))
        
        return loops[:10]  # 限制数量
    
    def get_betti_numbers(self, 
                         epsilon: Optional[float] = None) -> Dict[int, int]:
        """
        获取 Betti 数
        
        参数:
            epsilon: 过滤参数 (可选)
        
        返回:
            Betti 数字典 {dimension: betti_number}
        """
        if epsilon is None:
            epsilon = self.epsilon
        
        # 计算距离矩阵
        dist_matrix = squareform(pdist(self.point_cloud))
        
        # 构建 VR 复形
        n_points = len(self.point_cloud)
        
        # 0 维 Betti 数 (连通分支数)
        # 使用并查集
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
        
        # 1 维 Betti 数 (环数) - 简化估计
        # Euler 特征数：χ = β₀ - β₁ + β₂ - ...
        # 对于图：χ = V - E
        n_edges = sum(1 for i in range(n_points) 
                     for j in range(i+1, n_points) 
                     if dist_matrix[i, j] <= epsilon)
        
        euler_characteristic = n_points - n_edges
        betti_1 = max(0, betti_0 - euler_characteristic)
        
        return {
            0: betti_0,
            1: betti_1,
            2: 0  # 简化
        }
    
    def plot_diagram(self, 
                    persistence: Optional[Dict] = None,
                    dimension: int = 0) -> Tuple[NDArray, NDArray]:
        """
        绘制持久图
        
        参数:
            persistence: 持久同调结果 (可选)
            dimension: 同调维度
        
        返回:
            (birth_times, death_times)
        """
        if persistence is None:
            persistence = self.compute()
        
        if dimension not in persistence:
            raise ValueError(f"维度 {dimension} 不存在")
        
        pairs = persistence[dimension]
        
        birth_times = np.array([p[0] for p in pairs])
        death_times = np.array([p[1] if p[1] is not None else np.max(birth_times) * 2 
                               for p in pairs])
        
        return birth_times, death_times
    
    def wasserstein_distance(self,
                            other: 'PersistentHomology',
                            dimension: int = 0,
                            p: int = 2) -> float:
        """
        计算两个持久图的 Wasserstein 距离
        
        参数:
            other: 另一个 PersistentHomology 对象
            dimension: 同调维度
            p: Wasserstein 距离的阶数
        
        返回:
            Wasserstein 距离
        """
        birth1, death1 = self.plot_diagram(dimension=dimension)
        birth2, death2 = other.plot_diagram(dimension=dimension)
        
        # 简化实现：使用欧氏距离近似
        # 实际应使用最优传输
        
        diag1 = (birth1 + death1) / 2
        diag2 = (birth2 + death2) / 2
        
        # 投影到对角线
        dist = np.sqrt(np.sum((diag1 - diag2)**2))
        
        return dist
    
    def __repr__(self) -> str:
        return f"PersistentHomology(n_points={len(self.point_cloud)}, max_dim={self.max_dimension})"


@dataclass
class TopologicalFeature:
    """
    拓扑特征提取类
    
    属性:
        features: 拓扑特征
        persistence_threshold: 持久度阈值
    
    方法:
        extract(): 提取特征
        cluster(): 聚类
        match(): 匹配
    """
    
    features: Dict[str, Any] = field(default_factory=dict)
    persistence_threshold: float = 0.1
    
    @classmethod
    def from_persistence(cls,
                        persistence: Dict[int, List[Tuple[float, Optional[float]]]],
                        threshold: float = 0.1) -> 'TopologicalFeature':
        """
        从持久同调创建拓扑特征
        
        参数:
            persistence: 持久同调结果
            threshold: 持久度阈值
        
        返回:
            TopologicalFeature 对象
        """
        features = {}
        
        for dim, pairs in persistence.items():
            # 过滤掉不持久的特征
            persistent_pairs = []
            for birth, death in pairs:
                if death is None or (death - birth) > threshold:
                    persistent_pairs.append((birth, death))
            
            features[f'dimension_{dim}'] = {
                'count': len(persistent_pairs),
                'pairs': persistent_pairs,
                'persistence': [d - b if d is not None else float('inf') 
                              for b, d in persistent_pairs]
            }
        
        return cls(features=features, persistence_threshold=threshold)
    
    def get_betti_sequence(self) -> List[int]:
        """获取 Betti 序列"""
        betti_seq = []
        dim = 0
        while f'dimension_{dim}' in self.features:
            betti_seq.append(self.features[f'dimension_{dim}']['count'])
            dim += 1
        return betti_seq
    
    def get_persistence_statistics(self, dimension: int = 0) -> Dict[str, float]:
        """
        获取持久统计量
        
        参数:
            dimension: 同调维度
        
        返回:
            统计量字典
        """
        key = f'dimension_{dimension}'
        if key not in self.features:
            return {}
        
        persistences = self.features[key]['persistence']
        
        if not persistences:
            return {}
        
        return {
            'mean': np.mean(persistences),
            'std': np.std(persistences),
            'max': np.max(persistences),
            'min': np.min(persistences),
            'median': np.median(persistences)
        }
    
    def to_vector(self, max_dim: int = 3) -> NDArray:
        """
        转换为特征向量
        
        参数:
            max_dim: 最大维度
        
        返回:
            特征向量
        """
        features = []
        
        for dim in range(max_dim):
            key = f'dimension_{dim}'
            if key in self.features:
                features.append(self.features[key]['count'])
                stats = self.get_persistence_statistics(dim)
                if stats:
                    features.extend([stats['mean'], stats['std'], stats['max']])
                else:
                    features.extend([0, 0, 0])
        
        return np.array(features)
    
    def cluster(self,
               features_list: List['TopologicalFeature'],
               n_clusters: int = 3) -> NDArray:
        """
        聚类拓扑特征
        
        参数:
            features_list: 拓扑特征列表
            n_clusters: 聚类数
        
        返回:
            聚类标签
        """
        # 转换为特征矩阵
        X = np.array([f.to_vector() for f in features_list])
        
        # 层次聚类
        Z = linkage(X, method='ward')
        
        # 这里简化，实际应使用 sklearn
        from scipy.cluster.hierarchy import fcluster
        labels = fcluster(Z, n_clusters, criterion='maxclust')
        
        return labels
    
    def match(self,
             other: 'TopologicalFeature',
             tolerance: float = 0.1) -> float:
        """
        匹配两个拓扑特征
        
        参数:
            other: 另一个拓扑特征
            tolerance: 容差
        
        返回:
            匹配度 (0-1)
        """
        betti1 = self.get_betti_sequence()
        betti2 = other.get_betti_sequence()
        
        # 比较 Betti 数
        min_len = min(len(betti1), len(betti2))
        betti_diff = sum(abs(b1 - b2) for b1, b2 in zip(betti1[:min_len], betti2[:min_len]))
        
        # 转换为匹配度
        match_score = 1.0 / (1.0 + betti_diff)
        
        return match_score
    
    def __repr__(self) -> str:
        betti_seq = self.get_betti_sequence()
        return f"TopologicalFeature(Betti={betti_seq})"


@dataclass
class ManifoldAnalyzer:
    """
    流形分析器
    
    属性:
        compactification_type: 紧致化类型                                                          
        dimension: 维度
        charts: 坐标卡
    
    方法:
        embed(): 嵌入
        reduce_dimension(): 维度约减
        analyze_curvature(): 分析曲率
    """
    
    compactification_type: str = 'unknown'                                                                                                                                                                                                                                                                                              
    dimension: int = 0
    charts: List[Dict] = field(default_factory=list)
    
    @classmethod
    def analyze_point_cloud(cls,
                           point_cloud: NDArray,
                           max_dim: int = 3) -> 'ManifoldAnalyzer':
        """
        分析点云的流形结构
        
        参数:
            point_cloud: 点云数据
            max_dim: 最大分析维度
        
        返回:
            ManifoldAnalyzer 对象
        """
        # 使用持久同调分析
        ph = PersistentHomology(point_cloud=point_cloud, max_dimension=max_dim)
        persistence = ph.compute()
        
        # 估计流形维度
        betti_numbers = ph.get_betti_numbers()
        
        # 简单估计：使用 Betti 数
        # 如果β₀=1, β₁=0, β₂=0，可能是球面
        # 如果β₀=1, β₁=2, β₂=0，可能是环面
        
        if betti_numbers.get(0, 0) == 1:
            if betti_numbers.get(1, 0) == 0:
                compactification_type = 'sphere-like'
            elif betti_numbers.get(1, 0) == 2:
                compactification_type = 'torus-like'
            else:
                compactification_type = 'unknown'
        else:
            compactification_type = 'disconnected'      
        
        estimated_dim = max_dim  # 简化
        
        return cls(
            compactification_type=compactification_type,    
            dimension=estimated_dim
        )
    
    def embed(self,
             data: NDArray,
             target_dim: int = 2,
             method: str = 'umap') -> NDArray:
        """
        嵌入到低维空间
        
        参数:
            data: 高维数据
            target_dim: 目标维度
            method: 嵌入方法 ('umap', 'tsne', 'pca')
        
        返回:
            嵌入后的数据
        """
        if method == 'pca':
            # 主成分分析
            from sklearn.decomposition import PCA
            pca = PCA(n_components=target_dim)
            embedded = pca.fit_transform(data)
        
        elif method == 'tsne':
            # t-SNE
            from sklearn.manifold import TSNE
            tsne = TSNE(n_components=target_dim)
            embedded = tsne.fit_transform(data)
        
        elif method == 'umap':
            # UMAP
            try:
                import umap
                reducer = umap.UMAP(n_components=target_dim)
                embedded = reducer.fit_transform(data)
            except ImportError:
                # 如果 umap 不可用，使用 PCA
                embedded = self.embed(data, target_dim, method='pca')
        
        else:
            raise ValueError(f"未知嵌入方法：{method}")
        
        return embedded
    
    def reduce_dimension(self,
                        data: NDArray,
                        target_dim: int = 2) -> NDArray:
        """
        维度约减
        
        参数:
            data: 高维数据
            target_dim: 目标维度
        
        返回:
            约减后的数据
        """
        return self.embed(data, target_dim, method='umap')
    
    def analyze_curvature(self,
                         point_cloud: NDArray,
                         neighborhood_size: int = 10) -> Dict[str, float]:
        """
        分析流形曲率
        
        参数:
            point_cloud: 点云数据
            neighborhood_size: 邻域大小
        
        返回:
            曲率统计量
        """
        from scipy.spatial import KDTree
        
        # 构建 KD 树
        tree = KDTree(point_cloud)
        
        # 计算每个点的局部曲率 (简化)
        curvatures = []
        
        for i, point in enumerate(point_cloud):
            # 找到邻域点
            distances, indices = tree.query(point, k=neighborhood_size)
            neighbors = point_cloud[indices[1:]]  # 排除自己
            
            if len(neighbors) < 3:
                continue
            
            # 拟合局部平面
            # 计算点到平面的距离方差作为曲率估计
            from sklearn.linear_model import RANSACRegressor
            
            # 简化：使用 PCA 估计局部维度
            from sklearn.decomposition import PCA
            pca = PCA(n_components=2)
            pca.fit(neighbors)
            
            # 残差作为曲率估计
            projected = pca.transform(neighbors)
            reconstructed = pca.inverse_transform(projected)
            residuals = np.linalg.norm(neighbors - reconstructed, axis=1)
            
            curvature = np.mean(residuals)
            curvatures.append(curvature)
        
        return {
            'mean_curvature': np.mean(curvatures),
            'std_curvature': np.std(curvatures),
            'max_curvature': np.max(curvatures),
            'min_curvature': np.min(curvatures)
        }
    
    def classify_manifold(self,
                         betti_numbers: Dict[int, int]) -> str:
        """
        根据 Betti 数分类流形
        
        参数:
            betti_numbers: Betti 数字典
        
        返回:
            流形类型
        """
        b0 = betti_numbers.get(0, 0)
        b1 = betti_numbers.get(1, 0)
        b2 = betti_numbers.get(2, 0)
        
        if b0 != 1:
            return 'disconnected'
        
        if b1 == 0 and b2 == 0:
            return 'sphere'
        elif b1 == 2 and b2 == 1:
            return 'torus'
        elif b1 > 0 and b2 == 0:
            return 'circle'
        else:
            return 'unknown'
    
    def __repr__(self) -> str:
        return f"ManifoldAnalyzer(type={self.compactification_type}, dim={self.dimension})"
