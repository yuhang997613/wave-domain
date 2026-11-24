"""
Genetic Algorithm — 遗传算法核心

实现:
- Gene: 浮点向量，表示Agent参数 (freq, coupling, threshold, etc.)
- Chromosome: 基因序列
- FitnessFunction: 适应度评估 (同步质量, 涌现强度, 任务性能)
- Selection: 锦标赛/轮盘赌/排名选择
- Crossover: 单点/两点/均匀/混合 (SBX)
- Mutation: 高斯/均匀/多项式
- GeneticAlgorithm: 主GA循环
- Population: 种群管理
"""

import numpy as np
from typing import Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from copy import deepcopy


# ── Gene ──

@dataclass
class Gene:
    """
    基因 — 浮点向量，表示Agent参数

    参数含义: freq, coupling, threshold, learning_rate, ...
    """
    values: np.ndarray
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    name: str = ""

    def __post_init__(self):
        self.values = np.asarray(self.values, dtype=np.float64)
        self.lower_bounds = np.asarray(self.lower_bounds, dtype=np.float64)
        self.upper_bounds = np.asarray(self.upper_bounds, dtype=np.float64)
        self._clip()

    def _clip(self):
        self.values = np.clip(self.values, self.lower_bounds, self.upper_bounds)

    @property
    def dim(self) -> int:
        return len(self.values)

    def clone(self) -> 'Gene':
        return Gene(
            values=self.values.copy(),
            lower_bounds=self.lower_bounds.copy(),
            upper_bounds=self.upper_bounds.copy(),
            name=self.name,
        )

    @staticmethod
    def random(dim: int, lower: float = 0.0, upper: float = 1.0,
               name: str = "") -> 'Gene':
        lb = np.full(dim, lower)
        ub = np.full(dim, upper)
        vals = np.random.uniform(lower, upper, dim)
        return Gene(values=vals, lower_bounds=lb, upper_bounds=ub, name=name)

    def __repr__(self) -> str:
        prefix = f"{self.name}:" if self.name else ""
        return f"Gene({prefix}dim={self.dim}, mean={self.values.mean():.4f})"


# ── Chromosome ──

@dataclass
class Chromosome:
    """
    染色体 — 基因序列

    一个染色体包含多个基因，每个基因对应一组Agent参数
    """
    genes: List[Gene]
    fitness: float = -np.inf
    age: int = 0

    @property
    def total_dim(self) -> int:
        return sum(g.dim for g in self.genes)

    def flatten(self) -> np.ndarray:
        parts = [g.values for g in self.genes]
        return np.concatenate(parts) if parts else np.array([])

    def unflatten(self, flat: np.ndarray):
        idx = 0
        for g in self.genes:
            g.values = flat[idx:idx + g.dim].copy()
            g._clip()
            idx += g.dim

    def clone(self) -> 'Chromosome':
        return Chromosome(
            genes=[g.clone() for g in self.genes],
            fitness=self.fitness,
            age=self.age,
        )

    @staticmethod
    def from_bounds(param_bounds: List[Tuple[float, float, int]],
                    names: Optional[List[str]] = None) -> 'Chromosome':
        """
        从参数边界创建随机染色体

        Args:
            param_bounds: [(lower, upper, dim), ...] 每个基因的边界和维度
            names: 基因名称列表
        """
        genes = []
        for i, (lo, hi, dim) in enumerate(param_bounds):
            name = names[i] if names and i < len(names) else ""
            genes.append(Gene.random(dim, lo, hi, name))
        return Chromosome(genes=genes)

    def __repr__(self) -> str:
        return (f"Chromosome(n_genes={len(self.genes)}, "
                f"dim={self.total_dim}, fitness={self.fitness:.4f})")


# ── FitnessFunction ──

class FitnessFunction:
    """
    适应度函数 — 评估染色体适应度

    支持多目标加权:
    - 同步质量 (sync_quality)
    - 涌现强度 (emergence_strength)
    - 任务性能 (task_performance)
    """

    def __init__(self,
                 sync_weight: float = 0.3,
                 emergence_weight: float = 0.3,
                 task_weight: float = 0.4,
                 custom_fn: Optional[Callable[[Chromosome], float]] = None):
        self.sync_weight = sync_weight
        self.emergence_weight = emergence_weight
        self.task_weight = task_weight
        self.custom_fn = custom_fn

    def evaluate(self, chromosome: Chromosome) -> float:
        if self.custom_fn is not None:
            fitness = self.custom_fn(chromosome)
        else:
            fitness = self._default_evaluate(chromosome)
        chromosome.fitness = fitness
        return fitness

    def _default_evaluate(self, chromosome: Chromosome) -> float:
        flat = chromosome.flatten()
        if len(flat) == 0:
            return 0.0
        sync_q = self._sync_quality(flat)
        emergence = self._emergence_strength(flat)
        task = self._task_performance(flat)
        return (self.sync_weight * sync_q +
                self.emergence_weight * emergence +
                self.task_weight * task)

    def _sync_quality(self, params: np.ndarray) -> float:
        center = np.ones_like(params) * 0.5
        dist = np.linalg.norm(params - center)
        return 1.0 / (1.0 + dist)

    def _emergence_strength(self, params: np.ndarray) -> float:
        diversity = np.std(params)
        coherence = 1.0 / (1.0 + np.var(params))
        return 0.5 * min(1.0, diversity) + 0.5 * coherence

    def _task_performance(self, params: np.ndarray) -> float:
        return 1.0 / (1.0 + np.sum((params - 0.7) ** 2))

    def evaluate_population(self, population: 'Population'):
        for chrom in population.chromosomes:
            self.evaluate(chrom)


# ── Selection ──

class Selection:
    """
    选择算子 — 锦标赛/轮盘赌/排名选择
    """

    @staticmethod
    def tournament(chromosomes: List[Chromosome],
                   k: int = 3) -> Chromosome:
        """锦标赛选择"""
        candidates = np.random.choice(len(chromosomes), size=min(k, len(chromosomes)), replace=False)
        best = max(candidates, key=lambda i: chromosomes[i].fitness)
        return chromosomes[best].clone()

    @staticmethod
    def roulette_wheel(chromosomes: List[Chromosome]) -> Chromosome:
        """轮盘赌选择"""
        fitnesses = np.array([c.fitness for c in chromosomes])
        min_fit = fitnesses.min()
        if min_fit < 0:
            fitnesses = fitnesses - min_fit
        total = fitnesses.sum()
        if total == 0:
            idx = np.random.randint(len(chromosomes))
            return chromosomes[idx].clone()
        probs = fitnesses / total
        idx = np.random.choice(len(chromosomes), p=probs)
        return chromosomes[idx].clone()

    @staticmethod
    def rank_based(chromosomes: List[Chromosome],
                   pressure: float = 1.5) -> Chromosome:
        """排名选择"""
        n = len(chromosomes)
        sorted_idx = sorted(range(n), key=lambda i: chromosomes[i].fitness)
        ranks = np.zeros(n)
        for pos, idx in enumerate(sorted_idx):
            ranks[idx] = pos + 1
        probs = (2.0 - pressure + 2.0 * (pressure - 1.0) * (ranks - 1) / (n - 1)) / n
        probs = np.clip(probs, 0, None)
        probs = probs / probs.sum()
        idx = np.random.choice(n, p=probs)
        return chromosomes[idx].clone()


# ── Crossover ──

class Crossover:
    """
    交叉算子 — 单点/两点/均匀/混合 (SBX)
    """

    @staticmethod
    def single_point(parent1: Chromosome,
                     parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
        """单点交叉"""
        flat1 = parent1.flatten()
        flat2 = parent2.flatten()
        if len(flat1) < 2:
            return parent1.clone(), parent2.clone()
        point = np.random.randint(1, len(flat1))
        child1_flat = np.concatenate([flat1[:point], flat2[point:]])
        child2_flat = np.concatenate([flat2[:point], flat1[point:]])
        child1 = parent1.clone()
        child2 = parent2.clone()
        child1.unflatten(child1_flat)
        child2.unflatten(child2_flat)
        child1.fitness = -np.inf
        child2.fitness = -np.inf
        return child1, child2

    @staticmethod
    def two_point(parent1: Chromosome,
                  parent2: Chromosome) -> Tuple[Chromosome, Chromosome]:
        """两点交叉"""
        flat1 = parent1.flatten()
        flat2 = parent2.flatten()
        if len(flat1) < 3:
            return Crossover.single_point(parent1, parent2)
        pts = sorted(np.random.choice(range(1, len(flat1)), size=2, replace=False))
        child1_flat = np.concatenate([flat1[:pts[0]], flat2[pts[0]:pts[1]], flat1[pts[1]:]])
        child2_flat = np.concatenate([flat2[:pts[0]], flat1[pts[0]:pts[1]], flat2[pts[1]:]])
        child1 = parent1.clone()
        child2 = parent2.clone()
        child1.unflatten(child1_flat)
        child2.unflatten(child2_flat)
        child1.fitness = -np.inf
        child2.fitness = -np.inf
        return child1, child2

    @staticmethod
    def uniform(parent1: Chromosome,
                parent2: Chromosome,
                mix_rate: float = 0.5) -> Tuple[Chromosome, Chromosome]:
        """均匀交叉"""
        flat1 = parent1.flatten()
        flat2 = parent2.flatten()
        mask = np.random.random(len(flat1)) < mix_rate
        child1_flat = np.where(mask, flat1, flat2)
        child2_flat = np.where(mask, flat2, flat1)
        child1 = parent1.clone()
        child2 = parent2.clone()
        child1.unflatten(child1_flat)
        child2.unflatten(child2_flat)
        child1.fitness = -np.inf
        child2.fitness = -np.inf
        return child1, child2

    @staticmethod
    def blend_sbx(parent1: Chromosome,
                  parent2: Chromosome,
                  eta: float = 2.0) -> Tuple[Chromosome, Chromosome]:
        """
        模拟二进制交叉 (SBX)

        eta: 分布指数，越大子代越接近父代
        """
        flat1 = parent1.flatten()
        flat2 = parent2.flatten()
        n = len(flat1)
        child1_flat = np.empty(n)
        child2_flat = np.empty(n)

        for i in range(n):
            if np.random.random() < 0.5:
                if abs(flat1[i] - flat2[i]) > 1e-14:
                    u = np.random.random()
                    if u <= 0.5:
                        betaq = (2.0 * u) ** (1.0 / (eta + 1.0))
                    else:
                        betaq = (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0))
                    child1_flat[i] = 0.5 * ((1 + betaq) * flat1[i] + (1 - betaq) * flat2[i])
                    child2_flat[i] = 0.5 * ((1 - betaq) * flat1[i] + (1 + betaq) * flat2[i])
                else:
                    child1_flat[i] = flat1[i]
                    child2_flat[i] = flat2[i]
            else:
                child1_flat[i] = flat1[i]
                child2_flat[i] = flat2[i]

        child1 = parent1.clone()
        child2 = parent2.clone()
        child1.unflatten(child1_flat)
        child2.unflatten(child2_flat)
        child1.fitness = -np.inf
        child2.fitness = -np.inf
        return child1, child2


# ── Mutation ──

class Mutation:
    """
    变异算子 — 高斯/均匀/多项式
    """

    @staticmethod
    def gaussian(chromosome: Chromosome,
                 sigma: float = 0.1,
                 rate: float = 0.1) -> Chromosome:
        """高斯变异"""
        child = chromosome.clone()
        flat = child.flatten()
        mask = np.random.random(len(flat)) < rate
        flat[mask] += np.random.normal(0, sigma, mask.sum())
        child.unflatten(flat)
        child.fitness = -np.inf
        return child

    @staticmethod
    def uniform(chromosome: Chromosome,
                rate: float = 0.1,
                scale: float = 0.2) -> Chromosome:
        """均匀变异"""
        child = chromosome.clone()
        flat = child.flatten()
        mask = np.random.random(len(flat)) < rate
        flat[mask] += np.random.uniform(-scale, scale, mask.sum())
        child.unflatten(flat)
        child.fitness = -np.inf
        return child

    @staticmethod
    def polynomial(chromosome: Chromosome,
                   eta: float = 20.0,
                   rate: float = 0.1) -> Chromosome:
        """多项式变异"""
        child = chromosome.clone()
        flat = child.flatten()
        mask = np.random.random(len(flat)) < rate

        for i in np.where(mask)[0]:
            gene = _find_gene_for_index(child, i)
            if gene is None:
                continue
            lb = gene.lower_bounds[i - _gene_offset(child, gene)]
            ub = gene.upper_bounds[i - _gene_offset(child, gene)]
            u = np.random.random()
            if u < 0.5:
                delta = (2.0 * u) ** (1.0 / (eta + 1.0)) - 1.0
            else:
                delta = 1.0 - (2.0 * (1.0 - u)) ** (1.0 / (eta + 1.0))
            flat[i] = flat[i] + delta * (ub - lb)
        child.unflatten(flat)
        child.fitness = -np.inf
        return child


def _find_gene_for_index(chromosome: Chromosome, flat_idx: int) -> Optional[Gene]:
    offset = 0
    for g in chromosome.genes:
        if flat_idx < offset + g.dim:
            return g
        offset += g.dim
    return None


def _gene_offset(chromosome: Chromosome, gene: Gene) -> int:
    offset = 0
    for g in chromosome.genes:
        if g is gene:
            return offset
        offset += g.dim
    return 0


# ── Population ──

@dataclass
class Population:
    """
    种群 — 染色体集合与统计
    """
    chromosomes: List[Chromosome] = field(default_factory=list)
    generation: int = 0

    @property
    def size(self) -> int:
        return len(self.chromosomes)

    @property
    def best(self) -> Optional[Chromosome]:
        if not self.chromosomes:
            return None
        return max(self.chromosomes, key=lambda c: c.fitness)

    @property
    def worst(self) -> Optional[Chromosome]:
        if not self.chromosomes:
            return None
        return min(self.chromosomes, key=lambda c: c.fitness)

    @property
    def mean_fitness(self) -> float:
        if not self.chromosomes:
            return 0.0
        return np.mean([c.fitness for c in self.chromosomes])

    @property
    def std_fitness(self) -> float:
        if not self.chromosomes:
            return 0.0
        return np.std([c.fitness for c in self.chromosomes])

    @property
    def diversity(self) -> float:
        if len(self.chromosomes) < 2:
            return 0.0
        flats = np.array([c.flatten() for c in self.chromosomes])
        center = flats.mean(axis=0)
        return float(np.mean(np.linalg.norm(flats - center, axis=1)))

    def statistics(self) -> Dict:
        return {
            'generation': self.generation,
            'size': self.size,
            'best_fitness': self.best.fitness if self.best else None,
            'worst_fitness': self.worst.fitness if self.worst else None,
            'mean_fitness': self.mean_fitness,
            'std_fitness': self.std_fitness,
            'diversity': self.diversity,
        }

    @staticmethod
    def initialize(param_bounds: List[Tuple[float, float, int]],
                   pop_size: int = 50,
                   names: Optional[List[str]] = None) -> 'Population':
        chromosomes = [
            Chromosome.from_bounds(param_bounds, names)
            for _ in range(pop_size)
        ]
        return Population(chromosomes=chromosomes, generation=0)


# ── GeneticAlgorithm ──

class GeneticAlgorithm:
    """
    遗传算法主循环

    流程: 初始化 → 评估 → 选择 → 交叉 → 变异 → 精英保留 → 下一代
    """

    def __init__(self,
                 fitness_fn: FitnessFunction,
                 selection_method: str = "tournament",
                 crossover_method: str = "blend_sbx",
                 mutation_method: str = "gaussian",
                 crossover_rate: float = 0.8,
                 mutation_rate: float = 0.1,
                 mutation_sigma: float = 0.1,
                 elitism_count: int = 2,
                 tournament_size: int = 3,
                 sbx_eta: float = 2.0,
                 poly_eta: float = 20.0):
        self.fitness_fn = fitness_fn
        self.selection_method = selection_method
        self.crossover_method = crossover_method
        self.mutation_method = mutation_method
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.elitism_count = elitism_count
        self.tournament_size = tournament_size
        self.sbx_eta = sbx_eta
        self.poly_eta = poly_eta
        self.history: List[Dict] = []

    def _select(self, population: Population) -> Chromosome:
        if self.selection_method == "tournament":
            return Selection.tournament(population.chromosomes, self.tournament_size)
        elif self.selection_method == "roulette":
            return Selection.roulette_wheel(population.chromosomes)
        elif self.selection_method == "rank":
            return Selection.rank_based(population.chromosomes)
        else:
            return Selection.tournament(population.chromosomes, self.tournament_size)

    def _crossover(self, p1: Chromosome, p2: Chromosome) -> Tuple[Chromosome, Chromosome]:
        if self.crossover_method == "single_point":
            return Crossover.single_point(p1, p2)
        elif self.crossover_method == "two_point":
            return Crossover.two_point(p1, p2)
        elif self.crossover_method == "uniform":
            return Crossover.uniform(p1, p2)
        elif self.crossover_method == "blend_sbx":
            return Crossover.blend_sbx(p1, p2, self.sbx_eta)
        else:
            return Crossover.blend_sbx(p1, p2, self.sbx_eta)

    def _mutate(self, chromosome: Chromosome) -> Chromosome:
        if self.mutation_method == "gaussian":
            return Mutation.gaussian(chromosome, self.mutation_sigma, self.mutation_rate)
        elif self.mutation_method == "uniform":
            return Mutation.uniform(chromosome, self.mutation_rate, self.mutation_sigma)
        elif self.mutation_method == "polynomial":
            return Mutation.polynomial(chromosome, self.poly_eta, self.mutation_rate)
        else:
            return Mutation.gaussian(chromosome, self.mutation_sigma, self.mutation_rate)

    def evolve(self, population: Population,
               n_generations: int = 100) -> Population:
        """
        执行GA进化

        Args:
            population: 初始种群
            n_generations: 进化代数

        Returns:
            进化后的种群
        """
        self.fitness_fn.evaluate_population(population)

        for gen in range(n_generations):
            # 精英保留
            sorted_chroms = sorted(population.chromosomes,
                                   key=lambda c: c.fitness, reverse=True)
            elites = [c.clone() for c in sorted_chroms[:self.elitism_count]]

            # 生成子代
            offspring = list(elites)
            while len(offspring) < population.size:
                parent1 = self._select(population)
                parent2 = self._select(population)

                if np.random.random() < self.crossover_rate:
                    child1, child2 = self._crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.clone(), parent2.clone()

                child1 = self._mutate(child1)
                child2 = self._mutate(child2)

                child1.age = 0
                child2.age = 0

                offspring.append(child1)
                if len(offspring) < population.size:
                    offspring.append(child2)

            # 年龄递增
            for c in offspring:
                c.age += 1

            # 替换种群
            population.chromosomes = offspring[:population.size]
            population.generation += 1

            # 评估
            self.fitness_fn.evaluate_population(population)

            # 记录历史
            stats = population.statistics()
            self.history.append(stats)

        return population
