"""
Coevolution — 协同进化

实现:
- CoevolutionaryEnvironment: 多种群竞争/合作环境
- CompetitiveCoevolution: 捕食者-猎物, 军备竞赛
- CooperativeCoevolution: 子种群协作求解
- FitnessSharing: 基于协作质量的共享适应度
- HallOfFame: 历史最优个体档案
- Niche: 生态系统中的专门角色
"""

import numpy as np
from typing import Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from wave_domain.evolution.genetic import (
    Chromosome, FitnessFunction, Population, Selection, Crossover, Mutation,
)


# ── HallOfFame ──

class HallOfFame:
    """
    名人堂 — 历史最优个体档案

    保留进化过程中出现过的最优个体
    """

    def __init__(self, max_size: int = 10):
        self.max_size = max_size
        self.members: List[Chromosome] = []

    def update(self, population: Population):
        """用当前种群的优秀个体更新名人堂"""
        for chrom in population.chromosomes:
            if len(self.members) < self.max_size:
                self._insert(chrom)
            elif chrom.fitness > self.members[-1].fitness:
                self._insert(chrom)
                if len(self.members) > self.max_size:
                    self.members.pop()

    def _insert(self, chrom: Chromosome):
        clone = chrom.clone()
        for i, m in enumerate(self.members):
            if clone.fitness > m.fitness:
                self.members.insert(i, clone)
                return
        self.members.append(clone)

    @property
    def best(self) -> Optional[Chromosome]:
        return self.members[0] if self.members else None

    @property
    def best_fitness(self) -> float:
        return self.best.fitness if self.best else -np.inf

    def get_random(self) -> Optional[Chromosome]:
        if not self.members:
            return None
        idx = np.random.randint(len(self.members))
        return self.members[idx].clone()

    def __len__(self) -> int:
        return len(self.members)


# ── Niche ──

@dataclass
class Niche:
    """
    生态位 — 生态系统中的专门角色

    每个生态位定义一组参数范围和适应度函数
    """
    name: str
    param_bounds: List[Tuple[float, float, int]]
    fitness_fn: FitnessFunction
    population: Optional[Population] = None
    hall_of_fame: Optional[HallOfFame] = None

    def __post_init__(self):
        if self.hall_of_fame is None:
            self.hall_of_fame = HallOfFame(max_size=5)

    def initialize(self, pop_size: int = 30):
        self.population = Population.initialize(
            self.param_bounds, pop_size
        )
        self.fitness_fn.evaluate_population(self.population)
        self.hall_of_fame.update(self.population)

    @property
    def best(self) -> Optional[Chromosome]:
        if self.population:
            return self.population.best
        return None


# ── FitnessSharing (Coevolution) ──

class FitnessSharing:
    """
    协同进化适应度共享

    基于协作质量调整个体适应度
    """

    def __init__(self, sharing_radius: float = 1.0, alpha: float = 1.0):
        self.sharing_radius = sharing_radius
        self.alpha = alpha

    def compute_shared_fitness(self, population: Population) -> np.ndarray:
        """
        计算共享适应度

        sh(d) = 1 - (d/σ)^α  if d < σ, else 0
        f_i' = f_i / Σ sh(d_ij)
        """
        n = population.size
        if n == 0:
            return np.array([])

        flats = np.array([c.flatten() for c in population.chromosomes])
        fitnesses = np.array([c.fitness for c in population.chromosomes])

        # 距离矩阵
        diff = flats[:, np.newaxis, :] - flats[np.newaxis, :, :]
        dists = np.linalg.norm(diff, axis=2)

        # 共享函数
        sharing = np.maximum(0, 1.0 - (dists / self.sharing_radius) ** self.alpha)
        np.fill_diagonal(sharing, 1.0)

        # 共享适应度
        niche_counts = sharing.sum(axis=1)
        shared = fitnesses / np.maximum(niche_counts, 1.0)

        return shared

    def apply(self, population: Population):
        """应用共享适应度到种群"""
        shared = self.compute_shared_fitness(population)
        for i, chrom in enumerate(population.chromosomes):
            chrom._shared_fitness = float(shared[i])


# ── CompetitiveCoevolution ──

class CompetitiveCoevolution:
    """
    竞争性协同进化 — 捕食者-猎物, 军备竞赛

    两个种群相互竞争:
    - 种群A的适应度 = 对抗种群B的表现
    - 种群B的适应度 = 对抗种群A的表现
    """

    def __init__(self,
                 pop_a_bounds: List[Tuple[float, float, int]],
                 pop_b_bounds: List[Tuple[float, float, int]],
                 competition_fn: Optional[Callable] = None,
                 pop_size: int = 30,
                 crossover_rate: float = 0.8,
                 mutation_rate: float = 0.1,
                 mutation_sigma: float = 0.1):
        self.pop_a_bounds = pop_a_bounds
        self.pop_b_bounds = pop_b_bounds
        self.competition_fn = competition_fn or self._default_competition
        self.pop_size = pop_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma

        self.pop_a: Optional[Population] = None
        self.pop_b: Optional[Population] = None
        self.hall_a = HallOfFame(max_size=10)
        self.hall_b = HallOfFame(max_size=10)
        self.history: List[Dict] = []

    def _default_competition(self, chrom_a: Chromosome,
                             chrom_b: Chromosome) -> Tuple[float, float]:
        """
        默认竞争: 参数空间中的距离博弈

        A想靠近B, B想远离A
        """
        flat_a = chrom_a.flatten()
        flat_b = chrom_b.flatten()
        max_len = max(len(flat_a), len(flat_b))
        if len(flat_a) < max_len:
            flat_a = np.pad(flat_a, (0, max_len - len(flat_a)))
        if len(flat_b) < max_len:
            flat_b = np.pad(flat_b, (0, max_len - len(flat_b)))

        dist = np.linalg.norm(flat_a - flat_b)
        max_dist = np.sqrt(max_len)
        score_a = 1.0 - dist / max_dist  # A靠近B得分高
        score_b = dist / max_dist         # B远离A得分高
        return float(score_a), float(score_b)

    def initialize(self):
        self.pop_a = Population.initialize(self.pop_a_bounds, self.pop_size)
        self.pop_b = Population.initialize(self.pop_b_bounds, self.pop_size)

    def evaluate(self):
        """基于对抗评估两个种群"""
        for chrom_a in self.pop_a.chromosomes:
            total_score = 0.0
            n_matches = min(5, self.pop_b.size)
            opponents = np.random.choice(
                self.pop_b.size, size=n_matches, replace=False
            )
            for j in opponents:
                score_a, _ = self.competition_fn(
                    chrom_a, self.pop_b.chromosomes[j]
                )
                total_score += score_a
            chrom_a.fitness = total_score / n_matches

        for chrom_b in self.pop_b.chromosomes:
            total_score = 0.0
            n_matches = min(5, self.pop_a.size)
            opponents = np.random.choice(
                self.pop_a.size, size=n_matches, replace=False
            )
            for j in opponents:
                _, score_b = self.competition_fn(
                    self.pop_a.chromosomes[j], chrom_b
                )
                total_score += score_b
            chrom_b.fitness = total_score / n_matches

    def _evolve_population(self, population: Population) -> Population:
        """单种群进化一步"""
        sorted_chroms = sorted(population.chromosomes,
                               key=lambda c: c.fitness, reverse=True)
        elites = [c.clone() for c in sorted_chroms[:2]]
        offspring = list(elites)

        while len(offspring) < population.size:
            p1 = Selection.tournament(population.chromosomes, k=3)
            p2 = Selection.tournament(population.chromosomes, k=3)
            if np.random.random() < self.crossover_rate:
                c1, c2 = Crossover.blend_sbx(p1, p2)
            else:
                c1, c2 = p1.clone(), p2.clone()
            c1 = Mutation.gaussian(c1, self.mutation_sigma, self.mutation_rate)
            c2 = Mutation.gaussian(c2, self.mutation_sigma, self.mutation_rate)
            offspring.append(c1)
            if len(offspring) < population.size:
                offspring.append(c2)

        population.chromosomes = offspring[:population.size]
        population.generation += 1
        return population

    def evolve(self, n_generations: int = 50) -> Dict:
        """
        执行竞争性协同进化

        Returns:
            进化结果统计
        """
        if self.pop_a is None or self.pop_b is None:
            self.initialize()

        for gen in range(n_generations):
            self.evaluate()
            self.hall_a.update(self.pop_a)
            self.hall_b.update(self.pop_b)

            self.pop_a = self._evolve_population(self.pop_a)
            self.pop_b = self._evolve_population(self.pop_b)

            self.history.append({
                'generation': gen,
                'best_a': self.hall_a.best_fitness,
                'best_b': self.hall_b.best_fitness,
                'mean_a': self.pop_a.mean_fitness,
                'mean_b': self.pop_b.mean_fitness,
            })

        return {
            'hall_of_fame_a': self.hall_a,
            'hall_of_fame_b': self.hall_b,
            'history': self.history,
        }


# ── CooperativeCoevolution ──

class CooperativeCoevolution:
    """
    合作性协同进化 — 子种群协作求解

    每个子种群负责优化问题的一部分，
    通过协作组装完整解来评估适应度
    """

    def __init__(self,
                 sub_pop_bounds: List[List[Tuple[float, float, int]]],
                 collaboration_fn: Optional[Callable] = None,
                 sub_pop_size: int = 30,
                 crossover_rate: float = 0.8,
                 mutation_rate: float = 0.1,
                 mutation_sigma: float = 0.1):
        self.sub_pop_bounds = sub_pop_bounds
        self.collaboration_fn = collaboration_fn or self._default_collaboration
        self.sub_pop_size = sub_pop_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.n_sub_pops = len(sub_pop_bounds)

        self.sub_populations: List[Population] = []
        self.halls: List[HallOfFame] = []
        self.history: List[Dict] = []

    def _default_collaboration(self,
                               sub_solutions: List[Chromosome]) -> float:
        """
        默认协作: 拼接子解，评估整体质量
        """
        full_flat = np.concatenate([s.flatten() for s in sub_solutions])
        center = np.ones_like(full_flat) * 0.5
        dist = np.linalg.norm(full_flat - center)
        return 1.0 / (1.0 + dist)

    def initialize(self):
        self.sub_populations = []
        self.halls = []
        for bounds in self.sub_pop_bounds:
            pop = Population.initialize(bounds, self.sub_pop_size)
            self.sub_populations.append(pop)
            self.halls.append(HallOfFame(max_size=5))

    def _get_best_from_others(self, exclude_idx: int) -> List[Chromosome]:
        """获取其他子种群的最佳个体"""
        best_others = []
        for i, (pop, hall) in enumerate(zip(self.sub_populations, self.halls)):
            if i == exclude_idx:
                continue
            best = hall.best or (pop.best if pop else None)
            if best:
                best_others.append(best)
        return best_others

    def evaluate_sub_pop(self, idx: int):
        """评估子种群 (与其他子种群最佳协作)"""
        pop = self.sub_populations[idx]
        best_others = self._get_best_from_others(idx)

        for chrom in pop.chromosomes:
            if best_others:
                sub_solutions = []
                for i in range(self.n_sub_pops):
                    if i == idx:
                        sub_solutions.append(chrom)
                    elif i < len(best_others) + (1 if idx < len(best_others) else 0):
                        adj_i = i if i < idx else i - 1
                        if adj_i < len(best_others):
                            sub_solutions.append(best_others[adj_i])
                        else:
                            sub_solutions.append(chrom)
                    else:
                        sub_solutions.append(chrom)
                # 确保子解数量正确
                while len(sub_solutions) < self.n_sub_pops:
                    sub_solutions.append(chrom)
                sub_solutions = sub_solutions[:self.n_sub_pops]
                chrom.fitness = self.collaboration_fn(sub_solutions)
            else:
                chrom.fitness = self.collaboration_fn([chrom])

    def _evolve_sub_pop(self, idx: int):
        """进化子种群一步"""
        pop = self.sub_populations[idx]
        sorted_chroms = sorted(pop.chromosomes,
                               key=lambda c: c.fitness, reverse=True)
        elites = [c.clone() for c in sorted_chroms[:2]]
        offspring = list(elites)

        while len(offspring) < pop.size:
            p1 = Selection.tournament(pop.chromosomes, k=3)
            p2 = Selection.tournament(pop.chromosomes, k=3)
            if np.random.random() < self.crossover_rate:
                c1, c2 = Crossover.blend_sbx(p1, p2)
            else:
                c1, c2 = p1.clone(), p2.clone()
            c1 = Mutation.gaussian(c1, self.mutation_sigma, self.mutation_rate)
            c2 = Mutation.gaussian(c2, self.mutation_sigma, self.mutation_rate)
            offspring.append(c1)
            if len(offspring) < pop.size:
                offspring.append(c2)

        pop.chromosomes = offspring[:pop.size]
        pop.generation += 1

    def evolve(self, n_generations: int = 50) -> Dict:
        """
        执行合作性协同进化
        """
        if not self.sub_populations:
            self.initialize()

        for gen in range(n_generations):
            for i in range(self.n_sub_pops):
                self.evaluate_sub_pop(i)
                self.halls[i].update(self.sub_populations[i])
                self._evolve_sub_pop(i)

            # 计算协作适应度
            best_sub = [hall.best for hall in self.halls if hall.best]
            if best_sub and len(best_sub) == self.n_sub_pops:
                collab_fitness = self.collaboration_fn(best_sub)
            else:
                collab_fitness = 0.0

            self.history.append({
                'generation': gen,
                'collaboration_fitness': collab_fitness,
                'sub_best_fitnesses': [
                    hall.best_fitness for hall in self.halls
                ],
            })

        return {
            'halls': self.halls,
            'history': self.history,
            'best_collaboration_fitness': (
                self.history[-1]['collaboration_fitness']
                if self.history else 0.0
            ),
        }


# ── CoevolutionaryEnvironment ──

class CoevolutionaryEnvironment:
    """
    协同进化环境 — 管理多种群竞争/合作

    整合竞争性和合作性协同进化
    """

    def __init__(self,
                 niches: Optional[List[Niche]] = None,
                 mode: str = "competitive"):
        self.niches = niches or []
        self.mode = mode  # "competitive" or "cooperative"
        self.hall_of_fame = HallOfFame(max_size=20)
        self.fitness_sharing = FitnessSharing()
        self.history: List[Dict] = []

    def add_niche(self, niche: Niche):
        self.niches.append(niche)

    def initialize(self, pop_size: int = 30):
        for niche in self.niches:
            niche.initialize(pop_size)

    def step(self, n_sub_generations: int = 1) -> Dict:
        """
        单步进化

        每个生态位独立进化，然后进行交互评估
        """
        results = {}

        # 独立进化
        for niche in self.niches:
            if niche.population is None:
                niche.initialize()

            ga = _make_simple_ga(niche.fitness_fn)
            ga.evolve(niche.population, n_generations=n_sub_generations)

            if niche.hall_of_fame:
                niche.hall_of_fame.update(niche.population)

            results[niche.name] = {
                'best_fitness': niche.population.best.fitness if niche.population.best else -np.inf,
                'mean_fitness': niche.population.mean_fitness,
                'diversity': niche.population.diversity,
            }

        # 交互评估
        if self.mode == "competitive" and len(self.niches) >= 2:
            self._competitive_evaluation()
        elif self.mode == "cooperative":
            self._cooperative_evaluation()

        # 全局名人堂
        for niche in self.niches:
            if niche.population:
                self.hall_of_fame.update(niche.population)

        self.history.append(results)
        return results

    def _competitive_evaluation(self):
        """竞争评估: 生态位间对抗"""
        for i in range(len(self.niches)):
            for j in range(i + 1, len(self.niches)):
                ni, nj = self.niches[i], self.niches[j]
                if ni.population and nj.population:
                    bi = ni.population.best
                    bj = nj.population.best
                    if bi and bj:
                        flat_i = bi.flatten()
                        flat_j = bj.flatten()
                        max_len = max(len(flat_i), len(flat_j))
                        if len(flat_i) < max_len:
                            flat_i = np.pad(flat_i, (0, max_len - len(flat_i)))
                        if len(flat_j) < max_len:
                            flat_j = np.pad(flat_j, (0, max_len - len(flat_j)))
                        dist = np.linalg.norm(flat_i - flat_j)
                        bonus = 0.01 / (1.0 + dist)
                        bi.fitness += bonus
                        bj.fitness += bonus

    def _cooperative_evaluation(self):
        """合作评估: 生态位间协作"""
        if len(self.niches) < 2:
            return
        best_chroms = []
        for niche in self.niches:
            if niche.population and niche.population.best:
                best_chroms.append(niche.population.best)

        if len(best_chroms) >= 2:
            flats = [c.flatten() for c in best_chroms]
            max_len = max(len(f) for f in flats)
            padded = [np.pad(f, (0, max_len - len(f))) for f in flats]
            mean_vec = np.mean(padded, axis=0)
            coherence = 1.0 / (1.0 + np.std(padded, axis=0).mean())
            for chrom in best_chroms:
                chrom.fitness += 0.01 * coherence

    def evolve(self, n_generations: int = 50,
               n_sub_generations: int = 1) -> Dict:
        """执行多代进化"""
        for _ in range(n_generations):
            self.step(n_sub_generations)

        return {
            'hall_of_fame': self.hall_of_fame,
            'n_niches': len(self.niches),
            'history': self.history,
        }


def _make_simple_ga(fitness_fn: FitnessFunction):
    from wave_domain.evolution.genetic import GeneticAlgorithm
    return GeneticAlgorithm(
        fitness_fn=fitness_fn,
        crossover_rate=0.8,
        mutation_rate=0.1,
        mutation_sigma=0.1,
        elitism_count=2,
    )
