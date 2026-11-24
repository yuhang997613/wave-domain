"""
Speciation — 物种形成

实现:
- Species: 相似个体群
- SpeciesManager: 创建/合并/分裂物种
- CompatibilityDistance: 加权基因差异距离
- ExplicitFitnessSharing: 物种内适应度共享 (NEAT-style)
- StagnationDetector: 检测停滞物种
- SpeciesReport: 物种统计报告
"""

import numpy as np
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field

from wave_domain.evolution.genetic import Chromosome, Population


# ── CompatibilityDistance ──

class CompatibilityDistance:
    """
    兼容距离 — 加权基因差异

    δ = c1·ΔE/N + c2·ΔD/N + c3·ΔW

    简化版: 使用欧氏距离的加权组合
    """

    def __init__(self,
                 weight_excess: float = 1.0,
                 weight_disjoint: float = 1.0,
                 weight_weight: float = 0.4,
                 normalization: float = 1.0):
        self.c1 = weight_excess
        self.c2 = weight_disjoint
        self.c3 = weight_weight
        self.normalization = normalization

    def distance(self, chrom1: Chromosome, chrom2: Chromosome) -> float:
        flat1 = chrom1.flatten()
        flat2 = chrom2.flatten()
        max_len = max(len(flat1), len(flat2))
        if max_len == 0:
            return 0.0

        # 对齐长度
        if len(flat1) < max_len:
            flat1 = np.pad(flat1, (0, max_len - len(flat1)))
        if len(flat2) < max_len:
            flat2 = np.pad(flat2, (0, max_len - len(flat2)))

        # 基因差异 (权重距离)
        weight_diff = np.linalg.norm(flat1 - flat2) / np.sqrt(max_len)

        # 结构差异 (维度差异)
        dim_diff = abs(chrom1.total_dim - chrom2.total_dim)
        n_genes_diff = abs(len(chrom1.genes) - len(chrom2.genes))

        delta = (self.c1 * dim_diff / self.normalization +
                 self.c2 * n_genes_diff / self.normalization +
                 self.c3 * weight_diff)
        return float(delta)


# ── Species ──

@dataclass
class Species:
    """
    物种 — 相似个体群
    """
    id: int
    members: List[Chromosome] = field(default_factory=list)
    representative: Optional[Chromosome] = None
    best_fitness: float = -np.inf
    best_fitness_history: List[float] = field(default_factory=list)
    stagnation_count: int = 0
    adjusted_fitness_sum: float = 0.0

    def add_member(self, chromosome: Chromosome):
        self.members.append(chromosome)

    def set_representative(self, chromosome: Chromosome):
        self.representative = chromosome.clone()

    def update_best(self):
        if self.members:
            current_best = max(m.fitness for m in self.members)
            if current_best > self.best_fitness:
                self.best_fitness = current_best
                self.stagnation_count = 0
            else:
                self.stagnation_count += 1
            self.best_fitness_history.append(current_best)

    @property
    def size(self) -> int:
        return len(self.members)

    def clear_members(self):
        self.members = []


# ── ExplicitFitnessSharing ──

class ExplicitFitnessSharing:
    """
    显式适应度共享 (NEAT-style)

    f_i' = f_i / |S|

    物种内个体共享适应度，防止单一物种主导
    """

    def __init__(self, min_species_size: int = 2):
        self.min_species_size = min_species_size

    def share(self, species_list: List[Species]) -> List[Species]:
        for sp in species_list:
            n = max(len(sp.members), 1)
            sp.adjusted_fitness_sum = 0.0
            for member in sp.members:
                member._adjusted_fitness = member.fitness / n
                sp.adjusted_fitness_sum += member._adjusted_fitness
        return species_list

    def allocate_offspring(self, species_list: List[Species],
                           total_offspring: int) -> Dict[int, int]:
        """
        按适应度比例分配子代数量
        """
        total_adj = sum(sp.adjusted_fitness_sum for sp in species_list)
        if total_adj == 0:
            equal = total_offspring // max(len(species_list), 1)
            return {sp.id: equal for sp in species_list}

        allocation = {}
        remaining = total_offspring
        for sp in species_list:
            proportion = sp.adjusted_fitness_sum / total_adj
            n = max(1, int(proportion * total_offspring))
            allocation[sp.id] = n
            remaining -= n

        # 分配余数给最佳物种
        if remaining > 0 and species_list:
            best_sp = max(species_list, key=lambda s: s.adjusted_fitness_sum)
            allocation[best_sp.id] += remaining

        return allocation


# ── StagnationDetector ──

class StagnationDetector:
    """
    停滞检测器 — 检测无改进物种

    当物种连续 max_stagnation 代无改进时标记为停滞
    """

    def __init__(self, max_stagnation: int = 15):
        self.max_stagnation = max_stagnation

    def detect(self, species_list: List[Species]) -> List[Species]:
        stagnant = []
        for sp in species_list:
            if sp.stagnation_count >= self.max_stagnation:
                stagnant.append(sp)
        return stagnant

    def prune(self, species_list: List[Species],
              keep_top: int = 1) -> List[Species]:
        """
        修剪停滞物种，保留 top 个最佳物种
        """
        # 按最佳适应度排序
        sorted_species = sorted(species_list,
                                key=lambda s: s.best_fitness, reverse=True)
        active = sorted_species[:keep_top]

        # 非停滞物种也保留
        for sp in sorted_species[keep_top:]:
            if sp.stagnation_count < self.max_stagnation:
                active.append(sp)

        return active


# ── SpeciesReport ──

@dataclass
class SpeciesReport:
    """
    物种统计报告
    """
    n_species: int = 0
    species_sizes: List[int] = field(default_factory=list)
    best_fitness_per_species: List[float] = field(default_factory=list)
    mean_fitness_per_species: List[float] = field(default_factory=list)
    stagnant_count: int = 0
    total_adjusted_fitness: float = 0.0

    @staticmethod
    def from_species(species_list: List[Species]) -> 'SpeciesReport':
        report = SpeciesReport()
        report.n_species = len(species_list)
        report.species_sizes = [sp.size for sp in species_list]
        report.best_fitness_per_species = [sp.best_fitness for sp in species_list]
        report.mean_fitness_per_species = [
            np.mean([m.fitness for m in sp.members]) if sp.members else 0.0
            for sp in species_list
        ]
        report.stagnant_count = sum(
            1 for sp in species_list if sp.stagnation_count >= 15
        )
        report.total_adjusted_fitness = sum(
            sp.adjusted_fitness_sum for sp in species_list
        )
        return report

    def to_dict(self) -> Dict:
        return {
            'n_species': self.n_species,
            'species_sizes': self.species_sizes,
            'best_fitness_per_species': self.best_fitness_per_species,
            'mean_fitness_per_species': self.mean_fitness_per_species,
            'stagnant_count': self.stagnant_count,
            'total_adjusted_fitness': self.total_adjusted_fitness,
        }


# ── SpeciesManager ──

class SpeciesManager:
    """
    物种管理器 — 创建/合并/分裂物种

    基于 NEAT 物种形成算法:
    1. 选择代表
    2. 分配个体到最近物种
    3. 合并过近物种 / 分裂过大物种
    """

    def __init__(self,
                 compatibility_threshold: float = 1.0,
                 distance_metric: Optional[CompatibilityDistance] = None,
                 fitness_sharing: Optional[ExplicitFitnessSharing] = None,
                 stagnation_detector: Optional[StagnationDetector] = None):
        self.compatibility_threshold = compatibility_threshold
        self.distance = distance_metric or CompatibilityDistance()
        self.fitness_sharing = fitness_sharing or ExplicitFitnessSharing()
        self.stagnation_detector = stagnation_detector or StagnationDetector()
        self.species: List[Species] = []
        self._next_species_id = 0

    def speciate(self, population: Population) -> List[Species]:
        """
        将种群分配到物种
        """
        # 清除旧成员
        for sp in self.species:
            sp.clear_members()

        for chrom in population.chromosomes:
            assigned = False
            for sp in self.species:
                if sp.representative is not None:
                    dist = self.distance.distance(chrom, sp.representative)
                    if dist < self.compatibility_threshold:
                        sp.add_member(chrom)
                        assigned = True
                        break

            if not assigned:
                new_sp = self._create_species(chrom)
                self.species.append(new_sp)

        # 移除空物种
        self.species = [sp for sp in self.species if sp.size > 0]

        # 更新最佳适应度
        for sp in self.species:
            sp.update_best()

        # 适应度共享
        self.fitness_sharing.share(self.species)

        return self.species

    def _create_species(self, representative: Chromosome) -> Species:
        sp = Species(id=self._next_species_id)
        self._next_species_id += 1
        sp.set_representative(representative)
        sp.add_member(representative)
        return sp

    def merge_close_species(self, threshold: Optional[float] = None) -> List[Species]:
        """
        合并距离过近的物种
        """
        merge_threshold = threshold or self.compatibility_threshold * 0.5
        merged: Set[int] = set()
        new_species = []

        for i, sp1 in enumerate(self.species):
            if sp1.id in merged:
                continue
            for j, sp2 in enumerate(self.species):
                if i == j or sp2.id in merged:
                    continue
                if (sp1.representative is not None and
                        sp2.representative is not None):
                    dist = self.distance.distance(
                        sp1.representative, sp2.representative)
                    if dist < merge_threshold:
                        sp1.members.extend(sp2.members)
                        merged.add(sp2.id)
            new_species.append(sp1)

        self.species = new_species
        return self.species

    def split_large_species(self, max_size: int = 50) -> List[Species]:
        """
        分裂过大物种
        """
        new_species_list = []
        for sp in self.species:
            if sp.size > max_size:
                half = sp.size // 2
                sp1 = Species(id=sp.id)
                sp1.members = sp.members[:half]
                sp1.set_representative(sp.members[0])
                sp1.best_fitness = sp.best_fitness
                sp1.stagnation_count = sp.stagnation_count

                sp2 = self._create_species(sp.members[half])
                sp2.members = sp.members[half:]

                new_species_list.extend([sp1, sp2])
            else:
                new_species_list.append(sp)

        self.species = new_species_list
        return self.species

    def prune_stagnant(self, keep_top: int = 1) -> List[Species]:
        """修剪停滞物种"""
        self.species = self.stagnation_detector.prune(self.species, keep_top)
        return self.species

    def report(self) -> SpeciesReport:
        return SpeciesReport.from_species(self.species)
