"""
evolution — 波域进化算法模块

实现遗传算法、物种形成、协同进化、神经进化，
用于优化 WaveAgent 参数与拓扑。

进化为径，适者为峰，涌为境。
"""

from wave_domain.evolution.genetic import (
    Gene,
    Chromosome,
    FitnessFunction,
    Selection,
    Crossover,
    Mutation,
    GeneticAlgorithm,
    Population,
)
from wave_domain.evolution.speciation import (
    Species,
    SpeciesManager,
    CompatibilityDistance,
    ExplicitFitnessSharing,
    StagnationDetector,
    SpeciesReport,
)
from wave_domain.evolution.coevolution import (
    CoevolutionaryEnvironment,
    CompetitiveCoevolution,
    CooperativeCoevolution,
    FitnessSharing,
    HallOfFame,
    Niche,
)
from wave_domain.evolution.neuroevolution import (
    EvolvableNN,
    NEATConfig,
    InnovationNumber,
    AddNodeMutation,
    AddConnectionMutation,
    Phenotype,
    EvolveWaveAgent,
)

__all__ = [
    "Gene", "Chromosome", "FitnessFunction", "Selection", "Crossover", "Mutation",
    "GeneticAlgorithm", "Population",
    "Species", "SpeciesManager", "CompatibilityDistance",
    "ExplicitFitnessSharing", "StagnationDetector", "SpeciesReport",
    "CoevolutionaryEnvironment", "CompetitiveCoevolution", "CooperativeCoevolution",
    "FitnessSharing", "HallOfFame", "Niche",
    "EvolvableNN", "NEATConfig", "InnovationNumber",
    "AddNodeMutation", "AddConnectionMutation", "Phenotype", "EvolveWaveAgent",
]
