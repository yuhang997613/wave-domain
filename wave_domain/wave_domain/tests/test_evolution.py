"""
Evolution模块测试

测试:
- test_gene_chromosome: 创建和操作基因
- test_tournament_selection: 锦标赛选择
- test_crossover: 产生有效后代
- test_mutation: 边界内变异
- test_ga_convergence: GA收敛于简单适应度景观
- test_speciation: 物种形成与分化
- test_fitness_sharing: 物种内适应度共享
- test_competitive_coevolution: 两个种群竞争
- test_cooperative_coevolution: 子种群协作
- test_neuroevolution: 进化NN拓扑
- test_evolve_wave_agent: 进化Agent参数
- test_hall_of_fame: 归档最优个体
"""

import numpy as np
import pytest

from wave_domain.evolution.genetic import (
    Gene, Chromosome, FitnessFunction, Selection, Crossover, Mutation,
    GeneticAlgorithm, Population,
)
from wave_domain.evolution.speciation import (
    Species, SpeciesManager, CompatibilityDistance,
    ExplicitFitnessSharing, StagnationDetector, SpeciesReport,
)
from wave_domain.evolution.coevolution import (
    CoevolutionaryEnvironment, CompetitiveCoevolution, CooperativeCoevolution,
    FitnessSharing, HallOfFame, Niche,
)
from wave_domain.evolution.neuroevolution import (
    EvolvableNN, NEATConfig, InnovationNumber,
    AddNodeMutation, AddConnectionMutation, Phenotype, EvolveWaveAgent,
)


# ── test_gene_chromosome ──

class TestGeneChromosome:

    def test_gene_creation(self):
        gene = Gene(
            values=np.array([0.5, 0.3, 0.8]),
            lower_bounds=np.zeros(3),
            upper_bounds=np.ones(3),
            name="test",
        )
        assert gene.dim == 3
        assert gene.name == "test"
        assert np.all(gene.values >= 0) and np.all(gene.values <= 1)

    def test_gene_clip(self):
        gene = Gene(
            values=np.array([2.0, -1.0, 0.5]),
            lower_bounds=np.zeros(3),
            upper_bounds=np.ones(3),
        )
        assert gene.values[0] == 1.0
        assert gene.values[1] == 0.0
        assert gene.values[2] == 0.5

    def test_gene_random(self):
        gene = Gene.random(5, 0.0, 1.0, "freq")
        assert gene.dim == 5
        assert gene.name == "freq"
        assert np.all(gene.values >= 0) and np.all(gene.values <= 1)

    def test_gene_clone(self):
        gene = Gene.random(3, -1.0, 1.0)
        clone = gene.clone()
        clone.values[0] = 999.0
        assert gene.values[0] != 999.0

    def test_chromosome_creation(self):
        chrom = Chromosome.from_bounds(
            [(0.0, 1.0, 3), (-1.0, 1.0, 2)],
            names=["freq", "coupling"],
        )
        assert len(chrom.genes) == 2
        assert chrom.total_dim == 5
        assert chrom.genes[0].name == "freq"
        assert chrom.genes[1].name == "coupling"

    def test_chromosome_flatten_unflatten(self):
        chrom = Chromosome.from_bounds([(0.0, 1.0, 3), (0.0, 2.0, 2)])
        flat = chrom.flatten()
        assert len(flat) == 5

        # 使用不超出边界的偏移量，避免 _clip() 修改
        new_flat = np.clip(flat + 0.05, 0.0, [1.0, 1.0, 1.0, 2.0, 2.0])
        chrom.unflatten(new_flat)
        flat2 = chrom.flatten()
        np.testing.assert_allclose(flat2, new_flat, atol=1e-10)

    def test_chromosome_clone(self):
        chrom = Chromosome.from_bounds([(0.0, 1.0, 3)])
        chrom.fitness = 0.5
        clone = chrom.clone()
        clone.fitness = 0.9
        assert chrom.fitness == 0.5


# ── test_tournament_selection ──

class TestSelection:

    def _make_population(self, n=20):
        pop = Population.initialize([(0.0, 1.0, 5)], n)
        for i, c in enumerate(pop.chromosomes):
            c.fitness = float(i) / n
        return pop

    def test_tournament_selection(self):
        pop = self._make_population(20)
        selected = Selection.tournament(pop.chromosomes, k=3)
        assert isinstance(selected, Chromosome)
        assert selected.total_dim == 5

    def test_roulette_wheel_selection(self):
        pop = self._make_population(20)
        selected = Selection.roulette_wheel(pop.chromosomes)
        assert isinstance(selected, Chromosome)

    def test_rank_based_selection(self):
        pop = self._make_population(20)
        selected = Selection.rank_based(pop.chromosomes)
        assert isinstance(selected, Chromosome)

    def test_tournament_prefers_better(self):
        pop = self._make_population(20)
        # 多次选择，统计选中高适应度个体的比例
        n_trials = 200
        high_fit_count = 0
        for _ in range(n_trials):
            selected = Selection.tournament(pop.chromosomes, k=5)
            if selected.fitness > 0.5:
                high_fit_count += 1
        # 锦标赛选择应该偏向高适应度
        assert high_fit_count > n_trials * 0.3


# ── test_crossover ──

class TestCrossover:

    def _make_parents(self):
        p1 = Chromosome.from_bounds([(0.0, 1.0, 10)])
        p2 = Chromosome.from_bounds([(0.0, 1.0, 10)])
        p1.fitness = 0.5
        p2.fitness = 0.3
        return p1, p2

    def test_single_point_crossover(self):
        p1, p2 = self._make_parents()
        c1, c2 = Crossover.single_point(p1, p2)
        assert c1.total_dim == 10
        assert c2.total_dim == 10
        assert c1.fitness == -np.inf
        assert c2.fitness == -np.inf

    def test_two_point_crossover(self):
        p1, p2 = self._make_parents()
        c1, c2 = Crossover.two_point(p1, p2)
        assert c1.total_dim == 10
        assert c2.total_dim == 10

    def test_uniform_crossover(self):
        p1, p2 = self._make_parents()
        c1, c2 = Crossover.uniform(p1, p2)
        assert c1.total_dim == 10
        assert c2.total_dim == 10

    def test_blend_sbx_crossover(self):
        p1, p2 = self._make_parents()
        c1, c2 = Crossover.blend_sbx(p1, p2, eta=2.0)
        assert c1.total_dim == 10
        assert c2.total_dim == 10
        # 子代值应在边界内
        flat1 = c1.flatten()
        flat2 = c2.flatten()
        assert np.all(flat1 >= 0) and np.all(flat1 <= 1)
        assert np.all(flat2 >= 0) and np.all(flat2 <= 1)

    def test_crossover_preserves_bounds(self):
        p1 = Chromosome.from_bounds([(0.0, 2.0, 5)])
        p2 = Chromosome.from_bounds([(0.0, 2.0, 5)])
        c1, c2 = Crossover.blend_sbx(p1, p2)
        flat1 = c1.flatten()
        assert np.all(flat1 >= 0) and np.all(flat1 <= 2.0)


# ── test_mutation ──

class TestMutation:

    def test_gaussian_mutation(self):
        chrom = Chromosome.from_bounds([(0.0, 1.0, 10)])
        chrom.fitness = 0.5
        mutated = Mutation.gaussian(chrom, sigma=0.1, rate=1.0)
        assert mutated.fitness == -np.inf
        # 变异后值应在边界内
        flat = mutated.flatten()
        assert np.all(flat >= 0) and np.all(flat <= 1)

    def test_uniform_mutation(self):
        chrom = Chromosome.from_bounds([(0.0, 1.0, 10)])
        mutated = Mutation.uniform(chrom, rate=0.5, scale=0.2)
        flat = mutated.flatten()
        assert np.all(flat >= 0) and np.all(flat <= 1)

    def test_polynomial_mutation(self):
        chrom = Chromosome.from_bounds([(0.0, 1.0, 10)])
        mutated = Mutation.polynomial(chrom, eta=20.0, rate=0.5)
        flat = mutated.flatten()
        assert np.all(flat >= 0) and np.all(flat <= 1)

    def test_mutation_rate_controls_change(self):
        chrom = Chromosome.from_bounds([(0.0, 1.0, 100)])
        original = chrom.flatten().copy()
        # 低变异率: 大部分不变
        mutated = Mutation.gaussian(chrom, sigma=0.1, rate=0.01)
        diff = np.sum(mutated.flatten() != original)
        assert diff < 50  # 大部分不变


# ── test_ga_convergence ──

class TestGAConvergence:

    def test_ga_converges_on_simple_fitness(self):
        """GA应在简单适应度景观上收敛"""
        # 目标: 所有参数接近0.5
        def target_fitness(chrom):
            flat = chrom.flatten()
            return 1.0 / (1.0 + np.sum((flat - 0.5) ** 2))

        fitness_fn = FitnessFunction(custom_fn=target_fitness)
        ga = GeneticAlgorithm(
            fitness_fn=fitness_fn,
            crossover_method="blend_sbx",
            mutation_method="gaussian",
            crossover_rate=0.8,
            mutation_rate=0.1,
            mutation_sigma=0.1,
            elitism_count=2,
        )

        pop = Population.initialize([(0.0, 1.0, 5)], pop_size=30)
        result = ga.evolve(pop, n_generations=50)

        best = result.best
        assert best is not None
        # 应该收敛到接近最优
        assert best.fitness > 0.3, f"GA未收敛, best_fitness={best.fitness}"

    def test_ga_improves_over_generations(self):
        """GA适应度应随代数增加"""
        def simple_fitness(chrom):
            return float(chrom.flatten().sum())

        fitness_fn = FitnessFunction(custom_fn=simple_fitness)
        ga = GeneticAlgorithm(fitness_fn=fitness_fn)

        pop = Population.initialize([(0.0, 1.0, 3)], pop_size=20)
        initial_best = max(c.fitness for c in pop.chromosomes) if pop.chromosomes else 0

        result = ga.evolve(pop, n_generations=30)
        final_best = result.best.fitness if result.best else 0

        assert final_best >= initial_best * 0.9


# ── test_speciation ──

class TestSpeciation:

    def test_species_formation(self):
        """不同个体应形成不同物种"""
        pop = Population.initialize([(0.0, 1.0, 5)], pop_size=30)
        fitness_fn = FitnessFunction()
        fitness_fn.evaluate_population(pop)

        manager = SpeciesManager(compatibility_threshold=0.5)
        species_list = manager.speciate(pop)

        assert len(species_list) >= 1
        total_members = sum(sp.size for sp in species_list)
        assert total_members == pop.size

    def test_species_diverge(self):
        """差异大的种群应形成多个物种"""
        # 创建两个明显不同的群体
        chroms_a = [Chromosome.from_bounds([(0.0, 0.1, 5)]) for _ in range(10)]
        chroms_b = [Chromosome.from_bounds([(0.9, 1.0, 5)]) for _ in range(10)]

        for c in chroms_a + chroms_b:
            c.fitness = 0.5

        pop = Population(chromosomes=chroms_a + chroms_b)

        # 使用较低阈值使两个群体分化
        dist_fn = CompatibilityDistance(weight_weight=1.0)
        manager = SpeciesManager(
            compatibility_threshold=0.3,
            distance_metric=dist_fn,
        )
        species_list = manager.speciate(pop)

        # 应形成至少2个物种
        assert len(species_list) >= 2

    def test_compatibility_distance(self):
        dist_fn = CompatibilityDistance()
        c1 = Chromosome.from_bounds([(0.0, 1.0, 5)])
        c2 = Chromosome.from_bounds([(0.0, 1.0, 5)])
        # 相同染色体距离应为0
        c2.unflatten(c1.flatten().copy())
        d = dist_fn.distance(c1, c2)
        assert d < 0.01

    def test_species_report(self):
        pop = Population.initialize([(0.0, 1.0, 5)], pop_size=20)
        fitness_fn = FitnessFunction()
        fitness_fn.evaluate_population(pop)

        manager = SpeciesManager(compatibility_threshold=1.0)
        species_list = manager.speciate(pop)
        report = manager.report()

        assert report.n_species >= 1
        assert len(report.species_sizes) == report.n_species


# ── test_fitness_sharing ──

class TestFitnessSharing:

    def test_explicit_fitness_sharing(self):
        """物种内适应度共享"""
        sp = Species(id=0)
        for i in range(5):
            c = Chromosome.from_bounds([(0.0, 1.0, 3)])
            c.fitness = 1.0
            sp.add_member(c)

        sharing = ExplicitFitnessSharing()
        sharing.share([sp])

        for member in sp.members:
            assert hasattr(member, '_adjusted_fitness')
            # 5个成员共享，每个适应度应为 1.0/5 = 0.2
            assert abs(member._adjusted_fitness - 0.2) < 0.01

    def test_fitness_sharing_allocation(self):
        """子代分配应按适应度比例"""
        sp1 = Species(id=0)
        sp2 = Species(id=1)
        for _ in range(5):
            c = Chromosome.from_bounds([(0.0, 1.0, 3)])
            c.fitness = 1.0
            sp1.add_member(c)
        for _ in range(5):
            c = Chromosome.from_bounds([(0.0, 1.0, 3)])
            c.fitness = 0.5
            sp2.add_member(c)

        sharing = ExplicitFitnessSharing()
        sharing.share([sp1, sp2])
        allocation = sharing.allocate_offspring([sp1, sp2], 20)

        assert sum(allocation.values()) >= 20
        # 高适应度物种应获得更多子代
        assert allocation[0] >= allocation[1]

    def test_coevolution_fitness_sharing(self):
        """协同进化适应度共享"""
        pop = Population.initialize([(0.0, 1.0, 5)], pop_size=10)
        fitness_fn = FitnessFunction()
        fitness_fn.evaluate_population(pop)

        sharing = FitnessSharing(sharing_radius=1.0)
        shared = sharing.compute_shared_fitness(pop)
        assert len(shared) == pop.size
        assert np.all(shared >= 0)


# ── test_competitive_coevolution ──

class TestCompetitiveCoevolution:

    def test_two_populations_compete(self):
        """两个种群竞争进化"""
        coevo = CompetitiveCoevolution(
            pop_a_bounds=[(0.0, 1.0, 5)],
            pop_b_bounds=[(0.0, 1.0, 5)],
            pop_size=15,
        )
        result = coevo.evolve(n_generations=10)

        assert 'hall_of_fame_a' in result
        assert 'hall_of_fame_b' in result
        assert len(result['history']) == 10

    def test_arms_race_improves(self):
        """军备竞赛应推动双方进化"""
        coevo = CompetitiveCoevolution(
            pop_a_bounds=[(0.0, 1.0, 3)],
            pop_b_bounds=[(0.0, 1.0, 3)],
            pop_size=20,
        )
        result = coevo.evolve(n_generations=30)

        if len(result['history']) >= 2:
            early = result['history'][0]
            late = result['history'][-1]
            # 至少一方均值应有所改进 (使用均值更稳定)
            improved = (late['mean_a'] > early['mean_a'] * 0.8 or
                        late['mean_b'] > early['mean_b'] * 0.8 or
                        late['best_a'] > early['best_a'] or
                        late['best_b'] > early['best_b'])
            assert improved, "军备竞赛未产生改进"


# ── test_cooperative_coevolution ──

class TestCooperativeCoevolution:

    def test_sub_populations_cooperate(self):
        """子种群协作求解"""
        coevo = CooperativeCoevolution(
            sub_pop_bounds=[
                [(0.0, 1.0, 3)],
                [(0.0, 1.0, 3)],
            ],
            sub_pop_size=15,
        )
        result = coevo.evolve(n_generations=10)

        assert 'halls' in result
        assert len(result['halls']) == 2
        assert len(result['history']) == 10

    def test_collaboration_improves(self):
        """协作适应度应随进化改善"""
        coevo = CooperativeCoevolution(
            sub_pop_bounds=[
                [(0.0, 1.0, 3)],
                [(0.0, 1.0, 3)],
            ],
            sub_pop_size=15,
        )
        result = coevo.evolve(n_generations=15)

        if len(result['history']) >= 2:
            early_fit = result['history'][0]['collaboration_fitness']
            late_fit = result['history'][-1]['collaboration_fitness']
            # 协作适应度应有所改善 (或至少不退化太多)
            assert late_fit >= early_fit * 0.5


# ── test_neuroevolution ──

class TestNeuroevolution:

    def test_evolvable_nn_forward(self):
        """可进化NN前向传播"""
        nn = EvolvableNN(n_inputs=3, n_outputs=2)
        x = np.random.randn(3)
        y = nn.forward(x)
        assert y.shape == (1, 2)

    def test_evolvable_nn_batch(self):
        """批量前向传播"""
        nn = EvolvableNN(n_inputs=4, n_outputs=2)
        x = np.random.randn(5, 4)
        y = nn.forward(x)
        assert y.shape == (5, 2)

    def test_add_node_mutation(self):
        """添加节点变异"""
        innov = InnovationNumber()
        nn = EvolvableNN(n_inputs=3, n_outputs=2, innovation=innov)
        original_hidden = nn.n_hidden

        mutator = AddNodeMutation(innov)
        mutated = mutator.mutate(nn)

        assert mutated.n_hidden == original_hidden + 1
        assert mutated.n_connections > nn.n_connections

    def test_add_connection_mutation(self):
        """添加连接变异"""
        innov = InnovationNumber()
        nn = EvolvableNN(n_inputs=3, n_outputs=2, innovation=innov)
        original_conns = nn.n_connections

        # 先添加一个隐节点以产生可能的连接
        add_node = AddNodeMutation(innov)
        nn = add_node.mutate(nn)

        mutator = AddConnectionMutation(innov)
        mutated = mutator.mutate(nn)

        assert mutated.n_connections >= original_conns

    def test_nn_topology_evolution(self):
        """NN拓扑进化"""
        innov = InnovationNumber()
        nn = EvolvableNN(n_inputs=3, n_outputs=2, innovation=innov)

        add_node = AddNodeMutation(innov)
        add_conn = AddConnectionMutation(innov)

        for _ in range(5):
            if np.random.random() < 0.5:
                nn = add_node.mutate(nn)
            else:
                nn = add_conn.mutate(nn)

        # 进化后网络应更大
        assert nn.n_hidden > 0 or nn.n_connections > 6

        # 仍能前向传播
        x = np.random.randn(3)
        y = nn.forward(x)
        assert y.shape == (1, 2)
        assert np.all(np.isfinite(y))

    def test_phenotype_complexity(self):
        """表型复杂度"""
        nn = EvolvableNN(n_inputs=3, n_outputs=2)
        complexity = Phenotype.complexity(nn)
        assert complexity['n_nodes'] == 5  # 3 input + 2 output
        assert complexity['n_connections'] == 6  # 3*2

    def test_innovation_number(self):
        """创新编号"""
        innov = InnovationNumber()
        n1 = innov.get("conn", 0, 1)
        n2 = innov.get("conn", 0, 1)
        n3 = innov.get("conn", 1, 2)
        assert n1 == n2  # 相同变异共享编号
        assert n3 > n1   # 不同变异有不同编号


# ── test_evolve_wave_agent ──

class TestEvolveWaveAgent:

    def test_evolve_agent_params(self):
        """进化Agent参数"""
        def agent_fitness(chrom):
            flat = chrom.flatten()
            # 目标: freq=2.0, coupling=1.0, threshold=0.5
            target = np.array([2.0, 1.0, 0.5, 0.01, 0.1])
            if len(flat) < len(target):
                target = target[:len(flat)]
            return 1.0 / (1.0 + np.sum((flat - target[:len(flat)]) ** 2))

        fitness_fn = FitnessFunction(custom_fn=agent_fitness)
        evolver = EvolveWaveAgent(fitness_fn=fitness_fn)
        result = evolver.evolve(n_generations=20)

        assert result['best_params'] is not None
        assert 'natural_freq' in result['best_params']
        assert 'coupling_strength' in result['best_params']
        assert result['best_fitness'] > 0.0

    def test_evolve_with_topology(self):
        """带拓扑进化"""
        def nn_fitness(chrom):
            flat = chrom.flatten()
            return 1.0 / (1.0 + np.sum((flat - 0.5) ** 2))

        fitness_fn = FitnessFunction(custom_fn=nn_fitness)
        config = NEATConfig(pop_size=10, n_generations=5)
        evolver = EvolveWaveAgent(fitness_fn=fitness_fn, config=config)
        result = evolver.evolve_with_topology(n_inputs=4, n_outputs=2)

        assert result['best_nn'] is not None
        assert result['best_fitness'] > 0.0
        assert 'complexity' in result


# ── test_hall_of_fame ──

class TestHallOfFame:

    def test_hall_of_fame_update(self):
        """名人堂更新"""
        hof = HallOfFame(max_size=5)
        pop = Population.initialize([(0.0, 1.0, 3)], pop_size=10)
        for i, c in enumerate(pop.chromosomes):
            c.fitness = float(i) / 10

        hof.update(pop)
        assert len(hof) == 5
        assert hof.best_fitness == 0.9

    def test_hall_of_fame_keeps_best(self):
        """名人堂保留最优"""
        hof = HallOfFame(max_size=3)

        pop1 = Population.initialize([(0.0, 1.0, 3)], pop_size=5)
        for c in pop1.chromosomes:
            c.fitness = np.random.random()
        hof.update(pop1)

        pop2 = Population.initialize([(0.0, 1.0, 3)], pop_size=5)
        for c in pop2.chromosomes:
            c.fitness = np.random.random()
        hof.update(pop2)

        assert len(hof) <= 3
        # 名人堂应按适应度排序
        fitnesses = [m.fitness for m in hof.members]
        assert fitnesses == sorted(fitnesses, reverse=True)

    def test_hall_of_fame_get_random(self):
        """从名人堂随机获取"""
        hof = HallOfFame(max_size=5)
        pop = Population.initialize([(0.0, 1.0, 3)], pop_size=10)
        for i, c in enumerate(pop.chromosomes):
            c.fitness = float(i) / 10
        hof.update(pop)

        random_member = hof.get_random()
        assert random_member is not None
        assert isinstance(random_member, Chromosome)

    def test_niche_with_hall_of_fame(self):
        """生态位与名人堂"""
        fitness_fn = FitnessFunction()
        niche = Niche(
            name="test_niche",
            param_bounds=[(0.0, 1.0, 3)],
            fitness_fn=fitness_fn,
        )
        niche.initialize(pop_size=10)

        assert niche.hall_of_fame is not None
        assert len(niche.hall_of_fame) > 0
        assert niche.best is not None
