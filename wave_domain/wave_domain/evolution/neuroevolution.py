"""
Neuroevolution — 神经进化

实现:
- EvolvableNN: 可进化拓扑的神经网络
- NEATConfig: NEAT超参数
- InnovationNumber: 基因创新编号追踪
- AddNodeMutation: 分裂连接，添加隐节点
- AddConnectionMutation: 添加新连接
- Phenotype: 从基因型表达的网络
- EvolveWaveAgent: 进化WaveAgent参数
"""

import numpy as np
from typing import Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field
from copy import deepcopy

from wave_domain.evolution.genetic import (
    Gene, Chromosome, FitnessFunction, GeneticAlgorithm,
    Population, Selection, Crossover, Mutation,
)


# ── InnovationNumber ──

class InnovationNumber:
    """
    创新编号 — 追踪基因创新用于交叉

    每个新的结构变异 (添加节点/连接) 获得唯一编号，
    相同变异在不同个体中共享相同编号
    """

    def __init__(self):
        self._counter = 0
        self._registry: Dict[Tuple, int] = {}

    def get(self, innovation_type: str, *key) -> int:
        """获取创新编号，相同key返回相同编号"""
        full_key = (innovation_type,) + key
        if full_key not in self._registry:
            self._counter += 1
            self._registry[full_key] = self._counter
        return self._registry[full_key]

    @property
    def current(self) -> int:
        return self._counter


# ── ConnectionGene / NodeGene ──

@dataclass
class NodeGene:
    """节点基因"""
    id: int
    node_type: str = "hidden"  # "input", "hidden", "output"
    activation: str = "tanh"
    bias: float = 0.0


@dataclass
class ConnectionGene:
    """连接基因"""
    innovation: int
    in_node: int
    out_node: int
    weight: float = 0.0
    enabled: bool = True


# ── EvolvableNN ──

class EvolvableNN:
    """
    可进化神经网络 — 拓扑可变

    基因型: 节点基因 + 连接基因
    表型: 前馈网络
    """

    def __init__(self, n_inputs: int, n_outputs: int,
                 innovation: Optional[InnovationNumber] = None):
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.innovation = innovation or InnovationNumber()

        self.nodes: Dict[int, NodeGene] = {}
        self.connections: List[ConnectionGene] = []

        self._init_minimal()

    def _init_minimal(self):
        """初始化最小网络: 输入直连输出"""
        for i in range(self.n_inputs):
            self.nodes[i] = NodeGene(id=i, node_type="input")

        for j in range(self.n_outputs):
            node_id = self.n_inputs + j
            self.nodes[node_id] = NodeGene(id=node_id, node_type="output")

        # 全连接
        for i in range(self.n_inputs):
            for j in range(self.n_outputs):
                out_id = self.n_inputs + j
                innov = self.innovation.get("conn", i, out_id)
                weight = np.random.uniform(-1, 1)
                self.connections.append(
                    ConnectionGene(innov, i, out_id, weight)
                )

    @property
    def n_hidden(self) -> int:
        return sum(1 for n in self.nodes.values() if n.node_type == "hidden")

    @property
    def n_connections(self) -> int:
        return len(self.connections)

    @property
    def n_enabled(self) -> int:
        return sum(1 for c in self.connections if c.enabled)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        前向传播 (拓扑排序)
        """
        if x.ndim == 1:
            x = x.reshape(1, -1)

        batch_size = x.shape[0]
        values = {}

        # 输入节点
        for i in range(self.n_inputs):
            values[i] = x[:, i] if i < x.shape[1] else np.zeros(batch_size)

        # 拓扑排序
        sorted_nodes = self._topological_sort()

        for node_id in sorted_nodes:
            if node_id in values:
                continue

            incoming = [c for c in self.connections
                        if c.out_node == node_id and c.enabled]

            if not incoming:
                values[node_id] = np.zeros(batch_size)
                continue

            total = np.zeros(batch_size)
            for conn in incoming:
                if conn.in_node in values:
                    total += values[conn.in_node] * conn.weight

            node = self.nodes.get(node_id)
            bias = node.bias if node else 0.0
            total += bias

            if node and node.node_type != "input":
                total = self._activate(total, node.activation)

            values[node_id] = total

        # 收集输出
        output_ids = sorted(
            nid for nid, n in self.nodes.items() if n.node_type == "output"
        )
        outputs = []
        for oid in output_ids:
            outputs.append(values.get(oid, np.zeros(batch_size)))

        if outputs:
            return np.column_stack(outputs)
        return np.zeros((batch_size, self.n_outputs))

    def _activate(self, x: np.ndarray, activation: str) -> np.ndarray:
        if activation == "tanh":
            return np.tanh(x)
        elif activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        elif activation == "relu":
            return np.maximum(0, x)
        else:
            return np.tanh(x)

    def _topological_sort(self) -> List[int]:
        """拓扑排序节点"""
        in_degree: Dict[int, int] = {nid: 0 for nid in self.nodes}
        for c in self.connections:
            if c.enabled and c.out_node in in_degree:
                in_degree[c.out_node] += 1

        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        order = []

        while queue:
            node = queue.pop(0)
            order.append(node)
            for c in self.connections:
                if c.enabled and c.in_node == node and c.out_node in in_degree:
                    in_degree[c.out_node] -= 1
                    if in_degree[c.out_node] == 0:
                        queue.append(c.out_node)

        # 添加未排序的节点 (可能有环，但尽量处理)
        for nid in self.nodes:
            if nid not in order:
                order.append(nid)

        return order

    def clone(self) -> 'EvolvableNN':
        nn = EvolvableNN.__new__(EvolvableNN)
        nn.n_inputs = self.n_inputs
        nn.n_outputs = self.n_outputs
        nn.innovation = self.innovation  # 共享创新编号
        nn.nodes = {nid: NodeGene(nid, n.node_type, n.activation, n.bias)
                    for nid, n in self.nodes.items()}
        nn.connections = [ConnectionGene(c.innovation, c.in_node, c.out_node,
                                         c.weight, c.enabled)
                          for c in self.connections]
        return nn

    def to_chromosome(self) -> Chromosome:
        """将网络编码为染色体"""
        # 权重 + 偏置
        weights = np.array([c.weight for c in self.connections])
        biases = np.array([n.bias for n in self.nodes.values()])
        values = np.concatenate([weights, biases]) if len(biases) > 0 else weights

        gene = Gene(
            values=values,
            lower_bounds=np.full_like(values, -3.0),
            upper_bounds=np.full_like(values, 3.0),
            name="nn_params",
        )
        return Chromosome(genes=[gene])

    def from_chromosome(self, chrom: Chromosome):
        """从染色体解码网络参数"""
        flat = chrom.flatten()
        n_weights = len(self.connections)
        if len(flat) >= n_weights:
            for i, c in enumerate(self.connections):
                c.weight = float(flat[i])
        if len(flat) > n_weights:
            node_list = list(self.nodes.values())
            for i, node in enumerate(node_list):
                if n_weights + i < len(flat):
                    node.bias = float(flat[n_weights + i])


# ── AddNodeMutation ──

class AddNodeMutation:
    """
    添加节点变异 — 分裂连接，插入隐节点

    原连接: A → B (weight w, enabled)
    变异后:
      A → C (weight 1.0, enabled)
      C → B (weight w, enabled)
      A → B (disabled)
    """

    def __init__(self, innovation: InnovationNumber):
        self.innovation = innovation

    def mutate(self, nn: EvolvableNN) -> EvolvableNN:
        child = nn.clone()

        enabled_conns = [c for c in child.connections if c.enabled]
        if not enabled_conns:
            return child

        conn = enabled_conns[np.random.randint(len(enabled_conns))]
        conn.enabled = False

        new_node_id = max(child.nodes.keys()) + 1
        child.nodes[new_node_id] = NodeGene(
            id=new_node_id,
            node_type="hidden",
            activation="tanh",
            bias=0.0,
        )

        innov1 = self.innovation.get("conn", conn.in_node, new_node_id)
        child.connections.append(
            ConnectionGene(innov1, conn.in_node, new_node_id, 1.0, True)
        )

        innov2 = self.innovation.get("conn", new_node_id, conn.out_node)
        child.connections.append(
            ConnectionGene(innov2, new_node_id, conn.out_node, conn.weight, True)
        )

        return child


# ── AddConnectionMutation ──

class AddConnectionMutation:
    """
    添加连接变异 — 在未连接的节点间添加连接
    """

    def __init__(self, innovation: InnovationNumber):
        self.innovation = innovation

    def mutate(self, nn: EvolvableNN) -> EvolvableNN:
        child = nn.clone()

        existing = {(c.in_node, c.out_node) for c in child.connections}
        possible = []

        node_ids = sorted(child.nodes.keys())
        input_ids = [nid for nid in node_ids if child.nodes[nid].node_type == "input"]
        hidden_ids = [nid for nid in node_ids if child.nodes[nid].node_type == "hidden"]
        output_ids = [nid for nid in node_ids if child.nodes[nid].node_type == "output"]

        non_input = hidden_ids + output_ids
        non_output = input_ids + hidden_ids

        for src in non_output:
            for dst in non_input:
                if src != dst and (src, dst) not in existing:
                    possible.append((src, dst))

        if not possible:
            return child

        src, dst = possible[np.random.randint(len(possible))]
        innov = self.innovation.get("conn", src, dst)
        weight = np.random.uniform(-1, 1)
        child.connections.append(
            ConnectionGene(innov, src, dst, weight, True)
        )

        return child


# ── Phenotype ──

class Phenotype:
    """
    表型 — 从基因型表达的网络

    将 EvolvableNN 基因型转换为可执行的前馈网络
    """

    @staticmethod
    def express(genotype: EvolvableNN) -> EvolvableNN:
        """表达基因型为表型 (当前直接使用 EvolvableNN)"""
        return genotype.clone()

    @staticmethod
    def evaluate(nn: EvolvableNN, inputs: np.ndarray) -> np.ndarray:
        """评估表型"""
        return nn.forward(inputs)

    @staticmethod
    def complexity(nn: EvolvableNN) -> Dict:
        """计算网络复杂度"""
        return {
            'n_nodes': len(nn.nodes),
            'n_hidden': nn.n_hidden,
            'n_connections': nn.n_connections,
            'n_enabled': nn.n_enabled,
            'n_disabled': nn.n_connections - nn.n_enabled,
        }


# ── NEATConfig ──

@dataclass
class NEATConfig:
    """NEAT超参数"""
    compatibility_threshold: float = 3.0
    crossover_rate: float = 0.7
    add_node_rate: float = 0.1
    add_connection_rate: float = 0.3
    weight_mutation_rate: float = 0.8
    weight_perturb_rate: float = 0.9
    weight_perturb_sigma: float = 0.1
    elitism_count: int = 2
    pop_size: int = 50
    n_generations: int = 50
    species_threshold: float = 3.0
    stagnation_limit: int = 15


# ── EvolveWaveAgent ──

class EvolveWaveAgent:
    """
    进化WaveAgent参数

    使用遗传算法优化WaveAgent的关键参数:
    - natural_freq: 自然频率
    - coupling_strength: 耦合强度
    - threshold: 阈值
    - learning_rate: 学习率
    - exploration_rate: 探索率
    """

    # WaveAgent参数边界: (lower, upper, dim)
    AGENT_PARAM_BOUNDS = [
        (0.1, 5.0, 1),   # natural_freq
        (0.0, 3.0, 1),   # coupling_strength
        (0.0, 1.0, 1),   # threshold
        (0.001, 0.1, 1), # learning_rate
        (0.0, 0.5, 1),   # exploration_rate
    ]
    AGENT_PARAM_NAMES = [
        "natural_freq", "coupling_strength",
        "threshold", "learning_rate", "exploration_rate",
    ]

    def __init__(self,
                 fitness_fn: Optional[FitnessFunction] = None,
                 config: Optional[NEATConfig] = None):
        self.config = config or NEATConfig()
        self.fitness_fn = fitness_fn or FitnessFunction()
        self.innovation = InnovationNumber()
        self.population: Optional[Population] = None
        self.best_agent_params: Optional[Dict] = None
        self.history: List[Dict] = []

    def initialize(self, pop_size: Optional[int] = None):
        """初始化种群"""
        size = pop_size or self.config.pop_size
        self.population = Population.initialize(
            self.AGENT_PARAM_BOUNDS, size, self.AGENT_PARAM_NAMES
        )
        self.fitness_fn.evaluate_population(self.population)

    def _chromosome_to_params(self, chrom: Chromosome) -> Dict:
        """染色体转Agent参数字典"""
        params = {}
        for gene in chrom.genes:
            if gene.name:
                params[gene.name] = float(gene.values[0])
        return params

    def evolve(self, n_generations: Optional[int] = None) -> Dict:
        """
        执行进化

        Returns:
            进化结果
        """
        if self.population is None:
            self.initialize()

        gens = n_generations or self.config.n_generations

        ga = GeneticAlgorithm(
            fitness_fn=self.fitness_fn,
            crossover_method="blend_sbx",
            mutation_method="gaussian",
            crossover_rate=self.config.crossover_rate,
            mutation_rate=self.config.weight_mutation_rate,
            mutation_sigma=self.config.weight_perturb_sigma,
            elitism_count=self.config.elitism_count,
        )

        self.population = ga.evolve(self.population, gens)

        best = self.population.best
        if best:
            self.best_agent_params = self._chromosome_to_params(best)

        self.history.append({
            'generation': self.population.generation,
            'best_fitness': best.fitness if best else -np.inf,
            'mean_fitness': self.population.mean_fitness,
            'diversity': self.population.diversity,
        })

        return {
            'best_params': self.best_agent_params,
            'best_fitness': best.fitness if best else -np.inf,
            'population': self.population,
            'history': self.history,
        }

    def evolve_with_topology(self, n_inputs: int = 8,
                             n_outputs: int = 4,
                             n_generations: Optional[int] = None) -> Dict:
        """
        使用NEAT进化 (拓扑+权重)

        Args:
            n_inputs: 输入维度
            n_outputs: 输出维度
            n_generations: 进化代数
        """
        gens = n_generations or self.config.n_generations
        innov = self.innovation

        # 初始化种群 (每个个体是一个 EvolvableNN)
        networks = [
            EvolvableNN(n_inputs, n_outputs, innov)
            for _ in range(self.config.pop_size)
        ]

        add_node = AddNodeMutation(innov)
        add_conn = AddConnectionMutation(innov)

        best_nn = None
        best_fitness = -np.inf

        for gen in range(gens):
            # 评估
            fitnesses = []
            for nn in networks:
                chrom = nn.to_chromosome()
                fit = self.fitness_fn.evaluate(chrom)
                fitnesses.append(fit)

            gen_best_idx = int(np.argmax(fitnesses))
            if fitnesses[gen_best_idx] > best_fitness:
                best_fitness = fitnesses[gen_best_idx]
                best_nn = networks[gen_best_idx].clone()

            # 选择 + 变异
            sorted_indices = np.argsort(fitnesses)[::-1]
            new_networks = [networks[i].clone() for i in sorted_indices[:self.config.elitism_count]]

            while len(new_networks) < self.config.pop_size:
                idx = sorted_indices[np.random.randint(min(5, len(sorted_indices)))]
                child = networks[idx].clone()

                # 结构变异
                if np.random.random() < self.config.add_node_rate:
                    child = add_node.mutate(child)
                if np.random.random() < self.config.add_connection_rate:
                    child = add_conn.mutate(child)

                # 权重变异
                if np.random.random() < self.config.weight_mutation_rate:
                    chrom = child.to_chromosome()
                    chrom = Mutation.gaussian(
                        chrom,
                        self.config.weight_perturb_sigma,
                        self.config.weight_perturb_rate,
                    )
                    child.from_chromosome(chrom)

                new_networks.append(child)

            networks = new_networks[:self.config.pop_size]

            self.history.append({
                'generation': gen,
                'best_fitness': best_fitness,
                'mean_fitness': float(np.mean(fitnesses)),
                'n_hidden': networks[0].n_hidden,
                'n_connections': networks[0].n_connections,
            })

        return {
            'best_nn': best_nn,
            'best_fitness': best_fitness,
            'history': self.history,
            'complexity': Phenotype.complexity(best_nn) if best_nn else {},
        }
