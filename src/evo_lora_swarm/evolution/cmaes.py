"""
CMA-ES (Covariance Matrix Adaptation Evolution Strategy) for LoRA Evolution.

Combines CMA-ES for weight optimization with genetic operators for diversity.
"""

import torch
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Callable
from dataclasses import dataclass
import logging

try:
    import cma
    HAS_CMA = True
except ImportError:
    HAS_CMA = False

from .base import BaseEvolver, EvolutionConfig, EvolutionState
from ..models.lora_pool import LoRAExpert
from ..models.weight_utils import (
    flatten_expert_weights,
    unflatten_expert_weights,
    compute_weight_distance,
)

logger = logging.getLogger(__name__)


@dataclass
class CMAESConfig(EvolutionConfig):
    """CMA-ES specific configuration."""

    # CMA-ES parameters
    sigma0: float = 0.5  # Initial step size
    popsize: Optional[int] = None  # CMA population (default: 4 + 3*ln(n))

    # Weight space
    weight_bounds: Tuple[float, float] = (-10.0, 10.0)

    # Restarts
    enable_restarts: bool = True
    restart_threshold: float = 1e-8  # Restart when sigma drops below

    # Subspace optimization
    use_subspace: bool = True  # Optimize in PCA subspace
    subspace_dim: int = 100  # Dimension of subspace

    # Hybrid with genetic
    genetic_fraction: float = 0.3  # Fraction using genetic operators


class CMAESEvolver(BaseEvolver):
    """CMA-ES based evolution for LoRA experts.

    Uses CMA-ES for continuous weight optimization with optional
    genetic operators for maintaining diversity.
    """

    def __init__(self, config: CMAESConfig):
        """Initialize CMA-ES evolver.

        Args:
            config: CMA-ES configuration.
        """
        if not HAS_CMA:
            raise ImportError("cma package required. Install with: pip install cma")

        super().__init__(config)
        self.config: CMAESConfig = config

        self._cma_optimizer: Optional[cma.CMAEvolutionStrategy] = None
        self._population: List[LoRAExpert] = []
        self._fitness_fn: Optional[Callable] = None
        self._weight_template: Optional[Dict] = None
        self._weight_dim: int = 0

        # Subspace projection
        self._subspace_basis: Optional[np.ndarray] = None
        self._subspace_mean: Optional[np.ndarray] = None

        # Per-domain CMA optimizers for specialization
        self._domain_optimizers: Dict[str, cma.CMAEvolutionStrategy] = {}

    def initialize(
        self,
        population: List[LoRAExpert],
        fitness_fn: Callable[[List[LoRAExpert]], List[float]],
    ) -> None:
        """Initialize CMA-ES with population.

        Args:
            population: Initial LoRA expert population.
            fitness_fn: Fitness evaluation function.
        """
        self._population = population
        self._fitness_fn = fitness_fn

        if not population:
            raise ValueError("Population cannot be empty")

        # Get weight template from first expert
        self._weight_template = population[0].weights
        self._weight_dim = self._compute_weight_dim()

        logger.info(f"Weight dimension: {self._weight_dim}")

        # Initialize subspace if enabled
        if self.config.use_subspace and self._weight_dim > self.config.subspace_dim:
            self._initialize_subspace()

        # Initialize CMA-ES optimizer
        self._initialize_cma()

        # Group population by domain
        self._domain_populations = self._group_by_domain(population)

    def step(self) -> Tuple[List[LoRAExpert], List[float]]:
        """Perform one CMA-ES generation.

        Returns:
            Updated population and fitness scores.
        """
        # Get batch for GPU evaluation
        batch_size = min(self.config.batch_size, len(self._population))

        # CMA-ES ask for new solutions
        if self._cma_optimizer is not None:
            cma_solutions = self._ask_cma(batch_size)
        else:
            cma_solutions = []

        # Create experts from CMA solutions
        cma_experts = []
        for sol in cma_solutions:
            expert = self._solution_to_expert(sol)
            cma_experts.append(expert)

        # Genetic operators for diversity (hybrid approach)
        n_genetic = int(batch_size * self.config.genetic_fraction)
        genetic_experts = self._create_genetic_offspring(n_genetic)

        # Combine CMA and genetic populations
        batch_experts = cma_experts + genetic_experts

        # Evaluate fitness
        fitness_scores = self._fitness_fn(batch_experts)

        # CMA-ES tell (update distribution)
        if cma_solutions and self._cma_optimizer is not None:
            # CMA minimizes, so negate fitness
            cma_fitness = [-f for f in fitness_scores[:len(cma_solutions)]]
            self._cma_optimizer.tell(cma_solutions, cma_fitness)

        # Update population with best individuals
        self._update_population(batch_experts, fitness_scores)

        # Check for restart
        if self.config.enable_restarts:
            self._check_restart()

        return self._population, [e.fitness for e in self._population]

    def get_best(self, k: int = 1) -> List[LoRAExpert]:
        """Get k best experts.

        Args:
            k: Number of top experts.

        Returns:
            List of best experts.
        """
        sorted_pop = sorted(self._population, key=lambda e: e.fitness, reverse=True)
        return sorted_pop[:k]

    def _compute_weight_dim(self) -> int:
        """Compute total dimension of flattened weights."""
        total = 0
        for module_weights in self._weight_template.values():
            for tensor in module_weights.values():
                total += tensor.numel()
        return total

    def _initialize_subspace(self) -> None:
        """Initialize PCA subspace from population."""
        # Flatten all expert weights
        weight_matrix = []
        for expert in self._population[:min(100, len(self._population))]:
            flat = flatten_expert_weights(expert.weights).cpu().numpy()
            weight_matrix.append(flat)

        weight_matrix = np.array(weight_matrix)

        # Compute PCA
        self._subspace_mean = np.mean(weight_matrix, axis=0)
        centered = weight_matrix - self._subspace_mean

        # SVD for PCA
        U, S, Vh = np.linalg.svd(centered, full_matrices=False)

        # Take top components
        k = min(self.config.subspace_dim, Vh.shape[0])
        self._subspace_basis = Vh[:k, :].T  # (weight_dim, subspace_dim)

        logger.info(f"Initialized {k}-dim subspace from {len(weight_matrix)} experts")

    def _initialize_cma(self) -> None:
        """Initialize CMA-ES optimizer."""
        # Starting point: mean of population
        if self._subspace_basis is not None:
            # Work in subspace
            dim = self._subspace_basis.shape[1]
            x0 = np.zeros(dim)
        else:
            # Work in full space
            dim = self._weight_dim
            # Use mean of population
            weight_sum = None
            for expert in self._population[:100]:
                flat = flatten_expert_weights(expert.weights).cpu().numpy()
                if weight_sum is None:
                    weight_sum = flat
                else:
                    weight_sum += flat
            x0 = weight_sum / min(100, len(self._population))

        # CMA-ES options
        opts = {
            'popsize': self.config.popsize or (4 + int(3 * np.log(dim))),
            'bounds': [self.config.weight_bounds[0], self.config.weight_bounds[1]],
            'verbose': -9,  # Suppress output
            'CMA_active': True,  # Use active CMA
        }

        self._cma_optimizer = cma.CMAEvolutionStrategy(x0, self.config.sigma0, opts)
        logger.info(f"Initialized CMA-ES with dim={dim}, popsize={opts['popsize']}")

    def _ask_cma(self, n: int) -> List[np.ndarray]:
        """Ask CMA-ES for new solutions.

        Args:
            n: Number of solutions.

        Returns:
            List of solution vectors.
        """
        solutions = []
        for _ in range(n):
            sol = self._cma_optimizer.ask(1)[0]
            solutions.append(sol)
        return solutions

    def _solution_to_expert(self, solution: np.ndarray) -> LoRAExpert:
        """Convert CMA solution vector to LoRA expert.

        Args:
            solution: Solution vector.

        Returns:
            LoRA expert.
        """
        # Project from subspace if needed
        if self._subspace_basis is not None:
            full_weights = self._subspace_mean + self._subspace_basis @ solution
        else:
            full_weights = solution

        # Convert to tensor
        flat_tensor = torch.tensor(full_weights, dtype=torch.float32)

        # Unflatten to expert structure
        weights = unflatten_expert_weights(flat_tensor, self._weight_template)

        # Create new expert
        from ..models.lora_pool import LoRAConfig
        config = LoRAConfig(
            rank=self._population[0].config.rank,
            alpha=self._population[0].config.alpha,
            target_modules=self._population[0].config.target_modules,
            generation=self.state.generation,
            domain="general",
        )

        import uuid
        expert = LoRAExpert(
            id=str(uuid.uuid4()),
            config=config,
            weights=weights,
            tier="warm",
        )

        return expert

    def _expert_to_solution(self, expert: LoRAExpert) -> np.ndarray:
        """Convert expert to CMA solution vector.

        Args:
            expert: LoRA expert.

        Returns:
            Solution vector.
        """
        flat = flatten_expert_weights(expert.weights).cpu().numpy()

        if self._subspace_basis is not None:
            # Project to subspace
            centered = flat - self._subspace_mean
            solution = self._subspace_basis.T @ centered
        else:
            solution = flat

        return solution

    def _create_genetic_offspring(self, n: int) -> List[LoRAExpert]:
        """Create offspring using genetic operators.

        Args:
            n: Number of offspring.

        Returns:
            List of offspring experts.
        """
        from .operators.crossover import svd_crossover
        from .operators.mutation import gaussian_mutation
        from .operators.selection import tournament_selection

        offspring = []

        for _ in range(n):
            # Tournament selection of parents
            parents = tournament_selection(
                self._population,
                [e.fitness for e in self._population],
                n_select=2,
                tournament_size=self.config.tournament_size,
            )

            if len(parents) >= 2:
                # Crossover
                if np.random.random() < self.config.crossover_rate:
                    child1, child2 = svd_crossover(parents[0], parents[1])
                    child = child1 if np.random.random() < 0.5 else child2
                else:
                    child = parents[0].clone()

                # Mutation
                child = gaussian_mutation(child, self.state.current_mutation_rate)
                child.config.generation = self.state.generation
                child.config.parent_ids = [parents[0].id, parents[1].id]

                offspring.append(child)

        return offspring

    def _update_population(
        self,
        new_experts: List[LoRAExpert],
        fitness_scores: List[float],
    ) -> None:
        """Update population with new experts.

        Args:
            new_experts: New candidate experts.
            fitness_scores: Their fitness scores.
        """
        # Update fitness of new experts
        for expert, fitness in zip(new_experts, fitness_scores):
            expert.fitness = fitness
            expert.eval_count += 1

        # Combine with existing population
        all_experts = self._population + new_experts

        # Sort by fitness
        all_experts.sort(key=lambda e: e.fitness, reverse=True)

        # Keep top population_size
        self._population = all_experts[:self.config.population_size]

        # Update best
        if self._population[0].fitness > self.state.best_fitness:
            self.state.best_fitness = self._population[0].fitness
            self.state.best_expert_id = self._population[0].id

    def _check_restart(self) -> None:
        """Check if CMA-ES needs restart."""
        if self._cma_optimizer is None:
            return

        # Check if optimization has converged/stalled
        if self._cma_optimizer.sigma < self.config.restart_threshold:
            logger.info(f"CMA-ES restart: sigma={self._cma_optimizer.sigma}")
            self._initialize_cma()

    def _group_by_domain(
        self,
        population: List[LoRAExpert],
    ) -> Dict[str, List[LoRAExpert]]:
        """Group experts by domain.

        Args:
            population: Full population.

        Returns:
            Dictionary mapping domain to experts.
        """
        domains = {}
        for expert in population:
            domain = expert.config.domain
            if domain not in domains:
                domains[domain] = []
            domains[domain].append(expert)
        return domains

    def _exploit_expert(self, target: LoRAExpert, source: LoRAExpert) -> None:
        """PBT exploit: copy weights from source to target.

        Args:
            target: Expert to update.
            source: Expert to copy from.
        """
        # Copy weights
        for module_name in target.weights:
            for weight_name in target.weights[module_name]:
                target.weights[module_name][weight_name] = (
                    source.weights[module_name][weight_name].clone()
                )

        # Keep target's domain specialization
        target.config.parent_ids = [source.id]
        target.fitness = 0.0  # Reset fitness

    def _explore_hyperparameters(self, expert: LoRAExpert) -> None:
        """PBT explore: perturb hyperparameters.

        Args:
            expert: Expert to modify.
        """
        # Perturb LoRA alpha
        if np.random.random() < 0.5:
            expert.config.alpha *= np.random.choice([0.8, 1.2])
            expert.config.alpha = np.clip(expert.config.alpha, 0.1, 4.0)

        # Perturb dropout
        if np.random.random() < 0.3:
            expert.config.dropout = np.random.uniform(0.0, 0.3)

        # Add small perturbation to weights
        for module_name in expert.weights:
            for weight_name in expert.weights[module_name]:
                noise = torch.randn_like(expert.weights[module_name][weight_name]) * 0.01
                expert.weights[module_name][weight_name] += noise

    def get_cma_stats(self) -> Dict[str, Any]:
        """Get CMA-ES specific statistics.

        Returns:
            CMA statistics dictionary.
        """
        if self._cma_optimizer is None:
            return {}

        return {
            "sigma": self._cma_optimizer.sigma,
            "iterations": self._cma_optimizer.countiter,
            "evaluations": self._cma_optimizer.countevals,
            "axis_ratio": self._cma_optimizer.D.max() / self._cma_optimizer.D.min()
            if hasattr(self._cma_optimizer, 'D') else 0,
        }
