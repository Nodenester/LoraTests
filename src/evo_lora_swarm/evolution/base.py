"""
Base Evolution Algorithm Interface.

Provides abstract base class for all evolution strategies.
"""

import torch
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Callable
import numpy as np
import logging

logger = logging.getLogger(__name__)


@dataclass
class EvolutionConfig:
    """Configuration for evolution algorithms."""

    # Population
    population_size: int = 10000
    batch_size: int = 48  # Experts per GPU batch

    # Evolution parameters
    num_generations: int = 5000
    elite_ratio: float = 0.1  # Top 10% survive unchanged
    mutation_rate: float = 0.3
    crossover_rate: float = 0.5

    # Selection
    tournament_size: int = 7
    niche_radius: float = 0.1  # For niching/speciation

    # Adaptive parameters
    adaptive_mutation: bool = True
    mutation_decay: float = 0.995  # Per generation
    min_mutation_rate: float = 0.01

    # PBT (Population Based Training)
    pbt_enabled: bool = True
    pbt_interval: int = 25  # Generations between exploit/explore
    pbt_exploit_fraction: float = 0.2  # Bottom 20% exploit top 20%

    # Domain specialization
    domain_isolation: float = 0.3  # Fraction of cross-domain breeding

    # Diversity maintenance
    novelty_weight: float = 0.05
    behavior_archive_size: int = 1000

    def to_dict(self) -> Dict[str, Any]:
        return {
            "population_size": self.population_size,
            "batch_size": self.batch_size,
            "num_generations": self.num_generations,
            "elite_ratio": self.elite_ratio,
            "mutation_rate": self.mutation_rate,
            "crossover_rate": self.crossover_rate,
            "tournament_size": self.tournament_size,
            "niche_radius": self.niche_radius,
            "adaptive_mutation": self.adaptive_mutation,
            "mutation_decay": self.mutation_decay,
            "min_mutation_rate": self.min_mutation_rate,
            "pbt_enabled": self.pbt_enabled,
            "pbt_interval": self.pbt_interval,
            "pbt_exploit_fraction": self.pbt_exploit_fraction,
            "domain_isolation": self.domain_isolation,
            "novelty_weight": self.novelty_weight,
            "behavior_archive_size": self.behavior_archive_size,
        }


@dataclass
class EvolutionState:
    """State tracking for evolution process."""

    generation: int = 0
    best_fitness: float = float("-inf")
    mean_fitness: float = 0.0
    fitness_history: List[float] = field(default_factory=list)
    best_expert_id: Optional[str] = None

    # Adaptive parameters
    current_mutation_rate: float = 0.3
    current_crossover_rate: float = 0.5

    # Diversity metrics
    population_diversity: float = 0.0
    behavior_archive: List[np.ndarray] = field(default_factory=list)

    # Performance tracking
    evaluations_total: int = 0
    evaluations_per_second: float = 0.0


class BaseEvolver(ABC):
    """Abstract base class for evolution algorithms.

    Defines the interface for evolutionary optimization of LoRA experts.
    """

    def __init__(self, config: EvolutionConfig):
        """Initialize the evolver.

        Args:
            config: Evolution configuration.
        """
        self.config = config
        self.state = EvolutionState(
            current_mutation_rate=config.mutation_rate,
            current_crossover_rate=config.crossover_rate,
        )
        self._callbacks: List[Callable] = []

    @abstractmethod
    def initialize(
        self,
        population: List[Any],
        fitness_fn: Callable[[List[Any]], List[float]],
    ) -> None:
        """Initialize the evolution algorithm with a population.

        Args:
            population: Initial population of experts.
            fitness_fn: Function to evaluate fitness of experts.
        """
        pass

    @abstractmethod
    def step(self) -> Tuple[List[Any], List[float]]:
        """Perform one generation of evolution.

        Returns:
            Tuple of (new_population, fitness_scores).
        """
        pass

    @abstractmethod
    def get_best(self, k: int = 1) -> List[Any]:
        """Get the k best individuals.

        Args:
            k: Number of top individuals to return.

        Returns:
            List of best individuals.
        """
        pass

    def run(
        self,
        population: List[Any],
        fitness_fn: Callable[[List[Any]], List[float]],
        num_generations: Optional[int] = None,
    ) -> Tuple[List[Any], EvolutionState]:
        """Run the full evolution process.

        Args:
            population: Initial population.
            fitness_fn: Fitness evaluation function.
            num_generations: Number of generations (uses config if not specified).

        Returns:
            Tuple of (final_population, evolution_state).
        """
        num_generations = num_generations or self.config.num_generations

        self.initialize(population, fitness_fn)

        for gen in range(num_generations):
            # Perform one generation
            population, fitness_scores = self.step()

            # Update state
            self._update_state(fitness_scores)

            # Callbacks
            for callback in self._callbacks:
                callback(self.state, population, fitness_scores)

            # Logging
            if gen % 10 == 0:
                logger.info(
                    f"Gen {gen}: best={self.state.best_fitness:.4f}, "
                    f"mean={self.state.mean_fitness:.4f}, "
                    f"mut_rate={self.state.current_mutation_rate:.4f}"
                )

            # Adaptive mutation decay
            if self.config.adaptive_mutation:
                self._adapt_mutation_rate()

            # PBT exploit/explore
            if self.config.pbt_enabled and gen % self.config.pbt_interval == 0:
                self._pbt_exploit_explore(population, fitness_scores)

        return population, self.state

    def add_callback(self, callback: Callable) -> None:
        """Add a callback to be called after each generation.

        Args:
            callback: Function taking (state, population, fitness_scores).
        """
        self._callbacks.append(callback)

    def _update_state(self, fitness_scores: List[float]) -> None:
        """Update evolution state after a generation.

        Args:
            fitness_scores: Fitness scores from current generation.
        """
        self.state.generation += 1

        if fitness_scores:
            max_fitness = max(fitness_scores)
            mean_fitness = np.mean(fitness_scores)

            if max_fitness > self.state.best_fitness:
                self.state.best_fitness = max_fitness

            self.state.mean_fitness = mean_fitness
            self.state.fitness_history.append(mean_fitness)
            self.state.evaluations_total += len(fitness_scores)

    def _adapt_mutation_rate(self) -> None:
        """Adapt mutation rate based on progress."""
        self.state.current_mutation_rate *= self.config.mutation_decay
        self.state.current_mutation_rate = max(
            self.state.current_mutation_rate,
            self.config.min_mutation_rate,
        )

    def _pbt_exploit_explore(
        self,
        population: List[Any],
        fitness_scores: List[float],
    ) -> None:
        """Perform PBT exploit/explore step.

        Bottom performers copy weights from top performers
        and explore hyperparameters.

        Args:
            population: Current population.
            fitness_scores: Current fitness scores.
        """
        if not fitness_scores:
            return

        n = len(fitness_scores)
        sorted_indices = np.argsort(fitness_scores)

        # Bottom fraction exploits top fraction
        num_exploit = int(n * self.config.pbt_exploit_fraction)

        bottom_indices = sorted_indices[:num_exploit]
        top_indices = sorted_indices[-num_exploit:]

        for bottom_idx, top_idx in zip(bottom_indices, np.random.permutation(top_indices)):
            self._exploit_expert(population[bottom_idx], population[top_idx])
            self._explore_hyperparameters(population[bottom_idx])

    def _exploit_expert(self, target: Any, source: Any) -> None:
        """Copy weights from source to target expert.

        Args:
            target: Expert to update.
            source: Expert to copy from.
        """
        # Override in subclass with expert-specific logic
        pass

    def _explore_hyperparameters(self, expert: Any) -> None:
        """Perturb hyperparameters of an expert.

        Args:
            expert: Expert to modify.
        """
        # Override in subclass with expert-specific logic
        pass

    def get_state(self) -> Dict[str, Any]:
        """Get current evolution state as dictionary.

        Returns:
            State dictionary.
        """
        return {
            "generation": self.state.generation,
            "best_fitness": self.state.best_fitness,
            "mean_fitness": self.state.mean_fitness,
            "fitness_history": self.state.fitness_history,
            "current_mutation_rate": self.state.current_mutation_rate,
            "evaluations_total": self.state.evaluations_total,
        }

    def load_state(self, state_dict: Dict[str, Any]) -> None:
        """Load evolution state from dictionary.

        Args:
            state_dict: State dictionary.
        """
        self.state.generation = state_dict.get("generation", 0)
        self.state.best_fitness = state_dict.get("best_fitness", float("-inf"))
        self.state.mean_fitness = state_dict.get("mean_fitness", 0.0)
        self.state.fitness_history = state_dict.get("fitness_history", [])
        self.state.current_mutation_rate = state_dict.get(
            "current_mutation_rate", self.config.mutation_rate
        )
        self.state.evaluations_total = state_dict.get("evaluations_total", 0)


class SelectionStrategy(ABC):
    """Abstract base class for selection strategies."""

    @abstractmethod
    def select(
        self,
        population: List[Any],
        fitness_scores: List[float],
        n_select: int,
    ) -> List[Any]:
        """Select individuals from population.

        Args:
            population: Population to select from.
            fitness_scores: Fitness scores.
            n_select: Number to select.

        Returns:
            Selected individuals.
        """
        pass


class CrossoverStrategy(ABC):
    """Abstract base class for crossover strategies."""

    @abstractmethod
    def crossover(
        self,
        parent1: Any,
        parent2: Any,
    ) -> Tuple[Any, Any]:
        """Perform crossover between two parents.

        Args:
            parent1: First parent.
            parent2: Second parent.

        Returns:
            Tuple of two offspring.
        """
        pass


class MutationStrategy(ABC):
    """Abstract base class for mutation strategies."""

    @abstractmethod
    def mutate(
        self,
        individual: Any,
        mutation_rate: float,
    ) -> Any:
        """Mutate an individual.

        Args:
            individual: Individual to mutate.
            mutation_rate: Probability/strength of mutation.

        Returns:
            Mutated individual.
        """
        pass
