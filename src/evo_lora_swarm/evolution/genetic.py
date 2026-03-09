"""
Genetic Algorithm Evolution for LoRA Experts.

Pure genetic algorithm implementation with various operators.
"""

import torch
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Callable
from dataclasses import dataclass
import logging

from .base import BaseEvolver, EvolutionConfig, EvolutionState
from ..models.lora_pool import LoRAExpert, LoRAConfig
from .operators.crossover import svd_crossover, layer_crossover, arithmetic_crossover
from .operators.mutation import gaussian_mutation, rank_dropout_mutation, layer_reset_mutation
from .operators.selection import tournament_selection, niche_selection, elite_selection

logger = logging.getLogger(__name__)


@dataclass
class GeneticConfig(EvolutionConfig):
    """Genetic algorithm specific configuration."""

    # Operator selection
    crossover_type: str = "svd"  # "svd", "layer", "arithmetic"
    mutation_type: str = "gaussian"  # "gaussian", "rank_dropout", "layer_reset"
    selection_type: str = "tournament"  # "tournament", "niche", "elite"

    # Multi-objective
    use_nsga2: bool = False  # NSGA-II for multi-objective

    # Speciation
    use_speciation: bool = True
    species_threshold: float = 0.3
    species_target: int = 10

    # Age-based fitness adjustment
    age_significance: float = 1.0  # Younger individuals get slight boost


class GeneticEvolver(BaseEvolver):
    """Genetic algorithm based evolution for LoRA experts.

    Implements standard genetic operations with domain-aware breeding.
    """

    def __init__(self, config: GeneticConfig):
        """Initialize genetic evolver.

        Args:
            config: Genetic algorithm configuration.
        """
        super().__init__(config)
        self.config: GeneticConfig = config

        self._population: List[LoRAExpert] = []
        self._fitness_fn: Optional[Callable] = None

        # Species management
        self._species: List[List[LoRAExpert]] = []
        self._species_representatives: List[LoRAExpert] = []

    def initialize(
        self,
        population: List[LoRAExpert],
        fitness_fn: Callable[[List[LoRAExpert]], List[float]],
    ) -> None:
        """Initialize genetic algorithm with population.

        Args:
            population: Initial LoRA expert population.
            fitness_fn: Fitness evaluation function.
        """
        self._population = population
        self._fitness_fn = fitness_fn

        # Initial speciation if enabled
        if self.config.use_speciation:
            self._speciate()

        logger.info(f"Initialized genetic evolver with {len(population)} individuals")

    def step(self) -> Tuple[List[LoRAExpert], List[float]]:
        """Perform one generation of genetic evolution.

        Returns:
            Updated population and fitness scores.
        """
        # 1. Evaluate current population
        fitness_scores = self._evaluate_batch(self._population)

        # Update expert fitness
        for expert, fitness in zip(self._population, fitness_scores):
            expert.fitness = fitness
            expert.eval_count += 1
            expert.fitness_history.append(fitness)

        # 2. Selection
        num_elite = int(len(self._population) * self.config.elite_ratio)
        num_offspring = len(self._population) - num_elite

        # Elite selection (survive unchanged)
        elites = elite_selection(self._population, fitness_scores, num_elite)

        # Parent selection for breeding
        parents = self._select_parents(num_offspring * 2)

        # 3. Crossover
        offspring = self._crossover_population(parents)

        # 4. Mutation
        offspring = self._mutate_population(offspring)

        # 5. Combine elites and offspring
        new_population = elites + offspring[:num_offspring]

        # 6. Update generation info
        for expert in offspring:
            expert.config.generation = self.state.generation + 1

        self._population = new_population

        # 7. Re-speciate if enabled
        if self.config.use_speciation:
            self._speciate()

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

    def _evaluate_batch(self, experts: List[LoRAExpert]) -> List[float]:
        """Evaluate fitness of a batch of experts.

        Args:
            experts: Experts to evaluate.

        Returns:
            Fitness scores.
        """
        # Process in batches for GPU memory
        all_scores = []
        batch_size = self.config.batch_size

        for i in range(0, len(experts), batch_size):
            batch = experts[i:i + batch_size]
            scores = self._fitness_fn(batch)
            all_scores.extend(scores)

        return all_scores

    def _select_parents(self, n: int) -> List[LoRAExpert]:
        """Select parents for breeding.

        Args:
            n: Number of parents to select.

        Returns:
            Selected parents.
        """
        fitness_scores = [e.fitness for e in self._population]

        if self.config.selection_type == "tournament":
            return tournament_selection(
                self._population,
                fitness_scores,
                n,
                self.config.tournament_size,
            )
        elif self.config.selection_type == "niche":
            return niche_selection(
                self._population,
                fitness_scores,
                n,
                self.config.niche_radius,
            )
        else:
            return tournament_selection(
                self._population,
                fitness_scores,
                n,
                self.config.tournament_size,
            )

    def _crossover_population(self, parents: List[LoRAExpert]) -> List[LoRAExpert]:
        """Perform crossover on selected parents.

        Args:
            parents: List of parent experts.

        Returns:
            List of offspring.
        """
        offspring = []

        # Pair up parents
        for i in range(0, len(parents) - 1, 2):
            parent1 = parents[i]
            parent2 = parents[i + 1]

            if np.random.random() < self.config.crossover_rate:
                # Perform crossover
                if self.config.crossover_type == "svd":
                    child1, child2 = svd_crossover(parent1, parent2)
                elif self.config.crossover_type == "layer":
                    child1, child2 = layer_crossover(parent1, parent2)
                elif self.config.crossover_type == "arithmetic":
                    child1, child2 = arithmetic_crossover(parent1, parent2)
                else:
                    child1, child2 = svd_crossover(parent1, parent2)

                child1.config.parent_ids = [parent1.id, parent2.id]
                child2.config.parent_ids = [parent1.id, parent2.id]
                offspring.extend([child1, child2])
            else:
                # No crossover, clone parents
                offspring.extend([parent1.clone(), parent2.clone()])

        return offspring

    def _mutate_population(self, population: List[LoRAExpert]) -> List[LoRAExpert]:
        """Apply mutation to population.

        Args:
            population: Experts to mutate.

        Returns:
            Mutated population.
        """
        mutated = []

        for expert in population:
            if np.random.random() < self.state.current_mutation_rate:
                if self.config.mutation_type == "gaussian":
                    expert = gaussian_mutation(
                        expert,
                        self.state.current_mutation_rate,
                    )
                elif self.config.mutation_type == "rank_dropout":
                    expert = rank_dropout_mutation(
                        expert,
                        dropout_rate=0.1,
                    )
                elif self.config.mutation_type == "layer_reset":
                    expert = layer_reset_mutation(
                        expert,
                        reset_fraction=0.1,
                    )
                else:
                    expert = gaussian_mutation(
                        expert,
                        self.state.current_mutation_rate,
                    )

            mutated.append(expert)

        return mutated

    def _speciate(self) -> None:
        """Organize population into species based on weight similarity."""
        self._species = []

        # Use existing representatives or pick new ones
        if not self._species_representatives:
            # Random initial representatives
            n_reps = min(self.config.species_target, len(self._population))
            indices = np.random.choice(len(self._population), n_reps, replace=False)
            self._species_representatives = [self._population[i] for i in indices]

        # Assign each individual to nearest species
        for expert in self._population:
            assigned = False

            for i, rep in enumerate(self._species_representatives):
                distance = self._compute_genetic_distance(expert, rep)

                if distance < self.config.species_threshold:
                    if i >= len(self._species):
                        self._species.append([])
                    self._species[i].append(expert)
                    assigned = True
                    break

            # Create new species if too different
            if not assigned:
                self._species.append([expert])
                self._species_representatives.append(expert)

        # Update representatives to best in each species
        new_reps = []
        for species in self._species:
            if species:
                best = max(species, key=lambda e: e.fitness)
                new_reps.append(best)

        self._species_representatives = new_reps

        logger.debug(f"Species: {[len(s) for s in self._species]}")

    def _compute_genetic_distance(
        self,
        expert1: LoRAExpert,
        expert2: LoRAExpert,
    ) -> float:
        """Compute genetic distance between two experts.

        Args:
            expert1: First expert.
            expert2: Second expert.

        Returns:
            Distance value.
        """
        from ..models.weight_utils import compute_weight_distance

        # Average distance across all modules
        total_distance = 0.0
        num_modules = 0

        for module_name in expert1.weights:
            if module_name in expert2.weights:
                dist = compute_weight_distance(
                    expert1.weights[module_name],
                    expert2.weights[module_name],
                    metric="cosine",
                )
                total_distance += dist
                num_modules += 1

        return total_distance / max(num_modules, 1)

    def _exploit_expert(self, target: LoRAExpert, source: LoRAExpert) -> None:
        """PBT exploit: copy weights from source to target.

        Args:
            target: Expert to update.
            source: Expert to copy from.
        """
        for module_name in target.weights:
            for weight_name in target.weights[module_name]:
                target.weights[module_name][weight_name] = (
                    source.weights[module_name][weight_name].clone()
                )

        target.config.parent_ids = [source.id]
        target.fitness = 0.0

    def _explore_hyperparameters(self, expert: LoRAExpert) -> None:
        """PBT explore: perturb hyperparameters.

        Args:
            expert: Expert to modify.
        """
        # Perturb alpha
        if np.random.random() < 0.5:
            expert.config.alpha *= np.random.choice([0.8, 1.2])
            expert.config.alpha = np.clip(expert.config.alpha, 0.1, 4.0)

        # Perturb dropout
        if np.random.random() < 0.3:
            expert.config.dropout = np.random.uniform(0.0, 0.3)

    def get_species_stats(self) -> Dict[str, Any]:
        """Get speciation statistics.

        Returns:
            Species statistics dictionary.
        """
        if not self._species:
            return {}

        species_sizes = [len(s) for s in self._species]
        species_fitness = [
            np.mean([e.fitness for e in s]) if s else 0.0
            for s in self._species
        ]

        return {
            "num_species": len(self._species),
            "species_sizes": species_sizes,
            "species_mean_fitness": species_fitness,
            "largest_species": max(species_sizes) if species_sizes else 0,
            "smallest_species": min(species_sizes) if species_sizes else 0,
        }
