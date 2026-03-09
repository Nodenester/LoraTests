"""Tests for evolution algorithms and operators."""

import pytest
import torch
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evo_lora_swarm.models.lora_pool import LoRAPool, LoRAExpert, LoRAConfig
from evo_lora_swarm.evolution.base import EvolutionConfig, EvolutionState
from evo_lora_swarm.evolution.operators.crossover import (
    svd_crossover,
    layer_crossover,
    arithmetic_crossover,
)
from evo_lora_swarm.evolution.operators.mutation import (
    gaussian_mutation,
    rank_dropout_mutation,
    scale_mutation,
)
from evo_lora_swarm.evolution.operators.selection import (
    tournament_selection,
    elite_selection,
    roulette_selection,
)


def create_test_expert(hidden_size=64, num_layers=2, fitness=0.5):
    """Helper to create test expert."""
    config = LoRAConfig(rank=1, target_modules=["q_proj"])
    weights = {}
    for layer in range(num_layers):
        module_name = f"layers.{layer}.q_proj"
        weights[module_name] = {
            "A": torch.randn(1, hidden_size) * 0.01,
            "B": torch.zeros(hidden_size, 1),
        }

    import uuid
    return LoRAExpert(
        id=str(uuid.uuid4()),
        config=config,
        weights=weights,
        fitness=fitness,
    )


class TestCrossover:
    def test_svd_crossover(self):
        parent1 = create_test_expert(fitness=0.7)
        parent2 = create_test_expert(fitness=0.5)

        child1, child2 = svd_crossover(parent1, parent2)

        assert child1.id != parent1.id
        assert child2.id != parent2.id
        assert len(child1.weights) == len(parent1.weights)

    def test_layer_crossover(self):
        parent1 = create_test_expert(fitness=0.7)
        parent2 = create_test_expert(fitness=0.5)

        child1, child2 = layer_crossover(parent1, parent2)

        assert child1.id != parent1.id
        assert len(child1.weights) == len(parent1.weights)

    def test_arithmetic_crossover(self):
        parent1 = create_test_expert(fitness=0.7)
        parent2 = create_test_expert(fitness=0.5)

        child1, child2 = arithmetic_crossover(parent1, parent2, alpha=0.5)

        # Check that child weights are interpolation
        for module in child1.weights:
            expected = 0.5 * parent1.weights[module]["A"] + 0.5 * parent2.weights[module]["A"]
            assert torch.allclose(child1.weights[module]["A"], expected, atol=1e-6)


class TestMutation:
    def test_gaussian_mutation(self):
        expert = create_test_expert()
        original_weight = expert.weights["layers.0.q_proj"]["A"].clone()

        mutated = gaussian_mutation(expert, mutation_rate=1.0, noise_std=0.1)

        assert mutated.id != expert.id
        assert not torch.allclose(
            mutated.weights["layers.0.q_proj"]["A"],
            original_weight,
        )

    def test_rank_dropout_mutation(self):
        expert = create_test_expert()
        # Make B non-zero for meaningful test
        expert.weights["layers.0.q_proj"]["B"] = torch.randn(64, 1) * 0.1

        mutated = rank_dropout_mutation(expert, dropout_rate=0.5)
        assert mutated.id != expert.id

    def test_scale_mutation(self):
        expert = create_test_expert()
        original_norm = torch.norm(expert.weights["layers.0.q_proj"]["B"])

        mutated = scale_mutation(expert, scale_range=(0.5, 0.5))

        new_norm = torch.norm(mutated.weights["layers.0.q_proj"]["B"])
        assert abs(new_norm.item() - original_norm.item() * 0.5) < 1e-6


class TestSelection:
    def test_tournament_selection(self):
        population = [create_test_expert(fitness=i/10) for i in range(20)]
        fitness_scores = [e.fitness for e in population]

        selected = tournament_selection(population, fitness_scores, n_select=5, tournament_size=3)

        assert len(selected) == 5
        # Higher fitness individuals should be more likely selected
        avg_selected_fitness = np.mean([e.fitness for e in selected])
        avg_pop_fitness = np.mean(fitness_scores)
        assert avg_selected_fitness >= avg_pop_fitness * 0.8

    def test_elite_selection(self):
        population = [create_test_expert(fitness=i/10) for i in range(20)]
        fitness_scores = [e.fitness for e in population]

        selected = elite_selection(population, fitness_scores, n_select=5)

        assert len(selected) == 5
        # Should be top 5 by fitness
        assert selected[0].fitness == max(fitness_scores)

    def test_roulette_selection(self):
        population = [create_test_expert(fitness=i/10) for i in range(20)]
        fitness_scores = [e.fitness for e in population]

        selected = roulette_selection(population, fitness_scores, n_select=10)

        assert len(selected) == 10


class TestEvolutionConfig:
    def test_default_config(self):
        config = EvolutionConfig()
        assert config.population_size == 10000
        assert config.mutation_rate == 0.3

    def test_to_dict(self):
        config = EvolutionConfig(population_size=5000)
        d = config.to_dict()
        assert d["population_size"] == 5000


class TestEvolutionState:
    def test_default_state(self):
        state = EvolutionState()
        assert state.generation == 0
        assert state.best_fitness == float("-inf")

    def test_fitness_history(self):
        state = EvolutionState()
        state.fitness_history.append(0.5)
        state.fitness_history.append(0.6)
        assert len(state.fitness_history) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
