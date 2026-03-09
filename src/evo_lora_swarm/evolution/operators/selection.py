"""
Selection Operators for LoRA Evolution.

Implements various selection strategies for choosing parents and survivors.
"""

import torch
import numpy as np
from typing import List, Optional, Tuple
from collections import defaultdict

from ...models.lora_pool import LoRAExpert


def tournament_selection(
    population: List[LoRAExpert],
    fitness_scores: List[float],
    n_select: int,
    tournament_size: int = 7,
) -> List[LoRAExpert]:
    """Tournament selection: select winners from random tournaments.

    Args:
        population: Population to select from.
        fitness_scores: Fitness scores for each individual.
        n_select: Number of individuals to select.
        tournament_size: Number of individuals per tournament.

    Returns:
        Selected individuals.
    """
    selected = []
    pop_size = len(population)

    for _ in range(n_select):
        # Random tournament
        indices = np.random.choice(pop_size, size=tournament_size, replace=False)
        tournament_fitness = [fitness_scores[i] for i in indices]

        # Winner is the one with highest fitness
        winner_idx = indices[np.argmax(tournament_fitness)]
        selected.append(population[winner_idx])

    return selected


def elite_selection(
    population: List[LoRAExpert],
    fitness_scores: List[float],
    n_select: int,
) -> List[LoRAExpert]:
    """Elite selection: select the top performers.

    Args:
        population: Population to select from.
        fitness_scores: Fitness scores for each individual.
        n_select: Number of elites to select.

    Returns:
        Top n_select individuals.
    """
    # Sort by fitness (descending)
    sorted_indices = np.argsort(fitness_scores)[::-1]

    return [population[i] for i in sorted_indices[:n_select]]


def niche_selection(
    population: List[LoRAExpert],
    fitness_scores: List[float],
    n_select: int,
    niche_radius: float = 0.1,
) -> List[LoRAExpert]:
    """Niche selection: fitness sharing to maintain diversity.

    Reduces fitness of individuals in crowded regions to encourage
    exploration of different solutions.

    Args:
        population: Population to select from.
        fitness_scores: Original fitness scores.
        n_select: Number of individuals to select.
        niche_radius: Radius for niche sharing.

    Returns:
        Selected individuals.
    """
    # Compute pairwise distances
    distances = _compute_population_distances(population)

    # Compute sharing function
    sharing = np.zeros(len(population))
    for i in range(len(population)):
        for j in range(len(population)):
            if distances[i, j] < niche_radius:
                sharing[i] += 1 - (distances[i, j] / niche_radius)

    # Shared fitness
    shared_fitness = np.array(fitness_scores) / np.maximum(sharing, 1.0)

    # Select based on shared fitness using tournament
    return tournament_selection(
        population,
        shared_fitness.tolist(),
        n_select,
        tournament_size=5,
    )


def roulette_selection(
    population: List[LoRAExpert],
    fitness_scores: List[float],
    n_select: int,
) -> List[LoRAExpert]:
    """Roulette wheel selection: probability proportional to fitness.

    Args:
        population: Population to select from.
        fitness_scores: Fitness scores for each individual.
        n_select: Number of individuals to select.

    Returns:
        Selected individuals.
    """
    # Handle negative fitness values
    min_fitness = min(fitness_scores)
    adjusted_fitness = [f - min_fitness + 1e-6 for f in fitness_scores]

    # Compute selection probabilities
    total_fitness = sum(adjusted_fitness)
    probabilities = [f / total_fitness for f in adjusted_fitness]

    # Select individuals
    indices = np.random.choice(
        len(population),
        size=n_select,
        replace=True,
        p=probabilities,
    )

    return [population[i] for i in indices]


def rank_selection(
    population: List[LoRAExpert],
    fitness_scores: List[float],
    n_select: int,
    selection_pressure: float = 2.0,
) -> List[LoRAExpert]:
    """Rank-based selection: probability based on rank, not raw fitness.

    Reduces selection pressure compared to fitness-proportionate selection.

    Args:
        population: Population to select from.
        fitness_scores: Fitness scores for each individual.
        n_select: Number of individuals to select.
        selection_pressure: Controls rank-probability relationship.

    Returns:
        Selected individuals.
    """
    pop_size = len(population)

    # Rank individuals (0 = worst, n-1 = best)
    ranks = np.argsort(np.argsort(fitness_scores))

    # Linear ranking probabilities
    # P(rank) = (2 - s) / n + 2 * rank * (s - 1) / (n * (n - 1))
    s = selection_pressure
    probabilities = [
        (2 - s) / pop_size + 2 * r * (s - 1) / (pop_size * (pop_size - 1))
        for r in ranks
    ]

    # Normalize
    total = sum(probabilities)
    probabilities = [p / total for p in probabilities]

    # Select individuals
    indices = np.random.choice(
        pop_size,
        size=n_select,
        replace=True,
        p=probabilities,
    )

    return [population[i] for i in indices]


def domain_aware_selection(
    population: List[LoRAExpert],
    fitness_scores: List[float],
    n_select: int,
    domain_weights: Optional[dict] = None,
) -> List[LoRAExpert]:
    """Domain-aware selection: balance selection across domains.

    Ensures diverse selection from different specialist domains.

    Args:
        population: Population to select from.
        fitness_scores: Fitness scores for each individual.
        n_select: Number of individuals to select.
        domain_weights: Desired weight per domain.

    Returns:
        Selected individuals.
    """
    # Group by domain
    domain_groups = defaultdict(list)
    for i, expert in enumerate(population):
        domain = expert.config.domain
        domain_groups[domain].append((i, expert, fitness_scores[i]))

    if domain_weights is None:
        # Equal weight per domain
        domain_weights = {d: 1.0 / len(domain_groups) for d in domain_groups}

    # Normalize weights
    total_weight = sum(domain_weights.values())
    domain_weights = {d: w / total_weight for d, w in domain_weights.items()}

    selected = []

    # Select from each domain proportionally
    for domain, weight in domain_weights.items():
        if domain not in domain_groups:
            continue

        n_from_domain = max(1, int(n_select * weight))
        domain_pop = domain_groups[domain]

        # Tournament within domain
        for _ in range(n_from_domain):
            if len(domain_pop) >= 3:
                tournament = np.random.choice(len(domain_pop), size=3, replace=False)
                winner_idx = max(tournament, key=lambda i: domain_pop[i][2])
                selected.append(domain_pop[winner_idx][1])
            elif domain_pop:
                selected.append(domain_pop[0][1])

    # Fill remaining with general tournament
    while len(selected) < n_select:
        extra = tournament_selection(
            population,
            fitness_scores,
            n_select - len(selected),
            tournament_size=5,
        )
        selected.extend(extra)

    return selected[:n_select]


def novelty_selection(
    population: List[LoRAExpert],
    fitness_scores: List[float],
    n_select: int,
    novelty_weight: float = 0.3,
    archive: Optional[List[LoRAExpert]] = None,
) -> List[LoRAExpert]:
    """Novelty-based selection: reward behavioral uniqueness.

    Combines fitness with novelty score to encourage exploration.

    Args:
        population: Population to select from.
        fitness_scores: Fitness scores.
        n_select: Number to select.
        novelty_weight: Weight for novelty vs fitness.
        archive: Archive of past behaviors for novelty calculation.

    Returns:
        Selected individuals.
    """
    # Compute novelty scores
    novelty_scores = _compute_novelty_scores(population, archive)

    # Combined score
    combined_scores = [
        (1 - novelty_weight) * f + novelty_weight * n
        for f, n in zip(fitness_scores, novelty_scores)
    ]

    return tournament_selection(
        population,
        combined_scores,
        n_select,
        tournament_size=5,
    )


def _compute_population_distances(population: List[LoRAExpert]) -> np.ndarray:
    """Compute pairwise distances between all experts.

    Args:
        population: List of experts.

    Returns:
        Distance matrix.
    """
    n = len(population)
    distances = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            dist = _expert_distance(population[i], population[j])
            distances[i, j] = dist
            distances[j, i] = dist

    return distances


def _expert_distance(expert1: LoRAExpert, expert2: LoRAExpert) -> float:
    """Compute distance between two experts.

    Args:
        expert1: First expert.
        expert2: Second expert.

    Returns:
        Distance value.
    """
    total_dist = 0.0
    count = 0

    for module_name in expert1.weights:
        if module_name not in expert2.weights:
            continue

        # Combined weight matrices
        w1 = expert1.weights[module_name]["B"] @ expert1.weights[module_name]["A"]
        w2 = expert2.weights[module_name]["B"] @ expert2.weights[module_name]["A"]

        # Frobenius distance
        total_dist += torch.norm(w1 - w2, p="fro").item()
        count += 1

    return total_dist / max(count, 1)


def _compute_novelty_scores(
    population: List[LoRAExpert],
    archive: Optional[List[LoRAExpert]] = None,
    k_nearest: int = 15,
) -> List[float]:
    """Compute novelty scores based on distance to k-nearest neighbors.

    Args:
        population: Current population.
        archive: Archive of past individuals.
        k_nearest: Number of nearest neighbors for novelty.

    Returns:
        Novelty scores.
    """
    # Combine population with archive
    all_individuals = list(population)
    if archive:
        all_individuals.extend(archive)

    novelty_scores = []

    for expert in population:
        # Compute distances to all others
        distances = []
        for other in all_individuals:
            if other.id != expert.id:
                dist = _expert_distance(expert, other)
                distances.append(dist)

        # Average distance to k nearest
        distances.sort()
        k = min(k_nearest, len(distances))
        novelty = np.mean(distances[:k]) if distances else 0.0
        novelty_scores.append(novelty)

    # Normalize novelty scores
    max_novelty = max(novelty_scores) if novelty_scores else 1.0
    if max_novelty > 0:
        novelty_scores = [n / max_novelty for n in novelty_scores]

    return novelty_scores
