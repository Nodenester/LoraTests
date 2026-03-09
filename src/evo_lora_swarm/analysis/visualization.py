"""Visualization Tools."""

from typing import List, Dict, Any, Optional
import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def plot_fitness_history(
    history: List[float],
    title: str = "Fitness History",
    save_path: Optional[str] = None,
) -> None:
    """Plot fitness over generations."""
    if not HAS_MATPLOTLIB:
        print("matplotlib not installed")
        return

    plt.figure(figsize=(10, 6))
    plt.plot(history, label="Fitness")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.title(title)
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_population_diversity(
    diversity_history: List[float],
    fitness_history: List[float],
    save_path: Optional[str] = None,
) -> None:
    """Plot diversity vs fitness."""
    if not HAS_MATPLOTLIB:
        return

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Fitness", color="tab:blue")
    ax1.plot(fitness_history, color="tab:blue", label="Fitness")

    ax2 = ax1.twinx()
    ax2.set_ylabel("Diversity", color="tab:orange")
    ax2.plot(diversity_history, color="tab:orange", label="Diversity")

    plt.title("Fitness vs Diversity")

    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_expert_heatmap(
    usage_matrix: np.ndarray,
    title: str = "Expert Co-selection",
    save_path: Optional[str] = None,
) -> None:
    """Plot expert co-selection heatmap."""
    if not HAS_MATPLOTLIB:
        return

    plt.figure(figsize=(10, 8))
    plt.imshow(usage_matrix, cmap="hot", interpolation="nearest")
    plt.colorbar()
    plt.title(title)
    plt.xlabel("Expert Index")
    plt.ylabel("Expert Index")

    if save_path:
        plt.savefig(save_path)
    plt.show()


def plot_domain_distribution(
    distribution: Dict[str, int],
    save_path: Optional[str] = None,
) -> None:
    """Plot expert distribution across domains."""
    if not HAS_MATPLOTLIB:
        return

    domains = list(distribution.keys())
    counts = list(distribution.values())

    plt.figure(figsize=(10, 6))
    plt.bar(domains, counts)
    plt.xlabel("Domain")
    plt.ylabel("Number of Experts")
    plt.title("Expert Distribution by Domain")
    plt.xticks(rotation=45)

    if save_path:
        plt.savefig(save_path)
    plt.show()
