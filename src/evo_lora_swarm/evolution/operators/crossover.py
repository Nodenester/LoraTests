"""
Crossover Operators for LoRA Evolution.

Implements various crossover strategies for combining parent LoRA experts.
"""

import torch
import numpy as np
from typing import Tuple, Optional
import uuid

from ...models.lora_pool import LoRAExpert, LoRAConfig
from ...models.weight_utils import svd_decompose_lora, svd_reconstruct_lora


def svd_crossover(
    parent1: LoRAExpert,
    parent2: LoRAExpert,
    alpha: Optional[float] = None,
) -> Tuple[LoRAExpert, LoRAExpert]:
    """SVD-based crossover: mix singular values and vectors.

    Decomposes both parents using SVD, then creates children by
    mixing the singular values and vectors.

    Args:
        parent1: First parent expert.
        parent2: Second parent expert.
        alpha: Mixing coefficient (random if None).

    Returns:
        Tuple of two child experts.
    """
    if alpha is None:
        alpha = np.random.uniform(0.3, 0.7)

    child1_weights = {}
    child2_weights = {}

    for module_name in parent1.weights:
        if module_name not in parent2.weights:
            child1_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
            child2_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
            continue

        # Get weights from both parents
        w1 = parent1.weights[module_name]
        w2 = parent2.weights[module_name]

        # SVD decomposition
        U1, S1, Vh1 = svd_decompose_lora(w1)
        U2, S2, Vh2 = svd_decompose_lora(w2)

        # Mix singular values
        S_child1 = alpha * S1 + (1 - alpha) * S2
        S_child2 = (1 - alpha) * S1 + alpha * S2

        # Randomly select U and V from parents
        if np.random.random() < 0.5:
            U_child1, Vh_child1 = U1, Vh1
            U_child2, Vh_child2 = U2, Vh2
        else:
            U_child1, Vh_child1 = U2, Vh2
            U_child2, Vh_child2 = U1, Vh1

        # Reconstruct LoRA weights
        rank = parent1.config.rank
        child1_weights[module_name] = svd_reconstruct_lora(U_child1, S_child1, Vh_child1, rank)
        child2_weights[module_name] = svd_reconstruct_lora(U_child2, S_child2, Vh_child2, rank)

    # Create child experts
    child1 = _create_child_expert(parent1, parent2, child1_weights)
    child2 = _create_child_expert(parent1, parent2, child2_weights)

    return child1, child2


def layer_crossover(
    parent1: LoRAExpert,
    parent2: LoRAExpert,
    crossover_point: Optional[int] = None,
) -> Tuple[LoRAExpert, LoRAExpert]:
    """Layer-wise crossover: swap entire layers between parents.

    Selects a crossover point and exchanges layers between parents.

    Args:
        parent1: First parent expert.
        parent2: Second parent expert.
        crossover_point: Layer index for crossover (random if None).

    Returns:
        Tuple of two child experts.
    """
    # Get all layer indices
    layer_indices = set()
    for module_name in parent1.weights:
        if "layers." in module_name:
            try:
                idx = int(module_name.split(".")[1])
                layer_indices.add(idx)
            except (ValueError, IndexError):
                pass

    layer_indices = sorted(layer_indices)

    if not layer_indices:
        # No layers found, fall back to arithmetic crossover
        return arithmetic_crossover(parent1, parent2)

    # Select crossover point
    if crossover_point is None:
        crossover_point = np.random.choice(layer_indices)

    child1_weights = {}
    child2_weights = {}

    for module_name in parent1.weights:
        if module_name not in parent2.weights:
            child1_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
            child2_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
            continue

        # Determine layer index
        layer_idx = -1
        if "layers." in module_name:
            try:
                layer_idx = int(module_name.split(".")[1])
            except (ValueError, IndexError):
                pass

        # Assign to children based on crossover point
        if layer_idx < crossover_point:
            child1_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
            child2_weights[module_name] = {
                k: v.clone() for k, v in parent2.weights[module_name].items()
            }
        else:
            child1_weights[module_name] = {
                k: v.clone() for k, v in parent2.weights[module_name].items()
            }
            child2_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }

    # Create child experts
    child1 = _create_child_expert(parent1, parent2, child1_weights)
    child2 = _create_child_expert(parent1, parent2, child2_weights)

    return child1, child2


def arithmetic_crossover(
    parent1: LoRAExpert,
    parent2: LoRAExpert,
    alpha: Optional[float] = None,
) -> Tuple[LoRAExpert, LoRAExpert]:
    """Arithmetic crossover: weighted average of parent weights.

    Creates children as linear combinations of parent weights.

    Args:
        parent1: First parent expert.
        parent2: Second parent expert.
        alpha: Mixing coefficient (random if None).

    Returns:
        Tuple of two child experts.
    """
    if alpha is None:
        alpha = np.random.uniform(0.3, 0.7)

    child1_weights = {}
    child2_weights = {}

    for module_name in parent1.weights:
        if module_name not in parent2.weights:
            child1_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
            child2_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
            continue

        w1 = parent1.weights[module_name]
        w2 = parent2.weights[module_name]

        child1_weights[module_name] = {
            "A": alpha * w1["A"] + (1 - alpha) * w2["A"],
            "B": alpha * w1["B"] + (1 - alpha) * w2["B"],
        }
        child2_weights[module_name] = {
            "A": (1 - alpha) * w1["A"] + alpha * w2["A"],
            "B": (1 - alpha) * w1["B"] + alpha * w2["B"],
        }

    # Create child experts
    child1 = _create_child_expert(parent1, parent2, child1_weights)
    child2 = _create_child_expert(parent1, parent2, child2_weights)

    return child1, child2


def uniform_crossover(
    parent1: LoRAExpert,
    parent2: LoRAExpert,
    swap_prob: float = 0.5,
) -> Tuple[LoRAExpert, LoRAExpert]:
    """Uniform crossover: randomly swap modules between parents.

    Each module is independently selected from either parent.

    Args:
        parent1: First parent expert.
        parent2: Second parent expert.
        swap_prob: Probability of taking from parent2.

    Returns:
        Tuple of two child experts.
    """
    child1_weights = {}
    child2_weights = {}

    for module_name in parent1.weights:
        if module_name not in parent2.weights:
            child1_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
            child2_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
            continue

        # Randomly choose which parent contributes to each child
        if np.random.random() < swap_prob:
            child1_weights[module_name] = {
                k: v.clone() for k, v in parent2.weights[module_name].items()
            }
            child2_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
        else:
            child1_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
            child2_weights[module_name] = {
                k: v.clone() for k, v in parent2.weights[module_name].items()
            }

    # Create child experts
    child1 = _create_child_expert(parent1, parent2, child1_weights)
    child2 = _create_child_expert(parent1, parent2, child2_weights)

    return child1, child2


def blx_alpha_crossover(
    parent1: LoRAExpert,
    parent2: LoRAExpert,
    alpha: float = 0.5,
) -> Tuple[LoRAExpert, LoRAExpert]:
    """BLX-alpha crossover: sample from extended range between parents.

    For each weight, samples from [min - alpha*d, max + alpha*d]
    where d is the distance between parent values.

    Args:
        parent1: First parent expert.
        parent2: Second parent expert.
        alpha: Extension factor.

    Returns:
        Tuple of two child experts.
    """
    child1_weights = {}
    child2_weights = {}

    for module_name in parent1.weights:
        if module_name not in parent2.weights:
            child1_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
            child2_weights[module_name] = {
                k: v.clone() for k, v in parent1.weights[module_name].items()
            }
            continue

        w1 = parent1.weights[module_name]
        w2 = parent2.weights[module_name]

        child1_weights[module_name] = {}
        child2_weights[module_name] = {}

        for key in ["A", "B"]:
            # Compute min, max, and range
            min_val = torch.minimum(w1[key], w2[key])
            max_val = torch.maximum(w1[key], w2[key])
            d = max_val - min_val

            # Extended range
            low = min_val - alpha * d
            high = max_val + alpha * d

            # Sample uniformly from extended range
            child1_weights[module_name][key] = torch.rand_like(w1[key]) * (high - low) + low
            child2_weights[module_name][key] = torch.rand_like(w1[key]) * (high - low) + low

    # Create child experts
    child1 = _create_child_expert(parent1, parent2, child1_weights)
    child2 = _create_child_expert(parent1, parent2, child2_weights)

    return child1, child2


def _create_child_expert(
    parent1: LoRAExpert,
    parent2: LoRAExpert,
    weights: dict,
) -> LoRAExpert:
    """Helper to create a child expert from parents and new weights.

    Args:
        parent1: First parent.
        parent2: Second parent.
        weights: Child weights.

    Returns:
        New child expert.
    """
    # Inherit config from first parent with some mixing
    config = LoRAConfig(
        rank=parent1.config.rank,
        alpha=(parent1.config.alpha + parent2.config.alpha) / 2,
        dropout=(parent1.config.dropout + parent2.config.dropout) / 2,
        target_modules=parent1.config.target_modules.copy(),
        generation=max(parent1.config.generation, parent2.config.generation) + 1,
        parent_ids=[parent1.id, parent2.id],
        # Inherit domain from more fit parent
        domain=parent1.config.domain if parent1.fitness >= parent2.fitness else parent2.config.domain,
    )

    return LoRAExpert(
        id=str(uuid.uuid4()),
        config=config,
        weights=weights,
        fitness=0.0,
        tier="warm",
    )
