"""
Mutation Operators for LoRA Evolution.

Implements various mutation strategies for perturbing LoRA experts.
"""

import torch
import numpy as np
from typing import Optional
import uuid

from ...models.lora_pool import LoRAExpert, LoRAConfig
from ...models.weight_utils import (
    svd_decompose_lora,
    svd_reconstruct_lora,
    orthogonalize_lora,
)


def gaussian_mutation(
    expert: LoRAExpert,
    mutation_rate: float,
    noise_std: Optional[float] = None,
    adaptive: bool = True,
) -> LoRAExpert:
    """Gaussian mutation: add Gaussian noise to weights.

    Args:
        expert: Expert to mutate.
        mutation_rate: Controls mutation strength.
        noise_std: Standard deviation of noise (adaptive if None).
        adaptive: Scale noise by weight magnitude if True.

    Returns:
        Mutated expert (new object).
    """
    mutated = expert.clone()

    for module_name in mutated.weights:
        for key in ["A", "B"]:
            tensor = mutated.weights[module_name][key]

            # Only mutate with probability
            if np.random.random() > mutation_rate:
                continue

            # Compute noise scale
            if noise_std is None:
                if adaptive:
                    # Scale by weight magnitude
                    std = tensor.std().item() * 0.1 * mutation_rate
                else:
                    std = 0.01 * mutation_rate
            else:
                std = noise_std

            # Add Gaussian noise
            noise = torch.randn_like(tensor) * std
            mutated.weights[module_name][key] = tensor + noise

    return mutated


def rank_dropout_mutation(
    expert: LoRAExpert,
    dropout_rate: float = 0.1,
) -> LoRAExpert:
    """Rank dropout mutation: zero out random singular values.

    Decomposes weights via SVD and randomly drops singular values,
    then reconstructs the weights.

    Args:
        expert: Expert to mutate.
        dropout_rate: Fraction of singular values to drop.

    Returns:
        Mutated expert.
    """
    mutated = expert.clone()

    for module_name in mutated.weights:
        # Decompose
        U, S, Vh = svd_decompose_lora(mutated.weights[module_name])

        # Dropout singular values
        mask = torch.rand_like(S) > dropout_rate
        S_dropped = S * mask

        # Reconstruct
        mutated.weights[module_name] = svd_reconstruct_lora(
            U, S_dropped, Vh, expert.config.rank
        )

    return mutated


def layer_reset_mutation(
    expert: LoRAExpert,
    reset_fraction: float = 0.1,
    init_scale: float = 0.01,
) -> LoRAExpert:
    """Layer reset mutation: reinitialize random layers.

    Completely resets a fraction of layers to fresh random values.

    Args:
        expert: Expert to mutate.
        reset_fraction: Fraction of layers to reset.
        init_scale: Scale for reinitialized weights.

    Returns:
        Mutated expert.
    """
    mutated = expert.clone()

    # Collect layer indices
    layer_modules = {}
    for module_name in mutated.weights:
        if "layers." in module_name:
            try:
                idx = int(module_name.split(".")[1])
                if idx not in layer_modules:
                    layer_modules[idx] = []
                layer_modules[idx].append(module_name)
            except (ValueError, IndexError):
                pass

    if not layer_modules:
        return mutated

    # Select layers to reset
    num_reset = max(1, int(len(layer_modules) * reset_fraction))
    reset_indices = np.random.choice(
        list(layer_modules.keys()),
        size=num_reset,
        replace=False,
    )

    # Reset selected layers
    for idx in reset_indices:
        for module_name in layer_modules[idx]:
            weights = mutated.weights[module_name]

            # Reinitialize A with Kaiming
            torch.nn.init.kaiming_uniform_(weights["A"], a=np.sqrt(5))
            weights["A"] *= init_scale

            # Reinitialize B to zero
            weights["B"].zero_()

    return mutated


def structure_mutation(
    expert: LoRAExpert,
    mutate_alpha_prob: float = 0.3,
    mutate_dropout_prob: float = 0.2,
) -> LoRAExpert:
    """Structure mutation: modify LoRA hyperparameters.

    Perturbs the structural parameters like alpha and dropout
    rather than the weights themselves.

    Args:
        expert: Expert to mutate.
        mutate_alpha_prob: Probability of mutating alpha.
        mutate_dropout_prob: Probability of mutating dropout.

    Returns:
        Mutated expert.
    """
    mutated = expert.clone()

    # Mutate alpha
    if np.random.random() < mutate_alpha_prob:
        # Multiplicative perturbation
        factor = np.exp(np.random.normal(0, 0.2))
        mutated.config.alpha *= factor
        mutated.config.alpha = np.clip(mutated.config.alpha, 0.1, 8.0)

    # Mutate dropout
    if np.random.random() < mutate_dropout_prob:
        # Additive perturbation
        mutated.config.dropout += np.random.normal(0, 0.05)
        mutated.config.dropout = np.clip(mutated.config.dropout, 0.0, 0.5)

    return mutated


def orthogonal_mutation(
    expert: LoRAExpert,
    rotation_angle: Optional[float] = None,
) -> LoRAExpert:
    """Orthogonal mutation: apply random rotation to weight subspaces.

    Preserves the norm of weights while changing their direction
    through orthogonal transformation.

    Args:
        expert: Expert to mutate.
        rotation_angle: Max rotation angle in radians (random if None).

    Returns:
        Mutated expert.
    """
    mutated = expert.clone()

    if rotation_angle is None:
        rotation_angle = np.random.uniform(0.01, 0.1) * np.pi

    for module_name in mutated.weights:
        A = mutated.weights[module_name]["A"]
        rank, in_dim = A.shape

        # Generate random rotation matrix for rows of A
        if rank > 1:
            # Givens rotation between random pair of rows
            i, j = np.random.choice(rank, size=2, replace=False)
            theta = np.random.uniform(-rotation_angle, rotation_angle)

            cos_t, sin_t = np.cos(theta), np.sin(theta)
            A_new = A.clone()
            A_new[i] = cos_t * A[i] - sin_t * A[j]
            A_new[j] = sin_t * A[i] + cos_t * A[j]
            mutated.weights[module_name]["A"] = A_new

    return mutated


def scale_mutation(
    expert: LoRAExpert,
    scale_range: tuple = (0.8, 1.2),
    per_module: bool = True,
) -> LoRAExpert:
    """Scale mutation: multiply weights by random scale factors.

    Args:
        expert: Expert to mutate.
        scale_range: Range for scale factors.
        per_module: Different scale per module if True.

    Returns:
        Mutated expert.
    """
    mutated = expert.clone()

    if per_module:
        for module_name in mutated.weights:
            scale = np.random.uniform(*scale_range)
            # Only scale B to preserve gradient flow characteristics
            mutated.weights[module_name]["B"] *= scale
    else:
        scale = np.random.uniform(*scale_range)
        for module_name in mutated.weights:
            mutated.weights[module_name]["B"] *= scale

    return mutated


def sparse_mutation(
    expert: LoRAExpert,
    sparsity: float = 0.1,
    magnitude_threshold: bool = True,
) -> LoRAExpert:
    """Sparse mutation: zero out small magnitude weights.

    Creates sparser LoRA weights by removing near-zero values.

    Args:
        expert: Expert to mutate.
        sparsity: Target sparsity level.
        magnitude_threshold: Use magnitude-based selection if True.

    Returns:
        Mutated expert.
    """
    mutated = expert.clone()

    for module_name in mutated.weights:
        for key in ["A", "B"]:
            tensor = mutated.weights[module_name][key]

            if magnitude_threshold:
                # Zero out smallest magnitude values
                flat = tensor.abs().flatten()
                threshold = torch.quantile(flat, sparsity)
                mask = tensor.abs() > threshold
                mutated.weights[module_name][key] = tensor * mask
            else:
                # Random sparsification
                mask = torch.rand_like(tensor) > sparsity
                mutated.weights[module_name][key] = tensor * mask

    return mutated


def interpolation_mutation(
    expert: LoRAExpert,
    reference: LoRAExpert,
    step_size: float = 0.1,
) -> LoRAExpert:
    """Interpolation mutation: move toward a reference expert.

    Useful for exploitation - moving toward known good solutions.

    Args:
        expert: Expert to mutate.
        reference: Reference expert to interpolate toward.
        step_size: How far to move toward reference.

    Returns:
        Mutated expert.
    """
    mutated = expert.clone()

    for module_name in mutated.weights:
        if module_name not in reference.weights:
            continue

        for key in ["A", "B"]:
            current = expert.weights[module_name][key]
            target = reference.weights[module_name][key]

            # Linear interpolation
            mutated.weights[module_name][key] = (
                (1 - step_size) * current + step_size * target
            )

    return mutated


def combined_mutation(
    expert: LoRAExpert,
    mutation_rate: float,
    gaussian_weight: float = 0.6,
    structure_weight: float = 0.2,
    scale_weight: float = 0.2,
) -> LoRAExpert:
    """Combined mutation: apply multiple mutation types.

    Combines several mutation strategies based on weights.

    Args:
        expert: Expert to mutate.
        mutation_rate: Overall mutation rate.
        gaussian_weight: Weight for Gaussian mutation.
        structure_weight: Weight for structure mutation.
        scale_weight: Weight for scale mutation.

    Returns:
        Mutated expert.
    """
    mutated = expert

    # Normalize weights
    total = gaussian_weight + structure_weight + scale_weight
    gaussian_weight /= total
    structure_weight /= total
    scale_weight /= total

    # Apply mutations based on random selection
    rand = np.random.random()

    if rand < gaussian_weight:
        mutated = gaussian_mutation(mutated, mutation_rate)
    elif rand < gaussian_weight + structure_weight:
        mutated = structure_mutation(mutated)
    else:
        mutated = scale_mutation(mutated)

    return mutated
