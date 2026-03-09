"""
LoRA Weight Manipulation Utilities.

Provides functions for:
- Creating and cloning LoRA weights
- SVD decomposition and reconstruction
- Weight merging and interpolation
- Norm calculations
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple, List, Optional, Union
import logging

logger = logging.getLogger(__name__)


def create_lora_weights(
    in_dim: int,
    out_dim: int,
    rank: int,
    init_method: str = "kaiming",
    init_scale: float = 0.01,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    """Create LoRA A and B matrices.

    LoRA factorizes the weight update as: ΔW = B @ A
    where A: (rank, in_dim), B: (out_dim, rank)

    Args:
        in_dim: Input dimension.
        out_dim: Output dimension.
        rank: LoRA rank.
        init_method: Initialization method.
        init_scale: Scale factor for initialization.
        device: Target device.
        dtype: Data type.

    Returns:
        Dictionary with "A" and "B" tensors.
    """
    # Initialize A matrix
    A = torch.empty(rank, in_dim, device=device, dtype=dtype)

    if init_method == "kaiming":
        nn.init.kaiming_uniform_(A, a=np.sqrt(5))
        A *= init_scale
    elif init_method == "xavier":
        nn.init.xavier_uniform_(A)
        A *= init_scale
    elif init_method == "gaussian":
        nn.init.normal_(A, mean=0.0, std=init_scale)
    elif init_method == "orthogonal":
        if rank <= min(in_dim, out_dim):
            nn.init.orthogonal_(A)
            A *= init_scale
        else:
            nn.init.kaiming_uniform_(A, a=np.sqrt(5))
            A *= init_scale
    else:
        nn.init.kaiming_uniform_(A, a=np.sqrt(5))
        A *= init_scale

    # Initialize B matrix to zero for stable training start
    B = torch.zeros(out_dim, rank, device=device, dtype=dtype)

    return {"A": A, "B": B}


def clone_lora_weights(
    weights: Dict[str, torch.Tensor],
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """Create a deep copy of LoRA weights.

    Args:
        weights: Original weights dictionary.
        device: Target device. Keeps original if not specified.

    Returns:
        Cloned weights dictionary.
    """
    cloned = {}
    for key, tensor in weights.items():
        cloned[key] = tensor.clone()
        if device is not None:
            cloned[key] = cloned[key].to(device)
    return cloned


def merge_lora_weights(
    weights_list: List[Dict[str, torch.Tensor]],
    coefficients: Optional[List[float]] = None,
) -> Dict[str, torch.Tensor]:
    """Merge multiple LoRA weights with coefficients.

    Args:
        weights_list: List of weight dictionaries.
        coefficients: Mixing coefficients (normalized to sum to 1).

    Returns:
        Merged weights dictionary.
    """
    if not weights_list:
        raise ValueError("weights_list cannot be empty")

    if coefficients is None:
        coefficients = [1.0 / len(weights_list)] * len(weights_list)
    else:
        # Normalize coefficients
        total = sum(coefficients)
        coefficients = [c / total for c in coefficients]

    # Get keys from first weight dict
    keys = list(weights_list[0].keys())

    merged = {}
    for key in keys:
        merged[key] = sum(
            coef * w[key] for w, coef in zip(weights_list, coefficients)
        )

    return merged


def svd_decompose_lora(
    weights: Dict[str, torch.Tensor],
    full_matrices: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decompose LoRA weights using SVD.

    For LoRA with B @ A, computes SVD of the combined effect.

    Args:
        weights: LoRA weights with "A" and "B".
        full_matrices: Whether to compute full SVD.

    Returns:
        Tuple of (U, S, Vh) where combined = U @ diag(S) @ Vh.
    """
    A = weights["A"]  # (rank, in_dim)
    B = weights["B"]  # (out_dim, rank)

    # Combined effect: B @ A gives (out_dim, in_dim)
    combined = B @ A

    # SVD decomposition
    U, S, Vh = torch.linalg.svd(combined, full_matrices=full_matrices)

    return U, S, Vh


def svd_reconstruct_lora(
    U: torch.Tensor,
    S: torch.Tensor,
    Vh: torch.Tensor,
    target_rank: int,
) -> Dict[str, torch.Tensor]:
    """Reconstruct LoRA weights from SVD components.

    Args:
        U: Left singular vectors (out_dim, k).
        S: Singular values (k,).
        Vh: Right singular vectors (k, in_dim).
        target_rank: Desired LoRA rank.

    Returns:
        Reconstructed LoRA weights.
    """
    # Take top singular values
    rank = min(target_rank, len(S))

    # Split sqrt of singular values between A and B
    sqrt_s = torch.sqrt(S[:rank])

    # B = U[:, :rank] @ diag(sqrt_s)
    B = U[:, :rank] * sqrt_s.unsqueeze(0)  # (out_dim, rank)

    # A = diag(sqrt_s) @ Vh[:rank, :]
    A = sqrt_s.unsqueeze(1) * Vh[:rank, :]  # (rank, in_dim)

    return {"A": A, "B": B}


def interpolate_lora_weights(
    weights1: Dict[str, torch.Tensor],
    weights2: Dict[str, torch.Tensor],
    alpha: float,
) -> Dict[str, torch.Tensor]:
    """Linear interpolation between two LoRA weights.

    Args:
        weights1: First weight dictionary.
        weights2: Second weight dictionary.
        alpha: Interpolation factor (0 = weights1, 1 = weights2).

    Returns:
        Interpolated weights.
    """
    return {
        key: (1 - alpha) * weights1[key] + alpha * weights2[key]
        for key in weights1.keys()
    }


def compute_weight_norm(
    weights: Dict[str, torch.Tensor],
    norm_type: str = "frobenius",
) -> float:
    """Compute norm of LoRA weights.

    Args:
        weights: LoRA weights dictionary.
        norm_type: Type of norm ("frobenius", "spectral", "nuclear").

    Returns:
        Norm value.
    """
    A = weights["A"]
    B = weights["B"]
    combined = B @ A

    if norm_type == "frobenius":
        return torch.norm(combined, p="fro").item()
    elif norm_type == "spectral":
        # Largest singular value
        return torch.linalg.svdvals(combined)[0].item()
    elif norm_type == "nuclear":
        # Sum of singular values
        return torch.sum(torch.linalg.svdvals(combined)).item()
    else:
        return torch.norm(combined, p="fro").item()


def compute_weight_distance(
    weights1: Dict[str, torch.Tensor],
    weights2: Dict[str, torch.Tensor],
    metric: str = "frobenius",
) -> float:
    """Compute distance between two LoRA weights.

    Args:
        weights1: First weight dictionary.
        weights2: Second weight dictionary.
        metric: Distance metric.

    Returns:
        Distance value.
    """
    combined1 = weights1["B"] @ weights1["A"]
    combined2 = weights2["B"] @ weights2["A"]
    diff = combined1 - combined2

    if metric == "frobenius":
        return torch.norm(diff, p="fro").item()
    elif metric == "cosine":
        # Cosine distance
        flat1 = combined1.flatten()
        flat2 = combined2.flatten()
        cos_sim = torch.dot(flat1, flat2) / (torch.norm(flat1) * torch.norm(flat2) + 1e-8)
        return (1 - cos_sim).item()
    else:
        return torch.norm(diff, p="fro").item()


def project_to_rank(
    weights: Dict[str, torch.Tensor],
    target_rank: int,
) -> Dict[str, torch.Tensor]:
    """Project LoRA weights to a lower rank using SVD.

    Args:
        weights: Original LoRA weights.
        target_rank: Target rank.

    Returns:
        Projected weights.
    """
    U, S, Vh = svd_decompose_lora(weights)
    return svd_reconstruct_lora(U, S, Vh, target_rank)


def add_noise_to_weights(
    weights: Dict[str, torch.Tensor],
    noise_std: float,
    noise_type: str = "gaussian",
) -> Dict[str, torch.Tensor]:
    """Add noise to LoRA weights.

    Args:
        weights: Original weights.
        noise_std: Standard deviation of noise.
        noise_type: Type of noise ("gaussian", "uniform").

    Returns:
        Noisy weights.
    """
    noisy = {}
    for key, tensor in weights.items():
        if noise_type == "gaussian":
            noise = torch.randn_like(tensor) * noise_std
        elif noise_type == "uniform":
            noise = (torch.rand_like(tensor) * 2 - 1) * noise_std * np.sqrt(3)
        else:
            noise = torch.randn_like(tensor) * noise_std

        noisy[key] = tensor + noise

    return noisy


def orthogonalize_lora(weights: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Orthogonalize LoRA weights using QR decomposition.

    Args:
        weights: Original weights.

    Returns:
        Orthogonalized weights.
    """
    A = weights["A"]  # (rank, in_dim)
    B = weights["B"]  # (out_dim, rank)

    # QR decomposition of A^T to get orthogonal rows
    Q_A, R_A = torch.linalg.qr(A.T)  # Q: (in_dim, rank)
    A_orth = Q_A.T  # (rank, in_dim)

    # Absorb R into B
    B_new = B @ R_A.T  # (out_dim, rank)

    return {"A": A_orth, "B": B_new}


def scale_lora_weights(
    weights: Dict[str, torch.Tensor],
    scale: float,
    scale_B_only: bool = True,
) -> Dict[str, torch.Tensor]:
    """Scale LoRA weights.

    Args:
        weights: Original weights.
        scale: Scaling factor.
        scale_B_only: If True, only scale B (maintains gradient flow).

    Returns:
        Scaled weights.
    """
    if scale_B_only:
        return {
            "A": weights["A"].clone(),
            "B": weights["B"] * scale,
        }
    else:
        sqrt_scale = np.sqrt(abs(scale))
        sign = np.sign(scale) if scale != 0 else 1
        return {
            "A": weights["A"] * sqrt_scale,
            "B": weights["B"] * sqrt_scale * sign,
        }


def compute_effective_rank(weights: Dict[str, torch.Tensor], threshold: float = 0.01) -> int:
    """Compute effective rank of LoRA weights based on singular values.

    Args:
        weights: LoRA weights.
        threshold: Threshold for counting significant singular values.

    Returns:
        Effective rank.
    """
    combined = weights["B"] @ weights["A"]
    S = torch.linalg.svdvals(combined)

    # Normalize by largest singular value
    S_normalized = S / (S[0] + 1e-8)

    # Count singular values above threshold
    return int((S_normalized > threshold).sum().item())


def flatten_expert_weights(
    expert_weights: Dict[str, Dict[str, torch.Tensor]],
) -> torch.Tensor:
    """Flatten all expert weights into a single vector.

    Args:
        expert_weights: Dictionary of module weights.

    Returns:
        Flattened tensor.
    """
    tensors = []
    for module_name in sorted(expert_weights.keys()):
        for weight_name in sorted(expert_weights[module_name].keys()):
            tensors.append(expert_weights[module_name][weight_name].flatten())
    return torch.cat(tensors)


def unflatten_expert_weights(
    flat_weights: torch.Tensor,
    template: Dict[str, Dict[str, torch.Tensor]],
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Unflatten a vector back into expert weights structure.

    Args:
        flat_weights: Flattened weight tensor.
        template: Template with correct shapes.

    Returns:
        Reconstructed weight dictionary.
    """
    result = {}
    offset = 0

    for module_name in sorted(template.keys()):
        result[module_name] = {}
        for weight_name in sorted(template[module_name].keys()):
            shape = template[module_name][weight_name].shape
            numel = template[module_name][weight_name].numel()
            result[module_name][weight_name] = (
                flat_weights[offset:offset + numel].reshape(shape).clone()
            )
            offset += numel

    return result


def compute_gradient_magnitude(
    weights: Dict[str, torch.Tensor],
) -> Optional[float]:
    """Compute gradient magnitude if gradients exist.

    Args:
        weights: Weights dictionary.

    Returns:
        Gradient magnitude or None if no gradients.
    """
    grads = []
    for tensor in weights.values():
        if tensor.grad is not None:
            grads.append(tensor.grad.flatten())

    if not grads:
        return None

    all_grads = torch.cat(grads)
    return torch.norm(all_grads).item()
