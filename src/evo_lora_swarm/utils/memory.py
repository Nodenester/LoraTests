"""Memory Management Utilities."""

import torch
from typing import Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


def get_gpu_memory(device_id: int = 0) -> Dict[str, float]:
    """Get GPU memory statistics in GB."""
    if not torch.cuda.is_available():
        return {"available": False}

    allocated = torch.cuda.memory_allocated(device_id) / 1e9
    reserved = torch.cuda.memory_reserved(device_id) / 1e9
    total = torch.cuda.get_device_properties(device_id).total_memory / 1e9

    return {
        "allocated_gb": allocated,
        "reserved_gb": reserved,
        "total_gb": total,
        "free_gb": total - reserved,
    }


def estimate_lora_memory(
    hidden_size: int,
    num_layers: int,
    rank: int,
    num_modules: int = 7,
    dtype: torch.dtype = torch.float32,
) -> float:
    """Estimate memory for a single LoRA expert in bytes."""
    # A matrix: (rank, hidden_size)
    # B matrix: (hidden_size, rank) or similar
    params_per_module = 2 * rank * hidden_size
    total_params = params_per_module * num_layers * num_modules
    bytes_per_param = 4 if dtype == torch.float32 else 2
    return total_params * bytes_per_param


def optimize_batch_size(
    available_memory_gb: float,
    expert_memory_mb: float,
    safety_margin: float = 0.8,
) -> int:
    """Calculate optimal batch size for given memory."""
    available_mb = available_memory_gb * 1024 * safety_margin
    batch_size = int(available_mb / expert_memory_mb)
    return max(1, batch_size)


def clear_cuda_cache() -> None:
    """Clear CUDA memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def memory_efficient_load(
    path: str,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> Dict[str, torch.Tensor]:
    """Memory-efficient model loading."""
    # Load to CPU first
    state_dict = torch.load(path, map_location="cpu")

    # Convert dtype if specified
    if dtype:
        state_dict = {k: v.to(dtype) for k, v in state_dict.items()}

    # Move to device
    state_dict = {k: v.to(device) for k, v in state_dict.items()}

    return state_dict


def get_memory_summary() -> str:
    """Get summary of memory usage across all GPUs."""
    if not torch.cuda.is_available():
        return "CUDA not available"

    lines = []
    for i in range(torch.cuda.device_count()):
        mem = get_gpu_memory(i)
        lines.append(
            f"GPU {i}: {mem['allocated_gb']:.2f}/{mem['total_gb']:.2f} GB "
            f"({mem['free_gb']:.2f} GB free)"
        )
    return "\n".join(lines)
