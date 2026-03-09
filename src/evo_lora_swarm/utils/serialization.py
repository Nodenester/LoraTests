"""Serialization Utilities for LoRA weights."""

import torch
import gzip
import pickle
from pathlib import Path
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


def save_lora(
    weights: Dict[str, Dict[str, torch.Tensor]],
    path: Path,
    compress: bool = False,
) -> None:
    """Save LoRA weights to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Move to CPU
    cpu_weights = {
        k: {k2: v2.cpu() for k2, v2 in v.items()}
        for k, v in weights.items()
    }

    if compress:
        with gzip.open(str(path) + ".gz", "wb") as f:
            pickle.dump(cpu_weights, f)
    else:
        torch.save(cpu_weights, path)


def load_lora(
    path: Path,
    device: Optional[torch.device] = None,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Load LoRA weights from disk."""
    path = Path(path)

    if path.suffix == ".gz" or (path.with_suffix(path.suffix + ".gz")).exists():
        if not path.suffix == ".gz":
            path = path.with_suffix(path.suffix + ".gz")
        with gzip.open(path, "rb") as f:
            weights = pickle.load(f)
    else:
        weights = torch.load(path, map_location="cpu")

    if device:
        weights = {
            k: {k2: v2.to(device) for k2, v2 in v.items()}
            for k, v in weights.items()
        }

    return weights


def compress_lora(weights: Dict[str, Dict[str, torch.Tensor]]) -> bytes:
    """Compress LoRA weights to bytes."""
    cpu_weights = {
        k: {k2: v2.cpu().numpy() for k2, v2 in v.items()}
        for k, v in weights.items()
    }
    return gzip.compress(pickle.dumps(cpu_weights))


def decompress_lora(data: bytes) -> Dict[str, Dict[str, torch.Tensor]]:
    """Decompress LoRA weights from bytes."""
    cpu_weights = pickle.loads(gzip.decompress(data))
    return {
        k: {k2: torch.from_numpy(v2) for k2, v2 in v.items()}
        for k, v in cpu_weights.items()
    }
