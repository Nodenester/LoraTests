"""Router Analysis Tools."""

import torch
import numpy as np
from typing import List, Dict, Any, Optional


class RouterAnalyzer:
    """Analyzes router behavior and expert selection patterns."""

    def __init__(self, router: Optional[Any] = None):
        self.router = router
        self.selection_history: List[torch.Tensor] = []

    def record_selection(self, indices: torch.Tensor) -> None:
        self.selection_history.append(indices.cpu())

    def get_expert_usage(self) -> Dict[int, int]:
        usage = {}
        for indices in self.selection_history:
            for idx in indices.flatten().tolist():
                usage[idx] = usage.get(idx, 0) + 1
        return usage

    def get_usage_stats(self) -> Dict[str, float]:
        usage = self.get_expert_usage()
        if not usage:
            return {}
        counts = list(usage.values())
        return {
            "total_experts_used": len(usage),
            "mean_usage": np.mean(counts),
            "std_usage": np.std(counts),
            "max_usage": np.max(counts),
            "min_usage": np.min(counts),
            "usage_entropy": self._compute_entropy(counts),
        }

    def _compute_entropy(self, counts: List[int]) -> float:
        total = sum(counts)
        if total == 0:
            return 0.0
        probs = [c / total for c in counts]
        return -sum(p * np.log(p + 1e-10) for p in probs)

    def get_co_selection_matrix(self, top_k: int = 100) -> np.ndarray:
        """Get matrix of how often experts are selected together."""
        usage = self.get_expert_usage()
        top_experts = sorted(usage.keys(), key=lambda x: usage[x], reverse=True)[:top_k]
        expert_to_idx = {e: i for i, e in enumerate(top_experts)}

        matrix = np.zeros((top_k, top_k))
        for indices in self.selection_history:
            indices = indices.flatten().tolist()
            for i in indices:
                if i in expert_to_idx:
                    for j in indices:
                        if j in expert_to_idx:
                            matrix[expert_to_idx[i], expert_to_idx[j]] += 1
        return matrix

    def clear(self) -> None:
        self.selection_history = []
