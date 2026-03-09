"""Fitness Analysis Tools."""

import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path
import json


class FitnessAnalyzer:
    """Analyzes fitness trends and patterns."""

    def __init__(self, history: Optional[List[float]] = None):
        self.history = history or []

    def add_fitness(self, fitness: float) -> None:
        self.history.append(fitness)

    def get_stats(self) -> Dict[str, float]:
        if not self.history:
            return {}
        return {
            "mean": np.mean(self.history),
            "std": np.std(self.history),
            "max": np.max(self.history),
            "min": np.min(self.history),
            "improvement_rate": self._compute_improvement_rate(),
        }

    def _compute_improvement_rate(self) -> float:
        if len(self.history) < 10:
            return 0.0
        recent = np.mean(self.history[-10:])
        early = np.mean(self.history[:10])
        return (recent - early) / max(abs(early), 1e-6)

    def get_convergence_generation(self, threshold: float = 0.95) -> Optional[int]:
        if not self.history:
            return None
        final_fitness = self.history[-1]
        for i, f in enumerate(self.history):
            if f >= final_fitness * threshold:
                return i
        return len(self.history) - 1

    def save(self, path: Path) -> None:
        with open(path, "w") as f:
            json.dump({"history": self.history, "stats": self.get_stats()}, f)

    @classmethod
    def load(cls, path: Path) -> "FitnessAnalyzer":
        with open(path, "r") as f:
            data = json.load(f)
        return cls(data.get("history", []))
