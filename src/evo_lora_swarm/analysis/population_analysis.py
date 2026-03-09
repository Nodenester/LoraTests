"""Population Analysis Tools."""

import numpy as np
from typing import List, Dict, Any, Optional
from collections import defaultdict


class PopulationAnalyzer:
    """Analyzes population diversity and structure."""

    def __init__(self, experts: Optional[List[Any]] = None):
        self.experts = experts or []

    def update(self, experts: List[Any]) -> None:
        self.experts = experts

    def get_domain_distribution(self) -> Dict[str, int]:
        dist = defaultdict(int)
        for expert in self.experts:
            dist[expert.config.domain] += 1
        return dict(dist)

    def get_fitness_distribution(self) -> Dict[str, float]:
        if not self.experts:
            return {}
        fitnesses = [e.fitness for e in self.experts]
        return {
            "mean": np.mean(fitnesses),
            "std": np.std(fitnesses),
            "min": np.min(fitnesses),
            "max": np.max(fitnesses),
            "median": np.median(fitnesses),
        }

    def get_age_distribution(self) -> Dict[int, int]:
        dist = defaultdict(int)
        for expert in self.experts:
            dist[expert.config.generation] += 1
        return dict(dist)

    def compute_diversity_score(self) -> float:
        """Compute population diversity based on weight distances."""
        if len(self.experts) < 2:
            return 0.0

        # Sample pairs for efficiency
        sample_size = min(100, len(self.experts))
        indices = np.random.choice(len(self.experts), sample_size, replace=False)

        distances = []
        for i in range(len(indices)):
            for j in range(i + 1, min(i + 10, len(indices))):
                d = self._expert_distance(self.experts[indices[i]], self.experts[indices[j]])
                distances.append(d)

        return np.mean(distances) if distances else 0.0

    def _expert_distance(self, e1: Any, e2: Any) -> float:
        total = 0.0
        count = 0
        for module in e1.weights:
            if module in e2.weights:
                w1 = e1.weights[module]["A"]
                w2 = e2.weights[module]["A"]
                total += float(np.linalg.norm(w1.cpu().numpy() - w2.cpu().numpy()))
                count += 1
        return total / max(count, 1)
