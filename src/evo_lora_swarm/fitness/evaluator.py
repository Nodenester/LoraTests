"""
Fitness Evaluation for LoRA Experts.

Handles parallel evaluation of experts across multiple environments.
"""

import torch
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import time

from ..models.lora_pool import LoRAExpert
from ..environments.base import BaseEnvironment, VectorizedEnvironment, StepResult

logger = logging.getLogger(__name__)


@dataclass
class FitnessConfig:
    """Configuration for fitness evaluation."""

    # Evaluation settings
    num_episodes: int = 5  # Episodes per expert
    max_steps_per_episode: int = 1000

    # Parallelization
    num_parallel_envs: int = 64
    num_parallel_experts: int = 8

    # Fitness components
    task_performance_weight: float = 0.6
    generalization_weight: float = 0.25
    efficiency_weight: float = 0.1
    novelty_weight: float = 0.05

    # Normalization
    normalize_fitness: bool = True
    fitness_ema_alpha: float = 0.1  # For running statistics


@dataclass
class FitnessComponents:
    """Breakdown of fitness score components."""

    task_performance: float = 0.0
    generalization: float = 0.0
    efficiency: float = 0.0
    novelty: float = 0.0

    total: float = 0.0

    episode_rewards: List[float] = field(default_factory=list)
    episode_lengths: List[int] = field(default_factory=list)

    def compute_total(self, weights: Dict[str, float]) -> float:
        """Compute weighted total fitness.

        Args:
            weights: Component weights.

        Returns:
            Total fitness.
        """
        self.total = (
            weights.get("task_performance", 0.6) * self.task_performance +
            weights.get("generalization", 0.25) * self.generalization +
            weights.get("efficiency", 0.1) * self.efficiency +
            weights.get("novelty", 0.05) * self.novelty
        )
        return self.total


class FitnessEvaluator:
    """Evaluates fitness of LoRA experts on environments.

    Supports both RL and agentic environments with configurable
    fitness computation.
    """

    def __init__(
        self,
        config: FitnessConfig,
        base_model: Any,  # BaseModel
    ):
        """Initialize fitness evaluator.

        Args:
            config: Evaluation configuration.
            base_model: Base language model for inference.
        """
        self.config = config
        self.base_model = base_model

        # Running statistics for normalization
        self._reward_mean = 0.0
        self._reward_std = 1.0
        self._fitness_history: List[float] = []

    def evaluate_expert(
        self,
        expert: LoRAExpert,
        environments: List[BaseEnvironment],
        inference_fn: Optional[Callable] = None,
    ) -> FitnessComponents:
        """Evaluate a single expert across environments.

        Args:
            expert: LoRA expert to evaluate.
            environments: List of environments.
            inference_fn: Function to generate actions from observations.

        Returns:
            Fitness components.
        """
        components = FitnessComponents()

        all_rewards = []
        all_lengths = []

        for env in environments:
            env_rewards = []
            env_lengths = []

            for _ in range(self.config.num_episodes):
                episode_reward, episode_length = self._run_episode(
                    expert, env, inference_fn
                )
                env_rewards.append(episode_reward)
                env_lengths.append(episode_length)

            all_rewards.extend(env_rewards)
            all_lengths.extend(env_lengths)

        components.episode_rewards = all_rewards
        components.episode_lengths = all_lengths

        # Task performance: average normalized reward
        mean_reward = np.mean(all_rewards) if all_rewards else 0.0
        components.task_performance = self._normalize_reward(mean_reward)

        # Generalization: consistency across environments
        if len(environments) > 1:
            env_means = []
            for i, env in enumerate(environments):
                start_idx = i * self.config.num_episodes
                end_idx = start_idx + self.config.num_episodes
                env_mean = np.mean(all_rewards[start_idx:end_idx])
                env_means.append(env_mean)

            # Lower variance = better generalization
            variance = np.var(env_means)
            components.generalization = 1.0 / (1.0 + variance)
        else:
            components.generalization = 1.0

        # Efficiency: prefer shorter episodes (for same reward)
        mean_length = np.mean(all_lengths) if all_lengths else self.config.max_steps_per_episode
        max_length = self.config.max_steps_per_episode
        components.efficiency = 1.0 - (mean_length / max_length)

        # Novelty: placeholder (computed externally with population context)
        components.novelty = 0.0

        # Compute total
        weights = {
            "task_performance": self.config.task_performance_weight,
            "generalization": self.config.generalization_weight,
            "efficiency": self.config.efficiency_weight,
            "novelty": self.config.novelty_weight,
        }
        components.compute_total(weights)

        return components

    def evaluate_batch(
        self,
        experts: List[LoRAExpert],
        environments: List[BaseEnvironment],
        inference_fn: Optional[Callable] = None,
    ) -> List[float]:
        """Evaluate a batch of experts.

        Args:
            experts: List of experts to evaluate.
            environments: List of environments.
            inference_fn: Inference function.

        Returns:
            List of fitness scores.
        """
        fitness_scores = []

        for expert in experts:
            components = self.evaluate_expert(expert, environments, inference_fn)
            fitness_scores.append(components.total)

            # Update running statistics
            self._update_statistics(components.episode_rewards)

        return fitness_scores

    def _run_episode(
        self,
        expert: LoRAExpert,
        env: BaseEnvironment,
        inference_fn: Optional[Callable],
    ) -> Tuple[float, int]:
        """Run a single episode.

        Args:
            expert: Expert to use.
            env: Environment.
            inference_fn: Inference function.

        Returns:
            Tuple of (total_reward, episode_length).
        """
        obs, _ = env.reset()
        total_reward = 0.0
        step = 0

        for step in range(self.config.max_steps_per_episode):
            # Get action
            if inference_fn is not None:
                action = inference_fn(obs, expert)
            else:
                action = self._default_action(env, obs)

            # Step environment
            result = env.step(action)

            total_reward += result.reward
            obs = result.observation

            if result.done:
                break

        return total_reward, step + 1

    def _default_action(
        self,
        env: BaseEnvironment,
        obs: Any,
    ) -> Any:
        """Generate default action (random or simple heuristic).

        Args:
            env: Environment.
            obs: Current observation.

        Returns:
            Action.
        """
        action_space = env.action_space

        if isinstance(action_space, dict):
            if action_space.get("type") == "discrete":
                return np.random.randint(action_space["n"])
            elif action_space.get("type") == "continuous":
                low = action_space.get("low", -1)
                high = action_space.get("high", 1)
                shape = action_space.get("shape", (1,))
                return np.random.uniform(low, high, shape)
            elif action_space.get("type") == "text":
                return "ANSWER: unknown"

        # Gymnasium-style space
        if hasattr(action_space, "sample"):
            return action_space.sample()

        return 0

    def _normalize_reward(self, reward: float) -> float:
        """Normalize reward using running statistics.

        Args:
            reward: Raw reward.

        Returns:
            Normalized reward (0-1 range roughly).
        """
        if not self.config.normalize_fitness:
            return reward

        if self._reward_std > 0:
            normalized = (reward - self._reward_mean) / self._reward_std
            # Sigmoid to bound
            return 1.0 / (1.0 + np.exp(-normalized))
        return 0.5

    def _update_statistics(self, rewards: List[float]) -> None:
        """Update running reward statistics.

        Args:
            rewards: New rewards to incorporate.
        """
        if not rewards:
            return

        alpha = self.config.fitness_ema_alpha
        batch_mean = np.mean(rewards)
        batch_var = np.var(rewards)

        self._reward_mean = (1 - alpha) * self._reward_mean + alpha * batch_mean
        self._reward_std = np.sqrt(
            (1 - alpha) * self._reward_std ** 2 + alpha * batch_var
        )
        self._reward_std = max(self._reward_std, 0.01)  # Prevent division by zero


class ParallelEvaluator:
    """Parallel fitness evaluation across multiple GPUs/threads."""

    def __init__(
        self,
        config: FitnessConfig,
        base_model: Any,
        devices: Optional[List[torch.device]] = None,
    ):
        """Initialize parallel evaluator.

        Args:
            config: Evaluation configuration.
            base_model: Base model.
            devices: List of GPU devices.
        """
        self.config = config
        self.base_model = base_model
        self.devices = devices or [torch.device("cuda:0")]

        self._evaluators = [
            FitnessEvaluator(config, base_model)
            for _ in self.devices
        ]

    def evaluate_population(
        self,
        experts: List[LoRAExpert],
        environments: List[BaseEnvironment],
        inference_fn: Optional[Callable] = None,
    ) -> List[float]:
        """Evaluate entire population in parallel.

        Args:
            experts: Population of experts.
            environments: Evaluation environments.
            inference_fn: Inference function.

        Returns:
            Fitness scores for all experts.
        """
        num_devices = len(self.devices)
        batch_size = len(experts) // num_devices

        fitness_scores = [0.0] * len(experts)

        with ThreadPoolExecutor(max_workers=num_devices) as executor:
            futures = {}

            for i, device in enumerate(self.devices):
                start_idx = i * batch_size
                end_idx = start_idx + batch_size if i < num_devices - 1 else len(experts)
                batch = experts[start_idx:end_idx]

                future = executor.submit(
                    self._evaluate_batch_on_device,
                    batch,
                    environments,
                    inference_fn,
                    device,
                    i,
                )
                futures[future] = (start_idx, end_idx)

            for future in as_completed(futures):
                start_idx, end_idx = futures[future]
                batch_scores = future.result()
                fitness_scores[start_idx:end_idx] = batch_scores

        return fitness_scores

    def _evaluate_batch_on_device(
        self,
        experts: List[LoRAExpert],
        environments: List[BaseEnvironment],
        inference_fn: Optional[Callable],
        device: torch.device,
        evaluator_idx: int,
    ) -> List[float]:
        """Evaluate batch on specific device.

        Args:
            experts: Experts to evaluate.
            environments: Environments.
            inference_fn: Inference function.
            device: Target device.
            evaluator_idx: Index of evaluator to use.

        Returns:
            Fitness scores.
        """
        # Move experts to device
        for expert in experts:
            expert.to_device(device)

        evaluator = self._evaluators[evaluator_idx]
        return evaluator.evaluate_batch(experts, environments, inference_fn)


class FitnessAggregator:
    """Aggregates fitness across multiple evaluation runs and domains."""

    def __init__(
        self,
        domain_weights: Optional[Dict[str, float]] = None,
    ):
        """Initialize aggregator.

        Args:
            domain_weights: Weights per domain.
        """
        self.domain_weights = domain_weights or {
            "locomotion": 0.15,
            "manipulation": 0.15,
            "games": 0.15,
            "coding": 0.25,
            "reasoning": 0.25,
            "general": 0.05,
        }

        self._domain_scores: Dict[str, List[float]] = {}

    def add_score(
        self,
        expert_id: str,
        domain: str,
        score: float,
    ) -> None:
        """Add a domain-specific score.

        Args:
            expert_id: Expert identifier.
            domain: Score domain.
            score: Fitness score.
        """
        key = f"{expert_id}_{domain}"
        if key not in self._domain_scores:
            self._domain_scores[key] = []
        self._domain_scores[key].append(score)

    def get_aggregated_fitness(self, expert_id: str) -> float:
        """Get weighted aggregated fitness for an expert.

        Args:
            expert_id: Expert identifier.

        Returns:
            Aggregated fitness.
        """
        total_score = 0.0
        total_weight = 0.0

        for domain, weight in self.domain_weights.items():
            key = f"{expert_id}_{domain}"
            if key in self._domain_scores and self._domain_scores[key]:
                domain_score = np.mean(self._domain_scores[key])
                total_score += weight * domain_score
                total_weight += weight

        return total_score / max(total_weight, 0.01)

    def clear(self) -> None:
        """Clear all stored scores."""
        self._domain_scores = {}
