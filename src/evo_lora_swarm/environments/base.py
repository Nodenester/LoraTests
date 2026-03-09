"""
Base Environment Interface.

Defines the abstract interface for all environments (RL, agentic, reasoning).
"""

import torch
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import logging

logger = logging.getLogger(__name__)


@dataclass
class EnvironmentConfig:
    """Configuration for environments."""

    # Environment identification
    name: str = "base"
    domain: str = "general"  # locomotion, manipulation, games, coding, reasoning

    # Parallelization
    num_envs: int = 64  # Number of parallel environments
    vectorized: bool = True

    # Episode settings
    max_episode_steps: int = 1000
    auto_reset: bool = True

    # Observation/Action
    observation_type: str = "default"  # "default", "text", "image", "dict"
    action_type: str = "default"  # "default", "discrete", "continuous", "text"

    # Reward shaping
    reward_scale: float = 1.0
    reward_clip: Optional[Tuple[float, float]] = None

    # Rendering
    render_mode: Optional[str] = None

    # Seed
    seed: Optional[int] = None


@dataclass
class StepResult:
    """Result of an environment step."""

    observation: Any
    reward: Union[float, np.ndarray]
    done: Union[bool, np.ndarray]
    truncated: Union[bool, np.ndarray]
    info: Dict[str, Any]


@dataclass
class EpisodeStats:
    """Statistics for a completed episode."""

    total_reward: float
    episode_length: int
    success: bool = False
    info: Dict[str, Any] = field(default_factory=dict)


class BaseEnvironment(ABC):
    """Abstract base class for all environments.

    Provides a unified interface for RL, agentic, and reasoning environments.
    """

    def __init__(self, config: EnvironmentConfig):
        """Initialize the environment.

        Args:
            config: Environment configuration.
        """
        self.config = config
        self._is_initialized = False
        self._episode_step = 0
        self._episode_reward = 0.0

    @abstractmethod
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[Any, Dict]:
        """Reset the environment.

        Args:
            seed: Random seed.
            options: Additional reset options.

        Returns:
            Tuple of (observation, info).
        """
        pass

    @abstractmethod
    def step(self, action: Any) -> StepResult:
        """Take a step in the environment.

        Args:
            action: Action to execute.

        Returns:
            StepResult with observation, reward, done, truncated, info.
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Clean up environment resources."""
        pass

    @property
    @abstractmethod
    def observation_space(self) -> Any:
        """Get the observation space."""
        pass

    @property
    @abstractmethod
    def action_space(self) -> Any:
        """Get the action space."""
        pass

    def seed(self, seed: int) -> None:
        """Set the random seed.

        Args:
            seed: Random seed.
        """
        self.config.seed = seed

    def get_episode_stats(self) -> EpisodeStats:
        """Get statistics for the current/last episode.

        Returns:
            Episode statistics.
        """
        return EpisodeStats(
            total_reward=self._episode_reward,
            episode_length=self._episode_step,
        )

    def _apply_reward_processing(self, reward: float) -> float:
        """Apply reward scaling and clipping.

        Args:
            reward: Raw reward.

        Returns:
            Processed reward.
        """
        reward *= self.config.reward_scale

        if self.config.reward_clip is not None:
            reward = np.clip(reward, *self.config.reward_clip)

        return reward


class VectorizedEnvironment(BaseEnvironment):
    """Base class for vectorized (parallel) environments."""

    def __init__(self, config: EnvironmentConfig):
        super().__init__(config)
        self.num_envs = config.num_envs
        self._envs: List[BaseEnvironment] = []

    @abstractmethod
    def reset_at(self, index: int) -> Tuple[Any, Dict]:
        """Reset a specific environment.

        Args:
            index: Environment index.

        Returns:
            Tuple of (observation, info).
        """
        pass

    @abstractmethod
    def step_async(self, actions: np.ndarray) -> None:
        """Start async step (non-blocking).

        Args:
            actions: Actions for all environments.
        """
        pass

    @abstractmethod
    def step_wait(self) -> StepResult:
        """Wait for async step to complete.

        Returns:
            Batched step results.
        """
        pass

    def step(self, actions: np.ndarray) -> StepResult:
        """Synchronous step for all environments.

        Args:
            actions: Actions for all environments.

        Returns:
            Batched step results.
        """
        self.step_async(actions)
        return self.step_wait()


class TextEnvironment(BaseEnvironment):
    """Base class for text-based environments (agentic, reasoning)."""

    def __init__(self, config: EnvironmentConfig):
        super().__init__(config)
        self._conversation_history: List[Dict[str, str]] = []

    @abstractmethod
    def get_prompt(self) -> str:
        """Get the current prompt for the model.

        Returns:
            Prompt string.
        """
        pass

    @abstractmethod
    def process_response(self, response: str) -> StepResult:
        """Process model response and return result.

        Args:
            response: Model's text response.

        Returns:
            Step result.
        """
        pass

    def add_to_history(self, role: str, content: str) -> None:
        """Add message to conversation history.

        Args:
            role: Message role (user, assistant, system).
            content: Message content.
        """
        self._conversation_history.append({
            "role": role,
            "content": content,
        })

    def get_history(self) -> List[Dict[str, str]]:
        """Get conversation history.

        Returns:
            List of messages.
        """
        return self._conversation_history.copy()

    def clear_history(self) -> None:
        """Clear conversation history."""
        self._conversation_history = []


class EnvironmentPool:
    """Pool of heterogeneous environments for diverse training."""

    def __init__(
        self,
        environments: List[BaseEnvironment],
        weights: Optional[List[float]] = None,
    ):
        """Initialize environment pool.

        Args:
            environments: List of environments.
            weights: Sampling weights for each environment.
        """
        self.environments = environments
        self.weights = weights or [1.0 / len(environments)] * len(environments)

        # Normalize weights
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]

    def sample(self, n: int = 1) -> List[BaseEnvironment]:
        """Sample environments from pool.

        Args:
            n: Number of environments to sample.

        Returns:
            List of sampled environments.
        """
        indices = np.random.choice(
            len(self.environments),
            size=n,
            replace=True,
            p=self.weights,
        )
        return [self.environments[i] for i in indices]

    def get_by_domain(self, domain: str) -> List[BaseEnvironment]:
        """Get environments by domain.

        Args:
            domain: Domain name.

        Returns:
            List of matching environments.
        """
        return [e for e in self.environments if e.config.domain == domain]

    def close_all(self) -> None:
        """Close all environments."""
        for env in self.environments:
            env.close()
