"""
Craftax Environment Wrapper.

Wraps Craftax JAX-accelerated environments for high-throughput RL training.
Craftax is a procedurally-generated survival game similar to Minecraft/Terraria.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Callable
import logging

try:
    import jax
    import jax.numpy as jnp
    from jax import random
    HAS_JAX = True
except ImportError:
    HAS_JAX = False

try:
    import craftax
    from craftax.craftax.envs.craftax_symbolic_env import CraftaxSymbolicEnv
    from craftax.craftax.envs.craftax_pixels_env import CraftaxPixelsEnv
    HAS_CRAFTAX = True
except ImportError:
    HAS_CRAFTAX = False

from .base import (
    BaseEnvironment,
    VectorizedEnvironment,
    EnvironmentConfig,
    StepResult,
    EpisodeStats,
)

logger = logging.getLogger(__name__)


@dataclass
class CraftaxConfig(EnvironmentConfig):
    """Configuration for Craftax environments."""

    # Craftax-specific
    env_type: str = "symbolic"  # "symbolic" or "pixels"
    world_size: int = 48  # World dimensions
    max_timesteps: int = 10000

    # Parallelization
    num_envs: int = 4096  # JAX can handle many parallel envs
    batch_size: int = 256  # Batch for vectorized ops

    # Observation options
    include_inventory: bool = True
    include_vitals: bool = True

    # JAX settings
    jax_device: str = "gpu"  # "gpu" or "cpu"

    def __post_init__(self):
        self.domain = "games"
        self.name = f"craftax_{self.env_type}"


class CraftaxEnv(VectorizedEnvironment):
    """High-throughput Craftax environment using JAX.

    Craftax is a procedurally-generated survival game that tests:
    - Exploration and navigation
    - Resource gathering
    - Crafting and tool use
    - Combat and survival
    - Long-horizon planning
    """

    def __init__(self, config: CraftaxConfig):
        """Initialize Craftax environment.

        Args:
            config: Environment configuration.
        """
        if not HAS_JAX:
            raise ImportError("jax required. Install with: pip install jax[cuda12]")

        if not HAS_CRAFTAX:
            raise ImportError("craftax required. Install with: pip install craftax")

        super().__init__(config)
        self.config: CraftaxConfig = config

        self._env = None
        self._env_params = None
        self._rng_key = None
        self._state = None

        self._create_env()

    def _create_env(self) -> None:
        """Create the Craftax environment."""
        # Initialize JAX RNG
        seed = self.config.seed or 42
        self._rng_key = random.PRNGKey(seed)

        # Create environment based on type
        if self.config.env_type == "symbolic":
            self._env = CraftaxSymbolicEnv()
        else:
            self._env = CraftaxPixelsEnv()

        # Get default parameters
        self._env_params = self._env.default_params

        self._is_initialized = True
        logger.info(
            f"Created Craftax {self.config.env_type} env "
            f"(num_envs={self.config.num_envs})"
        )

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[Any, Dict]:
        """Reset all environments.

        Args:
            seed: Random seed.
            options: Reset options.

        Returns:
            Tuple of (observations, info).
        """
        if seed is not None:
            self._rng_key = random.PRNGKey(seed)

        # Split key for vectorized reset
        self._rng_key, *reset_keys = random.split(self._rng_key, self.config.num_envs + 1)
        reset_keys = jnp.stack(reset_keys)

        # Vectorized reset
        reset_fn = jax.vmap(self._env.reset, in_axes=(0, None))
        obs, self._state = reset_fn(reset_keys, self._env_params)

        self._episode_step = 0
        self._episode_reward = 0.0

        # Convert to numpy for compatibility
        obs_np = self._jax_to_numpy(obs)

        return obs_np, {}

    def reset_at(self, index: int) -> Tuple[Any, Dict]:
        """Reset specific environment.

        Args:
            index: Environment index.

        Returns:
            Tuple of (observation, info).
        """
        self._rng_key, reset_key = random.split(self._rng_key)
        obs, new_state = self._env.reset(reset_key, self._env_params)

        # Update state at index
        self._state = jax.tree.map(
            lambda s, ns: s.at[index].set(ns),
            self._state,
            new_state,
        )

        return self._jax_to_numpy(obs), {}

    def step_async(self, actions: np.ndarray) -> None:
        """Start async step.

        Args:
            actions: Actions for all environments.
        """
        self._pending_actions = jnp.array(actions)

    def step_wait(self) -> StepResult:
        """Wait for async step.

        Returns:
            Batched step results.
        """
        return self._step_internal(self._pending_actions)

    def step(self, actions: np.ndarray) -> StepResult:
        """Synchronous step.

        Args:
            actions: Actions for all environments.

        Returns:
            Batched step results.
        """
        actions_jax = jnp.array(actions)
        return self._step_internal(actions_jax)

    def _step_internal(self, actions: jnp.ndarray) -> StepResult:
        """Internal step implementation.

        Args:
            actions: Actions as JAX array.

        Returns:
            Step results.
        """
        # Split RNG for step
        self._rng_key, *step_keys = random.split(self._rng_key, self.config.num_envs + 1)
        step_keys = jnp.stack(step_keys)

        # Vectorized step
        step_fn = jax.vmap(self._env.step, in_axes=(0, 0, 0, None))
        obs, self._state, reward, done, info = step_fn(
            step_keys, self._state, actions, self._env_params
        )

        # Apply reward processing
        reward = reward * self.config.reward_scale

        # Convert to numpy
        obs_np = self._jax_to_numpy(obs)
        reward_np = np.array(reward)
        done_np = np.array(done)

        self._episode_step += 1
        self._episode_reward += reward_np.mean()

        return StepResult(
            observation=obs_np,
            reward=reward_np,
            done=done_np,
            truncated=done_np,  # Craftax uses done for both
            info=self._jax_to_numpy(info) if info else {},
        )

    def close(self) -> None:
        """Close the environment."""
        self._env = None
        self._state = None

    @property
    def observation_space(self) -> Any:
        """Get observation space."""
        # Return a simplified space description
        if self.config.env_type == "symbolic":
            return {"type": "symbolic", "shape": (self._get_obs_shape(),)}
        else:
            return {"type": "pixels", "shape": (64, 64, 3)}

    @property
    def action_space(self) -> Any:
        """Get action space."""
        return {"type": "discrete", "n": self._env.num_actions}

    def _get_obs_shape(self) -> int:
        """Get observation shape for symbolic environment."""
        # Craftax symbolic observation includes:
        # - Local view (flattened)
        # - Inventory
        # - Vitals (health, food, drink, energy)
        # - Direction facing
        return 512  # Approximate, depends on configuration

    def _jax_to_numpy(self, x: Any) -> Any:
        """Convert JAX arrays to numpy.

        Args:
            x: JAX array or nested structure.

        Returns:
            Numpy array or nested structure.
        """
        if isinstance(x, jnp.ndarray):
            return np.array(x)
        elif isinstance(x, dict):
            return {k: self._jax_to_numpy(v) for k, v in x.items()}
        elif isinstance(x, (list, tuple)):
            return type(x)(self._jax_to_numpy(v) for v in x)
        else:
            return x


class CraftaxFitnessWrapper:
    """Wrapper for evaluating LoRA experts on Craftax.

    Computes fitness based on:
    - Survival time
    - Resources gathered
    - Items crafted
    - Achievements unlocked
    """

    def __init__(
        self,
        env: CraftaxEnv,
        max_steps: int = 1000,
        metrics_weights: Optional[Dict[str, float]] = None,
    ):
        """Initialize fitness wrapper.

        Args:
            env: Craftax environment.
            max_steps: Maximum steps per evaluation.
            metrics_weights: Weights for different fitness components.
        """
        self.env = env
        self.max_steps = max_steps

        self.metrics_weights = metrics_weights or {
            "survival": 0.3,
            "resources": 0.2,
            "crafting": 0.2,
            "achievements": 0.2,
            "exploration": 0.1,
        }

    def evaluate(
        self,
        action_fn: Callable[[np.ndarray], np.ndarray],
        num_episodes: int = 1,
    ) -> Dict[str, float]:
        """Evaluate using provided action function.

        Args:
            action_fn: Function mapping observations to actions.
            num_episodes: Number of episodes to average over.

        Returns:
            Dictionary of fitness metrics.
        """
        all_metrics = []

        for _ in range(num_episodes):
            obs, _ = self.env.reset()
            episode_metrics = {
                "survival_steps": 0,
                "total_reward": 0.0,
                "resources": 0,
                "crafts": 0,
                "achievements": set(),
            }

            for step in range(self.max_steps):
                actions = action_fn(obs)
                result = self.env.step(actions)

                episode_metrics["survival_steps"] += (~result.done).sum()
                episode_metrics["total_reward"] += result.reward.sum()

                # Extract metrics from info if available
                if "resources_collected" in result.info:
                    episode_metrics["resources"] += result.info["resources_collected"].sum()
                if "items_crafted" in result.info:
                    episode_metrics["crafts"] += result.info["items_crafted"].sum()

                obs = result.observation

                if result.done.all():
                    break

            all_metrics.append(episode_metrics)

        # Aggregate metrics
        avg_metrics = {
            "survival": np.mean([m["survival_steps"] for m in all_metrics]) / self.max_steps,
            "reward": np.mean([m["total_reward"] for m in all_metrics]),
            "resources": np.mean([m["resources"] for m in all_metrics]),
            "crafting": np.mean([m["crafts"] for m in all_metrics]),
        }

        # Compute weighted fitness
        fitness = sum(
            self.metrics_weights.get(k, 0) * v
            for k, v in avg_metrics.items()
            if k in self.metrics_weights
        )

        avg_metrics["fitness"] = fitness
        return avg_metrics


def create_craftax_env(
    env_type: str = "symbolic",
    num_envs: int = 4096,
    **kwargs,
) -> CraftaxEnv:
    """Factory function to create Craftax environment.

    Args:
        env_type: "symbolic" or "pixels".
        num_envs: Number of parallel environments.
        **kwargs: Additional configuration.

    Returns:
        Craftax environment.
    """
    config = CraftaxConfig(
        env_type=env_type,
        num_envs=num_envs,
        **kwargs,
    )
    return CraftaxEnv(config)
