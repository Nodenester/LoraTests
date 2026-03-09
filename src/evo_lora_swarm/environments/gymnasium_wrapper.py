"""
Gymnasium Environment Wrapper.

Wraps Gymnasium and EnvPool environments for RL training.
"""

import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import logging

try:
    import gymnasium as gym
    from gymnasium.spaces import Space
    HAS_GYMNASIUM = True
except ImportError:
    HAS_GYMNASIUM = False

try:
    import envpool
    HAS_ENVPOOL = True
except ImportError:
    HAS_ENVPOOL = False

from .base import (
    BaseEnvironment,
    VectorizedEnvironment,
    EnvironmentConfig,
    StepResult,
    EpisodeStats,
)

logger = logging.getLogger(__name__)


@dataclass
class GymnasiumConfig(EnvironmentConfig):
    """Configuration for Gymnasium environments."""

    env_id: str = "CartPole-v1"
    wrappers: List[str] = None  # List of wrapper names to apply

    # EnvPool settings (if available)
    use_envpool: bool = True
    envpool_batch_size: int = 64

    # Atari-specific
    frameskip: int = 4
    frame_stack: int = 4
    grayscale: bool = True

    def __post_init__(self):
        if self.wrappers is None:
            self.wrappers = []


class GymnasiumEnv(BaseEnvironment):
    """Wrapper for single Gymnasium environment."""

    def __init__(self, config: GymnasiumConfig):
        """Initialize Gymnasium environment.

        Args:
            config: Environment configuration.
        """
        if not HAS_GYMNASIUM:
            raise ImportError("gymnasium required. Install with: pip install gymnasium")

        super().__init__(config)
        self.config: GymnasiumConfig = config

        self._env = None
        self._create_env()

    def _create_env(self) -> None:
        """Create the Gymnasium environment."""
        env_kwargs = {}

        # Handle render mode
        if self.config.render_mode:
            env_kwargs["render_mode"] = self.config.render_mode

        # Create base environment
        self._env = gym.make(self.config.env_id, **env_kwargs)

        # Apply wrappers
        for wrapper_name in self.config.wrappers:
            self._env = self._apply_wrapper(self._env, wrapper_name)

        # Set seed if provided
        if self.config.seed is not None:
            self._env.reset(seed=self.config.seed)

        self._is_initialized = True
        logger.info(f"Created Gymnasium env: {self.config.env_id}")

    def _apply_wrapper(self, env: gym.Env, wrapper_name: str) -> gym.Env:
        """Apply a wrapper to the environment.

        Args:
            env: Environment to wrap.
            wrapper_name: Name of wrapper.

        Returns:
            Wrapped environment.
        """
        if wrapper_name == "normalize_obs":
            from gymnasium.wrappers import NormalizeObservation
            return NormalizeObservation(env)
        elif wrapper_name == "normalize_reward":
            from gymnasium.wrappers import NormalizeReward
            return NormalizeReward(env)
        elif wrapper_name == "clip_reward":
            from gymnasium.wrappers import TransformReward
            return TransformReward(env, lambda r: np.clip(r, -10, 10))
        elif wrapper_name == "time_limit":
            from gymnasium.wrappers import TimeLimit
            return TimeLimit(env, max_episode_steps=self.config.max_episode_steps)
        else:
            logger.warning(f"Unknown wrapper: {wrapper_name}")
            return env

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[Any, Dict]:
        """Reset the environment.

        Args:
            seed: Random seed.
            options: Reset options.

        Returns:
            Tuple of (observation, info).
        """
        self._episode_step = 0
        self._episode_reward = 0.0

        obs, info = self._env.reset(seed=seed, options=options)
        return obs, info

    def step(self, action: Any) -> StepResult:
        """Take a step in the environment.

        Args:
            action: Action to execute.

        Returns:
            Step result.
        """
        obs, reward, terminated, truncated, info = self._env.step(action)

        # Apply reward processing
        reward = self._apply_reward_processing(reward)

        self._episode_step += 1
        self._episode_reward += reward

        done = terminated or truncated

        return StepResult(
            observation=obs,
            reward=reward,
            done=done,
            truncated=truncated,
            info=info,
        )

    def close(self) -> None:
        """Close the environment."""
        if self._env is not None:
            self._env.close()
            self._env = None

    @property
    def observation_space(self) -> Space:
        """Get observation space."""
        return self._env.observation_space

    @property
    def action_space(self) -> Space:
        """Get action space."""
        return self._env.action_space

    def render(self) -> Optional[np.ndarray]:
        """Render the environment.

        Returns:
            Rendered frame if render_mode is set.
        """
        return self._env.render()


class EnvPoolWrapper(VectorizedEnvironment):
    """High-performance vectorized environment using EnvPool."""

    def __init__(self, config: GymnasiumConfig):
        """Initialize EnvPool environment.

        Args:
            config: Environment configuration.
        """
        if not HAS_ENVPOOL:
            raise ImportError("envpool required. Install with: pip install envpool")

        super().__init__(config)
        self.config: GymnasiumConfig = config

        self._env = None
        self._create_env()

    def _create_env(self) -> None:
        """Create the EnvPool environment."""
        # Map Gymnasium IDs to EnvPool IDs
        envpool_id = self._get_envpool_id(self.config.env_id)

        self._env = envpool.make(
            envpool_id,
            env_type="gymnasium",
            num_envs=self.config.num_envs,
            batch_size=self.config.envpool_batch_size,
            seed=self.config.seed or 42,
        )

        self._is_initialized = True
        logger.info(
            f"Created EnvPool env: {envpool_id} "
            f"(num_envs={self.config.num_envs}, batch={self.config.envpool_batch_size})"
        )

    def _get_envpool_id(self, gym_id: str) -> str:
        """Convert Gymnasium ID to EnvPool ID.

        Args:
            gym_id: Gymnasium environment ID.

        Returns:
            EnvPool environment ID.
        """
        # EnvPool uses slightly different naming
        envpool_mapping = {
            "CartPole-v1": "CartPole-v1",
            "Acrobot-v1": "Acrobot-v1",
            "MountainCar-v0": "MountainCar-v0",
            "LunarLander-v2": "LunarLander-v2",
            "Pendulum-v1": "Pendulum-v1",
            # Atari
            "Pong-v5": "Pong-v5",
            "Breakout-v5": "Breakout-v5",
            "SpaceInvaders-v5": "SpaceInvaders-v5",
        }

        return envpool_mapping.get(gym_id, gym_id)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """Reset all environments.

        Args:
            seed: Random seed.
            options: Reset options.

        Returns:
            Tuple of (observations, info).
        """
        self._episode_step = 0
        self._episode_reward = 0.0

        obs, info = self._env.reset()
        return obs, info

    def reset_at(self, index: int) -> Tuple[Any, Dict]:
        """Reset specific environment (EnvPool auto-resets).

        Args:
            index: Environment index.

        Returns:
            Tuple of (observation, info).
        """
        # EnvPool handles auto-reset internally
        # This is a no-op but maintains interface compatibility
        return None, {}

    def step_async(self, actions: np.ndarray) -> None:
        """Start async step.

        Args:
            actions: Actions for all environments.
        """
        # EnvPool is synchronous but very fast
        self._pending_actions = actions

    def step_wait(self) -> StepResult:
        """Wait for async step to complete.

        Returns:
            Batched step results.
        """
        obs, reward, terminated, truncated, info = self._env.step(self._pending_actions)

        # Apply reward processing
        reward = reward * self.config.reward_scale

        if self.config.reward_clip is not None:
            reward = np.clip(reward, *self.config.reward_clip)

        done = terminated | truncated

        return StepResult(
            observation=obs,
            reward=reward,
            done=done,
            truncated=truncated,
            info=info,
        )

    def step(self, actions: np.ndarray) -> StepResult:
        """Synchronous step.

        Args:
            actions: Actions for all environments.

        Returns:
            Batched step results.
        """
        obs, reward, terminated, truncated, info = self._env.step(actions)

        reward = reward * self.config.reward_scale
        if self.config.reward_clip is not None:
            reward = np.clip(reward, *self.config.reward_clip)

        done = terminated | truncated

        return StepResult(
            observation=obs,
            reward=reward,
            done=done,
            truncated=truncated,
            info=info,
        )

    def close(self) -> None:
        """Close the environment."""
        if self._env is not None:
            self._env.close()
            self._env = None

    @property
    def observation_space(self) -> Any:
        """Get observation space."""
        return self._env.observation_space

    @property
    def action_space(self) -> Any:
        """Get action space."""
        return self._env.action_space


def create_gymnasium_env(
    env_id: str,
    num_envs: int = 1,
    use_envpool: bool = True,
    **kwargs,
) -> Union[GymnasiumEnv, EnvPoolWrapper]:
    """Factory function to create appropriate Gymnasium environment.

    Args:
        env_id: Environment ID.
        num_envs: Number of parallel environments.
        use_envpool: Whether to use EnvPool if available.
        **kwargs: Additional configuration.

    Returns:
        Environment instance.
    """
    config = GymnasiumConfig(
        env_id=env_id,
        num_envs=num_envs,
        use_envpool=use_envpool and HAS_ENVPOOL,
        **kwargs,
    )

    if num_envs > 1 and config.use_envpool:
        return EnvPoolWrapper(config)
    else:
        return GymnasiumEnv(config)


# Predefined environment configurations
CLASSIC_CONTROL_ENVS = [
    "CartPole-v1",
    "Acrobot-v1",
    "MountainCar-v0",
    "MountainCarContinuous-v0",
    "Pendulum-v1",
    "LunarLander-v2",
    "LunarLanderContinuous-v2",
]

MUJOCO_ENVS = [
    "Ant-v4",
    "HalfCheetah-v4",
    "Hopper-v4",
    "Humanoid-v4",
    "HumanoidStandup-v4",
    "InvertedDoublePendulum-v4",
    "InvertedPendulum-v4",
    "Reacher-v4",
    "Swimmer-v4",
    "Walker2d-v4",
]

ATARI_ENVS = [
    "Pong-v5",
    "Breakout-v5",
    "SpaceInvaders-v5",
    "Asteroids-v5",
    "Qbert-v5",
    "MsPacman-v5",
    "Freeway-v5",
    "Seaquest-v5",
]
