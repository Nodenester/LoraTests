"""
Curriculum Manager for Progressive Training.

Manages the progression of environment difficulty and task distribution
based on agent performance.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from collections import deque
import logging

from .base import BaseEnvironment, EnvironmentConfig

logger = logging.getLogger(__name__)


@dataclass
class DifficultyLevel:
    """Configuration for a difficulty level."""

    name: str
    environments: List[str]  # Environment IDs at this level
    threshold: float  # Performance threshold to advance
    weight: float = 1.0  # Sampling weight


@dataclass
class CurriculumConfig:
    """Configuration for curriculum learning."""

    # Progression settings
    advancement_threshold: float = 0.7  # Performance required to advance
    regression_threshold: float = 0.3  # Performance below which to regress
    evaluation_window: int = 100  # Episodes to average for progression decisions

    # Sampling
    sample_from_mastered: float = 0.2  # Fraction from mastered levels
    sample_current_plus_one: float = 0.2  # Fraction from next level

    # Domain-specific progression
    per_domain_curriculum: bool = True

    # Auto difficulty
    auto_adjust_difficulty: bool = True
    difficulty_adjustment_rate: float = 0.1


@dataclass
class CurriculumState:
    """State tracking for curriculum learning."""

    current_level: int = 0
    max_level_reached: int = 0
    performance_history: deque = field(default_factory=lambda: deque(maxlen=1000))
    level_performance: Dict[int, deque] = field(default_factory=dict)

    # Per-domain tracking
    domain_levels: Dict[str, int] = field(default_factory=dict)
    domain_performance: Dict[str, deque] = field(default_factory=dict)

    # Statistics
    total_episodes: int = 0
    level_transitions: List[Tuple[int, int, int]] = field(default_factory=list)


class CurriculumManager:
    """Manages curriculum learning for environment progression.

    Tracks agent performance and adjusts environment difficulty
    and distribution accordingly.
    """

    def __init__(
        self,
        config: CurriculumConfig,
        difficulty_levels: Optional[List[DifficultyLevel]] = None,
    ):
        """Initialize curriculum manager.

        Args:
            config: Curriculum configuration.
            difficulty_levels: Predefined difficulty levels.
        """
        self.config = config
        self.state = CurriculumState()

        # Setup difficulty levels
        if difficulty_levels is None:
            self.levels = self._default_levels()
        else:
            self.levels = difficulty_levels

        # Initialize level performance tracking
        for i in range(len(self.levels)):
            self.state.level_performance[i] = deque(maxlen=config.evaluation_window)

    def _default_levels(self) -> List[DifficultyLevel]:
        """Create default difficulty progression.

        CURRICULUM STRUCTURE:
        - Levels 0-2: Build foundational skills (RL, basic coding, reasoning)
        - Levels 3-4: Develop tool-use and multi-step chains
        - Levels 5-6: Master complex agentic tasks
        - Level 7 (FINAL): Long-form web automation with 150-200+ tool calls

        Returns:
            List of difficulty levels.
        """
        return [
            # === FOUNDATION PHASE ===
            DifficultyLevel(
                name="warmup",
                environments=[
                    # Basic RL - learn action/reward patterns
                    "CartPole-v1", "Acrobot-v1",
                    # Basic reasoning
                    "gsm8k_easy",
                ],
                threshold=0.7,
                weight=1.0,
            ),
            DifficultyLevel(
                name="easy",
                environments=[
                    # RL with continuous control
                    "MountainCar-v0", "LunarLander-v2", "Pendulum-v1",
                    # Simple coding (1-2 tool calls)
                    "humaneval_easy",
                    # Math reasoning
                    "gsm8k",
                ],
                threshold=0.65,
                weight=1.0,
            ),
            DifficultyLevel(
                name="medium",
                environments=[
                    # Complex RL
                    "HalfCheetah-v4", "Hopper-v4", "craftax_symbolic",
                    # Coding tasks (3-5 tool calls)
                    "humaneval", "mbpp",
                ],
                threshold=0.55,
                weight=1.0,
            ),

            # === TOOL-USE PHASE ===
            DifficultyLevel(
                name="hard",
                environments=[
                    # Hard RL
                    "Humanoid-v4", "Ant-v4", "craftax_hard",
                    # Hard reasoning
                    "math",
                    # Multi-file coding (5-10 tool calls)
                    "swebench_lite",
                    # Basic web tasks (5-10 steps)
                    "web_easy",
                ],
                threshold=0.45,
                weight=1.0,
            ),
            DifficultyLevel(
                name="expert",
                environments=[
                    # Expert RL
                    "HumanoidStandup-v4", "craftax_expert",
                    # Full SWE-bench (10-20 tool calls)
                    "swebench",
                    # CodeAct multi-step
                    "codeact",
                    # Medium web tasks (20-50 steps)
                    "web_medium",
                ],
                threshold=0.4,
                weight=1.0,
            ),

            # === AGENTIC MASTERY PHASE ===
            DifficultyLevel(
                name="advanced",
                environments=[
                    # Long coding chains (30-50 tool calls)
                    "swebench_full",
                    "toolbench",
                    # Hard web automation (50-100 steps)
                    "web_hard",
                    # Multi-domain tasks
                    "agentbench",
                ],
                threshold=0.35,
                weight=1.0,
            ),
            DifficultyLevel(
                name="master",
                environments=[
                    # Expert web automation (100-150 steps)
                    "web_expert",
                    # Long agentic coding chains
                    "codeact_hard",
                    "webarena",
                ],
                threshold=0.3,
                weight=1.0,
            ),

            # === FINAL GOAL: SUPER-LONG AGENTIC WEB AUTOMATION ===
            DifficultyLevel(
                name="grandmaster",
                environments=[
                    # 150-200+ sequential tool calls
                    # Full web automation with Playwright
                    # This is THE END GOAL
                    "web_master",
                    "web_automation_master",
                ],
                threshold=0.25,  # Lower threshold - these are HARD
                weight=1.0,
            ),
        ]

    def get_environment_distribution(
        self,
        domain: Optional[str] = None,
    ) -> Dict[str, float]:
        """Get current environment sampling distribution.

        Args:
            domain: Specific domain to get distribution for.

        Returns:
            Dictionary mapping environment IDs to sampling probabilities.
        """
        current_level = self.state.current_level
        if domain and domain in self.state.domain_levels:
            current_level = self.state.domain_levels[domain]

        distribution = {}

        # Current level environments
        current_weight = 1.0 - self.config.sample_from_mastered - self.config.sample_current_plus_one
        for env_id in self.levels[current_level].environments:
            distribution[env_id] = current_weight / len(self.levels[current_level].environments)

        # Sample from mastered levels
        if current_level > 0 and self.config.sample_from_mastered > 0:
            mastered_envs = []
            for i in range(current_level):
                mastered_envs.extend(self.levels[i].environments)

            if mastered_envs:
                per_env_weight = self.config.sample_from_mastered / len(mastered_envs)
                for env_id in mastered_envs:
                    distribution[env_id] = distribution.get(env_id, 0) + per_env_weight

        # Sample from next level (preview)
        if current_level < len(self.levels) - 1 and self.config.sample_current_plus_one > 0:
            next_envs = self.levels[current_level + 1].environments
            per_env_weight = self.config.sample_current_plus_one / len(next_envs)
            for env_id in next_envs:
                distribution[env_id] = distribution.get(env_id, 0) + per_env_weight

        # Normalize
        total = sum(distribution.values())
        if total > 0:
            distribution = {k: v / total for k, v in distribution.items()}

        return distribution

    def sample_environment(
        self,
        available_envs: List[str],
        domain: Optional[str] = None,
    ) -> str:
        """Sample an environment based on curriculum.

        Args:
            available_envs: List of available environment IDs.
            domain: Optional domain filter.

        Returns:
            Selected environment ID.
        """
        distribution = self.get_environment_distribution(domain)

        # Filter to available environments
        available_dist = {k: v for k, v in distribution.items() if k in available_envs}

        if not available_dist:
            # Fallback to uniform
            return np.random.choice(available_envs)

        # Normalize
        total = sum(available_dist.values())
        probs = [v / total for v in available_dist.values()]
        envs = list(available_dist.keys())

        return np.random.choice(envs, p=probs)

    def record_episode(
        self,
        env_id: str,
        performance: float,
        domain: Optional[str] = None,
    ) -> None:
        """Record episode performance.

        Args:
            env_id: Environment ID.
            performance: Episode performance (0-1).
            domain: Environment domain.
        """
        self.state.total_episodes += 1
        self.state.performance_history.append(performance)

        # Record at current level
        level = self._get_env_level(env_id)
        if level is not None and level in self.state.level_performance:
            self.state.level_performance[level].append(performance)

        # Record domain performance
        if domain:
            if domain not in self.state.domain_performance:
                self.state.domain_performance[domain] = deque(
                    maxlen=self.config.evaluation_window
                )
            self.state.domain_performance[domain].append(performance)

    def update(self) -> Dict[str, Any]:
        """Update curriculum based on recent performance.

        Returns:
            Dictionary with update information.
        """
        update_info = {
            "level_changed": False,
            "previous_level": self.state.current_level,
            "new_level": self.state.current_level,
        }

        # Check level progression
        current_perf = self._get_level_performance(self.state.current_level)

        if current_perf is not None:
            # Check for advancement
            if (
                current_perf >= self.config.advancement_threshold
                and self.state.current_level < len(self.levels) - 1
            ):
                self._advance_level()
                update_info["level_changed"] = True
                update_info["new_level"] = self.state.current_level

            # Check for regression
            elif (
                current_perf <= self.config.regression_threshold
                and self.state.current_level > 0
            ):
                self._regress_level()
                update_info["level_changed"] = True
                update_info["new_level"] = self.state.current_level

        # Update domain-specific levels if enabled
        if self.config.per_domain_curriculum:
            self._update_domain_levels()

        return update_info

    def _get_env_level(self, env_id: str) -> Optional[int]:
        """Get difficulty level for an environment.

        Args:
            env_id: Environment ID.

        Returns:
            Level index or None.
        """
        for i, level in enumerate(self.levels):
            if env_id in level.environments:
                return i
        return None

    def _get_level_performance(self, level: int) -> Optional[float]:
        """Get average performance at a level.

        Args:
            level: Level index.

        Returns:
            Average performance or None.
        """
        if level not in self.state.level_performance:
            return None

        perf_history = self.state.level_performance[level]
        if len(perf_history) < self.config.evaluation_window // 2:
            return None

        return np.mean(list(perf_history))

    def _advance_level(self) -> None:
        """Advance to next difficulty level."""
        old_level = self.state.current_level
        self.state.current_level += 1
        self.state.max_level_reached = max(
            self.state.max_level_reached,
            self.state.current_level,
        )

        self.state.level_transitions.append(
            (self.state.total_episodes, old_level, self.state.current_level)
        )

        logger.info(
            f"Curriculum advanced: {self.levels[old_level].name} -> "
            f"{self.levels[self.state.current_level].name}"
        )

    def _regress_level(self) -> None:
        """Regress to previous difficulty level."""
        old_level = self.state.current_level
        self.state.current_level -= 1

        self.state.level_transitions.append(
            (self.state.total_episodes, old_level, self.state.current_level)
        )

        logger.info(
            f"Curriculum regressed: {self.levels[old_level].name} -> "
            f"{self.levels[self.state.current_level].name}"
        )

    def _update_domain_levels(self) -> None:
        """Update per-domain difficulty levels."""
        for domain, perf_history in self.state.domain_performance.items():
            if len(perf_history) < self.config.evaluation_window // 2:
                continue

            avg_perf = np.mean(list(perf_history))
            current_level = self.state.domain_levels.get(domain, 0)

            if avg_perf >= self.config.advancement_threshold:
                new_level = min(current_level + 1, len(self.levels) - 1)
                self.state.domain_levels[domain] = new_level

            elif avg_perf <= self.config.regression_threshold:
                new_level = max(current_level - 1, 0)
                self.state.domain_levels[domain] = new_level

    def get_stats(self) -> Dict[str, Any]:
        """Get curriculum statistics.

        Returns:
            Statistics dictionary.
        """
        return {
            "current_level": self.state.current_level,
            "current_level_name": self.levels[self.state.current_level].name,
            "max_level_reached": self.state.max_level_reached,
            "total_episodes": self.state.total_episodes,
            "recent_performance": (
                np.mean(list(self.state.performance_history)[-100:])
                if self.state.performance_history else 0.0
            ),
            "level_transitions": len(self.state.level_transitions),
            "domain_levels": dict(self.state.domain_levels),
        }

    def save_state(self) -> Dict[str, Any]:
        """Save curriculum state for checkpointing.

        Returns:
            State dictionary.
        """
        return {
            "current_level": self.state.current_level,
            "max_level_reached": self.state.max_level_reached,
            "total_episodes": self.state.total_episodes,
            "domain_levels": dict(self.state.domain_levels),
            "level_transitions": self.state.level_transitions,
        }

    def load_state(self, state_dict: Dict[str, Any]) -> None:
        """Load curriculum state from checkpoint.

        Args:
            state_dict: State dictionary.
        """
        self.state.current_level = state_dict.get("current_level", 0)
        self.state.max_level_reached = state_dict.get("max_level_reached", 0)
        self.state.total_episodes = state_dict.get("total_episodes", 0)
        self.state.domain_levels = state_dict.get("domain_levels", {})
        self.state.level_transitions = state_dict.get("level_transitions", [])
