"""Environment wrappers for RL and agentic tasks."""

from .base import BaseEnvironment, EnvironmentConfig
from .gymnasium_wrapper import GymnasiumEnv, EnvPoolWrapper
from .craftax_wrapper import CraftaxEnv
from .agentic_wrapper import AgenticEnv, ToolRegistry
from .curriculum import CurriculumManager

__all__ = [
    "BaseEnvironment",
    "EnvironmentConfig",
    "GymnasiumEnv",
    "EnvPoolWrapper",
    "CraftaxEnv",
    "AgenticEnv",
    "ToolRegistry",
    "CurriculumManager",
]
