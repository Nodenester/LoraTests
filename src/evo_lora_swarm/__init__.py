"""
Evolutionary LoRA Swarm: Universal Agent

A universal agent powered by evolved LoRA specialists with learned routing.
Handles RL environments, agentic coding, tool calling, and long reasoning.
"""

__version__ = "0.1.0"

from .models import BaseModel, LoRAPool, LoRAExpert
from .evolution import CMAESEvolver, GeneticEvolver
from .router import HierarchicalRouter
from .training import Trainer

__all__ = [
    "BaseModel",
    "LoRAPool",
    "LoRAExpert",
    "CMAESEvolver",
    "GeneticEvolver",
    "HierarchicalRouter",
    "Trainer",
]
