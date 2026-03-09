"""
Base Router Interface.

Defines the abstract interface for LoRA expert routing.
"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


@dataclass
class RouterConfig:
    """Configuration for routers."""

    # Architecture
    hidden_size: int = 2048  # Input hidden dimension
    num_experts: int = 10000  # Total number of experts
    top_k: int = 8  # Experts to select per token

    # Router network
    router_hidden_dim: int = 512
    router_num_layers: int = 2
    router_dropout: float = 0.1

    # Load balancing
    load_balance_loss_weight: float = 0.01
    capacity_factor: float = 1.25

    # Caching
    use_routing_cache: bool = True
    cache_size: int = 1024

    # Training
    router_lr: float = 1e-4
    router_weight_decay: float = 0.01


@dataclass
class RoutingResult:
    """Result of routing computation."""

    expert_indices: torch.Tensor  # (batch, top_k) - selected expert indices
    expert_weights: torch.Tensor  # (batch, top_k) - combination weights
    routing_logits: torch.Tensor  # (batch, num_experts) - raw logits
    aux_loss: float = 0.0  # Auxiliary loss for load balancing


class BaseRouter(ABC, nn.Module):
    """Abstract base class for expert routers.

    Routes inputs to appropriate LoRA experts.
    """

    def __init__(self, config: RouterConfig):
        """Initialize router.

        Args:
            config: Router configuration.
        """
        super().__init__()
        self.config = config

    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor,
        expert_mask: Optional[torch.Tensor] = None,
    ) -> RoutingResult:
        """Compute routing for input hidden states.

        Args:
            hidden_states: Input tensor (batch, seq_len, hidden_size).
            expert_mask: Optional mask for available experts.

        Returns:
            RoutingResult with selected experts and weights.
        """
        pass

    @abstractmethod
    def get_expert_indices(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Get top-k expert indices without full routing computation.

        Args:
            hidden_states: Input tensor.

        Returns:
            Expert indices tensor.
        """
        pass

    def compute_load_balance_loss(
        self,
        routing_logits: torch.Tensor,
        expert_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Compute auxiliary loss for load balancing.

        Encourages uniform expert utilization.

        Args:
            routing_logits: Raw routing logits.
            expert_indices: Selected expert indices.

        Returns:
            Load balance loss.
        """
        num_experts = routing_logits.shape[-1]
        batch_size = routing_logits.shape[0]

        # Compute expert frequency
        one_hot = torch.zeros_like(routing_logits)
        one_hot.scatter_(-1, expert_indices, 1.0)
        expert_freq = one_hot.mean(dim=0)  # (num_experts,)

        # Compute routing probability
        routing_probs = torch.softmax(routing_logits, dim=-1)
        avg_routing_prob = routing_probs.mean(dim=0)  # (num_experts,)

        # Load balance loss: minimize variance in expert usage
        loss = num_experts * torch.sum(expert_freq * avg_routing_prob)

        return loss * self.config.load_balance_loss_weight


class SimpleRouter(BaseRouter):
    """Simple linear router for baseline."""

    def __init__(self, config: RouterConfig):
        super().__init__(config)

        self.router = nn.Linear(config.hidden_size, config.num_experts)

    def forward(
        self,
        hidden_states: torch.Tensor,
        expert_mask: Optional[torch.Tensor] = None,
    ) -> RoutingResult:
        """Compute routing.

        Args:
            hidden_states: Input tensor (batch, seq_len, hidden_size).
            expert_mask: Optional expert availability mask.

        Returns:
            Routing result.
        """
        # Pool over sequence if needed
        if hidden_states.dim() == 3:
            hidden_states = hidden_states.mean(dim=1)  # (batch, hidden_size)

        # Compute routing logits
        logits = self.router(hidden_states)  # (batch, num_experts)

        # Apply mask if provided
        if expert_mask is not None:
            logits = logits.masked_fill(~expert_mask, float("-inf"))

        # Softmax and top-k
        probs = torch.softmax(logits, dim=-1)
        weights, indices = torch.topk(probs, self.config.top_k, dim=-1)

        # Normalize weights
        weights = weights / weights.sum(dim=-1, keepdim=True)

        # Compute load balance loss
        aux_loss = self.compute_load_balance_loss(logits, indices)

        return RoutingResult(
            expert_indices=indices,
            expert_weights=weights,
            routing_logits=logits,
            aux_loss=aux_loss.item(),
        )

    def get_expert_indices(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Get top-k expert indices.

        Args:
            hidden_states: Input tensor.

        Returns:
            Expert indices.
        """
        if hidden_states.dim() == 3:
            hidden_states = hidden_states.mean(dim=1)

        logits = self.router(hidden_states)
        _, indices = torch.topk(logits, self.config.top_k, dim=-1)
        return indices


class ExpertEmbeddings(nn.Module):
    """Learnable embeddings for experts."""

    def __init__(
        self,
        num_experts: int,
        embedding_dim: int,
    ):
        super().__init__()
        self.embeddings = nn.Embedding(num_experts, embedding_dim)

        # Initialize with small values
        nn.init.normal_(self.embeddings.weight, std=0.01)

    def forward(self, expert_ids: torch.Tensor) -> torch.Tensor:
        """Get embeddings for expert IDs.

        Args:
            expert_ids: Expert ID tensor.

        Returns:
            Expert embeddings.
        """
        return self.embeddings(expert_ids)

    def get_all(self) -> torch.Tensor:
        """Get all expert embeddings.

        Returns:
            All embeddings (num_experts, embedding_dim).
        """
        return self.embeddings.weight


class DomainClassifier(nn.Module):
    """Classifies input into domains for hierarchical routing."""

    def __init__(
        self,
        hidden_size: int,
        num_domains: int,
        hidden_dim: int = 256,
    ):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_domains),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Classify input domain.

        Args:
            hidden_states: Input tensor (batch, hidden_size).

        Returns:
            Domain logits (batch, num_domains).
        """
        return self.classifier(hidden_states)

    def predict(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Predict domain indices.

        Args:
            hidden_states: Input tensor.

        Returns:
            Domain indices (batch,).
        """
        logits = self.forward(hidden_states)
        return logits.argmax(dim=-1)
