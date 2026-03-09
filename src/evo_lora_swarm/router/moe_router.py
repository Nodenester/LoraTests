"""
Mixture of Experts Router.

Per-layer MoE routing for fine-grained expert selection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import logging

from .base import BaseRouter, RouterConfig, RoutingResult

logger = logging.getLogger(__name__)


@dataclass
class MoERouterConfig(RouterConfig):
    """Configuration for MoE routing."""

    # Per-layer routing
    per_layer_routing: bool = True
    num_layers: int = 32

    # Noisy top-k
    use_noisy_gating: bool = True
    noise_std: float = 1.0

    # Expert capacity
    expert_capacity: Optional[int] = None  # Max tokens per expert
    drop_tokens: bool = False  # Drop tokens when capacity exceeded

    # Auxiliary losses
    z_loss_weight: float = 0.001  # For numerical stability
    importance_loss_weight: float = 0.01  # For expert importance balance


class TopKRouter(BaseRouter):
    """Standard top-k MoE router with noisy gating."""

    def __init__(self, config: MoERouterConfig):
        super().__init__(config)
        self.config: MoERouterConfig = config

        # Router network
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)

        # Noise for exploration (only used in training)
        if config.use_noisy_gating:
            self.noise_gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)

        # Initialize with small values
        nn.init.normal_(self.gate.weight, std=0.01)

    def forward(
        self,
        hidden_states: torch.Tensor,
        expert_mask: Optional[torch.Tensor] = None,
    ) -> RoutingResult:
        """Compute top-k routing with optional noisy gating.

        Args:
            hidden_states: Input tensor (batch, seq_len, hidden_size) or (batch, hidden_size).
            expert_mask: Optional mask for available experts.

        Returns:
            Routing result.
        """
        original_shape = hidden_states.shape

        # Flatten if needed
        if hidden_states.dim() == 3:
            batch, seq_len, hidden = hidden_states.shape
            hidden_states = hidden_states.view(-1, hidden)
        else:
            seq_len = 1

        # Compute routing logits
        logits = self.gate(hidden_states)  # (batch*seq, num_experts)

        # Add noise during training
        if self.training and self.config.use_noisy_gating:
            noise = torch.randn_like(logits) * F.softplus(self.noise_gate(hidden_states))
            logits = logits + noise * self.config.noise_std

        # Apply expert mask
        if expert_mask is not None:
            if expert_mask.dim() == 1:
                expert_mask = expert_mask.unsqueeze(0).expand_as(logits)
            logits = logits.masked_fill(~expert_mask, float("-inf"))

        # Top-k selection
        top_k = min(self.config.top_k, self.config.num_experts)
        weights, indices = self._compute_top_k(logits, top_k)

        # Compute auxiliary losses
        aux_loss = self._compute_aux_losses(logits, weights, indices)

        return RoutingResult(
            expert_indices=indices,
            expert_weights=weights,
            routing_logits=logits,
            aux_loss=aux_loss,
        )

    def get_expert_indices(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Get top-k expert indices.

        Args:
            hidden_states: Input tensor.

        Returns:
            Expert indices.
        """
        if hidden_states.dim() == 3:
            hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        logits = self.gate(hidden_states)
        _, indices = torch.topk(logits, self.config.top_k, dim=-1)
        return indices

    def _compute_top_k(
        self,
        logits: torch.Tensor,
        k: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute top-k with normalized weights.

        Args:
            logits: Routing logits.
            k: Number of experts.

        Returns:
            Tuple of (weights, indices).
        """
        # Get top-k indices and logits
        top_logits, indices = torch.topk(logits, k, dim=-1)

        # Softmax over top-k for weights
        weights = F.softmax(top_logits, dim=-1)

        return weights, indices

    def _compute_aux_losses(
        self,
        logits: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
    ) -> float:
        """Compute auxiliary losses.

        Args:
            logits: Full routing logits.
            weights: Top-k weights.
            indices: Top-k indices.

        Returns:
            Total auxiliary loss.
        """
        total_loss = 0.0

        # Z-loss for numerical stability
        if self.config.z_loss_weight > 0:
            z_loss = torch.logsumexp(logits, dim=-1).mean()
            total_loss += self.config.z_loss_weight * z_loss.item()

        # Load balance loss
        lb_loss = self.compute_load_balance_loss(logits, indices)
        total_loss += lb_loss.item()

        return total_loss


class MoERouter(nn.Module):
    """Per-layer MoE routing for the full model."""

    def __init__(self, config: MoERouterConfig):
        super().__init__()
        self.config = config

        if config.per_layer_routing:
            # Separate router per layer
            self.routers = nn.ModuleList([
                TopKRouter(config) for _ in range(config.num_layers)
            ])
        else:
            # Shared router across layers
            self.shared_router = TopKRouter(config)
            self.routers = [self.shared_router] * config.num_layers

    def forward(
        self,
        hidden_states: torch.Tensor,
        layer_idx: int,
        expert_mask: Optional[torch.Tensor] = None,
    ) -> RoutingResult:
        """Route for a specific layer.

        Args:
            hidden_states: Input tensor.
            layer_idx: Layer index.
            expert_mask: Optional expert mask.

        Returns:
            Routing result for this layer.
        """
        router = self.routers[layer_idx] if self.config.per_layer_routing else self.shared_router
        return router(hidden_states, expert_mask)

    def get_all_routing(
        self,
        hidden_states_per_layer: List[torch.Tensor],
        expert_mask: Optional[torch.Tensor] = None,
    ) -> List[RoutingResult]:
        """Get routing for all layers.

        Args:
            hidden_states_per_layer: List of hidden states per layer.
            expert_mask: Optional expert mask.

        Returns:
            List of routing results.
        """
        results = []
        for layer_idx, hidden_states in enumerate(hidden_states_per_layer):
            result = self.forward(hidden_states, layer_idx, expert_mask)
            results.append(result)
        return results


class SwitchRouter(BaseRouter):
    """Switch Transformer style routing (top-1 with capacity)."""

    def __init__(self, config: MoERouterConfig):
        super().__init__(config)
        self.config: MoERouterConfig = config

        # Always use top-1
        self.config.top_k = 1

        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        nn.init.normal_(self.gate.weight, std=0.01)

        # Expert capacity
        if config.expert_capacity is None:
            # Default: capacity_factor * (tokens / num_experts)
            self.compute_capacity = True
        else:
            self.compute_capacity = False
            self.capacity = config.expert_capacity

    def forward(
        self,
        hidden_states: torch.Tensor,
        expert_mask: Optional[torch.Tensor] = None,
    ) -> RoutingResult:
        """Compute switch routing.

        Args:
            hidden_states: Input tensor.
            expert_mask: Optional expert mask.

        Returns:
            Routing result.
        """
        if hidden_states.dim() == 3:
            batch, seq_len, hidden = hidden_states.shape
            hidden_states = hidden_states.view(-1, hidden)
            num_tokens = batch * seq_len
        else:
            num_tokens = hidden_states.shape[0]

        # Compute routing logits
        logits = self.gate(hidden_states)

        if expert_mask is not None:
            if expert_mask.dim() == 1:
                expert_mask = expert_mask.unsqueeze(0).expand_as(logits)
            logits = logits.masked_fill(~expert_mask, float("-inf"))

        # Softmax
        probs = F.softmax(logits, dim=-1)

        # Top-1 selection
        weights, indices = probs.max(dim=-1, keepdim=True)

        # Apply capacity constraint if needed
        if self.config.drop_tokens:
            capacity = self._get_capacity(num_tokens)
            weights, indices = self._apply_capacity(weights, indices, capacity)

        aux_loss = self.compute_load_balance_loss(logits, indices)

        return RoutingResult(
            expert_indices=indices,
            expert_weights=weights,
            routing_logits=logits,
            aux_loss=aux_loss.item(),
        )

    def get_expert_indices(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Get top-1 expert indices."""
        if hidden_states.dim() == 3:
            hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        logits = self.gate(hidden_states)
        indices = logits.argmax(dim=-1, keepdim=True)
        return indices

    def _get_capacity(self, num_tokens: int) -> int:
        """Compute expert capacity.

        Args:
            num_tokens: Total number of tokens.

        Returns:
            Capacity per expert.
        """
        if self.compute_capacity:
            return int(self.config.capacity_factor * num_tokens / self.config.num_experts)
        return self.capacity

    def _apply_capacity(
        self,
        weights: torch.Tensor,
        indices: torch.Tensor,
        capacity: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply capacity constraint, dropping excess tokens.

        Args:
            weights: Routing weights.
            indices: Expert indices.
            capacity: Max tokens per expert.

        Returns:
            Masked weights and indices.
        """
        device = indices.device
        num_experts = self.config.num_experts

        # Count tokens per expert
        expert_counts = torch.zeros(num_experts, device=device, dtype=torch.long)
        flat_indices = indices.flatten()

        for idx in range(len(flat_indices)):
            expert_id = flat_indices[idx].item()
            if expert_counts[expert_id] < capacity:
                expert_counts[expert_id] += 1
            else:
                # Drop this token (set weight to 0)
                weights.view(-1)[idx] = 0.0

        return weights, indices
