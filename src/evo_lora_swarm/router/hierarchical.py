"""
Hierarchical Router for LoRA Expert Selection.

Implements 3-level hierarchical routing:
1. Domain Router: Selects high-level domain (locomotion, coding, reasoning, etc.)
2. Task Router: Selects task cluster within domain
3. Expert Router: Selects top-k experts within task cluster
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
import logging

from .base import BaseRouter, RouterConfig, RoutingResult, DomainClassifier

logger = logging.getLogger(__name__)


@dataclass
class HierarchicalRouterConfig(RouterConfig):
    """Configuration for hierarchical routing."""

    # Domain level
    num_domains: int = 6  # locomotion, manipulation, games, coding, reasoning, general
    domain_hidden_dim: int = 256

    # Task level
    tasks_per_domain: int = 20  # Task clusters per domain
    task_hidden_dim: int = 256

    # Expert level (per task cluster)
    experts_per_task: int = 100  # Experts per task cluster
    expert_hidden_dim: int = 128

    # Routing strategy
    use_soft_routing: bool = True  # Soft vs hard domain selection
    temperature: float = 1.0  # Softmax temperature

    # Specialization
    domain_specialization_weight: float = 0.1  # Loss for domain specialization

    def __post_init__(self):
        # Total experts = domains * tasks_per_domain * experts_per_task
        self.num_experts = self.num_domains * self.tasks_per_domain * self.experts_per_task


class DomainRouter(nn.Module):
    """First level: routes to high-level domains."""

    def __init__(
        self,
        hidden_size: int,
        num_domains: int,
        hidden_dim: int = 256,
    ):
        super().__init__()

        self.num_domains = num_domains

        self.router = nn.Sequential(
            nn.Linear(hidden_size, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_domains),
        )

        # Domain embeddings for interpretability
        self.domain_embeddings = nn.Embedding(num_domains, hidden_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Route to domains.

        Args:
            hidden_states: Input (batch, hidden_size).
            temperature: Softmax temperature.

        Returns:
            Tuple of (domain_weights, domain_logits).
        """
        logits = self.router(hidden_states)  # (batch, num_domains)
        weights = F.softmax(logits / temperature, dim=-1)
        return weights, logits


class TaskRouter(nn.Module):
    """Second level: routes to task clusters within each domain."""

    def __init__(
        self,
        hidden_size: int,
        num_domains: int,
        tasks_per_domain: int,
        hidden_dim: int = 256,
    ):
        super().__init__()

        self.num_domains = num_domains
        self.tasks_per_domain = tasks_per_domain

        # Separate router for each domain
        self.routers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, tasks_per_domain),
            )
            for _ in range(num_domains)
        ])

    def forward(
        self,
        hidden_states: torch.Tensor,
        domain_idx: torch.Tensor,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Route to tasks within selected domain.

        Args:
            hidden_states: Input (batch, hidden_size).
            domain_idx: Domain indices (batch,).
            temperature: Softmax temperature.

        Returns:
            Tuple of (task_weights, task_logits).
        """
        batch_size = hidden_states.shape[0]
        device = hidden_states.device

        # Compute logits for all domains
        all_logits = torch.stack([
            router(hidden_states) for router in self.routers
        ], dim=1)  # (batch, num_domains, tasks_per_domain)

        # Select appropriate domain's logits for each sample
        batch_indices = torch.arange(batch_size, device=device)
        logits = all_logits[batch_indices, domain_idx]  # (batch, tasks_per_domain)

        weights = F.softmax(logits / temperature, dim=-1)
        return weights, logits


class ExpertRouter(nn.Module):
    """Third level: selects top-k experts within task cluster."""

    def __init__(
        self,
        hidden_size: int,
        num_domains: int,
        tasks_per_domain: int,
        experts_per_task: int,
        hidden_dim: int = 128,
        top_k: int = 8,
    ):
        super().__init__()

        self.num_domains = num_domains
        self.tasks_per_domain = tasks_per_domain
        self.experts_per_task = experts_per_task
        self.top_k = top_k

        # Total task clusters
        num_tasks = num_domains * tasks_per_domain

        # Router network (shared with task-specific projections)
        self.shared_encoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # Expert scoring for each task cluster
        self.expert_scorers = nn.Linear(hidden_dim, num_tasks * experts_per_task)

    def forward(
        self,
        hidden_states: torch.Tensor,
        domain_idx: torch.Tensor,
        task_idx: torch.Tensor,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select top-k experts within task cluster.

        Args:
            hidden_states: Input (batch, hidden_size).
            domain_idx: Domain indices (batch,).
            task_idx: Task indices (batch,).
            temperature: Softmax temperature.

        Returns:
            Tuple of (expert_weights, expert_indices, expert_logits).
        """
        batch_size = hidden_states.shape[0]
        device = hidden_states.device

        # Encode input
        encoded = self.shared_encoder(hidden_states)  # (batch, hidden_dim)

        # Get all expert scores
        all_scores = self.expert_scorers(encoded)  # (batch, num_tasks * experts_per_task)
        all_scores = all_scores.view(
            batch_size,
            self.num_domains * self.tasks_per_domain,
            self.experts_per_task,
        )  # (batch, num_tasks, experts_per_task)

        # Compute global task index
        task_global_idx = domain_idx * self.tasks_per_domain + task_idx

        # Select scores for relevant task cluster
        batch_indices = torch.arange(batch_size, device=device)
        logits = all_scores[batch_indices, task_global_idx]  # (batch, experts_per_task)

        # Top-k selection
        probs = F.softmax(logits / temperature, dim=-1)
        weights, local_indices = torch.topk(probs, self.top_k, dim=-1)  # (batch, top_k)

        # Normalize weights
        weights = weights / weights.sum(dim=-1, keepdim=True)

        # Convert to global expert indices
        base_idx = task_global_idx * self.experts_per_task  # (batch,)
        global_indices = base_idx.unsqueeze(-1) + local_indices  # (batch, top_k)

        return weights, global_indices, logits


class HierarchicalRouter(BaseRouter):
    """3-level hierarchical router for large expert pools.

    Efficiently routes to experts through:
    1. Domain selection (soft or hard)
    2. Task cluster selection
    3. Top-k expert selection
    """

    def __init__(self, config: HierarchicalRouterConfig):
        super().__init__(config)
        self.config: HierarchicalRouterConfig = config

        # Level 1: Domain router
        self.domain_router = DomainRouter(
            hidden_size=config.hidden_size,
            num_domains=config.num_domains,
            hidden_dim=config.domain_hidden_dim,
        )

        # Level 2: Task router
        self.task_router = TaskRouter(
            hidden_size=config.hidden_size,
            num_domains=config.num_domains,
            tasks_per_domain=config.tasks_per_domain,
            hidden_dim=config.task_hidden_dim,
        )

        # Level 3: Expert router
        self.expert_router = ExpertRouter(
            hidden_size=config.hidden_size,
            num_domains=config.num_domains,
            tasks_per_domain=config.tasks_per_domain,
            experts_per_task=config.experts_per_task,
            hidden_dim=config.expert_hidden_dim,
            top_k=config.top_k,
        )

        # Domain labels for supervised training
        self.domain_names = [
            "locomotion", "manipulation", "games",
            "coding", "reasoning", "general",
        ]

    def forward(
        self,
        hidden_states: torch.Tensor,
        expert_mask: Optional[torch.Tensor] = None,
        domain_labels: Optional[torch.Tensor] = None,
    ) -> RoutingResult:
        """Compute hierarchical routing.

        Args:
            hidden_states: Input tensor (batch, seq_len, hidden_size) or (batch, hidden_size).
            expert_mask: Optional mask for available experts.
            domain_labels: Optional domain labels for supervised routing.

        Returns:
            RoutingResult with selected experts and weights.
        """
        # Pool over sequence if needed
        if hidden_states.dim() == 3:
            hidden_states = hidden_states.mean(dim=1)  # (batch, hidden_size)

        batch_size = hidden_states.shape[0]
        device = hidden_states.device

        # Level 1: Domain routing
        domain_weights, domain_logits = self.domain_router(
            hidden_states, self.config.temperature
        )

        if self.config.use_soft_routing:
            # Soft routing: weighted combination over domains
            # For simplicity, we still select top domain for task/expert routing
            domain_idx = domain_logits.argmax(dim=-1)
        else:
            # Hard routing
            domain_idx = domain_logits.argmax(dim=-1)

        # Level 2: Task routing
        task_weights, task_logits = self.task_router(
            hidden_states, domain_idx, self.config.temperature
        )
        task_idx = task_logits.argmax(dim=-1)

        # Level 3: Expert routing
        expert_weights, expert_indices, expert_logits = self.expert_router(
            hidden_states, domain_idx, task_idx, self.config.temperature
        )

        # Compute auxiliary losses
        aux_loss = self._compute_aux_loss(
            domain_logits, task_logits, expert_logits,
            domain_idx, task_idx, expert_indices,
            domain_labels,
        )

        # Build full routing logits (for analysis)
        # This is a simplified version - full logits would be very large
        routing_logits = torch.zeros(
            batch_size, self.config.num_experts, device=device
        )
        routing_logits.scatter_(1, expert_indices, expert_weights)

        return RoutingResult(
            expert_indices=expert_indices,
            expert_weights=expert_weights,
            routing_logits=routing_logits,
            aux_loss=aux_loss,
        )

    def get_expert_indices(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Get top-k expert indices.

        Args:
            hidden_states: Input tensor.

        Returns:
            Expert indices (batch, top_k).
        """
        result = self.forward(hidden_states)
        return result.expert_indices

    def _compute_aux_loss(
        self,
        domain_logits: torch.Tensor,
        task_logits: torch.Tensor,
        expert_logits: torch.Tensor,
        domain_idx: torch.Tensor,
        task_idx: torch.Tensor,
        expert_indices: torch.Tensor,
        domain_labels: Optional[torch.Tensor] = None,
    ) -> float:
        """Compute auxiliary loss for training.

        Args:
            domain_logits: Domain routing logits.
            task_logits: Task routing logits.
            expert_logits: Expert routing logits.
            domain_idx: Selected domain indices.
            task_idx: Selected task indices.
            expert_indices: Selected expert indices.
            domain_labels: Optional supervised domain labels.

        Returns:
            Total auxiliary loss.
        """
        total_loss = 0.0

        # Load balance loss for experts
        expert_lb_loss = self.compute_load_balance_loss(
            expert_logits, expert_indices[:, :1]  # Just first expert for simplicity
        )
        total_loss += expert_lb_loss.item()

        # Domain classification loss if labels provided
        if domain_labels is not None:
            domain_loss = F.cross_entropy(domain_logits, domain_labels)
            total_loss += self.config.domain_specialization_weight * domain_loss.item()

        return total_loss

    def route_with_domain(
        self,
        hidden_states: torch.Tensor,
        domain: str,
    ) -> RoutingResult:
        """Route with specified domain (bypassing domain router).

        Args:
            hidden_states: Input tensor.
            domain: Domain name.

        Returns:
            Routing result.
        """
        if hidden_states.dim() == 3:
            hidden_states = hidden_states.mean(dim=1)

        batch_size = hidden_states.shape[0]
        device = hidden_states.device

        # Get domain index
        domain_idx = torch.full(
            (batch_size,),
            self.domain_names.index(domain),
            device=device,
            dtype=torch.long,
        )

        # Task routing
        task_weights, task_logits = self.task_router(
            hidden_states, domain_idx, self.config.temperature
        )
        task_idx = task_logits.argmax(dim=-1)

        # Expert routing
        expert_weights, expert_indices, expert_logits = self.expert_router(
            hidden_states, domain_idx, task_idx, self.config.temperature
        )

        # Build routing logits
        routing_logits = torch.zeros(
            batch_size, self.config.num_experts, device=device
        )
        routing_logits.scatter_(1, expert_indices, expert_weights)

        return RoutingResult(
            expert_indices=expert_indices,
            expert_weights=expert_weights,
            routing_logits=routing_logits,
            aux_loss=0.0,
        )

    def get_routing_stats(self) -> Dict[str, Any]:
        """Get routing statistics.

        Returns:
            Statistics dictionary.
        """
        return {
            "num_domains": self.config.num_domains,
            "tasks_per_domain": self.config.tasks_per_domain,
            "experts_per_task": self.config.experts_per_task,
            "top_k": self.config.top_k,
            "total_experts": self.config.num_experts,
        }
