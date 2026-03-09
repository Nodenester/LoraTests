"""
Router Training for LoRA Expert Selection.

Trains the routing network to select appropriate experts
based on task performance.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Callable
from collections import defaultdict
import logging
import numpy as np

from .base import BaseRouter, RouterConfig, RoutingResult
from .hierarchical import HierarchicalRouter, HierarchicalRouterConfig
from ..models.lora_pool import LoRAExpert

logger = logging.getLogger(__name__)


@dataclass
class RouterTrainingConfig:
    """Configuration for router training."""

    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_steps: int = 50000

    # Batch settings
    batch_size: int = 64
    accumulation_steps: int = 1

    # Loss weights
    performance_loss_weight: float = 1.0
    diversity_loss_weight: float = 0.1
    load_balance_loss_weight: float = 0.01

    # Data collection
    min_samples_per_expert: int = 10
    performance_ema_alpha: float = 0.1

    # Logging
    log_interval: int = 100
    eval_interval: int = 1000


class RoutingDataset(Dataset):
    """Dataset of (hidden_state, expert_performance) pairs."""

    def __init__(self, max_size: int = 100000):
        self.max_size = max_size
        self.data: List[Dict[str, torch.Tensor]] = []

    def add_sample(
        self,
        hidden_state: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_performances: torch.Tensor,
        domain: Optional[str] = None,
    ) -> None:
        """Add a sample to the dataset.

        Args:
            hidden_state: Input hidden state.
            expert_indices: Indices of evaluated experts.
            expert_performances: Performance scores.
            domain: Optional domain label.
        """
        sample = {
            "hidden_state": hidden_state.cpu(),
            "expert_indices": expert_indices.cpu(),
            "expert_performances": expert_performances.cpu(),
        }

        if domain is not None:
            sample["domain"] = domain

        self.data.append(sample)

        # Evict old samples if over capacity
        if len(self.data) > self.max_size:
            self.data.pop(0)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.data[idx]


def collate_routing_batch(
    batch: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Collate routing samples into a batch.

    Args:
        batch: List of samples.

    Returns:
        Batched tensors.
    """
    hidden_states = torch.stack([s["hidden_state"] for s in batch])
    expert_indices = torch.stack([s["expert_indices"] for s in batch])
    expert_performances = torch.stack([s["expert_performances"] for s in batch])

    result = {
        "hidden_states": hidden_states,
        "expert_indices": expert_indices,
        "expert_performances": expert_performances,
    }

    if "domain" in batch[0]:
        domains = [s["domain"] for s in batch]
        result["domains"] = domains

    return result


class RouterTrainer:
    """Trains routing network based on expert performance data."""

    def __init__(
        self,
        router: BaseRouter,
        config: RouterTrainingConfig,
        device: torch.device = torch.device("cuda:0"),
    ):
        """Initialize router trainer.

        Args:
            router: Router network to train.
            config: Training configuration.
            device: Training device.
        """
        self.router = router
        self.config = config
        self.device = device

        # Move router to device
        self.router.to(device)

        # Optimizer
        self.optimizer = optim.AdamW(
            router.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.max_steps,
        )

        # Dataset for training data
        self.dataset = RoutingDataset()

        # Expert performance tracking
        self.expert_performances: Dict[int, List[float]] = defaultdict(list)
        self.expert_ema_performance: Dict[int, float] = {}

        # Training state
        self.step = 0
        self.total_loss = 0.0

    def add_experience(
        self,
        hidden_states: torch.Tensor,
        expert: LoRAExpert,
        performance: float,
    ) -> None:
        """Add experience from expert evaluation.

        Args:
            hidden_states: Hidden states used for routing.
            expert: Evaluated expert.
            performance: Performance score.
        """
        # Track expert performance
        expert_idx = hash(expert.id) % self.router.config.num_experts
        self.expert_performances[expert_idx].append(performance)

        # Update EMA
        alpha = self.config.performance_ema_alpha
        if expert_idx in self.expert_ema_performance:
            self.expert_ema_performance[expert_idx] = (
                (1 - alpha) * self.expert_ema_performance[expert_idx] +
                alpha * performance
            )
        else:
            self.expert_ema_performance[expert_idx] = performance

        # Add to dataset if we have enough samples
        if len(self.expert_performances[expert_idx]) >= self.config.min_samples_per_expert:
            # Create training sample
            expert_indices = torch.tensor([expert_idx])
            expert_perf = torch.tensor([self.expert_ema_performance[expert_idx]])

            self.dataset.add_sample(
                hidden_states.mean(dim=0) if hidden_states.dim() > 1 else hidden_states,
                expert_indices,
                expert_perf,
                expert.config.domain,
            )

    def train_step(self) -> Dict[str, float]:
        """Perform a single training step.

        Returns:
            Dictionary of loss components.
        """
        if len(self.dataset) < self.config.batch_size:
            return {"loss": 0.0, "skipped": True}

        self.router.train()

        # Sample batch
        indices = np.random.choice(
            len(self.dataset),
            size=self.config.batch_size,
            replace=False,
        )
        batch = [self.dataset[i] for i in indices]
        batch = collate_routing_batch(batch)

        # Move to device
        hidden_states = batch["hidden_states"].to(self.device)
        target_indices = batch["expert_indices"].to(self.device)
        target_performances = batch["expert_performances"].to(self.device)

        # Forward pass
        routing_result = self.router(hidden_states)

        # Compute losses
        losses = self._compute_losses(
            routing_result,
            target_indices,
            target_performances,
        )

        # Backward pass
        total_loss = losses["total"]
        total_loss.backward()

        # Gradient accumulation
        if (self.step + 1) % self.config.accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(self.router.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

        self.step += 1
        self.total_loss += total_loss.item()

        return {k: v.item() if torch.is_tensor(v) else v for k, v in losses.items()}

    def _compute_losses(
        self,
        routing_result: RoutingResult,
        target_indices: torch.Tensor,
        target_performances: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute training losses.

        Args:
            routing_result: Router output.
            target_indices: Target expert indices.
            target_performances: Target performances.

        Returns:
            Dictionary of loss components.
        """
        losses = {}

        # Performance prediction loss
        # Encourage routing to high-performing experts
        selected_indices = routing_result.expert_indices  # (batch, top_k)
        routing_logits = routing_result.routing_logits  # (batch, num_experts)

        # For each target expert, get routing probability
        batch_size = target_indices.shape[0]
        target_logits = routing_logits.gather(1, target_indices)  # (batch, 1)

        # Weight by performance (higher performance = more important to route correctly)
        performance_loss = -target_logits.squeeze(-1) * target_performances.squeeze(-1)
        performance_loss = performance_loss.mean()
        losses["performance"] = performance_loss

        # Diversity loss: encourage routing to diverse experts
        routing_probs = torch.softmax(routing_logits, dim=-1)
        entropy = -(routing_probs * torch.log(routing_probs + 1e-8)).sum(dim=-1).mean()
        diversity_loss = -entropy  # Maximize entropy
        losses["diversity"] = diversity_loss

        # Load balance loss from router
        losses["load_balance"] = torch.tensor(routing_result.aux_loss, device=self.device)

        # Total loss
        total = (
            self.config.performance_loss_weight * performance_loss +
            self.config.diversity_loss_weight * diversity_loss +
            self.config.load_balance_loss_weight * routing_result.aux_loss
        )
        losses["total"] = total

        return losses

    def train(
        self,
        num_steps: Optional[int] = None,
        callback: Optional[Callable] = None,
    ) -> Dict[str, Any]:
        """Run full training loop.

        Args:
            num_steps: Number of steps (uses config if None).
            callback: Optional callback per step.

        Returns:
            Training statistics.
        """
        num_steps = num_steps or self.config.max_steps
        stats = {
            "losses": [],
            "learning_rates": [],
        }

        for _ in range(num_steps):
            step_stats = self.train_step()
            stats["losses"].append(step_stats.get("total", 0.0))
            stats["learning_rates"].append(self.scheduler.get_last_lr()[0])

            if callback:
                callback(self.step, step_stats)

            # Logging
            if self.step % self.config.log_interval == 0:
                avg_loss = self.total_loss / max(self.step, 1)
                logger.info(
                    f"Router training step {self.step}: "
                    f"loss={avg_loss:.4f}, "
                    f"lr={stats['learning_rates'][-1]:.2e}"
                )

        return stats

    def evaluate(
        self,
        eval_data: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, float]:
        """Evaluate router on held-out data.

        Args:
            eval_data: Evaluation samples.

        Returns:
            Evaluation metrics.
        """
        self.router.eval()

        total_correct = 0
        total_samples = 0
        total_performance_gap = 0.0

        with torch.no_grad():
            for sample in eval_data:
                hidden_states = sample["hidden_states"].to(self.device)
                target_indices = sample["expert_indices"].to(self.device)
                target_performances = sample["expert_performances"].to(self.device)

                routing_result = self.router(hidden_states)

                # Check if target expert is in top-k
                selected = routing_result.expert_indices
                for i in range(selected.shape[0]):
                    if target_indices[i] in selected[i]:
                        total_correct += 1
                    total_samples += 1

                # Performance gap: selected vs best
                best_perf = target_performances.max().item()
                # Approximate selected performance
                selected_mask = torch.zeros_like(routing_result.routing_logits)
                selected_mask.scatter_(1, selected, 1.0)
                avg_selected_perf = (selected_mask * target_performances).sum() / selected.shape[1]
                total_performance_gap += (best_perf - avg_selected_perf)

        accuracy = total_correct / max(total_samples, 1)
        avg_gap = total_performance_gap / max(len(eval_data), 1)

        return {
            "accuracy": accuracy,
            "performance_gap": avg_gap,
        }

    def save_checkpoint(self, path: str) -> None:
        """Save training checkpoint.

        Args:
            path: Checkpoint path.
        """
        checkpoint = {
            "router_state": self.router.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "step": self.step,
            "expert_ema_performance": dict(self.expert_ema_performance),
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved router checkpoint to {path}")

    def load_checkpoint(self, path: str) -> None:
        """Load training checkpoint.

        Args:
            path: Checkpoint path.
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.router.load_state_dict(checkpoint["router_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state"])
        self.step = checkpoint["step"]
        self.expert_ema_performance = checkpoint.get("expert_ema_performance", {})
        logger.info(f"Loaded router checkpoint from {path}")
