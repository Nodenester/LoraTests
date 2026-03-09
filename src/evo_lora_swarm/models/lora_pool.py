"""
LoRA Population Management for Evolutionary Training.

Manages a pool of 10,000+ LoRA experts with tiered storage:
- Hot: GPU memory (active experts)
- Warm: RAM (frequently used)
- Cold: SSD (archive)
"""

import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple, Set, Union
from pathlib import Path
import json
import uuid
import logging
import numpy as np
from collections import OrderedDict
import threading
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


@dataclass
class LoRAConfig:
    """Configuration for a single LoRA expert."""

    # Architecture
    rank: int = 1  # SMoRA uses rank-1 experts
    alpha: float = 1.0
    dropout: float = 0.0
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])

    # Initialization
    init_method: str = "kaiming"  # "kaiming", "xavier", "gaussian", "zero"
    init_scale: float = 0.01

    # Evolution metadata
    generation: int = 0
    parent_ids: List[str] = field(default_factory=list)
    domain: str = "general"  # locomotion, manipulation, coding, reasoning, etc.

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": self.rank,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "target_modules": self.target_modules,
            "init_method": self.init_method,
            "init_scale": self.init_scale,
            "generation": self.generation,
            "parent_ids": self.parent_ids,
            "domain": self.domain,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LoRAConfig":
        return cls(**d)


@dataclass
class LoRAExpert:
    """A single LoRA expert with weights and metadata."""

    id: str
    config: LoRAConfig
    weights: Dict[str, Dict[str, torch.Tensor]]  # {module_name: {A: tensor, B: tensor}}
    fitness: float = 0.0
    fitness_history: List[float] = field(default_factory=list)
    eval_count: int = 0
    last_used: float = 0.0  # Timestamp for LRU caching

    # Storage tier tracking
    tier: str = "cold"  # "hot", "warm", "cold"
    device: Optional[torch.device] = None

    def get_num_parameters(self) -> int:
        """Calculate total number of parameters."""
        total = 0
        for module_weights in self.weights.values():
            for tensor in module_weights.values():
                total += tensor.numel()
        return total

    def get_memory_bytes(self) -> int:
        """Calculate memory usage in bytes."""
        total = 0
        for module_weights in self.weights.values():
            for tensor in module_weights.values():
                total += tensor.element_size() * tensor.numel()
        return total

    def to_device(self, device: torch.device) -> "LoRAExpert":
        """Move weights to specified device."""
        for module_name in self.weights:
            for weight_name in self.weights[module_name]:
                self.weights[module_name][weight_name] = (
                    self.weights[module_name][weight_name].to(device)
                )
        self.device = device
        return self

    def to_cpu(self) -> "LoRAExpert":
        """Move weights to CPU."""
        return self.to_device(torch.device("cpu"))

    def clone(self) -> "LoRAExpert":
        """Create a deep copy of this expert."""
        new_weights = {}
        for module_name, module_weights in self.weights.items():
            new_weights[module_name] = {
                k: v.clone() for k, v in module_weights.items()
            }

        new_config = LoRAConfig(
            rank=self.config.rank,
            alpha=self.config.alpha,
            dropout=self.config.dropout,
            target_modules=list(self.config.target_modules),
            init_method=self.config.init_method,
            init_scale=self.config.init_scale,
            generation=self.config.generation,
            parent_ids=list(self.config.parent_ids),
            domain=self.config.domain,
        )

        return LoRAExpert(
            id=str(uuid.uuid4()),
            config=new_config,
            weights=new_weights,
            fitness=0.0,
            fitness_history=[],
            eval_count=0,
            last_used=0.0,
            tier=self.tier,
            device=self.device,
        )

    def save(self, path: Path) -> None:
        """Save expert to disk."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save weights
        weights_cpu = {}
        for module_name, module_weights in self.weights.items():
            weights_cpu[module_name] = {
                k: v.cpu() for k, v in module_weights.items()
            }
        torch.save(weights_cpu, path / "weights.pt")

        # Save metadata
        metadata = {
            "id": self.id,
            "config": self.config.to_dict(),
            "fitness": self.fitness,
            "fitness_history": self.fitness_history,
            "eval_count": self.eval_count,
        }
        with open(path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "LoRAExpert":
        """Load expert from disk."""
        path = Path(path)

        # Load weights
        weights = torch.load(path / "weights.pt", map_location="cpu")

        # Load metadata
        with open(path / "metadata.json", "r") as f:
            metadata = json.load(f)

        return cls(
            id=metadata["id"],
            config=LoRAConfig.from_dict(metadata["config"]),
            weights=weights,
            fitness=metadata.get("fitness", 0.0),
            fitness_history=metadata.get("fitness_history", []),
            eval_count=metadata.get("eval_count", 0),
            tier="cold",
            device=torch.device("cpu"),
        )


class LoRAPool:
    """
    Manages a population of LoRA experts with tiered storage.

    Supports:
    - Hot tier: Active experts on GPU (limited by VRAM)
    - Warm tier: Frequently used experts in RAM
    - Cold tier: Archive on SSD
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        target_modules: List[str],
        hot_capacity: int = 64,      # Max experts on GPU
        warm_capacity: int = 8000,   # Max experts in RAM
        storage_path: Optional[Path] = None,
        primary_device: torch.device = torch.device("cuda:0"),
        secondary_device: Optional[torch.device] = None,
    ):
        """Initialize the LoRA pool.

        Args:
            hidden_size: Hidden dimension of the base model.
            num_layers: Number of transformer layers.
            target_modules: List of module names to target.
            hot_capacity: Maximum experts to keep on GPU.
            warm_capacity: Maximum experts to keep in RAM.
            storage_path: Path for cold storage.
            primary_device: Primary GPU device.
            secondary_device: Secondary GPU device (if available).
        """
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.target_modules = target_modules
        self.hot_capacity = hot_capacity
        self.warm_capacity = warm_capacity
        self.storage_path = Path(storage_path) if storage_path else Path("./checkpoints/lora_pool")
        self.primary_device = primary_device
        self.secondary_device = secondary_device

        # Storage tiers
        self.hot: OrderedDict[str, LoRAExpert] = OrderedDict()  # LRU cache on GPU
        self.warm: OrderedDict[str, LoRAExpert] = OrderedDict()  # LRU cache in RAM
        self.cold_index: Set[str] = set()  # IDs of experts on disk

        # Thread safety
        self._lock = threading.RLock()

        # Async loading
        self._executor = ThreadPoolExecutor(max_workers=4)

        # Create storage directory
        self.storage_path.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"LoRAPool initialized: hot={hot_capacity}, warm={warm_capacity}, "
            f"modules={target_modules}"
        )

    def create_expert(
        self,
        config: Optional[LoRAConfig] = None,
        weights: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ) -> LoRAExpert:
        """Create a new LoRA expert.

        Args:
            config: LoRA configuration. Uses defaults if not provided.
            weights: Pre-initialized weights. Random init if not provided.

        Returns:
            New LoRAExpert instance.
        """
        config = config or LoRAConfig(target_modules=self.target_modules)
        expert_id = str(uuid.uuid4())

        if weights is None:
            weights = self._initialize_weights(config)

        expert = LoRAExpert(
            id=expert_id,
            config=config,
            weights=weights,
            tier="warm",
            device=torch.device("cpu"),
        )

        # Add to warm storage
        with self._lock:
            self._add_to_warm(expert)

        return expert

    def create_population(
        self,
        size: int,
        config: Optional[LoRAConfig] = None,
        domains: Optional[Dict[str, float]] = None,
    ) -> List[LoRAExpert]:
        """Create initial population of experts.

        Args:
            size: Number of experts to create.
            config: Base configuration.
            domains: Distribution of domains {domain: fraction}.

        Returns:
            List of created experts.
        """
        if domains is None:
            domains = {
                "locomotion": 0.15,
                "manipulation": 0.15,
                "games": 0.15,
                "coding": 0.20,
                "reasoning": 0.20,
                "general": 0.15,
            }

        config = config or LoRAConfig(target_modules=self.target_modules)
        experts = []

        # Distribute experts across domains
        domain_counts = {d: int(size * f) for d, f in domains.items()}

        # Adjust for rounding
        total = sum(domain_counts.values())
        if total < size:
            domain_counts["general"] += size - total

        for domain, count in domain_counts.items():
            for _ in range(count):
                expert_config = LoRAConfig(
                    rank=config.rank,
                    alpha=config.alpha,
                    dropout=config.dropout,
                    target_modules=config.target_modules,
                    init_method=config.init_method,
                    init_scale=config.init_scale,
                    generation=0,
                    domain=domain,
                )
                expert = self.create_expert(expert_config)
                experts.append(expert)

        logger.info(f"Created population of {len(experts)} experts across {len(domains)} domains")
        return experts

    def get_expert(self, expert_id: str, device: Optional[torch.device] = None) -> Optional[LoRAExpert]:
        """Get an expert by ID, loading from storage if needed.

        Args:
            expert_id: Expert ID.
            device: Target device. Uses primary device if not specified.

        Returns:
            Expert if found, None otherwise.
        """
        device = device or self.primary_device

        with self._lock:
            # Check hot tier
            if expert_id in self.hot:
                expert = self.hot[expert_id]
                self.hot.move_to_end(expert_id)  # Update LRU
                expert.last_used = self._get_timestamp()
                return expert

            # Check warm tier
            if expert_id in self.warm:
                expert = self.warm[expert_id]
                self._promote_to_hot(expert, device)
                return expert

            # Check cold tier
            if expert_id in self.cold_index:
                expert = self._load_from_cold(expert_id)
                if expert:
                    self._promote_to_hot(expert, device)
                return expert

        return None

    def get_batch(
        self,
        expert_ids: List[str],
        device: Optional[torch.device] = None,
    ) -> List[LoRAExpert]:
        """Get a batch of experts, loading as needed.

        Args:
            expert_ids: List of expert IDs.
            device: Target device.

        Returns:
            List of experts (may be shorter if some not found).
        """
        experts = []
        for eid in expert_ids:
            expert = self.get_expert(eid, device)
            if expert:
                experts.append(expert)
        return experts

    def update_fitness(
        self,
        expert_id: str,
        fitness: float,
        append_history: bool = True,
    ) -> None:
        """Update fitness score for an expert.

        Args:
            expert_id: Expert ID.
            fitness: New fitness score.
            append_history: Whether to append to fitness history.
        """
        expert = self._find_expert(expert_id)
        if expert:
            expert.fitness = fitness
            expert.eval_count += 1
            if append_history:
                expert.fitness_history.append(fitness)

    def select_top_k(
        self,
        k: int,
        domain: Optional[str] = None,
    ) -> List[LoRAExpert]:
        """Select top-k experts by fitness.

        Args:
            k: Number of experts to select.
            domain: Filter by domain if specified.

        Returns:
            List of top-k experts.
        """
        all_experts = self._get_all_experts()

        if domain:
            all_experts = [e for e in all_experts if e.config.domain == domain]

        sorted_experts = sorted(all_experts, key=lambda e: e.fitness, reverse=True)
        return sorted_experts[:k]

    def save_population(self, path: Optional[Path] = None) -> None:
        """Save entire population to disk.

        Args:
            path: Storage path. Uses default if not specified.
        """
        path = Path(path) if path else self.storage_path / "population"
        path.mkdir(parents=True, exist_ok=True)

        all_experts = self._get_all_experts()

        for expert in all_experts:
            expert.save(path / expert.id)

        # Save index
        index = {
            "expert_ids": [e.id for e in all_experts],
            "total_count": len(all_experts),
            "domains": list(set(e.config.domain for e in all_experts)),
        }
        with open(path / "index.json", "w") as f:
            json.dump(index, f, indent=2)

        logger.info(f"Saved {len(all_experts)} experts to {path}")

    def load_population(self, path: Optional[Path] = None) -> int:
        """Load population from disk.

        Args:
            path: Storage path. Uses default if not specified.

        Returns:
            Number of experts loaded.
        """
        path = Path(path) if path else self.storage_path / "population"

        if not path.exists():
            logger.warning(f"Population path not found: {path}")
            return 0

        # Load index
        with open(path / "index.json", "r") as f:
            index = json.load(f)

        loaded = 0
        for expert_id in index["expert_ids"]:
            expert_path = path / expert_id
            if expert_path.exists():
                expert = LoRAExpert.load(expert_path)
                self._add_to_warm(expert)
                loaded += 1

        logger.info(f"Loaded {loaded} experts from {path}")
        return loaded

    def get_stats(self) -> Dict[str, Any]:
        """Get pool statistics.

        Returns:
            Dictionary of statistics.
        """
        all_experts = self._get_all_experts()
        fitnesses = [e.fitness for e in all_experts]

        return {
            "total_experts": len(all_experts),
            "hot_count": len(self.hot),
            "warm_count": len(self.warm),
            "cold_count": len(self.cold_index),
            "mean_fitness": np.mean(fitnesses) if fitnesses else 0.0,
            "max_fitness": max(fitnesses) if fitnesses else 0.0,
            "min_fitness": min(fitnesses) if fitnesses else 0.0,
            "domains": self._get_domain_distribution(all_experts),
        }

    def _initialize_weights(self, config: LoRAConfig) -> Dict[str, Dict[str, torch.Tensor]]:
        """Initialize LoRA weights for all target modules and layers.

        Args:
            config: LoRA configuration.

        Returns:
            Dictionary of weights per module.
        """
        weights = {}

        for layer_idx in range(self.num_layers):
            for module in config.target_modules:
                module_name = f"layers.{layer_idx}.{module}"

                # Determine input/output dimensions based on module type
                if module in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                    in_dim = self.hidden_size
                    out_dim = self.hidden_size
                elif module in ["gate_proj", "up_proj"]:
                    in_dim = self.hidden_size
                    out_dim = self.hidden_size * 4  # Typical MLP expansion
                elif module == "down_proj":
                    in_dim = self.hidden_size * 4
                    out_dim = self.hidden_size
                else:
                    in_dim = self.hidden_size
                    out_dim = self.hidden_size

                # Initialize A and B matrices
                # B @ A gives the LoRA delta: (out_dim x rank) @ (rank x in_dim)
                A = self._init_tensor(
                    (config.rank, in_dim),
                    config.init_method,
                    config.init_scale,
                )
                B = torch.zeros(out_dim, config.rank)  # B starts at zero for stable init

                weights[module_name] = {"A": A, "B": B}

        return weights

    def _init_tensor(
        self,
        shape: Tuple[int, ...],
        method: str,
        scale: float,
    ) -> torch.Tensor:
        """Initialize a tensor with specified method.

        Args:
            shape: Tensor shape.
            method: Initialization method.
            scale: Scaling factor.

        Returns:
            Initialized tensor.
        """
        tensor = torch.empty(shape)

        if method == "kaiming":
            nn.init.kaiming_uniform_(tensor, a=np.sqrt(5))
            tensor *= scale
        elif method == "xavier":
            nn.init.xavier_uniform_(tensor)
            tensor *= scale
        elif method == "gaussian":
            nn.init.normal_(tensor, mean=0.0, std=scale)
        elif method == "zero":
            tensor.zero_()
        else:
            nn.init.kaiming_uniform_(tensor, a=np.sqrt(5))
            tensor *= scale

        return tensor

    def _add_to_hot(self, expert: LoRAExpert, device: torch.device) -> None:
        """Add expert to hot tier (GPU)."""
        # Evict if at capacity
        while len(self.hot) >= self.hot_capacity:
            oldest_id, oldest = self.hot.popitem(last=False)
            self._demote_to_warm(oldest)

        expert.to_device(device)
        expert.tier = "hot"
        expert.last_used = self._get_timestamp()
        self.hot[expert.id] = expert

    def _add_to_warm(self, expert: LoRAExpert) -> None:
        """Add expert to warm tier (RAM)."""
        # Evict if at capacity
        while len(self.warm) >= self.warm_capacity:
            oldest_id, oldest = self.warm.popitem(last=False)
            self._demote_to_cold(oldest)

        expert.to_cpu()
        expert.tier = "warm"
        self.warm[expert.id] = expert

    def _promote_to_hot(self, expert: LoRAExpert, device: torch.device) -> None:
        """Promote expert from warm/cold to hot tier."""
        # Remove from current tier
        if expert.id in self.warm:
            del self.warm[expert.id]

        self._add_to_hot(expert, device)

    def _demote_to_warm(self, expert: LoRAExpert) -> None:
        """Demote expert from hot to warm tier."""
        if expert.id in self.hot:
            del self.hot[expert.id]

        self._add_to_warm(expert)

    def _demote_to_cold(self, expert: LoRAExpert) -> None:
        """Demote expert from warm to cold tier (disk)."""
        if expert.id in self.warm:
            del self.warm[expert.id]

        # Save to disk
        expert.save(self.storage_path / "cold" / expert.id)
        self.cold_index.add(expert.id)
        expert.tier = "cold"

    def _load_from_cold(self, expert_id: str) -> Optional[LoRAExpert]:
        """Load expert from cold storage."""
        path = self.storage_path / "cold" / expert_id
        if path.exists():
            return LoRAExpert.load(path)
        return None

    def _find_expert(self, expert_id: str) -> Optional[LoRAExpert]:
        """Find expert in any tier without promoting."""
        if expert_id in self.hot:
            return self.hot[expert_id]
        if expert_id in self.warm:
            return self.warm[expert_id]
        return None

    def _get_all_experts(self) -> List[LoRAExpert]:
        """Get all experts from hot and warm tiers."""
        return list(self.hot.values()) + list(self.warm.values())

    def _get_domain_distribution(self, experts: List[LoRAExpert]) -> Dict[str, int]:
        """Get distribution of experts across domains."""
        distribution = {}
        for expert in experts:
            domain = expert.config.domain
            distribution[domain] = distribution.get(domain, 0) + 1
        return distribution

    def _get_timestamp(self) -> float:
        """Get current timestamp."""
        import time
        return time.time()

    def __len__(self) -> int:
        return len(self.hot) + len(self.warm) + len(self.cold_index)

    def __repr__(self) -> str:
        return f"LoRAPool(hot={len(self.hot)}, warm={len(self.warm)}, cold={len(self.cold_index)})"
