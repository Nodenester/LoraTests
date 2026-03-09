"""
Checkpointing for Training State.

Handles saving and loading of:
- Training state
- LoRA population
- Router weights
- Evolution state
"""

import torch
import json
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manages training checkpoints."""

    def __init__(
        self,
        checkpoint_dir: Path,
        keep_last_n: int = 5,
    ):
        """Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory for checkpoints.
            keep_last_n: Number of recent checkpoints to keep.
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.keep_last_n = keep_last_n

        # Create directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Track checkpoints
        self.checkpoints: List[Path] = []
        self._discover_existing_checkpoints()

    def _discover_existing_checkpoints(self) -> None:
        """Discover existing checkpoints in directory."""
        for path in sorted(self.checkpoint_dir.glob("checkpoint_*")):
            if path.is_dir():
                self.checkpoints.append(path)

    def save(
        self,
        state: Dict[str, Any],
        lora_pool: Any,
        router: Any,
        suffix: str = "",
    ) -> str:
        """Save a complete checkpoint.

        Args:
            state: Training state dictionary.
            lora_pool: LoRA population pool.
            router: Router network.
            suffix: Checkpoint name suffix.

        Returns:
            Path to saved checkpoint.
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"checkpoint_{timestamp}"
        if suffix:
            name += f"_{suffix}"

        checkpoint_path = self.checkpoint_dir / name
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving checkpoint to {checkpoint_path}")

        # Save training state
        state_path = checkpoint_path / "state.json"
        with open(state_path, "w") as f:
            # Convert non-serializable items
            serializable_state = self._make_serializable(state)
            json.dump(serializable_state, f, indent=2)

        # Save LoRA population
        if lora_pool is not None:
            population_path = checkpoint_path / "population"
            lora_pool.save_population(population_path)

        # Save router
        if router is not None:
            router_path = checkpoint_path / "router.pt"
            torch.save(router.state_dict(), router_path)

        # Track checkpoint
        self.checkpoints.append(checkpoint_path)

        # Cleanup old checkpoints
        self._cleanup_old_checkpoints()

        logger.info(f"Checkpoint saved: {checkpoint_path}")
        return str(checkpoint_path)

    def load(
        self,
        path: str,
        lora_pool: Any,
        router: Any,
    ) -> Dict[str, Any]:
        """Load a checkpoint.

        Args:
            path: Checkpoint path.
            lora_pool: LoRA pool to load into.
            router: Router to load into.

        Returns:
            Training state dictionary.
        """
        checkpoint_path = Path(path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        logger.info(f"Loading checkpoint from {checkpoint_path}")

        # Load training state
        state_path = checkpoint_path / "state.json"
        with open(state_path, "r") as f:
            state = json.load(f)

        # Load LoRA population
        if lora_pool is not None:
            population_path = checkpoint_path / "population"
            if population_path.exists():
                lora_pool.load_population(population_path)

        # Load router
        if router is not None:
            router_path = checkpoint_path / "router.pt"
            if router_path.exists():
                router.load_state_dict(torch.load(router_path))

        logger.info(f"Checkpoint loaded: {checkpoint_path}")
        return state

    def get_latest_checkpoint(self) -> Optional[Path]:
        """Get the most recent checkpoint.

        Returns:
            Path to latest checkpoint or None.
        """
        if not self.checkpoints:
            return None
        return self.checkpoints[-1]

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        """List all available checkpoints.

        Returns:
            List of checkpoint info dictionaries.
        """
        checkpoints = []

        for path in self.checkpoints:
            info = {"path": str(path)}

            # Try to read state
            state_path = path / "state.json"
            if state_path.exists():
                with open(state_path, "r") as f:
                    state = json.load(f)
                    info["generation"] = state.get("generation", -1)
                    info["best_fitness"] = state.get("best_fitness", 0)

            checkpoints.append(info)

        return checkpoints

    def _cleanup_old_checkpoints(self) -> None:
        """Remove old checkpoints exceeding keep_last_n."""
        while len(self.checkpoints) > self.keep_last_n:
            old_checkpoint = self.checkpoints.pop(0)

            # Don't delete "final" checkpoints
            if "final" in str(old_checkpoint):
                self.checkpoints.insert(0, old_checkpoint)
                if len(self.checkpoints) > self.keep_last_n:
                    # Find first non-final to delete
                    for i, ckpt in enumerate(self.checkpoints):
                        if "final" not in str(ckpt):
                            old_checkpoint = self.checkpoints.pop(i)
                            break
                    else:
                        break

            try:
                shutil.rmtree(old_checkpoint)
                logger.debug(f"Removed old checkpoint: {old_checkpoint}")
            except Exception as e:
                logger.warning(f"Failed to remove checkpoint {old_checkpoint}: {e}")

    def _make_serializable(self, obj: Any) -> Any:
        """Make object JSON serializable.

        Args:
            obj: Object to convert.

        Returns:
            Serializable version.
        """
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(v) for v in obj]
        elif isinstance(obj, (int, float, str, bool, type(None))):
            return obj
        elif hasattr(obj, "tolist"):  # numpy arrays
            return obj.tolist()
        elif hasattr(obj, "item"):  # single numpy/torch values
            return obj.item()
        else:
            return str(obj)


class AsyncCheckpointer:
    """Asynchronous checkpointing to avoid blocking training."""

    def __init__(
        self,
        checkpoint_manager: CheckpointManager,
        num_workers: int = 2,
    ):
        """Initialize async checkpointer.

        Args:
            checkpoint_manager: Underlying checkpoint manager.
            num_workers: Number of worker threads.
        """
        self.manager = checkpoint_manager
        self.num_workers = num_workers

        from concurrent.futures import ThreadPoolExecutor
        self._executor = ThreadPoolExecutor(max_workers=num_workers)
        self._pending_saves: List = []

    def save_async(
        self,
        state: Dict[str, Any],
        lora_pool: Any,
        router: Any,
        suffix: str = "",
    ) -> None:
        """Queue a checkpoint save operation.

        Args:
            state: Training state.
            lora_pool: LoRA pool.
            router: Router.
            suffix: Checkpoint suffix.
        """
        # Clone state to avoid modifications during async save
        state_copy = state.copy()

        future = self._executor.submit(
            self.manager.save,
            state_copy,
            lora_pool,
            router,
            suffix,
        )
        self._pending_saves.append(future)

    def wait_pending(self) -> None:
        """Wait for all pending saves to complete."""
        for future in self._pending_saves:
            future.result()
        self._pending_saves = []

    def shutdown(self) -> None:
        """Shutdown the executor."""
        self.wait_pending()
        self._executor.shutdown()


class IncrementalCheckpoint:
    """Incremental checkpointing for large populations."""

    def __init__(
        self,
        checkpoint_dir: Path,
        chunk_size: int = 1000,
    ):
        """Initialize incremental checkpointer.

        Args:
            checkpoint_dir: Checkpoint directory.
            chunk_size: Experts per chunk file.
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.chunk_size = chunk_size

    def save_population_incremental(
        self,
        experts: List[Any],
        generation: int,
    ) -> None:
        """Save population in chunks.

        Args:
            experts: List of experts.
            generation: Current generation.
        """
        population_dir = self.checkpoint_dir / f"population_gen{generation}"
        population_dir.mkdir(parents=True, exist_ok=True)

        num_chunks = (len(experts) + self.chunk_size - 1) // self.chunk_size

        for chunk_idx in range(num_chunks):
            start = chunk_idx * self.chunk_size
            end = min(start + self.chunk_size, len(experts))
            chunk = experts[start:end]

            chunk_path = population_dir / f"chunk_{chunk_idx:04d}.pt"

            # Save only weights and minimal metadata
            chunk_data = []
            for expert in chunk:
                chunk_data.append({
                    "id": expert.id,
                    "weights": expert.weights,
                    "fitness": expert.fitness,
                    "domain": expert.config.domain,
                })

            torch.save(chunk_data, chunk_path)

        # Save index
        index = {
            "generation": generation,
            "num_experts": len(experts),
            "num_chunks": num_chunks,
            "chunk_size": self.chunk_size,
        }
        with open(population_dir / "index.json", "w") as f:
            json.dump(index, f)

    def load_population_incremental(
        self,
        generation: int,
    ) -> List[Dict[str, Any]]:
        """Load population from chunks.

        Args:
            generation: Generation to load.

        Returns:
            List of expert data dictionaries.
        """
        population_dir = self.checkpoint_dir / f"population_gen{generation}"

        # Load index
        with open(population_dir / "index.json", "r") as f:
            index = json.load(f)

        experts_data = []
        for chunk_idx in range(index["num_chunks"]):
            chunk_path = population_dir / f"chunk_{chunk_idx:04d}.pt"
            chunk_data = torch.load(chunk_path)
            experts_data.extend(chunk_data)

        return experts_data
