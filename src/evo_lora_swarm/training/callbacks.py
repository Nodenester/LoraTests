"""
Training Callbacks.

Callbacks for monitoring, logging, and controlling the training process.
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional, List, Callable
from abc import ABC, abstractmethod
import logging
import time

logger = logging.getLogger(__name__)


class Callback(ABC):
    """Abstract base class for training callbacks."""

    def on_training_start(self, trainer: Any) -> None:
        """Called at the start of training.

        Args:
            trainer: Trainer instance.
        """
        pass

    def on_training_end(self, trainer: Any) -> None:
        """Called at the end of training.

        Args:
            trainer: Trainer instance.
        """
        pass

    def on_generation_start(self, trainer: Any, generation: int) -> None:
        """Called at the start of each generation.

        Args:
            trainer: Trainer instance.
            generation: Current generation number.
        """
        pass

    def on_generation_end(
        self,
        trainer: Any,
        stats: Dict[str, Any],
    ) -> None:
        """Called at the end of each generation.

        Args:
            trainer: Trainer instance.
            stats: Generation statistics.
        """
        pass

    def on_evaluation_start(self, trainer: Any, experts: List[Any]) -> None:
        """Called before fitness evaluation.

        Args:
            trainer: Trainer instance.
            experts: Experts being evaluated.
        """
        pass

    def on_evaluation_end(
        self,
        trainer: Any,
        experts: List[Any],
        fitness_scores: List[float],
    ) -> None:
        """Called after fitness evaluation.

        Args:
            trainer: Trainer instance.
            experts: Evaluated experts.
            fitness_scores: Fitness scores.
        """
        pass


class CallbackList:
    """Container for multiple callbacks."""

    def __init__(self, callbacks: Optional[List[Callback]] = None):
        """Initialize callback list.

        Args:
            callbacks: Initial list of callbacks.
        """
        self.callbacks = callbacks or []

    def add(self, callback: Callback) -> None:
        """Add a callback.

        Args:
            callback: Callback to add.
        """
        self.callbacks.append(callback)

    def on_training_start(self, trainer: Any) -> None:
        for callback in self.callbacks:
            callback.on_training_start(trainer)

    def on_training_end(self, trainer: Any) -> None:
        for callback in self.callbacks:
            callback.on_training_end(trainer)

    def on_generation_start(self, trainer: Any, generation: int) -> None:
        for callback in self.callbacks:
            callback.on_generation_start(trainer, generation)

    def on_generation_end(self, trainer: Any, stats: Dict[str, Any]) -> None:
        for callback in self.callbacks:
            callback.on_generation_end(trainer, stats)

    def on_evaluation_start(self, trainer: Any, experts: List[Any]) -> None:
        for callback in self.callbacks:
            callback.on_evaluation_start(trainer, experts)

    def on_evaluation_end(
        self,
        trainer: Any,
        experts: List[Any],
        fitness_scores: List[float],
    ) -> None:
        for callback in self.callbacks:
            callback.on_evaluation_end(trainer, experts, fitness_scores)


class LoggingCallback(Callback):
    """Callback for logging training progress."""

    def __init__(
        self,
        log_dir: Optional[Path] = None,
        log_every: int = 10,
    ):
        """Initialize logging callback.

        Args:
            log_dir: Directory for log files.
            log_every: Log every n generations.
        """
        self.log_dir = Path(log_dir) if log_dir else None
        self.log_every = log_every

        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.log_file = self.log_dir / "training.log"

        self.start_time = None
        self.generation_times: List[float] = []

    def on_training_start(self, trainer: Any) -> None:
        self.start_time = time.time()
        logger.info(f"Training started with {len(trainer.lora_pool)} experts")

        if self.log_dir:
            # Log configuration
            config_path = self.log_dir / "config.json"
            with open(config_path, "w") as f:
                json.dump({
                    "population_size": trainer.config.population_size,
                    "num_generations": trainer.config.num_generations,
                    "batch_size": trainer.config.generation_batch_size,
                }, f, indent=2)

    def on_training_end(self, trainer: Any) -> None:
        total_time = time.time() - self.start_time
        avg_gen_time = sum(self.generation_times) / max(len(self.generation_times), 1)

        logger.info(
            f"Training completed: "
            f"{trainer.generation} generations, "
            f"best_fitness={trainer.best_fitness:.4f}, "
            f"total_time={total_time / 3600:.2f}h, "
            f"avg_gen_time={avg_gen_time:.1f}s"
        )

    def on_generation_end(self, trainer: Any, stats: Dict[str, Any]) -> None:
        if stats["generation"] % self.log_every != 0:
            return

        if self.log_dir:
            # Append to log file
            with open(self.log_file, "a") as f:
                f.write(json.dumps(stats) + "\n")


class WandbCallback(Callback):
    """Callback for Weights & Biases logging."""

    def __init__(
        self,
        project: str = "evo-lora-swarm",
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        """Initialize W&B callback.

        Args:
            project: W&B project name.
            name: Run name.
            config: Configuration to log.
        """
        self.project = project
        self.name = name
        self.config = config or {}

        self._initialized = False
        self._run = None

    def on_training_start(self, trainer: Any) -> None:
        try:
            import wandb

            self._run = wandb.init(
                project=self.project,
                name=self.name,
                config={
                    **self.config,
                    "population_size": trainer.config.population_size,
                    "num_generations": trainer.config.num_generations,
                    "batch_size": trainer.config.generation_batch_size,
                },
            )
            self._initialized = True
            logger.info(f"W&B run initialized: {self._run.url}")

        except ImportError:
            logger.warning("wandb not installed, skipping W&B logging")
        except Exception as e:
            logger.warning(f"Failed to initialize W&B: {e}")

    def on_training_end(self, trainer: Any) -> None:
        if self._initialized:
            import wandb

            # Log final stats
            wandb.summary["best_fitness"] = trainer.best_fitness
            wandb.summary["total_generations"] = trainer.generation
            wandb.summary["population_size"] = len(trainer.lora_pool)

            wandb.finish()

    def on_generation_end(self, trainer: Any, stats: Dict[str, Any]) -> None:
        if not self._initialized:
            return

        import wandb

        wandb.log({
            "generation": stats["generation"],
            "best_fitness": stats["best_fitness"],
            "mean_fitness": stats["mean_fitness"],
            "std_fitness": stats.get("std_fitness", 0),
            "best_overall": stats.get("best_overall", stats["best_fitness"]),
        })


class CheckpointCallback(Callback):
    """Callback for periodic checkpointing."""

    def __init__(
        self,
        save_every: int = 100,
        save_best: bool = True,
    ):
        """Initialize checkpoint callback.

        Args:
            save_every: Save every n generations.
            save_best: Save when new best is found.
        """
        self.save_every = save_every
        self.save_best = save_best
        self.best_fitness = float("-inf")

    def on_generation_end(self, trainer: Any, stats: Dict[str, Any]) -> None:
        # Periodic save
        if stats["generation"] % self.save_every == 0 and stats["generation"] > 0:
            trainer.save_checkpoint()

        # Save best
        if self.save_best and stats["best_fitness"] > self.best_fitness:
            self.best_fitness = stats["best_fitness"]
            trainer.save_checkpoint(final=False)
            logger.info(f"New best fitness: {self.best_fitness:.4f}")


class CurriculumCallback(Callback):
    """Callback for curriculum learning updates."""

    def __init__(self, update_every: int = 25):
        """Initialize curriculum callback.

        Args:
            update_every: Update curriculum every n generations.
        """
        self.update_every = update_every

    def on_generation_end(self, trainer: Any, stats: Dict[str, Any]) -> None:
        if trainer.curriculum is None:
            return

        if stats["generation"] % self.update_every != 0:
            return

        # Record performance
        normalized_perf = stats["mean_fitness"] / max(abs(stats["best_fitness"]), 1e-6)
        trainer.curriculum.record_episode("mixed", min(1.0, max(0.0, normalized_perf)))

        # Update curriculum
        update_info = trainer.curriculum.update()

        if update_info.get("level_changed"):
            logger.info(
                f"Curriculum updated: level {update_info['previous_level']} -> "
                f"{update_info['new_level']}"
            )


class EarlyStoppingCallback(Callback):
    """Callback for early stopping."""

    def __init__(
        self,
        patience: int = 500,
        min_delta: float = 1e-6,
    ):
        """Initialize early stopping callback.

        Args:
            patience: Generations without improvement before stopping.
            min_delta: Minimum improvement to count.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_fitness = float("-inf")
        self.generations_without_improvement = 0

    def on_generation_end(self, trainer: Any, stats: Dict[str, Any]) -> None:
        current_fitness = stats["best_fitness"]

        if current_fitness > self.best_fitness + self.min_delta:
            self.best_fitness = current_fitness
            self.generations_without_improvement = 0
        else:
            self.generations_without_improvement += 1

        if self.generations_without_improvement >= self.patience:
            logger.info(
                f"Early stopping triggered after {self.patience} generations "
                f"without improvement"
            )
            # Signal to stop training
            trainer.generations_without_improvement = self.patience


class ProgressCallback(Callback):
    """Callback for progress bar display."""

    def __init__(self, total_generations: int):
        """Initialize progress callback.

        Args:
            total_generations: Total number of generations.
        """
        self.total_generations = total_generations
        self._pbar = None

    def on_training_start(self, trainer: Any) -> None:
        try:
            from tqdm import tqdm
            self._pbar = tqdm(total=self.total_generations, desc="Training")
        except ImportError:
            pass

    def on_training_end(self, trainer: Any) -> None:
        if self._pbar:
            self._pbar.close()

    def on_generation_end(self, trainer: Any, stats: Dict[str, Any]) -> None:
        if self._pbar:
            self._pbar.update(1)
            self._pbar.set_postfix({
                "best": f"{stats['best_fitness']:.3f}",
                "mean": f"{stats['mean_fitness']:.3f}",
            })


class MetricsCallback(Callback):
    """Callback for collecting detailed metrics."""

    def __init__(self):
        """Initialize metrics callback."""
        self.metrics: Dict[str, List] = {
            "generation": [],
            "best_fitness": [],
            "mean_fitness": [],
            "std_fitness": [],
            "population_diversity": [],
            "domain_performance": [],
            "generation_time": [],
        }
        self._gen_start_time = None

    def on_generation_start(self, trainer: Any, generation: int) -> None:
        self._gen_start_time = time.time()

    def on_generation_end(self, trainer: Any, stats: Dict[str, Any]) -> None:
        gen_time = time.time() - self._gen_start_time if self._gen_start_time else 0

        self.metrics["generation"].append(stats["generation"])
        self.metrics["best_fitness"].append(stats["best_fitness"])
        self.metrics["mean_fitness"].append(stats["mean_fitness"])
        self.metrics["std_fitness"].append(stats.get("std_fitness", 0))
        self.metrics["generation_time"].append(gen_time)

        # Compute population diversity if possible
        if hasattr(trainer, "lora_pool"):
            pool_stats = trainer.lora_pool.get_stats()
            self.metrics["population_diversity"].append(
                pool_stats.get("mean_fitness", 0)
            )

    def get_metrics(self) -> Dict[str, List]:
        """Get collected metrics.

        Returns:
            Dictionary of metric lists.
        """
        return self.metrics

    def save_metrics(self, path: Path) -> None:
        """Save metrics to file.

        Args:
            path: Output file path.
        """
        with open(path, "w") as f:
            json.dump(self.metrics, f, indent=2)
