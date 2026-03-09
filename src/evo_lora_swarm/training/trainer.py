"""
Main Trainer for Evolutionary LoRA Swarm.

Orchestrates the full evolution process including:
- Population management
- Fitness evaluation
- Evolution (CMA-ES + genetic)
- Router training
- Curriculum progression
"""

import torch
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable, Tuple
from pathlib import Path
import logging
import time
from collections import defaultdict

from ..models.base_model import BaseModel, ModelConfig
from ..models.lora_pool import LoRAPool, LoRAExpert, LoRAConfig
from ..evolution.base import BaseEvolver, EvolutionConfig, EvolutionState
from ..evolution.cmaes import CMAESEvolver, CMAESConfig
from ..evolution.genetic import GeneticEvolver, GeneticConfig
from ..environments.base import BaseEnvironment, EnvironmentPool
from ..environments.curriculum import CurriculumManager, CurriculumConfig
from ..fitness.evaluator import FitnessEvaluator, ParallelEvaluator, FitnessConfig
from ..router.base import BaseRouter, RouterConfig
from ..router.hierarchical import HierarchicalRouter, HierarchicalRouterConfig
from ..router.router_trainer import RouterTrainer, RouterTrainingConfig
from .checkpointing import CheckpointManager
from .callbacks import Callback, CallbackList

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Main training configuration."""

    # Population
    population_size: int = 10000
    initial_population_size: int = 1000  # Start smaller, grow

    # Evolution
    num_generations: int = 5000
    generation_batch_size: int = 48  # Experts per GPU batch

    # Evaluation
    eval_episodes: int = 5
    eval_envs_per_expert: int = 3

    # Router training
    train_router_every: int = 50  # Generations between router updates
    router_training_steps: int = 1000

    # Curriculum
    use_curriculum: bool = True
    curriculum_update_every: int = 25

    # Checkpointing
    checkpoint_every: int = 100
    checkpoint_dir: str = "./checkpoints"
    keep_last_n: int = 5

    # Logging
    log_every: int = 10
    use_wandb: bool = True
    wandb_project: str = "evo-lora-swarm"

    # Hardware
    primary_device: str = "cuda:0"
    secondary_device: Optional[str] = "cuda:1"

    # Early stopping
    patience: int = 500  # Generations without improvement


class Trainer:
    """Main trainer class for evolutionary LoRA swarm.

    Coordinates all components:
    - Base model
    - LoRA population
    - Evolution algorithm
    - Environment pool
    - Router
    - Curriculum
    """

    def __init__(
        self,
        config: TrainingConfig,
        model_config: Optional[ModelConfig] = None,
        evolution_config: Optional[EvolutionConfig] = None,
        router_config: Optional[RouterConfig] = None,
        fitness_config: Optional[FitnessConfig] = None,
        curriculum_config: Optional[CurriculumConfig] = None,
    ):
        """Initialize trainer.

        Args:
            config: Training configuration.
            model_config: Base model configuration.
            evolution_config: Evolution algorithm configuration.
            router_config: Router configuration.
            fitness_config: Fitness evaluation configuration.
            curriculum_config: Curriculum configuration.
        """
        self.config = config

        # Set up devices
        self.primary_device = torch.device(config.primary_device)
        self.secondary_device = (
            torch.device(config.secondary_device)
            if config.secondary_device else None
        )
        self.devices = [self.primary_device]
        if self.secondary_device:
            self.devices.append(self.secondary_device)

        # Initialize components (lazy loading)
        self._model_config = model_config or ModelConfig()
        self._evolution_config = evolution_config or CMAESConfig(
            population_size=config.population_size,
            batch_size=config.generation_batch_size,
            num_generations=config.num_generations,
        )
        self._router_config = router_config or HierarchicalRouterConfig()
        self._fitness_config = fitness_config or FitnessConfig(
            num_episodes=config.eval_episodes,
        )
        self._curriculum_config = curriculum_config or CurriculumConfig()

        # Components (initialized in setup)
        self.base_model: Optional[BaseModel] = None
        self.lora_pool: Optional[LoRAPool] = None
        self.evolver: Optional[BaseEvolver] = None
        self.env_pool: Optional[EnvironmentPool] = None
        self.router: Optional[BaseRouter] = None
        self.router_trainer: Optional[RouterTrainer] = None
        self.curriculum: Optional[CurriculumManager] = None
        self.evaluator: Optional[ParallelEvaluator] = None
        self.checkpoint_manager: Optional[CheckpointManager] = None

        # Callbacks
        self.callbacks = CallbackList()

        # Training state
        self.generation = 0
        self.best_fitness = float("-inf")
        self.best_expert_id: Optional[str] = None
        self.generations_without_improvement = 0
        self.training_stats: Dict[str, List] = defaultdict(list)
        self._is_setup = False

    def setup(self, environments: Optional[List[BaseEnvironment]] = None) -> "Trainer":
        """Set up all components for training.

        Args:
            environments: List of environments. Uses defaults if not provided.

        Returns:
            Self for chaining.
        """
        logger.info("Setting up trainer...")

        # 1. Load base model
        logger.info("Loading base model...")
        self.base_model = BaseModel(self._model_config)
        self.base_model.load()
        self.base_model.prepare_for_training()

        # 2. Initialize LoRA pool
        logger.info("Initializing LoRA pool...")
        self.lora_pool = LoRAPool(
            hidden_size=self.base_model.get_hidden_size(),
            num_layers=self.base_model.get_num_layers(),
            target_modules=self.base_model.get_target_modules(),
            hot_capacity=self.config.generation_batch_size,
            primary_device=self.primary_device,
            secondary_device=self.secondary_device,
        )

        # Create initial population
        lora_config = LoRAConfig(
            rank=1,  # SMoRA rank-1
            alpha=1.0,
            target_modules=self.base_model.get_target_modules(),
        )
        population = self.lora_pool.create_population(
            size=self.config.initial_population_size,
            config=lora_config,
        )

        # 3. Initialize evolution algorithm
        logger.info("Initializing evolution algorithm...")
        if isinstance(self._evolution_config, CMAESConfig):
            self.evolver = CMAESEvolver(self._evolution_config)
        else:
            self.evolver = GeneticEvolver(self._evolution_config)

        # 4. Set up environments
        if environments is None:
            environments = self._create_default_environments()
        self.env_pool = EnvironmentPool(environments)

        # 5. Initialize router
        logger.info("Initializing router...")
        if isinstance(self._router_config, HierarchicalRouterConfig):
            self.router = HierarchicalRouter(self._router_config)
        else:
            from .router.base import SimpleRouter
            self.router = SimpleRouter(self._router_config)
        self.router.to(self.primary_device)

        # 6. Initialize router trainer
        router_train_config = RouterTrainingConfig()
        self.router_trainer = RouterTrainer(
            self.router,
            router_train_config,
            self.primary_device,
        )

        # 7. Initialize curriculum
        if self.config.use_curriculum:
            self.curriculum = CurriculumManager(self._curriculum_config)

        # 8. Initialize evaluator
        self.evaluator = ParallelEvaluator(
            self._fitness_config,
            self.base_model,
            self.devices,
        )

        # 9. Initialize checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=Path(self.config.checkpoint_dir),
            keep_last_n=self.config.keep_last_n,
        )

        self._is_setup = True
        logger.info("Trainer setup complete")

        return self

    def train(
        self,
        num_generations: Optional[int] = None,
        resume_from: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the full training loop.

        Args:
            num_generations: Number of generations. Uses config if None.
            resume_from: Checkpoint path to resume from.

        Returns:
            Final training statistics.
        """
        if not self._is_setup:
            self.setup()

        num_generations = num_generations or self.config.num_generations

        # Resume from checkpoint if provided
        if resume_from:
            self.load_checkpoint(resume_from)

        # Get population
        population = list(self.lora_pool.warm.values()) + list(self.lora_pool.hot.values())

        # Initialize evolver with fitness function
        self.evolver.initialize(
            population,
            lambda experts: self._evaluate_population(experts),
        )

        # Callbacks: training start
        self.callbacks.on_training_start(self)

        logger.info(f"Starting training for {num_generations} generations")
        start_time = time.time()

        try:
            for gen in range(self.generation, self.generation + num_generations):
                self.generation = gen
                gen_start = time.time()

                # Run one generation
                gen_stats = self._run_generation()

                # Update training stats
                self._update_stats(gen_stats)

                # Callbacks: generation end
                self.callbacks.on_generation_end(self, gen_stats)

                # Logging
                if gen % self.config.log_every == 0:
                    self._log_progress(gen, gen_stats, time.time() - gen_start)

                # Router training
                if gen % self.config.train_router_every == 0 and gen > 0:
                    self._train_router()

                # Curriculum update
                if (
                    self.config.use_curriculum and
                    gen % self.config.curriculum_update_every == 0
                ):
                    self._update_curriculum(gen_stats)

                # Checkpointing
                if gen % self.config.checkpoint_every == 0 and gen > 0:
                    self.save_checkpoint()

                # Early stopping
                if self._check_early_stopping():
                    logger.info(f"Early stopping at generation {gen}")
                    break

        except KeyboardInterrupt:
            logger.info("Training interrupted by user")

        finally:
            # Save final checkpoint
            self.save_checkpoint(final=True)

        # Callbacks: training end
        self.callbacks.on_training_end(self)

        total_time = time.time() - start_time
        logger.info(f"Training complete in {total_time / 3600:.2f} hours")

        return self._get_final_stats()

    def _run_generation(self) -> Dict[str, Any]:
        """Run one evolution generation.

        Returns:
            Generation statistics.
        """
        # Evolution step
        population, fitness_scores = self.evolver.step()

        # Update best
        max_fitness = max(fitness_scores)
        mean_fitness = np.mean(fitness_scores)

        if max_fitness > self.best_fitness:
            self.best_fitness = max_fitness
            best_idx = fitness_scores.index(max_fitness)
            self.best_expert_id = population[best_idx].id
            self.generations_without_improvement = 0
        else:
            self.generations_without_improvement += 1

        # Update LoRA pool
        for expert, fitness in zip(population, fitness_scores):
            self.lora_pool.update_fitness(expert.id, fitness)

        return {
            "generation": self.generation,
            "best_fitness": max_fitness,
            "mean_fitness": mean_fitness,
            "std_fitness": np.std(fitness_scores),
            "population_size": len(population),
            "best_overall": self.best_fitness,
        }

    def _evaluate_population(
        self,
        experts: List[LoRAExpert],
    ) -> List[float]:
        """Evaluate fitness of experts.

        Args:
            experts: Experts to evaluate.

        Returns:
            Fitness scores.
        """
        # Sample environments based on curriculum
        if self.curriculum:
            env_distribution = self.curriculum.get_environment_distribution()
            envs = [
                e for e in self.env_pool.environments
                if e.config.name in env_distribution
            ][:self.config.eval_envs_per_expert]
        else:
            envs = self.env_pool.sample(self.config.eval_envs_per_expert)

        # Create inference function that uses router
        def inference_fn(obs, expert):
            return self._model_inference(obs, expert)

        # Evaluate
        fitness_scores = self.evaluator.evaluate_population(
            experts, envs, inference_fn
        )

        # Add experience to router trainer
        for expert, fitness in zip(experts, fitness_scores):
            # Simplified: just track fitness per expert
            self.router_trainer.expert_ema_performance[
                hash(expert.id) % self.router.config.num_experts
            ] = fitness

        return fitness_scores

    def _model_inference(
        self,
        observation: Any,
        expert: LoRAExpert,
    ) -> Any:
        """Run model inference with a LoRA expert.

        Args:
            observation: Environment observation.
            expert: LoRA expert to use.

        Returns:
            Model action.
        """
        # This is a simplified version
        # In practice, would need proper observation -> action pipeline

        # For RL envs: observation is state
        # For agentic envs: observation is text

        if isinstance(observation, str):
            # Text-based environment
            tokens = self.base_model.encode(observation)
            # Note: proper LoRA application would happen here
            output = self.base_model.generate(tokens, max_new_tokens=256)
            return self.base_model.decode(output)[0]
        else:
            # Numeric observation (RL)
            # Simplified: random action
            return np.random.randn()

    def _train_router(self) -> None:
        """Train the router on collected experience."""
        logger.info("Training router...")

        stats = self.router_trainer.train(
            num_steps=self.config.router_training_steps
        )

        logger.info(f"Router training complete: avg_loss={np.mean(stats['losses']):.4f}")

    def _update_curriculum(self, gen_stats: Dict[str, Any]) -> None:
        """Update curriculum based on performance.

        Args:
            gen_stats: Generation statistics.
        """
        # Record performance
        self.curriculum.record_episode(
            "mixed",
            gen_stats["mean_fitness"] / max(gen_stats["best_fitness"], 1e-6),
        )

        # Update curriculum
        update_info = self.curriculum.update()

        if update_info.get("level_changed"):
            logger.info(
                f"Curriculum level changed: "
                f"{update_info['previous_level']} -> {update_info['new_level']}"
            )

    def _check_early_stopping(self) -> bool:
        """Check if early stopping criteria met.

        Returns:
            True if should stop early.
        """
        return self.generations_without_improvement >= self.config.patience

    def _update_stats(self, gen_stats: Dict[str, Any]) -> None:
        """Update training statistics.

        Args:
            gen_stats: Generation statistics.
        """
        for key, value in gen_stats.items():
            self.training_stats[key].append(value)

    def _log_progress(
        self,
        generation: int,
        stats: Dict[str, Any],
        elapsed: float,
    ) -> None:
        """Log training progress.

        Args:
            generation: Current generation.
            stats: Generation statistics.
            elapsed: Time for this generation.
        """
        logger.info(
            f"Gen {generation}: "
            f"best={stats['best_fitness']:.4f}, "
            f"mean={stats['mean_fitness']:.4f}, "
            f"best_overall={self.best_fitness:.4f}, "
            f"time={elapsed:.1f}s"
        )

    def _get_final_stats(self) -> Dict[str, Any]:
        """Get final training statistics.

        Returns:
            Statistics dictionary.
        """
        return {
            "generations_completed": self.generation,
            "best_fitness": self.best_fitness,
            "best_expert_id": self.best_expert_id,
            "population_size": len(self.lora_pool),
            "training_stats": dict(self.training_stats),
        }

    def _create_default_environments(self) -> List[BaseEnvironment]:
        """Create default set of environments.

        Returns:
            List of environments.
        """
        from ..environments.gymnasium_wrapper import GymnasiumEnv, GymnasiumConfig

        envs = []

        # Classic control
        for env_id in ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]:
            config = GymnasiumConfig(env_id=env_id, num_envs=1)
            envs.append(GymnasiumEnv(config))

        return envs

    def save_checkpoint(self, final: bool = False) -> str:
        """Save training checkpoint.

        Args:
            final: Whether this is the final checkpoint.

        Returns:
            Checkpoint path.
        """
        state = {
            "generation": self.generation,
            "best_fitness": self.best_fitness,
            "best_expert_id": self.best_expert_id,
            "evolver_state": self.evolver.get_state(),
            "training_stats": dict(self.training_stats),
        }

        suffix = "final" if final else f"gen{self.generation}"
        path = self.checkpoint_manager.save(
            state,
            self.lora_pool,
            self.router,
            suffix,
        )

        return path

    def load_checkpoint(self, path: str) -> None:
        """Load training checkpoint.

        Args:
            path: Checkpoint path.
        """
        state = self.checkpoint_manager.load(
            path,
            self.lora_pool,
            self.router,
        )

        self.generation = state["generation"]
        self.best_fitness = state["best_fitness"]
        self.best_expert_id = state.get("best_expert_id")
        self.evolver.load_state(state.get("evolver_state", {}))
        self.training_stats = defaultdict(list, state.get("training_stats", {}))

        logger.info(f"Resumed from checkpoint at generation {self.generation}")

    def add_callback(self, callback: Callback) -> None:
        """Add a training callback.

        Args:
            callback: Callback to add.
        """
        self.callbacks.add(callback)

    def get_best_experts(self, k: int = 10) -> List[LoRAExpert]:
        """Get the k best experts.

        Args:
            k: Number of experts.

        Returns:
            List of best experts.
        """
        return self.lora_pool.select_top_k(k)
