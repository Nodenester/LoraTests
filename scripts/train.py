#!/usr/bin/env python3
"""
Main training script for Evolutionary LoRA Swarm.

Usage:
    python scripts/train.py
    python scripts/train.py evolution.num_generations=1000
    python scripts/train.py --config-name=custom_config
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

import logging
import hydra
from omegaconf import DictConfig, OmegaConf

from evo_lora_swarm.training.trainer import Trainer, TrainingConfig
from evo_lora_swarm.models.base_model import ModelConfig
from evo_lora_swarm.evolution.cmaes import CMAESConfig
from evo_lora_swarm.router.hierarchical import HierarchicalRouterConfig
from evo_lora_swarm.fitness.evaluator import FitnessConfig
from evo_lora_swarm.environments.curriculum import CurriculumConfig
from evo_lora_swarm.training.callbacks import (
    LoggingCallback,
    WandbCallback,
    CheckpointCallback,
    ProgressCallback,
    MetricsCallback,
)
from evo_lora_swarm.utils.logging import setup_logger

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training entry point."""

    # Set up logging
    setup_logger(
        name="evo_lora_swarm",
        level=getattr(logging, cfg.logging.level),
        log_file=Path(cfg.log_dir) / "training.log",
    )

    logger.info("Starting Evolutionary LoRA Swarm Training")
    logger.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    # Build configurations from Hydra config
    training_config = TrainingConfig(
        population_size=cfg.training.population_size,
        initial_population_size=cfg.training.initial_population_size,
        num_generations=cfg.evolution.num_generations,
        generation_batch_size=cfg.evolution.batch_size,
        eval_episodes=cfg.training.eval_episodes,
        eval_envs_per_expert=cfg.training.eval_envs_per_expert,
        train_router_every=cfg.training.train_router_every,
        router_training_steps=cfg.training.router_training_steps,
        use_curriculum=cfg.training.use_curriculum,
        curriculum_update_every=cfg.training.curriculum_update_every,
        checkpoint_every=cfg.training.checkpoint_every,
        checkpoint_dir=cfg.checkpoint_dir,
        keep_last_n=cfg.training.keep_last_n,
        log_every=cfg.logging.log_every,
        use_wandb=cfg.logging.use_wandb,
        wandb_project=cfg.logging.wandb_project,
        primary_device=cfg.hardware.primary_device,
        secondary_device=cfg.hardware.secondary_device,
        patience=cfg.training.patience,
    )

    model_config = ModelConfig(
        model_name_or_path=cfg.model.model_name_or_path,
        load_in_4bit=cfg.model.load_in_4bit,
        load_in_8bit=cfg.model.load_in_8bit,
        bnb_4bit_compute_dtype=cfg.model.bnb_4bit_compute_dtype,
        bnb_4bit_quant_type=cfg.model.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.model.bnb_4bit_use_double_quant,
        device_map=cfg.model.device_map,
        max_memory=dict(cfg.model.max_memory),
        trust_remote_code=cfg.model.trust_remote_code,
        attn_implementation=cfg.model.attn_implementation,
        cache_dir=cfg.model.cache_dir,
    )

    evolution_config = CMAESConfig(
        population_size=cfg.evolution.population_size,
        batch_size=cfg.evolution.batch_size,
        num_generations=cfg.evolution.num_generations,
        elite_ratio=cfg.evolution.elite_ratio,
        mutation_rate=cfg.evolution.mutation_rate,
        crossover_rate=cfg.evolution.crossover_rate,
        sigma0=cfg.evolution.sigma0,
        enable_restarts=cfg.evolution.enable_restarts,
        use_subspace=cfg.evolution.use_subspace,
        subspace_dim=cfg.evolution.subspace_dim,
        genetic_fraction=cfg.evolution.genetic_fraction,
        tournament_size=cfg.evolution.tournament_size,
        pbt_enabled=cfg.evolution.pbt_enabled,
        pbt_interval=cfg.evolution.pbt_interval,
    )

    router_config = HierarchicalRouterConfig(
        hidden_size=cfg.router.hidden_size,
        num_experts=cfg.router.num_experts,
        top_k=cfg.router.top_k,
        num_domains=cfg.router.num_domains,
        tasks_per_domain=cfg.router.tasks_per_domain,
        experts_per_task=cfg.router.experts_per_task,
        temperature=cfg.router.temperature,
        load_balance_loss_weight=cfg.router.load_balance_loss_weight,
    )

    fitness_config = FitnessConfig(
        num_episodes=cfg.training.eval_episodes,
        task_performance_weight=cfg.training.fitness_weights.task_performance,
        generalization_weight=cfg.training.fitness_weights.generalization,
        efficiency_weight=cfg.training.fitness_weights.efficiency,
        novelty_weight=cfg.training.fitness_weights.novelty,
    )

    curriculum_config = CurriculumConfig()

    # Create trainer
    trainer = Trainer(
        config=training_config,
        model_config=model_config,
        evolution_config=evolution_config,
        router_config=router_config,
        fitness_config=fitness_config,
        curriculum_config=curriculum_config,
    )

    # Add callbacks
    trainer.add_callback(LoggingCallback(
        log_dir=Path(cfg.log_dir),
        log_every=cfg.logging.log_every,
    ))

    if cfg.logging.use_wandb:
        trainer.add_callback(WandbCallback(
            project=cfg.logging.wandb_project,
            name=cfg.experiment_name,
            config=OmegaConf.to_container(cfg),
        ))

    trainer.add_callback(CheckpointCallback(
        save_every=cfg.training.checkpoint_every,
        save_best=True,
    ))

    trainer.add_callback(ProgressCallback(
        total_generations=cfg.evolution.num_generations,
    ))

    trainer.add_callback(MetricsCallback())

    # Setup and train
    trainer.setup()

    logger.info("Starting training...")
    results = trainer.train()

    logger.info(f"Training complete!")
    logger.info(f"Best fitness: {results['best_fitness']:.4f}")
    logger.info(f"Generations: {results['generations_completed']}")

    return results


if __name__ == "__main__":
    main()
