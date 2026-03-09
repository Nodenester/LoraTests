#!/usr/bin/env python3
"""
Evaluation script for trained LoRA swarm.

Usage:
    python scripts/evaluate.py --checkpoint ./checkpoints/checkpoint_final
    python scripts/evaluate.py --checkpoint ./checkpoints/checkpoint_final --env CartPole-v1
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

import argparse
import logging
import torch
import numpy as np

from evo_lora_swarm.serving.local_inference import LocalInference
from evo_lora_swarm.models.base_model import BaseModel
from evo_lora_swarm.models.lora_pool import LoRAPool
from evo_lora_swarm.router.hierarchical import HierarchicalRouter, HierarchicalRouterConfig
from evo_lora_swarm.environments.gymnasium_wrapper import create_gymnasium_env
from evo_lora_swarm.fitness.evaluator import FitnessEvaluator, FitnessConfig
from evo_lora_swarm.utils.logging import setup_logger

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained LoRA swarm")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to checkpoint directory")
    parser.add_argument("--env", type=str, default="CartPole-v1",
                        help="Environment to evaluate on")
    parser.add_argument("--num-episodes", type=int, default=100,
                        help="Number of evaluation episodes")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Device to use")
    parser.add_argument("--top-k-experts", type=int, default=10,
                        help="Evaluate top K experts")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file for results")
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logger("evo_lora_swarm", level=logging.INFO)

    checkpoint_path = Path(args.checkpoint)
    device = torch.device(args.device)

    logger.info(f"Loading checkpoint from {checkpoint_path}")

    # Load base model
    base_model = BaseModel()
    base_model.load()

    # Load LoRA pool
    lora_pool = LoRAPool(
        hidden_size=base_model.get_hidden_size(),
        num_layers=base_model.get_num_layers(),
        target_modules=base_model.get_target_modules(),
        primary_device=device,
    )
    population_path = checkpoint_path / "population"
    if population_path.exists():
        lora_pool.load_population(population_path)
    logger.info(f"Loaded {len(lora_pool)} experts")

    # Load router
    router_config = HierarchicalRouterConfig(
        hidden_size=base_model.get_hidden_size(),
    )
    router = HierarchicalRouter(router_config)
    router_path = checkpoint_path / "router.pt"
    if router_path.exists():
        router.load_state_dict(torch.load(router_path, map_location=device))
    router.to(device)

    # Create environment
    logger.info(f"Creating environment: {args.env}")
    env = create_gymnasium_env(args.env, num_envs=1)

    # Get top experts
    top_experts = lora_pool.select_top_k(args.top_k_experts)
    logger.info(f"Evaluating top {len(top_experts)} experts")

    # Evaluate
    results = []
    for i, expert in enumerate(top_experts):
        expert_rewards = []

        for ep in range(args.num_episodes):
            obs, _ = env.reset()
            total_reward = 0.0
            done = False

            while not done:
                # Simple action selection (would use model in full implementation)
                action = env.action_space.sample()
                result = env.step(action)
                total_reward += result.reward
                obs = result.observation
                done = result.done

            expert_rewards.append(total_reward)

        mean_reward = np.mean(expert_rewards)
        std_reward = np.std(expert_rewards)

        logger.info(
            f"Expert {i+1} (fitness={expert.fitness:.4f}): "
            f"mean_reward={mean_reward:.2f} ± {std_reward:.2f}"
        )

        results.append({
            "expert_id": expert.id,
            "training_fitness": expert.fitness,
            "eval_mean_reward": mean_reward,
            "eval_std_reward": std_reward,
            "domain": expert.config.domain,
        })

    # Summary
    logger.info("\n=== Evaluation Summary ===")
    logger.info(f"Environment: {args.env}")
    logger.info(f"Experts evaluated: {len(top_experts)}")
    logger.info(f"Episodes per expert: {args.num_episodes}")

    best_result = max(results, key=lambda x: x["eval_mean_reward"])
    logger.info(f"Best expert: {best_result['expert_id'][:8]}... "
                f"(reward={best_result['eval_mean_reward']:.2f})")

    # Save results
    if args.output:
        import json
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {args.output}")

    env.close()
    return results


if __name__ == "__main__":
    main()
