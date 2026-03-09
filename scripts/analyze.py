#!/usr/bin/env python3
"""
Analysis script for training results.

Usage:
    python scripts/analyze.py --checkpoint ./checkpoints/checkpoint_final
    python scripts/analyze.py --log-dir ./outputs/20240101_120000/logs
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

import argparse
import logging
import json
import numpy as np

from evo_lora_swarm.analysis.fitness_analysis import FitnessAnalyzer
from evo_lora_swarm.analysis.population_analysis import PopulationAnalyzer
from evo_lora_swarm.analysis.router_analysis import RouterAnalyzer
from evo_lora_swarm.analysis.visualization import (
    plot_fitness_history,
    plot_population_diversity,
    plot_domain_distribution,
)
from evo_lora_swarm.models.lora_pool import LoRAPool
from evo_lora_swarm.utils.logging import setup_logger

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze training results")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to checkpoint directory")
    parser.add_argument("--log-dir", type=str, default=None,
                        help="Path to log directory")
    parser.add_argument("--output-dir", type=str, default="./analysis_output",
                        help="Output directory for analysis results")
    parser.add_argument("--plot", action="store_true",
                        help="Generate plots")
    return parser.parse_args()


def analyze_training_logs(log_dir: Path, output_dir: Path):
    """Analyze training logs."""
    logger.info(f"Analyzing training logs from {log_dir}")

    training_log = log_dir / "training.log"
    if not training_log.exists():
        logger.warning("No training.log found")
        return

    # Parse training log
    fitness_history = []
    with open(training_log, "r") as f:
        for line in f:
            try:
                data = json.loads(line)
                if "best_fitness" in data:
                    fitness_history.append(data["best_fitness"])
            except json.JSONDecodeError:
                pass

    if not fitness_history:
        logger.warning("No fitness data found in logs")
        return

    # Analyze fitness
    analyzer = FitnessAnalyzer(fitness_history)
    stats = analyzer.get_stats()

    logger.info("\n=== Fitness Analysis ===")
    logger.info(f"Generations: {len(fitness_history)}")
    logger.info(f"Best fitness: {stats.get('max', 0):.4f}")
    logger.info(f"Mean fitness: {stats.get('mean', 0):.4f}")
    logger.info(f"Improvement rate: {stats.get('improvement_rate', 0):.4f}")

    convergence_gen = analyzer.get_convergence_generation()
    if convergence_gen:
        logger.info(f"Convergence generation: {convergence_gen}")

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "fitness_analysis.json", "w") as f:
        json.dump({
            "history": fitness_history,
            "stats": stats,
            "convergence_generation": convergence_gen,
        }, f, indent=2)

    return fitness_history


def analyze_population(checkpoint_path: Path, output_dir: Path):
    """Analyze population from checkpoint."""
    logger.info(f"Analyzing population from {checkpoint_path}")

    population_path = checkpoint_path / "population"
    if not population_path.exists():
        logger.warning("No population directory found")
        return

    # Load population (simplified - would need full LoRA pool setup)
    index_path = population_path / "index.json"
    if not index_path.exists():
        logger.warning("No population index found")
        return

    with open(index_path, "r") as f:
        index = json.load(f)

    logger.info("\n=== Population Analysis ===")
    logger.info(f"Total experts: {index.get('total_count', 0)}")
    logger.info(f"Domains: {index.get('domains', [])}")

    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "population_analysis.json", "w") as f:
        json.dump(index, f, indent=2)


def main():
    args = parse_args()
    setup_logger("evo_lora_swarm", level=logging.INFO)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fitness_history = None

    # Analyze logs
    if args.log_dir:
        fitness_history = analyze_training_logs(Path(args.log_dir), output_dir)

    # Analyze checkpoint
    if args.checkpoint:
        analyze_population(Path(args.checkpoint), output_dir)

    # Generate plots
    if args.plot and fitness_history:
        logger.info("Generating plots...")
        plot_fitness_history(
            fitness_history,
            title="Training Fitness History",
            save_path=str(output_dir / "fitness_history.png"),
        )

    logger.info(f"\nAnalysis complete. Results saved to {output_dir}")


if __name__ == "__main__":
    main()
