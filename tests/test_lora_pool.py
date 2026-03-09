"""Tests for LoRA pool and expert management."""

import pytest
import torch
import numpy as np
from pathlib import Path
import tempfile

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evo_lora_swarm.models.lora_pool import LoRAPool, LoRAExpert, LoRAConfig
from evo_lora_swarm.models.weight_utils import (
    create_lora_weights,
    clone_lora_weights,
    merge_lora_weights,
    svd_decompose_lora,
    svd_reconstruct_lora,
    compute_weight_norm,
)


class TestLoRAConfig:
    def test_default_config(self):
        config = LoRAConfig()
        assert config.rank == 1
        assert config.alpha == 1.0
        assert len(config.target_modules) > 0

    def test_to_dict(self):
        config = LoRAConfig(rank=4, alpha=2.0)
        d = config.to_dict()
        assert d["rank"] == 4
        assert d["alpha"] == 2.0

    def test_from_dict(self):
        d = {"rank": 8, "alpha": 4.0, "dropout": 0.1, "target_modules": ["q_proj"]}
        config = LoRAConfig.from_dict(d)
        assert config.rank == 8


class TestLoRAExpert:
    def test_create_expert(self):
        config = LoRAConfig(rank=1)
        weights = {"layer.0.q_proj": {"A": torch.randn(1, 64), "B": torch.zeros(64, 1)}}
        expert = LoRAExpert(id="test", config=config, weights=weights)

        assert expert.id == "test"
        assert expert.fitness == 0.0

    def test_clone_expert(self):
        config = LoRAConfig(rank=1)
        weights = {"layer.0.q_proj": {"A": torch.randn(1, 64), "B": torch.zeros(64, 1)}}
        expert = LoRAExpert(id="test", config=config, weights=weights, fitness=0.5)

        clone = expert.clone()
        assert clone.id != expert.id
        assert clone.fitness == 0.0  # Fitness reset on clone
        assert torch.allclose(clone.weights["layer.0.q_proj"]["A"],
                             expert.weights["layer.0.q_proj"]["A"])

    def test_get_num_parameters(self):
        config = LoRAConfig(rank=2)
        weights = {"layer.0.q_proj": {"A": torch.randn(2, 64), "B": torch.zeros(64, 2)}}
        expert = LoRAExpert(id="test", config=config, weights=weights)

        num_params = expert.get_num_parameters()
        assert num_params == 2 * 64 + 64 * 2

    def test_save_load(self):
        config = LoRAConfig(rank=1)
        weights = {"layer.0.q_proj": {"A": torch.randn(1, 64), "B": torch.zeros(64, 1)}}
        expert = LoRAExpert(id="test", config=config, weights=weights, fitness=0.75)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = Path(tmpdir) / "expert"
            expert.save(save_path)

            loaded = LoRAExpert.load(save_path)
            assert loaded.id == expert.id
            assert loaded.fitness == expert.fitness
            assert torch.allclose(loaded.weights["layer.0.q_proj"]["A"],
                                 expert.weights["layer.0.q_proj"]["A"])


class TestLoRAPool:
    def test_create_pool(self):
        pool = LoRAPool(
            hidden_size=64,
            num_layers=2,
            target_modules=["q_proj"],
            hot_capacity=10,
            warm_capacity=100,
        )
        assert len(pool) == 0

    def test_create_expert(self):
        pool = LoRAPool(
            hidden_size=64,
            num_layers=2,
            target_modules=["q_proj"],
        )
        expert = pool.create_expert()

        assert expert is not None
        assert len(pool) == 1

    def test_create_population(self):
        pool = LoRAPool(
            hidden_size=64,
            num_layers=2,
            target_modules=["q_proj"],
        )
        experts = pool.create_population(size=100)

        assert len(experts) == 100
        assert len(pool) == 100

    def test_select_top_k(self):
        pool = LoRAPool(
            hidden_size=64,
            num_layers=2,
            target_modules=["q_proj"],
        )
        experts = pool.create_population(size=50)

        # Set random fitness
        for i, expert in enumerate(experts):
            pool.update_fitness(expert.id, float(i))

        top = pool.select_top_k(5)
        assert len(top) == 5
        assert top[0].fitness > top[1].fitness


class TestWeightUtils:
    def test_create_lora_weights(self):
        weights = create_lora_weights(in_dim=64, out_dim=64, rank=2)
        assert "A" in weights
        assert "B" in weights
        assert weights["A"].shape == (2, 64)
        assert weights["B"].shape == (64, 2)

    def test_clone_weights(self):
        weights = create_lora_weights(in_dim=64, out_dim=64, rank=2)
        cloned = clone_lora_weights(weights)

        assert torch.allclose(weights["A"], cloned["A"])
        # Modify clone, original unchanged
        cloned["A"][0, 0] = 999
        assert not torch.allclose(weights["A"], cloned["A"])

    def test_merge_weights(self):
        w1 = create_lora_weights(in_dim=64, out_dim=64, rank=2)
        w2 = create_lora_weights(in_dim=64, out_dim=64, rank=2)

        merged = merge_lora_weights([w1, w2], [0.5, 0.5])

        expected_A = 0.5 * w1["A"] + 0.5 * w2["A"]
        assert torch.allclose(merged["A"], expected_A)

    def test_svd_decompose_reconstruct(self):
        weights = create_lora_weights(in_dim=64, out_dim=64, rank=4)
        # Make B non-zero
        weights["B"] = torch.randn_like(weights["B"]) * 0.1

        U, S, Vh = svd_decompose_lora(weights)
        reconstructed = svd_reconstruct_lora(U, S, Vh, target_rank=4)

        # Check reconstruction is close
        original = weights["B"] @ weights["A"]
        recon = reconstructed["B"] @ reconstructed["A"]
        assert torch.allclose(original, recon, atol=1e-5)

    def test_compute_weight_norm(self):
        weights = {"A": torch.ones(2, 64), "B": torch.ones(64, 2)}
        norm = compute_weight_norm(weights, norm_type="frobenius")
        assert norm > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
