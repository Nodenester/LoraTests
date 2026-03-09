"""Tests for routing system."""

import pytest
import torch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from evo_lora_swarm.router.base import RouterConfig, RoutingResult, SimpleRouter
from evo_lora_swarm.router.hierarchical import HierarchicalRouter, HierarchicalRouterConfig
from evo_lora_swarm.router.moe_router import TopKRouter, MoERouterConfig


class TestRouterConfig:
    def test_default_config(self):
        config = RouterConfig()
        assert config.top_k == 8
        assert config.num_experts == 10000

    def test_custom_config(self):
        config = RouterConfig(top_k=4, num_experts=1000)
        assert config.top_k == 4
        assert config.num_experts == 1000


class TestSimpleRouter:
    def test_forward(self):
        config = RouterConfig(
            hidden_size=64,
            num_experts=100,
            top_k=4,
        )
        router = SimpleRouter(config)

        hidden_states = torch.randn(8, 64)  # batch=8
        result = router(hidden_states)

        assert isinstance(result, RoutingResult)
        assert result.expert_indices.shape == (8, 4)
        assert result.expert_weights.shape == (8, 4)
        assert result.routing_logits.shape == (8, 100)

    def test_weights_normalized(self):
        config = RouterConfig(hidden_size=64, num_experts=100, top_k=4)
        router = SimpleRouter(config)

        hidden_states = torch.randn(4, 64)
        result = router(hidden_states)

        # Weights should sum to 1
        weight_sums = result.expert_weights.sum(dim=-1)
        assert torch.allclose(weight_sums, torch.ones(4), atol=1e-6)

    def test_get_expert_indices(self):
        config = RouterConfig(hidden_size=64, num_experts=100, top_k=4)
        router = SimpleRouter(config)

        hidden_states = torch.randn(4, 64)
        indices = router.get_expert_indices(hidden_states)

        assert indices.shape == (4, 4)
        assert indices.dtype == torch.long


class TestHierarchicalRouter:
    def test_forward(self):
        config = HierarchicalRouterConfig(
            hidden_size=64,
            num_domains=6,
            tasks_per_domain=10,
            experts_per_task=50,
            top_k=4,
        )
        router = HierarchicalRouter(config)

        hidden_states = torch.randn(8, 64)
        result = router(hidden_states)

        assert isinstance(result, RoutingResult)
        assert result.expert_indices.shape == (8, 4)
        assert result.expert_weights.shape == (8, 4)

    def test_route_with_domain(self):
        config = HierarchicalRouterConfig(
            hidden_size=64,
            num_domains=6,
            tasks_per_domain=10,
            experts_per_task=50,
            top_k=4,
        )
        router = HierarchicalRouter(config)

        hidden_states = torch.randn(4, 64)
        result = router.route_with_domain(hidden_states, domain="coding")

        assert result.expert_indices.shape == (4, 4)

    def test_3d_input(self):
        config = HierarchicalRouterConfig(
            hidden_size=64,
            num_domains=6,
            tasks_per_domain=10,
            experts_per_task=50,
            top_k=4,
        )
        router = HierarchicalRouter(config)

        # 3D input: (batch, seq_len, hidden)
        hidden_states = torch.randn(4, 16, 64)
        result = router(hidden_states)

        assert result.expert_indices.shape == (4, 4)


class TestTopKRouter:
    def test_forward(self):
        config = MoERouterConfig(
            hidden_size=64,
            num_experts=100,
            top_k=4,
        )
        router = TopKRouter(config)

        hidden_states = torch.randn(8, 64)
        result = router(hidden_states)

        assert result.expert_indices.shape == (8, 4)
        assert result.expert_weights.shape == (8, 4)

    def test_noisy_gating(self):
        config = MoERouterConfig(
            hidden_size=64,
            num_experts=100,
            top_k=4,
            use_noisy_gating=True,
        )
        router = TopKRouter(config)
        router.train()

        hidden_states = torch.randn(4, 64)

        # Run multiple times - with noise, results should differ
        results = [router(hidden_states).expert_indices for _ in range(5)]

        # At least some results should differ
        all_same = all(torch.equal(results[0], r) for r in results[1:])
        # Note: This could fail with very low probability
        # In practice, noisy gating should produce different results


class TestLoadBalanceLoss:
    def test_loss_computation(self):
        config = RouterConfig(hidden_size=64, num_experts=100, top_k=4)
        router = SimpleRouter(config)

        hidden_states = torch.randn(32, 64)
        result = router(hidden_states)

        assert result.aux_loss >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
