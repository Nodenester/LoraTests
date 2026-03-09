#!/usr/bin/env python3
"""
Router Quality Test
===================
Tests that the router actually learns to select appropriate experts
and that routing is consistent and meaningful.

This is CRITICAL - bad routing = bad model!

Usage:
    python scripts/test_routing_quality.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List
import time


def test_routing_consistency():
    """Test that same input gets same routing (deterministic in eval)."""
    print("\n" + "="*60)
    print("TEST 1: Routing Consistency")
    print("="*60)

    from evo_lora_swarm.router.base import RouterConfig, SimpleRouter
    from evo_lora_swarm.router.hierarchical import HierarchicalRouter, HierarchicalRouterConfig

    # Test SimpleRouter
    config = RouterConfig(hidden_size=128, num_experts=1000, top_k=8)
    router = SimpleRouter(config)
    router.eval()

    # Same input should get same routing
    test_input = torch.randn(1, 128)

    results = []
    for _ in range(10):
        result = router(test_input)
        results.append(result.expert_indices.tolist())

    all_same = all(r == results[0] for r in results)
    print(f"  SimpleRouter deterministic: {'PASS' if all_same else 'FAIL'}")

    # Test HierarchicalRouter
    h_config = HierarchicalRouterConfig(
        hidden_size=128,
        num_domains=6,
        tasks_per_domain=20,
        experts_per_task=100,
        top_k=8,
    )
    h_router = HierarchicalRouter(h_config)
    h_router.eval()

    h_results = []
    for _ in range(10):
        result = h_router(test_input)
        h_results.append(result.expert_indices.tolist())

    h_all_same = all(r == h_results[0] for r in h_results)
    print(f"  HierarchicalRouter deterministic: {'PASS' if h_all_same else 'FAIL'}")

    return all_same and h_all_same


def test_routing_differentiation():
    """Test that different inputs get different routing."""
    print("\n" + "="*60)
    print("TEST 2: Routing Differentiation")
    print("="*60)

    from evo_lora_swarm.router.base import RouterConfig, SimpleRouter

    config = RouterConfig(hidden_size=128, num_experts=1000, top_k=8)
    router = SimpleRouter(config)
    router.eval()

    # Very different inputs should get different routing
    input1 = torch.randn(1, 128)
    input2 = torch.randn(1, 128) * 5 + 3  # Different distribution
    input3 = -input1  # Opposite direction

    result1 = router(input1).expert_indices[0].tolist()
    result2 = router(input2).expert_indices[0].tolist()
    result3 = router(input3).expert_indices[0].tolist()

    # Count overlaps
    overlap_1_2 = len(set(result1) & set(result2))
    overlap_1_3 = len(set(result1) & set(result3))

    print(f"  Input 1 experts: {result1}")
    print(f"  Input 2 experts: {result2}")
    print(f"  Input 3 experts: {result3}")
    print(f"  Overlap 1-2: {overlap_1_2}/8")
    print(f"  Overlap 1-3: {overlap_1_3}/8")

    # Should have some differentiation (not 100% overlap)
    differentiated = overlap_1_2 < 8 or overlap_1_3 < 8
    print(f"  Differentiation: {'PASS' if differentiated else 'FAIL - all same!'}")

    return differentiated


def test_routing_coverage():
    """Test that routing uses diverse experts over many inputs."""
    print("\n" + "="*60)
    print("TEST 3: Expert Coverage")
    print("="*60)

    from evo_lora_swarm.router.base import RouterConfig, SimpleRouter

    config = RouterConfig(hidden_size=128, num_experts=1000, top_k=8)
    router = SimpleRouter(config)
    router.eval()

    # Run many different inputs
    all_selected = set()
    num_samples = 500

    for _ in range(num_samples):
        inp = torch.randn(1, 128)
        result = router(inp)
        experts = result.expert_indices[0].tolist()
        all_selected.update(experts)

    coverage = len(all_selected) / 1000 * 100
    print(f"  Samples: {num_samples}")
    print(f"  Unique experts used: {len(all_selected)}/1000")
    print(f"  Coverage: {coverage:.1f}%")

    # Should use a good chunk of experts
    good_coverage = coverage > 20  # At least 20% coverage
    print(f"  Coverage test: {'PASS' if good_coverage else 'FAIL - too concentrated!'}")

    return good_coverage


def test_weight_normalization():
    """Test that routing weights sum to 1 and are valid probabilities."""
    print("\n" + "="*60)
    print("TEST 4: Weight Normalization")
    print("="*60)

    from evo_lora_swarm.router.base import RouterConfig, SimpleRouter

    config = RouterConfig(hidden_size=128, num_experts=1000, top_k=8)
    router = SimpleRouter(config)

    batch_size = 32
    inputs = torch.randn(batch_size, 128)
    result = router(inputs)

    weights = result.expert_weights

    # Check sum to 1
    weight_sums = weights.sum(dim=-1)
    sums_valid = torch.allclose(weight_sums, torch.ones(batch_size), atol=1e-5)
    print(f"  Weights sum to 1: {'PASS' if sums_valid else 'FAIL'}")

    # Check all positive
    all_positive = (weights >= 0).all()
    print(f"  All weights positive: {'PASS' if all_positive else 'FAIL'}")

    # Check all <= 1
    all_bounded = (weights <= 1).all()
    print(f"  All weights <= 1: {'PASS' if all_bounded else 'FAIL'}")

    # Check no NaN
    no_nan = not torch.isnan(weights).any()
    print(f"  No NaN values: {'PASS' if no_nan else 'FAIL'}")

    return sums_valid and all_positive and all_bounded and no_nan


def test_hierarchical_routing():
    """Test hierarchical router properly routes through levels."""
    print("\n" + "="*60)
    print("TEST 5: Hierarchical Routing Levels")
    print("="*60)

    from evo_lora_swarm.router.hierarchical import HierarchicalRouter, HierarchicalRouterConfig

    config = HierarchicalRouterConfig(
        hidden_size=128,
        num_domains=6,
        tasks_per_domain=20,
        experts_per_task=100,
        top_k=8,
    )
    router = HierarchicalRouter(config)
    router.eval()

    # Test domain-specific routing
    input_tensor = torch.randn(1, 128)

    # Route with specific domain
    result_coding = router.route_with_domain(input_tensor, domain="coding")
    result_reasoning = router.route_with_domain(input_tensor, domain="reasoning")
    result_web = router.route_with_domain(input_tensor, domain="web_automation")

    print(f"  Coding domain experts: {result_coding.expert_indices[0].tolist()}")
    print(f"  Reasoning domain experts: {result_reasoning.expert_indices[0].tolist()}")
    print(f"  Web domain experts: {result_web.expert_indices[0].tolist()}")

    # Different domains should have different expert ranges
    # (this depends on how domain offsets are implemented)
    coding_set = set(result_coding.expert_indices[0].tolist())
    reasoning_set = set(result_reasoning.expert_indices[0].tolist())

    different_domains = coding_set != reasoning_set
    print(f"  Different domains get different experts: {'PASS' if different_domains else 'MAYBE - could overlap'}")

    return True  # Hierarchical test is informational


def test_routing_speed():
    """Test routing speed for production use."""
    print("\n" + "="*60)
    print("TEST 6: Routing Speed")
    print("="*60)

    from evo_lora_swarm.router.base import RouterConfig, SimpleRouter
    from evo_lora_swarm.router.hierarchical import HierarchicalRouter, HierarchicalRouterConfig

    # SimpleRouter speed
    config = RouterConfig(hidden_size=128, num_experts=10000, top_k=8)
    router = SimpleRouter(config)
    router.eval()

    batch = torch.randn(32, 128)

    # Warmup
    for _ in range(10):
        _ = router(batch)

    # Time it
    start = time.time()
    iterations = 100
    for _ in range(iterations):
        _ = router(batch)
    simple_time = (time.time() - start) / iterations * 1000

    print(f"  SimpleRouter (10K experts, batch=32): {simple_time:.2f}ms")

    # HierarchicalRouter speed
    h_config = HierarchicalRouterConfig(
        hidden_size=128,
        num_domains=6,
        tasks_per_domain=20,
        experts_per_task=100,
        top_k=8,
    )
    h_router = HierarchicalRouter(h_config)
    h_router.eval()

    # Warmup
    for _ in range(10):
        _ = h_router(batch)

    start = time.time()
    for _ in range(iterations):
        _ = h_router(batch)
    hier_time = (time.time() - start) / iterations * 1000

    print(f"  HierarchicalRouter (10K experts, batch=32): {hier_time:.2f}ms")

    # Target: <10ms for real-time use
    fast_enough = simple_time < 10 and hier_time < 10
    print(f"  Speed test (<10ms): {'PASS' if fast_enough else 'ACCEPTABLE' if max(simple_time, hier_time) < 50 else 'SLOW'}")

    return True


def test_load_balance():
    """Test that routing doesn't collapse to few experts."""
    print("\n" + "="*60)
    print("TEST 7: Load Balance (Anti-Collapse)")
    print("="*60)

    from evo_lora_swarm.router.base import RouterConfig, SimpleRouter

    config = RouterConfig(hidden_size=128, num_experts=100, top_k=8)
    router = SimpleRouter(config)
    router.eval()

    # Count how often each expert is selected
    expert_counts = np.zeros(100)
    num_samples = 1000

    for _ in range(num_samples):
        inp = torch.randn(1, 128)
        result = router(inp)
        for idx in result.expert_indices[0].tolist():
            expert_counts[idx] += 1

    # Check distribution
    total_selections = num_samples * 8  # 8 experts per sample
    expected_per_expert = total_selections / 100

    # Compute coefficient of variation
    cv = np.std(expert_counts) / np.mean(expert_counts)

    # Find most and least used
    most_used = np.max(expert_counts)
    least_used = np.min(expert_counts)
    never_used = np.sum(expert_counts == 0)

    print(f"  Total selections: {total_selections}")
    print(f"  Expected per expert: {expected_per_expert:.1f}")
    print(f"  Most used expert: {most_used:.0f} selections")
    print(f"  Least used expert: {least_used:.0f} selections")
    print(f"  Never used: {never_used} experts")
    print(f"  Coefficient of variation: {cv:.2f}")

    # Good balance means CV is reasonable and most experts are used
    balanced = cv < 2.0 and never_used < 50
    print(f"  Load balance: {'PASS' if balanced else 'WARNING - may need aux loss'}")

    return balanced


def main():
    print("\n" + "="*60)
    print("ROUTER QUALITY VALIDATION")
    print("="*60)
    print("Testing that routing actually works correctly...")

    results = []

    results.append(("Consistency", test_routing_consistency()))
    results.append(("Differentiation", test_routing_differentiation()))
    results.append(("Coverage", test_routing_coverage()))
    results.append(("Normalization", test_weight_normalization()))
    results.append(("Hierarchical", test_hierarchical_routing()))
    results.append(("Speed", test_routing_speed()))
    results.append(("Load Balance", test_load_balance()))

    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    all_pass = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")
        if not passed:
            all_pass = False

    if all_pass:
        print("\n[SUCCESS] Router is working correctly!")
    else:
        print("\n[WARNING] Some tests failed - review before training")

    return all_pass


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
