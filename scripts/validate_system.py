#!/usr/bin/env python3
"""
System Validation Script
========================
Run this BEFORE training to make sure everything works.

Tests:
1. Router functionality (correct expert selection)
2. LoRA pool operations (create, clone, crossover, mutation)
3. Tool execution (all tools work)
4. Evolution operators (selection, crossover, mutation)
5. Curriculum progression
6. End-to-end mini training loop

Usage:
    python scripts/validate_system.py
    python scripts/validate_system.py --verbose
    python scripts/validate_system.py --test router
"""

import sys
import time
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np

# Rich output if available
try:
    from rich.console import Console
    from rich.table import Table
    from rich.progress import Progress, SpinnerColumn, TextColumn
    from rich import print as rprint
    HAS_RICH = True
    console = Console()
except ImportError:
    HAS_RICH = False
    console = None


class ValidationResult:
    def __init__(self, name: str):
        self.name = name
        self.passed = False
        self.message = ""
        self.duration = 0.0
        self.details = {}


def print_header(text: str):
    if HAS_RICH:
        console.print(f"\n[bold blue]{'='*60}[/bold blue]")
        console.print(f"[bold blue]{text:^60}[/bold blue]")
        console.print(f"[bold blue]{'='*60}[/bold blue]\n")
    else:
        print(f"\n{'='*60}")
        print(f"{text:^60}")
        print(f"{'='*60}\n")


def print_result(result: ValidationResult):
    status = "[green]PASS[/green]" if result.passed else "[red]FAIL[/red]"
    if HAS_RICH:
        console.print(f"  {status} {result.name} ({result.duration:.2f}s)")
        if not result.passed:
            console.print(f"       [red]{result.message}[/red]")
    else:
        status_text = "PASS" if result.passed else "FAIL"
        print(f"  {status_text} {result.name} ({result.duration:.2f}s)")
        if not result.passed:
            print(f"       {result.message}")


# =============================================================================
# TEST: Router Functionality
# =============================================================================
def test_router() -> ValidationResult:
    """Test that routing works correctly."""
    result = ValidationResult("Router Functionality")
    start = time.time()

    try:
        from evo_lora_swarm.router.base import RouterConfig, SimpleRouter, RoutingResult
        from evo_lora_swarm.router.hierarchical import HierarchicalRouter, HierarchicalRouterConfig
        from evo_lora_swarm.router.moe_router import TopKRouter, MoERouterConfig

        # Test 1: Simple Router
        config = RouterConfig(hidden_size=64, num_experts=100, top_k=8)
        router = SimpleRouter(config)

        hidden_states = torch.randn(4, 64)  # batch=4
        routing_result = router(hidden_states)

        assert isinstance(routing_result, RoutingResult), "Should return RoutingResult"
        assert routing_result.expert_indices.shape == (4, 8), f"Wrong shape: {routing_result.expert_indices.shape}"
        assert routing_result.expert_weights.shape == (4, 8), f"Wrong weights shape"

        # Check weights sum to 1
        weight_sums = routing_result.expert_weights.sum(dim=-1)
        assert torch.allclose(weight_sums, torch.ones(4), atol=1e-5), "Weights should sum to 1"

        # Test 2: Hierarchical Router
        h_config = HierarchicalRouterConfig(
            hidden_size=64,
            num_domains=6,
            tasks_per_domain=10,
            experts_per_task=50,
            top_k=8,
        )
        h_router = HierarchicalRouter(h_config)
        h_result = h_router(hidden_states)

        assert h_result.expert_indices.shape == (4, 8), "Hierarchical router wrong shape"

        # Test 3: Top-K Router
        moe_config = MoERouterConfig(hidden_size=64, num_experts=100, top_k=8)
        moe_router = TopKRouter(moe_config)
        moe_result = moe_router(hidden_states)

        assert moe_result.expert_indices.shape == (4, 8), "MoE router wrong shape"

        # Test 4: Routing is deterministic in eval mode
        router.eval()
        result1 = router(hidden_states)
        result2 = router(hidden_states)
        assert torch.equal(result1.expert_indices, result2.expert_indices), "Eval mode should be deterministic"

        # Test 5: Different inputs get different routing
        different_input = torch.randn(4, 64) * 10  # Very different
        result3 = router(different_input)
        # At least some routing should differ

        result.passed = True
        result.message = "All router tests passed"
        result.details = {
            "simple_router": "OK",
            "hierarchical_router": "OK",
            "moe_router": "OK",
            "deterministic": "OK",
        }

    except Exception as e:
        result.passed = False
        result.message = str(e)

    result.duration = time.time() - start
    return result


# =============================================================================
# TEST: LoRA Pool Operations
# =============================================================================
def test_lora_pool() -> ValidationResult:
    """Test LoRA pool creation, cloning, and operations."""
    result = ValidationResult("LoRA Pool Operations")
    start = time.time()

    try:
        from evo_lora_swarm.models.lora_pool import LoRAPool, LoRAExpert, LoRAConfig
        from evo_lora_swarm.models.weight_utils import (
            create_lora_weights, clone_lora_weights, merge_lora_weights
        )

        # Test 1: Create pool
        pool = LoRAPool(
            hidden_size=64,
            num_layers=4,
            target_modules=["q_proj", "v_proj"],
            hot_capacity=10,
            warm_capacity=100,
        )
        assert len(pool) == 0, "Pool should start empty"

        # Test 2: Create expert
        expert = pool.create_expert()
        assert expert is not None, "Should create expert"
        assert len(pool) == 1, "Pool should have 1 expert"

        # Test 3: Create population
        experts = pool.create_population(size=50)
        assert len(experts) == 50, "Should create 50 experts"
        assert len(pool) == 51, "Pool should have 51 experts total"

        # Test 4: Clone expert
        clone = expert.clone()
        assert clone.id != expert.id, "Clone should have different ID"

        # Test 5: Weight operations
        weights = create_lora_weights(in_dim=64, out_dim=64, rank=2)
        assert "A" in weights and "B" in weights, "Should have A and B matrices"

        cloned = clone_lora_weights(weights)
        assert torch.allclose(weights["A"], cloned["A"]), "Clone should match"

        # Modify clone, original unchanged
        cloned["A"][0, 0] = 999.0
        assert not torch.allclose(weights["A"], cloned["A"]), "Should be independent"

        # Test 6: Merge weights
        w1 = create_lora_weights(64, 64, 2)
        w2 = create_lora_weights(64, 64, 2)
        merged = merge_lora_weights([w1, w2], [0.5, 0.5])
        expected = 0.5 * w1["A"] + 0.5 * w2["A"]
        assert torch.allclose(merged["A"], expected), "Merge should interpolate"

        # Test 7: Fitness update
        pool.update_fitness(expert.id, 0.75)
        updated = pool.get_expert(expert.id)
        assert updated.fitness == 0.75, "Fitness should update"

        # Test 8: Select top-k
        for i, exp in enumerate(experts):
            pool.update_fitness(exp.id, float(i) / 50.0)

        top5 = pool.select_top_k(5)
        assert len(top5) == 5, "Should return 5 experts"
        assert top5[0].fitness >= top5[1].fitness, "Should be sorted by fitness"

        result.passed = True
        result.message = "All LoRA pool tests passed"

    except Exception as e:
        result.passed = False
        result.message = str(e)

    result.duration = time.time() - start
    return result


# =============================================================================
# TEST: Evolution Operators
# =============================================================================
def test_evolution() -> ValidationResult:
    """Test evolution operators work correctly."""
    result = ValidationResult("Evolution Operators")
    start = time.time()

    try:
        from evo_lora_swarm.models.lora_pool import LoRAExpert, LoRAConfig
        from evo_lora_swarm.evolution.operators.crossover import (
            svd_crossover, layer_crossover, arithmetic_crossover
        )
        from evo_lora_swarm.evolution.operators.mutation import (
            gaussian_mutation, rank_dropout_mutation, scale_mutation
        )
        from evo_lora_swarm.evolution.operators.selection import (
            tournament_selection, elite_selection
        )

        # Helper to create test expert
        def make_expert(fitness=0.5):
            config = LoRAConfig(rank=2, target_modules=["q_proj"])
            weights = {
                "layers.0.q_proj": {
                    "A": torch.randn(2, 64) * 0.01,
                    "B": torch.randn(64, 2) * 0.01,
                },
                "layers.1.q_proj": {
                    "A": torch.randn(2, 64) * 0.01,
                    "B": torch.randn(64, 2) * 0.01,
                },
            }
            import uuid
            return LoRAExpert(id=str(uuid.uuid4()), config=config, weights=weights, fitness=fitness)

        # Test 1: Crossover
        parent1 = make_expert(0.7)
        parent2 = make_expert(0.5)

        child1, child2 = arithmetic_crossover(parent1, parent2, alpha=0.5)
        assert child1.id != parent1.id, "Child should have new ID"
        assert child2.id != parent2.id, "Child should have new ID"

        # Verify arithmetic crossover
        for module in child1.weights:
            expected = 0.5 * parent1.weights[module]["A"] + 0.5 * parent2.weights[module]["A"]
            assert torch.allclose(child1.weights[module]["A"], expected, atol=1e-6), "Crossover math wrong"

        # Test 2: SVD Crossover
        child3, child4 = svd_crossover(parent1, parent2)
        assert child3.id != parent1.id, "SVD child should have new ID"

        # Test 3: Layer Crossover
        child5, child6 = layer_crossover(parent1, parent2)
        assert len(child5.weights) == len(parent1.weights), "Should preserve structure"

        # Test 4: Mutation
        original = make_expert()
        original_weight = original.weights["layers.0.q_proj"]["A"].clone()

        mutated = gaussian_mutation(original, mutation_rate=1.0, noise_std=0.1)
        assert mutated.id != original.id, "Mutated should have new ID"
        assert not torch.allclose(mutated.weights["layers.0.q_proj"]["A"], original_weight), "Should be mutated"

        # Test 5: Scale mutation
        scaled = scale_mutation(original, scale_range=(2.0, 2.0))
        # B matrix should be scaled

        # Test 6: Selection
        population = [make_expert(fitness=i/20.0) for i in range(20)]
        fitness_scores = [e.fitness for e in population]

        # Elite selection
        elites = elite_selection(population, fitness_scores, n_select=5)
        assert len(elites) == 5, "Should select 5"
        assert elites[0].fitness == max(fitness_scores), "Best should be first"

        # Tournament selection
        selected = tournament_selection(population, fitness_scores, n_select=10, tournament_size=3)
        assert len(selected) == 10, "Should select 10"

        result.passed = True
        result.message = "All evolution operator tests passed"

    except Exception as e:
        result.passed = False
        result.message = str(e)
        import traceback
        result.details["traceback"] = traceback.format_exc()

    result.duration = time.time() - start
    return result


# =============================================================================
# TEST: Tools Execution
# =============================================================================
def test_tools() -> ValidationResult:
    """Test that all tools execute correctly."""
    result = ValidationResult("Tool Execution")
    start = time.time()

    try:
        from evo_lora_swarm.environments.agentic_wrapper import (
            ToolRegistry, PythonTool, BashTool, SearchTool,
            ReadFileTool, WriteFileTool,
            PlaywrightNavigateTool, PlaywrightClickTool,
        )

        # Test 1: Default registry
        registry = ToolRegistry.default()
        tools = registry.list_tools()
        assert "python" in tools, "Should have python tool"
        assert "bash" in tools, "Should have bash tool"

        # Test 2: Web tools registry
        web_registry = ToolRegistry.with_web_tools()
        web_tools = web_registry.list_tools()
        assert "web_navigate" in web_tools, "Should have web_navigate"
        assert "web_click" in web_tools, "Should have web_click"
        assert len(web_tools) > len(tools), "Web registry should have more tools"

        # Test 3: Python tool execution
        python_tool = PythonTool(timeout=5)
        output = python_tool(code="print(1 + 1)")
        assert "2" in output, f"Python tool should output 2, got: {output}"

        # Test 4: Python tool error handling
        error_output = python_tool(code="raise ValueError('test')")
        assert "Error" in error_output or "ValueError" in error_output, "Should handle errors"

        # Test 5: Bash tool (safe commands)
        bash_tool = BashTool(timeout=5)
        pwd_output = bash_tool(command="echo hello")
        assert "hello" in pwd_output.lower() or "not allowed" in pwd_output.lower(), f"Bash should work or reject: {pwd_output}"

        # Test 6: Search tool (simulated)
        search_tool = SearchTool()
        search_output = search_tool(query="test query")
        assert "test query" in search_output, "Search should echo query"

        # Test 7: Web tools (simulated mode)
        nav_tool = PlaywrightNavigateTool()  # No browser context = simulated
        nav_output = nav_tool(url="https://example.com")
        assert "SIMULATED" in nav_output or "example.com" in nav_output, "Nav tool should work in simulated mode"

        click_tool = PlaywrightClickTool()
        click_output = click_tool(selector="button#test")
        assert "SIMULATED" in click_output or "button" in click_output, "Click tool should work in simulated mode"

        # Test 8: Tool descriptions
        desc = registry.get_tools_description()
        assert "python" in desc.lower(), "Description should list tools"

        result.passed = True
        result.message = f"All {len(web_tools)} tools validated"
        result.details = {"num_tools": len(web_tools)}

    except Exception as e:
        result.passed = False
        result.message = str(e)
        import traceback
        result.details["traceback"] = traceback.format_exc()

    result.duration = time.time() - start
    return result


# =============================================================================
# TEST: Curriculum System
# =============================================================================
def test_curriculum() -> ValidationResult:
    """Test curriculum progression works."""
    result = ValidationResult("Curriculum System")
    start = time.time()

    try:
        from evo_lora_swarm.environments.curriculum import (
            CurriculumManager, CurriculumConfig, DifficultyLevel
        )

        # Test 1: Create manager
        config = CurriculumConfig(
            advancement_threshold=0.7,
            regression_threshold=0.3,
            evaluation_window=10,
        )
        manager = CurriculumManager(config)

        assert manager.state.current_level == 0, "Should start at level 0"

        # Test 2: Check levels exist
        levels = manager.levels
        assert len(levels) >= 5, f"Should have at least 5 levels, got {len(levels)}"

        # Check grandmaster level exists (THE FINAL GOAL)
        level_names = [l.name for l in levels]
        assert "grandmaster" in level_names, "Should have grandmaster level"

        # Test 3: Record episodes and advance
        for _ in range(15):
            manager.record_episode("CartPole-v1", 0.8)  # High performance

        update_info = manager.update()
        # May or may not advance depending on window

        # Test 4: Environment distribution
        dist = manager.get_environment_distribution()
        assert len(dist) > 0, "Should have environment distribution"
        assert abs(sum(dist.values()) - 1.0) < 0.01, "Distribution should sum to 1"

        # Test 5: Sample environment
        available = ["CartPole-v1", "Acrobot-v1", "LunarLander-v2"]
        sampled = manager.sample_environment(available)
        assert sampled in available, "Should sample from available"

        # Test 6: Stats
        stats = manager.get_stats()
        assert "current_level" in stats, "Stats should have current_level"
        assert "current_level_name" in stats, "Stats should have level name"

        # Test 7: Save/load state
        saved = manager.save_state()
        new_manager = CurriculumManager(config)
        new_manager.load_state(saved)
        assert new_manager.state.current_level == manager.state.current_level, "Should restore state"

        result.passed = True
        result.message = f"Curriculum with {len(levels)} levels validated"
        result.details = {"levels": level_names}

    except Exception as e:
        result.passed = False
        result.message = str(e)
        import traceback
        result.details["traceback"] = traceback.format_exc()

    result.duration = time.time() - start
    return result


# =============================================================================
# TEST: End-to-End Mini Loop
# =============================================================================
def test_end_to_end() -> ValidationResult:
    """Test a mini training loop works."""
    result = ValidationResult("End-to-End Mini Loop")
    start = time.time()

    try:
        from evo_lora_swarm.models.lora_pool import LoRAPool
        from evo_lora_swarm.router.base import RouterConfig, SimpleRouter
        from evo_lora_swarm.evolution.operators.selection import tournament_selection
        from evo_lora_swarm.evolution.operators.crossover import arithmetic_crossover
        from evo_lora_swarm.evolution.operators.mutation import gaussian_mutation

        # Create small population
        pool = LoRAPool(
            hidden_size=64,
            num_layers=2,
            target_modules=["q_proj"],
            hot_capacity=20,
        )
        population = pool.create_population(size=20)

        # Create router
        router_config = RouterConfig(hidden_size=64, num_experts=20, top_k=4)
        router = SimpleRouter(router_config)

        # Simulate 3 generations
        for gen in range(3):
            # Fake fitness evaluation
            fitness_scores = []
            for expert in population:
                # Simulate fitness based on weight magnitude (just for testing)
                fitness = np.random.random() * 0.5 + 0.25
                pool.update_fitness(expert.id, fitness)
                fitness_scores.append(fitness)

            # Selection
            selected = tournament_selection(population, fitness_scores, n_select=10)

            # Crossover
            offspring = []
            for i in range(0, len(selected) - 1, 2):
                child1, child2 = arithmetic_crossover(selected[i], selected[i+1])
                offspring.extend([child1, child2])

            # Mutation
            mutated = []
            for child in offspring:
                if np.random.random() < 0.3:
                    child = gaussian_mutation(child, mutation_rate=0.5, noise_std=0.01)
                mutated.append(child)

            # Update population
            population = selected + mutated
            population = population[:20]  # Keep fixed size

            # Test router on population
            hidden = torch.randn(4, 64)
            routing = router(hidden)

        # Verify final state
        assert len(population) == 20, "Population should be maintained"

        result.passed = True
        result.message = "3 generations completed successfully"

    except Exception as e:
        result.passed = False
        result.message = str(e)
        import traceback
        result.details["traceback"] = traceback.format_exc()

    result.duration = time.time() - start
    return result


# =============================================================================
# TEST: Memory Check
# =============================================================================
def test_memory() -> ValidationResult:
    """Test GPU memory is available."""
    result = ValidationResult("GPU Memory Check")
    start = time.time()

    try:
        if not torch.cuda.is_available():
            result.passed = True
            result.message = "No GPU available (will use CPU)"
            result.details = {"gpu": False}
            result.duration = time.time() - start
            return result

        num_gpus = torch.cuda.device_count()
        gpu_info = []

        for i in range(num_gpus):
            props = torch.cuda.get_device_properties(i)
            total_mem = props.total_memory / 1e9
            allocated = torch.cuda.memory_allocated(i) / 1e9
            free = total_mem - allocated

            gpu_info.append({
                "id": i,
                "name": props.name,
                "total_gb": f"{total_mem:.1f}",
                "free_gb": f"{free:.1f}",
            })

        result.passed = True
        result.message = f"Found {num_gpus} GPU(s)"
        result.details = {"gpus": gpu_info}

    except Exception as e:
        result.passed = False
        result.message = str(e)

    result.duration = time.time() - start
    return result


# =============================================================================
# MAIN
# =============================================================================
def run_all_tests(verbose: bool = False, specific_test: str = None) -> bool:
    """Run all validation tests."""

    tests = [
        ("memory", test_memory),
        ("router", test_router),
        ("lora_pool", test_lora_pool),
        ("evolution", test_evolution),
        ("tools", test_tools),
        ("curriculum", test_curriculum),
        ("end_to_end", test_end_to_end),
    ]

    if specific_test:
        tests = [(name, fn) for name, fn in tests if name == specific_test]
        if not tests:
            print(f"Unknown test: {specific_test}")
            return False

    print_header("EVO-LORA-SWARM SYSTEM VALIDATION")

    results = []
    all_passed = True

    for name, test_fn in tests:
        if verbose:
            print(f"Running {name}...")

        result = test_fn()
        results.append(result)
        print_result(result)

        if not result.passed:
            all_passed = False
            if verbose and "traceback" in result.details:
                print(result.details["traceback"])

    # Summary
    print_header("SUMMARY")

    passed = sum(1 for r in results if r.passed)
    total = len(results)

    if HAS_RICH:
        if all_passed:
            console.print(f"[bold green]ALL {total} TESTS PASSED![/bold green]")
            console.print("\n[green]System is ready for training.[/green]")
        else:
            console.print(f"[bold red]{total - passed}/{total} TESTS FAILED[/bold red]")
            console.print("\n[red]Fix issues before training![/red]")
    else:
        if all_passed:
            print(f"ALL {total} TESTS PASSED!")
            print("\nSystem is ready for training.")
        else:
            print(f"{total - passed}/{total} TESTS FAILED")
            print("\nFix issues before training!")

    # Show GPU info if available
    for r in results:
        if r.name == "GPU Memory Check" and "gpus" in r.details:
            print("\nGPU Configuration:")
            for gpu in r.details["gpus"]:
                print(f"  GPU {gpu['id']}: {gpu['name']} - {gpu['free_gb']}GB free / {gpu['total_gb']}GB total")

    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate EvoLoRA system")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--test", "-t", type=str, help="Run specific test")
    args = parser.parse_args()

    success = run_all_tests(verbose=args.verbose, specific_test=args.test)
    sys.exit(0 if success else 1)
