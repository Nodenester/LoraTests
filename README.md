# LoraTests — Evolutionary LoRA Swarm

> **January 2026** | Archived

Evolutionary LoRA swarm system that breeds 10,000+ specialized LoRA adapters through CMA-ES and genetic operators. Each expert evolves to handle a specific domain (RL, coding, tool use, reasoning), with a hierarchical mixture-of-experts router selecting the right specialists at inference time.

**This project evolved into [ExpertSwarm](https://github.com/Nodenester/ExpertSwarm)**, which builds on these ideas with vLLM serving, multi-GPU support, and production-ready LoRA routing.

---

## What It Does

- **Evolves LoRA specialists** — CMA-ES + genetic crossover/mutation in weight space, with PCA subspace optimization for high-dimensional LoRA weights
- **Hierarchical MoE routing** — Domain-level, task-level, and expert-level routing with load balancing
- **Multi-environment fitness** — Evaluates experts across Gymnasium, Craftax, and agentic/coding environments with curriculum learning
- **Population-Based Training** — Exploit/explore across the swarm, perturbing hyperparameters and copying winners
- **Tiered memory management** — Hot/warm/cold expert tiers to fit 10K+ adapters in limited GPU memory

## Architecture

```
src/evo_lora_swarm/
  evolution/      # CMA-ES, genetic operators (crossover, mutation, selection)
  models/         # Base model loading (4-bit quant), LoRA pool management
  router/         # Hierarchical MoE router, router trainer
  environments/   # Gymnasium, Craftax, agentic wrappers, curriculum
  fitness/        # Multi-objective fitness evaluation
  training/       # Trainer loop, callbacks, checkpointing
  serving/        # Local inference with expert routing
  analysis/       # Fitness, population, and router analysis + visualization
  utils/          # Logging, memory tracking, serialization, timing
```

## Tech Stack

- Python 3.10+, PyTorch 2.2+, Transformers, PEFT
- CMA-ES (`cma`), Gymnasium, Hydra config
- bitsandbytes 4-bit quantization
- W&B logging

## Usage

```bash
pip install -e .
python scripts/train.py
python scripts/train.py evolution.num_generations=1000
python scripts/evaluate.py
```

## License

MIT
