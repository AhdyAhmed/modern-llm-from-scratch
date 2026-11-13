"""
Controlled Balancing Pilot Engine (src/training/pilot_phase6.py)

Implements Day 29 (P6.1 / P6.3) balancing study:
Empirically compares the three declared routing modes under strictly controlled conditions:
1. `mode="none"`: No balancing mechanism; pure unconstrained routing.
2. `mode="aux_loss"`: Differentiable auxiliary load-balancing loss (alpha * E * sum(f_e * p_e)).
3. `mode="selection_bias"`: Step-level dynamic non-gradient bias updates (DeepSeek-V3 style).

Invariants:
- Fixed paired initialization seeds across all modes (seed=17).
- Fixed data token sequence and batch schedule.
- Identical topology: 1 shared expert, 8 routed experts, Top-2 selected, d=384, d_exp=341 (iso-compute).
- Distinct reporting of LM task loss vs. auxiliary loss.
"""

import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import get_era4_moe_config
from src.model.moe import DeepSeekMoE, StepLevelBalancingController
from src.model.transformer import GPTModel
from src.training.optimizer_phase6 import configure_optimizers_phase6


def run_single_mode_pilot(
    mode: str,
    steps: int = 30,
    batch_size: int = 4,
    seq_len: int = 64,
    n_embd: int = 384,
    expert_dim: int = 341,
    num_routed: int = 8,
    top_k: int = 2,
    num_shared: int = 1,
    seed: int = 17,
    device: str = "cpu",
    accum_steps: int = 2,
) -> Dict[str, Any]:
    """Runs a controlled micro-pilot for a specific balancing mode."""
    # 1. Deterministic paired seed
    torch.manual_seed(seed)
    if torch.cuda.is_available() and device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)

    cfg = get_era4_moe_config(
        vocab_size=1000,
        block_size=seq_len,
        n_layer=2,
        n_head=6,
        n_kv_head=2,
        n_embd=n_embd,
        num_shared_experts=num_shared,
        num_routed_experts=num_routed,
        num_experts_per_tok=top_k,
        expert_hidden_dim=expert_dim,
        router_bias_update_rate=1e-3,
        tie_weights=True,
    )

    model = GPTModel(cfg).to(device)
    moe_layers: List[DeepSeekMoE] = model.get_moe_layers()

    # 2. Balancing controller
    controller = StepLevelBalancingController(
        mode=mode,
        bias_update_rate=1e-3,
        aux_loss_coeff=0.01,
    )

    optimizer, _ = configure_optimizers_phase6(
        model,
        learning_rate=1e-3,
        weight_decay=0.01,
        fused=False,
        device_type=device,
    )

    # Deterministic synthetic data stream generated from paired seed
    data_gen = torch.Generator().manual_seed(seed + 999)

    step_lm_losses = []
    step_aux_losses = []
    step_entropies = []
    step_cvs = []
    step_empty_experts = []

    model.train()
    optimizer.zero_grad()

    t0 = time.time()
    micro_idx = 0

    for step in range(steps):
        accum_lm_loss = 0.0
        accum_aux_loss = 0.0

        for _ in range(accum_steps):
            x = torch.randint(0, 1000, (batch_size, seq_len), generator=data_gen, device=device)
            y = torch.randint(0, 1000, (batch_size, seq_len), generator=data_gen, device=device)

            logits, lm_loss, _ = model(x, y)

            if mode == "aux_loss":
                aux_loss = model.get_moe_aux_loss()
                total_loss = (lm_loss + 0.01 * aux_loss) / accum_steps
                accum_aux_loss += float(aux_loss.item()) / accum_steps
            else:
                total_loss = lm_loss / accum_steps
                accum_aux_loss = 0.0

            total_loss.backward()
            accum_lm_loss += float(lm_loss.item()) / accum_steps

            # Accumulate router counts
            controller.accumulate_microbatch(moe_layers)
            micro_idx += 1

        # Optimizer update & Step-level balancing hook
        optimizer.step()
        optimizer.zero_grad()

        ctrl_res = controller.step(moe_layers, optimizer_stepped=True)

        step_lm_losses.append(accum_lm_loss)
        step_aux_losses.append(accum_aux_loss)

        # Collect router telemetry from Layer 0
        if moe_layers[0].last_routing_stats is not None:
            stats = moe_layers[0].last_routing_stats
            step_entropies.append(stats.entropy)
            step_cvs.append(stats.cv_load)
            step_empty_experts.append(stats.empty_expert_count)

    elapsed = time.time() - t0

    # Aggregate final statistics across all layers
    final_biases = [layer.expert_bias.detach().cpu().tolist() for layer in moe_layers]
    bias_spread = 0.0
    if mode == "selection_bias":
        bias_spread = float((moe_layers[0].expert_bias.max() - moe_layers[0].expert_bias.min()).item())

    return {
        "mode": mode,
        "steps": steps,
        "elapsed_seconds": round(elapsed, 3),
        "initial_lm_loss": round(step_lm_losses[0], 4),
        "final_lm_loss": round(step_lm_losses[-1], 4),
        "mean_lm_loss": round(sum(step_lm_losses) / len(step_lm_losses), 4),
        "final_aux_loss": round(step_aux_losses[-1], 6),
        "final_entropy": round(step_entropies[-1], 4) if step_entropies else 0.0,
        "final_load_cv": round(step_cvs[-1], 4) if step_cvs else 0.0,
        "total_empty_expert_events": sum(step_empty_experts),
        "bias_spread": round(bias_spread, 5),
        "controller_successful_steps": controller.successful_steps,
    }


def run_comparative_pilot(
    steps: int = 25,
    seed: int = 17,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Executes the 3-way comparative balancing pilot across none, aux_loss, and selection_bias.
    """
    modes = ["none", "aux_loss", "selection_bias"]
    results = {}

    for m in modes:
        res = run_single_mode_pilot(
            mode=m,
            steps=steps,
            seed=seed,
            device=device,
        )
        results[m] = res

    return results
