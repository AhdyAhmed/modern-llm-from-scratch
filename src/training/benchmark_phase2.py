"""
Phase 2 Benchmark: Era 1 GPT-2 Baseline Performance (src/training/benchmark_phase2.py)

Measures:
- Step execution latency (forward + backward + AdamW step)
- Token throughput (tokens / second)
- Peak VRAM allocated & reserved on active device
"""

import time
from typing import Any, Dict

import torch

from configs.phase2 import get_phase2_config
from src.model.transformer import GPTModel
from src.training.benchmark_base import (
    benchmark_function,
    format_comparison_table,
    get_vram_snapshot,
    synchronize_device,
)
from src.training.optimizer import configure_optimizers


def run_phase2_benchmark(
    batch_size: int = 16,
    block_size: int = 256,
    n_layer: int = 6,
    n_head: int = 6,
    n_embd: int = 384,
    vocab_size: int = 50257,
    warmup_steps: int = 5,
    bench_steps: int = 15,
    device: torch.device = None,
) -> Dict[str, Any]:
    """Profiles Era 1 standard GPT-2 Baseline execution."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_phase2_config(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
    )
    model = GPTModel(cfg).to(dev)
    optimizer = configure_optimizers(model, learning_rate=1e-3, fused=False)

    xb = torch.randint(0, vocab_size, (batch_size, block_size), device=dev)
    yb = torch.randint(0, vocab_size, (batch_size, block_size), device=dev)

    def train_step():
        optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model(xb, yb)
        loss.backward()
        optimizer.step()

    latency_ms = benchmark_function(train_step, warmup_steps=warmup_steps, bench_steps=bench_steps, device=dev)
    tokens_per_step = batch_size * block_size
    throughput = (tokens_per_step / (latency_ms / 1000.0))
    vram = get_vram_snapshot(dev)

    return {
        "phase": "Phase 2 (GPT-2 Baseline)",
        "step_latency_ms": latency_ms,
        "throughput_tok_s": throughput,
        "peak_vram_mb": vram["peak_mb"],
    }
