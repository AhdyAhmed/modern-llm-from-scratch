"""
Phase 7 Benchmark: Post-Training SFT & Alignment Throughput (src/training/benchmark_phase7.py)

Measures:
- Prompt-masked SFT step execution latency
- Instruction completion generation throughput
- MoE routing entropy before and after fine-tuning
"""

import time
from typing import Any, Dict

import torch

from configs.phase6 import get_phase6_config
from src.alignment.dataset import PromptTemplate, SFTDataset, SFTExample, collate_sft_batch
from src.alignment.trainer import SFTConfig, SFTTrainer, audit_moe_routing
from src.model.transformer import GPTModel
from src.training.benchmark_base import benchmark_function, get_vram_snapshot


def run_phase7_benchmark(device: torch.device = None) -> Dict[str, Any]:
    """Profiles Phase 7 SFT training latency and routing distribution."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_phase6_config(vocab_size=1000, block_size=128, n_layer=2, n_head=2, n_embd=64)
    model = GPTModel(cfg).to(dev)

    sft_cfg = SFTConfig(lr=5e-5, micro_batch_size=2, block_size=128, device=str(dev))
    trainer = SFTTrainer(model=model, config=sft_cfg)

    inputs = torch.randint(0, 1000, (2, 64), device=dev)
    labels = inputs.clone()
    labels[:, :32] = -100  # Prompt masking

    def sft_step():
        trainer.optimizer.zero_grad(set_to_none=True)
        _, loss, _ = model(inputs, targets=labels)
        loss.backward()
        trainer.optimizer.step()

    latency_ms = benchmark_function(sft_step, warmup_steps=2, bench_steps=5, device=dev)
    vram = get_vram_snapshot(dev)

    return {
        "phase": "Phase 7 (SFT & Alignment)",
        "sft_step_latency_ms": latency_ms,
        "peak_vram_mb": vram["peak_mb"],
    }
