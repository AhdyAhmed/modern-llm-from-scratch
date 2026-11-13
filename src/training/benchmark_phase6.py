"""
Phase 6 Resource & Dispatch Microbenchmark Suite (src/training/benchmark_phase6.py)

Performs comprehensive empirical profiling of Sparse DeepSeekMoE:
1. Dispatch Parity & Latency: Compares Serial Reference Dispatch vs. Grouped Dispatch.
2. Throughput & Tokens/Sec: Measures forward-pass throughput across batch sizes.
3. Memory Accounting: Tracks resident weight bytes, transient routing buffers, and optimizer memory.
4. Generates publication-ready comparative scorecards.
"""

import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from src.config import get_era4_moe_config
from src.model.moe import (
    DeepSeekMoE,
    compare_dense_vs_moe_budget,
    dispatch_and_scatter,
    grouped_dispatch_and_scatter,
)
from src.model.transformer import GPTModel


class Phase6Benchmark:
    def __init__(self, device: Optional[torch.device] = None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

    def benchmark_dispatch_engines(
        self,
        batch_size: int = 4,
        seq_len: int = 128,
        n_embd: int = 384,
        expert_dim: int = 341,
        num_routed: int = 8,
        top_k: int = 2,
        num_shared: int = 1,
        warmup_reps: int = 5,
        timed_reps: int = 25,
    ) -> Dict[str, Any]:
        """
        Directly compares Serial Reference Dispatch vs Grouped Dispatch on identical tensors.
        Verifies numerical output parity (max diff < 1e-5).
        """
        torch.manual_seed(42)
        cfg = get_era4_moe_config(
            n_embd=n_embd,
            num_routed_experts=num_routed,
            num_experts_per_tok=top_k,
            num_shared_experts=num_shared,
            expert_hidden_dim=expert_dim,
        )

        moe_serial = DeepSeekMoE(cfg, expert_hidden_dim=expert_dim).to(self.device).eval()
        moe_grouped = DeepSeekMoE(cfg, expert_hidden_dim=expert_dim).to(self.device).eval()

        # Share exact weights
        moe_grouped.load_state_dict(moe_serial.state_dict())
        moe_serial.dispatch_mode = "serial"
        moe_grouped.dispatch_mode = "grouped"

        N = batch_size * seq_len
        x = torch.randn(batch_size, seq_len, n_embd, device=self.device)

        # 1. Numerical Parity Check
        with torch.no_grad():
            out_serial = moe_serial(x)
            out_grouped = moe_grouped(x)

        diff = (out_serial - out_grouped).abs().max().item()
        assert diff < 1e-5, f"Grouped dispatch parity violation! Max abs diff: {diff:.2e}"

        # 2. Timing Serial Reference
        with torch.no_grad():
            for _ in range(warmup_reps):
                _ = moe_serial(x)
            if self.device.type == "cuda":
                torch.cuda.synchronize()

            t0 = time.time()
            for _ in range(timed_reps):
                _ = moe_serial(x)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            serial_latency_ms = ((time.time() - t0) / timed_reps) * 1000.0

        # 3. Timing Grouped Dispatch
        with torch.no_grad():
            for _ in range(warmup_reps):
                _ = moe_grouped(x)
            if self.device.type == "cuda":
                torch.cuda.synchronize()

            t0 = time.time()
            for _ in range(timed_reps):
                _ = moe_grouped(x)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            grouped_latency_ms = ((time.time() - t0) / timed_reps) * 1000.0

        serial_throughput = (N / (serial_latency_ms / 1000.0))
        grouped_throughput = (N / (grouped_latency_ms / 1000.0))
        speedup = serial_latency_ms / max(grouped_latency_ms, 1e-6)

        return {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "total_tokens": N,
            "parity_max_diff": round(diff, 8),
            "serial_latency_ms": round(serial_latency_ms, 3),
            "grouped_latency_ms": round(grouped_latency_ms, 3),
            "serial_tok_per_sec": round(serial_throughput, 1),
            "grouped_tok_per_sec": round(grouped_throughput, 1),
            "speedup_ratio": round(speedup, 2),
            "device": str(self.device),
        }

    def generate_resource_scorecard(self) -> Dict[str, Any]:
        """Generates comprehensive resource allocation and dispatch scorecard."""
        card = compare_dense_vs_moe_budget(
            n_embd=384,
            dense_ffn_dim=1024,
            moe_expert_dims=(341, 576),
            num_shared=1,
            num_routed=8,
            top_k=2,
            n_layer=6,
        )
        dispatch_study = self.benchmark_dispatch_engines()

        return {
            "budget_comparison": card,
            "dispatch_benchmark": dispatch_study,
        }


def run_phase6_benchmark_suite(
    device: Optional[Union[str, torch.device]] = None,
) -> Dict[str, Any]:
    """Runs the full Phase 6 Sparse DeepSeekMoE microbenchmark and efficiency scorecard."""
    if device is not None:
        dev = torch.device(device) if isinstance(device, str) else device
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bench = Phase6Benchmark(device=dev)
    scorecard = bench.generate_resource_scorecard()

    print("\n" + "=" * 80)
    print("   PHASE 6: DEEPSEEK-MOE RESOURCE & DISPATCH SCORECARD")
    print("=" * 80)

    dispatch = scorecard["dispatch_benchmark"]
    print(f"\n[ 1. Dispatch Engine Benchmark ] (Tokens: {dispatch['total_tokens']:,} on {dispatch['device']})")
    print(f"  - Serial Reference Dispatch : {dispatch['serial_latency_ms']:6.2f} ms ({dispatch['serial_tok_per_sec']:8.1f} tok/s)")
    print(f"  - Grouped Dispatch          : {dispatch['grouped_latency_ms']:6.2f} ms ({dispatch['grouped_tok_per_sec']:8.1f} tok/s)")
    print(f"  - Numerical Parity Disparity: {dispatch['parity_max_diff']:.2e} (< 1e-5 threshold)")
    print(f"  - Grouped Speedup Ratio     : {dispatch['speedup_ratio']:.2f}x")

    budget = scorecard["budget_comparison"]
    dense = budget["dense"]
    iso = budget["moe_variants"]["moe_dim_341"]
    unconstrained = budget["moe_variants"]["moe_dim_576"]

    print(f"\n[ 2. Compute & Parameter Accounting Matrix ]")
    print(f"  {'Metric':<32} | {'Dense SwiGLU':<16} | {'MoE (Iso-Compute)':<18} | {'MoE (Unconstrained)':<18}")
    print(f"  {'-'*32}-+-{'-'*16}-+-{'-'*18}-+-{'-'*18}")
    print(f"  {'Expert Hidden Width':<32} | {dense['hidden_dim']:<16} | {iso['expert_hidden_dim']:<18} | {unconstrained['expert_hidden_dim']:<18}")
    print(f"  {'Active FFN Params / Layer':<32} | {dense['ffn_params_per_layer']:<16,d} | {iso['ffn_active_params_per_layer']:<18,d} | {unconstrained['ffn_active_params_per_layer']:<18,d}")
    print(f"  {'Active FFN Param Delta':<32} | {'0.0%':<16} | {f'{iso['active_ffn_param_diff_pct']:+.2f}%':<18} | {f'{unconstrained['active_ffn_param_diff_pct']:+.2f}%':<18}")
    print(f"  {'Stored Model Parameters':<32} | {dense['total_model_params']:<16,d} | {iso['total_stored_model_params']:<18,d} | {unconstrained['total_stored_model_params']:<18,d}")
    print(f"  {'Total Active Model Params':<32} | {dense['active_model_params']:<16,d} | {iso['total_active_model_params']:<18,d} | {unconstrained['total_active_model_params']:<18,d}")
    print(f"  {'Stored Weights (BF16)':<32} | {f'{dense['stored_weights_bf16_mb']:.1f} MB':<16} | {f'{iso['stored_weights_bf16_mb']:.1f} MB':<18} | {f'{unconstrained['stored_weights_bf16_mb']:.1f} MB':<18}")
    print(f"  {'Optimizer Memory (AdamW)':<32} | {f'{dense['optimizer_state_mb']:.1f} MB':<16} | {f'{iso['optimizer_state_mb']:.1f} MB':<18} | {f'{unconstrained['optimizer_state_mb']:.1f} MB':<18}")
    print("=" * 80 + "\n")

    return scorecard


def print_resource_scorecard(device: Optional[Union[str, torch.device]] = None):
    run_phase6_benchmark_suite(device=device)


if __name__ == "__main__":
    print_resource_scorecard()
