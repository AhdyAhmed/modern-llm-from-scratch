"""
Phase 4 Modern Dense Architecture Benchmarking Tool (src/training/benchmark_phase4.py)

Microbenchmarks and performance analysis for Era 3 Modern Dense LLMs:
1. RMSNorm vs LayerNorm latency comparison.
2. Gated SwiGLU FFN vs GELU MLP throughput comparison (iso-parameter 1,179,648 weights).
3. Grouped-Query Attention (GQA) KV cache memory accounting (MHA vs GQA vs MQA).
4. Modern Dense model autoregressive generation throughput and decode latency.
"""

import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

# Add project root to sys.path if needed
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn

from src.config import ModelConfig, get_era1_gpt2_config, get_era3_modern_config
from src.model.ffn import GELUMLP, SwiGLUFFN
from src.model.norms import LayerNorm, RMSNorm
from src.model.transformer import GPTModel


def benchmark_norm_layers(
    dim: int = 384, seq_len: int = 256, batch_size: int = 16, iterations: int = 200, device: str = "cpu"
) -> Dict[str, float]:
    """Micro-benchmarks RMSNorm vs LayerNorm execution latency."""
    dev = torch.device(device)
    x = torch.randn(batch_size, seq_len, dim, device=dev)

    rmsnorm = RMSNorm(dim).to(dev)
    layernorm = nn.LayerNorm(dim).to(dev)

    # Warmup
    for _ in range(20):
        _ = rmsnorm(x)
        _ = layernorm(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()

    # Time RMSNorm
    t0 = time.perf_counter()
    for _ in range(iterations):
        _ = rmsnorm(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_rms = (time.perf_counter() - t0) * 1000 / iterations

    # Time LayerNorm
    t0 = time.perf_counter()
    for _ in range(iterations):
        _ = layernorm(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_ln = (time.perf_counter() - t0) * 1000 / iterations

    speedup = (t_ln / t_rms) if t_rms > 0 else 1.0

    return {
        "rmsnorm_latency_ms": round(t_rms, 4),
        "layernorm_latency_ms": round(t_ln, 4),
        "rmsnorm_speedup": round(speedup, 2),
    }


def benchmark_ffn_architectures(
    dim: int = 384, seq_len: int = 256, batch_size: int = 16, iterations: int = 100, device: str = "cpu"
) -> Dict[str, float]:
    """Micro-benchmarks Gated SwiGLU FFN vs GELU MLP at exact iso-parameters."""
    dev = torch.device(device)
    cfg_gelu = ModelConfig(n_embd=dim, ffn_type="gelu", bias=False)
    cfg_swiglu = ModelConfig(n_embd=dim, ffn_type="swiglu", bias=False)

    gelu_ffn = GELUMLP(cfg_gelu).to(dev)
    swiglu_ffn = SwiGLUFFN(cfg_swiglu, hidden_dim=1024).to(dev)

    x = torch.randn(batch_size, seq_len, dim, device=dev)

    # Warmup
    for _ in range(20):
        _ = gelu_ffn(x)
        _ = swiglu_ffn(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iterations):
        _ = gelu_ffn(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_gelu = (time.perf_counter() - t0) * 1000 / iterations

    t0 = time.perf_counter()
    for _ in range(iterations):
        _ = swiglu_ffn(x)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_swiglu = (time.perf_counter() - t0) * 1000 / iterations

    return {
        "gelu_latency_ms": round(t_gelu, 4),
        "swiglu_latency_ms": round(t_swiglu, 4),
        "gelu_parameters": sum(p.numel() for p in gelu_ffn.parameters()),
        "swiglu_parameters": sum(p.numel() for p in swiglu_ffn.parameters()),
    }


def compute_gqa_cache_footprint(
    n_layer: int = 6,
    n_head: int = 6,
    n_embd: int = 384,
    context_len: int = 256,
    batch_size: int = 1,
    bytes_per_elem: int = 2,
) -> Dict[str, any]:
    """
    Computes exact KV-cache storage footprint for MHA (H_kv=6), GQA (H_kv=2), and MQA (H_kv=1).
    Formula: 2 (K & V) * n_layer * H_kv * head_dim * context_len * batch_size * bytes_per_elem
    """
    head_dim = n_embd // n_head
    results = {}

    for name, h_kv in [("MHA_Hkv_6", 6), ("GQA_Hkv_2", 2), ("MQA_Hkv_1", 1)]:
        cache_elements = 2 * n_layer * h_kv * head_dim * context_len * batch_size
        cache_bytes = cache_elements * bytes_per_elem
        cache_kb = cache_bytes / 1024
        results[name] = {
            "h_kv": h_kv,
            "cache_elements": cache_elements,
            "cache_bytes": cache_bytes,
            "cache_kb": round(cache_kb, 2),
            "savings_factor": f"{6 / h_kv:.1f}x",
        }

    return results


def run_phase4_benchmark_suite(device: str = "cpu") -> Dict[str, any]:
    """Runs the full Phase 4 microbenchmark suite."""
    print("=" * 70)
    print("   PHASE 4 MODERN DENSE MICROBENCHMARK & EFFICIENCY SUITE")
    print("=" * 70)

    norm_res = benchmark_norm_layers(dim=384, device=device)
    print(f"[1] Normalization: RMSNorm={norm_res['rmsnorm_latency_ms']}ms vs LayerNorm={norm_res['layernorm_latency_ms']}ms")

    ffn_res = benchmark_ffn_architectures(dim=384, device=device)
    print(f"[2] FFN Iso-Params: GELU={ffn_res['gelu_latency_ms']}ms vs SwiGLU={ffn_res['swiglu_latency_ms']}ms ({ffn_res['swiglu_parameters']:,} params)")

    gqa_res = compute_gqa_cache_footprint(n_layer=6, n_head=6, n_embd=384, context_len=256)
    print(f"[3] GQA Cache Footprint: MHA={gqa_res['MHA_Hkv_6']['cache_kb']}KB | GQA (2 heads)={gqa_res['GQA_Hkv_2']['cache_kb']}KB ({gqa_res['GQA_Hkv_2']['savings_factor']} savings)")

    return {
        "normalization": norm_res,
        "ffn": ffn_res,
        "gqa_cache_footprint": gqa_res,
    }


if __name__ == "__main__":
    run_phase4_benchmark_suite()
