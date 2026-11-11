"""
Phase 3 Efficiency & Speedup Benchmarking Tool (src/training/benchmark_phase3.py)

Compares:
- Baseline Era 1 (Phase 2): Explicit Causal Attention, FP32 precision, Unfused AdamW
- Modern Era 2 (Phase 3): FlashAttention SDPA, Mixed Precision (BF16/FP16), Fused AdamW

Computes:
- Step latency (ms)
- Forward / backward throughput (tokens/sec)
- Peak allocated & reserved VRAM (MB)
- Empirical speedup multiplier
"""

import time
from typing import Dict

import torch

from src.config import ModelConfig
from src.model.transformer import GPTModel
from src.training.optimizer import configure_optimizers as configure_optimizers_legacy
from src.training.optimizer_phase3 import configure_optimizers_phase3


def run_benchmark_comparison(
    batch_size: int = 16,
    block_size: int = 256,
    n_layer: int = 6,
    n_head: int = 6,
    n_embd: int = 384,
    vocab_size: int = 50257,
    warmup_steps: int = 5,
    bench_steps: int = 15,
    device: torch.device = None,
) -> Dict[str, Dict]:
    """
    Executes paired micro-benchmarks on the active device.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokens_per_step = batch_size * block_size

    # -------------------------------------------------------------
    # 1. Profile Phase 2 Baseline (Explicit Attention + FP32)
    # -------------------------------------------------------------
    cfg_base = ModelConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        norm_type="layernorm",
        norm_pos="pre",
        pos_encoding="learned",
        ffn_type="gelu",
        use_flash_sdp=False,  # Explicit attention
        tie_weights=True,
    )
    model_base = GPTModel(cfg_base).to(device)
    opt_base = configure_optimizers_legacy(model_base, learning_rate=6e-4, fused=False)

    torch.manual_seed(42)
    xb = torch.randint(0, vocab_size, (batch_size, block_size), device=device)
    yb = torch.randint(0, vocab_size, (batch_size, block_size), device=device)

    # Warmup
    for _ in range(warmup_steps):
        opt_base.zero_grad(set_to_none=True)
        _, loss, _ = model_base(xb, yb)
        loss.backward()
        opt_base.step()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(bench_steps):
        opt_base.zero_grad(set_to_none=True)
        _, loss, _ = model_base(xb, yb)
        loss.backward()
        opt_base.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_base = max(1e-6, time.perf_counter() - t0)
    ms_per_step_base = (elapsed_base / bench_steps) * 1000.0
    tok_per_sec_base = (bench_steps * tokens_per_step) / elapsed_base
    vram_base = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    del model_base, opt_base
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -------------------------------------------------------------
    # 2. Profile Phase 3 (FlashAttention SDPA + Mixed Precision)
    # -------------------------------------------------------------
    cfg_p3 = ModelConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        norm_type="layernorm",
        norm_pos="pre",
        pos_encoding="learned",
        ffn_type="gelu",
        use_flash_sdp=True,  # Fused SDPA
        tie_weights=True,
    )
    model_p3 = GPTModel(cfg_p3).to(device)
    opt_p3, _ = configure_optimizers_phase3(model_p3, learning_rate=6e-4, fused=True)

    use_cuda = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler(
        device.type, enabled=(use_cuda and amp_dtype == torch.float16)
    )

    # Warmup
    for _ in range(warmup_steps):
        opt_p3.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_cuda):
            _, loss, _ = model_p3(xb, yb)
        scaler.scale(loss).backward()
        scaler.step(opt_p3)
        scaler.update()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(bench_steps):
        opt_p3.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_cuda):
            _, loss, _ = model_p3(xb, yb)
        scaler.scale(loss).backward()
        scaler.step(opt_p3)
        scaler.update()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_p3 = max(1e-6, time.perf_counter() - t0)
    ms_per_step_p3 = (elapsed_p3 / bench_steps) * 1000.0
    tok_per_sec_p3 = (bench_steps * tokens_per_step) / elapsed_p3
    vram_p3 = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    )

    del model_p3, opt_p3
    if device.type == "cuda":
        torch.cuda.empty_cache()

    speedup = tok_per_sec_p3 / max(1e-5, tok_per_sec_base)

    results = {
        "baseline_phase2": {
            "ms_per_step": ms_per_step_base,
            "tokens_sec": tok_per_sec_base,
            "vram_mb": vram_base,
        },
        "optimized_phase3": {
            "ms_per_step": ms_per_step_p3,
            "tokens_sec": tok_per_sec_p3,
            "vram_mb": vram_p3,
            "amp_dtype": str(amp_dtype),
        },
        "speedup_multiplier": speedup,
        "vram_reduction_mb": vram_base - vram_p3,
    }

    return results


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print(f"BENCHMARKING PHASE 2 BASELINE vs. PHASE 3 OPTIMIZED ON {dev}")
    print("=" * 70)
    res = run_benchmark_comparison(batch_size=8, block_size=128, bench_steps=10, device=dev)
    b = res["baseline_phase2"]
    o = res["optimized_phase3"]
    print(f"Phase 2 Baseline:  {b['ms_per_step']:6.1f} ms/step | {b['tokens_sec']:8,.0f} tok/s | VRAM: {b['vram_mb']:.1f} MB")
    print(f"Phase 3 Optimized: {o['ms_per_step']:6.1f} ms/step | {o['tokens_sec']:8,.0f} tok/s | VRAM: {o['vram_mb']:.1f} MB ({o['amp_dtype']})")
    print(f"Speedup:           {res['speedup_multiplier']:.2f}x")
    print("=" * 70)
