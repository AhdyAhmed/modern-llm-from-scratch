"""
Phase 5 Benchmark: Inference Engine & Quantization Efficiency (src/training/benchmark_phase5.py)

Measures:
- Autoregressive decode latency per token (ms/token)
- Prefill vs generation throughput
- Uncached vs StaticKVCache vs INT8 Quantized speedup scorecard
"""

from typing import Any, Dict, List

import torch

from configs.phase4 import get_phase4_config
from src.inference.benchmark import InferenceBenchmark
from src.model.transformer import GPTModel
from src.training.benchmark_base import format_comparison_table


def run_phase5_benchmark(
    device: torch.device = None,
    prompt_len: int = 16,
    new_tokens: int = 32,
) -> Dict[str, Any]:
    """Profiles Phase 5 High-Speed Inference Engine & INT8 Quantization."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_phase4_config(vocab_size=1000, block_size=128, n_layer=4, n_head=4, n_embd=128)
    model = GPTModel(cfg).to(dev).eval()

    bench = InferenceBenchmark(model, cfg, device=dev)
    results = bench.run_suite(prompt_len=prompt_len, new_tokens=new_tokens, warmup_runs=2, test_runs=5)

    headers = ["Inference Mode", "Throughput (tok/s)", "Median ITL (ms)", "Peak VRAM (MB)"]
    rows = [
        [r.mode, f"{r.throughput_tok_per_sec:.1f}", f"{r.itl_median_ms:.2f}", f"{r.peak_vram_mb:.1f}"]
        for r in results
    ]
    table = format_comparison_table("PHASE 5 INFERENCE BENCHMARK SCORECARD", headers, rows)
    return {"results": results, "table": table}
