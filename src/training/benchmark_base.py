"""
Central Benchmarking Infrastructure (src/training/benchmark_base.py)

Provides shared timing, VRAM accounting, and throughput calculation
across all project benchmark suites (Phases 3, 4, 6, etc.).
"""

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch


@dataclass
class BenchmarkMetric:
    name: str
    latency_ms: float
    throughput_tok_s: float
    peak_vram_mb: float
    extra: Dict[str, Any]


def synchronize_device(device: torch.device) -> None:
    """Ensures all CUDA asynchronous kernels are completed before taking timestamps."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def benchmark_function(
    fn: Callable[[], Any],
    warmup_steps: int = 5,
    bench_steps: int = 15,
    device: Optional[torch.device] = None,
) -> float:
    """
    Executes a function across warmup and benchmark iterations,
    returning mean execution latency in milliseconds.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Warmup iterations
    for _ in range(warmup_steps):
        fn()
    synchronize_device(device)

    # Timed iterations
    t0 = time.perf_counter()
    for _ in range(bench_steps):
        fn()
    synchronize_device(device)
    elapsed_total = time.perf_counter() - t0

    return (elapsed_total / bench_steps) * 1000.0


def get_vram_snapshot(device: torch.device) -> Dict[str, float]:
    """Captures peak and current allocated/reserved CUDA VRAM in megabytes."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0}

    return {
        "allocated_mb": torch.cuda.memory_allocated(device) / (1024**2),
        "reserved_mb": torch.cuda.memory_reserved(device) / (1024**2),
        "peak_mb": torch.cuda.max_memory_allocated(device) / (1024**2),
    }


def format_comparison_table(title: str, headers: List[str], rows: List[List[str]]) -> str:
    """Renders formatted ASCII comparison scorecard."""
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(val)))

    sep = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"
    header_str = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"

    lines = [
        "=" * len(sep),
        f"   {title}",
        "=" * len(sep),
        sep,
        header_str,
        sep,
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(val).ljust(col_widths[i]) for i, val in enumerate(row)) + " |")
    lines.append(sep)
    return "\n".join(lines)
