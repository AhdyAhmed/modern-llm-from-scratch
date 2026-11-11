"""
Phase 5 High-Speed Inference Engine & INT8 Quantization Package (src/inference/__init__.py)
"""

from src.inference.benchmark import BenchmarkResult, InferenceBenchmark
from src.inference.engine import GenerationProfile, InferenceEngine, SpeculativeDecoder
from src.inference.kv_cache import KVCacheMetadata, PagedKVCache, StaticKVCache
from src.inference.quantization import (
    INT8Linear,
    compute_quantization_error,
    get_model_quantization_stats,
    quantize_model_int8,
)

__all__ = [
    "StaticKVCache",
    "PagedKVCache",
    "KVCacheMetadata",
    "InferenceEngine",
    "SpeculativeDecoder",
    "GenerationProfile",
    "INT8Linear",
    "quantize_model_int8",
    "get_model_quantization_stats",
    "compute_quantization_error",
    "InferenceBenchmark",
    "BenchmarkResult",
]
