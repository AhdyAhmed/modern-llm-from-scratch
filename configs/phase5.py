"""
Phase 5 Configuration: High-Speed Inference Engine & INT8 Quantization (configs/phase5.py)

Inference runtime settings: Static contiguous KV-cache, post-training INT8 quantization,
chunked prefill decoding, and speculative draft engine.
"""

from dataclasses import dataclass
from typing import Optional

from configs.base import ModelConfig


@dataclass
class Phase5InferenceConfig:
    """Runtime configuration for Phase 5 Inference Engine and INT8 quantization."""
    max_batch_size: int = 1
    max_seq_len: int = 512
    use_kv_cache: bool = True
    quantize_int8: bool = False
    speculative_draft: bool = False
    draft_gamma: int = 4
    device: str = "cpu"
