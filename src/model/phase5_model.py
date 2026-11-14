"""
Phase 5 Model: High-Speed Inference Engine & INT8 Quantization (src/model/phase5_model.py)

Phase-specific extensions for Phase 5:
- Preallocated contiguous StaticKVCache integration with O(1) buffer slicing
- Chunked multi-token decode parity with offset-aware non-square causal masking
- Symmetric per-output-channel post-training INT8 quantization (INT8Linear)
"""

from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn

from configs.base import ModelConfig
from src.inference.kv_cache import StaticKVCache
from src.inference.quantization import quantize_model_int8
from src.model.base import BaseGPTModel
from src.model.phase4_model import Phase4GPTModel


class Phase5InferenceModel(Phase4GPTModel):
    """
    Phase 5 optimized model supporting preallocated StaticKVCache
    and post-training INT8 weight-only quantization.
    """

    def build_static_kv_cache(self, max_batch_size: int = 1, max_seq_len: int = 512, device: torch.device = None) -> List[StaticKVCache]:
        """Allocates contiguous static KV cache buffers for each Transformer layer."""
        dev = device or next(self.parameters()).device
        return [
            StaticKVCache(
                max_batch_size=max_batch_size,
                max_seq_len=max_seq_len,
                n_kv_head=self.config.n_kv_head,
                head_dim=self.config.head_dim,
                dtype=next(self.parameters()).dtype,
                device=dev,
            )
            for _ in range(self.config.n_layer)
        ]

    def quantize_int8(self) -> "Phase5InferenceModel":
        """Returns deep-copied model with INT8Linear quantized weight layers."""
        return quantize_model_int8(self)
