"""
Phase 3 Model: Era 2 Training Dynamics & FlashAttention (src/model/phase3_model.py)

Phase-specific extensions for Era 2:
- PyTorch FlashAttention SDPA fused causal attention kernels
- High-throughput BF16/FP16 mixed precision forward pass
- Three-way attention parity auditing (explicit vs tiled online vs fused SDPA)
"""

import torch
import torch.nn as nn

from configs.phase3 import get_phase3_config
from configs.base import ModelConfig
from src.model.attention import CausalAttention
from src.model.base import BaseGPTModel, BaseTransformerBlock
from src.model.ffn import GELUMLP


class Phase3Block(BaseTransformerBlock):
    """Era 2 Transformer block with FlashAttention SDPA."""

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__(config, layer_idx=layer_idx)
        self.attn = CausalAttention(config)
        self.ffn = GELUMLP(config)


class Phase3GPTModel(BaseGPTModel):
    """Era 2 GPT model with FlashAttention and modern efficiency dynamics."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.blocks = nn.ModuleList([Phase3Block(config, layer_idx=i) for i in range(config.n_layer)])
        if config.tie_weights:
            self.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)
        self._apply_scaled_init()
