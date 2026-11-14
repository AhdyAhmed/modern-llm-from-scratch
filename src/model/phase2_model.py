"""
Phase 2 Model: Era 1 GPT-2 Baseline Architecture (src/model/phase2_model.py)

Phase-specific extensions for Era 1:
- Causal Self-Attention with lower-triangular explicit masking matrix
- Standard GELU Feed-Forward Network (GELUMLP)
- Learned Absolute Positional Embeddings
- Pre-LN (GPT-2) and Post-LN (GPT-1) LayerNorm residual placement
"""

import torch
import torch.nn as nn

from configs.phase2 import get_phase2_config
from configs.base import ModelConfig
from src.model.attention import CausalAttention
from src.model.base import BaseGPTModel, BaseTransformerBlock
from src.model.ffn import GELUMLP


class Phase2Block(BaseTransformerBlock):
    """Era 1 Transformer block: explicit causal attention + GELU MLP."""

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__(config, layer_idx=layer_idx)
        self.attn = CausalAttention(config)
        self.ffn = GELUMLP(config)


class Phase2GPTModel(BaseGPTModel):
    """Era 1 GPT-2 Baseline language model."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.blocks = nn.ModuleList([Phase2Block(config, layer_idx=i) for i in range(config.n_layer)])
        if config.tie_weights:
            self.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)
        self._apply_scaled_init()
