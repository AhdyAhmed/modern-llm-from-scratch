"""
Phase 6 Model: Era 4 Sparse DeepSeekMoE Architecture (src/model/phase6_model.py)

Phase-specific extensions for Era 4:
- DeepSeekMoE block with 1 shared expert and 8 routed SwiGLU experts
- Top-2 fine-grained routing with dropless count conservation
- Step-level dynamic selection bias balancing and auxiliary loss computation
- Grouped contiguous dispatch kernel acceleration
"""

from typing import List

import torch
import torch.nn as nn

from configs.phase6 import get_phase6_config
from configs.base import ModelConfig
from src.model.attention import CausalAttention
from src.model.base import BaseGPTModel, BaseTransformerBlock
from src.model.ffn import SparseMoEFFN
from src.model.moe import DeepSeekMoE


class Phase6Block(BaseTransformerBlock):
    """Era 4 Sparse DeepSeekMoE block: RMSNorm + RoPE + GQA + DeepSeekMoE."""

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__(config, layer_idx=layer_idx)
        self.attn = CausalAttention(config)
        self.ffn = SparseMoEFFN(config)


class Phase6MoEModel(BaseGPTModel):
    """Era 4 Sparse DeepSeekMoE language model."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.blocks = nn.ModuleList([Phase6Block(config, layer_idx=i) for i in range(config.n_layer)])
        if config.tie_weights:
            self.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)
        self._apply_scaled_init()
