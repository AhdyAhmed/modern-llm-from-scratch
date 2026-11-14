"""
Phase 4 Model: Era 3 Modern Dense Architecture (src/model/phase4_model.py)

Phase-specific extensions for Era 3:
- Scale-invariant RMSNorm with float32 reductions
- Rotary Position Embeddings (RoPE) with start_pos offset support
- Gated SwiGLU FFN with exact iso-parameter matching (1,179,648 weights at d=384)
- Grouped-Query Attention (GQA / MQA) with 3.0x KV-cache memory bandwidth savings
- QK-Norm head vector stabilization
"""

import torch
import torch.nn as nn

from configs.phase4 import get_phase4_config
from configs.base import ModelConfig
from src.model.attention import CausalAttention
from src.model.base import BaseGPTModel, BaseTransformerBlock
from src.model.ffn import SwiGLUFFN


class Phase4Block(BaseTransformerBlock):
    """Era 3 Modern Dense block: RMSNorm + RoPE + GQA + SwiGLU + QK-Norm."""

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__(config, layer_idx=layer_idx)
        self.attn = CausalAttention(config)
        self.ffn = SwiGLUFFN(config)


class Phase4GPTModel(BaseGPTModel):
    """Era 3 Modern Frontier Dense language model."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.blocks = nn.ModuleList([Phase4Block(config, layer_idx=i) for i in range(config.n_layer)])
        if config.tie_weights:
            self.wte.weight = self.lm_head.weight
        self.apply(self._init_weights)
        self._apply_scaled_init()
