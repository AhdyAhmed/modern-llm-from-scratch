"""
Decoder-Only Transformer Block & Full Model Assembly (src/model/transformer.py)

Unifies progressive GPT decoder-only language model assembly across all eras:
- `GPTBlock`: Modular Transformer block inheriting from central BaseTransformerBlock
- `GPTModel`: Progressive GPT decoder-only model inheriting from central BaseGPTModel

Exposes dedicated per-phase models:
- Phase 2: `Phase2GPTModel` (Era 1 GPT-2 Baseline)
- Phase 3: `Phase3GPTModel` (Era 2 FlashAttention SDPA)
- Phase 4: `Phase4GPTModel` (Era 3 Modern Dense)
- Phase 5: `Phase5InferenceModel` (Phase 5 Inference & INT8)
- Phase 6: `Phase6MoEModel` (Era 4 Sparse DeepSeekMoE)
- Phase 7: `Phase7SFTModel` (Phase 7 Post-Training Alignment)
"""

from typing import Any, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from configs.base import ModelConfig
from src.model.attention import CausalAttention
from src.model.base import BaseGPTModel, BaseTransformerBlock
from src.model.ffn import GELUMLP, SparseMoEFFN, SwiGLUFFN
from src.model.norms import build_norm
from src.model.phase2_model import Phase2Block, Phase2GPTModel
from src.model.phase3_model import Phase3Block, Phase3GPTModel
from src.model.phase4_model import Phase4Block, Phase4GPTModel
from src.model.phase5_model import Phase5InferenceModel
from src.model.phase6_model import Phase6Block, Phase6MoEModel
from src.model.phase7_model import Phase7LoRAModel, Phase7SFTModel


class GPTBlock(BaseTransformerBlock):
    """Modular Transformer decoder block supporting any configured FFN and norm type."""

    def __init__(self, config: ModelConfig, layer_idx: int = 0):
        super().__init__(config, layer_idx=layer_idx)
        self.attn = CausalAttention(config)

        if config.ffn_type == "swiglu":
            self.ffn = SwiGLUFFN(config)
        elif config.ffn_type == "moe":
            self.ffn = SparseMoEFFN(config)
        else:
            self.ffn = GELUMLP(config)


class GPTModel(BaseGPTModel):
    """
    Progressive GPT Decoder-Only Language Model.
    Configurable from GPT-1/2 baselines up to modern dense and sparse MoE models.
    """

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.blocks = nn.ModuleList([GPTBlock(config, layer_idx=i) for i in range(config.n_layer)])

        if config.tie_weights:
            self.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        self._apply_scaled_init()


__all__ = [
    "BaseTransformerBlock",
    "BaseGPTModel",
    "GPTBlock",
    "GPTModel",
    "Phase2Block",
    "Phase2GPTModel",
    "Phase3Block",
    "Phase3GPTModel",
    "Phase4Block",
    "Phase4GPTModel",
    "Phase5InferenceModel",
    "Phase6Block",
    "Phase6MoEModel",
    "Phase7SFTModel",
    "Phase7LoRAModel",
]
