"""
Model Module Package (src/model/__init__.py)

Exposes modular Transformer components:
- Configurations: `ModelConfig`
- Models: `GPTModel`, `GPTBlock`
- Normalization: `RMSNorm`, `LayerNorm`, `build_norm`
- Positional: `LearnedPositionalEmbedding`, `SinusoidalPositionalEmbedding`, `apply_rope`, `precompute_rope_cos_sin`
- Attention: `CausalAttention`, `online_softmax_attention`
- Feed-Forward: `GELUMLP`, `SwiGLUFFN`, `SparseMoEFFN`
"""

from src.config import (
    ModelConfig,
    get_era1_gpt2_config,
    get_era3_modern_config,
    get_era4_moe_config,
    get_tiny_test_config,
)
from src.model.attention import CausalAttention, online_softmax_attention
from src.model.ffn import GELUMLP, SparseMoEFFN, SwiGLUFFN
from src.model.norms import LayerNorm, RMSNorm, build_norm
from src.model.positional import (
    LearnedPositionalEmbedding,
    SinusoidalPositionalEmbedding,
    apply_rope,
    precompute_ntk_rope_cos_sin,
    precompute_rope_cos_sin,
    rotate_half,
)
from src.model.transformer import GPTBlock, GPTModel

__all__ = [
    "ModelConfig",
    "get_era1_gpt2_config",
    "get_era3_modern_config",
    "get_era4_moe_config",
    "get_tiny_test_config",
    "RMSNorm",
    "LayerNorm",
    "build_norm",
    "LearnedPositionalEmbedding",
    "SinusoidalPositionalEmbedding",
    "precompute_rope_cos_sin",
    "precompute_ntk_rope_cos_sin",
    "rotate_half",
    "apply_rope",
    "CausalAttention",
    "online_softmax_attention",
    "GELUMLP",
    "SwiGLUFFN",
    "SparseMoEFFN",
    "GPTBlock",
    "GPTModel",
]
