"""
Phase 2 Configuration: Era 1 GPT-2 Baseline (configs/phase2.py)

Standard GPT-2 architecture: Pre-LN LayerNorm, Learned Positional Embeddings,
GELU MLP, Explicit Causal Attention, Tied Embeddings.
"""

from configs.base import ModelConfig


def get_phase2_config(vocab_size: int = 50304, **kwargs) -> ModelConfig:
    """Era 1: Standard GPT-2 Baseline (Pre-LN, Learned Positional Embeddings, GELU MLP)."""
    cfg_kwargs = dict(
        vocab_size=vocab_size,
        block_size=512,
        n_layer=6,
        n_head=6,
        n_kv_head=None,
        n_embd=384,
        norm_type="layernorm",
        norm_pos="pre",
        pos_encoding="learned",
        ffn_type="gelu",
        use_flash_sdp=False,
        use_qk_norm=False,
        tie_weights=True,
    )
    cfg_kwargs.update(kwargs)
    return ModelConfig(**cfg_kwargs)


# Alias for cross-compatibility
get_era1_gpt2_config = get_phase2_config
