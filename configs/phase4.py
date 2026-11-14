"""
Phase 4 Configuration: Era 3 Modern Dense Architecture (configs/phase4.py)

Era 3 frontier upgrades: RMSNorm, Rotary Position Embeddings (RoPE),
Gated SwiGLU FFN, Grouped-Query Attention (GQA), and QK-Norm head stabilization.
"""

from configs.base import ModelConfig


def get_phase4_config(vocab_size: int = 50304, **kwargs) -> ModelConfig:
    """Era 3: Modern Frontier Dense (RMSNorm, RoPE, SwiGLU, GQA, QK-Norm, FlashAttention)."""
    cfg_kwargs = dict(
        vocab_size=vocab_size,
        block_size=512,
        n_layer=6,
        n_head=6,
        n_kv_head=2,
        n_embd=384,
        norm_type="rmsnorm",
        norm_pos="pre",
        pos_encoding="rope",
        ffn_type="swiglu",
        use_flash_sdp=True,
        use_qk_norm=True,
        tie_weights=True,
    )
    cfg_kwargs.update(kwargs)
    return ModelConfig(**cfg_kwargs)


# Alias for cross-compatibility
get_era3_modern_config = get_phase4_config
