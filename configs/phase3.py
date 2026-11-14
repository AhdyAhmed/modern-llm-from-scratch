"""
Phase 3 Configuration: Era 2 Modern Training Dynamics (configs/phase3.py)

Era 2 efficiency upgrades: PyTorch FlashAttention SDPA, BF16 AMP,
disjoint parameter partitioning, and Fused AdamW.
"""

from configs.base import ModelConfig


def get_phase3_config(vocab_size: int = 50304, **kwargs) -> ModelConfig:
    """Era 2: GPT-2 with FlashAttention SDPA and modern training efficiency."""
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
        use_flash_sdp=True,
        use_qk_norm=False,
        tie_weights=True,
    )
    cfg_kwargs.update(kwargs)
    return ModelConfig(**cfg_kwargs)
