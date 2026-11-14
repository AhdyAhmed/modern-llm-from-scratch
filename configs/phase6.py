"""
Phase 6 Configuration: Era 4 Sparse DeepSeekMoE (configs/phase6.py)

Era 4 Sparse MoE architecture: 1 Shared + 8 Routed Experts, Top-2 Routing,
Iso-compute SwiGLU expert sizing, and Dynamic Selection Bias balancing.
"""

from configs.base import ModelConfig


def get_phase6_config(vocab_size: int = 50304, **kwargs) -> ModelConfig:
    """Era 4: Sparse MoE Frontier (RMSNorm, RoPE, DeepSeekMoE SwiGLU Experts, GQA, FlashAttention)."""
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
        ffn_type="moe",
        num_routed_experts=8,
        num_experts_per_tok=2,
        num_shared_experts=1,
        router_bias_update_rate=1e-3,
        expert_hidden_dim=None,
        moe_scoring_func="softmax",
        use_flash_sdp=True,
        use_qk_norm=True,
        tie_weights=True,
    )
    cfg_kwargs.update(kwargs)
    return ModelConfig(**cfg_kwargs)


# Alias for cross-compatibility
get_era4_moe_config = get_phase6_config
