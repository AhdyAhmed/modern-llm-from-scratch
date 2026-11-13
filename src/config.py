"""
Unified Model Configuration & Era Presets (src/config.py)

Defines `ModelConfig` with dataclass-based architectural feature flags supporting
all eras of GPT decoder-only Transformers from GPT-1/2 through modern dense (LLaMA)
and sparse Mixture-of-Experts (DeepSeekMoE).
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Master configuration for GPT decoder-only Transformer models."""

    # Dimensional hyperparameters
    vocab_size: int = 50304
    block_size: int = 512
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: Optional[int] = None  # None -> defaults to n_head (MHA); < n_head -> GQA; 1 -> MQA
    n_embd: int = 384
    dropout: float = 0.0
    bias: bool = False

    # Architectural evolution toggles
    norm_type: str = "layernorm"       # "layernorm" (Era 1/2) or "rmsnorm" (Era 3/4)
    norm_pos: str = "pre"              # "post" (GPT-1) or "pre" (GPT-2+)
    pos_encoding: str = "learned"      # "learned" (Era 1/2) or "rope" (Era 3/4)
    rope_theta: float = 10000.0
    use_flash_sdp: bool = True         # False = explicit O(T^2) attention; True = FlashAttention / SDPA
    use_qk_norm: bool = False          # True = apply normalization to Q and K heads before attention
    ffn_type: str = "gelu"             # "gelu" (Era 1/2), "swiglu" (Era 3), or "moe" (Era 4)
    tie_weights: bool = True           # Tie token embedding and lm_head weights

    # Era 4 Sparse Mixture-of-Experts (MoE) settings
    num_routed_experts: int = 8
    num_experts_per_tok: int = 2
    num_shared_experts: int = 1
    router_bias_update_rate: float = 1e-3
    expert_hidden_dim: Optional[int] = None   # None -> defaults to max(64, int(n_embd * 1.5)) or iso-dim
    moe_scoring_func: str = "softmax"         # "softmax" (standard) or "sigmoid" (scoring ablation)

    def __post_init__(self):
        # Default n_kv_head to n_head for standard Multi-Head Attention (MHA)
        if self.n_kv_head is None:
            self.n_kv_head = self.n_head

        # Structural assertions
        assert self.n_embd % self.n_head == 0, (
            f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
        )
        assert self.n_head % self.n_kv_head == 0, (
            f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
        )
        assert self.norm_type in ("layernorm", "rmsnorm"), (
            f"Unsupported norm_type: {self.norm_type}"
        )
        assert self.norm_pos in ("pre", "post"), (
            f"Unsupported norm_pos: {self.norm_pos}"
        )
        assert self.pos_encoding in ("learned", "rope", "sinusoidal"), (
            f"Unsupported pos_encoding: {self.pos_encoding}"
        )
        assert self.ffn_type in ("gelu", "swiglu", "moe"), (
            f"Unsupported ffn_type: {self.ffn_type}"
        )

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def num_queries_per_kv(self) -> int:
        return self.n_head // self.n_kv_head


def get_era1_gpt2_config(vocab_size: int = 50304, **kwargs) -> ModelConfig:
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


def get_era3_modern_config(vocab_size: int = 50304, **kwargs) -> ModelConfig:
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


def get_era4_moe_config(vocab_size: int = 50304, **kwargs) -> ModelConfig:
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


def get_tiny_test_config(**kwargs) -> ModelConfig:
    """Ultra-lightweight configuration for fast unit testing and CPU sanity checks."""
    cfg_kwargs = dict(
        vocab_size=65,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=64,
        dropout=0.0,
    )
    cfg_kwargs.update(kwargs)
    return ModelConfig(**cfg_kwargs)
