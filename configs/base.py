"""
Central Base Configuration (configs/base.py)

Defines master ModelConfig dataclass with full architectural hyperparameter specifications,
structural assertions, and shared utility presets across all project phases.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Master configuration for GPT decoder-only Transformer models across all eras."""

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
    moe_expert_dim: Optional[int] = None      # Backward-compatible alias for expert_hidden_dim
    moe_scoring_func: str = "softmax"         # "softmax" (standard) or "sigmoid" (scoring ablation)

    def __post_init__(self):
        # Support moe_expert_dim alias for backward compatibility
        if self.moe_expert_dim is not None and self.expert_hidden_dim is None:
            self.expert_hidden_dim = self.moe_expert_dim
        elif self.expert_hidden_dim is not None and self.moe_expert_dim is None:
            self.moe_expert_dim = self.expert_hidden_dim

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
        bias=False,
        norm_type="layernorm",
        norm_pos="pre",
        pos_encoding="learned",
        use_flash_sdp=False,
        use_qk_norm=False,
        ffn_type="gelu",
        tie_weights=True,
    )
    cfg_kwargs.update(kwargs)
    return ModelConfig(**cfg_kwargs)
