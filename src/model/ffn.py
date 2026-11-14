"""
Feed-Forward Networks & Sparse Mixture-of-Experts (src/model/ffn.py)

Implements:
- `GELUMLP`: Era 1 & 2 standard 2-layer GELU Feed-Forward Network ($4d$ hidden dim)
- `SwiGLUFFN`: Era 3 & 4 gated SwiGLU Feed-Forward Network ($\approx \frac{8}{3}d$ hidden dim)
- `SparseMoEFFN`: Era 4 DeepSeekMoE-style Sparse MoE with shared + routed SwiGLU experts
  and auxiliary-loss-free dynamic router bias updates
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig


class GELUMLP(nn.Module):
    """
    Era 1 & Era 2 Standard 2-Layer GELU Feed-Forward Network.
    Maps d -> 4d -> d with approximate tanh GELU activation.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class SwiGLUFFN(nn.Module):
    """
    Era 3 & Era 4 Gated SwiGLU Feed-Forward Network (Shazeer, 2020).
    Computes: down(silu(gate(x)) * up(x)).
    Intermediate dimension scaled to ~8/3 d, rounded to multiple of 64 for Tensor Core alignment.
    """

    def __init__(self, config: ModelConfig, hidden_dim: Optional[int] = None):
        super().__init__()
        if hidden_dim is None:
            raw_dim = int(2 * (4 * config.n_embd) / 3)
            hidden_dim = 64 * ((raw_dim + 63) // 64)
        self.hidden_dim = hidden_dim
        self.w_gate = nn.Linear(config.n_embd, hidden_dim, bias=False)
        self.w_up = nn.Linear(config.n_embd, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class SparseMoEFFN(nn.Module):
    """
    Era 4 DeepSeekMoE-Style Sparse Mixture-of-Experts.

    Backwards-compatible wrapper delegating to DeepSeekMoE with side-effect-free
    routing and dropless expert dispatch.
    """

    def __init__(self, config: ModelConfig, hidden_dim: Optional[int] = None):
        super().__init__()
        from src.model.moe import DeepSeekMoE
        self._impl = DeepSeekMoE(config, expert_hidden_dim=hidden_dim)

    @property
    def shared_experts(self) -> nn.ModuleList:
        return self._impl.shared_experts

    @property
    def routed_experts(self) -> nn.ModuleList:
        return self._impl.routed_experts

    @property
    def moe(self):
        return self._impl

    @property
    def router(self) -> nn.Linear:
        return self._impl.router.router

    @property
    def expert_bias(self) -> torch.Tensor:
        return self._impl.expert_bias

    @expert_bias.setter
    def expert_bias(self, val: torch.Tensor):
        self._impl.expert_bias = val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._impl(x, return_routing_info=False)
